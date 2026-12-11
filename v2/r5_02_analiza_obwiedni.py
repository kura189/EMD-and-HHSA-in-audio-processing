import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
)
import os
import glob
import json
import time
import numpy as np
import scipy.signal as sig
import emd
import logging
import warnings
from scipy.stats import spearmanr
from config_v2 import out, NJOBS, QUICK, FS
from envelope_stats import neff_ttest, ar_prewhiten_test, circular_surrogate_p
from resumable import run_jobs

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
F1 = 1000
B50, A50 = sig.butter(2, 50 / (F1 / 2))
BANDS = [
    (10000, 20000),
    (5000, 10000),
    (2500, 5000),
    (1250, 2500),
    (625, 1250),
    (312, 625),
    (156, 312),
    (78, 156),
]
ENVD = out("obwiednie")
os.makedirs(ENVD, exist_ok=True)


def lp(v):
    return sig.filtfilt(B50, A50, v)


def to1k(v48):
    return sig.resample_poly(v48, 1, 48)


def corr(a, b):
    return (
        float(np.corrcoef(a, b)[0, 1])
        if np.std(a) > 1e-15 and np.std(b) > 1e-15
        else float("nan")
    )


def stft_level(e, x):
    NP, HOP = 2400, 1200
    nf = (len(x) - NP) // HOP
    idx = np.arange(NP)[None, :] + HOP * np.arange(nf)[:, None]
    lev = 10 * np.log10(
        np.mean(x[idx] ** 2, 1) * 2 + 1e-20
    ) 
    w = sig.windows.hann(NP)
    E = np.fft.rfft(e[idx] * w, axis=1)
    f = np.fft.rfftfreq(NP, 1 / FS)
    P = np.abs(E) ** 2 * 2 / (np.sum(w**2) * FS)
    out_ = {}
    for lo, hi in [(10000, 20000), (2500, 10000), (500, 2500), (20, 500), (20, 20000)]:
        m = (f >= lo) & (f < hi)
        nb = 10 * np.log10(np.sum(P[:, m], 1) * (f[1] - f[0]) + 1e-30)
        ok = lev > -70
        edges = np.arange(-70, 3, 3)
        ix = np.digitize(lev[ok], edges)
        cur = [
            (
                float(edges[i - 1] + 1.5),
                float(np.median(nb[ok][ix == i])),
                int(np.sum(ix == i)),
            )
            for i in np.unique(ix)
            if np.sum(ix == i) >= 15
        ]
        out_[f"{lo}-{hi}"] = dict(
            curve=cur,
            depth_dB=(
                float(max(q[1] for q in cur) - min(q[1] for q in cur))
                if len(cur) > 1
                else None
            ),
            spearman=float(spearmanr(lev[ok], nb[ok])[0]),
        )
    return out_


def run(path):
    d = np.load(path)
    e = d["e"]
    x = d["x"]
    sname, cfg = os.path.basename(path)[:-4].split("__")
    o = dict(signal=sname, config=cfg)
    env = {}
    x1 = sig.resample_poly(x, 1, 48)
    env["x_student"] = lp(np.abs(sig.hilbert(x1)))
    env["x_full"] = lp(to1k(np.abs(sig.hilbert(x))))
    e1 = sig.resample_poly(e, 1, 48)
    c = emd.sift.get_config("iterated_mask_sift")
    c["max_imfs"] = 5
    try:
        r = emd.sift.iterated_mask_sift(e1, **c)
        imf = r[0] if isinstance(r, tuple) else r
        imf = imf[:, ~np.isnan(imf).any(0)]
        _, IF, IA = emd.spectra.frequency_transform(imf, F1, "hilbert")
        k = int(np.argmax((IA**2).sum(0)))
        env["A_student_EMD"] = lp(IA[:, k])
        o["A_bestIMF"] = k
        o["A_bestIMF_medIF"] = float(np.median(IF[:, k]))
    except Exception as ex:
        o["A_err"] = str(ex)
    env["B_noEMD_1k"] = lp(np.abs(sig.hilbert(e1)))
    env["C_BP250-490_1k"] = lp(
        np.abs(
            sig.hilbert(
                sig.sosfiltfilt(
                    sig.butter(4, [250, 490], "bandpass", fs=F1, output="sos"), e1
                )
            )
        )
    )
    env["D_wideband_48k"] = lp(
        to1k(
            np.abs(
                sig.hilbert(
                    sig.sosfiltfilt(
                        sig.butter(4, [20, 20000], "bandpass", fs=FS, output="sos"), e
                    )
                )
            )
        )
    )
    for lo, hi in BANDS:
        env[f"FB_{lo}-{hi}"] = lp(
            to1k(
                np.abs(
                    sig.hilbert(
                        sig.sosfiltfilt(
                            sig.butter(4, [lo, hi], "bandpass", fs=FS, output="sos"), e
                        )
                    )
                )
            )
        )
    imf = emd.sift.mask_sift(e, max_imfs=8)
    _, IF, _ = emd.spectra.frequency_transform(imf, FS, "nht")
    _, _, IAh = emd.spectra.frequency_transform(imf, FS, "hilbert")
    medIF = np.median(IF, 0)
    o["EMD48_medIF"] = [float(v) for v in medIF]
    for k in range(imf.shape[1]):
        env[f"EMD48_IMF{k}"] = lp(to1k(IAh[:, k]))
    L = min(len(v) for v in env.values())
    sl = slice(F1, L - F1)
    env = {k: v[:L][sl] for k, v in env.items()}
    rng = np.random.default_rng(1)
    for k, v in env.items():
        if k.startswith("x_"):
            continue
        ref = env["x_student"] if k[0] in "ABC" else env["x_full"]
        o[f"r__{k}"] = corr(ref, v)
        o[f"p_neff__{k}"] = float(neff_ttest(ref, v)[1])
        o[f"p_ar__{k}"] = float(ar_prewhiten_test(ref, v)[1])
        o[f"p_surr__{k}"] = float(circular_surrogate_p(ref, v, n=200, rng=rng)[1])
    cent = np.array([np.sqrt(lo * hi) for lo, hi in BANDS])
    sim = []
    for k, f in enumerate(medIF):
        j = int(np.argmin(np.abs(np.log(cent / max(f, 1)))))
        lo, hi = BANDS[j]
        sim.append(
            dict(
                imf=k,
                medIF=float(f),
                band=f"{lo}-{hi}",
                r_env=corr(env[f"EMD48_IMF{k}"], env[f"FB_{lo}-{hi}"]),
            )
        )
    o["emd_vs_fb"] = sim
    if "A_student_EMD" in env:
        o["sim_A_vs_B"] = corr(env["A_student_EMD"], env["B_noEMD_1k"])
        o["sim_A_vs_C"] = corr(env["A_student_EMD"], env["C_BP250-490_1k"])
    o["stft_level"] = stft_level(e, x)
    np.savez_compressed(os.path.join(ENVD, f"{sname}__{cfg}.npz"), **env)
    return o


def summarize(R):
    import pandas as pd

    rows = []
    for o in R:
        r = dict(signal=o["signal"], config=o["config"])
        for k in [
            "A_student_EMD",
            "B_noEMD_1k",
            "D_wideband_48k",
            "FB_10000-20000",
            "EMD48_IMF0",
        ]:
            r["r_" + k] = o.get("r__" + k, np.nan)
            r["p_ar_" + k] = o.get("p_ar__" + k, np.nan)
            r["p_neff_" + k] = o.get("p_neff__" + k, np.nan)
        r["sim_EMD_vs_noEMD_1k"] = o.get("sim_A_vs_B", np.nan)
        r["EMDvsFB_env_sim_median"] = float(
            np.median([s["r_env"] for s in o["emd_vs_fb"]])
        )
        fb = [o[f"r__FB_{lo}-{hi}"] for lo, hi in BANDS]
        em = [o[f"r__EMD48_IMF{k}"] for k in range(len(o["emd_vs_fb"]))]
        r["max_abs_r_FB"] = float(np.nanmax(np.abs(fb)))
        r["max_abs_r_EMD"] = float(np.nanmax(np.abs(em)))
        for b in ["20-500", "10000-20000", "20-20000"]:
            r[f"STFT_depth_dB_{b}"] = o["stft_level"][b]["depth_dB"]
            r[f"STFT_rho_{b}"] = o["stft_level"][b]["spearman"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out("r5_podsumowanie.csv"), index=False)
    return df


if __name__ == "__main__":
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(out("bledy"), "*.npz")))
    R = run_jobs(
        [(os.path.basename(p), run, (p,)) for p in files], out("r5_cache"), NJOBS
    )
    json.dump(R, open(out("r5_analiza.json"), "w"), default=float)
    df = summarize(R)
    print(
        df[
            [
                "signal",
                "config",
                "r_A_student_EMD",
                "r_B_noEMD_1k",
                "sim_EMD_vs_noEMD_1k",
                "max_abs_r_FB",
                "max_abs_r_EMD",
            ]
        ]
        .round(3)
        .to_string()
    )
    print("gotowe", len(R), round(time.time() - t0), "s")
