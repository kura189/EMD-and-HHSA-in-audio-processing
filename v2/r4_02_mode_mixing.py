import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
)
import numpy as np
import scipy.signal as sig
import emd
import logging
import warnings
import json
import time
import os
from config_v2 import out, wykres, NJOBS, QUICK
from joblib import Parallel, delayed

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
FS = 8000
FHI = 400.0
T = 1.0
t = np.arange(int(FS * T)) / FS
CORE = slice(int(0.1 * len(t)), int(0.9 * len(t)))


def decomp(x, m, seed=0):
    if m == "EMD (sift)":
        return emd.sift.sift(x, max_imfs=6)
    if m == "mask sift":
        return emd.sift.mask_sift(x, max_imfs=6)
    if m == "iterated mask sift":
        c = emd.sift.get_config("iterated_mask_sift")
        c["max_imfs"] = 6
        r = emd.sift.iterated_mask_sift(x, **c)
        return r[0] if isinstance(r, tuple) else r
    if m == "mask sift (mask 1.6 f_hi, a priori)":
        return emd.sift.mask_sift(x, mask_freqs=1.6 * FHI / FS, max_imfs=6)
    if m == "EEMD":
        return emd.sift.ensemble_sift(
            x, max_imfs=6, nensembles=50, ensemble_noise=0.2, nprocesses=1
        )
    if m == "CEEMDAN":
        r = emd.sift.complete_ensemble_sift(
            x, max_imfs=6, nensembles=50, ensemble_noise=0.2, nprocesses=1
        )
        return r[0] if isinstance(r, tuple) else r
    if m == "fixed filter (oracle)":
        return None


def err(c, ref):
    c = c[CORE]
    r = ref[CORE]
    return np.linalg.norm(c - r) / np.linalg.norm(r)


def best(imf, ref):
    return min(err(imf[:, k], ref) for k in range(imf.shape[1]))


def two_tone(rho, a, m, snr=None, seed=0):
    rng = np.random.default_rng(seed)
    fh = 400.0
    ph = rng.uniform(0, 2 * np.pi)
    xh = np.cos(2 * np.pi * fh * t)
    xl = a * np.cos(2 * np.pi * rho * fh * t + ph)
    x = xh + xl
    if snr is not None:
        x = x + rng.standard_normal(len(t)) * np.sqrt(np.mean(x**2) / 10 ** (snr / 10))
    if m == "fixed filter (oracle)":
        sos = sig.butter(8, np.sqrt(rho) * fh, "high", fs=FS, output="sos")
        h = sig.sosfiltfilt(sos, x)
        imf = np.column_stack([h, x - h])
    else:
        imf = decomp(x, m, seed)
    return dict(
        test="two_tone",
        rho=rho,
        a=a,
        snr=snr,
        method=m,
        seed=seed,
        err_hi=best(imf, xh),
        err_lo=best(imf, xl),
    )


def intermittent(m, seed=0):
    fs = FS
    x_lo = np.sin(2 * np.pi * 20 * t)
    bur = np.zeros_like(t)
    for c0 in (0.2, 0.45, 0.7):
        w = np.exp(-0.5 * ((t - c0) / 0.03) ** 2)
        bur += 0.5 * w * np.sin(2 * np.pi * FHI * t)
    x = x_lo + bur
    if m == "fixed filter (oracle)":
        sos = sig.butter(8, 90, "high", fs=FS, output="sos")
        h = sig.sosfiltfilt(sos, x)
        imf = np.column_stack([h, x - h])
    else:
        imf = decomp(x, m, seed)
    return dict(
        test="intermittent",
        method=m,
        seed=seed,
        err_hi=best(imf, bur),
        err_lo=best(imf, x_lo),
    )


if __name__ == "__main__":
    M = [
        "EMD (sift)",
        "mask sift",
        "mask sift (mask 1.6 f_hi, a priori)",
        "iterated mask sift",
        "EEMD",
        "CEEMDAN",
        "fixed filter (oracle)",
    ]
    rhos = (
        [0.2, 0.4, 0.5, 0.67, 0.8]
        if QUICK
        else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.67, 0.75, 0.8, 0.9, 0.95]
    )
    jobs = [(two_tone, (r, a, m)) for r in rhos for a in (0.5, 1.0, 2.0) for m in M]
    jobs += [(two_tone, (r, 1.0, m, 20, s)) for r in rhos for m in M for s in range(3)]
    jobs += [(intermittent, (m,)) for m in M]
    if QUICK:
        M = [m for m in M if m not in ("EEMD", "CEEMDAN")]
        jobs = [j for j in jobs if j[1][-1] in M or (len(j[1]) > 2 and j[1][2] in M)]
    t0 = time.time()
    res = Parallel(n_jobs=NJOBS)(delayed(f)(*a) for f, a in jobs)
    json.dump(res, open(out("r4_mode_mixing.json"), "w"))
    print("gotowe", len(res), round(time.time() - t0), "s")
    import pandas as pd

    d4 = pd.DataFrame(res)
    tt = d4[(d4.test == "two_tone") & (d4.snr.isna())]
    tt.pivot_table(index=["a", "method"], columns="rho", values="err_hi").round(
        3
    ).to_csv(out("r4_tab2_mode_mixing.csv"))
    d4[d4.test == "intermittent"][["method", "err_hi", "err_lo"]].round(4).to_csv(
        out("r4_tab3_przerywalnosc.csv"), index=False
    )
    from r4_02_rysunek_mieszania import rysuj_mieszanie

    rysuj_mieszanie(d4)
    print("zapisano r4_wykres2, r4_tab2-3")
