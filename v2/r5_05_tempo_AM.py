import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
) 
import sys
import os

sys.path.insert(0, ".")
from config_v2 import out, wykres, NJOBS, QUICK
import numpy as np
import scipy.signal as sig
import emd
import logging
import warnings
import json
import time
from joblib import Parallel, delayed

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
FE = 500
DUR = 20.0
HOP = 0.1


def scen(name, t):
    if name == "const_4Hz":
        f = np.full_like(t, 4.0)
        comps = [(f, 0.5)]
    elif name == "chirp_1-16Hz":
        f = 1 + 15 * t / DUR
        comps = [(f, 0.5)]
    elif name == "vibrato_6pm4Hz_0.25Hz":
        f = 6 + 4 * np.sin(2 * np.pi * 0.25 * t)
        comps = [(f, 0.5)]
    elif name == "tempo_jumps":
        f = np.select([t < 5, t < 10, t < 15], [3.0, 8.0, 5.0], 12.0)
        comps = [(f, 0.5)]
    elif name == "two_comp_2Hz+chirp5-15Hz":
        comps = [(np.full_like(t, 2.0), 0.3), (5 + 10 * t / DUR, 0.3)]
    return comps


def am(comps, t, fs):
    a = np.ones_like(t)
    for f, m in comps:
        a += m * np.cos(2 * np.pi * np.cumsum(f) / fs)
    return a


def envelope_of(x, fs, band):
    s = sig.butter(4, band, "bandpass", fs=fs, output="sos")
    b = sig.sosfiltfilt(s, x)
    return sig.resample_poly(np.abs(sig.hilbert(b)), 1, fs // FE)


def frames(n):
    tf = np.arange(2.0, DUR - 2.0, HOP)
    return tf, (tf * FE).astype(int)


def est_hhsa(env, ncomp):
    a = env - np.mean(env)
    imf = emd.sift.mask_sift(a, max_imfs=7)
    _, IF, IA = emd.spectra.frequency_transform(imf, FE, "nht")
    k = int(0.2 * FE)
    IFs = np.array([sig.medfilt(IF[:, j], 2 * k + 1) for j in range(IF.shape[1])]).T
    IAs = np.array(
        [
            np.convolve(IA[:, j], np.ones(2 * k + 1) / (2 * k + 1), "same")
            for j in range(IA.shape[1])
        ]
    ).T
    ok = (IFs > 0.5) & (IFs < 30)
    IAs = np.where(ok, IAs, 0)
    tf, ix = frames(len(a))
    out = []
    for i in ix:
        o = np.argsort(IAs[i])[::-1][:ncomp]
        out.append(np.sort(IFs[i, o]))
    return np.array(out)


def est_hilbert_if(env):
    s = sig.butter(4, [0.5, 30], "bandpass", fs=FE, output="sos")
    b = sig.sosfiltfilt(s, env - env.mean())
    ph = np.unwrap(np.angle(sig.hilbert(b)))
    f = np.gradient(ph) * FE / (2 * np.pi)
    f = sig.medfilt(f, 2 * int(0.2 * FE) + 1)
    tf, ix = frames(len(env))
    return f[ix][:, None]


def est_stft(env, win, ncomp):
    nper = int(win * FE)
    a = env - env.mean()
    f, tt, Z = sig.stft(
        a,
        FE,
        window="hann",
        nperseg=nper,
        noverlap=nper - int(HOP * FE),
        nfft=max(16 * nper, 8192),
        boundary="even",
        padded=True,
    )
    P = np.abs(Z) ** 2
    m = (f >= 0.5) & (f <= 30)
    fm = f[m]
    P = P[m]
    tf, _ = frames(len(a))
    out = []
    for ti in tf:
        j = np.argmin(np.abs(tt - ti))
        p = P[:, j]
        pk, _ = sig.find_peaks(p)
        if len(pk) == 0:
            pk = np.array([np.argmax(p)])
        top = pk[np.argsort(p[pk])[::-1][:ncomp]]
        v = np.sort(fm[top])
        if len(v) < ncomp:
            v = np.pad(v, (0, ncomp - len(v)), "edge")
        out.append(v)
    return np.array(out)


def score(est, truth):
    # truth: (nframes, ncomp) sorted; error per frame = mean abs over comps
    return float(np.median(np.mean(np.abs(est - truth), 1)))


def run(name, seed, fs=16000, band=(1000, 6000), source="synthetic"):
    rng = np.random.default_rng(seed)
    t = np.arange(int(DUR * fs)) / fs
    comps = scen(name, t)
    a = am(comps, t, fs)
    n = rng.standard_normal(len(t))
    s = sig.butter(6, band, "bandpass", fs=fs, output="sos")
    n = sig.sosfiltfilt(s, n)
    x = a * n
    env = envelope_of(x, fs, band)
    tf, ix = frames(len(env))
    tr = np.sort(np.array([[np.interp(ti, t, f) for f, _ in comps] for ti in tf]), 1)
    nc = len(comps)
    res = dict(scenario=name, seed=seed, source=source)
    res["HHSA (2nd-layer EMD)"] = score(est_hhsa(env, nc), tr)
    if nc == 1:
        res["Hilbert IF of envelope (no EMD)"] = score(est_hilbert_if(env), tr)
    for w in (0.5, 1, 2, 4):
        res[f"STFT of envelope, {w} s"] = score(est_stft(env, w, nc), tr)
    return res


# ---------------- v2: conditions + SDM application ----------------
def scen2(name, t):
    if name == "vibrato_fast_6pm4Hz_1Hz":
        return [(6 + 4 * np.sin(2 * np.pi * 1.0 * t), None)]
    return [(f, None) for f, _ in scen(name, t)]


def run2(name, seed, cond):
    rng = np.random.default_rng(seed)
    if cond == "SDM o3 1-bit error (625-2500 Hz)":
        import sdm_v2 as C

        fs = 48000
        t = np.arange(int(DUR * fs)) / fs
        comps = [(f, 0.5) for f, _ in scen2(name, t)]
        a = am(comps, t, fs)
        n = rng.standard_normal(len(t))
        n = sig.sosfiltfilt(
            sig.butter(4, [200, 4000], "bandpass", fs=fs, output="sos"), n
        )
        x = a * n
        x = x / np.max(np.abs(x)) * 0.8
        P = C.msa(3, 2) * 10 ** (-6 / 20)
        e, xa, info = C.sdm(x, 3, 2, amp=P / 0.8)
        env = envelope_of(e, fs, (625, 2500))
        env = env[: int(DUR * FE)]
        if len(env) < int(DUR * FE):
            env = np.pad(env, (0, int(DUR * FE) - len(env)), "edge")
    else:
        fs = 16000
        t = np.arange(int(DUR * fs)) / fs
        band, m = {
            "wide band 1-6 kHz, m=0.5": ((1000, 6000), 0.5),
            "octave 1-2 kHz, m=0.25": ((1000, 2000), 0.25),
        }[cond]
        comps = [
            (f, m if len(scen2(name, t)) == 1 else m * 0.6) for f, _ in scen2(name, t)
        ]
        a = am(comps, t, fs)
        n = rng.standard_normal(len(t))
        n = sig.sosfiltfilt(sig.butter(6, band, "bandpass", fs=fs, output="sos"), n)
        env = envelope_of(a * n, fs, band)
    tf, ix = frames(len(env))
    tr = np.sort(np.array([[np.interp(ti, t, f) for f, _ in comps] for ti in tf]), 1)
    nc = len(comps)
    res = dict(scenario=name, cond=cond, seed=seed)
    res["HHSA (2nd-layer EMD)"] = score(est_hhsa(env, nc), tr)
    if nc == 1:
        res["Hilbert IF of envelope (no EMD)"] = score(est_hilbert_if(env), tr)
    for w in (0.5, 1, 2, 4):
        res[f"STFT of envelope, {w} s"] = score(est_stft(env, w, nc), tr)
    return res


if __name__ == "__main__":
    S = [
        "const_4Hz",
        "chirp_1-16Hz",
        "vibrato_6pm4Hz_0.25Hz",
        "vibrato_fast_6pm4Hz_1Hz",
        "tempo_jumps",
        "two_comp_2Hz+chirp5-15Hz",
    ]
    C_ = ["wide band 1-6 kHz, m=0.5", "octave 1-2 kHz, m=0.25"]
    nrep = 2 if QUICK else 10
    jobs = [(s, k, c) for s in S for c in C_ for k in range(nrep)]
    jobs += [
        (s, k, "SDM o3 1-bit error (625-2500 Hz)")
        for s in S[:5]
        for k in range(1 if QUICK else 3)
    ]
    t0 = time.time()
    R = Parallel(n_jobs=NJOBS)(delayed(run2)(*j) for j in jobs)
    import pandas as pd

    d = pd.DataFrame(R)
    g = d.drop(columns="seed").groupby(["cond", "scenario"]).median()
    g.round(4).to_csv(out("r5_tab5_tempo_AM.csv"))
    print(g.round(2).to_string())
    print("gotowe", len(R), round(time.time() - t0), "s")
    from matplotlib.colors import AsinhNorm
    from plot_style import annotated_matrix, apply_diagnostic_style, plt

    apply_diagnostic_style()
    scenario_names = {
        "const_4Hz": "Stałe tempo\n4 Hz",
        "chirp_1-16Hz": "Wzrost tempa\n1–16 Hz",
        "vibrato_6pm4Hz_0.25Hz": "Wahania wokół 6 Hz\ncykl co 4 s",
        "vibrato_fast_6pm4Hz_1Hz": "Wahania wokół 6 Hz\ncykl co 1 s",
        "tempo_jumps": "Skokowe\nzmiany tempa",
        "two_comp_2Hz+chirp5-15Hz": "Dwie modulacje\n2 i 5–15 Hz",
    }
    condition_names = {
        C_[0]: "Szum w paśmie 1–6 kHz, głębokość modulacji 0,5",
        C_[1]: "Szum w paśmie 1–2 kHz, głębokość modulacji 0,25",
        "SDM o3 1-bit error (625-2500 Hz)": "Błąd 1-bitowego modulatora ΣΔ 3. rzędu, pasmo 625–2500 Hz",
    }
    method_names = {
        "HHSA (2nd-layer EMD)": "HHSA: druga warstwa EMD",
        "Hilbert IF of envelope (no EMD)": "Hilbert: obwiednia bez EMD",
        **{f"STFT of envelope, {w} s": f"STFT obwiedni: okno {w:g} s".replace(".", ",")
           for w in (.5, 1, 2, 4)},
    }
    conditions = list(g.index.get_level_values("cond").unique())
    norm = AsinhNorm(linear_width=.03, vmin=0, vmax=max(.03, np.nanmax(g.to_numpy())))
    fig, axes = plt.subplots(len(conditions), 1, figsize=(12.5, 3.2*len(conditions)),
                             squeeze=False, layout="constrained")
    for axis, cond in zip(axes[:, 0], conditions):
        sub = g.loc[cond].reindex(index=S, columns=method_names).T
        image = annotated_matrix(axis, sub, [scenario_names[x] for x in S],
                                 list(method_names.values()), cmap="viridis_r", norm=norm, digits=3)
        axis.set_title(condition_names[cond])
    fig.suptitle("Błąd oszacowania częstotliwości modulacji")
    fig.colorbar(image, ax=list(axes[:, 0]), label="Błąd [Hz], skala nieliniowa", shrink=.9)
    fig.supxlabel("Brak wartości oznaczono kreską. Mniejszy błąd odpowiada jaśniejszemu kolorowi.")
    fig.savefig(wykres("r5_wykres4_tempo_AM.png"))
    plt.close(fig)
    print("Zapisano r5_wykres4 i tabelę r5_tab5.")
