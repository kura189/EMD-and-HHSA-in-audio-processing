"""
ROZDZIAŁ 4 / krok 3: trudniejsze testy Ground Truth - odtwarzanie prawdziwej obwiedni
modulowanej składowej błędu
w obecności zakłóceń (ton przemiatający, impulsy tonalne, chirp AM w niezależnie
modulowanym szumie).
Tab. 4.4 r4_tab4_trudne_GT.csv, Wykres 4.3 r4_wykres3_trudne_GT.png.
"""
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
import sys
import os
from config_v2 import out, wykres, NJOBS, QUICK
from joblib import Parallel, delayed

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
FS = 48000
DUR = 4.0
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
]


def lp(v48):
    return sig.filtfilt(B50, A50, sig.resample_poly(v48, 1, 48))


def rand_env(rng, n):
    w = rng.standard_normal(n // 480 + 8)
    w = sig.resample(sig.filtfilt(*sig.butter(2, 0.12), w), n // 48 + 400)[
        : n // 48
    ]  # smooth, ~<10 Hz
    w = (w - w.mean()) / w.std()
    e = np.exp(0.5 * w)  # positive, music-like (log-normal)
    return np.interp(np.arange(n) / 48, np.arange(len(e)), e)


def make(test, rng):
    n = int(FS * DUR)
    t = np.arange(n) / FS
    env = rand_env(rng, n)
    wn = rng.standard_normal(n)
    s = sig.butter(6, [1000, 20000], "bandpass", fs=FS, output="sos")
    nb = sig.sosfiltfilt(s, wn)
    nb /= nb.std()
    if test == "T1 modulated noise (własne GT)":
        e = env * nb
        tone = None
    elif test == "T2 + strong sweeping tone (+20 dB)":
        f = 200 * np.exp(
            np.log(90) * (0.5 - 0.5 * np.cos(2 * np.pi * t / DUR))
        )  # 200 Hz -> 18 kHz -> 200 Hz
        tone = 10 * np.sqrt(2) * np.sin(2 * np.pi * np.cumsum(f) / FS)
        e = env * nb + tone
    elif test == "T3 + intermittent tone bursts (+20 dB)":
        g = np.zeros(n)
        for c0 in rng.uniform(0.3, DUR - 0.3, 6):
            g += np.exp(-0.5 * ((t - c0) / 0.05) ** 2)
        tone = 10 * np.sqrt(2) * g * np.sin(2 * np.pi * 3000 * t)
        e = env * nb + tone
    elif test == "T4 modulated chirp tone in independently modulated noise (0 dB)":
        f = 300 * np.exp(np.log(8000 / 300) * t / DUR)
        tone = None
        env2 = rand_env(rng, n)
        e = env * np.sqrt(2) * np.sin(
            2 * np.pi * np.cumsum(f) / FS
        ) + nb * env2 * np.sqrt(np.mean(env**2) / np.mean(env2**2))
    return e, lp(env)


def methods(e, truth):
    out = {}
    out["wideband |Hilbert| (no EMD)"] = lp(np.abs(sig.hilbert(e)))
    best = None
    for lo, hi in BANDS:
        s = sig.butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
        v = lp(np.abs(sig.hilbert(sig.sosfiltfilt(s, e))))
        r = np.corrcoef(v[F1:-F1], truth[F1:-F1])[0, 1]
        if best is None or r > best[0]:
            best = (r, v)
    out["best fixed octave band (oracle choice)"] = best[1]
    f, tt, Z = sig.stft(e, FS, nperseg=480, noverlap=240)
    P = np.abs(Z) ** 2
    m = (f >= 1000) & (f <= 20000)

    def stft_series(v):
        return lp(np.interp(np.arange(len(e)) / FS, tt, v))

    out["STFT 10 ms: median over bins (tone-robust)"] = stft_series(
        np.sqrt(np.median(P[m], 0))
    )
    out["STFT 10 ms: ridge amplitude"] = stft_series(np.sqrt(P[m].max(0)))
    imf = emd.sift.mask_sift(e, max_imfs=8)
    _, _, IA = emd.spectra.frequency_transform(imf, FS, "hilbert")
    k = np.argmax((IA**2).sum(0))
    out["EMD: best-energy IMF (student rule)"] = lp(IA[:, k])
    rs = [
        np.corrcoef(lp(IA[:, j])[F1:-F1], truth[F1:-F1])[0, 1]
        for j in range(IA.shape[1])
    ]
    out["EMD: best IMF (oracle choice)"] = lp(IA[:, int(np.nanargmax(rs))])
    mx = IA.max(1)
    out["EMD: drop dominant IMF per sample"] = lp(
        np.sqrt(np.maximum((IA**2).sum(1) - mx**2, 0))
    )
    out["HHT ridge: max IA per sample"] = lp(mx)
    return out


def run(test, seed):
    rng = np.random.default_rng(seed)
    e, truth = make(test, rng)
    M = methods(e, truth)
    sl = slice(F1, -F1)
    return dict(
        test=test,
        seed=seed,
        **{k: float(np.corrcoef(v[sl], truth[sl])[0, 1]) for k, v in M.items()}
    )


if __name__ == "__main__":
    T = [
        "T1 modulated noise (własne GT)",
        "T2 + strong sweeping tone (+20 dB)",
        "T3 + intermittent tone bursts (+20 dB)",
        "T4 modulated chirp tone in independently modulated noise (0 dB)",
    ]
    t0 = time.time()
    R = Parallel(n_jobs=NJOBS)(
        delayed(run)(tt, s) for tt in T for s in range(3 if QUICK else 20)
    )
    json.dump(R, open(out("r4_trudne_GT.json"), "w"))
    print("gotowe", len(R), round(time.time() - t0), "s")
    import pandas as pd

    d = pd.DataFrame(R)
    pd.set_option("display.width", 250)
    g = d.drop(columns="seed").groupby("test").agg(["mean", "std"]).round(3).T
    g.to_csv(out("r4_tab4_trudne_GT.csv"))
    print(g.to_string())
    from plot_style import correlation_panels

    methods_pl = {
        "wideband |Hilbert| (no EMD)": "Hilbert, pełne pasmo",
        "best fixed octave band (oracle choice)": "Najlepsze pasmo oktawowe*",
        "STFT 10 ms: median over bins (tone-robust)": "STFT: mediana po częstotliwości",
        "STFT 10 ms: ridge amplitude": "STFT: maksimum po częstotliwości",
        "EMD: best-energy IMF (student rule)": "EMD: IMF o największej energii",
        "EMD: best IMF (oracle choice)": "EMD: najlepiej dopasowana IMF*",
        "EMD: drop dominant IMF per sample": "EMD: bez dominującej IMF",
        "HHT ridge: max IA per sample": "HHT: maksimum amplitudy",
    }
    titles = [
        "a) Szum z zadaną modulacją",
        "b) Szum i silny ton o zmiennej częstotliwości",
        "c) Szum i krótkie impulsy tonu",
        "d) Szum i ton z niezależnymi modulacjami",
    ]
    correlation_panels(
        titles, list(methods_pl.values()),
        [[d.loc[d.test == case, method].to_numpy() for method in methods_pl] for case in T],
        wykres("r4_wykres3_trudne_GT.png"),
        xlabel="Korelacja z zadaną obwiednią szumu (punkty: próby, kreska: średnia)",
        note="* Pasmo lub IMF dobrane na podstawie zgodności z zadaną obwiednią.",
    )
    print("Zapisano wykres r4_wykres3 i tabelę r4_tab4.")
