import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
)
from config_v2 import out, wykres, QUICK
import numpy as np
import scipy.signal as sig
import emd
import logging
import pandas as pd
import warnings

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
fs = 48000
fsd = 1000
dur = 2.0
b, a = sig.butter(4, 50 / (fsd / 2))


def methods(e):
    out = {}
    out["emd.sift"] = emd.sift.sift(e)
    out["mask_sift"] = emd.sift.mask_sift(e, max_imfs=5)
    cfg = emd.sift.get_config("iterated_mask_sift")
    cfg["max_imfs"] = 5
    cfg["sift_thresh"] = 1e-8
    r = emd.sift.iterated_mask_sift(e, **cfg)
    out["iterated_mask_sift"] = r[0] if isinstance(r, tuple) else r
    return out


rows = []
for seed in range(5 if QUICK else 30):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    env = 1 + 0.5 * np.sin(2 * np.pi * 5 * t)
    tests = {
        "Null_Test": (
            np.sin(2 * np.pi * 100 * t) * env,
            rng.standard_normal(len(t)) * 0.1,
        ),
        "Ground_Truth_AM": (
            np.sin(2 * np.pi * 100 * t) * env,
            rng.standard_normal(len(t)) * 0.1 * env,
        ),
        "Mode_Mixing_Challenge": (
            (np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 120 * t)) * env,
            rng.standard_normal(len(t)) * 0.1 * env,
        ),
    }
    for tn, (x, e) in tests.items():
        xd = sig.resample_poly(x, 1, 48)
        ed = sig.resample_poly(e, 1, 48)
        envx = sig.filtfilt(b, a, np.abs(sig.hilbert(xd)))
        envtrue = sig.resample_poly(env, 1, 48)

        def rr(y):
            return np.corrcoef(envx, y)[0, 1]

        for m, imf in methods(ed).items():
            _, _, IA = emd.spectra.frequency_transform(imf, fsd, "hilbert")
            k = np.argmax((IA**2).sum(0))
            ia = sig.filtfilt(b, a, IA[:, k])
            rows.append(
                dict(
                    seed=seed,
                    test=tn,
                    method=m,
                    r=rr(ia),
                    r_vs_true_env=np.corrcoef(envtrue, ia)[0, 1],
                )
            )
        # no-EMD baselines
        ia = sig.filtfilt(b, a, np.abs(sig.hilbert(ed)))
        rows.append(
            dict(
                seed=seed,
                test=tn,
                method="NO EMD: |hilbert(e)| + LPF50",
                r=rr(ia),
                r_vs_true_env=np.corrcoef(envtrue, ia)[0, 1],
            )
        )
        sos = sig.butter(4, [250, 490], "bandpass", fs=fsd, output="sos")
        ia = sig.filtfilt(b, a, np.abs(sig.hilbert(sig.sosfiltfilt(sos, ed))))
        rows.append(
            dict(
                seed=seed,
                test=tn,
                method="NO EMD: BP 250-490 Hz + Hilbert",
                r=rr(ia),
                r_vs_true_env=np.corrcoef(envtrue, ia)[0, 1],
            )
        )
        ia = sig.filtfilt(b, a, ed**2)
        rows.append(
            dict(
                seed=seed,
                test=tn,
                method="NO EMD: e^2 + LPF50 (power)",
                r=rr(ia),
                r_vs_true_env=np.corrcoef(envtrue, ia)[0, 1],
            )
        )
df = pd.DataFrame(rows)
df.to_csv(out("r4_benchmark_powtorzony_surowe.csv"), index=False)
s = (
    df.groupby(["test", "method"])
    .agg(r_mean=("r", "mean"), r_sd=("r", "std"), r_true_mean=("r_vs_true_env", "mean"))
    .round(3)
)
s.to_csv(out("r4_tab1_benchmark_powtorzony.csv"))
print(s.to_string())
from plot_style import correlation_panels

meth = {
    "emd.sift": "EMD klasyczna",
    "mask_sift": "Mask Sift",
    "iterated_mask_sift": "Iterated Mask Sift",
    "NO EMD: BP 250-490 Hz + Hilbert": "Filtr pasmowy i Hilbert",
    "NO EMD: e^2 + LPF50 (power)": "Wygładzony kwadrat błędu",
    "NO EMD: |hilbert(e)| + LPF50": "Hilbert i wygładzenie",
}
tests = [
    ("Null_Test", "r", "a) Próba bez zadanej modulacji"),
    ("Ground_Truth_AM", "r", "b) Zadana modulacja 5 Hz"),
    ("Mode_Mixing_Challenge", "r", "c) Dwa tony: obwiednia wejścia"),
    ("Mode_Mixing_Challenge", "r_vs_true_env", "d) Dwa tony: obwiednia zadanej modulacji"),
]
correlation_panels(
    [title for _, _, title in tests], list(meth.values()),
    [[df.loc[(df.test == test) & (df.method == method), field].to_numpy()
      for method in meth] for test, field, _ in tests],
    wykres("r4_diagnostyka_benchmark.png"),
)
print("Zapisano diagnostykę benchmarku i tabelę r4_tab1.")
