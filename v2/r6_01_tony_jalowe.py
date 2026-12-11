import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
)
import sys

sys.path.insert(0, ".")
import numpy as np
import scipy.signal as sig
import emd
import logging
import warnings
import json
import time
from joblib import Parallel, delayed
import sdm_v2 as C
from config_v2 import out, wykres, NJOBS, QUICK

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
FS = 48000
OSR = 64
FS0 = FS * OSR


def simulate(u0, du, fu, dur=1.2, order=1, noise_db=None, seed=0):
    t0 = np.arange(int(dur * FS0)) / FS0
    u = u0 + du * np.sin(2 * np.pi * fu * t0)
    if order == 1:
        N = np.array([1.0, -1.0])
        D = np.array([1.0, 0.0])
    else:
        N, D = C.synth_ntf(order, OSR, 1.5)
    v, _ = C._sdm_ef(u, N - D, D, 2, 1e3)
    y = C.decimate(v, OSR)
    ud = C.decimate(u, OSR)
    L = min(len(y), len(ud))
    e = y[:L] - ud[:L]
    if noise_db is not None:
        rng = np.random.default_rng(seed)
        e = e + rng.standard_normal(L) * np.std(e) * 10 ** (noise_db / 20)
    t = np.arange(L) / FS
    f_true = (
        np.abs(u0 + du * np.sin(2 * np.pi * fu * t)) * FS0
    )
    return e, t, f_true


def ev(fhat, f, t):
    m = (t > 0.1) & (t < t[-1] - 0.1) & (f > 500) & (f < 20000)
    return float(np.median(np.abs(fhat[m] - f[m]) / f[m] * 100))


def trackers(e, t):
    out = {}
    s = sig.butter(4, [300, 21000], "bandpass", fs=FS, output="sos")
    eb = sig.sosfiltfilt(s, e)
    ph = np.unwrap(np.angle(sig.hilbert(eb)))
    out["Hilbert IF, band-pass (no EMD)"] = sig.medfilt(
        np.gradient(ph) * FS / 2 / np.pi, 49
    )
    for name, fn in [
        ("HHT: EMD (sift)", lambda x: emd.sift.sift(x, max_imfs=6)),
        ("HHT: mask sift", lambda x: emd.sift.mask_sift(x, max_imfs=6)),
    ]:
        imf = fn(eb)
        _, IF, IA = emd.spectra.frequency_transform(imf, FS, "nht")
        k = np.argmax(IA, 1)
        fi = IF[
            np.arange(len(k)), k
        ] 
        out[name] = sig.medfilt(fi, 49)
    for w in (0.001, 0.002, 0.004, 0.008, 0.016):
        n = int(w * FS)
        f, tt, Z = sig.stft(eb, FS, nperseg=n, noverlap=n - 12, nfft=8192)
        P = np.abs(Z)
        m = (f > 300) & (f < 21000)
        fr = f[m][np.argmax(P[m], 0)]
        out[f"STFT ridge, {w*1000:.0f} ms"] = np.interp(t, tt, fr)
    return out


def run(case, seed):
    e, t, f = simulate(**case, seed=seed)
    T = trackers(e, t)
    d = {k: ev(v, f, t) for k, v in T.items()}
    d.update(case=json.dumps(case), seed=seed)
    return d


if __name__ == "__main__":
    cases = [
        dict(u0=0.003, du=0.0, fu=1.0),  # constant tone ~9.2 kHz
        dict(u0=0.003, du=0.002, fu=0.5),  # slow FM
        dict(u0=0.003, du=0.002, fu=3.0),  # fast FM
        dict(u0=0.003, du=0.002, fu=10.0),  # very fast FM
        dict(
            u0=0.003, du=0.002, fu=3.0, noise_db=-6
        ),  # + broadband noise (-6 dB re tone error)
        dict(u0=0.003, du=0.002, fu=3.0, noise_db=0),
    ]
    if QUICK:
        cases = cases[:3]
    t0 = time.time()
    R = Parallel(n_jobs=min(NJOBS, 3))(
        delayed(run)(c, s) for c in cases for s in range(3 if "noise_db" in c else 1)
    )
    json.dump(R, open(out("r6_tony_jalowe.json"), "w"))
    print("gotowe", len(R), round(time.time() - t0), "s")
    import pandas as pd

    d = pd.DataFrame(R)
    pd.set_option("display.width", 250)
    g = d.drop(columns="seed").groupby("case", sort=False).median().T
    g.round(4).to_csv(out("r6_tab1_tony_jalowe.csv"))
    print(g.round(2).to_string())
