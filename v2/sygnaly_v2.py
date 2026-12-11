import numpy as np
import scipy.signal as sig
import soundfile as sf
import numba
import os
from config_v2 import FS, DUR, BASE, MUSIC_FILES
import os


def load_signals(seed=0):
    N = int(DUR * FS)
    t = np.arange(N) / FS
    rng = np.random.default_rng(seed)
    S = {}
    env = 0.5 * (1 + np.sin(2 * np.pi * 2 * t))
    S["Sine_100Hz_Mod"] = 0.8 * env * np.sin(2 * np.pi * 100 * t)
    n = rng.standard_normal(N)
    b, a = sig.butter(4, 4000 / (FS / 2))
    n = sig.filtfilt(b, a, n)
    n /= np.max(np.abs(n))
    S["Noise_Mod"] = 0.8 * env * n
    files = [(n, os.path.join(BASE, f)) for n, f in MUSIC_FILES]
    for name, p in files:
        d, fs = sf.read(p)
        if d.ndim > 1:
            d = d[:, 0]
        d = sig.resample_poly(d, FS, fs)[:N]
        d = d / np.max(np.abs(d)) * 0.8
        S[name] = d
    return S


def pcm(x, bits, dither, rng):
    q = 2.0 / 2**bits
    xin = (
        x + (rng.uniform(-0.5, 0.5, len(x)) + rng.uniform(-0.5, 0.5, len(x))) * q
        if dither
        else x
    )
    y = np.clip(np.round(xin / q) * q, -1, 1)
    g = np.dot(y, x) / np.dot(x, x)
    return y - g * x, x


def albrecht(M):
    A = [
        2.151527506679809e-001,
        3.731348357785249e-001,
        2.424243358446660e-001,
        1.166907592689211e-001,
        4.077422105878731e-002,
        1.000904500852923e-002,
        1.639806917362033e-003,
        1.651660820997142e-004,
        8.884663168541479e-006,
        1.938617116029048e-007,
        8.482485599330470e-010,
    ]
    n = np.arange(M)
    w = np.zeros(M)
    for p, Ap in enumerate(A):
        w += (-1) ** p * Ap * np.cos(p * 2 * np.pi * n / (M - 1))
    return w
