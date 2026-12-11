import numpy as np
import scipy.signal as sig
import numba
from numpy.polynomial import legendre

FS = 48000
from sygnaly_v2 import albrecht, load_signals, pcm, FS, DUR


def synth_ntf(order, osr, hinf=1.5, opt=True):
    wb = np.pi / osr
    if opt and order > 1:
        r = legendre.legroots(
            [0] * order + [1]
        )  # optimal zeros = Legendre roots * band edge
    else:
        r = np.zeros(order)
    zeros = np.exp(1j * r * wb)
    w = np.linspace(0, np.pi, 4096)
    zz = np.exp(1j * w)

    def hmax(wc):
        _, p, _ = sig.butter(order, wc, "highpass", output="zpk")
        H = np.prod(zz[:, None] - zeros[None, :], 1) / np.prod(
            zz[:, None] - p[None, :], 1
        )
        return np.abs(H).max(), p

    lo, hi = 1e-5, 0.999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        h, _ = hmax(mid)
        if h > hinf:
            hi = mid
        else:
            lo = mid
    _, p = hmax(lo)
    return np.real(np.poly(zeros)), np.real(np.poly(p))


@numba.njit(cache=True)
def _sdm_ef(u, c, d, nlev, wlim):
    n = len(u)
    order = len(d) - 1
    step = 2.0 / (nlev - 1)
    v = np.empty(n)
    eh = np.zeros(order + 1)
    sh = np.zeros(order + 1)
    wmax = 0.0
    for i in range(n):
        s = 0.0
        for k in range(1, order + 1):
            s += c[k] * eh[k - 1] - d[k] * sh[k - 1]
        w = u[i] + s
        aw = abs(w)
        if aw > wmax:
            wmax = aw
        if aw > wlim:  # diverged -> stop (unstable)
            v[i:] = np.nan
            return v, wmax
        k = np.floor((w + 1.0) / step + 0.5)
        if k < 0:
            k = 0
        if k > nlev - 1:
            k = nlev - 1
        vi = -1.0 + step * k
        e = vi - w
        for k2 in range(order, 0, -1):
            eh[k2] = eh[k2 - 1]
            sh[k2] = sh[k2 - 1]
        eh[0] = e
        sh[0] = s
        v[i] = vi
    return v, wmax


def albrecht_lowpass(M, fc, fs):
    n = np.arange(M) - (M - 1) / 2
    h = 2 * fc / fs * np.sinc(2 * fc / fs * n) * albrecht(M)
    return h / np.sum(h)


_DEC = {}


def decimator(osr):
    """
    2-stage: x16 (3.072 MHz->192 kHz) then x(osr/16) (->48 kHz). Albrecht-windowed sinc
    FIRs.
    Stage1: pass 20 kHz, stop >= 168 kHz (aliases into 0-24 kHz). Stage2: pass 20 kHz,
    stop >= 24 kHz.
    """
    if osr not in _DEC:
        r1 = 16
        r2 = osr // r1
        fs0 = FS * osr
        fs1 = fs0 / r1
        h1 = albrecht_lowpass(511, 0.5 * (20000 + fs1 - 24000), fs0)
        h2 = albrecht_lowpass(1201 if r2 == 4 else 1201, 22000, fs1)
        _DEC[osr] = (r1, r2, h1, h2)
    return _DEC[osr]


def decimate(v, osr):
    r1, r2, h1, h2 = decimator(osr)
    y = sig.upfirdn(h1, v, 1, r1)[(len(h1) - 1) // 2 // r1 :]
    y = sig.upfirdn(h2, y, 1, r2)[(len(h2) - 1) // 2 // r2 :]
    return y


def sdm(x, order, nlev=2, osr=64, hinf=1.5, amp=1.0):
    N, D = synth_ntf(order, osr, hinf)
    c = N - D
    xu = sig.resample_poly(x * amp, osr, 1)
    v, wmax = _sdm_ef(xu, c, D, nlev, 1e3)
    stable = not np.isnan(v).any()
    if not stable:
        return None, None, dict(stable=False, wmax=wmax)
    yd = decimate(v, osr)
    xd = decimate(xu, osr)
    L = len(x)
    yd = yd[:L]
    xd = xd[:L]
    g = np.dot(yd, xd) / np.dot(xd, xd)
    return yd - g * xd, xd, dict(stable=True, wmax=wmax, gain=g)


def msa(order, nlev, osr=64, hinf=1.5, f=997.0, dur=0.25, seed=0):
    """
    Max stable sine amplitude (dB re FS): bisection on amplitude, stability = bounded
    quantizer input
    (|w| < nlev+2 levels) for a sine at f over dur seconds at OSR rate.
    """
    N, D = synth_ntf(order, osr, hinf)
    c = N - D
    fs0 = FS * osr
    t = np.arange(int(dur * fs0)) / fs0

    def ok(a):
        _, wmax = _sdm_ef(a * np.sin(2 * np.pi * f * t), c, D, nlev, 1e3)
        return (
            wmax < 1.0 + 2 * (2.0 / (nlev - 1)) + 1.0
        )  # generous bound; divergence -> >>

    lo, hi = 0.0, 1.0
    if ok(1.0):
        return 1.0
    for _ in range(14):
        m = 0.5 * (lo + hi)
        if ok(m):
            lo = m
        else:
            hi = m
    return lo
