"""
Warstwa 1: mask sift błędu przy 48 kHz -> IA każdego IMF; 
Warstwa 2: mask sift IA każdego IMF (48 kHz) -> IF i IA przy 500 Hz (anti-aliased);
Odpowiednik klasyczny: pasmo oktawowe -> obwiednia -> PSD Welcha.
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
import os
import time
from config_v2 import out, wykres, NJOBS, QUICK
from joblib import Parallel, delayed

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
FS = 48000
FE = 500
AMB = np.logspace(np.log10(0.5), np.log10(100), 41)  # AM-frequency bins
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


def env_dec(a):  # 48k envelope -> 500 Hz (anti-aliased)
    return sig.resample_poly(a, 1, 96)


def hhsa(e):
    imf = emd.sift.mask_sift(e, max_imfs=8)
    _, IF, _ = emd.spectra.frequency_transform(imf, FS, "nht")
    _, _, IA = emd.spectra.frequency_transform(imf, FS, "hilbert")
    rows = []
    car = []
    for j in range(imf.shape[1]):
        a = env_dec(IA[:, j])
        a = a[FE:-FE]
        m = np.mean(a)
        imf2 = emd.sift.mask_sift(a, max_imfs=7)
        _, IF2, IA2 = emd.spectra.frequency_transform(imf2, FE, "nht")
        h, _ = np.histogram(IF2.ravel(), AMB, weights=(IA2**2).ravel() / len(a))
        rows.append(h / m**2)
        car.append(np.median(IF[:, j]))
    return np.array(rows), np.array(car)


def fourier_ms(e):
    rows = []
    car = []
    for lo, hi in BANDS:
        s = sig.butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
        a = env_dec(np.abs(sig.hilbert(sig.sosfiltfilt(s, e))))[FE:-FE]
        m = np.mean(a)
        f, P = sig.welch(a - m, FE, nperseg=8 * FE)
        h = np.interp(np.sqrt(AMB[:-1] * AMB[1:]), f, P) * np.diff(
            AMB
        )
        rows.append(h / m**2)
        car.append(np.sqrt(lo * hi))
    return np.array(rows), np.array(car)


def job(sname, cfg):
    d = np.load(os.path.join(out("bledy"), f"{sname}__{cfg}.npz"))
    e = d["e"]
    x = d["x"]
    H, hc = hhsa(e)
    F, fc = fourier_ms(e)
    out_ = dict(H=H, hc=hc, F=F, fc=fc, amb=AMB)
    if cfg == "Quant_10b_TPDF":
        Hx, hxc = hhsa(x)
        Fx, fxc = fourier_ms(x)
        out_.update(Hx=Hx, hxc=hxc, Fx=Fx, fxc=fxc)
    np.savez(os.path.join(out("hhsa"), f"{sname}__{cfg}.npz"), **out_)
    return sname, cfg


def prominence_db(P, car, amb, f0=2.0, cmin=1000.0):
    c = np.sqrt(amb[:-1] * amb[1:])
    k = np.argmin(np.abs(np.log(c / f0)))
    far = (c < f0 / 1.6) | (c > f0 * 1.6)
    v = [
        10 * np.log10(P[j, k] / np.median(P[j, far]))
        for j in range(P.shape[0])
        if car[j] >= cmin and np.all(P[j] > 0)
    ]
    return float(np.max(v)) if v else np.nan


CFGS = ["Quant_10b_TPDF", "Quant_8b_NoDith", "SDM_O2_L2", "SDM_O3_L2_MSA-6dB"]
def rysuj_mapy():
    from plot_style import apply_style, plt

    apply_style()
    cs = [
        c
        for c in CFGS
        if os.path.exists(os.path.join(out("hhsa"), f"Noise_Mod__{c}.npz"))
    ]
    if cs:
        F_, ax = plt.subplots(
            2, len(cs), figsize=(1.9 * len(cs) + 0.8, 3.6), squeeze=False, sharex=True
        )
        for k, c_ in enumerate(cs):
            d = np.load(os.path.join(out("hhsa"), f"Noise_Mod__{c_}.npz"))
            for r, (P, car, lab) in enumerate(
                [
                    (d["H"], d["hc"], "HHSA: nośna (IF IMF) [Hz]"),
                    (d["F"], d["fc"], "Fourier: środek pasma [Hz]"),
                ]
            ):
                o = np.argsort(car)
                Z = 10 * np.log10(np.maximum(P[o], 1e-12))
                Z -= np.nanmax(Z)
                a = ax[r, k]
                m = a.pcolormesh(
                    np.sqrt(AMB[:-1] * AMB[1:]),
                    np.arange(len(o)),
                    Z,
                    vmin=-40,
                    vmax=0,
                    shading="nearest",
                    cmap="magma",
                )
                a.set_xscale("log")
                a.axvline(2, color="c", lw=0.6, ls="--")
                a.set_yticks(range(len(o)))
                a.set_yticklabels([f"{v:.0f}" for v in car[o]], fontsize=5)
                if k == 0:
                    a.set_ylabel(lab, fontsize=6)
                if r == 0:
                    a.set_title(c_, fontsize=7)
                if r == 1:
                    a.set_xlabel("częstotliwość AM [Hz]")
        F_.colorbar(
            m,
            ax=ax.ravel().tolist(),
            fraction=0.03,
            pad=0.02,
            label="moc AM [dB wzgl. max]",
        )
        F_.savefig(wykres("r5_wykres3_hhsa_vs_fourier.png"), bbox_inches="tight")
        plt.close(F_)


if __name__ == "__main__":
    import pandas as pd
    from plot_style import apply_style, panel_letter, plt

    os.makedirs(out("hhsa"), exist_ok=True)
    t = time.time()
    jobs = [
        (s, c)
        for s in ["Noise_Mod", "Sine_100Hz_Mod", "Music", "Music_19"]
        for c in CFGS
        if os.path.exists(os.path.join(out("bledy"), f"{s}__{c}.npz"))
    ]
    todo = [
        j
        for j in jobs
        if not os.path.exists(os.path.join(out("hhsa"), f"{j[0]}__{j[1]}.npz"))
    ]
    Parallel(n_jobs=NJOBS)(delayed(job)(*j) for j in todo)
    print("HHSA policzone:", len(jobs), "przypadków", round(time.time() - t), "s")
    rows = []
    for s_, c_ in jobs:
        if s_ not in {"Noise_Mod", "Sine_100Hz_Mod"}:
            continue  # Miara 2 Hz dotyczy wyłącznie zadanej modulacji.
        d = np.load(os.path.join(out("hhsa"), f"{s_}__{c_}.npz"))
        rows.append(
            dict(
                sygnal=s_,
                konfiguracja=c_,
                HHSA_2Hz_dB=prominence_db(d["H"], d["hc"], AMB),
                Fourier_2Hz_dB=prominence_db(d["F"], d["fc"], AMB),
            )
        )
        if "Hx" in d:
            rows.append(
                dict(
                    sygnal=s_,
                    konfiguracja="sygnał x (kontrola)",
                    HHSA_2Hz_dB=prominence_db(d["Hx"], d["hxc"], AMB),
                    Fourier_2Hz_dB=prominence_db(d["Fx"], d["fxc"], AMB),
                )
            )
    T = pd.DataFrame(rows).round(1)
    T.to_csv(out("r5_tab4_hhsa_2Hz.csv"), index=False)
    print(T.to_string(index=False))
    rysuj_mapy()
