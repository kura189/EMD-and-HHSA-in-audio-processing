import numpy as np
import scipy.signal as sig
from matplotlib.ticker import FuncFormatter
from config_v2 import FS, wykres
import sdm_v2 as C
from plot_style import apply_style, panel_letter, plt

def rysuj_walidacje(snr):
    apply_style()
    ORD = (2, 3, 4, 5)
    f, ax = plt.subplots(1, 3, figsize=(8.7, 3.15))
    plt.subplots_adjust(wspace=.48, bottom=.26)
    a = ax[0]
    for o, c in zip(ORD, ["#fdd0a2", "#fdae6b", "#e6550d", "#a63603"]):
        N, D = C.synth_ntf(o, 64, 1.5)
        w, H = sig.freqz(N, D, 2**15, fs=FS * 64)
        a.semilogx(w[1:], 20 * np.log10(np.abs(H[1:])), color=c, lw=1, label=f"rząd {o}")
    a.axvline(20000, color="0.5", ls=":", lw=0.6)
    a.set_xlim(100, FS * 32)
    a.set_ylim(-200, 10)
    a.set_xlabel("Częstotliwość [Hz]")
    a.set_ylabel("|NTF| [dB]")
    a.set_title("NTF, OSR = 64, H∞ = 1,5")
    a.legend(frameon=False)
    a = ax[1]
    for (o, l), g in snr.groupby(["order", "levels"]):
        a.plot(g.amplitude, g.SNR_dB, "-o", ms=2.5, lw=1, label=f"rząd {o}, {l} poz.")
    a.axvline(0.8, color="k", ls="--", lw=0.6)
    a.annotate("0,8 FS",xy=(.8,.11),xycoords=("data","axes fraction"),xytext=(-4,0),textcoords="offset points",ha="right",fontsize=7)
    a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: ("%g"%x).replace(".",",")))
    a.set_xlabel("Amplituda sinusa [FS]")
    a.set_ylabel("SNR w paśmie 20 kHz [dB]")
    a.set_title("SNR a amplituda")
    a.legend(frameon=False, fontsize=6,loc="upper center", bbox_to_anchor=(0.5,-.25))
    a = ax[2]
    r1, r2, h1, h2 = C.decimator(64)
    fs0 = FS * 64
    fs1 = fs0 / 16
    w, H1 = sig.freqz(h1, worN=2**17, fs=fs0)
    w2, H2 = sig.freqz(h2, worN=2**15, fs=fs1)
    m = w <= 96000
    Hn = 20 * np.log10(np.abs(H1[m]) + 1e-20) + np.interp(
        w[m], w2, 20 * np.log10(np.abs(H2) + 1e-20)
    )
    M = 2049
    hs = sig.firwin(M, 1.0 / 64, window="boxcar") * C.albrecht(M)
    hs /= hs.sum()
    ws, Hs = sig.freqz(hs, worN=2**17, fs=fs0)
    a.plot(
        ws[ws <= 96000] / 1000,
        np.maximum(20 * np.log10(np.abs(Hs[ws <= 96000]) + 1e-20), -320),
        color="#e6550d",
        lw=1,
        label="FIR jednostopniowy (2049 współczynników)",
    )
    a.plot(
        w[m] / 1000,
        np.maximum(Hn, -320),
        color="#3182bd",
        lw=1,
        label="FIR dwustopniowy (okna Albrechta)",
    )
    a.axvspan(20, 24, color="0.9", lw=0)
    a.set_xlim(0, 60)
    a.set_xlabel("Częstotliwość [kHz]")
    a.set_ylabel("Wzmocnienie [dB]")
    a.set_title("Decymator 3,072 MHz → 48 kHz")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -.25), fontsize=6.5)
    for i, a in enumerate(ax):
        panel_letter(a, "abc"[i])
    f.savefig(wykres("r3_wykres1_walidacja.png"), bbox_inches="tight")
    plt.close(f)
