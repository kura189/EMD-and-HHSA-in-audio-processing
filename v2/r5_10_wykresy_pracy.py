import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from config_v2 import OUT, WYKRESY, FS
from r5_10_rysunek_stft import rysuj_stft


def zapisz(fig, destination, width, height):
    dpi = 190
    fig.set_size_inches(width / dpi, height / dpi)
    fig.tight_layout(pad=1.0)
    fig.savefig(destination, dpi=dpi)
    plt.close(fig)


def rysuj_msa(data, destination):
    msa = pd.read_csv(data / "r3_tab1_msa.csv", index_col=0)
    fig, ax = plt.subplots()
    im = ax.imshow(msa, aspect="auto", vmin=.5, vmax=1)
    for i, row in enumerate(msa.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if value < .7 else "black")
    ax.set_xticks(range(len(msa.columns)), msa.columns)
    ax.set_yticks(range(len(msa)), msa.index)
    ax.set_title("Maksymalna stabilna amplituda w tabeli walidacyjnej")
    fig.colorbar(im, ax=ax, label="Amplituda MSA / FS")
    zapisz(fig, destination, 1406, 817)


def rysuj_czasy(data, destination):
    times = pd.read_csv(data / "r4_tab5_czasy.csv")
    rows = times[times.fs == times.fs.max()].sort_values("seconds")
    fig, ax = plt.subplots()
    ax.barh(rows.method, rows.seconds)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.set_title("Koszt dekompozycji dla jednakowej długości danych")
    ax.set_xlabel(f"Czas wykonania [s] dla 20 s sygnału przy {rows.fs.iloc[0] / 1000:g} kHz")
    zapisz(fig, destination, 1710, 836)


def rysuj_pary(data, destination):
    raw = pd.read_csv(data / "r4_benchmark_powtorzony_surowe.csv")
    pairs = raw[raw.test == "Ground_Truth_AM"].pivot(index="seed", columns="method", values="r")
    no_emd = pairs["NO EMD: |hilbert(e)| + LPF50"]
    emd = pairs["iterated_mask_sift"]
    fig, ax = plt.subplots()
    ax.plot(no_emd.index, no_emd, "o-", label="Bez EMD: |Hilbert(e)| + LPF")
    ax.plot(emd.index, emd, "x-", label="Iterated Mask Sift")
    ax.set_title(f"Porównanie sparowane: średnia różnica = {(no_emd - emd).mean():.3f}")
    ax.set(xlabel="Numer realizacji losowej (seed)", ylabel="Korelacja r")
    ax.grid(alpha=.2)
    ax.legend()
    zapisz(fig, destination, 1520, 893)


def rysuj_wielobit(data, destination):
    rows = pd.read_csv(data / "r5_tab6_wielobit.csv")
    fig, ax = plt.subplots()
    for order, group in rows.groupby("order"):
        ax.scatter(group.max_abs_r_FB, group.max_abs_r_EMD, label=f"Rząd {order}", s=28, alpha=.75)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="równość")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="max |r|: bank filtrów",
           ylabel="max |r|: EMD", title="Przypadki wielobitowe: porównanie miar korelacji")
    ax.grid(alpha=.2)
    ax.legend(loc="lower right")
    zapisz(fig, destination, 1045, 1007)


def rysuj_psd(data, destination):
    # Samodzielny panel o proporcjach i typografii z pracy.
    fig = plt.figure(figsize=(3.25, 2.75), dpi=300)
    ax = fig.add_axes([.190, .162, .742, .710])
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(labelsize=6)
    for config, color in (("Quant_10b_TPDF", "#7f7f7f"), ("SDM_O2_L2", "#e6550d"),
                          ("SDM_O3_L2_MSA-6dB", "#756bb1")):
        with np.load(data / "bledy" / f"Music_19__{config}.npz") as case:
            frequencies, power = welch(case["e"], fs=FS, nperseg=8192)
        ax.semilogx(frequencies[1:], 10 * np.log10(np.maximum(power[1:], np.finfo(float).tiny)), color=color,
                    lw=1, label=config)
    ax.axvspan(1, 500, color="#fee08b", alpha=.5, lw=0)
    ax.set_xlim(10, 24000)
    ax.set_xlabel("Częstotliwość [Hz]", fontsize=8)
    ax.set_ylabel("Widmo błędu [dB/Hz]", fontsize=8)
    ax.set_title("Decymacja do 1 kHz: tylko 0-500 Hz (Music_19)", loc="left", fontsize=7)
    ax.legend(loc="lower right", frameon=False, fontsize=6)
    fig.savefig(destination)
    plt.close(fig)


SCIEZKI_LATEX = {
    "r3_msa.png": "media/media/rId41.png",
    "emd_rozklad.pdf": "rysunki/emd_rozklad.pdf",
    "emd_sifting.pdf": "rysunki/emd_sifting.pdf",
    "emd_warianty_porownanie.pdf": "rysunki/emd_warianty_porownanie.pdf",
    "r4_czasy_dekompozycji.png": "media/media/rId112.png",
    "r3_wykres1_walidacja.png": "v2/wykresy/r3_wykres1_walidacja.png",
    "r4_wykres1_benchmark_powtorzony.png": "media/media/rId132.png",
    "r4_porownanie_sparowane.png": "media/media/rId139.png",
    "r4_wykres2_mode_mixing.png": "media/media/rId145.png",
    "psd_bledu_music19.png": "rysunki/psd_bledu_music19.png",
    "r5_wykres1_emd_vs_bez_emd.png": "media/media/rId160.png",
    "r5_porownanie_wielobitowe.png": "media/media/rId165.png",
    "r5_mediana_korelacji_stft.png": "media/media/rId171.png",
    "r5_wykres3_hhsa_vs_fourier.png": "media/media/rId177.png",
    "r5_wykres6_nagrania_stft.png": "media/media/r5_wykres6_nagrania_stft.png",
    "r5_wykres7_nagrania_widma_szerokopasmowe.png":
        "media/media/r5_wykres7_nagrania_widma_szerokopasmowe.png",
    "r5_wykres8_nagrania_miara_i_korelacja.png":
        "media/media/r5_wykres8_nagrania_miara_i_korelacja.png",
}


def main():
    data = Path(OUT)
    charts = Path(WYKRESY)
    with plt.rc_context(plt.rcParamsDefault):
        rysuj_msa(data, charts / "r3_msa.png")
        rysuj_czasy(data, charts / "r4_czasy_dekompozycji.png")
        rysuj_pary(data, charts / "r4_porownanie_sparowane.png")
        rysuj_wielobit(data, charts / "r5_porownanie_wielobitowe.png")
        rows = pd.read_csv(data / "r5_tab3_stft.csv", index_col=0).to_dict("index")
        rysuj_stft(rows, charts / "r5_mediana_korelacji_stft.png")
        rysuj_psd(data, charts / "psd_bledu_music19.png")

    run = os.environ.get("EMD_KATALOG_URUCHOMIENIA")
    if run is not None:
        for filename, latex_path in SCIEZKI_LATEX.items():
            destination = Path(run) / "rysunki_do_latex" / latex_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(charts / filename, destination)


if __name__ == "__main__":
    main()
