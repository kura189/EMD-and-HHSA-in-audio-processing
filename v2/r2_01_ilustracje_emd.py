from pathlib import Path
from config_v2 import WYKRESY

import emd
import matplotlib
import numpy as np
from scipy.signal import find_peaks

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

DIRECTORY = Path(WYKRESY)
DIRECTORY.mkdir(parents=True, exist_ok=True)
BLUE = "#20618a"
TEAL = "#006f64"
ORANGE = "#985221"
INK = "#263747"
GRAY = "#657584"
GRID = "#d9e2e8"


def decimal_comma(value, _):
    return f"{value:g}".replace("-", "−").replace(".", ",")


def axes_style(axes, bounds, ylim):
    for axis in axes:
        axis.set(xlim=bounds, ylim=ylim)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(GRID)
        axis.axhline(0, color=GRID, lw=.7, zorder=0)
        axis.grid(axis="x", color=GRID, lw=.5)
        axis.tick_params(length=2.7, color=GRAY, labelcolor=INK, labelsize=8, pad=2)
        axis.xaxis.set_major_formatter(FuncFormatter(decimal_comma))
        axis.yaxis.set_major_formatter(FuncFormatter(decimal_comma))
        axis.yaxis.set_major_locator(MaxNLocator(3))
    axes[-1].set_xlabel("Czas [s]", color=INK)


def save(figure, name):
    figure.savefig(DIRECTORY / name, facecolor="white", metadata={"CreationDate": None})
    plt.close(figure)


def decomposition_and_sifting():
    fs = 512
    time = np.arange(2 * fs) / fs
    fast = (.40 + .14 * np.cos(2 * np.pi * .85 * time)) * np.sin(2 * np.pi * 25 * time)
    slow = .60 * np.sin(2 * np.pi * 3.3 * time)
    signal = fast + slow + .38 * (time - 1)

    components = emd.sift.sift(signal, max_imfs=2)[:, :2]
    assert components.shape == (len(signal), 2)
    residual = signal - components.sum(axis=1)
    assert np.allclose(components.sum(axis=1) + residual, signal)
    assert np.corrcoef(components[:, 0], fast)[0, 1] > .95
    assert np.corrcoef(components[:, 1], slow)[0, 1] > .95

    figure, axes = plt.subplots(4, 1, sharex=True, figsize=(6.7, 3.65), layout="constrained")
    labels = ["Sygnał wejściowy", "IMF 1 · szybka oscylacja", "IMF 2 · wolniejsza oscylacja", "Reszta · trend"]
    for axis, values, label, color in zip(axes, [signal, *components.T, residual], labels, [INK, BLUE, TEAL, ORANGE]):
        axis.plot(time, values, color=color, lw=1.0)
        axis.set_title(label, loc="left", fontsize=9.4, fontweight="bold", color=color, pad=3)
    axes_style(axes, (0, 2), (-1.45, 1.45))
    figure.supylabel("Amplituda [j.u.]", fontsize=9, color=INK)
    save(figure, "emd_rozklad.pdf")

    upper = emd.sift.interp_envelope(signal, mode="upper")
    lower = emd.sift.interp_envelope(signal, mode="lower")
    mean = (upper + lower) / 2
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(6.7, 3.3), layout="constrained")
    top, bottom = axes
    top.set_title("(a) Ekstrema i interpolowane obwiednie", loc="left", fontsize=9.4, fontweight="bold")
    bottom.set_title("(b) Przebieg po odjęciu średniej obwiedni", loc="left", fontsize=9.4, fontweight="bold")
    top.plot(time, signal, color=INK, lw=1.05, label="$x(t)$")
    top.plot(time, upper, color=BLUE, lw=1.25, label="Górna obwiednia")
    top.plot(time, lower, color=TEAL, lw=1.25, label="Dolna obwiednia")
    top.plot(time, mean, color=ORANGE, lw=1.20, ls="--", label="Średnia $m(t)$")
    for polarity, color, marker in [(1, BLUE, "o"), (-1, TEAL, "s")]:
        peaks, _ = find_peaks(polarity * signal)
        top.scatter(time[peaks], signal[peaks], s=11, color=color, marker=marker, zorder=4)
    top.legend(loc="upper center", bbox_to_anchor=(.5, 1.00), ncol=4, frameon=False, fontsize=8)
    bottom.plot(time, signal - mean, color=BLUE, lw=1.2)
    axes_style(axes, (.17, .53), (-1.5, 1.5))
    figure.supylabel("Amplituda [j.u.]", fontsize=9, color=INK)
    save(figure, "emd_sifting.pdf")


def variants():
    fs = 512
    time = np.arange(2 * fs) / fs
    gate = np.zeros_like(time)
    for center in [.48, 1.34]:
        inside = np.abs(time - center) < .23
        gate[inside] = .5 * (1 + np.cos(np.pi * (time[inside] - center) / .23))
    fast = .48 * gate * np.sin(2 * np.pi * 30 * time)
    signal = .72 * np.sin(2 * np.pi * 5 * time) + fast
    methods = [
        ("Klasyczna EMD", emd.sift.sift(signal, max_imfs=2)),
        ("EEMD", emd.sift.ensemble_sift(signal, nensembles=32, ensemble_noise=.18, noise_seed=42, max_imfs=2)),
        ("CEEMDAN", emd.sift.complete_ensemble_sift(signal, nensembles=32, ensemble_noise=.18, noise_seed=42, max_imfs=2)),
        ("Mask Sift", emd.sift.mask_sift(signal, mask_freqs=np.array([30, 5]) / fs, max_imfs=2)),
        ("Iterated Mask Sift", emd.sift.iterated_mask_sift(signal, mask_0=np.array([30, 5]) / fs, sample_rate=fs, max_imfs=2, seed=42)),
    ]
    assert all(comp.ndim == 2 and comp.shape[0] == len(signal) and np.isfinite(comp).all() for _, comp in methods)
    figure, axes = plt.subplots(6, 1, sharex=True, figsize=(6.7, 5.18), layout="constrained")
    axes[0].plot(time, signal, color=INK, lw=.95)
    axes[0].set_title("Wejście · 5 Hz i dwa pakiety oscylacji 30 Hz", loc="left", fontsize=9, fontweight="bold", pad=2)
    for axis, (label, comp) in zip(axes[1:], methods):
        axis.plot(time, fast, color=ORANGE, lw=.95, ls="--", zorder=3, label="Składowa 30 Hz we wzorcu")
        axis.plot(time, comp[:, 0], color=BLUE, lw=1.0, label="Pierwsza IMF")
        axis.set_title(label, loc="left", fontsize=9, fontweight="bold", pad=2)
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", fontsize=8.5, ncol=2, frameon=False)
    axes_style(axes, (0, 2), (-1.35, 1.35))
    figure.supylabel("Amplituda [j.u.]", fontsize=9, color=INK)
    save(figure, "emd_warianty_porownanie.pdf")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    decomposition_and_sifting()
    variants()
