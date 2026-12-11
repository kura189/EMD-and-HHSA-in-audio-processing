import csv
import json
from pathlib import Path
from config_v2 import OUT, WYKRESY
from plot_style import register_liberation_sans

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

DATA = Path(OUT)
CHARTS = Path(WYKRESY)
SIGNALS = ("Music", "Music_19")
CONFIGS = ("Quant_10b_TPDF", "Quant_8b_NoDith", "SDM_O2_L2", "SDM_O3_L2_MSA-6dB")
PCM, SDM = CONFIGS[0], CONFIGS[-1]
BANDS = [(78, 156), (156, 312), (312, 625), (625, 1250),
         (1250, 2500), (2500, 5000), (5000, 10000), (10000, 20000)]
NAVY, TEAL, GRAY = "#13263a", "#08776f", "#8495a4"


def relative_modulation_rms(power):
    power = np.asarray(power, dtype=float)
    if power.ndim != 2 or not np.all(np.isfinite(power)) or np.any(power < 0):
        raise ValueError("Wymagana skończona, nieujemna macierz mocy pasmowej.")
    return np.sqrt(power.sum(axis=1))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pl(value, digits=1):
    if abs(value) < 0.5 * 10**(-digits):
        value = 0.0
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def main():
    analysis = json.loads((DATA / "r5_analiza.json").read_text())
    by_case = {(r["signal"], r["config"]): r for r in analysis}
    rows, spectral_rows, cases = [], [], {}
    for signal in SIGNALS:
        with np.load(DATA / "hhsa" / f"{signal}__{PCM}.npz") as stored:
            original = stored["Fx"].copy()
            pcm = stored["F"].copy()
            centres = stored["fxc"].copy()
            edges = stored["amb"].copy()
        order = np.argsort(centres)
        centres = centres[order]
        original, pcm = original[order], pcm[order]
        mx, mpcm = relative_modulation_rms(original), relative_modulation_rms(pcm)
        assert np.allclose(centres, [np.sqrt(lo * hi) for lo, hi in BANDS])
        assert len(edges) == 41 and np.isclose(edges[0], .5) and np.isclose(edges[-1], 100)
        cases[signal] = {"input": original, "edges": edges}
        for config in CONFIGS:
            with np.load(DATA / "hhsa" / f"{signal}__{config}.npz") as stored:
                assert np.array_equal(stored["amb"], edges)
                assert np.allclose(stored["fc"][order], centres)
                power = stored["F"][order].copy()
            cases[signal][config] = power
            me = relative_modulation_rms(power)
            result, control = by_case[signal, config], by_case[signal, PCM]
            for b, (lo, hi) in enumerate(BANDS):
                key = f"FB_{lo}-{hi}"
                rows.append({
                    "signal": signal, "file": "x_analyze.wav" if signal == "Music" else "x_analyze19.wav",
                    "config": config, "audio_band_low_Hz": lo, "audio_band_high_Hz": hi,
                    "AM_low_Hz": float(edges[0]), "AM_high_Hz": float(edges[-1]),
                    "m_input": float(mx[b]), "m_error_PCM_TPDF": float(mpcm[b]),
                    "m_error": float(me[b]),
                    "relative_AM_power_vs_PCM_dB": float(20 * np.log10(me[b] / mpcm[b])),
                    "r_error_with_full_input_envelope_LPF50": result[f"r__{key}"],
                    "r_PCM_with_full_input_envelope_LPF50": control[f"r__{key}"],
                    "p_circular_surrogate_unadjusted": result[f"p_surr__{key}"],
                })
        for name in ("input", *CONFIGS):
            for b, (lo, hi) in enumerate(BANDS):
                for k in range(len(edges) - 1):
                    spectral_rows.append({"signal": signal, "analysed_signal": name,
                        "audio_band_low_Hz": lo, "audio_band_high_Hz": hi,
                        "AM_low_Hz": float(edges[k]), "AM_high_Hz": float(edges[k+1]),
                        "normalized_bin_power": float(cases[signal][name][b, k]),
                        "normalized_PSD_per_Hz": float(cases[signal][name][b, k] / np.diff(edges)[k])})
    write_csv(DATA / "r5_tab9_nagrania_modulacja_szerokopasmowa.csv", rows)
    write_csv(DATA / "r5_nagrania_widma_modulacji.csv", spectral_rows)
    # Correlations for all seven recordings supplement the two complete PSD cases.
    all_correlations = []
    for signal in sorted({r["signal"] for r in analysis if r["signal"].startswith("Music")}):
        for config in CONFIGS:
            result = by_case.get((signal, config))
            if result is None:
                continue
            for lo, hi in BANDS:
                key = f"FB_{lo}-{hi}"
                all_correlations.append({"signal": signal, "config": config,
                    "audio_band_low_Hz": lo, "audio_band_high_Hz": hi,
                    "r_with_full_input_envelope_LPF50": result[f"r__{key}"],
                    "p_circular_surrogate_unadjusted": result[f"p_surr__{key}"]})
    write_csv(DATA / "r5_nagrania_korelacje_pasmowe.csv", all_correlations)
    register_liberation_sans()
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9,
        "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": "#687a88",
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#d9e3e8",
        "savefig.dpi": 230})
    # Same PSD normalization for input and introduced errors; no per-map maximum.
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.7), sharex=True, sharey=True)
    for col, signal in enumerate(SIGNALS):
        edges = cases[signal]["edges"]
        for line, band_index in enumerate([0, 7]):
            axis = axes[line, col]
            for name, label, color, style in [("input", "Wejście x", GRAY, "-"),
                    (PCM, "Błąd PCM + TPDF", TEAL, "--"), (SDM, "Błąd ΣΔ", NAVY, "-")]:
                axis.plot(np.sqrt(edges[:-1] * edges[1:]),
                    cases[signal][name][band_index] / np.diff(edges),
                    label=label, color=color, ls=style, lw=1.25)
            lo, hi = BANDS[band_index]
            axis.set_title(f"{signal}, pasmo {lo}–{hi} Hz", fontsize=9.5)
            axis.set(xscale="log", yscale="log", xlim=(.5, 100))
            axis.grid(alpha=.45)
            axis.set_xticks([.5, 1, 5, 10, 50, 100], ["0,5", "1", "5", "10", "50", "100"])
            if col == 0: axis.set_ylabel("Znormalizowana PSD obwiedni [1/Hz]")
            if line == 1: axis.set_xlabel("Częstotliwość modulacji [Hz]")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .07, 1, 1), h_pad=1.7)
    fig.savefig(CHARTS / "r5_wykres7_nagrania_widma_szerokopasmowe.png", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.1), sharex=True)
    for row_index, signal in enumerate(SIGNALS):
        group = [r for r in rows if r["signal"] == signal and r["config"] == SDM]
        x = np.arange(8)
        for offset, field, label, color in [(-.26, "m_input", "Wejście x", GRAY),
                (0, "m_error_PCM_TPDF", "Błąd PCM + TPDF", TEAL), (.26, "m_error", "Błąd ΣΔ", NAVY)]:
            axes[row_index, 0].bar(x + offset, [r[field] for r in group], .25, label=label, color=color)
        axis = axes[row_index, 0]
        axis.set_title(f"{signal}: siła zmian obwiedni")
        axis.set_ylabel(r"$m_{\mathrm{rms}}$, 0,5–100 Hz")
        axis.set_ylim(0, 2.5)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: pl(v)))
        axis = axes[row_index, 1]
        for field, label, color, marker in [
            ("r_PCM_with_full_input_envelope_LPF50", "Błąd PCM + TPDF", TEAL, "s"),
            ("r_error_with_full_input_envelope_LPF50", "Błąd ΣΔ", NAVY, "o")]:
            axis.plot(x, [r[field] for r in group], marker=marker, ms=3.5, lw=1.3, label=label, color=color)
        axis.axhline(0, color=GRAY, lw=.7)
        axis.set_title(f"{signal}: związek zmian z muzyką")
        axis.set_ylabel("Korelacja obwiedni r (LPF 50 Hz)")
        axis.set_ylim(-.6, 1)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: pl(v)))
        for axis in axes[row_index]:
            axis.grid(axis="y", alpha=.5)
            axis.set_axisbelow(True)
            axis.set_xticks(x, [f"{lo}–{hi}" for lo, hi in BANDS], rotation=65, ha="right", fontsize=8)
            if row_index == 1: axis.set_xlabel("Pasmo akustyczne [Hz]")
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
    axes[0, 1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout(h_pad=1.6, w_pad=1.4)
    fig.savefig(CHARTS / "r5_wykres8_nagrania_miara_i_korelacja.png", bbox_inches="tight")
    plt.close(fig)
    metadata = {"method": "relative envelope RMS, modulation band 0.5–100 Hz",
        "scope": "Original input x and introduced aligned error e=y-g*x (least-squares gain g), not full output y",
        "correlation_reference": "full-input Hilbert envelope, resampled to 1 kHz, LPF50, trimmed 1 s at each end",
        "source": "Gomersall et al., 2016, DOI 10.1016/j.heares.2015.12.013; band-limited adaptation",
        "records": rows, "spectral_rows": len(spectral_rows), "correlation_rows": len(all_correlations)}
    (DATA / "music_modulation_results.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"Zapisano {len(rows)} miar, {len(spectral_rows)} punktów widm i {len(all_correlations)} korelacji.")


if __name__ == "__main__":
    main()

