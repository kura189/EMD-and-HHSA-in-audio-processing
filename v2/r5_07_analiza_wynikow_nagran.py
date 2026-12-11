import csv
import json
from pathlib import Path
from config_v2 import OUT, WYKRESY, QUICK
from plot_style import register_liberation_sans

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


DATA = Path(OUT)
CHARTS = Path(WYKRESY)

NAVY, TEAL, AMBER, GRAY = "#13263a", "#08776f", "#a86f28", "#94a6b5"
register_liberation_sans()
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 9,
    "axes.labelcolor": NAVY, "text.color": NAVY,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.titleweight": "normal", "savefig.dpi": 210,
    "axes.edgecolor": "#687a88", "grid.color": "#d9e3e8",
})


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (DATA / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pl_number(value, digits=2):
    if abs(value) < .5 * 10 ** -digits:
        value = 0
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def decimals(axis, digits=1, which="y"):
    formatter = FuncFormatter(lambda value, position: pl_number(value, digits))
    getattr(axis, f"{which}axis").set_major_formatter(formatter)


def save(fig, name):
    fig.savefig(CHARTS / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


summary = read_csv("r5_podsumowanie.csv")
analysis = json.loads((DATA / "r5_analiza.json").read_text())
cfg = "SDM_O3_L2_MSA-6dB"
music = sorted((row for row in summary if row["signal"].startswith("Music") and row["config"] == cfg),
               key=lambda row: row["signal"])
assert len(music) == (2 if QUICK else 7)
aliases = {"Music": "x_analyze.wav"}
aliases.update({f"Music_{k}": f"x_analyze{k}.wav" for k in range(15, 21)})

envelopes = []
stft = []
for row in music:
    envelopes.append({"signal": row["signal"], "file": aliases[row["signal"]], "config": cfg,
                      **{key: float(row[key]) for key in ["r_A_student_EMD", "r_B_noEMD_1k", "sim_EMD_vs_noEMD_1k"]}})
    stft.append({"signal": row["signal"], "file": aliases[row["signal"]], "config": cfg,
                 **{key: float(row[key]) for key in ["STFT_rho_20-500", "STFT_rho_10000-20000",
                          "STFT_depth_dB_20-500", "STFT_depth_dB_10000-20000"]}})
write_csv("r5_tab7_nagrania_obwiednie.csv", envelopes)
write_csv("r5_tab8_nagrania_stft.csv", stft)

benchmark = read_csv("r4_benchmark_powtorzony_surowe.csv")
methods = [
    ("NO EMD: |hilbert(e)| + LPF50", "Hilbert i filtr dolnoprzepustowy"),
    ("NO EMD: e^2 + LPF50 (power)", "Wygładzony kwadrat błędu"),
    ("NO EMD: BP 250-490 Hz + Hilbert", "Filtr pasmowy i Hilbert"),
    ("iterated_mask_sift", "Iterated Mask Sift"),
    ("mask_sift", "Mask Sift"), ("emd.sift", "Klasyczna EMD"),
]
panels = [
    ("Null_Test", "r", "a) Próba zerowa"),
    ("Ground_Truth_AM", "r", "b) Zadana modulacja 5 Hz"),
    ("Mode_Mixing_Challenge", "r", "c) Dwa tony\nKorelacja z obwiednią wejścia"),
    ("Mode_Mixing_Challenge", "r_vs_true_env", "d) Dwa tony\nKorelacja z obwiednią modulacji"),
]
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.45), sharey=True)
for axis, (test, field, title) in zip(axes.flat, panels):
    values = [[float(row[field]) for row in benchmark if row["test"] == test and row["method"] == method]
              for method, label in methods]
    axis.boxplot(values, orientation="horizontal", widths=.58,
                 patch_artist=True, boxprops={"facecolor": "#dceee9", "edgecolor": TEAL},
                 medianprops={"color": NAVY}, flierprops={"markersize": 2})
    axis.set_title(title, fontsize=9)
    axis.set_yticks(range(1, 7), [label for method, label in methods], fontsize=8)
    axis.set_ylim(6.6, .4)
    axis.set_xlabel("Korelacja Pearsona")
    axis.grid(axis="x", alpha=.6)
    decimals(axis, 2, "x")
fig.tight_layout(w_pad=1.2)
save(fig, "r4_wykres1_benchmark_powtorzony.png")

am_summary = {row["method"]: row for row in read_csv("r4_tab1_benchmark_powtorzony.csv")
              if row["test"] == "Ground_Truth_AM"}
am_order = [methods[0], methods[3], methods[4], methods[1], methods[5], methods[2]]
with plt.rc_context():
    from plot_style import apply_diagnostic_style

    apply_diagnostic_style()
    fig, axis = plt.subplots(figsize=(9, 4.3), layout="constrained")
    means = np.array([float(am_summary[key]["r_mean"]) for key, _ in am_order])
    spread = np.array([float(am_summary[key]["r_sd"]) for key, _ in am_order])
    axis.errorbar(means, np.arange(len(am_order)), xerr=spread,
                  fmt="o", color=TEAL, capsize=4)
    axis.set_yticks(np.arange(len(am_order)), [label for _, label in am_order])
    axis.set_ylim(len(am_order)-.5, -.5)
    axis.set_xlim(min(0, np.nanmin(means - spread) - .03),
                  max(1, np.nanmax(means + spread) + .03))
    axis.set_title("Zadana modulacja 5 Hz: korelacja z obwiednią wejścia")
    axis.set_xlabel("Korelacja Pearsona (punkt: średnia, kreska: ±1 odchylenie standardowe)")
    axis.grid(axis="x", alpha=.3)
    decimals(axis, 1, "x")
    save(fig, "r4_srednie_korelacje_opisy_naukowe.png")

colors = ["#a86f28", "#5b83a8", "#83915b", "#606b7c", "#af6d80", "#08776f", "#8d7c9d", "#686868"]
configs = sorted({row["config"] for row in summary})
config_colors = dict(zip(configs, colors))
fig, axes = plt.subplots(2, 1, figsize=(6.6, 6.4))
for config in configs:
    group = [row for row in summary if row["config"] == config]
    axes[0].scatter([float(row["r_B_noEMD_1k"]) for row in group],
                    [float(row["r_A_student_EMD"]) for row in group],
                    s=17, color=config_colors[config], label=config, edgecolors="none")
paired_x, paired_y = [], []
for row in analysis:
    for pair in row["emd_vs_fb"]:
        paired_x.append(row[f"r__FB_{pair['band']}"])
        paired_y.append(row[f"r__EMD48_IMF{pair['imf']}"])
axes[1].scatter(paired_x, paired_y, s=6, color=TEAL, alpha=.5, edgecolors="none")
for axis in axes:
    axis.plot([-.8, 1], [-.8, 1], "--", color="#87939e", lw=.8)
    axis.set(xlim=(-.8, 1.02), ylim=(-.8, 1.02))
    axis.set_xticks(np.arange(-.8, 1.01, .2))
    axis.set_yticks(np.arange(-.8, 1.01, .2))
    decimals(axis, 1); decimals(axis, 1, "x")
    axis.grid(alpha=.4)
axes[0].set_title(f"a) Analiza przy 1 kHz (n = {len(summary)})")
axes[0].set_xlabel("Korelacja, Hilbert bez EMD")
axes[0].set_ylabel("Korelacja, Iterated Mask Sift")
axes[1].set_title(f"b) Pary IMF i pasm przy 48 kHz (n = {len(paired_x)})")
axes[1].set_xlabel("Korelacja, bank filtrów")
axes[1].set_ylabel("Korelacja, IMF")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
           bbox_to_anchor=(.51, -.01), frameon=False, fontsize=7)
fig.tight_layout(rect=(0, .17, 1, 1), h_pad=1.8)
save(fig, "r5_wykres1_emd_vs_bez_emd.png")

fig, axes = plt.subplots(2, 1, figsize=(6.8, 6.1))
x = np.arange(len(stft))
axes[0].bar(x - .18, [row["STFT_rho_20-500"] for row in stft], .35, color=TEAL, label="20–500 Hz")
axes[0].bar(x + .18, [row["STFT_rho_10000-20000"] for row in stft], .35, color=AMBER, label="10–20 kHz")
axes[0].set_xticks(x, [row["signal"] for row in stft], rotation=25, ha="right", fontsize=8.5)
axes[0].set_ylim(-.8, 1)
axes[0].set_yticks(np.arange(-.8, 1.01, .2))
axes[0].set_ylabel("Korelacja rang Spearmana")
axes[0].set_title("a) Zależność poziomów dla siedmiu nagrań" if len(stft) == 7 else "a) Zależność poziomów w serii skróconej")
axes[0].axhline(0, color="#6c7a82", lw=.7)
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
axes[0].grid(axis="y", alpha=.5)
axes[0].set_axisbelow(True)
decimals(axes[0])
selected = next(row for row in analysis if row["signal"] == "Music_19" and row["config"] == cfg)
curves = []
for band, label, color in [("20-500", "20–500 Hz", TEAL), ("10000-20000", "10–20 kHz", AMBER)]:
    values = np.array(selected["stft_level"][band]["curve"])
    offset = float(np.median(values[:, 1]))
    axes[1].plot(values[:, 0], values[:, 1] - offset, "o-", label=label, color=color, ms=3, lw=1.4)
    for level, noise, count in values:
        curves.append({"signal": "Music_19", "file": aliases["Music_19"], "config": cfg,
                       "band_Hz": band, "input_level_dBFS": level, "noise_level_dBFS": noise,
                       "relative_noise_dB": noise - offset, "frame_count": int(count)})
axes[1].set_title("b) Krzywe poziomu błędu, Music_19")
axes[1].set_xlabel("Poziom wejściowy [dBFS]")
axes[1].set_ylabel("Odchylenie od mediany krzywej [dB]")
axes[1].legend(frameon=False, fontsize=8)
axes[1].grid(alpha=.5)
decimals(axes[1]); decimals(axes[1], 0, "x")
fig.tight_layout(h_pad=1.7)
save(fig, "r5_wykres6_nagrania_stft.png")
write_csv("r5_nagranie19_krzywe_stft.csv", curves)

stats = {
    "config": cfg, "music_files": aliases, "envelopes": envelopes, "stft": stft,
    "curves": curves,
    "median_music_correlation_A": float(np.median([r["r_A_student_EMD"] for r in envelopes])),
    "median_music_correlation_B": float(np.median([r["r_B_noEMD_1k"] for r in envelopes])),
    "median_music_similarity": float(np.median([r["sim_EMD_vs_noEMD_1k"] for r in envelopes])),
    "median_music_STFT_low": float(np.median([r["STFT_rho_20-500"] for r in stft])),
    "median_music_STFT_high": float(np.median([r["STFT_rho_10000-20000"] for r in stft])),
    "separation": read_csv("r4_tab3_przerywalnosc.csv"),
    "runtime": [r for r in read_csv("r4_tab5_czasy.csv") if r["fs"] == "48000"],
}
(DATA / "audio_results.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
print(f"Zapisano wykresy i tabele dla {len(music)} nagrań.")

