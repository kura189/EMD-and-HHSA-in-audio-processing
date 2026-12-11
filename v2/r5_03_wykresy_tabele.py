import json
import os
import sys as _s

import numpy as np
import pandas as pd
import scipy.signal as sig

_s.path.insert(
    0, os.path.dirname(os.path.abspath(__file__))
) 

from config_v2 import out, wykres
from plot_style import plt

R = json.load(open(out("r5_analiza.json")))
df = pd.read_csv(out("r5_podsumowanie.csv"))
BANDS = [
    "10000-20000",
    "5000-10000",
    "2500-5000",
    "1250-2500",
    "625-1250",
    "312-625",
    "156-312",
    "78-156",
]
music = sorted(s for s in df.signal.unique() if s.startswith("Music"))
cfgs = [
    c
    for c in [
        "Quant_10b_TPDF",
        "Quant_10b_NoDith",
        "Quant_8b_NoDith",
        "SDM_O2_L2",
        "SDM_O3_L2_MSA-6dB",
        "SDM_O3_L2_MSA-1dB",
        "SDM_O3_L2_0.8FS",
    ]
    if c in df.config.unique()
]
COL = dict(
    zip(
        ("Quant_10b_TPDF", "Quant_10b_NoDith", "Quant_8b_NoDith", "SDM_O2_L2",
         "SDM_O3_L2_MSA-6dB", "SDM_O3_L2_MSA-1dB", "SDM_O3_L2_0.8FS"),
        [
            "#7f7f7f",
            "#9ecae1",
            "#3182bd",
            "#e6550d",
            "#756bb1",
            "#9e9ac8",
            "#bcbddc",
        ],
    )
)


# ---------------- tables ----------------

t1 = (
    df.groupby("config")[
        [
            "r_A_student_EMD",
            "r_B_noEMD_1k",
            "sim_EMD_vs_noEMD_1k",
            "EMDvsFB_env_sim_median",
            "max_abs_r_FB",
            "max_abs_r_EMD",
        ]
    ]
    .median()
    .round(3)
)
t1.to_csv(out("r5_tab1_emd_vs_bez_emd.csv"))

rows = []
for c in cfgs:
    d = df[(df.config == c) & df.signal.isin(music)]
    rows.append(
        dict(
            config=c,
            n=len(d),
            **{
                f"{t}<0.05 {m}": (d[f"{t}_{m}"] < 0.05).mean()
                for t in ("p_ar", "p_neff")
                for m in ("A_student_EMD", "D_wideband_48k", "FB_10000-20000")
            },
        )
    )
pd.DataFrame(rows).round(2).to_csv(out("r5_tab2_istotnosc.csv"), index=False)
df.groupby("config")[[c for c in df.columns if c.startswith("STFT_")]].median().round(
    2
).to_csv(out("r5_tab3_stft.csv"))


# Wykresy dodatkowe. Pliki tabel powyżej zachowują dotychczasowy format.
from matplotlib.colors import Normalize
from plot_style import annotated_matrix, apply_diagnostic_style

apply_diagnostic_style()
labels = {
    "Quant_10b_TPDF": "PCM 10 bitów + dither",
    "Quant_10b_NoDith": "PCM 10 bitów",
    "Quant_8b_NoDith": "PCM 8 bitów",
    "Quant_12b_NoDith": "PCM 12 bitów",
    "SDM_O2_L2": "ΣΔ 2. rzędu",
    "SDM_O3_L2_MSA-6dB": "ΣΔ 3. rzędu, MSA − 6 dB",
    "SDM_O3_L2_MSA-1dB": "ΣΔ 3. rzędu, MSA − 1 dB",
    "SDM_O3_L2_0.8FS": "ΣΔ 3. rzędu, 0,8 FS",
}
colors = {name: plt.get_cmap("tab10")(i) for i, name in enumerate(labels)}

f1 = plt.figure(figsize=(13, 9.5), layout="constrained")
g = f1.add_gridspec(3, 2, height_ratios=(1, 1, .23))
axes = [f1.add_subplot(g[i, j]) for i in range(2) for j in range(2)]
key = f1.add_subplot(g[2, :])
key.set_axis_off()

sref = "Music_19" if "Music_19" in df.signal.values else music[0]
a = axes[0]
for c in ("Quant_10b_TPDF", "SDM_O2_L2", "SDM_O3_L2_MSA-6dB"):
    p = os.path.join(out("bledy"), f"{sref}__{c}.npz")
    if os.path.exists(p):
        with np.load(p) as stored:
            e = stored["e"]
        f, power = sig.welch(e, 48000, nperseg=min(8192, len(e)))
        a.semilogx(f[1:], 10*np.log10(np.maximum(power[1:], np.finfo(float).tiny)),
                   color=colors[c], label=labels[c])
a.axvspan(10, 500, color="#f5cf65", alpha=.35, lw=0,
          label="Pasmo do 500 Hz po decymacji")
a.set(xlim=(10, 24000), xlabel="Częstotliwość [Hz]",
      ylabel="Gęstość widmowa mocy błędu [dB/Hz]")
a.set_title(f"a) Widmo błędu · {sref}")
a.legend(loc="lower right", framealpha=.95)

a = axes[1]
cs = next(c for c in ("SDM_O3_L2_MSA-6dB", "SDM_O2_L2")
          if os.path.exists(out(f"obwiednie/{sref}__{c}.npz")))
with np.load(out(f"obwiednie/{sref}__{cs}.npz")) as envelopes:
    for name, color, label in (
        ("B_noEMD_1k", "#2b2b2b", "Hilbert, bez EMD"),
        ("C_BP250-490_1k", "#08776f", "Filtr 250–490 Hz i Hilbert"),
        ("A_student_EMD", "#6851a2", "Iterated Mask Sift"),
    ):
        if name in envelopes:
            v = envelopes[name][:6000]
            if np.std(v) > 0:
                a.plot(1 + np.arange(len(v))/1000, (v - v.mean())/v.std(),
                       color=color, lw=.85, alpha=.85, label=label)
a.set(xlabel="Czas [s]", ylabel="Obwiednia błędu [odchylenia standardowe]")
a.set_title(f"b) Obwiednie po decymacji do 1 kHz\n{sref} · {labels[cs]}")
a.legend(loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False, ncol=2)

a = axes[2]
for c, group in df.groupby("config"):
    a.scatter(group.r_B_noEMD_1k, group.r_A_student_EMD, s=22, alpha=.75,
              color=colors.get(c, "#444444"), label=labels.get(c, c))
a.set(xlabel="Korelacja z obwiednią wejścia bez EMD",
      ylabel="Korelacja z obwiednią wejścia po EMD")
a.set_title("c) Porównanie metod po decymacji do 1 kHz")
handles, names = a.get_legend_handles_labels()
key.legend(handles, names, loc="center", ncol=3, frameon=False,
           title="Konfiguracje kwantyzatora w panelu c")

a = axes[3]
pairs = [(record[f"r__FB_{pair['band']}"], record[f"r__EMD48_IMF{pair['imf']}"])
         for record in R for pair in record["emd_vs_fb"]]
a.scatter(*np.asarray(pairs, dtype=float).reshape(-1, 2).T,
          s=14, color="#6851a2", alpha=.5, edgecolors="none")
a.set(xlabel="Korelacja z obwiednią wejścia w paśmie banku filtrów",
      ylabel="Korelacja z obwiednią wejścia dla IMF")
a.set_title("d) Dopasowane pasma i składowe IMF przy 48 kHz")
for axis in axes[2:]:
    axis.plot([-1, 1], [-1, 1], "--", color=".55", lw=.8)
    axis.set(xlim=(-1.02, 1.02), ylim=(-1.02, 1.02))
    axis.grid(alpha=.2)
f1.savefig(wykres("r5_diagnostyka_obwiedni.png"))
plt.close(f1)

f2 = plt.figure(figsize=(14, 9.2), layout="constrained")
g = f2.add_gridspec(2, 2, height_ratios=(1.2, 1))
a = f2.add_subplot(g[0, :])
cases = [c for c in cfgs if c != "SDM_O3_L2_0.8FS"]
keys = ["A_student_EMD", *(f"FB_{b}" for b in reversed(BANDS))]
M = [[np.nanmedian([record[f"r__{k}"] for record in R
                    if record["config"] == c and record["signal"] in music])
      for k in keys] for c in cases]
columns = ["EMD\n0–500"] + [b.replace("-", "–") for b in reversed(BANDS)]
im = annotated_matrix(a, M, columns, [labels[c] for c in cases],
                      cmap="RdBu_r", norm=Normalize(-1, 1))
a.axvline(.5, color="#333333", lw=1)
a.set_xlabel("Pasmo błędu [Hz] · pierwsza kolumna: EMD, pozostałe: bank filtrów")
a.set_title(f"a) Korelacja obwiedni wejścia i błędu · mediana z {len(music)} nagrań")
f2.colorbar(im, ax=a, label="Korelacja Pearsona")

sn = "Noise_Mod" if any(record["signal"] == "Noise_Mod" for record in R) else music[0]
for k, band in enumerate(("20-500", "10000-20000")):
    a = f2.add_subplot(g[1, k])
    for c in ("Quant_10b_TPDF", "Quant_8b_NoDith", "SDM_O2_L2", "SDM_O3_L2_MSA-6dB"):
        record = next((r for r in R if r["signal"] == sn and r["config"] == c), None)
        if record is None:
            continue
        stats = record["stft_level"][band]
        curve = np.asarray(stats["curve"])
        if curve.size:
            rho = f"{stats['spearman']:.2f}".replace(".", ",")
            a.plot(curve[:, 0], curve[:, 1] - np.median(curve[:, 1]), "o-", ms=3,
                   color=colors[c], label=f"{labels[c]} (ρ = {rho})")
    a.axhline(0, color=".55", lw=.8)
    a.set(xlabel="Poziom wejścia w ramce 50 ms [dBFS]",
          ylabel="Poziom błędu względem mediany [dB]")
    a.set_title(f"{'bc'[k]}) STFT · {band.replace('-', '–')} Hz · {sn}")
    a.grid(alpha=.2)
    if a.lines[:-1]:
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False)
f2.savefig(wykres("r5_wykres2_pasma_stft.png"))
plt.close(f2)
print("Zapisano wykresy diagnostyczne i tabele r5_tab1–3.")
