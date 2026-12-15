import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
)
import os
import glob
import json
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from config_v2 import out, wykres, NJOBS, QUICK
from sygnaly_v2 import load_signals
import sdm_v2 as C
import importlib

A = importlib.import_module("r5_02_analiza_obwiedni")
from resumable import run_jobs

D = out("bledy_wielobit")
os.makedirs(D, exist_ok=True)
ORD = (3,) if QUICK else (3, 4, 5)
LEV = (2, 17) if QUICK else (2, 3, 5, 9, 17)


def gen(sname, x, o, nl):
    P = C.msa(o, nl) * 10 ** (-1 / 20)
    e, xa, info = C.sdm(x, o, nl, amp=P / np.max(np.abs(x)))
    name = f"SDM_O{o}_L{nl}"
    if e is None:
        return dict(signal=sname, config=name, stable=False)
    np.savez(os.path.join(D, f"{sname}__{name}.npz"), e=e[100:], x=xa[100:])
    return dict(signal=sname, config=name, stable=True, peak=P)


if __name__ == "__main__":
    t0 = time.time()
    S = load_signals()
    sigs = (
        ["Noise_Mod", "Music"]
        if QUICK
        else ["Noise_Mod", "Music", "Music_18", "Music_19"]
    )
    idx = Parallel(n_jobs=min(NJOBS, 4))(
        delayed(gen)(s, S[s], o, nl) for s in sigs for o in ORD for nl in LEV
    )
    print("niestabilne:", [(d["signal"], d["config"]) for d in idx if not d["stable"]])
    R = run_jobs(
        [
            (os.path.basename(p), A.run, (p,))
            for p in sorted(glob.glob(os.path.join(D, "*.npz")))
        ],
        out("r5_cache_wielobit_v2"),
        NJOBS,
    )
    rows = []
    for o in R:
        fb = [o[f"r__FB_{lo}-{hi}"] for lo, hi in A.BANDS]
        em = [o[f"r__EMD48_IMF{k}"] for k in range(len(o["emd_vs_fb"]))]
        rows.append(
            dict(
                signal=o["signal"],
                config=o["config"],
                order=int(o["config"].split("_")[1][1]),
                levels=int(o["config"].split("L")[1]),
                max_abs_r_FB=float(np.nanmax(np.abs(fb))),
                max_abs_r_EMD=float(np.nanmax(np.abs(em))),
                EMDvsFB_env_sim=float(np.median([s["r_env"] for s in o["emd_vs_fb"]])),
                STFT_depth_dB_20_500=o["stft_level"]["20-500"]["depth_dB"],
                STFT_rho_20_500=o["stft_level"]["20-500"]["spearman"],
            )
        )
    d = pd.DataFrame(rows)
    d.round(4).to_csv(out("r5_tab6_wielobit.csv"), index=False)
    print(
        "mediana max|r| EMD - bank:",
        round((d.max_abs_r_EMD - d.max_abs_r_FB).median(), 3),
    )
    print("gotowe", round(time.time() - t0), "s")
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from plot_style import annotated_matrix, apply_diagnostic_style, plt

    apply_diagnostic_style()
    fig = plt.figure(figsize=(12, 6.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, .2))
    a = fig.add_subplot(grid[0, 0])
    marks = {2: "o", 3: "s", 5: "^", 9: "D", 17: "v"}
    colors = {3: "#286dab", 4: "#ad5c27", 5: "#08776f"}
    for (order, levels), group in d.groupby(["order", "levels"]):
        a.scatter(group.max_abs_r_FB, group.max_abs_r_EMD, marker=marks[levels],
                  color=colors[order], s=36, alpha=.75, edgecolors="white", linewidths=.4)
    a.plot([0, 1], [0, 1], "--", color=".5", lw=.8)
    a.set(xlabel="Największe |r| w banku filtrów", ylabel="Największe |r| wśród IMF",
          xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    a.set_title(f"a) Korelacja obwiedni z wejściem · {len(d)} prób")
    a.grid(alpha=.2)
    handles = [Line2D([], [], marker="o", linestyle="none", color=colors[o],
                      label=f"Rząd {o}") for o in sorted(d.order.unique())]
    handles += [Line2D([], [], marker=marks[n], linestyle="none", color=".3",
                       label=f"{n} poz.") for n in sorted(d.levels.unique())]
    key = fig.add_subplot(grid[1, :])
    key.set_axis_off()
    key.legend(handles=handles, title="Panel a: kolor oznacza rząd, kształt oznacza liczbę poziomów",
               loc="center", ncol=min(8, len(handles)), frameon=False)

    a = fig.add_subplot(grid[0, 1])
    P = d[d.signal.str.startswith("Music")].pivot_table(
        index="order", columns="levels", values="STFT_rho_20_500", aggfunc="median"
    )
    im = annotated_matrix(a, P, P.columns, [f"Rząd {o}" for o in P.index],
                          cmap="RdBu_r", norm=Normalize(-1, 1))
    a.set_xlabel("Liczba poziomów kwantyzatora")
    a.set_title("b) Poziom wejścia a poziom błędu\n20–500 Hz · mediana wyników dla nagrań")
    fig.colorbar(im, ax=a, shrink=.8, label="Korelacja rang Spearmana")
    fig.savefig(wykres("r5_wykres5_wielobit.png"))
    plt.close(fig)
    print("Zapisano r5_wykres5 i tabelę r5_tab6.")
