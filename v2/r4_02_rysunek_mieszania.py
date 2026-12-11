import numpy as np
from config_v2 import wykres
from plot_style import apply_style, panel_letter, plt

def rysuj_mieszanie(d4):
    apply_style()
    MC4 = {
        "EMD (sift)": "#9e9ac8",
        "mask sift": "#bcbddc",
        "mask sift (mask 1.6 f_hi, a priori)": "#807dba",
        "iterated mask sift": "#54278f",
        "EEMD": "#fdae6b",
        "CEEMDAN": "#e6550d",
        "fixed filter (oracle)": "#636363",
    }
    f, ax = plt.subplots(1, 3, figsize=(8.4, 3.0), gridspec_kw=dict(wspace=0.79))
    for k, (snr, ttl) in enumerate(
        [(None, "Dwa tony, bez szumu (a = 1)"), (20, "Dwa tony, SNR 20 dB")]
    ):
        a = ax[k]
        sub = d4[
            (d4.test == "two_tone")
            & ((d4.snr.isna()) if snr is None else (d4.snr == snr))
            & (d4.a == 1.0)
        ]
        for m, c in MC4.items():
            g = sub[sub.method == m].groupby("rho").err_hi.median()
            if len(g):
                a.plot(
                    g.index,
                    g.values,
                    "-o",
                    ms=2.5,
                    lw=1.2 if m == "iterated mask sift" else 0.8,
                    color=c,
                    label=m.replace("fixed filter (oracle)", "Filtr odniesienia"),
                )
        a.axhline(0.1, color="0.6", lw=0.5, ls=":")
        a.set_xlabel("ρ = f_lo / f_hi")
        a.set_title(ttl)
        a.set_ylim(-0.03, 1.08)
        panel_letter(a, "ab"[k])
    ax[0].set_ylabel("błąd separacji tonu wysokiego")
    a = ax[2]
    it = d4[d4.test == "intermittent"].set_index("method")
    it = it.loc[[m for m in MC4 if m in it.index]]
    y = np.arange(len(it))
    a.barh(y - 0.2, it.err_hi, 0.38, color=[MC4[m] for m in it.index])
    a.barh(y + 0.2, it.err_lo, 0.38, color=[MC4[m] for m in it.index], alpha=0.45)
    for i, (m, r) in enumerate(it.iterrows()):
        a.text(
            max(r.err_hi, 0) + 0.02, i - 0.2, f"{r.err_hi:.3f}", va="center", fontsize=5
        )
    a.set_yticks(y)
    a.set_yticklabels(
        [
            str(i)
            .replace(" (mask 1.6 f_hi, a priori)", " (a priori)")
            .replace("fixed filter (oracle)", "Filtr odniesienia")
            for i in it.index
        ],
        fontsize=5.5,
    )
    a.invert_yaxis()
    a.set_xlabel("błąd rekonstrukcji\n(ciemne: impulsy, jasne: ton)", fontsize=7)
    a.set_title("Przerywalność")
    panel_letter(a, "c")
    h, l = ax[0].get_legend_handles_labels()
    f.legend(
        h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.45, -0.12)
    )
    f.savefig(wykres("r4_wykres2_mode_mixing.png"), bbox_inches="tight")
    plt.close(f)
