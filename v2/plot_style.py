from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def apply_style():
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "figure.dpi": 100,
            "axes.titlelocation": "left",
        }
    )


def panel_letter(ax, letter):
    ax.text(
        -0.12,
        1.06,
        letter,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
        ha="right",
    )

def register_liberation_sans():
    from matplotlib import font_manager

    font = Path(__file__).resolve().parent / "fonts" / "LiberationSans-Regular.ttf"
    font_manager.fontManager.addfont(font)


def apply_diagnostic_style():
    apply_style()
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.titlelocation": "left", "figure.titlesize": 14,
    })


def correlation_panels(titles, methods, values, filename, *, xlabel=None, note=None):
    import numpy as np

    with plt.rc_context():
        apply_diagnostic_style()
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True,
                                 sharey=True, layout="constrained")
        for axis, title, panel in zip(axes.flat, titles, values):
            for i, raw in enumerate(panel):
                series = np.asarray(raw)
                series = series[np.isfinite(series)]
                if series.size == 0:
                    continue
                color = "#08776f" if not methods[i].startswith(("EMD", "HHT", "Mask", "Iterated")) else "#6851a2"
                axis.scatter(series, i + np.linspace(-.17, .17, series.size),
                             s=13, color=color, alpha=.65, edgecolors="none")
                axis.vlines(series.mean(), i - .29, i + .29, color="#242424", lw=1.2)
            axis.set_title(title)
            axis.set_xlim(-1.02, 1.02)
            axis.set_xticks([-1, -.5, 0, .5, 1])
            axis.axvline(0, color=".55", ls=":", lw=.8)
            axis.grid(axis="x", alpha=.2)
            axis.tick_params(labelbottom=True)
        axes[0, 0].set_yticks(range(len(methods)), methods)
        axes[0, 0].set_ylim(len(methods)-.5, -.5)
        fig.supxlabel((xlabel or "Korelacja Pearsona (punkty: pojedyncze próby, kreska: średnia)")
                       + (f"\n{note}" if note else ""))
        fig.savefig(filename)
        plt.close(fig)


def annotated_matrix(axis, values, xlabels, ylabels, *, cmap, norm, digits=2):
    import numpy as np

    matrix = np.ma.masked_invalid(np.asarray(values, dtype=float))
    cmap = plt.get_cmap(cmap).with_extremes(bad="#e7e9ed")
    image = axis.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
    axis.set_xticks(range(len(xlabels)), xlabels)
    axis.set_yticks(range(len(ylabels)), ylabels)
    axis.tick_params(length=0)
    for (i, j), value in np.ndenumerate(matrix.data):
        if not np.isfinite(value):
            label, ink = "—", "#333333"
        else:
            label = f"{value:.{digits}f}".replace(".", ",")
            rgba = cmap(norm(value))
            ink = "#171717" if sum(a*b for a,b in zip(rgba[:3], (.213,.715,.072))) > .52 else "white"
        axis.text(j, i, label, ha="center", va="center", color=ink, fontsize=9)
    return image
