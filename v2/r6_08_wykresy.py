import json

import numpy as np
import pandas as pd
from matplotlib.colors import AsinhNorm

from config_v2 import out, wykres
from plot_style import annotated_matrix, apply_diagnostic_style, plt


def case_label(raw):
    params = json.loads(raw)
    if params["du"] == 0:
        return "Stały poziom"
    if "noise_db" in params:
        level = f"{params['noise_db']:g}".replace("-", "−")
        return f"Zmiany {params['fu']:g} Hz\n+ szum ({level} dB)"
    return f"Zmiany {params['fu']:g} Hz".replace(".", ",")


def main():
    table = pd.read_csv(out("r6_tab1_tony_jalowe.csv"), index_col=0)
    methods = {
        "Hilbert IF, band-pass (no EMD)": "Filtr pasmowy i Hilbert",
        "HHT: EMD (sift)": "HHT z klasyczną EMD",
        "HHT: mask sift": "HHT z Mask Sift",
        **{f"STFT ridge, {n} ms": f"STFT: maksimum widma, okno {n} ms"
           for n in (1, 2, 4, 8, 16)},
    }
    labels = [methods.get(method, method) for method in table.index]
    apply_diagnostic_style()
    fig, axis = plt.subplots(figsize=(12, 5.8), layout="constrained")
    norm = AsinhNorm(linear_width=.01, vmin=0, vmax=max(.01, np.nanmax(table.to_numpy())))
    image = annotated_matrix(axis, table, [case_label(x) for x in table.columns],
                             labels, cmap="viridis_r", norm=norm, digits=3)
    axis.set_title("Ton jałowy modulatora ΣΔ: błąd śledzenia częstotliwości")
    axis.set_xlabel("Pobudzenie modulatora (poziom szumu podano względem poziomu błędu)")
    fig.colorbar(image, ax=axis, label="Mediana względnego błędu [%], skala nieliniowa")
    fig.savefig(wykres("r6_wykres1_tony_jalowe.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
