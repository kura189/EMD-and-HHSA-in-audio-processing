import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

def rysuj_stft(rows, destination):
    cases = [
        ("Quant_10b_TPDF", "PCM z TPDF"),
        ("SDM_O2_L2", "SDM 2. rzędu"),
        ("SDM_O3_L2_MSA-6dB", "SDM 3. rzędu\n6 dB poniżej MSA"),
        ("SDM_O3_L2_MSA-1dB", "SDM 3. rzędu\n1 dB poniżej MSA"),
    ]
    cases = [case for case in cases if case[0] in rows]
    low = [float(rows[key]["STFT_rho_20-500"]) for key, _ in cases]
    high = [float(rows[key]["STFT_rho_10000-20000"]) for key, _ in cases]
    width, height = 1747, 893
    dpi = 160
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    x = np.arange(len(cases))
    bar_width = 0.37
    ax.bar(x - bar_width / 2, low, width=bar_width, label="20–500 Hz")
    ax.bar(x + bar_width / 2, high, width=bar_width, label="10–20 kHz")
    ax.set_xticks(x, [label for _, label in cases])
    ax.set_ylim(-0.52, 0.82)
    ax.set_yticks(np.arange(-0.4, 0.81, 0.2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}".replace(".", ",").replace("-", "−")))
    ax.set_ylabel("Współczynnik korelacji rang Spearmana")
    ax.set_title("Korelacja poziomu szumu z poziomem sygnału wejściowego")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.legend(loc="upper left")
    fig.tight_layout(pad=1.05)
    fig.savefig(destination)
    plt.close(fig)
