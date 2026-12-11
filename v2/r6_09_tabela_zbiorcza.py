import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
) 
import json
import os
import numpy as np
import pandas as pd
from config_v2 import out

if hasattr(_s.stdout, "reconfigure"):
    _s.stdout.reconfigure(encoding="utf-8")


def L(name, kind="csv", **kw):
    p = out(name)
    if not os.path.exists(p):
        return None
    if kind == "csv":
        return pd.read_csv(p, **kw)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


rows = []


def add(zad, skrypt, klas, emd_, werdykt):
    rows.append(
        {
            "Zadanie": zad,
            "Skrypt": skrypt,
            "Najlepsza metoda klasyczna": klas,
            "Najlepsza metoda z rodziny EMD/HHSA": emd_,
            "Werdykt": werdykt,
        }
    )


miss = lambda s: f"brak - uruchom {s}"
# 1 noise modulation, PCM/SDM
R = L("r5_analiza.json", "json")
if R:
    a = [o.get("r__A_student_EMD", np.nan) for o in R]
    b = [o["r__B_noEMD_1k"] for o in R]
    ok = np.isfinite(a)
    xa = [o[f"r__FB_{s['band']}"] for o in R for s in o["emd_vs_fb"]]
    ya = [o[f"r__EMD48_IMF{s['imf']}"] for o in R for s in o["emd_vs_fb"]]
    add(
        "Modulacja szumu PCM / SDM rzędu 2-3 (obwiednie)",
        "r5_02",
        f"bank oktawowy / |Hilbert| bez EMD; zgodność z EMD r = {np.corrcoef(np.array(a)[ok], np.array(b)[ok])[0,1]:.2f} (1 kHz)",
        f"IMF k vs pasmo k: r = {np.corrcoef(xa, ya)[0,1]:.2f} (n = {len(xa)})",
        "równoważne - EMD działa jak bank filtrów",
    )
else:
    add("Modulacja szumu PCM / SDM", "r5_02", miss("r5_01, r5_02"), "", "")
d = L("r5_tab6_wielobit.csv")
add(
    "SDM rzędu 3-5, 2-17 poziomów",
    "r5_06",
    "bank oktawowy" if d is not None else miss("r5_06"),
    (
        f"mediana max|r|(EMD) - max|r|(bank) = {(d.max_abs_r_EMD - d.max_abs_r_FB).median():+.3f} (n = {len(d)})"
        if d is not None
        else ""
    ),
    "równoważne" if d is not None else "",
)
d = L("r4_trudne_GT.json", "json")
if d:
    d = pd.DataFrame(d)
    m = d.groupby("test").mean(numeric_only=True)
    for t in m.index:
        if t.startswith("T1"):
            continue
        kl = m.loc[
            t, [c for c in m.columns if not c.startswith(("EMD", "HHT", "seed"))]
        ]
        em = m.loc[t, [c for c in m.columns if c.startswith(("EMD", "HHT"))]]
        add(
            f"Obwiednia GT: {t}",
            "r4_03",
            f"{kl.idxmax()}: r = {kl.max():.2f}",
            f"{em.idxmax()}: r = {em.max():.2f}",
            "klasyczna lepsza" if kl.max() > em.max() + 0.02 else "porównywalne",
        )
else:
    add("Trudne testy GT", "r4_03", miss("r4_03"), "", "")
d = L("r5_tab5_tempo_AM.csv")
if d is not None:
    for cond, g in d.groupby("cond"):
        st = g[[c for c in g.columns if c.startswith("STFT")]].median()
        hh = g["HHSA (2nd-layer EMD)"].median()
        add(
            f"Tempo AM ({cond})",
            "r5_05",
            f"{st.idxmin()}: mediana {st.min():.2f} Hz",
            f"HHSA: mediana {hh:.2f} Hz",
            "klasyczna lepsza" if st.min() < hh else "HHSA lepsza",
        )
else:
    add("Tempo AM", "r5_05", miss("r5_05"), "", "")
d = L("r5_tab4_hhsa_2Hz.csv")
if d is not None:
    q = d[(d.sygnal == "Noise_Mod") & (d.konfiguracja == "SDM_O3_L2_MSA-6dB")]
    k = d[(d.sygnal == "Noise_Mod") & (d.konfiguracja == "Quant_10b_TPDF")]
    if len(q):
        fo, hh = float(q.Fourier_2Hz_dB.iloc[0]), float(q.HHSA_2Hz_dB.iloc[0])
        kt = (
            f"; kontrola TPDF: {float(k.Fourier_2Hz_dB.iloc[0]):.1f} / {float(k.HHSA_2Hz_dB.iloc[0]):.1f} dB"
            if len(k)
            else ""
        )
        wer = (
            "obie wykrywają (równoważne)"
            if (fo > 6 and hh > 6)
            else (
                "tylko Fourier"
                if fo > 6
                else ("tylko HHSA" if hh > 6 else "żadna nie wykrywa")
            )
        )
        add(
            "Wykrycie AM 2 Hz w szumie SDM rzędu 3 (Noise_Mod)",
            "r5_04",
            f"widmo modulacji Fouriera: prążek {fo:.1f} dB",
            f"HHSA: prążek {hh:.1f} dB{kt}",
            wer,
        )
d = L("r6_tab1_tony_jalowe.csv", index_col=0)
if d is not None:
    st = d.loc[[i for i in d.index if i.startswith("STFT")]].min(0).median()
    hh = d.loc[[i for i in d.index if i.startswith("HHT")]].min(0).median()
    add(
        "IF tonów jałowych SDM",
        "r6_01",
        f"grzbiet STFT: mediana {st:.3f} %",
        f"HHT: mediana {hh:.2f} %",
        "klasyczna lepsza" if st < hh else "HHT lepsza",
    )
else:
    add("IF tonów jałowych SDM", "r6_01", miss("r6_01"), "", "")
d = L("r4_mode_mixing.json", "json")
if d:
    d = pd.DataFrame(d)
    tt = d[(d.test == "two_tone") & (d.snr.isna()) & (d.a == 1.0)]
    sep = tt[tt.err_hi < 0.1].groupby("method").rho.max()
    it = d[d.test == "intermittent"].set_index("method").err_hi
    add(
        "Dwa bliskie tony (granica separacji ρ, błąd < 10 %)",
        "r4_02",
        f"filtr stały (oracle): ρ ≤ {sep.get('fixed filter (oracle)', np.nan)}",
        f"EMD: ρ ≤ {sep.get('EMD (sift)', np.nan)}; iterated mask sift: ρ ≤ {sep.get('iterated mask sift', np.nan)}",
        "granica separacji zależna od wariantu EMD i warunków testu",
    )
    add(
        "Składowe przerywane (mode mixing)",
        "r4_02",
        f"filtr stały (oracle): {it.get('fixed filter (oracle)', np.nan):.3f}",
        f"iterated mask sift: {it.get('iterated mask sift', np.nan):.3f}; EMD: {it.get('EMD (sift)', np.nan):.3f}",
        "iterated mask sift ≫ EMD (zaleta wewnątrz rodziny)",
    )
d = L("r4_tab1_benchmark_powtorzony.csv")
if d is not None:
    g = d[d.test == "Ground_Truth_AM"].set_index("method").r_mean
    add(
        "Benchmark Ground Truth AM (30 realizacji)",
        "r4_01",
        f"|Hilbert(e)|+LPF bez EMD: r = {g.get('NO EMD: |hilbert(e)| + LPF50', np.nan):.3f}",
        f"iterated mask sift: r = {g.get('iterated_mask_sift', np.nan):.3f}",
        "bez EMD lepsze",
    )
T = pd.DataFrame(rows)
T.to_csv(out("r6_tab0_zbiorcza.csv"), index=False, encoding="utf-8-sig")
with open(out("r6_tab0_zbiorcza.md"), "w", encoding="utf-8") as f:
    f.write("| " + " | ".join(T.columns) + " |\n|" + "---|" * len(T.columns) + "\n")
    for r in T.itertuples(index=False):
        f.write("| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |\n")
with open(out("r6_tab0_zbiorcza.md"), encoding="utf-8") as f:
    print(f.read())
