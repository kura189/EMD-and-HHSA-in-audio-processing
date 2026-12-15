import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
    )
import numpy as np
import pandas as pd
import scipy.signal as sig
from config_v2 import out, wykres, QUICK, FS
import sdm_v2 as C
from plot_style import apply_style, panel_letter, plt

apply_style()
LEV = (2, 3, 5, 9, 17)
ORD = (2, 3, 4, 5)
msa = pd.DataFrame(
    [[C.msa(o, l) for l in LEV] for o in ORD],
    index=[f"rząd {o}" for o in ORD],
    columns=[f"{l} poz." for l in LEV],
).round(3)
msa.to_csv(out("r3_tab1_msa.csv"))
print(msa.to_string())
rows = []
t = np.arange(int((0.25 if QUICK else 0.5) * FS)) / FS
A = np.array([0.05, 0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95])
for o, l in [(2, 2), (3, 2), (3, 17)]:
    for a in A:
        e, xd, info = C.sdm(a * np.sin(2 * np.pi * 997 * t), o, l)
        snr = (
            np.nan
            if e is None
            else 10
            * np.log10(np.mean(xd[2400:-2400] ** 2) / np.mean(e[2400:-2400] ** 2))
        )
        rows.append(
            dict(order=o, levels=l, amplitude=a, SNR_dB=snr, stable=e is not None)
        )
snr = pd.DataFrame(rows)
snr.round(2).to_csv(out("r3_tab2_snr.csv"), index=False)
nt = []
for o in ORD:
    N, D = C.synth_ntf(o, 64, 1.5)
    w, H = sig.freqz(N, D, 8192)
    r = dict(
        order=o,
        Hinf=float(np.abs(H).max()),
        zeros_angle_rel_band=np.round(np.angle(np.roots(N)) / (np.pi / 64), 4).tolist(),
        poles_abs=np.round(np.abs(np.roots(D)), 4).tolist(),
    )
    try:
        import deltasigma as ds

        z, p, k = ds.synthesizeNTF(o, 64, 1, 1.5, 0)
        r.update(
            ds_zeros_angle_rel_band=np.round(np.angle(z) / (np.pi / 64), 4).tolist(),
            ds_poles_abs=np.round(np.abs(p), 4).tolist(),
        )
    except Exception as ex:
        r.update(deltasigma="niedostępna (" + type(ex).__name__ + ")")
    nt.append(r)
pd.DataFrame(nt).to_csv(out("r3_tab3_ntf.csv"), index=False)
from r3_01_rysunki_walidacji import rysuj_walidacje

rysuj_walidacje(snr)
print("zapisano r3_wykres1, r3_tab1-3")
