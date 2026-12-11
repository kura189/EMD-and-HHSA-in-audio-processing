import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
)
import os
import json
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from config_v2 import out, NJOBS, QUICK
from sygnaly_v2 import load_signals, pcm
import sdm_v2 as C

D = out("bledy")
os.makedirs(D, exist_ok=True)
MSA3 = None
CFG = [  # (nazwa, typ, parametry)
    ("Quant_8b_NoDith", "pcm", dict(bits=8, dither=False)),
    ("Quant_10b_NoDith", "pcm", dict(bits=10, dither=False)),
    ("Quant_10b_TPDF", "pcm", dict(bits=10, dither=True)),
    ("Quant_12b_NoDith", "pcm", dict(bits=12, dither=False)),
    (
        "SDM_O2_L2",
        "sdm",
        dict(order=2, nlev=2, peak=0.8),
    ),
    (
        "SDM_O3_L2_0.8FS",
        "sdm",
        dict(order=3, nlev=2, peak=0.8),
    ),
    ("SDM_O3_L2_MSA-1dB", "sdm", dict(order=3, nlev=2, rel_db=-1)),
    ("SDM_O3_L2_MSA-6dB", "sdm", dict(order=3, nlev=2, rel_db=-6)),
]
if QUICK:
    CFG = [
        c
        for c in CFG
        if c[0]
        in (
            "Quant_10b_TPDF",
            "Quant_8b_NoDith",
            "SDM_O2_L2",
            "SDM_O3_L2_0.8FS",
            "SDM_O3_L2_MSA-6dB",
        )
    ]


def job(sname, x, name, typ, p, seed):
    rng = np.random.default_rng(seed)
    info = {}
    if typ == "pcm":
        e, xa = pcm(x, p["bits"], p["dither"], rng)
        stable = True
    else:
        peak = (
            p["peak"]
            if "peak" in p
            else C.msa(p["order"], p["nlev"]) * 10 ** (p["rel_db"] / 20)
        )
        e, xa, info = C.sdm(x, p["order"], p["nlev"], amp=peak / np.max(np.abs(x)))
        stable = info["stable"]
        if not stable:
            return dict(
                signal=sname,
                config=name,
                stable=False,
                peak=float(peak),
                wmax=float(info["wmax"]),
            )
        info["peak"] = float(peak)
    e = e[100:]
    xa = xa[100:]
    np.savez(os.path.join(D, f"{sname}__{name}.npz"), e=e, x=xa)
    return dict(
        signal=sname,
        config=name,
        stable=bool(stable),
        peak=info.get("peak", np.nan),
        wmax=float(info.get("wmax", np.nan)),
        e_rms_dBFS=float(10 * np.log10(np.mean(e**2) + 1e-30)),
    )


if __name__ == "__main__":
    t0 = time.time()
    S = load_signals()
    jobs = [
        (s, x, n, t, p, 100 * i + j)
        for i, (s, x) in enumerate(S.items())
        for j, (n, t, p) in enumerate(CFG)
    ]
    R = Parallel(n_jobs=NJOBS)(delayed(job)(*j) for j in jobs)
    df = pd.DataFrame(R)
    df.to_csv(out("r5_indeks_bledow.csv"), index=False)
    print(df.pivot(index="signal", columns="config", values="stable").to_string())
    print("gotowe", len(R), "przypadków,", round(time.time() - t0), "s")
