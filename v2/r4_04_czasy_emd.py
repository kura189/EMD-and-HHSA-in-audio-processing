"""
Czasy obliczeń EMD i jego wariantów dla 20 s sygnału przy 1 kHz i 48 kHz
(1 wątek). Tab. 4.5 r4_tab5_czasy.csv
Uwaga: dla metod kosztownych obliczeniowo zachowano pomiar czasu na jednakowym przedziale 20 s.
"""
import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
)  # katalog v2 na ścieżce importu
import numpy as np
import emd
import time
import logging
import warnings
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
from config_v2 import out, QUICK

rng = np.random.default_rng(0)
R = []
for fs in ((1000,) if QUICK else (1000, 48000)):
    x = rng.standard_normal(int(20 * fs))
    for name, f in [
        ("EMD (sift)", lambda x: emd.sift.sift(x, max_imfs=8)),
        ("mask sift", lambda x: emd.sift.mask_sift(x, max_imfs=8)),
        (
            "iterated mask sift",
            lambda x: emd.sift.iterated_mask_sift(
                x, **{**emd.sift.get_config("iterated_mask_sift"), "max_imfs": 8}
            ),
        ),
        (
            "EEMD, 10 ensembles",
            lambda x: emd.sift.ensemble_sift(
                x, max_imfs=8, nensembles=10, nprocesses=1
            ),
        ),
        (
            "CEEMDAN, 10 ensembles",
            lambda x: emd.sift.complete_ensemble_sift(
                x, max_imfs=8, nensembles=10, nprocesses=1
            ),
        ),
    ]:
        t = time.time()
        f(x)
        R.append(dict(fs=fs, N=len(x), method=name, seconds=round(time.time() - t, 2)))
        print(R[-1], flush=True)
import pandas as pd

pd.DataFrame(R).to_csv(out("r4_tab5_czasy.csv"), index=False)
print("zapisano r4_tab5")
