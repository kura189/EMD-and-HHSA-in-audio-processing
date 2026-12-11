"""
Konfiguracja wspólna skryptów v2.
Uruchamiaj skrypty z katalogu v2/:   python r5_01_generuj_bledy.py
Tryb szybki (test działania, krótkie sygnały, mało powtórzeń):   QUICK=1 python ...
Liczba procesów:   NJOBS=4 python ...   (uwaga na RAM: EMD przy 48 kHz/20 s ~1-2 GB na
proces)
"""

import os

V2 = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(V2)  # (pliki x_analyze*.wav)
OUT = os.environ.get("EMD_WYNIKI", os.path.join(V2, "wyniki"))
WYKRESY = os.environ.get("EMD_WYKRESY", os.path.join(V2, "wykresy"))
os.makedirs(OUT, exist_ok=True)
os.makedirs(WYKRESY, exist_ok=True)
QUICK = os.environ.get("QUICK", "0") == "1"
NJOBS = int(os.environ.get("NJOBS", "4"))
FS = 48000
DUR = 8.0 if QUICK else 20.0  # długość sygnałów w eksperymentach rozdziału 5 [s]
MUSIC_FILES = [("Music", "x_analyze.wav")] + [
    (f"Music_{k}", f"x_analyze{k}.wav") for k in (15, 16, 17, 18, 19, 20)
]
if QUICK:
    MUSIC_FILES = [item for item in MUSIC_FILES if item[0] in {"Music", "Music_19"}]


def out(name):
    return os.path.join(OUT, name)


def wykres(name):
    return os.path.join(WYKRESY, name)
