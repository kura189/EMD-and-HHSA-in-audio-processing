"""Uruchomienie eksperymentów i przygotowanie wykresów z pracy.

Przykłady:
    python uruchom_wszystko.py
    python uruchom_wszystko.py --quick
    python uruchom_wszystko.py --njobs 4
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
SCRIPTS = (
    "v2/r3_01_walidacja_sdm.py",
    "v2/r4_01_benchmark_powtorzony.py",
    "v2/r4_02_mode_mixing.py",
    "v2/r4_03_trudne_GT.py",
    "v2/r4_04_czasy_emd.py",
    "v2/r5_01_generuj_bledy.py",
    "v2/r5_02_analiza_obwiedni.py",
    "v2/r5_03_wykresy_tabele.py",
    "v2/r3_02_testy_istotnosci.py",
    "v2/r5_04_hhsa_vs_widmo_modulacji.py",
    "v2/r5_06_sdm_wielobitowe.py",
    "v2/r5_05_tempo_AM.py",
    "v2/r6_01_tony_jalowe.py",
    "v2/r6_08_wykresy.py",
    "v2/r6_09_tabela_zbiorcza.py",
    "v2/r5_07_analiza_wynikow_nagran.py",
    "v2/r5_08_analiza_modulacji_muzyki.py",
    "v2/r5_09_opracowanie_tabel.py",
    "v2/r2_01_ilustracje_emd.py",
    "v2/r5_10_wykresy_pracy.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="skrócony przebieg")
    parser.add_argument("--njobs", type=int, default=2)
    parser.add_argument("--wyjscie", type=Path)
    args = parser.parse_args()
    if args.njobs < 1:
        parser.error("--njobs musi być dodatnie")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (args.wyjscie or ROOT / "uruchomienia" / stamp).resolve()
    if output.exists():
        parser.error(f"katalog wyjściowy już istnieje: {output}")
    results = output / "wyniki"
    figures = output / "wykresy"
    for directory in (results, figures):
        directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(EMD_WYNIKI=str(results), EMD_WYKRESY=str(figures),
               EMD_KATALOG_URUCHOMIENIA=str(output), QUICK=str(int(args.quick)),
               NJOBS=str(args.njobs), MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for number, name in enumerate(SCRIPTS, 1):
        print(f"[{number}/{len(SCRIPTS)}] {name}", flush=True)
        script_path = ROOT / name
        try:
            subprocess.run(
                [sys.executable, "-u", str(script_path)],
                cwd=script_path.parent,
                env=env,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            print(f"Etap {name} zakończył się kodem {error.returncode}. Dane: {output}",
                  file=sys.stderr)
            return error.returncode
    print(output)
    print("\n=== Wszystkie skrypty zakończyły się poprawnie. ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
