import csv
import json
from pathlib import Path
from config_v2 import OUT

import numpy as np

RESULTS = Path(OUT)
MUSIC = ("Music", "Music_19")
PCM = "Quant_10b_TPDF"
SDM = "SDM_O3_L2_MSA-6dB"
BANDS = ((78, 156), (156, 312), (312, 625), (625, 1250), (1250, 2500),
         (2500, 5000), (5000, 10000), (10000, 20000))


def write_csv(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare_spectra():
    rows = []
    centers = np.array([np.sqrt(lo * hi) for lo, hi in BANDS])
    for signal in MUSIC:
        for config, suffix, quantity in ((PCM, "x", "x"), (PCM, "", "e_PCM"), (SDM, "", "e_SDM")):
            with np.load(RESULTS / "hhsa" / f"{signal}__{config}.npz") as d:
                edges = d['amb']
                assert len(edges) == 41 and np.allclose(edges[[0, -1]], [0.5, 100])
                h, f = d['H' + suffix], d['F' + suffix]
                carrier_h, carrier_f = d['h' + suffix + 'c'], d['f' + suffix + 'c']
                assert h.shape == (len(carrier_h), len(edges) - 1)
                assert f.shape == (len(BANDS), len(edges) - 1)
                assert np.all(np.isfinite(h)) and np.all(h >= 0)
                assert np.all(np.isfinite(f)) and np.all(f >= 0)
                assert np.allclose(np.sort(carrier_f), centers)
                
                m_h = np.sqrt(0.5 * h.sum(axis=1))
                m_f = np.sqrt(f.sum(axis=1))
                for j, frequency in enumerate(carrier_h):
                    band = next(((lo, hi) for lo, hi in BANDS if lo <= frequency < hi), None)
                    lo, hi = band if band else (None, None)
                    mf = None
                    if band:
                        index = np.flatnonzero(np.isclose(carrier_f, np.sqrt(lo * hi)))
                        assert len(index) == 1
                        mf = m_f[index[0]]
                    rows.append(dict(signal=signal, quantity=quantity, source_config=config, IMF=j + 1,
                                     median_IF_Hz=frequency, band_low_Hz=lo, band_high_Hz=hi,
                                     AM_low_Hz=edges[0], AM_high_Hz=edges[-1], m_H=m_h[j], m_F=mf))
    return rows


def envelope_tests():
    records = json.loads((RESULTS / 'r5_analiza.json').read_text(encoding='utf-8'))
    rows = []
    for record in sorted(records, key=lambda x: (x['signal'], x['config'])):
        if not record['signal'].startswith('Music') or record['config'] not in (PCM, SDM):
            continue
        for key in ['A_student_EMD', 'B_noEMD_1k', *(f'FB_{lo}-{hi}' for lo, hi in BANDS)]:
            rows.append(dict(signal=record['signal'], config=record['config'], method=key,
                             r=record['r__' + key], p_AR=record['p_ar__' + key],
                             p_Neff=record['p_neff__' + key]))
    return rows


def rejection_counts():
    records = json.loads((RESULTS / 'r3_testy_istotnosci.json').read_text(encoding='utf-8'))
    methods = ('naive t-test (N samples)', 'Spearman (naive)', 'N_eff (Bartlett/Bretherton)',
               'AR(8) prewhitening @100 Hz', 'circular-shift surrogates', 'block bootstrap CI excludes 0')
    rows = []
    for group in sorted({record['kind'] for record in records}):
        sample = [record for record in records if record['kind'] == group]
        for method in methods:
            if method == 'block bootstrap CI excludes 0':
                count = sum(int(record[method]) for record in sample)
            else:
                count = sum(record[method] < 0.05 for record in sample)
            rows.append(dict(group=group, method=method, rejections=count, trials=len(sample), fraction=count/len(sample)))
    return rows


if __name__ == '__main__':
    write_csv('r5_nagrania_hhsa_welch.csv', compare_spectra())
    write_csv('r5_nagrania_istotnosc.csv', envelope_tests())
    write_csv('r5_moc_testow.csv', rejection_counts())

