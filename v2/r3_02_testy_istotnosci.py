import sys as _s
import os as _o

_s.path.insert(
    0, _o.path.dirname(_o.path.abspath(__file__))
) 
import sys
import os

sys.path.insert(0, ".")
from config_v2 import out, wykres, NJOBS, QUICK

out_ = out
import numpy as np
import scipy.signal as sig
import scipy.stats as st
import json
import time
import glob
from joblib import Parallel, delayed
from sygnaly_v2 import load_signals, pcm

F1 = 1000
B50, A50 = sig.butter(2, 50 / (F1 / 2))


def env1k(v):
    return sig.filtfilt(B50, A50, np.abs(sig.hilbert(sig.resample_poly(v, 1, 48))))


def acf(x, K):
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    a = np.fft.irfft(np.abs(f) ** 2)[: K + 1]
    return a / a[0]


def tests(a, b, rng, nsurr=200):
    a = a[F1:-F1]
    b = b[F1:-F1]
    N = len(a)
    r = np.corrcoef(a, b)[0, 1]
    out = {"r": r}

    def p_t(r, n):
        t = r * np.sqrt((n - 2) / (1 - r * r))
        return 2 * st.t.sf(abs(t), n - 2)

    out["naive t-test (N samples)"] = p_t(r, N)
    K = min(N // 4, 4000)
    ra = acf(a, K)
    rb = acf(b, K)
    neff = N / (1 + 2 * np.sum(ra[1:] * rb[1:]))
    out["N_eff (Bartlett/Bretherton)"] = p_t(r, max(neff, 3))
    out["N_eff"] = neff
    # AR prewhitening at 100 Hz (envelopes are band-limited to 50 Hz)
    a1 = a[::10]
    b1 = b[::10]

    def resid(x, p=8):
        x = x - x.mean()
        X = np.column_stack([x[p - k - 1 : len(x) - k - 1] for k in range(p)])
        y = x[p:]
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        return y - X @ c

    ea = resid(a1)
    eb = resid(b1)
    rp = np.corrcoef(ea, eb)[0, 1]
    out["AR(8) prewhitening @100 Hz"] = p_t(rp, len(ea))
    sh = rng.integers(F1, N - F1, nsurr)
    rs = np.array([np.corrcoef(a, np.roll(b, s))[0, 1] for s in sh])
    out["circular-shift surrogates"] = (np.sum(np.abs(rs) >= abs(r)) + 1) / (nsurr + 1)
    # block bootstrap 95% CI for r (2 s blocks, paired)
    L = 2 * F1
    nb = N // L
    idx = np.arange(nb * L).reshape(nb, L)
    bs = []
    for _ in range(200):
        pick = idx[rng.integers(0, nb, nb)].ravel()
        bs.append(np.corrcoef(a[pick], b[pick])[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out["block bootstrap CI excludes 0"] = float(not (lo <= 0 <= hi))
    out["CI_lo"] = lo
    out["CI_hi"] = hi
    out["Spearman (naive)"] = st.spearmanr(a, b)[1]
    return out


def null_job(sname, x, seed):
    rng = np.random.default_rng(seed)
    e, _ = pcm(x, 10, True, rng)
    o = tests(env1k(x), env1k(e), rng)
    o.update(kind="null: PCM 10b TPDF", signal=sname, seed=seed)
    return o


def alt_job(path):
    d = np.load(path)
    rng = np.random.default_rng(0)
    s, c = os.path.splitext(os.path.basename(path))[0].split("__")
    o = tests(env1k(d["x"]), env1k(d["e"]), rng)
    o.update(kind=f"dependence: {c}", signal=s, seed=0)
    return o


if __name__ == "__main__":
    S = {k: v for k, v in load_signals().items() if k.startswith("Music")}
    t0 = time.time()
    R = Parallel(n_jobs=NJOBS)(
        delayed(null_job)(s, x, k)
        for s, x in S.items()
        for k in range(5 if QUICK else 30)
    )
    B = out("bledy")
    R += Parallel(n_jobs=NJOBS)(
        delayed(alt_job)(p)
        for c in ("SDM_O3_L2_MSA-6dB", "SDM_O2_L2", "Quant_8b_NoDith")
        for p in sorted(glob.glob(os.path.join(B, f"Music*__{c}.npz")))
    )
    json.dump(R, open(out("r3_testy_istotnosci.json"), "w"), default=float)
    print("gotowe", len(R), round(time.time() - t0), "s")
    import pandas as pd

    d = pd.DataFrame(R)
    T = [
        "naive t-test (N samples)",
        "Spearman (naive)",
        "N_eff (Bartlett/Bretherton)",
        "AR(8) prewhitening @100 Hz",
        "circular-shift surrogates",
    ]
    out = d.groupby("kind")[T].agg(lambda p: (p < 0.05).mean()).round(3)
    out["block bootstrap CI excl. 0"] = (
        d.groupby("kind")["block bootstrap CI excludes 0"].mean().round(3)
    )
    out["median N_eff"] = d.groupby("kind")["N_eff"].median().round(0)
    out["median |r|"] = (
        d.groupby("kind")["r"].apply(lambda r: np.median(np.abs(r))).round(3)
    )
    pd.set_option("display.width", 250)
    print(out.T.to_string())
    out.round(3).to_csv(globals()["out_"]("r3_tab4_testy_istotnosci.csv"))
    from matplotlib.ticker import PercentFormatter
    from plot_style import apply_diagnostic_style, plt

    apply_diagnostic_style()
    names = {
        "naive t-test (N samples)": "Test t bez korekty",
        "Spearman (naive)": "Spearman bez korekty",
        "N_eff (Bartlett/Bretherton)": r"Test t z $N_{eff}$",
        "AR(8) prewhitening @100 Hz": "Test po korekcie AR(8)",
        "circular-shift surrogates": "Przesunięcia kołowe",
        "block bootstrap CI excl. 0": "Bootstrap blokowy",
    }
    groups = {
        "dependence: Quant_8b_NoDith": "PCM 8 bitów, bez ditheringu",
        "dependence: SDM_O2_L2": "ΣΔ 2. rzędu",
        "dependence: SDM_O3_L2_MSA-6dB": "ΣΔ 3. rzędu, MSA − 6 dB",
    }
    fields = list(names)
    y = np.arange(len(fields))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, layout="constrained")
    null = "null: PCM 10b TPDF"
    axes[0].barh(y, out.loc[null, fields], color="#5b83a8")
    axes[0].axvline(.05, color=".3", ls="--", lw=1, label="Próg nominalny 5%")
    axes[0].set_title(f"a) Fałszywe alarmy · PCM 10 bitów z ditherem\n{sum(d.kind == null)} prób")
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False)
    for i, ((kind, label), color) in enumerate(zip(groups.items(), ("#5b83a8", "#08776f", "#ad5c27"))):
        n = sum(d.kind == kind)
        axes[1].barh(y + (i - 1)*.24, out.loc[kind, fields], height=.22,
                     color=color, label=f"{label} ({n} prób)")
    axes[1].set_title("b) Wykrycia w próbach porównawczych")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False)
    axes[0].set_yticks(y, names.values())
    axes[0].invert_yaxis()
    for axis in axes:
        axis.set(xlim=(0, 1.03), xlabel="Udział prób z odrzuconą hipotezą zerową")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=.2)
    fig.savefig(wykres("r3_wykres2_testy_istotnosci.png"))
    plt.close(fig)
