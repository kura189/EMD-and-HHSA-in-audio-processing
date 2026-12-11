import numpy as np
import scipy.stats as st


def _acf(x, K):
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    a = np.fft.irfft(np.abs(f) ** 2)[: K + 1]
    return a / a[0]


def _p_t(r, n):
    t = r * np.sqrt((n - 2) / (1 - r * r))
    return 2 * st.t.sf(abs(t), n - 2)


def neff_ttest(a, b, maxlag=None):
    # Bartlett/Bretherton: N_eff = N / (1 + 2 sum_k rho_a(k) rho_b(k)); test t z N_eff.
    N = len(a)
    K = maxlag or min(N // 4, 4000)
    ra = _acf(a, K)
    rb = _acf(b, K)
    neff = N / (1 + 2 * np.sum(ra[1:] * rb[1:]))
    r = np.corrcoef(a, b)[0, 1]
    return r, _p_t(r, max(neff, 3)), neff


def ar_prewhiten_test(a, b, fs=1000, fs_target=100, p=8):
    # Decymacja do 100 Hz, wybielenie AR(p), korelacja reszt.
    q = fs // fs_target
    a = a[::q]
    b = b[::q]

    def res(x):
        x = x - x.mean()
        X = np.column_stack([x[p - k - 1 : len(x) - k - 1] for k in range(p)])
        y = x[p:]
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

    ea, eb = res(a), res(b)
    r = np.corrcoef(ea, eb)[0, 1]
    return r, _p_t(r, len(ea))


def circular_surrogate_p(a, b, n=500, min_shift=1000, rng=None):
    # Test permutacyjny przez przesuniecie cykliczne b (zachowuje autokorelacje obu sygnalow).
    rng = rng or np.random.default_rng(0)
    r0 = np.corrcoef(a, b)[0, 1]
    s = rng.integers(min_shift, len(a) - min_shift, n)
    rs = np.array([np.corrcoef(a, np.roll(b, k))[0, 1] for k in s])
    return r0, (np.sum(np.abs(rs) >= abs(r0)) + 1) / (n + 1)


def block_bootstrap_ci(a, b, block=4000, nboot=1000, rng=None):
    rng = rng or np.random.default_rng(0)
    nb = len(a) // block
    idx = np.arange(nb * block).reshape(nb, block)
    bs = [
        np.corrcoef(a[i], b[i])[0, 1]
        for i in (idx[rng.integers(0, nb, nb)].ravel() for _ in range(nboot))
    ]
    return np.percentile(bs, [2.5, 97.5])
