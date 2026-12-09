"""
Statistics of the paper (section Performance measures and statistical analysis).

  metric        CEC, the error |f(x) - f*| with values below 1e-8 counted as 0. Engineering,
                the best feasible cost (the tuning uses the gap |f - f*| instead). Rounded to 12 significant digits, so two runs that
                differ only in the last bit tie in the ranks.
  Friedman      mean rank over cells, chi2 without tie correction.
  signed-rank   Wilcoxon signed-rank across cells, normal approximation with tie correction,
                zero differences discarded.
  rank-sum      Mann-Whitney U per cell over the 30 runs, two-sided, alpha = 0.05.
  Holm          step-down adjustment over the competitors of each comparison.
"""

import numpy as np
from scipy import stats

ALPHA = 0.05
ZERO = 1e-8
DIGITS = 12


def round_sig(v):
    """v rounded to DIGITS significant digits (ties up to floating point noise)."""
    return float(f'{v:.{DIGITS}g}')


def tuning_metric(family, error):
    """Measure of one run in the tuning objective, the gap |f - f*| (CEC below 1e-8 counts as 0)."""
    if family == 'cec' and error < ZERO:
        error = 0.0
    return round_sig(float(error))


def add_metric(df):
    """Adds the column metric to a DataFrame of raw runs."""
    df = df.copy()
    df['metric'] = np.where(df['family'] == 'cec', np.where(df['error'] < ZERO, 0.0, df['error']),
                            df['f_best'])
    df['metric'] = df['metric'].map(round_sig)
    return df


def holm(p):
    """Holm step-down adjusted p-values, in the original order."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * p[i])
        adj[i] = min(1.0, run_max)
    return adj


def friedman(M):
    """Mean ranks, chi2 and p of the Friedman test on a cells x algorithms matrix."""
    R = M.rank(axis = 1)
    n, k = R.shape
    Rj = R.mean()
    chi2 = 12.0 * n / (k * (k + 1)) * (np.sum(Rj ** 2) - k * (k + 1) ** 2 / 4.0)
    return Rj, chi2, stats.chi2.sf(chi2, k - 1)


def rank_sum(x, y):
    """Two-sided p and sign (+ when x is better) of the Mann-Whitney U test."""
    if np.all(x == x[0]) and np.all(y == x[0]):
        return 1.0, '='
    u, p = stats.mannwhitneyu(x, y, alternative = 'two-sided')
    return p, '=' if p >= ALPHA else ('+' if u < len(x) * len(y) / 2.0 else '-')


def signed_rank(x, y, exact_below = 0):
    """
    Wilcoxon signed-rank across cells (Wilcoxon 1945, Demsar 2006). x, y = summary (mean or
    median) of each algorithm in each cell. d = x - y, zero d are discarded, |d| are ranked
    (ties with the average rank), W+ = sum of ranks with d > 0, W- = with d < 0,
    T = min(W+, W-), z = (T - n(n+1)/4) / sqrt(n(n+1)(2n+1)/24 - sum(t^3 - t)/48),
    p = 2 Phi(-|z|). It is the normal approximation of scipy.stats.wilcoxon(method = 'approx',
    correction = False). With n < exact_below the p-value is exact, from the 2^n sign patterns.
    Returns n, W+, W-, p and sign (+ if x, the first algorithm, has the smaller errors).
    """
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0, 0.0, 0.0, 1.0, '='
    r = stats.rankdata(np.abs(d))
    wp, wm = float(r[d > 0].sum()), float(r[d < 0].sum())
    _, t = np.unique(np.abs(d), return_counts = True)
    if n < exact_below: # exact p, all 2^n sign patterns over the same ranks
        signs = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
        w = signs @ r
        t_obs = min(wp, wm)
        p = float(min(1.0, np.mean(np.minimum(w, r.sum() - w) <= t_obs + 1e-9)))
    else:
        var = n * (n + 1) * (2 * n + 1) / 24.0 - np.sum(t ** 3 - t) / 48.0
        z = (min(wp, wm) - n * (n + 1) / 4.0) / np.sqrt(var)
        p = float(2 * stats.norm.sf(abs(z)))
    return n, wp, wm, p, '=' if p >= ALPHA else ('+' if wm > wp else '-')
