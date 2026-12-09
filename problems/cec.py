"""
CEC 2005, CEC 2020 and CEC 2022 functions, a numpy port of the organizers' official code
(P. N. Suganthan's repositories on GitHub).

  CEC 2005  src of C-Unix-linux-14-Mar-05 (def1.c to def4.c), Suganthan et al. (2005)
  CEC 2020  cec20_test_func.cpp, Yue et al. (2019)
  CEC 2022  cec22_test_func.cpp, Kumar et al. (2021)

The data (shifts, matrices, permutations) are the official files, copied unchanged into
problems/data/. Each function follows the official code line by line, including its
quirks (marked OFFICIAL in the comments). This module was validated against the compiled
official code on 23 919 points (maximum relative error 1.6e-10). opfunu 1.0.4 is not used
because it implements 31 of these 47 functions incorrectly.

Interface
  build(suite, k, d) -> dict with f(x) -> float, lb, ub, f_opt, x_opt
"""

import os
from functools import lru_cache

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
PI = 3.1415926535897932384626433832795029
E = 2.7182818284590452353602874713526625
INF = 1.0e99 # the INF of the official 2020 and 2022 code, not infinity


def read_rows(path):
    """Rows of the file as lists of float (the official files have one vector per row)."""
    with open(path) as fh:
        return [[float(v) for v in line.split()] for line in fh if line.strip()]


def read_all(path):
    with open(path) as fh:
        return np.array(fh.read().split(), dtype = float)


# =============================================================================
# CEC 2005 (def1.c to def4.c)
# =============================================================================

def sphere(z):
    return float(np.sum(z * z))


def schwefel_12(z):
    return float(np.sum(np.cumsum(z) ** 2))


def elliptic(z):
    d = len(z)
    return float(np.sum(z * z * 1.0e6 ** (np.arange(d) / (d - 1.0))))


def rosenbrock_05(z):
    return float(np.sum(100.0 * (z[:-1] ** 2 - z[1:]) ** 2 + (z[:-1] - 1.0) ** 2))


def griewank_05(z):
    return float(1.0 + np.sum(z * z) / 4000.0 - np.prod(np.cos(z / np.sqrt(1.0 + np.arange(len(z))))))


def ackley_05(z):
    d = len(z)
    return float(20.0 + E - 20.0 * np.exp(-0.2 * np.sqrt(np.sum(z * z) / d))
                 - np.exp(np.sum(np.cos(2.0 * PI * z)) / d))


def rastrigin_05(z):
    return float(np.sum(z * z - 10.0 * np.cos(2.0 * PI * z) + 10.0))


K_W = np.arange(21)
A_W, B_W = 0.5 ** K_W, 3.0 ** K_W


def weierstrass(z):
    """calc_weierstrass(z) - calc_weierstrass(0), as def4.c uses it."""
    w = np.sum(A_W * np.cos(2.0 * PI * B_W * (z[:, None] + 0.5)))
    return float(w - len(z) * np.sum(A_W * np.cos(2.0 * PI * B_W * 0.5)))


def f8f2(z):
    """Expanded Griewank plus Rosenbrock with the pair (D, 1) at the end."""
    s = np.roll(z, -1)
    t = 100.0 * (z * z - s) ** 2 + (z - 1.0) ** 2
    return float(np.sum(t * t / 4000.0 - np.cos(t) + 1.0))


def expanded_schaffer(z):
    """Expanded Scaffer F6 with the pair (D, 1) at the end."""
    s = np.roll(z, -1)
    r = z * z + s * s
    return float(np.sum(0.5 + (np.sin(np.sqrt(r)) ** 2 - 0.5) / (1.0 + 0.001 * r) ** 2))


def round_05(v):
    """Rounding to halves of nc_rastrigin and nc_schaffer (a = (int) 2v truncates toward zero)."""
    r = 2.0 * v
    a = np.trunc(r)
    b = np.abs(r - a)
    return np.where(b < 0.5, a / 2.0, np.where(r <= 0.0, (a - 1.0) / 2.0, (a + 1.0) / 2.0))


def nc(z):
    return np.where(np.abs(z) >= 0.5, round_05(z), z)


def normal_noise():
    return abs(np.random.normal(0.0, 1.0)) # global np.random, seeded before every run


BASIC_05 = {'sphere': sphere, 'elliptic': elliptic, 'rosenbrock': rosenbrock_05,
            'griewank': griewank_05, 'ackley': ackley_05, 'rastrigin': rastrigin_05,
            'weierstrass': weierstrass, 'f8f2': f8f2, 'schaffer': expanded_schaffer,
            'nc_schaffer': lambda z: expanded_schaffer(nc(z)),
            'nc_rastrigin': lambda z: rastrigin_05(nc(z))}

# (file of o, components, lambda, sigma, global bias, file of matrices or None)
COMPOSITIONS_05 = {
    15: ('hybrid_func1_data', ['rastrigin'] * 2 + ['weierstrass'] * 2 + ['griewank'] * 2
         + ['ackley'] * 2 + ['sphere'] * 2,
         [1, 1, 10, 10, 1 / 12, 1 / 12, 5 / 32, 5 / 32, 1 / 20, 1 / 20], [1] * 10, 120.0, None),
    18: ('hybrid_func2_data', ['ackley'] * 2 + ['rastrigin'] * 2 + ['sphere'] * 2
         + ['weierstrass'] * 2 + ['griewank'] * 2,
         [5 / 16, 5 / 32, 2, 1, 1 / 10, 1 / 20, 20, 10, 1 / 6, 1 / 12],
         [1, 2, 1.5, 1.5, 1, 1, 1.5, 1.5, 2, 2], 10.0, 'hybrid_func2_M'),
    21: ('hybrid_func3_data', ['schaffer'] * 2 + ['rastrigin'] * 2 + ['f8f2'] * 2
         + ['weierstrass'] * 2 + ['griewank'] * 2,
         [1 / 4, 1 / 20, 5, 1, 5, 1, 50, 10, 1 / 8, 1 / 40], [1] * 5 + [2] * 5, 360.0,
         'hybrid_func3_M'),
    24: ('hybrid_func4_data', ['weierstrass', 'schaffer', 'f8f2', 'ackley', 'rastrigin',
                               'griewank', 'nc_schaffer', 'nc_rastrigin', 'elliptic', 'sphere'],
         [10, 1 / 4, 1, 5 / 32, 1, 1 / 20, 1 / 10, 1, 1 / 20, 1 / 20], [2] * 10, 260.0,
         'hybrid_func4_M'),
}


@lru_cache(maxsize = None)
def data_05(k, d):
    """Parameters of def3.c for function k in dimension d."""
    path = lambda name: os.path.join(DATA, '2005', name + '.txt')
    p = {'G': np.eye(d)}
    simple = {1: 'sphere_func_data', 2: 'schwefel_102_data', 3: 'high_cond_elliptic_rot_data',
              4: 'schwefel_102_data', 6: 'rosenbrock_func_data', 7: 'griewank_func_data',
              8: 'ackley_func_data', 9: 'rastrigin_func_data', 10: 'rastrigin_func_data',
              11: 'weierstrass_data', 13: 'EF8F2_func_data', 14: 'E_ScafferF6_func_data'}
    matrices = {3: 'elliptic_M', 7: 'griewank_M', 8: 'ackley_M', 10: 'rastrigin_M',
                11: 'weierstrass_M', 14: 'E_ScafferF6_M'}
    if k in simple:
        o = np.array(read_rows(path(simple[k]))[0][:d])
        if k in (6, 13):
            o = o - 1.0 # OFFICIAL, o -= 1.0 in def3.c
        if k == 8:
            o[0:2 * (d // 2):2] = -32.0 # o[2i-2] = -32, i = 1..D/2
        if k in matrices:
            p['G'] = np.array([row[:d] for row in read_rows(path(f'{matrices[k]}_D{d}'))[:d]])
        p['o'] = o
    elif k == 5:
        rows = read_rows(path('schwefel_206_data'))
        o = np.array(rows[0][:d])
        A = np.array([row[:d] for row in rows[1:1 + d]])
        o[:(d // 4 if d % 4 == 0 else d // 4 + 1)] = -100.0
        o[(3 * d) // 4 - 1:] = 100.0
        p.update(o = o, A = A, B = A @ o)
    elif k == 12:
        rows = read_rows(path('schwefel_213_data'))
        p.update(A = np.array([r[:d] for r in rows[0:d]]),
                 B = np.array([r[:d] for r in rows[100:100 + d]]),
                 alpha = np.array(rows[200][:d]))
        p['o'] = p['alpha']
    else:
        base = 15 if k <= 17 else 18 if k <= 20 else 21 if k <= 23 else 24
        file, comps, lam, sig, gbias, mats = COMPOSITIONS_05[base]
        o = np.array([row[:d] for row in read_rows(path(file))[:10]])
        if 18 <= k <= 20:
            o[9] = 0.0
        if k == 20:
            o[0, 1:2 * (d // 2):2] = 5.0 # o[0][2i-1] = 5, i = 1..D/2
        if k == 19:
            sig, lam = [0.1] + sig[1:], [0.5 / 32] + lam[1:]
        if k == 22:
            mats = 'hybrid_func3_HM'
        if k in (15,):
            L = np.array([np.eye(d)] * 10)
        else:
            name = 'hybrid_func1_M' if k in (16, 17) else mats
            rows = read_rows(path(f'{name}_D{d}'))
            L = np.array([[r[:d] for r in rows[i * d:(i + 1) * d]] for i in range(10)])
        lam, sig = np.array(lam, float), np.array(sig, float)
        p.update(o = o, L = L, lam = lam, sig = sig, gbias = gbias, comps = comps,
                 bias = 100.0 * np.arange(10))
        # f_max of each component, transform_norm with the vector 5/lambda (no noise)
        p['norm'] = np.array([BASIC_05[c]((np.full(d, 5.0 / lam[i]) @ L[i]))
                              for i, c in enumerate(comps)])
    return p


def composition_05(k, x, p):
    d = len(x)
    xt = x
    if k == 23:
        xt = np.where(np.abs(x - p['o'][0]) >= 0.5, round_05(x), x) # OFFICIAL, rounds x
    basic = np.empty(10)
    for i, c in enumerate(p['comps']):
        z = ((xt - p['o'][i]) / p['lam'][i]) @ p['L'][i]
        basic[i] = BASIC_05[c](z)
        if c == 'sphere' and k in (24, 25):
            basic[i] *= 1.0 + 0.1 * normal_noise() # noisy sphere of F24 and F25
    basic *= 2000.0 / p['norm']
    w = np.exp(-np.sum((xt - p['o']) ** 2, axis = 1) / (2.0 * d * p['sig'] ** 2))
    w_max = np.max(w)
    w = np.where(w != w_max, w * (1.0 - w_max ** 10), w)
    w = np.full(10, 0.1) if np.sum(w) == 0.0 else w / np.sum(w)
    total = float(np.sum(w * (basic + p['bias'])))
    if k == 17:
        return total * (1.0 + 0.2 * normal_noise()) + p['gbias']
    return total + p['gbias']


BIAS_05 = {1: -450, 2: -450, 3: -450, 4: -450, 5: -310, 6: 390, 7: -180, 8: -140, 9: -330,
           10: -330, 11: 90, 12: -460, 13: -130, 14: -300, 15: 120, 16: 120, 17: 120,
           18: 10, 19: 10, 20: 10, 21: 360, 22: 360, 23: 360, 24: 260, 25: 260}
BOX_05 = {1: 100, 2: 100, 3: 100, 4: 100, 5: 100, 6: 100, 7: (0, 600), 8: 32, 9: 5, 10: 5,
          11: 0.5, 12: PI, 13: (-3, 1), 14: 100, 25: (2, 5)}


def evaluate_05(k, x, p):
    if k >= 15:
        return composition_05(k, x, p)
    if k == 5:
        return float(np.max(np.abs(p['A'] @ x - p['B']))) + BIAS_05[5]
    if k == 12:
        A, B, al = p['A'], p['B'], p['alpha']
        s1 = A @ np.sin(al) + B @ np.cos(al)
        s2 = A @ np.sin(x) + B @ np.cos(x)
        return float(np.sum((s1 - s2) ** 2)) + BIAS_05[12]
    z = (x - p['o']) @ p['G']
    base = {1: sphere, 2: schwefel_12, 3: elliptic, 4: schwefel_12, 6: rosenbrock_05,
            7: griewank_05, 8: ackley_05, 9: rastrigin_05, 10: rastrigin_05, 11: weierstrass,
            13: f8f2, 14: expanded_schaffer}[k](z)
    if k == 4:
        base *= 1.0 + 0.4 * normal_noise()
    return base + BIAS_05[k]


# =============================================================================
# CEC 2020 and CEC 2022 (cec20_test_func.cpp and cec22_test_func.cpp)
# =============================================================================
# sr(x) returns z (shifted, scaled and rotated) and y (shifted and scaled, before the
# rotation). OFFICIAL, in the C code y is a global buffer and some functions read it.

def sr(x, O, M, rate, s, r):
    y = (x - O) * rate if s else x * rate
    return (M @ y if r else y), y


def ellips(x, O, M, s, r):
    z, _ = sr(x, O, M, 1.0, s, r)
    n = len(z)
    return float(np.sum(10.0 ** (6.0 * np.arange(n) / (n - 1)) * z * z))


def bent_cigar(x, O, M, s, r):
    z, _ = sr(x, O, M, 1.0, s, r)
    return float(z[0] * z[0] + 1.0e6 * np.sum(z[1:] * z[1:]))


def discus(x, O, M, s, r):
    z, _ = sr(x, O, M, 1.0, s, r)
    return float(1.0e6 * z[0] * z[0] + np.sum(z[1:] * z[1:]))


def rosenbrock(x, O, M, s, r):
    z, _ = sr(x, O, M, 2.048 / 100.0, s, r)
    z = z + 1.0
    return float(np.sum(100.0 * (z[:-1] ** 2 - z[1:]) ** 2 + (z[:-1] - 1.0) ** 2))


def ackley(x, O, M, s, r):
    z, _ = sr(x, O, M, 1.0, s, r)
    n = len(z)
    return float(E - 20.0 * np.exp(-0.2 * np.sqrt(np.sum(z * z) / n))
                 - np.exp(np.sum(np.cos(2.0 * PI * z)) / n) + 20.0)


def griewank(x, O, M, s, r):
    z, _ = sr(x, O, M, 600.0 / 100.0, s, r)
    return float(1.0 + np.sum(z * z) / 4000.0 - np.prod(np.cos(z / np.sqrt(1.0 + np.arange(len(z))))))


def rastrigin(x, O, M, s, r):
    z, _ = sr(x, O, M, 5.12 / 100.0, s, r)
    return float(np.sum(z * z - 10.0 * np.cos(2.0 * PI * z) + 10.0))


def schwefel(x, O, M, s, r):
    z, _ = sr(x, O, M, 1000.0 / 100.0, s, r)
    z = z + 4.209687462275036e+002
    n = len(z)
    m = np.fmod(z, 500.0)
    ma = np.fmod(np.abs(z), 500.0)
    f = np.where(z > 500, -(500.0 - m) * np.sin(np.sqrt(500.0 - m)) + ((z - 500.0) / 100) ** 2 / n,
                 np.where(z < -500,
                          -(-500.0 + ma) * np.sin(np.sqrt(500.0 - ma)) + ((z + 500.0) / 100) ** 2 / n,
                          -z * np.sin(np.sqrt(np.abs(z)))))
    return float(np.sum(f) + 4.189828872724338e+002 * n)


def grie_rosen(x, O, M, s, r):
    z, _ = sr(x, O, M, 5.0 / 100.0, s, r)
    z = z + 1.0
    t = 100.0 * (z * z - np.roll(z, -1)) ** 2 + (z - 1.0) ** 2
    return float(np.sum(t * t / 4000.0 - np.cos(t) + 1.0))


def escaffer6(x, O, M, s, r):
    z, _ = sr(x, O, M, 1.0, s, r)
    q = z * z + np.roll(z, -1) ** 2
    return float(np.sum(0.5 + (np.sin(np.sqrt(q)) ** 2 - 0.5) / (1.0 + 0.001 * q) ** 2))


def happycat(x, O, M, s, r):
    z, _ = sr(x, O, M, 5.0 / 100.0, s, r)
    z = z - 1.0
    n, r2, sz = len(z), np.sum(z * z), np.sum(z)
    return float(abs(r2 - n) ** (2 * 0.125) + (0.5 * r2 + sz) / n + 0.5)


def hgbat(x, O, M, s, r):
    z, _ = sr(x, O, M, 5.0 / 100.0, s, r)
    z = z - 1.0
    n, r2, sz = len(z), np.sum(z * z), np.sum(z)
    return float(abs(r2 ** 2 - sz ** 2) ** (2 * 0.25) + (0.5 * r2 + sz) / n + 0.5)


def schaffer_f7(v):
    """OFFICIAL, the C code computes on the buffer y (not rotated), not on z."""
    n = len(v)
    zz = np.sqrt(v[:-1] ** 2 + v[1:] ** 2)
    t = np.sin(50.0 * zz ** 0.2)
    return float(np.sum(zz ** 0.5 + zz ** 0.5 * t * t) ** 2 / (n - 1) / (n - 1))


def levy(x, O, M, s, r):
    z, _ = sr(x, O, M, 1.0, s, r)
    w = 1.0 + z / 4.0
    t1 = np.sin(PI * w[0]) ** 2
    t3 = (w[-1] - 1) ** 2 * (1 + np.sin(2 * PI * w[-1]) ** 2)
    total = np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(PI * w[:-1] + 1) ** 2)) # OFFICIAL, sin(pi w + 1)
    return float(t1 + total + t3)


def zakharov(x, O, M, s, r):
    z, _ = sr(x, O, M, 1.0, s, r)
    s2 = np.sum(0.5 * np.arange(1, len(z) + 1) * z)
    return float(np.sum(z * z) + s2 ** 2 + s2 ** 4)


def katsuura(x, O, M, s, r):
    z, _ = sr(x, O, M, 5.0 / 100.0, s, r)
    n = len(z)
    p2 = 2.0 ** np.arange(1, 33)
    t = p2 * z[:, None]
    temp = np.sum(np.abs(t - np.floor(t + 0.5)) / p2, axis = 1)
    f = np.prod((1.0 + np.arange(1, n + 1) * temp) ** (10.0 / n ** 1.2))
    c = 10.0 / n / n
    return float(f * c - c)


def bi_rastrigin(x, O, M, s, r):
    """Lunacek bi-Rastrigin of cec20_test_func.cpp."""
    n = len(x)
    mu0, dd = 2.5, 1.0
    sc = 1.0 - 1.0 / (2.0 * (n + 20.0) ** 0.5 - 8.2)
    mu1 = -((mu0 * mu0 - dd) / sc) ** 0.5
    y = ((x - O) if s else x) * (10.0 / 100.0)
    tx = 2 * y
    tx = np.where(O < 0.0, -tx, tx)
    z = tx.copy()
    tx = tx + mu0
    t1 = np.sum((tx - mu0) ** 2)
    t2 = np.sum((tx - mu1) ** 2) * sc + dd * n
    cosines = np.sum(np.cos(2.0 * PI * (M @ z if r else z)))
    return float(min(t1, t2) + 10.0 * (n - cosines))


def block_sizes(n, Gp, first):
    """G_nx of the hybrid functions. first=True, the remainder goes to the first block (2020)."""
    k = len(Gp)
    if first:
        g = [0] + [int(np.ceil(Gp[i] * n)) for i in range(1, k)]
        g[0] = n - sum(g[1:])
    else:
        g = [int(np.ceil(Gp[i] * n)) for i in range(k - 1)]
        g.append(n - sum(g))
    return g


def hybrid(x, O, M, S, Gp, functions, first):
    z, _ = sr(x, O, M, 1.0, 1, 1)
    y = z[S - 1]
    g = block_sizes(len(x), Gp, first)
    start, total = 0, 0.0
    for fn, gi in zip(functions, g):
        block = y[start:start + gi]
        total += schaffer_f7(y[:gi]) if fn is schaffer_f7 else fn(block, O, M, 0, 0) # OFFICIAL
        start += gi
    return total


def cf_cal(x, Os, delta, bias, fit):
    n = len(x)
    fit = np.asarray(fit, float) + bias
    w = np.sum((x - Os[:len(fit)]) ** 2, axis = 1)
    w = np.where(w != 0, (1.0 / np.where(w != 0, w, 1.0)) ** 0.5
                 * np.exp(-w / 2.0 / n / np.asarray(delta, float) ** 2), INF)
    if np.max(w) == 0:
        w = np.ones(len(fit))
    return float(np.sum(w / np.sum(w) * fit))


def composition(x, O, M, parts, delta, bias):
    """parts, list of (function, r_flag, scale). fit_i = scale(f_i)."""
    fit = [sc(fn(x, O[i], M[i], 1, r)) for i, (fn, r, sc) in enumerate(parts)]
    return cf_cal(x, O, delta, bias, fit)


one = lambda v: v
# Scales written as in the C code (10000*fit/1e+10, etc.) to match its rounding
E10 = lambda v: 10000 * v / 1e+10
E30 = lambda v: 10000 * v / 1e+30
E4 = lambda v: 10000 * v / 1e+4
E3 = lambda v: 10000 * v / 1e+3
G100 = lambda v: 1000 * v / 100
H3 = lambda v: 1000 * v / 1e+3
S27 = lambda v: 10000 * v / 2e+7
H1000 = lambda v: 10000 * v / 1000
S4 = lambda v: 10000 * v / 4e+3

# CEC 2020, F_k -> (internal function of the C code, bias)
INTERNAL_20 = {1: (1, 100), 2: (2, 1100), 3: (3, 700), 4: (7, 1900), 5: (4, 1700),
               6: (16, 1600), 7: (6, 2100), 8: (22, 2200), 9: (24, 2400), 10: (25, 2500)}


def evaluate_20(k, x, p):
    O, M, S = p['O'], p['M'], p.get('S')
    f = {1: lambda: bent_cigar(x, O, M, 1, 1),
         2: lambda: schwefel(x, O, M, 1, 1),
         3: lambda: bi_rastrigin(x, O, M, 1, 1),
         4: lambda: grie_rosen(x, O, M, 1, 1),
         5: lambda: hybrid(x, O, M, S, [0.3, 0.3, 0.4], [schwefel, rastrigin, ellips], True),
         6: lambda: hybrid(x, O, M, S, [0.2, 0.2, 0.3, 0.3],
                           [escaffer6, hgbat, rosenbrock, schwefel], True),
         7: lambda: hybrid(x, O, M, S, [0.1, 0.2, 0.2, 0.2, 0.3],
                           [escaffer6, hgbat, rosenbrock, schwefel, ellips], True),
         8: lambda: composition(x, O, M, [(rastrigin, 1, one), (griewank, 1, G100),
                                          (schwefel, 1, one)], [10, 20, 30], [0, 100, 200]),
         9: lambda: composition(x, O, M, [(ackley, 1, G100), (ellips, 1, E10), (griewank, 1, G100),
                                          (rastrigin, 1, one)], [10, 20, 30, 40], [0, 100, 200, 300]),
         10: lambda: composition(x, O, M, [(rastrigin, 1, E3), (happycat, 1, H3), (ackley, 1, G100),
                                           (discus, 1, E10), (rosenbrock, 1, one)],
                                 [10, 20, 30, 40, 50], [0, 100, 200, 300, 400])}[k]()
    return f + INTERNAL_20[k][1]


BIAS_22 = {1: 300, 2: 400, 3: 600, 4: 800, 5: 900, 6: 1800, 7: 2000, 8: 2200, 9: 2300,
           10: 2400, 11: 2600, 12: 2700}


def evaluate_22(k, x, p):
    O, M, S = p['O'], p['M'], p.get('S')
    f = {1: lambda: zakharov(x, O, M, 1, 1),
         2: lambda: rosenbrock(x, O, M, 1, 1),
         3: lambda: schaffer_f7(sr(x, O, M, 1.0, 1, 1)[1]), # OFFICIAL, uses y without rotation
         4: lambda: rastrigin(x, O, M, 1, 1), # OFFICIAL, the step of step_rastrigin has no effect
         5: lambda: levy(x, O, M, 1, 1),
         6: lambda: hybrid(x, O, M, S, [0.4, 0.4, 0.2], [bent_cigar, hgbat, rastrigin], False),
         7: lambda: hybrid(x, O, M, S, [0.1, 0.2, 0.2, 0.2, 0.1, 0.2],
                           [hgbat, katsuura, ackley, rastrigin, schwefel, schaffer_f7], False),
         8: lambda: hybrid(x, O, M, S, [0.3, 0.2, 0.2, 0.1, 0.2],
                           [katsuura, happycat, grie_rosen, schwefel, ackley], False),
         9: lambda: composition(x, O, M, [(rosenbrock, 1, E4), (ellips, 1, E10), (bent_cigar, 1, E30),
                                          (discus, 1, E10), (ellips, 0, E10)],
                                [10, 20, 30, 40, 50], [0, 200, 300, 100, 400]),
         10: lambda: composition(x, O, M, [(schwefel, 0, one), (rastrigin, 1, one), (hgbat, 1, one)],
                                 [20, 10, 10], [0, 200, 100]),
         11: lambda: composition(x, O, M, [(escaffer6, 1, S27), (schwefel, 1, one), (griewank, 1, G100),
                                           (rosenbrock, 1, one), (rastrigin, 1, E3)],
                                 [20, 20, 30, 30, 20], [0, 200, 300, 400, 200]),
         12: lambda: composition(x, O, M, [(hgbat, 1, H1000), (rastrigin, 1, E3), (schwefel, 1, S4),
                                           (bent_cigar, 1, E30), (ellips, 1, E10), (escaffer6, 1, S27)],
                                 [10, 20, 30, 40, 50, 60], [0, 300, 500, 100, 400, 200])}[k]()
    return f + BIAS_22[k]


@lru_cache(maxsize = None)
def data_20_22(suite, k, d):
    """Reads M, shift and permutation as the C code does (cec20/cec22_test_func)."""
    folder = os.path.join(DATA, str(suite))
    internal = INTERNAL_20[k][0] if suite == 2020 else k
    is_cf = internal >= (20 if suite == 2020 else 9)
    M_all = read_all(os.path.join(folder, f'M_{internal}_D{d}.txt'))
    if is_cf:
        M = M_all.reshape(-1, d, d)
        O = np.array([row[:d] for row in read_rows(os.path.join(folder, f'shift_data_{internal}.txt'))])
    else:
        M = M_all[:d * d].reshape(d, d)
        O = read_all(os.path.join(folder, f'shift_data_{internal}.txt'))[:d]
    p = {'O': O, 'M': M}
    shuffle_path = os.path.join(folder, f'shuffle_data_{internal}_D{d}.txt')
    hybrid_2020 = suite == 2020 and internal in (4, 6, 16)
    hybrid_2022 = suite == 2022 and 6 <= internal <= 8
    if hybrid_2020 or hybrid_2022:
        p['S'] = read_all(shuffle_path)[:d].astype(int)
    return p


# =============================================================================
# Interface
# =============================================================================

def build(suite, k, d):
    """
    suite in {2005, 2020, 2022}, k function number, d dimension.
    Returns a dict with f, lb, ub, f_opt and x_opt.
    """
    if suite == 2005:
        p = data_05(k, d)
        box = BOX_05.get(k, 5)
        lo, hi = (box if isinstance(box, tuple) else (-box, box))
        x_opt = p['o'][0] if k >= 15 else p['o'] + 1.0 if k in (6, 13) else p['o']
        return {'f': lambda x: evaluate_05(k, np.asarray(x, float), p),
                'lb': np.full(d, float(lo)), 'ub': np.full(d, float(hi)),
                'f_opt': float(BIAS_05[k]), 'x_opt': np.array(x_opt, float)}
    p = data_20_22(suite, k, d)
    evaluate = evaluate_20 if suite == 2020 else evaluate_22
    f_opt = INTERNAL_20[k][1] if suite == 2020 else BIAS_22[k]
    x_opt = p['O'][0] if p['O'].ndim == 2 else p['O']
    return {'f': lambda x: evaluate(k, np.asarray(x, float), p),
            'lb': np.full(d, -100.0), 'ub': np.full(d, 100.0), 'f_opt': float(f_opt),
            'x_opt': np.array(x_opt, float)}
