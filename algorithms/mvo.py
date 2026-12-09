"""
MVO, Multi-Verse Optimizer.

Mirjalili, S., Mirjalili, S.M., Hatamlou, A. (2016). Multi-Verse Optimizer: a
nature-inspired algorithm for global optimization. Neural Computing and Applications
27, 495-513. doi:10.1007/s00521-015-1870-7

PARAMETERS (page = page of the PDF)
  N        = 30    "the number of universes is 30" (Sec. 4, p. 9)
  WEP_min  = 0.2   Eq. (3.3), "min is the minimum (0.2 in this paper)" (p. 7)
  WEP_max  = 1.0   Eq. (3.3), "max is the maximum (1 in this paper)" (p. 7)
  p        = 6     Eq. (3.4), "p (in this paper equals 6)" (p. 7). Page 9 says
                   "TDR is decreased from 0.6 to 0", but Eq. (3.4) with p = 6 goes from ~1
                   to 0 (and so does the authors' code). Eq. (3.4) is followed

Where the paper is silent, EvoloPy MVO.py (Faris, Aljarah and Mirjalili), a port of MVO.m, is
followed (normr of the fitness, roulette RouletteWheelSelection(-NI), elite universe carried over).

ONLY DEVIATIONS
  1. The loop is governed by the budget. L = (max_evals - N) // (N - 1) iterations.
  2. The elite universe is not re-evaluated (its value does not change), so an
     iteration costs N - 1 evaluations.
"""

import numpy as np


def roulette(rng, weights, n_samples):
    """The authors' RouletteWheelSelection.m, vectorized. Returns indices 0..n-1."""
    cumulative = np.cumsum(weights)
    threshold = rng.random(n_samples) * cumulative[-1]
    exceeds = cumulative[None, :] > threshold[:, None]
    index = np.argmax(exceeds, axis = 1)
    index[~exceeds.any(axis = 1)] = 0 # fallback of the original code (index 1 in MATLAB)
    return index


def mvo(f, lb, ub, max_evals, P0, seed, N = 30, WEP_min = 0.2, WEP_max = 1.0, p = 6.0):
    """
    Multi-Verse Optimizer.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per iteration
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    X = np.array(P0, dtype = float)
    n, d = X.shape
    F = np.array([f(x) for x in X], dtype = float)
    n_evals = n
    ib = int(np.argmin(F))
    x_best, f_best = X[ib].copy(), float(F[ib])
    curve = [(n_evals, f_best)]

    L = max(1, (max_evals - n) // (n - 1))
    for t in range(1, L + 1):
        WEP = WEP_min + t * (WEP_max - WEP_min) / L # Eq. (3.3)
        TDR = 1.0 - t ** (1.0 / p) / L ** (1.0 / p) # Eq. (3.4)

        order = np.argsort(F)
        SU, SF = X[order], F[order]
        norm = np.linalg.norm(SF)
        NI_sorted = SF / norm if norm > 0 else np.zeros(n) # MATLAB normr
        NI = np.empty(n)
        NI[order] = NI_sorted # NI(U_i) of each universe, Eq. (3.1)
        elite = order[0]

        Xn = X.copy()
        # Eq. (3.1) white and black holes
        black = rng.random((n, d)) < NI[:, None]
        white = roulette(rng, -NI_sorted, int(black.sum()))
        rows, cols = np.nonzero(black)
        Xn[rows, cols] = SU[white, cols]
        # Eq. (3.2) wormholes toward the best universe
        worm = rng.random((n, d)) < WEP
        r3 = rng.random((n, d))
        r4 = rng.random((n, d))
        step = TDR * ((ub - lb) * r4 + lb)
        Xw = np.where(r3 < 0.5, x_best + step, x_best - step)
        Xn = np.where(worm, Xw, Xn)
        Xn[elite] = X[elite] # elitism, Sec. 4.4
        Xn = np.clip(Xn, lb, ub)

        for i in range(n):
            if i == elite:
                continue
            fi = float(f(Xn[i]))
            n_evals += 1
            X[i], F[i] = Xn[i], fi # unconditional overwrite (Appendix 1)
            if fi < f_best:
                x_best, f_best = Xn[i].copy(), fi
        curve.append((n_evals, f_best))

    return x_best, f_best, curve
