"""
GWO, Grey Wolf Optimizer.

Mirjalili, S., Mirjalili, S.M., Lewis, A. (2014). Grey Wolf Optimizer. Advances in
Engineering Software 69, 46-61. doi:10.1016/j.advengsoft.2013.12.007

PARAMETERS
  N = 30        authors' GWO_main.m, "SearchAgents_no=30" (the paper text does not fix it)
  a: 2 -> 0     "components of a are linearly decreased from 2 to 0 over the course of
                iterations", Sec. 3.2.2, below Eq. (3.4). GWO.m line 70,
                a = 2 - l * (2 / Max_iter)
  A = 2 a r1 - a, C = 2 r2   Eqs. (3.3)-(3.4)
  X(t+1) = (X1 + X2 + X3) / 3   Eqs. (3.5)-(3.7)

Line by line port of the authors' GWO.m
  - evaluate-first structure (clipping, evaluation, leaders, then movement)
  - leaders without cascade (a new alpha does not push the old alpha to beta), as GWO.m
  - new scalar r1, r2 per individual, dimension and leader
  - non-elitist movement, the leaders are the memory

ONLY DEVIATION. Loop by budget, Max_iter = max_evals // N.
"""

import numpy as np


def gwo(f, lb, ub, max_evals, P0, seed, N = 30):
    """
    Grey Wolf Optimizer.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per iteration
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    P = np.array(P0, dtype = float)
    n, d = P.shape
    alpha_x, beta_x, delta_x = np.zeros(d), np.zeros(d), np.zeros(d)
    alpha_f, beta_f, delta_f = np.inf, np.inf, np.inf
    n_evals = 0
    max_it = max(1, max_evals // n)
    curve = []

    for l in range(max_it):
        # clipping, evaluation and leaders (without cascade, as GWO.m)
        for i in range(n):
            if n_evals >= max_evals:
                break
            P[i] = np.minimum(np.maximum(P[i], lb), ub)
            fx = f(P[i])
            n_evals += 1
            if fx < alpha_f:
                alpha_f, alpha_x = fx, P[i].copy()
            if fx > alpha_f and fx < beta_f:
                beta_f, beta_x = fx, P[i].copy()
            if fx > alpha_f and fx > beta_f and fx < delta_f:
                delta_f, delta_x = fx, P[i].copy()
        curve.append((n_evals, float(alpha_f)))
        if n_evals >= max_evals:
            break

        a = 2.0 - l * (2.0 / max_it) # decreases linearly from 2 to 0

        # movement of all wolves, Eqs. (3.3)-(3.7)
        for i in range(n):
            for j in range(d):
                a1 = 2.0 * a * rng.random() - a
                c1 = 2.0 * rng.random()
                x1 = alpha_x[j] - a1 * abs(c1 * alpha_x[j] - P[i, j])
                a2 = 2.0 * a * rng.random() - a
                c2 = 2.0 * rng.random()
                x2 = beta_x[j] - a2 * abs(c2 * beta_x[j] - P[i, j])
                a3 = 2.0 * a * rng.random() - a
                c3 = 2.0 * rng.random()
                x3 = delta_x[j] - a3 * abs(c3 * delta_x[j] - P[i, j])
                P[i, j] = (x1 + x2 + x3) / 3.0

    return alpha_x.copy(), float(alpha_f), curve
