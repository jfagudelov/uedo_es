"""
ABC, Artificial Bee Colony. (The file is not called abc.py because abc is a module of the
Python standard library.)

Karaboga, D., Basturk, B. (2007). A powerful and efficient algorithm for numerical
function optimization: artificial bee colony (ABC) algorithm. Journal of Global
Optimization 39, 459-471. doi:10.1007/s10898-007-9149-x
Karaboga, D., Akay, B. (2009). A comparative study of Artificial Bee Colony algorithm.
Applied Mathematics and Computation 214, 108-132. doi:10.1016/j.amc.2009.03.090

PARAMETERS
  N = 30          size of the COLONY (employed + onlookers). Sources SN = N / 2 = 15
                  (Karaboga's convention, Sec. 2 of Karaboga & Basturk 2007)
  limit = SN d    Karaboga & Akay (2009), "limit = SN x D"
  v_ij = x_ij + phi (x_ij - x_kj), phi in U(-1, 1), a single coordinate j, k != i
  p_i = 0.9 fit_i / max(fit) + 0.1   Karaboga's C code (CalculateProbabilities)
  fit = 1 / (1 + f) if f >= 0, 1 + |f| if f < 0
  a single scout per cycle, on the source with the largest counter if above the limit

DEVIATION. Loop by budget. A cycle costs 2 SN evaluations plus at most one for the scout.
"""

import numpy as np


def fitness(value):
    """Cost to fitness of the original ABC (CalculateFitness)."""
    return 1.0 / (1.0 + value) if value >= 0.0 else 1.0 + abs(value)


def neighbor(rng, X, i, lb, ub, d, sn):
    """Neighbor solution, perturbs a single coordinate (Eq. 2 of Karaboga & Basturk)."""
    j = rng.integers(0, d)
    k = rng.integers(0, sn)
    while k == i and sn > 1:
        k = rng.integers(0, sn)
    phi = -1.0 + 2.0 * rng.random()
    v = X[i].copy()
    v[j] = X[i, j] + phi * (X[i, j] - X[k, j])
    return np.minimum(np.maximum(v, lb), ub)


def abc(f, lb, ub, max_evals, P0, seed, N = 30, limit = None):
    """
    Artificial Bee Colony. Uses the first SN = N / 2 rows of P0 as food sources.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per cycle
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    P0 = np.array(P0, dtype = float)
    d = P0.shape[1]
    sn = max(2, N // 2)
    if limit is None:
        limit = sn * d
    X = P0[:sn].copy()

    f_X = np.full(sn, np.inf)
    n_evals = 0
    for i in range(sn):
        if n_evals >= max_evals:
            break
        f_X[i] = f(X[i])
        n_evals += 1
    fit = np.array([fitness(v) for v in f_X])
    trial = np.zeros(sn, dtype = int)
    i_best = int(np.argmin(f_X))
    x_best, f_best = X[i_best].copy(), float(f_X[i_best])
    curve = [(n_evals, f_best)]

    while n_evals < max_evals:
        for i in range(sn): # employed bees
            if n_evals >= max_evals:
                break
            v = neighbor(rng, X, i, lb, ub, d, sn)
            f_v = f(v)
            n_evals += 1
            if f_v < f_X[i]:
                X[i], f_X[i], fit[i], trial[i] = v, f_v, fitness(f_v), 0
            else:
                trial[i] += 1

        fit_max = np.max(fit) # onlooker bees
        prob = 0.9 * fit / (fit_max if fit_max > 0.0 else 1.0) + 0.1
        i, assigned = 0, 0
        while assigned < sn and n_evals < max_evals:
            if rng.random() < prob[i]:
                assigned += 1
                v = neighbor(rng, X, i, lb, ub, d, sn)
                f_v = f(v)
                n_evals += 1
                if f_v < f_X[i]:
                    X[i], f_X[i], fit[i], trial[i] = v, f_v, fitness(f_v), 0
                else:
                    trial[i] += 1
            i = (i + 1) % sn

        i_min = int(np.argmin(f_X)) # the best is stored before the scout
        if f_X[i_min] < f_best:
            f_best, x_best = float(f_X[i_min]), X[i_min].copy()

        i_max = int(np.argmax(trial)) # one scout per cycle
        if trial[i_max] > limit and n_evals < max_evals:
            X[i_max] = lb + rng.random(d) * (ub - lb)
            f_X[i_max] = f(X[i_max])
            n_evals += 1
            fit[i_max] = fitness(f_X[i_max])
            trial[i_max] = 0
            if f_X[i_max] < f_best:
                f_best, x_best = float(f_X[i_max]), X[i_max].copy()

        curve.append((n_evals, f_best))

    return x_best, f_best, curve
