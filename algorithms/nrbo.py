"""
NRBO, Newton-Raphson-Based Optimizer.

Sowmya, R., Premkumar, M., Jangir, P. (2024). Newton-Raphson-based optimizer: A new
population-based metaheuristic algorithm for continuous optimization problems.
Engineering Applications of Artificial Intelligence 128, 107532.
doi:10.1016/j.engappai.2023.107532

PARAMETERS
  N  = 30    authors' NRBO_Main.m, "Population=30"
  DF = 0.6   NRBO.m line 29, "DF = 0.6" (Deciding Factor of the Trap Avoidance Operator)
  delta = (1 - 2 it / MaxIt)^5   NRBO.m line 57

Line by line port of the authors' NRBO.m and SearchRule.m
  - a1, a2 = randperm(N, 2), different from each other
  - scalar mean(Xa + X) in SearchRule, as in the MATLAB code
  - per-coordinate update with the a1/a2 asymmetry of the original code
  - TAO with a vector population mean and branch by u1 < 0.5

DEVIATIONS
  1. Loop by budget, MaxIt = (max_evals - N) // N.
  2. Denominators exactly zero are replaced by 1e-12 (the MATLAB code gives Inf/NaN).
"""

import numpy as np


def search_rule(rng, best, worst, x, rho):
    """SearchRule.m with Flag = 1."""
    d = x.shape[0]
    del_x = rng.random(d) * np.abs(best - x)
    den = 2.0 * (best + worst - 2.0 * x)
    den = np.where(den == 0.0, 1e-12, den)
    nrsr = rng.standard_normal() * ((best - worst) * del_x) / den
    xa = x - nrsr + rho
    r1, r2 = rng.random(), rng.random()
    mean = np.mean(xa + x) # scalar mean, as in the MATLAB code
    yp = r1 * (mean + r1 * del_x)
    yq = r2 * (mean - r2 * del_x)
    den2 = 2.0 * (yp + yq - 2.0 * x)
    den2 = np.where(den2 == 0.0, 1e-12, den2)
    return rng.standard_normal() * ((yp - yq) * del_x) / den2


def nrbo(f, lb, ub, max_evals, P0, seed, N = 30, DF = 0.6):
    """
    Newton-Raphson-Based Optimizer.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per iteration
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    P = np.array(P0, dtype = float)
    n, d = P.shape
    f_P = np.array([f(P[i]) for i in range(n)])
    n_evals = n
    order = np.argsort(f_P)
    x_best, f_best = P[order[0]].copy(), f_P[order[0]]
    worst_x, worst_f = P[order[-1]].copy(), f_P[order[-1]]
    max_it = max(1, (max_evals - n_evals) // n)
    curve = [(n_evals, float(f_best))]

    for it in range(1, max_it + 1):
        delta = (1.0 - 2.0 * it / max_it) ** 5

        for i in range(n):
            if n_evals >= max_evals:
                break
            a1, a2 = rng.choice(n, size = 2, replace = False)
            rho = rng.random() * (x_best - P[i]) + rng.random() * (P[a1] - P[a2])
            nrsr = search_rule(rng, x_best, worst_x, P[i], rho)
            x1 = P[i] - nrsr + rho
            x2 = x_best - nrsr + rho

            x_upd = np.empty(d)
            for j in range(d):
                x3_j = P[i, j] - delta * (x2[j] - x1[j])
                b1, b2 = rng.random(), rng.random()
                x_upd[j] = b1 * (b1 * x1[j] + (1 - b2) * x2[j]) + (1 - b2) * x3_j

            if rng.random() < DF: # Trap Avoidance Operator
                theta1 = -1.0 + 2.0 * rng.random()
                theta2 = -0.5 + rng.random()
                beta = 1.0 if rng.random() < 0.5 else 0.0
                u1 = beta * 3.0 * rng.random() + (1 - beta)
                u2 = beta * rng.random() + (1 - beta)
                common = (theta1 * (u1 * x_best - u2 * P[i])
                          + theta2 * delta * (u1 * np.mean(P, axis = 0) - u2 * P[i]))
                x_new = x_upd + common if u1 < 0.5 else x_best + common
            else:
                x_new = x_upd

            x_new = np.minimum(np.maximum(x_new, lb), ub)
            f_new = f(x_new)
            n_evals += 1
            if f_new < f_P[i]:
                P[i], f_P[i] = x_new, f_new
                if f_P[i] < f_best:
                    x_best, f_best = P[i].copy(), f_P[i]
            if f_P[i] > worst_f:
                worst_x, worst_f = P[i].copy(), f_P[i]

        curve.append((n_evals, float(f_best)))
        if n_evals >= max_evals:
            break

    return x_best, float(f_best), curve
