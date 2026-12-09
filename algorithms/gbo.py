"""
GBO, Gradient-Based Optimizer.

Ahmadianfar, I., Bozorg-Haddad, O., Chu, X. (2020). Gradient-based optimizer: A new
metaheuristic optimization algorithm. Information Sciences 540, 131-159.
doi:10.1016/j.ins.2020.06.037

PARAMETERS (p. = page of the PDF)
  N        = 50    "population size ... set to 50" (Sec. 3.1, p. 11). GBO_Main.m, nP=50
  pr       = 0.5   Table 5 (p. 11). GBO.m line 31, pr = 0.5
  beta_min = 0.2   Table 5 and Eq. (14.2). GBO.m line 50
  beta_max = 1.2   Table 5 and Eq. (14.2). GBO.m line 50
  epsilon  = 5e-3 rand   GBO.m (Eq. 15)

Line by line port of the authors' GBO.m (including GradientSearchRule)
  - 4 indices fix(rand nP)+1, with repetition and possibly equal to i
  - DM is recomputed with a new rand after each call to the GSR (as in GBO.m)
  - LEO branch chosen by u1 < 0.5 as in GBO.m (the paper text says rand < 0.5)
  - worst-so-far updated online, greedy selection per individual

ONLY DEVIATION. Loop by budget, MaxIt = (max_evals - N) // N.
"""

import numpy as np


def gradient_search_rule(rng, ro1, best, worst, x, x_r1, dm, eps, x_m, flag):
    """GradientSearchRule of GBO.m (Eqs. 15-16 and 21-23)."""
    d = x.shape[0]
    delta = 2.0 * rng.random() * np.abs(x_m - x) # Eq. 16.2
    step = ((best - x_r1) + delta) / 2.0 # Eq. 16.1
    del_x = rng.random(d) * np.abs(step) # Eq. 16
    gsr = rng.standard_normal() * ro1 * (2.0 * del_x * x) / (best - worst + eps)
    xs = x - gsr + dm if flag == 1 else best - gsr + dm # Eq. 21
    yp = rng.random() * (0.5 * (xs + x) + rng.random() * del_x) # Eq. 22.6
    yq = rng.random() * (0.5 * (xs + x) - rng.random() * del_x) # Eq. 22.7
    return rng.standard_normal() * ro1 * (2.0 * del_x * x) / (yp - yq + eps) # Eq. 23


def gbo(f, lb, ub, max_evals, P0, seed, N = 50, pr = 0.5):
    """
    Gradient-Based Optimizer.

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
        beta = 0.2 + (1.2 - 0.2) * (1.0 - (it / max_it) ** 3) ** 2 # Eq. 14.2
        alpha = abs(beta * np.sin(3 * np.pi / 2 + np.sin(3 * np.pi / 2 * beta))) # Eq. 14.1

        for i in range(n):
            if n_evals >= max_evals:
                break
            r1, r2, r3, r4 = rng.integers(0, n, size = 4)
            x_m = (P[r1] + P[r2] + P[r3] + P[r4]) / 4.0
            ro = alpha * (2.0 * rng.random() - 1.0)
            ro1 = alpha * (2.0 * rng.random() - 1.0)
            eps = 5e-3 * rng.random()

            dm = rng.random() * ro * (x_best - P[r1]) # Eq. 18
            gsr = gradient_search_rule(rng, ro1, x_best, worst_x, P[i], P[r1], dm, eps, x_m, 1)
            dm = rng.random() * ro * (x_best - P[r1])
            x1 = P[i] - gsr + dm # Eq. 25

            dm = rng.random() * ro * (P[r1] - P[r2])
            gsr = gradient_search_rule(rng, ro1, x_best, worst_x, P[i], P[r1], dm, eps, x_m, 2)
            dm = rng.random() * ro * (P[r1] - P[r2])
            x2 = x_best - gsr + dm # Eq. 26

            x_new = np.empty(d)
            for j in range(d): # Eq. 27
                ro_j = alpha * (2.0 * rng.random() - 1.0)
                x3_j = P[i, j] - ro_j * (x2[j] - x1[j])
                ra, rb = rng.random(), rng.random()
                x_new[j] = ra * (rb * x1[j] + (1 - rb) * x2[j]) + (1 - ra) * x3_j

            if rng.random() < pr: # LEO, Eq. 28
                k = rng.integers(0, n)
                f1 = -1.0 + 2.0 * rng.random()
                f2 = -1.0 + 2.0 * rng.random()
                ro_l = alpha * (2.0 * rng.random() - 1.0)
                x_k = lb + rng.random(d) * (ub - lb) # Eq. 28.8
                l1 = 1.0 if rng.random() < 0.5 else 0.0
                u1 = l1 * 2.0 * rng.random() + (1 - l1)
                u2 = l1 * rng.random() + (1 - l1)
                u3 = l1 * rng.random() + (1 - l1)
                l2 = 1.0 if rng.random() < 0.5 else 0.0
                x_p = (1 - l2) * P[k] + l2 * x_k # Eq. 28.7
                common = (f1 * (u1 * x_best - u2 * x_p)
                          + f2 * ro_l * (u3 * (x2 - x1) + u2 * (P[r1] - P[r2])) / 2.0)
                x_new = x_new + common if u1 < 0.5 else x_best + common

            x_new = np.minimum(np.maximum(x_new, lb), ub)
            f_new = f(x_new)
            n_evals += 1
            if f_new < f_P[i]: # greedy selection
                P[i], f_P[i] = x_new, f_new
                if f_P[i] < f_best:
                    x_best, f_best = P[i].copy(), f_P[i]
            if f_P[i] > worst_f: # worst so far, as in GBO.m
                worst_x, worst_f = P[i].copy(), f_P[i]

        curve.append((n_evals, float(f_best)))
        if n_evals >= max_evals:
            break

    return x_best, float(f_best), curve
