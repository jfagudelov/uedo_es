"""
PSO, Particle Swarm Optimization with decreasing inertia weight.

Kennedy, J., Eberhart, R. (1995). Particle swarm optimization. Proc. IEEE ICNN,
1942-1948. doi:10.1109/ICNN.1995.488968
Shi, Y., Eberhart, R. (1998). A modified particle swarm optimizer. Proc. IEEE CEC,
69-73. doi:10.1109/ICEC.1998.699146
Reference code, PSO.py of EvoloPy (Faris, Aljarah, Mirjalili et al.), the version used as a
baseline by the MVO and GWO papers.

PARAMETERS
  N = 30            protocol of the MVO and GWO papers (30 agents)
  c1 = c2 = 2       Kennedy & Eberhart (1995). EvoloPy PSO.py lines 42-43
  w_max = 0.9       Shi & Eberhart (1998). EvoloPy PSO.py line 40
  w_min = 0.2       EvoloPy PSO.py line 41 (Shi & Eberhart recommend 0.4)
  v_max_frac = 0.1  v_max = 0.1 (ub - lb). DEVIATION, EvoloPy uses an absolute Vmax = 6,
                    which makes no sense across domains of different ranges
  v = w v + c1 r1 (pbest - x) + c2 r2 (gbest - x), r1 and r2 per particle and dimension
  w = w_max - l (w_max - w_min) / max_it, zero initial velocity

Evaluate-first structure, as EvoloPy PSO.py and GWO.m.
DEVIATION. Loop by budget, max_it = max_evals // N.
"""

import numpy as np


def pso(f, lb, ub, max_evals, P0, seed, N = 30, w_max = 0.9, w_min = 0.2,
        c1 = 2.0, c2 = 2.0, v_max_frac = 0.1):
    """
    PSO with decreasing inertia.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per iteration
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    P = np.array(P0, dtype = float)
    n, d = P.shape
    v_max = v_max_frac * (ub - lb)
    V = np.zeros((n, d))
    x_pbest, f_pbest = P.copy(), np.full(n, np.inf)
    x_best, f_best = P[0].copy(), np.inf
    n_evals = 0
    max_it = max(1, max_evals // n)
    curve = []

    for l in range(max_it):
        for i in range(n): # clipping, evaluation and memories
            if n_evals >= max_evals:
                break
            P[i] = np.minimum(np.maximum(P[i], lb), ub)
            fx = f(P[i])
            n_evals += 1
            if fx < f_pbest[i]:
                f_pbest[i], x_pbest[i] = fx, P[i].copy()
            if fx < f_best:
                f_best, x_best = fx, P[i].copy()
        curve.append((n_evals, float(f_best)))
        if n_evals >= max_evals:
            break

        w = w_max - (l + 1) * ((w_max - w_min) / max_it)
        r1 = rng.random((n, d))
        r2 = rng.random((n, d))
        V = w * V + c1 * r1 * (x_pbest - P) + c2 * r2 * (x_best[None, :] - P)
        V = np.clip(V, -v_max, v_max)
        P = P + V

    return x_best, float(f_best), curve
