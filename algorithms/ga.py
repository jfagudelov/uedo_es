"""
Real-coded GA, binary tournament, SBX crossover, polynomial mutation and elitism.

Deb, K., Agrawal, R.B. (1995). Simulated binary crossover for continuous search space.
Complex Systems 9, 115-148.
Deb, K., Goyal, M. (1996). A combined genetic adaptive search (GeneAS) for engineering
design. Computer Science and Informatics 26, 30-45.
Deb, K., Pratap, A., Agarwal, S., Meyarivan, T. (2002). A fast and elitist
multiobjective genetic algorithm: NSGA-II. IEEE Trans. Evol. Comput. 6(2), 182-197.
doi:10.1109/4235.996017

PARAMETERS
  N = 30              protocol of the MVO and GWO papers
  p_crossover = 0.9   NSGA-II (Deb et al. 2002, Sec. VI), "crossover probability of 0.9"
  eta_c = 20          NSGA-II, "distribution indexes ... eta_c = 20"
  p_mutation = 1 / d  NSGA-II, "mutation probability of 1/n"
  eta_m = 20          NSGA-II, "eta_m = 20"
  tournament_size = 2 binary tournament
  n_elite = 2         our choice, it makes the best-so-far curve monotone

Bounded SBX and mutation as realcross and real_mutate of Deb's NSGA-II code.
Real coding rather than binary because the domains are continuous.
DEVIATION. Loop by budget, each generation costs N - n_elite evaluations.
"""

import numpy as np


def tournament(rng, f_P, k):
    """Winner index of a tournament of size k (minimization)."""
    c = rng.integers(0, len(f_P), size = k)
    return int(c[np.argmin(f_P[c])])


def sbx(rng, p1, p2, lb, ub, d, eta_c, p_crossover):
    """Bounded SBX (realcross of NSGA-II), per coordinate with probability 0.5."""
    h1, h2 = p1.copy(), p2.copy()
    if rng.random() > p_crossover:
        return h1, h2
    for j in range(d):
        if rng.random() > 0.5 or abs(p1[j] - p2[j]) < 1e-14:
            continue
        y1, y2 = min(p1[j], p2[j]), max(p1[j], p2[j])
        yl, yu = lb[j], ub[j]
        u = rng.random()

        beta = 1.0 + 2.0 * (y1 - yl) / (y2 - y1)
        alpha = 2.0 - beta ** (-(eta_c + 1.0))
        bq = (u * alpha) ** (1.0 / (eta_c + 1.0)) if u <= 1.0 / alpha else \
            (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta_c + 1.0))
        c1 = 0.5 * ((y1 + y2) - bq * (y2 - y1))

        beta = 1.0 + 2.0 * (yu - y2) / (y2 - y1)
        alpha = 2.0 - beta ** (-(eta_c + 1.0))
        bq = (u * alpha) ** (1.0 / (eta_c + 1.0)) if u <= 1.0 / alpha else \
            (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta_c + 1.0))
        c2 = 0.5 * ((y1 + y2) + bq * (y2 - y1))

        c1, c2 = min(max(c1, yl), yu), min(max(c2, yl), yu)
        if rng.random() <= 0.5:
            h1[j], h2[j] = c2, c1
        else:
            h1[j], h2[j] = c1, c2
    return h1, h2


def polynomial_mutation(rng, x, lb, ub, d, eta_m, p_mutation):
    """Bounded polynomial mutation (real_mutate of NSGA-II)."""
    y = x.copy()
    for j in range(d):
        if rng.random() > p_mutation:
            continue
        yl, yu = lb[j], ub[j]
        if yu - yl < 1e-14:
            continue
        d1, d2 = (y[j] - yl) / (yu - yl), (yu - y[j]) / (yu - yl)
        r = rng.random()
        power = 1.0 / (eta_m + 1.0)
        if r <= 0.5:
            dq = (2.0 * r + (1.0 - 2.0 * r) * (1.0 - d1) ** (eta_m + 1.0)) ** power - 1.0
        else:
            dq = 1.0 - (2.0 * (1.0 - r) + 2.0 * (r - 0.5) * (1.0 - d2) ** (eta_m + 1.0)) ** power
        y[j] = min(max(y[j] + dq * (yu - yl), yl), yu)
    return y


def ga(f, lb, ub, max_evals, P0, seed, N = 30, p_crossover = 0.9, eta_c = 20.0,
       p_mutation = None, eta_m = 20.0, tournament_size = 2, n_elite = 2):
    """
    Generational GA with elitism.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per generation
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    P = np.array(P0, dtype = float)
    n, d = P.shape
    if p_mutation is None:
        p_mutation = 1.0 / d
    n_elite = int(min(max(0, n_elite), n - 2))

    f_P = np.full(n, np.inf)
    n_evals = 0
    for i in range(n):
        if n_evals >= max_evals:
            break
        f_P[i] = f(P[i])
        n_evals += 1
    i_best = int(np.argmin(f_P))
    x_best, f_best = P[i_best].copy(), float(f_P[i_best])
    n_children = n - n_elite
    curve = [(n_evals, f_best)]

    while n_evals < max_evals:
        order = np.argsort(f_P)
        children, f_children = [], []
        while len(children) < n_children and n_evals < max_evals:
            i1 = tournament(rng, f_P, tournament_size)
            i2 = tournament(rng, f_P, tournament_size)
            h1, h2 = sbx(rng, P[i1], P[i2], lb, ub, d, eta_c, p_crossover)
            for h in (h1, h2):
                if len(children) >= n_children or n_evals >= max_evals:
                    break
                h = polynomial_mutation(rng, h, lb, ub, d, eta_m, p_mutation)
                f_h = f(h)
                n_evals += 1
                children.append(h)
                f_children.append(f_h)
                if f_h < f_best:
                    f_best, x_best = float(f_h), h.copy()

        missing = n_children - len(children) # only when the budget ran out
        elites = list(order[:n_elite + missing])
        P = np.vstack([P[elites]] + ([np.array(children)] if children else []))
        f_P = np.concatenate([f_P[elites], np.array(f_children) if f_children else np.empty(0)])
        curve.append((n_evals, f_best))

    return x_best, f_best, curve
