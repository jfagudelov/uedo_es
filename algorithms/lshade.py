"""
L-SHADE, SHADE with linear population size reduction.

Tanabe, R., Fukunaga, A. (2014). Improving the search performance of SHADE using linear
population size reduction. Proc. IEEE CEC 2014, 1658-1665. doi:10.1109/CEC.2014.6900380
Winner of CEC 2014. Reference code, Tanabe's lshade.cc, which is also the base of jSO
(the commented lines of jSO's main.cc keep the L-SHADE values).

PARAMETERS
  N = None          N_init = round(18 D), paper Sec. IV. main.cc line 55
  H = 6             historical memory. main.cc line 56
  p = 0.11          current-to-pbest. main.cc line 58
  archive_rate      |A| = round(2.6 N). main.cc line 57
  N_min = 4         final population size
  M_F = M_CR = 0.5 at the start, CR ~ N(M_CR, 0.1), F ~ Cauchy(M_F, 0.1)
  memory, weighted Lehmer mean of F and CR, terminal value when M_CR is already terminal
  or max(S_CR) = 0 (Alg. 1 of the paper)

Selection, u <= x replaces. Only a strictly better child sends the parent to the archive
and counts F, CR as a success. Linear reduction by consumed evaluations.
DEVIATION. If the budget runs out in the middle of a generation the run stops there.
"""

import numpy as np

from algorithms.shade_common import population, positive_cauchy, midpoint_repair, weighted_lehmer


def lshade(f, lb, ub, max_evals, P0, seed, N = None, H = 6, p = 0.11, archive_rate = 2.6,
           N_min = 4):
    """
    L-SHADE.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per generation
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    d = len(lb)
    P = population(P0, lb, ub, seed, N if N is not None else int(round(18 * d)))
    n_init = len(P)
    f_P = np.array([f(x) for x in P])
    n_evals = n_init
    mem_f, mem_cr = 0.5 * np.ones(H), 0.5 * np.ones(H) # nan = terminal value of M_CR
    k = 0
    archive = []
    i_b = int(np.argmin(f_P))
    x_best, f_best = P[i_b].copy(), float(f_P[i_b])
    curve = [(n_evals, f_best)]

    while n_evals < max_evals and len(P) > 1:
        n_act = len(P)
        order = np.argsort(f_P)
        s_f, s_cr, gains = [], [], []
        P_new, f_new = P.copy(), f_P.copy() # generational selection as in lshade.cc
        for i in range(n_act):
            if n_evals >= max_evals:
                break
            r = rng.integers(0, H)
            cr = 0.0 if np.isnan(mem_cr[r]) else float(np.clip(rng.normal(mem_cr[r], 0.1), 0.0, 1.0))
            F = positive_cauchy(rng, mem_f[r])
            xp = P[order[rng.integers(0, max(2, int(round(p * n_act))))]]
            r1 = rng.integers(0, n_act)
            while r1 == i:
                r1 = rng.integers(0, n_act)
            r2 = rng.integers(0, n_act + len(archive))
            while r2 == i or r2 == r1:
                r2 = rng.integers(0, n_act + len(archive))
            x_r2 = P[r2] if r2 < n_act else archive[r2 - n_act]
            v = P[i] + F * (xp - P[i]) + F * (P[r1] - x_r2) # current-to-pbest/1
            cross = rng.random(d) < cr
            cross[rng.integers(0, d)] = True
            u = midpoint_repair(np.where(cross, v, P[i]), P[i], lb, ub)
            fu = f(u)
            n_evals += 1
            if fu < f_P[i]:
                archive.append(P[i].copy())
                s_f.append(F)
                s_cr.append(cr)
                gains.append(f_P[i] - fu)
            if fu <= f_P[i]:
                P_new[i], f_new[i] = u, fu
            if fu < f_best:
                x_best, f_best = u.copy(), float(fu)
        P, f_P = P_new, f_new

        if s_f: # weighted Lehmer mean in both memories
            w = np.array(gains) / np.sum(gains)
            if np.isnan(mem_cr[k]) or max(s_cr) == 0.0:
                mem_cr[k] = np.nan
            else:
                mem_cr[k] = weighted_lehmer(np.array(s_cr), w)
            mem_f[k] = weighted_lehmer(np.array(s_f), w)
            k = (k + 1) % H

        n_target = max(N_min, int(round(n_init + (N_min - n_init) * n_evals / max_evals)))
        if n_target < len(P): # the worst are removed
            best = np.argsort(f_P)[:n_target]
            P, f_P = P[best], f_P[best]
        while len(archive) > int(round(archive_rate * len(P))):
            archive.pop(rng.integers(0, len(archive)))
        curve.append((n_evals, f_best))

    return x_best, f_best, curve
