"""
NL-SHADE-LBC, non-linear population reduction and linear bias change in the adaptation.

Stanovov, V., Akhmedova, S., Semenkin, E. (2022). NL-SHADE-LBC algorithm with linear
parameter adaptation bias change for CEC 2022 numerical optimization. Proc. IEEE CEC 2022,
1-8. doi:10.1109/CEC55065.2022.9870295
Second in CEC 2022. Authors' code nl_shade_lbc.cpp (github.com/P-N-Suganthan/2022-SO-BO,
Codes_of_Top_ranked_Algorithm).

PARAMETERS (nl_shade_lbc.cpp, main and Optimizer::Initialize)
  N = None          N_init = 23 D ("OptZ.Initialize(GNVars*23, ...)")
  H_factor = 20     H = 20 D
  archive_rate = 1  |A| = current N
  N_min = 4
  M_F = 0.5, M_CR = 0.9 at the start
  p_init_F = 3.5, p_init_CR = 1.0, p_end = 1.5, m = 1.5   (MWLp1, MWLp2, LBC_fin, MWLm)
    memory, M = (M + sum(w S^q) / sum(w S^(q - m))) / 2 with q linear in the budget,
    from p_init to p_end. Without successes, M_F = M_CR = 0.5 in the current cell
  archive_prob = 0.5   r2 comes from the archive with this probability (ArchProbs, fixed)
  pbest, top max(2, N (0.2 + 0.1 nfe / max))
  r2 from the population with rank pressure, P(rank i) proportional to exp(-i / N)
  the CR values are generated, sorted, and the best individual receives the smallest
  mutant out of bounds, F and indices are resampled up to 100 times, then midpoint
  N = round((N_min - N_max) r^(1 - r) + N_max) with r = nfe / max, the worst are removed
  full archive, a random cell not better than the parent is searched (up to |A| attempts)

Generational selection. u <= x replaces and the parent goes to the archive (also on ties).
Success only if u < x.
The resampling of F uses the last memory index drawn in the generation, as the C++ does
(MemoryCurrentIndex).
DEVIATIONS. Bounds lb, ub of the problem (the C++ fixes them to [-100, 100]). If the budget
runs out in the middle of a generation the run stops there.
"""

import numpy as np

from algorithms.shade_common import population, positive_cauchy, midpoint_repair


def biased_lehmer(s, w, q, m):
    """sum(w s^q) / sum(w s^(q - m)), 0.5 when the denominator is almost zero (MeanWL_general)."""
    den = np.sum(w * s ** (q - m))
    return 0.5 if abs(den) <= 1e-6 else float(np.sum(w * s ** q) / den)


def nonlinear_size(N_min, N_max, n_evals, max_evals):
    r = n_evals / max_evals
    return int(round((N_min - N_max) * r ** (1.0 - r) + N_max))


def add_to_archive(rng, arch_x, arch_f, x, fx, arch_size):
    """CopyToArchive. When full, a random cell not better than fx is searched."""
    if len(arch_x) < arch_size:
        arch_x.append(x)
        arch_f.append(fx)
        return
    if arch_size <= 0:
        return
    j = rng.integers(0, arch_size)
    for _ in range(arch_size):
        if arch_f[j] >= fx:
            break
        j = rng.integers(0, arch_size)
    arch_x[j], arch_f[j] = x, fx


def nl_shade_lbc(f, lb, ub, max_evals, P0, seed, N = None, H_factor = 20, archive_rate = 1.0,
                 N_min = 4, p_init_F = 3.5, p_init_CR = 1.0, p_end = 1.5, m = 1.5,
                 archive_prob = 0.5):
    """
    NL-SHADE-LBC.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per generation
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    d = len(lb)
    P = population(P0, lb, ub, seed, N if N is not None else 23 * d)
    N_max = len(P)
    H = H_factor * d
    f_P = np.array([f(x) for x in P])
    n_evals = N_max
    mem_f, mem_cr = 0.5 * np.ones(H), 0.9 * np.ones(H)
    k = 0
    arch_x, arch_f = [], []
    arch_size = int(N_max * archive_rate)
    i_b = int(np.argmin(f_P))
    x_best, f_best = P[i_b].copy(), float(f_P[i_b])
    curve = [(n_evals, f_best)]

    while n_evals < max_evals:
        n_act = len(P)
        order = np.argsort(f_P, kind = 'stable')
        rank = np.empty(n_act, dtype = int)
        rank[order] = np.arange(n_act) # 0 = best
        weights = np.exp(-np.arange(n_act) / n_act)
        weights /= weights.sum()
        top = max(2, int(n_act * (0.1 / max_evals * n_evals + 0.2)))
        idx = rng.integers(0, H, size = n_act)
        CRs = np.sort(np.clip(rng.normal(mem_cr[idx], 0.1), 0.0, 1.0))
        Fs = np.array([positive_cauchy(rng, mem_f[j]) for j in idx])
        last = idx[-1]

        U = P.copy()
        f_U = np.full(n_act, np.inf) # not evaluated, does not enter the selection
        for i in range(n_act):
            if n_evals >= max_evals:
                break
            cr = CRs[rank[i]] # the best receives the smallest CR
            for attempt in range(100):
                if attempt > 0:
                    Fs[i] = positive_cauchy(rng, mem_f[last])
                i_pb = order[rng.integers(0, top)]
                for _ in range(25):
                    if i_pb != i:
                        break
                    i_pb = order[rng.integers(0, top)]
                r1 = rng.integers(0, n_act)
                for _ in range(25):
                    if r1 != i_pb:
                        break
                    r1 = rng.integers(0, n_act)
                if rng.random() > archive_prob or not arch_x:
                    r2 = order[rng.choice(n_act, p = weights)] # rank pressure
                    for _ in range(25):
                        if r2 not in (i, i_pb, r1):
                            break
                        r2 = order[rng.choice(n_act, p = weights)]
                    x_r2 = P[r2]
                else:
                    x_r2 = arch_x[rng.integers(0, len(arch_x))]
                v = P[i] + Fs[i] * (P[i_pb] - P[i]) + Fs[i] * (P[r1] - x_r2)
                cross = rng.random(d) < cr
                cross[rng.integers(0, d)] = True
                u = np.where(cross, v, P[i])
                if np.all(u >= lb) and np.all(u <= ub):
                    break
            U[i] = midpoint_repair(u, P[i], lb, ub)
            f_U[i] = f(U[i])
            n_evals += 1
            if f_U[i] < f_best:
                x_best, f_best = U[i].copy(), float(f_U[i])

        s_f, s_cr, gains = [], [], []
        for i in range(n_act):
            if f_U[i] < f_P[i]:
                gains.append(f_P[i] - f_U[i])
                s_f.append(Fs[i])
                s_cr.append(CRs[rank[i]])
            if f_U[i] <= f_P[i]:
                add_to_archive(rng, arch_x, arch_f, P[i].copy(), f_P[i], arch_size)
                P[i], f_P[i] = U[i], f_U[i]

        # non-linear reduction of population and archive, order preserved (RemoveWorst)
        n_target = min(max(nonlinear_size(N_min, N_max, n_evals, max_evals), N_min), N_max)
        arch_size = max(int(nonlinear_size(N_min, N_max, n_evals, max_evals) * archive_rate), N_min)
        del arch_x[arch_size:], arch_f[arch_size:]
        if n_target < len(P):
            keep = np.sort(np.argsort(f_P, kind = 'stable')[:n_target])
            P, f_P = P[keep], f_P[keep]

        left = (max_evals - n_evals) / max_evals # linear bias change (LBC)
        if s_f:
            w = np.array(gains) / np.sum(gains)
            q_f = p_end + (p_init_F - p_end) * left
            q_cr = p_end + (p_init_CR - p_end) * left
            mem_f[k] = (mem_f[k] + biased_lehmer(np.array(s_f), w, q_f, m)) * 0.5
            mem_cr[k] = (mem_cr[k] + biased_lehmer(np.array(s_cr), w, q_cr, m)) * 0.5
            k = (k + 1) % H
        else:
            mem_f[k], mem_cr[k] = 0.5, 0.5
        curve.append((n_evals, f_best))

    return x_best, f_best, curve
