"""
jSO, iL-SHADE with the current-to-pbest-w/1 mutation.

Brest, J., Maucec, M.S., Boskovic, B. (2017). Single objective real-parameter optimization,
algorithm jSO. Proc. IEEE CEC 2017, 1311-1318. doi:10.1109/CEC.2017.7969456
Best DE of CEC 2017. Authors' code (lshade.cc, main.cc) from the package
jSO-SOURCE-RESULTS-29May2017 of the competition repository
(github.com/P-N-Suganthan/CEC2017-BoundContrained, Codes-of-Top-Methods-and-results.zip).
jsoa.py reuses this core and only changes the archive.

PARAMETERS (main.cc and lshade.cc)
  N = None        N_init = round(25 ln(D) sqrt(D)). main.cc line 64
  H = 5           main.cc line 65. The last cell is always read as 0.9 (M_F and M_CR)
  p_max = 0.25    main.cc line 67. After each reduction p = 0.25 (1 - 0.5 nfe / max)
  archive_rate    |A| = N, main.cc line 66 (g_arc_rate = 1)
  N_min = 4
  M_F = 0.3, M_CR = 0.8 at the start (lshade.cc, "// jSO")
  CR ~ N(M_CR, 0.1), CR = 0 if M_CR < 0. CR >= 0.7 if nfe < 0.25 max, >= 0.6 if nfe < 0.5 max
  F ~ Cauchy(M_F, 0.1), F <= 0.7 if nfe < 0.6 max
  Fw = 0.7 F, 0.8 F, 1.2 F with cuts at 0.2 and 0.4 of the budget
  v = x + Fw (x_pbest - x) + F (x_r1 - x_r2)
  pbest different from the target in the first half of the budget (iL-SHADE)
  memory, (weighted Lehmer mean + old value) / 2 for F and CR (iL-SHADE). Terminal CR (-1)
  only if sum(w S_CR) = 0, averaged with the old value as in lshade.cc

As in lshade.cc, the parameters of a generation use the nfe at the start of the generation
and selection is generational (u <= x replaces, only a strictly better child sends the parent
to the archive and counts as a success).
DEVIATION. If the budget runs out in the middle of a generation, the children not evaluated
do not enter the selection.
"""

import math

import numpy as np

from algorithms.shade_common import population, positive_cauchy, midpoint_repair, weighted_lehmer


def jso_core(f, lb, ub, max_evals, P0, seed, N, H, p_max, archive_rate, N_min,
             progressive, A_p):
    """
    Main loop of jSO. progressive = False is jSO, True is jSOa (see add_to_archive).

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per generation
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    d = len(lb)
    P = population(P0, lb, ub, seed, N if N is not None else int(round(25 * math.log(d) * math.sqrt(d))))
    n_init = len(P)
    f_P = np.array([f(x) for x in P])
    n_evals = n_init
    mem_f, mem_cr = 0.3 * np.ones(H), 0.8 * np.ones(H)
    k = 0
    arch_x, arch_f = [], [] # arch_f is used only by jSOa
    arch_size = int(round(n_init * archive_rate))
    # floor of 2 as after each reduction. With p_num = 1 the pbest loop never ends.
    # The published populations never reach it, so it does not change any run of the paper
    p_num = max(2, int(round(n_init * p_max)))
    i_b = int(np.argmin(f_P))
    x_best, f_best = P[i_b].copy(), float(f_P[i_b])
    curve = [(n_evals, f_best)]

    while n_evals < max_evals:
        n_act = len(P)
        order = np.argsort(f_P)
        fr = n_evals / max_evals # fixed during the generation, as in lshade.cc
        U = np.empty_like(P)
        Fs, CRs = np.empty(n_act), np.empty(n_act)
        for i in range(n_act):
            r = rng.integers(0, H)
            mu_f, mu_cr = (0.9, 0.9) if r == H - 1 else (mem_f[r], mem_cr[r])
            cr = 0.0 if mu_cr < 0 else float(np.clip(rng.normal(mu_cr, 0.1), 0.0, 1.0))
            if fr < 0.25:
                cr = max(cr, 0.7)
            if fr < 0.5:
                cr = max(cr, 0.6)
            F = positive_cauchy(rng, mu_f)
            if fr < 0.6:
                F = min(F, 0.7)
            i_pb = order[rng.integers(0, p_num)]
            while fr < 0.5 and i_pb == i:
                i_pb = order[rng.integers(0, p_num)]
            r1 = rng.integers(0, n_act)
            while r1 == i:
                r1 = rng.integers(0, n_act)
            r2 = rng.integers(0, n_act + len(arch_x))
            while r2 == i or r2 == r1:
                r2 = rng.integers(0, n_act + len(arch_x))
            x_r2 = P[r2] if r2 < n_act else arch_x[r2 - n_act]
            Fw = F * (0.7 if fr < 0.2 else 0.8 if fr < 0.4 else 1.2)
            v = P[i] + Fw * (P[i_pb] - P[i]) + F * (P[r1] - x_r2)
            cross = rng.random(d) < cr
            cross[rng.integers(0, d)] = True
            U[i] = midpoint_repair(np.where(cross, v, P[i]), P[i], lb, ub)
            Fs[i], CRs[i] = F, cr

        n_children = min(n_act, max_evals - n_evals) # cut by the budget
        f_U = np.array([f(U[i]) for i in range(n_children)])
        n_evals += n_children
        s_f, s_cr, gains = [], [], []
        for i in range(n_children):
            if f_U[i] < f_best:
                x_best, f_best = U[i].copy(), float(f_U[i])
            if f_U[i] < f_P[i]:
                gains.append(f_P[i] - f_U[i])
                s_f.append(Fs[i])
                s_cr.append(CRs[i])
                if arch_size > 1:
                    add_to_archive(rng, arch_x, arch_f, P[i].copy(), f_P[i], arch_size, progressive, A_p)
            if f_U[i] <= f_P[i]:
                P[i], f_P[i] = U[i], f_U[i]

        if s_f: # (weighted Lehmer + old) / 2, iL-SHADE
            w = np.array(gains) / np.sum(gains)
            s_cr = np.array(s_cr)
            cr_new = -1.0 if np.sum(w * s_cr) == 0.0 else weighted_lehmer(s_cr, w)
            mem_f[k] = (weighted_lehmer(np.array(s_f), w) + mem_f[k]) / 2.0
            mem_cr[k] = (cr_new + mem_cr[k]) / 2.0
            k = (k + 1) % H

        n_target = max(N_min, int(round((N_min - n_init) / max_evals * n_evals + n_init)))
        if n_target < len(P): # linear reduction, the worst are removed
            best = np.argsort(f_P)[:n_target]
            P, f_P = P[best], f_P[best]
            arch_size = shrink_archive(rng, arch_x, arch_f, len(P), archive_rate, progressive)
            p_num = max(2, int(round(len(P) * p_max * (1.0 - 0.5 * n_evals / max_evals))))
        curve.append((n_evals, f_best))

    return x_best, f_best, curve


def add_to_archive(rng, arch_x, arch_f, x, fx, arch_size, progressive, A_p):
    """
    A beaten parent goes to the archive. When full, jSO replaces a random position (lshade.cc).
    jSOa sorts by fitness and replaces at random only within the worst A_p (jSOaEig_.m,
    ah = ceil(|A| (1 - Ap))).
    """
    if len(arch_x) < arch_size:
        arch_x.append(x)
        arch_f.append(fx)
        return
    if progressive:
        order = np.argsort(arch_f)
        arch_x[:] = [arch_x[j] for j in order]
        arch_f[:] = [arch_f[j] for j in order]
        ah = math.ceil(len(arch_x) * (1.0 - A_p))
        j = ah + rng.integers(0, len(arch_x) - ah)
    else:
        j = rng.integers(0, len(arch_x))
    arch_x[j], arch_f[j] = x, fx


def shrink_archive(rng, arch_x, arch_f, n_act, archive_rate, progressive):
    """
    Archive size after a population reduction. jSO, int(N rate) and the last entries are
    dropped (lshade.cc). jSOa, round(N rate) and entries are removed at random (jSOaEig_.m).
    """
    if not progressive:
        size = int(n_act * archive_rate)
        del arch_x[size:], arch_f[size:]
        return size
    size = int(round(n_act * archive_rate))
    while len(arch_x) > size:
        j = rng.integers(0, len(arch_x))
        arch_x.pop(j)
        arch_f.pop(j)
    return size


def jso(f, lb, ub, max_evals, P0, seed, N = None, H = 5, p_max = 0.25, archive_rate = 1.0,
        N_min = 4):
    """
    jSO.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per generation
    """
    return jso_core(f, lb, ub, max_evals, P0, seed, N, H, p_max, archive_rate, N_min,
                    progressive = False, A_p = None)
