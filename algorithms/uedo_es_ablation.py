"""
Variants of UEDO-ES for the ablation study (section Ablation study, experiments/ablation.py).

Each variant removes or changes one component of uedo_es.py and leaves everything else
equal (same helper functions, same selection and same budget rule). All run on the
normalized space [0, 1]^d, as uedo_es.py.

  full             UEDO-ES as is (checks that this file reproduces uedo_es.py)
  no_explorer      when the exploiter fails no explorer is generated, the parent stays
  no_exploiter     each parent only generates the explorer, the step alpha stays at alpha0
  no_step_rule     the multiplier stays at 1, the exploiter step is always alpha0
  slot_memory      the multiplier stays at the rank position (slot) and does not travel
                   with the point
  best_attractor   the explorer moves toward the best member of the population, not
                   toward the farthest better one
"""

import numpy as np

from algorithms.uedo_es import evaluate, exploiter_child, one_fifth_rule

VARIANTS = ['full', 'no_explorer', 'no_exploiter', 'no_step_rule', 'slot_memory', 'best_attractor']


def explorer(rng, pj, fpj, alpha, P, fP, j, lb, ub, phi, use_best):
    """explorer_child of uedo_es.py, with the option of using the best as attractor."""
    n, d = len(P), len(pj)
    better = np.where(fP < fpj)[0]
    better = better[better != j]

    def difference():
        if n >= 2:
            r = rng.choice(n, size = 2, replace = False)
            return P[r[0]] - P[r[1]]
        return np.zeros(d)

    if len(better) >= 1:
        if use_best:
            q = better[int(np.argmin(fP[better]))]
        else:
            q = better[int(np.argmax(np.linalg.norm(P[better] - pj, axis = 1)))]
        x = pj + phi * (P[q] - pj) + phi * difference()
    else:
        x = pj + phi * difference() + rng.normal(size = d) * alpha * 0.1
    return np.clip(x, lb, ub)


def selection(cand, N):
    """cand, list of (point, value, multiplier). Removes duplicates and keeps the N best."""
    P = np.vstack([c[0] for c in cand])
    f = np.array([c[1] for c in cand])
    m = np.array([c[2] for c in cand])
    _, unique = np.unique(P, axis = 0, return_index = True)
    P, f, m = P[unique], f[unique], m[unique]
    if len(P) > N:
        top = np.argsort(f)[:N]
        P, f, m = P[top], f[top], m[top]
    return P, f, m


def uedo_es_variant(f, lb, ub, max_evals, P0, seed, *, N, sigma0, phi, c, variant = 'full',
                    normalize = True):
    """Same as uedo_es.uedo_es, each variant runs on the normalized space [0, 1]^d."""
    if not normalize:
        return uedo_es_variant_core(f, lb, ub, max_evals, P0, seed, N = N, sigma0 = sigma0, phi = phi,
                                    c = c, variant = variant)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    width = ub - lb
    z, f_best, curve = uedo_es_variant_core(lambda z: f(lb + z * width), np.zeros_like(lb), np.ones_like(ub),
                                            max_evals, (np.asarray(P0, float) - lb) / width, seed, N = N,
                                            sigma0 = sigma0, phi = phi, c = c, variant = variant)
    return lb + z * width, f_best, curve


def uedo_es_variant_core(f, lb, ub, max_evals, P0, seed, *, N, sigma0, phi, c, variant = 'full'):
    assert variant in VARIANTS
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    alpha0 = float(np.max(sigma0 * (ub - lb)))
    P = np.array(P0, dtype = float)
    fP = np.array([f(x) for x in P], dtype = float)
    counter = {'n_evals': len(P)}
    ib = int(np.argmin(fP))
    x_best, f_best = P[ib].copy(), float(fP[ib])
    m = [1.0] * len(P)
    curve = [(counter['n_evals'], f_best)]
    uses_exploiter = variant != 'no_exploiter'
    uses_explorer = variant != 'no_explorer'
    adapts = variant not in ('no_step_rule', 'no_exploiter')

    while counter['n_evals'] < max_evals:
        cand = [] # (point, value, multiplier it carries under per-point memory)
        for j in range(len(P)):
            if counter['n_evals'] >= max_evals:
                break
            pj, fpj = P[j], fP[j]
            alpha_j = alpha0 * m[j]
            success = False
            if uses_exploiter:
                p1 = exploiter_child(rng, pj, alpha_j, lb, ub)
                fp1 = evaluate(counter, f, p1)
                success = fp1 < fpj
                if adapts:
                    m[j] = one_fifth_rule(m[j], success, c)
                if success:
                    cand.append((p1, fp1, m[j]))
                    continue
                cand.append((p1, fp1, m[j]))
            if not uses_explorer or counter['n_evals'] >= max_evals:
                cand.append((pj, fpj, m[j])) # the exploiter did not beat it, the parent stays
                if counter['n_evals'] >= max_evals:
                    break
                continue
            p2 = explorer(rng, pj, fpj, alpha_j, P, fP, j, lb, ub, phi, variant == 'best_attractor')
            fp2 = evaluate(counter, f, p2)
            cand.append((p2, fp2, m[j]))
            best_child = min(fp1, fp2) if uses_exploiter else fp2
            if fpj <= best_child:
                cand.append((pj, fpj, m[j]))
        if not cand:
            break
        P, fP, m_pt = selection(cand, N)
        if variant == 'slot_memory':
            m = (m + [1.0] * len(P))[:len(P)] # the multiplier stays with the slot
        else:
            m = list(m_pt) # per-point memory, as in UEDO-ES
        ib = int(np.argmin(fP))
        if fP[ib] < f_best:
            x_best, f_best = P[ib].copy(), float(fP[ib])
        curve.append((counter['n_evals'], f_best))
    return x_best, f_best, curve
