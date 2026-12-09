"""
UEDO-ES, the algorithm of the paper (Section 3).

For each parent j, every iteration
  1. exploiter, a step of length alpha_j in a uniform random direction, clipped to the box
  2. one-fifth rule, m_j c on success and m_j c^(-1/4) on failure, m in [1e-4, 10]
  3. explorer, only if the exploiter failed, toward the farthest better member plus a DE difference
  4. elitist selection of children and surviving parents, each point keeps its multiplier

N, sigma0, phi and c come from params/uedo_es_<budget>.json (experiments/tuning.py).
Every evaluation counts. A parent costs 1 evaluation if the exploiter succeeds and 2 otherwise.
"""

import numpy as np

M_MIN = 1e-4 # bounds of the one-fifth multiplier
M_MAX = 10.0


def evaluate(counter, f, x):
    """Evaluates f at x. Every call counts against the budget."""
    counter['n_evals'] += 1
    return float(f(x))


def exploiter_child(rng, p, alpha, lb, ub):
    """
    Step of length alpha in a uniform random direction, clipped to the box.
    The arithmetic of the original code (raw step 10 alpha, cut to alpha) is kept so results stay bit-identical.
    """
    z = rng.normal(size = len(p))
    step = 10.0 * alpha * z / np.linalg.norm(z)
    norm = np.linalg.norm(step)
    if norm < 1e-12: # degenerate case, small noise
        return np.clip(p + rng.normal(size = len(p)) * alpha * 0.01, lb, ub)
    return np.clip(p + min(norm, alpha) * (step / norm), lb, ub)


def explorer_child(rng, pj, fpj, alpha, P, fP, j, lb, ub, phi):
    """
    x = pj + phi (q - pj) + phi (P[r1] - P[r2]), q the farthest member better than pj.
    Without a better member, a DE difference plus small noise.
    """
    n, d = len(P), len(pj)
    better = np.where(fP < fpj)[0]
    better = better[better != j]

    def difference():
        if n >= 2:
            r = rng.choice(n, size = 2, replace = False)
            return P[r[0]] - P[r[1]]
        return np.zeros(d)

    if len(better) >= 1:
        q = better[int(np.argmax(np.linalg.norm(P[better] - pj, axis = 1)))]
        x = pj + phi * (P[q] - pj) + phi * difference()
    else:
        x = pj + phi * difference() + rng.normal(size = d) * alpha * 0.1
    return np.clip(x, lb, ub)


def one_fifth_rule(m, success, c):
    """Rechenberg's one-fifth rule, up by c on success and by c^(-1/4) on failure."""
    m = m * c if success else m * c ** (-0.25)
    return float(np.clip(m, M_MIN, M_MAX))


def elitist_selection(cand, N):
    """cand, list of (point, value, multiplier). Removes duplicates and keeps the N best."""
    P = np.vstack([c[0] for c in cand])
    f = np.array([c[1] for c in cand])
    m = np.array([c[2] for c in cand])
    _, unique = np.unique(P, axis = 0, return_index = True)
    P, f, m = P[unique], f[unique], m[unique]
    if len(P) > N:
        top = np.argsort(f)[:N]
        P, f, m = P[top], f[top], m[top]
    return P, f, list(m)


def uedo_es(f, lb, ub, max_evals, P0, seed, *, N, sigma0, phi, c, normalize = True):
    """
    UEDO-ES on the normalized box [0, 1]^d (Section 3.1), so one step length suits every coordinate.
    normalize = False works on the original box and is used only by the hand-set run.
    Returns (x_best, f_best, curve), curve = [(n_evals, f_best), ...] per iteration.
    """
    if not normalize:
        return uedo_es_core(f, lb, ub, max_evals, P0, seed, N = N, sigma0 = sigma0, phi = phi, c = c)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    width = ub - lb
    z, f_best, curve = uedo_es_core(lambda z: f(lb + z * width), np.zeros_like(lb), np.ones_like(ub),
                                    max_evals, (np.asarray(P0, float) - lb) / width, seed, N = N,
                                    sigma0 = sigma0, phi = phi, c = c)
    return lb + z * width, f_best, curve


def uedo_es_core(f, lb, ub, max_evals, P0, seed, *, N, sigma0, phi, c):
    """UEDO-ES on the box [lb, ub]. No defaults, the parameters always come from the params json."""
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

    while counter['n_evals'] < max_evals:
        cand = [] # (point, value, multiplier it carries)
        for j in range(len(P)):
            if counter['n_evals'] >= max_evals:
                break
            pj, fpj = P[j], fP[j]
            alpha_j = alpha0 * m[j]

            p1 = exploiter_child(rng, pj, alpha_j, lb, ub)
            fp1 = evaluate(counter, f, p1)
            m_j = one_fifth_rule(m[j], fp1 < fpj, c) # multiplier of the parent, updated
            cand.append((p1, fp1, m_j))
            if fp1 < fpj:
                continue

            if counter['n_evals'] >= max_evals: # no budget left for the explorer
                cand.append((pj, fpj, m_j)) # the exploiter did not beat it, the parent stays
                break
            p2 = explorer_child(rng, pj, fpj, alpha_j, P, fP, j, lb, ub, phi)
            fp2 = evaluate(counter, f, p2)
            cand.append((p2, fp2, m_j))
            if fpj <= min(fp1, fp2): # the parent survives only if no child beats it
                cand.append((pj, fpj, m_j))

        if not cand:
            break
        P, fP, m = elitist_selection(cand, N) # each point keeps its multiplier

        ib = int(np.argmin(fP))
        if fP[ib] < f_best:
            x_best, f_best = P[ib].copy(), float(fP[ib])
        curve.append((counter['n_evals'], f_best))

    return x_best, f_best, curve
