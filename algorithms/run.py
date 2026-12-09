"""
RUN, Runge-Kutta optimizer.

Ahmadianfar, I., Heidari, A.A., Gandomi, A.H., Chu, X., Chen, H. (2021). RUN beyond the
metaphor: An efficient optimization algorithm based on Runge Kutta method. Expert
Systems with Applications 181, 115079. doi:10.1016/j.eswa.2021.115079

PARAMETERS (p. = page of the PDF)
  N = 50          "population size ... equal to 50" (Sec. 5.1, p. 7). RUN_Main.m, nP=50.
                  For CEC-BC-2017 the paper uses 30 (p. 12), 50 is kept as in Main.m
  a = 20, b = 12  Table 4 (p. 9), f = a exp(-b it/MaxIt), Eq. (17.6). RUN.m line 57
  mu = 0.5 + 0.1 randn   Eq. (18), p. 5. RUN.m line 95
  ESQ, prob. 0.5 and w = rand(0, 2) exp(-5 rand it/MaxIt)   Eq. (19). RUN.m line 114

Line by line port of the authors' RUN.m and RungeKutta.m
  - 3 indices different from i, Xb/Xw by cost
  - greedy selection in each of the 3 steps (main, ESQ, Eq. 20)

DEVIATION. Loop by budget. RUN spends between 1 and 3 evaluations per individual and
iteration, so MaxIt is estimated as (max_evals - N) // (2 N) and it/MaxIt is clipped
to 1 if the budget allows more iterations.
"""

import numpy as np


def runge_kutta(rng, xb, xw, delta_x):
    """RungeKutta.m, SM = (K1 + 2 K2 + 2 K3 + K4) / 6."""
    d = xb.shape[0]
    c = rng.integers(1, 3) * (1.0 - rng.random())
    r1 = rng.random(d)
    r2 = rng.random(d)
    k1 = 0.5 * (rng.random() * xw - c * xb)
    k2 = 0.5 * (rng.random() * (xw + r2 * k1 * delta_x / 2.0)
                - (c * xb + r1 * k1 * delta_x / 2.0))
    k3 = 0.5 * (rng.random() * (xw + r2 * k2 * delta_x / 2.0)
                - (c * xb + r1 * k2 * delta_x / 2.0))
    k4 = 0.5 * (rng.random() * (xw + r2 * k3 * delta_x)
                - (c * xb + r1 * k3 * delta_x))
    return (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def unifrnd(rng, a, b, size):
    """Unifrnd of RUN.m, uniform on [a, b]."""
    return (a + b) / 2.0 + (b - a) / 2.0 * (2.0 * rng.random(size) - 1.0)


def run(f, lb, ub, max_evals, P0, seed, N = 50):
    """
    RUN.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per iteration
    """
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    P = np.array(P0, dtype = float)
    n, d = P.shape
    f_P = np.array([f(P[i]) for i in range(n)])
    n_evals = n
    i_best = int(np.argmin(f_P))
    x_best, f_best = P[i_best].copy(), f_P[i_best]
    max_it = max(1, (max_evals - n_evals) // (2 * n))
    curve = [(n_evals, float(f_best))]
    t = 0

    while n_evals < max_evals:
        t += 1
        it_frac = min(1.0, t / max_it)
        fac = 20.0 * np.exp(-12.0 * it_frac) # Eq. 17.6
        sf = 2.0 * (0.5 - rng.random(n)) * fac # Eq. 17.5
        x_mean = np.mean(P, axis = 0)

        for i in range(n):
            if n_evals >= max_evals:
                break
            gama = (rng.random() * (P[i] - rng.random(d) * (ub - lb))
                    * np.exp(-4.0 * it_frac))
            stp = rng.random(d) * ((x_best - rng.random() * x_mean) + gama)
            delta_x = 2.0 * rng.random(d) * np.abs(stp)

            a, b, c = rng.choice([k for k in range(n) if k != i], size = 3, replace = False)
            trio = [a, b, c]
            id_min = trio[int(np.argmin(f_P[trio]))]
            xb, xw = (P[i], P[id_min]) if f_P[i] < f_P[id_min] else (P[id_min], P[i])

            sm = runge_kutta(rng, xb, xw, delta_x)
            i_loc = int(np.argmin(f_P))
            ele = rng.integers(0, 2, size = d)
            xc = ele * P[i] + (1 - ele) * P[a] # Eq. 17.3
            xm = ele * x_best + (1 - ele) * P[i_loc] # Eq. 17.4
            r = rng.choice([1, -1], size = d)
            g = 2.0 * rng.random()
            mu = 0.5 + 0.1 * rng.standard_normal(d)

            if rng.random() < 0.5: # Eq. 18
                x_new = xc + r * sf[i] * g * xc + sf[i] * sm + mu * (xm - xc)
            else:
                x_new = xm + r * sf[i] * g * xm + sf[i] * sm + mu * (P[a] - P[b])
            x_new = np.minimum(np.maximum(x_new, lb), ub)
            f_new = f(x_new)
            n_evals += 1
            if f_new < f_P[i]:
                P[i], f_P[i] = x_new, f_new

            # ESQ, Eq. 19
            if rng.random() < 0.5 and n_evals < max_evals:
                w = unifrnd(rng, 0, 2, d) * np.exp(-5.0 * rng.random() * it_frac)
                r_esq = np.floor(unifrnd(rng, -1, 2, 1))
                u = 2.0 * rng.random(d)
                a, b, c = rng.choice([k for k in range(n) if k != i], size = 3, replace = False)
                x_ave = (P[a] + P[b] + P[c]) / 3.0 # Eq. 19-2
                beta_v = rng.random(d)
                x_n1 = beta_v * x_best + (1 - beta_v) * x_ave # Eq. 19-3
                x_n2_a = x_n1 + r_esq * w * np.abs(rng.standard_normal(d) + (x_n1 - x_ave))
                x_n2_b = (x_n1 - x_ave
                          + r_esq * w * np.abs(rng.standard_normal(d) + u * x_n1 - x_ave))
                x_n2 = np.where(w < 1.0, x_n2_a, x_n2_b)
                x_n2 = np.minimum(np.maximum(x_n2, lb), ub)
                f_n2 = f(x_n2)
                n_evals += 1
                if f_n2 < f_P[i]:
                    P[i], f_P[i] = x_n2, f_n2
                elif w[rng.integers(0, d)] > rng.random() and n_evals < max_evals: # Eq. 20
                    sm2 = runge_kutta(rng, P[i], x_n2, delta_x)
                    x_n3 = (x_n2 - rng.random() * x_n2
                            + sf[i] * (sm2 + (2.0 * rng.random(d) * x_best - x_n2)))
                    x_n3 = np.minimum(np.maximum(x_n3, lb), ub)
                    f_n3 = f(x_n3)
                    n_evals += 1
                    if f_n3 < f_P[i]:
                        P[i], f_P[i] = x_n3, f_n3

            if f_P[i] < f_best:
                x_best, f_best = P[i].copy(), f_P[i]

        curve.append((n_evals, float(f_best)))

    return x_best, float(f_best), curve
