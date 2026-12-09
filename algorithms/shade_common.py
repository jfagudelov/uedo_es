"""
Pieces shared by the SHADE family (L-SHADE, jSO, jSOa, NL-SHADE-LBC).

Published population. These four algorithms set N as a function of D, so their signature
has N = None. In that case core.protocol.initial_population returns None and the initial
population is built here with the same protocol rule (lb + U(0,1) (ub - lb) with
default_rng(seed)) but with the published size. Its first rows match the initial
population of the other algorithms because they come from the same generator.
"""

import numpy as np


def population(P0, lb, ub, seed, n):
    """P0 when given, otherwise the protocol population with n rows."""
    if P0 is not None:
        return np.array(P0, dtype = float)
    return lb + np.random.default_rng(seed).random((n, len(lb))) * (ub - lb)


def positive_cauchy(rng, mu):
    """F ~ Cauchy(mu, 0.1), resampled until F > 0 and truncated at 1."""
    F = -1.0
    while F <= 0.0:
        F = mu + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
    return min(F, 1.0)


def midpoint_repair(u, parent, lb, ub):
    """Out of bounds, midpoint between the bound and the parent (all SHADE variants)."""
    u = np.where(u < lb, (lb + parent) / 2.0, u)
    return np.where(u > ub, (ub + parent) / 2.0, u)


def weighted_lehmer(s, w):
    """sum(w s^2) / sum(w s), 0.5 when the denominator is zero."""
    den = np.sum(w * s)
    return 0.5 if den == 0.0 else float(np.sum(w * s ** 2) / den)
