"""
jSOa, jSO with a progressive archive.

Bujok, P. (2024). Progressive archive in adaptive jSO algorithm. Mathematics 12(16), 2534.
doi:10.3390/math12162534
Author's code jSOaEig_.m (github.com/PetBuj/jSOa). That file is the version with Eigen
crossover (jSOaE). The binomial branch is used here, the one the paper calls jSOa.

Same core as jso.py. Only the archive changes
  A_p = 0.2           with a full archive it is sorted by fitness and the beaten parent
                      replaces a random position within the worst 20 %. The best 80 % is
                      kept (jSOaEig_.m, Ap = 0.2, ah = ceil(Asize (1 - Ap)))
  archive_rate 2.6    |A| = round(2.6 N) (jSOaEig_.m, Asize_max = round(nPop * 2.6)). When the
                      population shrinks, entries are removed at random
Everything else (H = 5, M_F = 0.3, M_CR = 0.8, p 0.25 -> 0.125, rules for F, CR and Fw,
N_init) as in jso.py.

DEVIATIONS from jSOaEig_.m, so that jSOa differs from jSO only in the archive
  - jSOaEig_.m stores the newly accepted child in the archive, with wrong columns
    (A = [A; [x(1:nDim) z(i)]] after x(i,:) = nx). The paper says the beaten parent enters,
    which is what is done here.
  - jSOaEig_.m updates the memory after each individual. Here once per generation, as jSO.
  - jSOaEig_.m uses CR ~ N(M_CR, sqrt(0.1)), reflection at the bounds and N_init with
    max(D, 6). Here those of jSO (sd 0.1, midpoint, N_init with D).
"""

from algorithms.jso import jso_core


def jsoa(f, lb, ub, max_evals, P0, seed, N = None, H = 5, p_max = 0.25, archive_rate = 2.6,
         N_min = 4, A_p = 0.2):
    """
    jSOa.

    Returns:
        (x_best, f_best, curve) with curve = [(n_evals, f_best), ...] per generation
    """
    return jso_core(f, lb, ub, max_evals, P0, seed, N, H, p_max, archive_rate, N_min,
                    progressive = True, A_p = A_p)
