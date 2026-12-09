"""
Best known value of the PV case (section Engineering Application, Eref of the 1 % threshold).

Runs scipy.optimize.differential_evolution three times on the same objective as
experiments/pv_allocation.py, with seeds 0, 1 and 2, a population of 20 d = 300, 400
generations and no polishing, so each run costs exactly 300 (400 + 1) = 120 300 evaluations.
tol = atol = 0 keeps every run to the full 400 generations. The best of the three runs and
of the comparison runs is the reference (experiments/pv_allocation.py, REFERENCE).

Usage: python -m experiments.pv_reference      writes results/pv_reference.json
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.optimize import differential_evolution

from core import protocol as pr
from experiments.pv_allocation import LB, UB, objective
from problems import pv69

SEEDS = [0, 1, 2]
POPSIZE = 20 # per variable, 20 d individuals
MAXITER = 400
OUT = os.path.join(pr.RESULTS, 'pv_reference.json')


def run(seed):
    counter = {'n': 0}

    def f(x):
        counter['n'] += 1
        return objective(x)

    t0 = time.time()
    res = differential_evolution(f, list(zip(LB, UB)), popsize = POPSIZE, maxiter = MAXITER, seed = seed,
                                 polish = False, tol = 0, atol = 0)
    bus, cap, pf = pv69.decode(res.x, len(LB) // 3)
    return {'seed': seed, 'f_best': float(res.fun), 'n_evals': counter['n'], 'time_s': round(time.time() - t0, 1),
            'bus': bus.tolist(), 'capacity_kW': cap.tolist(), 'power_factor': pf.tolist(), 'x': res.x.tolist()}


def main():
    with ProcessPoolExecutor(max_workers = len(SEEDS)) as ex:
        runs = list(ex.map(run, SEEDS))
    best = min(runs, key = lambda r: r['f_best'])
    out = {'reference': best['f_best'], 'best_seed': best['seed'], 'popsize': POPSIZE, 'maxiter': MAXITER,
           'scipy': scipy.__version__, 'runs': runs}
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent = 2)
    for r in runs:
        print(f"seed {r['seed']}: {r['f_best']:.4f} kWh/day, {r['n_evals']} evaluations, {r['time_s']} s")
    print(f"reference {best['f_best']:.4f} kWh/day (seed {best['seed']})")


if __name__ == '__main__':
    main()
