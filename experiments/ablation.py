"""
Step 4. Ablation of UEDO-ES (section Ablation study).

Runs the variants of algorithms/uedo_es_ablation.py with the protocol of the comparison
(seeds, P0, budget, parameters of params/uedo_es_<BUDGET>.json) on the 119 CEC cells and the
8 engineering problems, 30 runs per cell. The full version is not rerun, it is taken from
results/runs.csv. Rows go to results/ablation.csv.

Usage
  python -m experiments.ablation check   checks that the variant full reproduces runs.csv
  python -m experiments.ablation run     runs what is missing (can be interrupted and relaunched)
"""

import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from algorithms.uedo_es_ablation import uedo_es_variant
from core import protocol as pr
from problems import cec_cells, eng_cells

ABLATION_CSV = os.path.join(pr.RESULTS, 'ablation.csv')
VARIANTS = ['no_explorer', 'no_exploiter', 'no_step_rule', 'slot_memory', 'best_attractor']
LABELS = {'full': 'UEDO-ES', 'no_explorer': 'No explorer', 'no_exploiter': 'No exploiter',
          'no_step_rule': 'Fixed step', 'slot_memory': 'Slot memory', 'best_attractor': 'Best attractor'}
COLUMNS = ['variant', 'family', 'problem', 'dim', 'class', 'run', 'seed', 'f_best', 'error', 'n_evals', 'time_s']


def cells():
    """The same 127 cells of the comparison (119 CEC and 8 engineering)."""
    return cec_cells() + eng_cells()


def run_one(task):
    variant, name, dim, run = task
    prob = pr.cached_problem(name, dim)
    params = pr.uedo_params()
    seed = pr.seed_of(name, dim, run)
    np.random.seed(seed)
    P0 = pr.initial_population(prob['lb'], prob['ub'], params['N'], seed)
    t0 = time.perf_counter()
    _, f_best, curve = uedo_es_variant(prob['f'], prob['lb'], prob['ub'], pr.BUDGET, P0, seed,
                                       variant = variant, **params)
    return {'variant': variant, 'family': prob['family'], 'problem': name, 'dim': dim,
            'class': prob['class'], 'run': run, 'seed': seed, 'f_best': repr(float(f_best)),
            'error': repr(abs(float(f_best) - prob['f_opt'])), 'n_evals': curve[-1][0],
            'time_s': f'{time.perf_counter() - t0:.4f}'}


def check(n = 6):
    """The variant full must give the same f_best as runs.csv."""
    import pandas as pd
    df = pd.read_csv(pr.RUNS_CSV, dtype = str) # compare the stored text, the default float parser can differ in the last bit
    df = df[(df.algorithm == 'UEDO-ES') & (df.params == pr.params_text('UEDO-ES', pr.uedo_params()))]
    rng = np.random.default_rng(0)
    cs = cells()
    for i in rng.choice(len(cs), n, replace = False):
        name, dim = cs[i]
        r = run_one(('full', name, dim, 0))
        ref = df[(df.problem == name) & (df.dim == str(dim)) & (df.run == '0')].f_best.iloc[0]
        print(name, dim, r['f_best'], ref, 'OK' if r['f_best'] == ref else 'DIFFERENT', flush = True)


def run(processes = pr.PROCESSES):
    done = set()
    if os.path.exists(ABLATION_CSV):
        with open(ABLATION_CSV, newline = '') as fh:
            done = {(r['variant'], r['problem'], int(r['dim']), int(r['run'])) for r in csv.DictReader(fh)}
    tasks = [(v, n, d, s) for v in VARIANTS for n, d in cells() for s in range(pr.N_RUNS)]
    missing = [t for t in tasks if t not in done]
    print(f'{len(tasks) - len(missing)} done, {len(missing)} missing', flush = True)
    new_file = not os.path.exists(ABLATION_CSV)
    with ProcessPoolExecutor(processes) as pool, open(ABLATION_CSV, 'a', newline = '') as fh:
        w = csv.DictWriter(fh, fieldnames = COLUMNS)
        if new_file:
            w.writeheader()
        for k, row in enumerate(pool.map(run_one, missing, chunksize = 1)):
            w.writerow(row)
            fh.flush()
            if k % 100 == 0:
                print(k, row['variant'], row['problem'], flush = True)


if __name__ == '__main__':
    {'check': check, 'run': run}[sys.argv[1]]()
