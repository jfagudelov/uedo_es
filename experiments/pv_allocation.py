"""
Step 7. Application, PV generation in the 69-bus network over 24 hours (section Engineering Application,
problems/pv69.py).

Runs the 13 algorithms with the protocol of the comparison (BUDGET, N_RUNS, seeds and P0),
but stores them in their own file and records the exact convergence trace (best value after
each evaluation, measured outside the algorithm, so the algorithms with large populations
are not penalized by recording only per generation), because the metrics of this case are
declared before running
  1. daily loss energy (kWh/day) of the best point at 10, 25, 50 and 100 % of the budget
  2. evaluations until within 1 % of the best known value (REFERENCE), median over the runs that
     reach it, and the number of runs that reach it
REFERENCE, best value of 3 runs of scipy differential_evolution with 120 300 evaluations each
(popsize 20, maxiter 400, seeds 0 to 2, experiments/pv_reference.py), 1919.9939 kWh/day, used
rounded to 1919.99. Updated if any run of the comparison improves it.

Usage: python -m experiments.pv_allocation [processes]   runs what is missing
       python -m experiments.pv_allocation table         summary of the metrics
"""

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from algorithms import REGISTRY
from core import protocol as pr
from problems import pv69
from problems.engineering import deb_objective

N_PV = 5
NAME = f'pv-69bus-24h-{N_PV}pv' # also the seed label
LB = np.array([2.0] * N_PV + [0.0] * N_PV + [0.8] * N_PV) # bus, capacity kW, power factor
UB = np.array([69.0] * N_PV + [2000.0] * N_PV + [1.0] * N_PV)
REFERENCE = 1919.99 # kWh/day
FRACTIONS = [0.10, 0.25, 0.50, 1.00]
PV_CSV = os.path.join(pr.RESULTS, 'pv_runs.csv')
COLUMNS = ['algorithm', 'run', 'seed', 'f_best', 'n_evals', 'time_s', 'params', 'design', 'trace']
SEED_NAME = f'red-69nodos-24h-{N_PV}fv' # label of the seeds used in the paper runs


def objective(x):
    return deb_objective(lambda z: pv69.evaluate(z, N_PV), np.ones(3 * 24), x)


def run_one(task):
    """One run, same seed and P0 rule as in the comparison."""
    alg, run = task
    params = pr.uedo_params() if alg == 'UEDO-ES' else {}
    eff = pr.effective_params(alg, params)
    seed = pr.seed_of(SEED_NAME, len(LB), run)
    np.random.seed(seed)
    P0 = pr.initial_population(LB, UB, eff['N'], seed)
    trace, state = [], {'n': 0, 'best': np.inf}

    def counted_f(z): # exact best value after each evaluation, the same for every algorithm
        v = objective(z)
        state['n'] += 1
        if v < state['best']:
            state['best'] = v
            trace.append([state['n'], float(v)])
        return v

    t0 = time.perf_counter()
    x, fb, curve = REGISTRY[alg](counted_f, LB, UB, pr.BUDGET, P0, seed, **eff)
    elapsed = time.perf_counter() - t0
    assert state['n'] == curve[-1][0] and np.isclose(state['best'], fb), 'the algorithm does not count the same'
    bus, cap, pf = pv69.decode(x, N_PV)
    design = {'bus': bus.tolist(), 'kW': np.round(cap, 2).tolist(), 'pf': np.round(pf, 4).tolist()}
    return {'algorithm': alg, 'run': run, 'seed': seed, 'f_best': repr(float(fb)),
            'n_evals': curve[-1][0], 'time_s': f'{elapsed:.4f}', 'params': pr.params_text(alg, params),
            'design': json.dumps(design), 'trace': json.dumps(trace)}


def current(df):
    cur = {a: pr.params_text(a, pr.uedo_params() if a == 'UEDO-ES' else None) for a in REGISTRY}
    return df[(df['params'] == df['algorithm'].map(cur)) & df['n_evals'].map(pr.full_budget)]


def main(processes):
    done = set()
    if os.path.exists(PV_CSV):
        done = {(r.algorithm, int(r.run)) for r in current(pd.read_csv(PV_CSV)).itertuples()}
    tasks = [(a, s) for s in range(pr.N_RUNS) for a in REGISTRY if (a, s) not in done]
    print(f'{NAME}, {len(done)} runs done, {len(tasks)} missing', flush = True)
    if not tasks:
        return
    new_file = not os.path.exists(PV_CSV)
    t0 = time.time()
    with ProcessPoolExecutor(processes) as pool, open(PV_CSV, 'a', newline = '') as fh:
        w = csv.DictWriter(fh, fieldnames = COLUMNS)
        if new_file:
            w.writeheader()
        for k, row in enumerate(pool.map(run_one, tasks, chunksize = 1), 1):
            w.writerow(row)
            fh.flush()
            if k % 20 == 0 or k == len(tasks):
                print(f'  {k}/{len(tasks)}, {time.time() - t0:.0f} s', flush = True)


def best_until(trace, e):
    """Best value seen with at most e evaluations (exact trace per evaluation)."""
    v = [f for n, f in trace if n <= e]
    return v[-1] if v else np.inf


def table():
    """Summary of the PV case, the numbers of the PV table of the paper."""
    df = current(pd.read_csv(PV_CSV))
    ref = min(REFERENCE, df['f_best'].min())
    target = 1.01 * ref
    rows = []
    for a, g in df.groupby('algorithm'):
        traces = [json.loads(c) for c in g['trace']]
        row = {'algorithm': a, 'runs': len(g)}
        for fr in FRACTIONS:
            row[f'median_{int(fr * 100)}%'] = np.median([best_until(c, fr * pr.BUDGET) for c in traces])
        row['std_100%'] = g['f_best'].std(ddof = 1)
        row['best'] = g['f_best'].min()
        arrivals = np.array([next((n for n, f in c if f <= target), np.inf) for c in traces])
        reached = arrivals[np.isfinite(arrivals)]
        row['reach_1%'] = len(reached)
        row['evals_1%_median'] = np.median(reached) if len(reached) else np.inf # over the runs that reach it
        row['feasible'] = int((g['f_best'] < 1e10).sum())
        rows.append(row)
    t = pd.DataFrame(rows).set_index('algorithm').sort_values('median_100%')
    print(f'reference {ref:.2f} kWh/day, 1 % target = {target:.2f}')
    print(t.round(2).to_string())
    return t


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'table':
        table()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else pr.PROCESSES)
