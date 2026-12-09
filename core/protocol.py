"""
The experimental protocol (section Experimental protocol). The only place where the budget, the seeds, the
initial population, the TRAIN/TEST split and the format of the raw runs are set.

  Budget        BUDGET = 15 000 evaluations per run, CEC and engineering alike.
  Runs          N_RUNS = 30 independent runs per cell.
  Seeds         seed = crc32("label|dim|run") mod 1e6 (label = name, SEED_LABELS for engineering). The same for every algorithm, so all
                start from the same initial population in each run, and any row of the raw
                file can be reproduced on its own.
  P0            lb + U(0,1) (ub - lb) with default_rng(seed), size N of the algorithm.
                L-SHADE, jSO, jSOa and NL-SHADE-LBC use the N of their paper (a function of D).
  Noise         np.random.seed(seed) before every run (CEC 2005 F4, F17, F24 and F25 use the
                global np.random).
  Parameters    the defaults of each file in algorithms/ (values of their papers). UEDO-ES
                reads params/uedo_es_<BUDGET>.json (experiments/tuning.py). Every row of the
                raw file stores the effective parameters it ran with (column params).

Raw runs. results/runs.csv has one row per run with the columns of COLUMNS.
"""

import csv
import inspect
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

os.environ.setdefault('OMP_NUM_THREADS', '1') # one thread per process, parallelism comes from processes
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd

from algorithms import REGISTRY, CLASSICAL
from problems import build, cec_cells, eng_cells, CEC_FUNCTIONS

BUDGET = 15_000
N_RUNS = 30
# runs in parallel, set with the environment variable PROCESSES (for example PROCESSES=7)
PROCESSES = int(os.environ.get('PROCESSES', '2'))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')
RUNS_CSV = os.path.join(RESULTS, 'runs.csv')
UEDO_PARAMS = os.path.join(ROOT, 'params', f'uedo_es_{BUDGET}.json')
COLUMNS = ['family', 'problem', 'dim', 'class', 'algorithm', 'run', 'seed', 'f_best',
           'error', 'feasible', 'n_evals', 'time_s', 'params']

# TRAIN/TEST split of the tuning (section Tuning of UEDO-ES). Optuna only sees TRAIN.
# CEC, K_TRAIN functions drawn at random from each type (unimodal, multimodal, hybrid,
# composition) out of the three suites with seed 42, each in all its dimensions.
# Engineering, 4 of 8, stratified by dimension, number of constraints and discrete variables.
K_TRAIN = 2
TRAIN_SEED = 42


def draw_train_cec(k = K_TRAIN, seed = TRAIN_SEED):
    rng = np.random.default_rng(seed)
    chosen = []
    for kind in ['unimodal', 'multimodal', 'hybrid', 'composition']:
        of_kind = [n for n, (suite, num, t) in CEC_FUNCTIONS.items() if t == kind]
        chosen += sorted(rng.choice(of_kind, k, replace = False).tolist())
    return chosen


TRAIN_CEC = draw_train_cec()
TRAIN_ENG = ['eng-PressureVessel', 'eng-Spring', 'eng-SpeedReducer', 'eng-CantileverBeam']


def train_cells():
    return cec_cells(TRAIN_CEC) + [c for c in eng_cells() if c[0] in TRAIN_ENG]


def is_train(name):
    return name in TRAIN_CEC or name in TRAIN_ENG


# The seeds of the engineering problems use the labels they had when the runs of the paper were
# made, so that every row of results/runs.csv can be reproduced with its seed
SEED_LABELS = {'eng-PressureVessel': 'ing-RecipientePresion', 'eng-WeldedBeam': 'ing-VigaSoldada',
               'eng-Spring': 'ing-Resorte', 'eng-ThreeBarTruss': 'ing-TresBarras',
               'eng-SpeedReducer': 'ing-Reductor', 'eng-CantileverBeam': 'ing-VigaVoladizo',
               'eng-IBeam': 'ing-VigaI', 'eng-DiscClutchBrake': 'ing-EmbragueDiscos'}


def seed_of(name, dim, run):
    """Seed stable across sessions and machines."""
    return zlib.crc32(f'{SEED_LABELS.get(name, name)}|{dim}|{run}'.encode()) % 1_000_000


def initial_population(lb, ub, n, seed):
    if n is None: # published N, the algorithm builds P0 with this same rule (algorithms/shade_common.py)
        return None
    return lb + np.random.default_rng(seed).random((n, len(lb))) * (ub - lb)


def uedo_params():
    with open(UEDO_PARAMS) as fh:
        return json.load(fh)


def effective_params(algorithm, params = None, registry = REGISTRY):
    """Defaults of the algorithm's file plus the ones passed."""
    sig = inspect.signature(registry[algorithm]).parameters
    eff = {k: v.default for k, v in sig.items() if v.default is not inspect.Parameter.empty}
    eff.update(params or {})
    return eff


def params_text(algorithm, params = None, registry = REGISTRY):
    return json.dumps(effective_params(algorithm, params, registry), sort_keys = True)


@lru_cache(maxsize = 32)
def cached_problem(name, dim):
    return build(name, dim)


def run_one(task, registry = REGISTRY):
    """
    One run. task = (algorithm, name, dim, run, max_evals, params).
    Returns a row of the raw file.
    """
    algorithm, name, dim, run, max_evals, params = task
    prob = cached_problem(name, dim)
    eff = effective_params(algorithm, params, registry)
    seed = seed_of(name, dim, run)
    np.random.seed(seed)
    P0 = initial_population(prob['lb'], prob['ub'], eff['N'], seed)
    t0 = time.perf_counter()
    _, f_best, curve = registry[algorithm](prob['f'], prob['lb'], prob['ub'], max_evals, P0, seed, **eff)
    elapsed = time.perf_counter() - t0
    return {'family': prob['family'], 'problem': name, 'dim': dim,
            'class': prob['class'], 'algorithm': algorithm, 'run': run, 'seed': seed,
            'f_best': repr(float(f_best)), 'error': repr(abs(float(f_best) - prob['f_opt'])),
            'feasible': int(f_best < 1e10), 'n_evals': curve[-1][0],
            'time_s': f'{elapsed:.4f}', 'params': params_text(algorithm, params, registry)}


def tasks_for(algorithms, cells, n_runs = N_RUNS, max_evals = BUDGET):
    """One task per (algorithm, cell, run). UEDO-ES takes its parameters from the json."""
    tasks = []
    for alg in algorithms:
        params = uedo_params() if alg == 'UEDO-ES' else {}
        for name, dim in cells:
            for run in range(n_runs):
                tasks.append((alg, name, dim, run, max_evals, params))
    return tasks


def execute(tasks, processes = 1, pool = None):
    """Runs the tasks serially or in parallel. Returns the rows in the order of the tasks."""
    if pool is not None:
        return list(pool.map(run_one, tasks, chunksize = 1))
    if processes <= 1:
        return [run_one(t) for t in tasks]
    with ProcessPoolExecutor(max_workers = processes) as ex:
        return list(ex.map(run_one, tasks, chunksize = 1))


SLACK = 60 # larger than any N, MVO stops farthest from the budget (at most N - 1 below)


def full_budget(n_evals, max_evals = BUDGET):
    """A run counts only if it used the budget of the protocol."""
    return max_evals - SLACK < int(n_evals) <= max_evals


def key(alg, problem, dim, run, params):
    return (alg, problem, int(dim), int(run), params)


def run_and_save(tasks, csv_path = RUNS_CSV, processes = 1, runner = run_one):
    """
    Runs the tasks missing from csv_path and appends them one by one. If something is
    interrupted, what ran stays on disk and a relaunch only runs what is missing.
    A row counts as done only if its parameters match those of the task and its n_evals
    matches the budget of the task.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok = True)
    done = {}
    if os.path.exists(csv_path):
        with open(csv_path, newline = '') as fh:
            for r in csv.DictReader(fh):
                done.setdefault(key(r['algorithm'], r['problem'], r['dim'], r['run'], r['params']),
                                []).append(int(r['n_evals']))
    missing = [t for t in tasks
               if not any(full_budget(n, t[4]) for n in
                          done.get(key(t[0], t[1], t[2], t[3], params_text(t[0], t[5])), []))]
    print(f'{len(tasks) - len(missing)} runs already in {os.path.basename(csv_path)}, '
          f'{len(missing)} missing', flush = True)
    if not missing:
        return
    new_file = not os.path.exists(csv_path)
    t0 = time.time()
    ex = ProcessPoolExecutor(max_workers = processes) if processes > 1 else None
    try:
        rows = map(runner, missing) if ex is None else ex.map(runner, missing, chunksize = 1)
        with open(csv_path, 'a', newline = '') as fh:
            w = csv.DictWriter(fh, fieldnames = COLUMNS)
            if new_file:
                w.writeheader()
            for k, row in enumerate(rows, 1):
                w.writerow(row)
                fh.flush()
                if k % 500 == 0 or k == len(missing):
                    print(f'  {k}/{len(missing)} runs, {time.time() - t0:.0f} s', flush = True)
    finally:
        if ex is not None:
            ex.shutdown(cancel_futures = True)


def read_runs(csv_path = RUNS_CSV):
    """Reads the raw file as a DataFrame with numeric types."""
    df = pd.read_csv(csv_path)
    df['error'] = df['error'].astype(float)
    df['f_best'] = df['f_best'].astype(float)
    return df


def current_rows(df, algorithms = None):
    """Rows of the paper comparison, the current parameters of each algorithm at BUDGET."""
    algorithms = algorithms or list(REGISTRY)
    current = {a: params_text(a, uedo_params() if a == 'UEDO-ES' else None) for a in algorithms}
    ok = (df['params'] == df['algorithm'].map(current)) & df['n_evals'].map(full_budget)
    return df[ok].copy()
