"""
Runs each classical port of algorithms/ next to the code of its authors (third_party/).

  GWO, GBO, RUN, NRBO   authors' .m files, run with GNU Octave
  MVO, PSO              EvoloPy (MVO_EvoloPy.py, PSO_EvoloPy.py), run with Python

Sphere (F1), Rosenbrock (F5), Rastrigin (F9) and Ackley (F10) of Get_Functions_details.m,
D = 30, 500 iterations with the population of each paper. The random generators differ, so the
check is on the distribution: median of each side and Mann-Whitney p. PSO is also run with the
absolute EvoloPy limit Vmax = 6 (row PSO-Vmax6), the only code difference of the port.
ABC and GA were written from their papers and have no reference code here.

Usage, from the root of the repository (Octave on the PATH for the .m files)
    python -m validation.authors_code.compare              all
    python -m validation.authors_code.compare MVO PSO      only those
RUNS and FUNCTIONS (for example FUNCTIONS=F9,F10) narrow the run. Octave takes 10 to 15 min per
algorithm and function. Writes ports_vs_authors.csv (or a suffixed file for partial runs).
"""

import contextlib
import csv
import importlib
import io
import os
import random
import shutil
import subprocess
import sys
import tempfile
import types

import numpy as np
from scipy.stats import mannwhitneyu

from algorithms import REGISTRY

HERE = os.path.dirname(os.path.abspath(__file__))
AUTHORS = os.path.join(HERE, 'third_party')
N_RUNS = int(os.environ.get('RUNS', 15))
D, ITER = 30, 500
FUNCTIONS = {'F1': 100.0, 'F5': 30.0, 'F9': 5.12, 'F10': 32.0} # half width of the box
if os.environ.get('FUNCTIONS'):
    FUNCTIONS = {k: FUNCTIONS[k] for k in os.environ['FUNCTIONS'].split(',')}
POP = {'GWO': 30, 'GBO': 50, 'RUN': 50, 'NRBO': 30, 'MVO': 30, 'PSO': 30}
BUDGET = {'GWO': lambda n: n * ITER, 'PSO': lambda n: n * ITER, 'GBO': lambda n: n + n * ITER,
          'NRBO': lambda n: n + n * ITER, 'RUN': lambda n: n + 2 * n * ITER,
          'MVO': lambda n: n + (n - 1) * ITER} # exactly 500 iterations of each port
OCTAVE = ('GWO', 'GBO', 'RUN', 'NRBO')

# helpers the .m files expect but do not ship
INIT_M = """function X = initialization(N, dim, ub, lb)
if numel(ub) == 1
    X = rand(N, dim) .* (ub - lb) + lb;
else
    X = zeros(N, dim);
    for i = 1:dim
        X(:, i) = rand(N, 1) .* (ub(i) - lb(i)) + lb(i);
    end
end
end
"""
UNIFRND_M = """function r = unifrnd(a, b, varargin)
r = a + (b - a) .* rand(varargin{:});
end
"""
FUNC_M = """function f = objective(x, k)
x = x(:)'; d = numel(x);
switch k
  case 1
    f = sum(x.^2);
  case 5
    f = sum(100 * (x(2:d) - x(1:d-1).^2).^2 + (x(1:d-1) - 1).^2);
  case 9
    f = sum(x.^2 - 10 * cos(2 * pi * x)) + 10 * d;
  case 10
    f = -20 * exp(-.2 * sqrt(sum(x.^2) / d)) - exp(sum(cos(2 * pi * x)) / d) + 20 + exp(1);
end
end
"""


def objective(k):
    def f(x):
        x = np.asarray(x, float)
        d = len(x)
        if k == 1:
            return float(np.sum(x ** 2))
        if k == 5:
            return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2))
        if k == 9:
            return float(np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)) + 10 * d)
        return float(-20 * np.exp(-.2 * np.sqrt(np.sum(x ** 2) / d)) - np.exp(np.sum(np.cos(2 * np.pi * x)) / d) + 20 + np.e)
    return f


def run_octave(alg, k, r):
    n = POP[alg]
    with tempfile.TemporaryDirectory() as tmp:
        for a in os.listdir(AUTHORS):
            if a.endswith('.m'):
                shutil.copy(os.path.join(AUTHORS, a), tmp)
        open(os.path.join(tmp, 'initialization.m'), 'w').write(INIT_M)
        open(os.path.join(tmp, 'objective.m'), 'w').write(FUNC_M)
        open(os.path.join(tmp, 'unifrnd.m'), 'w').write(UNIFRND_M)
        script = (f"res = zeros({N_RUNS}, 1); for s = 1:{N_RUNS}, rand('twister', s); randn('state', s); "
                  f"[b, ~, ~] = {alg}({n}, {ITER}, {-r}, {r}, {D}, @(x) objective(x, {k})); res(s) = b; end; "
                  f"dlmwrite('res.txt', res, 'precision', 17);")
        subprocess.run(['octave', '--no-gui', '-q', '--eval', script], cwd = tmp, check = True, capture_output = True)
        return np.loadtxt(os.path.join(tmp, 'res.txt'))


def evolopy():
    """MVO and PSO of EvoloPy, with a minimal EvoloPy.solution module."""
    package, module = types.ModuleType('EvoloPy'), types.ModuleType('EvoloPy.solution')

    class solution: # noqa: N801, as in EvoloPy
        pass
    module.solution = solution
    package.solution = module
    sys.modules['EvoloPy'], sys.modules['EvoloPy.solution'] = package, module
    sys.path.insert(0, AUTHORS)
    return {'MVO': importlib.import_module('MVO_EvoloPy').MVO, 'PSO': importlib.import_module('PSO_EvoloPy').PSO}


def run_evolopy(alg, k, r, fn):
    out = []
    for s in range(N_RUNS):
        np.random.seed(s)
        random.seed(s)
        with contextlib.redirect_stdout(io.StringIO()): # EvoloPy prints every iteration
            out.append(fn(objective(k), -r, r, D, POP[alg], ITER).best_score)
    return np.array(out, float)


def run_port(alg, k, r, **extra):
    n = POP[alg]
    lb, ub = np.full(D, -r), np.full(D, r)
    out = []
    for s in range(N_RUNS):
        P0 = lb + np.random.default_rng(1000 + s).random((n, D)) * (ub - lb)
        _, fb, curve = REGISTRY[alg](objective(k), lb, ub, BUDGET[alg](n), P0, 1000 + s, N = n, **extra)
        out.append(curve[ITER][1] if alg == 'RUN' else fb) # RUN, best at the end of iteration 500
    return np.array(out, float)


def compare(alg, name, ref, port, rows):
    p = mannwhitneyu(ref, port).pvalue if np.ptp(np.r_[ref, port]) > 0 else 1.0
    rows.append({'algorithm': alg, 'function': name, 'runs': N_RUNS, 'median_authors': f'{np.median(ref):.4g}',
                 'median_port': f'{np.median(port):.4g}', 'p_mann_whitney': f'{p:.3g}'})
    print(f'{alg:9s} {name:4s} authors {np.median(ref):11.4g}  port {np.median(port):11.4g}  p {p:.3g}', flush = True)


def main(algorithms):
    ev = evolopy()
    rows = []
    for alg in algorithms:
        for name, r in FUNCTIONS.items():
            k = int(name[1:])
            ref = run_octave(alg, k, r) if alg in OCTAVE else run_evolopy(alg, k, r, ev[alg])
            compare(alg, name, ref, run_port(alg, k, r), rows)
            if alg == 'PSO': # same absolute limit as EvoloPy
                compare('PSO-Vmax6', name, ref, run_port(alg, k, r, v_max_frac = 6.0 / (2 * r)), rows)
    full = len(algorithms) == 6 and len(FUNCTIONS) == 4
    out = 'ports_vs_authors.csv' if full else 'ports_vs_authors_' + '_'.join(algorithms + tuple(FUNCTIONS)) + '.csv'
    with open(os.path.join(HERE, out), 'w', newline = '') as fh:
        w = csv.DictWriter(fh, fieldnames = list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main(tuple(sys.argv[1:]) or ('GWO', 'GBO', 'RUN', 'NRBO', 'MVO', 'PSO'))
