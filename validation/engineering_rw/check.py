"""
Checks the 8 engineering problems of problems/engineering.py.

  1. Optimum. f(x*) = f* with x* feasible, and a multistart SLSQP on the implemented formulation
     finds nothing better than f* (continuous problems, 200 starts).
  2. Against the official code of the CEC 2020 real-world constrained suite (Kumar et al. 2020,
     cec20_func.m), run with GNU Octave. Spring, pressure vessel and three-bar truss share the
     formulation and are compared point by point. Speed reducer, welded beam and clutch are
     variants and only their common parts are compared. Cantilever and I-beam are not in that suite.

Usage, from the root of the repository (without Octave step 2 is skipped)
    python -m validation.engineering_rw.check          writes check_output.txt
"""

import contextlib
import io
import os
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
from scipy.optimize import minimize

from problems.engineering import ENGINEERING

HERE = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings('ignore')


def check_optima(starts = 200):
    print('1. Optima')
    rng = np.random.default_rng(0)
    for name, (ev, lb, ub, f_opt, x_opt, norms, _) in ENGINEERING.items():
        f, g = ev(np.asarray(x_opt, float))
        viol = float(np.max(np.asarray(g) / np.asarray(norms)))
        line = f'  {name:22s} f(x*) = {float(f):.10g}  f* = {f_opt:.10g}  max g/scale = {viol:.1e}'
        if name in ('eng-PressureVessel', 'eng-DiscClutchBrake'):
            print(line + '  (discrete, optimum of the literature)')
            continue
        lb, ub = np.array(lb, float), np.array(ub, float)
        if name == 'eng-SpeedReducer': # x3 integer, the optimum has x3 = 17
            lb[2] = ub[2] = 17.0
        best = np.inf
        for _ in range(starts):
            x0 = lb + rng.random(len(lb)) * (ub - lb)
            cons = [{'type': 'ineq', 'fun': lambda x, i = i: -ev(x)[1][i]} for i in range(len(norms))]
            with np.errstate(all = 'ignore'):
                r = minimize(lambda x: ev(x)[0], x0, method = 'SLSQP', bounds = list(zip(lb, ub)),
                             constraints = cons, options = {'ftol': 1e-15, 'maxiter': 1000})
                ok = np.all(np.isfinite(r.x)) and np.max(np.asarray(ev(r.x)[1]) / norms) < 1e-9
            if ok and r.fun < best:
                best = float(r.fun)
        print(line + f'  SLSQP {starts} starts {best:.10g}')


def octave(prob, X):
    """cec20_func.m on the rows of X. Returns f (n,) and g (n, ng)."""
    with tempfile.TemporaryDirectory() as tmp:
        for a in ('cec20_func.m', 'Cal_par.m'):
            shutil.copy(os.path.join(HERE, a), tmp)
        np.savetxt(os.path.join(tmp, 'x.txt'), X, fmt = '%.17g')
        script = (f"global initial_flag; initial_flag = 0; x = load('x.txt'); [f, g, h] = cec20_func(x, {prob}); "
                  f"dlmwrite('f.txt', f, 'precision', 17); dlmwrite('g.txt', g, 'precision', 17);")
        subprocess.run(['octave', '--no-gui', '-q', '--eval', script], cwd = tmp, check = True, capture_output = True)
        f = np.loadtxt(os.path.join(tmp, 'f.txt'), delimiter = ',').ravel()
        g = np.loadtxt(os.path.join(tmp, 'g.txt'), delimiter = ',', ndmin = 2)
        return f, (g if g.shape[0] == len(X) else g.T)


def ours(name, X):
    F, G = zip(*[ENGINEERING[name][0](x) for x in X])
    return np.array(F, float), np.array(G, float)


def check_official(n = 2000):
    if shutil.which('octave') is None:
        print('\n2. Octave not installed, comparison with the official code skipped')
        return
    print(f'\n2. Against the official cec20_func.m (Octave), {n} random points per problem')
    rng = np.random.default_rng(1)

    def rand(name):
        lb, ub = (np.array(v, float) for v in ENGINEERING[name][1:3])
        return lb + rng.random((n, len(lb))) * (ub - lb)

    def rel(a, b):
        return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))

    # same formulation
    X = rand('eng-Spring')
    fo, go = octave(17, X)
    fm, gm = ours('eng-Spring', X)
    print(f'  RC17 spring           f {rel(fm, fo):.1e}  g {rel(gm, go):.1e}  (max relative error)')
    X = rand('eng-PressureVessel')
    Xo = X.copy()
    Xo[:, :2] = X[:, :2] / 0.0625 # the official code takes the number of 0.0625 plates
    fo, go = octave(18, Xo)
    fm, gm = ours('eng-PressureVessel', X)
    print(f'  RC18 pressure vessel  f {rel(fm, fo):.1e}  g {rel(gm, go):.1e}')
    X = rand('eng-ThreeBarTruss')
    fo, go = octave(20, X)
    fm, gm = ours('eng-ThreeBarTruss', X)
    print(f'  RC20 three-bar truss  f {rel(fm, fo):.1e}  g {rel(gm, go):.1e}')

    # variants, common parts only
    X = rand('eng-SpeedReducer')
    X[:, 2] = np.round(X[:, 2])
    fo, go = octave(15, X)
    fm, gm = ours('eng-SpeedReducer', X)
    diff_f = fm - fo - 0.0007 * (X[:, 5] ** 3 + X[:, 6] ** 3) # 7.4777 here, 7.477 in the official code
    x1, x2, x3, x4, x5, x6, x7 = X.T
    # the official g are not normalized, here g_i = g_official_i * scale_i
    scale = {0: 1 / (x1 * x2 ** 2 * x3), 1: 1 / (x1 * x2 ** 2 * x3 ** 2), 2: x4 ** 3 / (x2 * x3 * x6 ** 4),
             3: x5 ** 3 / (x2 * x3 * x7 ** 4), 5: 1 / 850, 6: 1 / 40, 7: x2 / x1, 8: 1 / 12, 9: 1 / x4, 10: 1 / x5}
    gs = max(rel(gm[:, i], go[:, i] * e) for i, e in scale.items())
    print(f'  RC15 speed reducer    f minus 0.0007 (x6^3 + x7^3) {np.max(np.abs(diff_f)):.1e}, '
          f'10 of 11 rescaled g {gs:.1e} (g5 uses 16.9e6 here and 16.91e6 in the official code)')
    X = rand('eng-WeldedBeam')
    X[:, 0] = np.maximum(X[:, 0], 0.125)
    fo, _ = octave(19, X)
    fm, _ = ours('eng-WeldedBeam', X)
    print(f'  RC19 welded beam      f {rel(fm, fo):.1e} (the constraints are another variant)')
    X = np.column_stack([rng.integers(60, 81, n), rng.integers(90, 111, n), rng.integers(2, 7, n) * 0.5,
                         rng.integers(60, 101, n) * 10.0, rng.integers(2, 10, n)]).astype(float)
    fo, go = octave(21, X)
    fm, gm = ours('eng-DiscClutchBrake', X)
    print(f'  RC21 clutch           f {rel(fm, fo):.1e}, g1 to g3 {rel(gm[:, :3], go[:, :3]):.1e} '
          f'(g4 to g8 differ by units and a typo of the official code)')


if __name__ == '__main__':
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        check_optima()
        check_official()
    print(out.getvalue())
    with open(os.path.join(HERE, 'check_output.txt'), 'w') as fh:
        fh.write(out.getvalue())
