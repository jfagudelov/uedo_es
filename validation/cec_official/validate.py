"""
Checks problems/cec.py against the official CEC 2005, 2020 and 2022 code, compiled.

Needs gcc and g++ (on Windows, WSL or MinGW). From the root of the repository
    python -m validation.cec_official.validate

Steps
  1. Compiles the official code of code/ with the programs of harness/, which read points from
     standard input and print f(x). The CEC 2005 noise is replaced by zero
     (harness/rand_no_noise_2005.c), as the organizers ask for such comparisons.
  aux.c of the official CEC 2005 code is renamed auxiliary.c, aux is a reserved name on Windows.
  2. Evaluates the 119 cells at x*, 100 random points in the box and 100 near the optimum
     (5 scales), with problems/cec.py and with the official code.
  3. Writes cec_validation.csv with the largest relative difference per cell.
"""

import csv
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from problems import cec

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = cec.DATA
np.random.normal = lambda *a, **k: 0.0 # noise off in cec.py too


def compile_official(tmp):
    """Builds the official executables in tmp. Returns {suite: folder}."""
    folders = {}
    c05 = os.path.join(tmp, 'c2005')
    shutil.copytree(os.path.join(HERE, 'code', 'cec2005_C'), c05)
    os.remove(os.path.join(c05, 'main.c'))
    shutil.copy(os.path.join(HERE, 'harness', 'main_2005.c'), os.path.join(c05, 'main.c'))
    shutil.copy(os.path.join(HERE, 'harness', 'rand_no_noise_2005.c'), os.path.join(c05, 'rand.c'))
    shutil.copy(os.path.join(HERE, 'harness', 'rand_2005.h'), os.path.join(c05, 'rand.h'))
    glob_h = open(os.path.join(c05, 'global.h')).read()
    glob_h = glob_h.replace('# define f11', '/* none */').replace(
        '# include <values.h>', '# include <float.h>\n# define MAXDOUBLE DBL_MAX')
    open(os.path.join(c05, 'global.h'), 'w').write(glob_h)
    shutil.copytree(os.path.join(DATA, '2005'), os.path.join(c05, 'input_data'))
    sources = [f for f in os.listdir(c05) if f.endswith('.c')]
    for k in range(1, 26):
        subprocess.run(['gcc', '-O1', '-w', '-fcommon', f'-Df{k}', '-o', f'f{k}'] + sources + ['-lm'],
                       cwd = c05, check = True)
    folders[2005] = c05
    for suite, source, driver in ((2020, 'cec2020_C/cec20_test_func.cpp', 'driver_2020.cpp'),
                                  (2022, 'cec2022_C/cec22_test_func.cpp', 'driver_2022.cpp')):
        c = os.path.join(tmp, f'c{suite}')
        os.makedirs(c)
        src = open(os.path.join(HERE, 'code', source), encoding = 'latin-1').read()
        open(os.path.join(c, 'src.cpp'), 'w', encoding = 'latin-1').write(src.replace('#include <WINDOWS.H>', ''))
        shutil.copy(os.path.join(HERE, 'harness', driver), os.path.join(c, 'drv.cpp'))
        shutil.copytree(os.path.join(DATA, str(suite)), os.path.join(c, 'input_data'))
        subprocess.run(['g++', '-O1', '-w', '-o', 'eval', 'src.cpp', 'drv.cpp', '-lm'], cwd = c, check = True)
        folders[suite] = c
    return folders


def official(folders, suite, k, d, X):
    cmd = [f'./f{k}', '10' if k >= 15 else '1', str(d), '0'] if suite == 2005 else ['./eval', str(k), str(d)]
    text = '\n'.join(' '.join(f'{v:.17g}' for v in x) for x in X) + '\n'
    out = subprocess.run(cmd, input = text, capture_output = True, text = True, cwd = folders[suite]).stdout
    return np.array([float(v) for v in re.findall(r'VAL (\S+)', out)])


def main(n_random = 100, n_near = 20):
    rng = np.random.default_rng(2026)
    cells = ([(2005, k, d) for k in range(1, 26) for d in (10, 30, 50)]
             + [(s, k, d) for s, n in ((2020, 10), (2022, 12)) for k in range(1, n + 1) for d in (10, 20)])
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folders = compile_official(tmp)
        for suite, k, d in cells:
            b = cec.build(suite, k, d)
            lb, ub, xo = b['lb'], b['ub'], b['x_opt']
            X = [xo] + [lb + rng.random(d) * (ub - lb) for _ in range(n_random)]
            for scale in (1e-6, 1e-3, 1e-2, 0.05, 0.2):
                X += [np.clip(xo + rng.normal(0, scale, d) * (ub - lb), lb, ub) for _ in range(n_near)]
            X = np.array(X)
            port = np.array([b['f'](x) for x in X])
            ref = official(folders, suite, k, d, X)
            rel = np.abs(port - ref) / np.maximum(1.0, np.abs(ref))
            rows.append({'suite': suite, 'function': k, 'dim': d, 'points': len(X),
                         'max_rel_error': f'{rel.max():.2e}', 'f_x_opt_port': repr(float(port[0])),
                         'f_x_opt_official': repr(float(ref[0])), 'f_opt': b['f_opt']})
            print(f'{suite} F{k:<2d} d={d:2d}  max relative error {rel.max():.1e}', flush = True)
    with open(os.path.join(HERE, 'cec_validation.csv'), 'w', newline = '') as fh:
        w = csv.DictWriter(fh, fieldnames = list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    worst = max(float(r['max_rel_error']) for r in rows)
    print(f'\n{len(rows)} cells, {sum(r["points"] for r in rows)} points, max relative error {worst:.1e}')


if __name__ == '__main__':
    main()
