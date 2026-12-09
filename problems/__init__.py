"""
Benchmark problems. CEC 2005, 2020 and 2022 functions and 8 engineering problems.

Every problem is a dict with
  f      scalar objective f(x) -> float (engineering, penalized with Deb's rules)
  lb, ub bounds
  f_opt  known optimum
  dim, name, family ('cec' or 'eng'), class (unimodal, multimodal, hybrid, composition,
  engineering)

A cell is a pair (name, dim). The paper uses 119 CEC cells and 8 engineering cells.
"""

import numpy as np

from problems import cec, engineering

U, M, H, C = 'unimodal', 'multimodal', 'hybrid', 'composition'
CLASSES = {
    '05': [U, U, U, U, U, M, M, M, M, M, M, M, M, M] + [C] * 11,
    '20': [U, M, M, M, H, H, H, C, C, C],
    '22': [U, M, M, M, M, H, H, H, C, C, C, C],
}
NAMES = {
    '05': ['Sphere', 'Schwefel12', 'Elliptic', 'SchwefelNoise', 'SchwefelBounds', 'Rosenbrock',
           'Griewank', 'Ackley', 'Rastrigin', 'RotRastrigin', 'Weierstrass', 'Schwefel213',
           'GriewankRosenbrock', 'ExpScaffer', 'Comp1', 'RotComp1', 'RotComp1Noise', 'RotComp2',
           'Comp2Narrow', 'Comp2Bounds', 'RotComp3', 'Comp3HighCond', 'Comp3NonCont',
           'RotComp4', 'Comp4NoBounds'],
    '20': ['BentCigar', 'Schwefel', 'LunacekBiRastrigin', 'GriewankRosenbrock', 'Hybrid1',
           'Hybrid2', 'Hybrid3', 'Comp1', 'Comp2', 'Comp3'],
    '22': ['Zakharov', 'Rosenbrock', 'Schaffer', 'Rastrigin', 'Levy', 'Hybrid', 'Hybrid2',
           'Hybrid3', 'Comp1', 'Comp2', 'Comp3', 'Comp4'],
}
# label '05-F1-Sphere': (suite, number, class)
CEC_FUNCTIONS = {f'{s}-F{k}-{n}': (2000 + int(s), k, CLASSES[s][k - 1])
                 for s in NAMES for k, n in enumerate(NAMES[s], 1)}
DIMENSIONS = {'05': [10, 30, 50], '20': [10, 20], '22': [10, 20]}
ENGINEERING = engineering.ENGINEERING


def cec_cells(functions = None):
    """List of cells (name, dim) in the official dimensions of each suite."""
    functions = functions or list(CEC_FUNCTIONS)
    return [(n, d) for n in functions for d in DIMENSIONS[n[:2]]]


def eng_cells():
    """List of engineering cells (name, dim)."""
    return [(n, len(ENGINEERING[n][1])) for n in ENGINEERING]


def build_cec(name, dim):
    suite, k, kind = CEC_FUNCTIONS[name]
    b = cec.build(suite, k, dim)
    b.update(dim = dim, name = name, family = 'cec', **{'class': kind})
    return b


def build(name, dim = None):
    """Builds a CEC function or an engineering problem from its name."""
    return engineering.build(name) if name.startswith('eng-') else build_cec(name, dim)


def check_optima():
    """f(x*) = f* on the 119 CEC cells and the 8 engineering problems (on the unpenalized f,
    the published x* are rounded). Returns the list of cells that fail."""
    bad = []
    for name, dim in cec_cells() + eng_cells():
        b = build(name, dim)
        if b['family'] == 'cec':
            if abs(b['f'](b['x_opt']) - b['f_opt']) > 1e-8 * max(1.0, abs(b['f_opt'])):
                bad.append((name, dim))
        else:
            evaluate, norms = ENGINEERING[name][0], np.asarray(ENGINEERING[name][5])
            f, g = evaluate(b['x_opt'])
            v = float(np.sum(np.maximum(0.0, g) / norms))
            if abs(f - b['f_opt']) / b['f_opt'] > 1e-5 or v > 1e-4:
                bad.append((name, dim))
    return bad
