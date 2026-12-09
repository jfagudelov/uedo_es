"""
Steps 1 and 3. Comparison on CEC and engineering (Results and Engineering Application).

Runs the 13 algorithms on the 127 cells and writes one row per run to results/runs.csv.
Budget, runs, seeds and cells are set in core/protocol.py. Statistics are in analysis/report.py.
Each run is written when it ends, so a relaunch only does what is missing.

Usage: python -m experiments.comparison [processes]
"""

import sys

from algorithms import REGISTRY
from core import protocol as pr
from problems import CEC_FUNCTIONS, cec_cells, eng_cells, check_optima

PROCESSES = int(sys.argv[1]) if len(sys.argv) > 1 else pr.PROCESSES


def show_params():
    """Parameters each algorithm will run with, read from the same files that are executed."""
    for a, fn in REGISTRY.items():
        file = f'algorithms/{fn.__module__.split(".")[-1]}.py'
        params = pr.effective_params(a, pr.uedo_params() if a == 'UEDO-ES' else None)
        print(f'{a:13s} {file:28s} {params}')


def run():
    # engineering then CEC by blocks, the cheap ones first. Each block is on disk before the next
    cec2005 = [n for n in CEC_FUNCTIONS if n.startswith('05-')]
    blocks = {'Engineering': eng_cells(),
              'CEC 2020': cec_cells([n for n in CEC_FUNCTIONS if n.startswith('20-')]),
              'CEC 2022': cec_cells([n for n in CEC_FUNCTIONS if n.startswith('22-')]),
              'CEC 2005 F1-F14': cec_cells(cec2005[:14]),
              'CEC 2005 F15-F25': cec_cells(cec2005[14:])}
    for block, cells in blocks.items():
        print(f'\n{block}, {len(cells)} cells', flush = True)
        pr.run_and_save(pr.tasks_for(REGISTRY, cells), pr.RUNS_CSV, PROCESSES)


def completeness():
    """Each algorithm must have 30 current runs in each of the 127 cells."""
    df = pr.current_rows(pr.read_runs())
    df['cell'] = df['problem'] + ' d' + df['dim'].astype(str)
    count = df.groupby(['family', 'algorithm']).agg(cells = ('cell', 'nunique'), runs = ('run', 'size'))
    print(count)
    expected = {'cec': len(cec_cells()), 'eng': len(eng_cells())}
    complete = len(count) == 2 * len(REGISTRY) and all(
        count.loc[(fam, a), 'cells'] == n and count.loc[(fam, a), 'runs'] == n * pr.N_RUNS
        for fam, n in expected.items() for a in REGISTRY)
    print('\nComparison complete' if complete else '\nRuns missing')
    return complete


if __name__ == '__main__':
    show_params()
    assert not check_optima() # f(x*) = f* in the 127 cells
    run()
    completeness()
