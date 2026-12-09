"""
Step 5. Hand-set UEDO-ES (section Discussion).

N = 28, sigma0 = 0.5 and c = 1.5 set by hand, round values inside the flat region of an
earlier internal sensitivity study on the TRAIN cells, and only phi taken from an earlier
tuning. This run uses normalize = False (the version of UEDO-ES before the normalization of
section Problem statement and notation), as stated in the paper. Runs the 127 cells x 30 runs with the protocol seeds
and appends the rows to results/runs.csv (column params = these values, so they do not mix
with the tuned version). analysis/report.py compares both versions.

Usage: python -m experiments.hand_set [processes]
"""

import sys

from core import protocol as pr
from problems import cec_cells, eng_cells

PARAMS = {'N': 28, 'sigma0': 0.5, 'phi': 0.7761567272066917, 'c': 1.5, 'normalize': False}


def main(processes = pr.PROCESSES):
    tasks = [('UEDO-ES', n, d, s, pr.BUDGET, PARAMS) for n, d in cec_cells() + eng_cells() for s in range(pr.N_RUNS)]
    pr.run_and_save(tasks, pr.RUNS_CSV, processes)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else pr.PROCESSES)
