"""
Step 6. Comparable run times (table of run times, section Engineering Application).

Runs every algorithm on the same computer, one after the other (a single process, nothing
else running), with run 0 of each problem. Can be interrupted and relaunched. Writes
results/timing.csv, which analysis/report.py uses for the time table instead of the
time_s column of runs.csv (the rows of runs.csv may come from different machines).

Usage: python -m experiments.timing
"""

import csv
import os
import platform

from algorithms import REGISTRY
from core import protocol as pr
from problems import cec_cells, eng_cells

TIMING_CSV = os.path.join(pr.RESULTS, 'timing.csv')


def main():
    # per cell, all algorithms in a row, so a change of load on the machine affects all equally
    tasks = [t for c in cec_cells() + eng_cells() for a in REGISTRY for t in pr.tasks_for([a], [c], n_runs = 1)]
    # done = same cell and same current parameters (if the UEDO-ES json changes it is measured again)
    current = {a: pr.params_text(a, pr.uedo_params() if a == 'UEDO-ES' else None) for a in REGISTRY}
    done = set()
    if os.path.exists(TIMING_CSV):
        with open(TIMING_CSV, newline = '') as fh:
            done = {(r['algorithm'], r['problem'], int(r['dim'])) for r in csv.DictReader(fh)
                    if r.get('params') == current.get(r['algorithm'])}
    new_file = not os.path.exists(TIMING_CSV)
    with open(TIMING_CSV, 'a', newline = '') as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(['algorithm', 'family', 'problem', 'dim', 'time_s', 'machine', 'params'])
        for k, t in enumerate(tasks):
            if (t[0], t[1], t[2]) in done:
                continue
            r = pr.run_one(t)
            w.writerow([r['algorithm'], r['family'], r['problem'], r['dim'], r['time_s'],
                        platform.processor() or platform.machine(), r['params']])
            fh.flush()
            if k % 100 == 0:
                print(k, len(tasks), flush = True)


if __name__ == '__main__':
    main()
