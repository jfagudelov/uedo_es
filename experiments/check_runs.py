"""
Reruns random rows of results/runs.csv and checks that f_best is reproduced bit for bit.

On the platform of the paper (Windows) every row matches. On Linux some rows differ in the last
digits on trigonometric functions (README, notes on reproducibility).

Usage: python -m experiments.check_runs [rows per algorithm, default 3]
"""

import json
import sys

import numpy as np
import pandas as pd

from core import protocol as pr


def main(per_alg = 3, seed = 0):
    df = pd.read_csv(pr.RUNS_CSV, dtype = str) # strings, so f_best is compared exactly
    rng = np.random.default_rng(seed)
    same = diff = 0
    for alg, g in df.groupby('algorithm'):
        for i in rng.choice(len(g), min(per_alg, len(g)), replace = False):
            r = g.iloc[i]
            out = pr.run_one((alg, r['problem'], int(r['dim']), int(r['run']), pr.BUDGET, json.loads(r['params'])))
            if out['f_best'] == r['f_best']:
                same += 1
            else:
                diff += 1
                print(f"different  {alg} {r['problem']} D={r['dim']} run {r['run']}: {out['f_best']} vs {r['f_best']}")
    print(f'{same} identical, {diff} different')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
