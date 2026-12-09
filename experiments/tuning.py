"""
Step 2. Tuning of UEDO-ES with Optuna (section Tuning of UEDO-ES).

Chooses the 4 parameters of UEDO-ES and writes them to params/uedo_es_<BUDGET>.json.
The other algorithms are not tuned (values of their papers, defaults of algorithms/).

Protocol
  1. Optuna only sees the TRAIN cells (core.protocol.TRAIN_CEC and TRAIN_ENG).
  2. Same budget as the comparison (BUDGET).
  3. Panel. Median gap of each of the 8 classical algorithms over its 30 runs in each TRAIN
     cell (the same runs of results/runs.csv that the comparison uses).
  4. Value of a trial. UEDO-ES runs 5 times in each TRAIN cell (runs 0 to 4 of the protocol).
     In each cell, rank = 1 + (panel algorithms with a smaller median) + 0.5 (with an equal
     median), from 1 (better than all 8) to 9 (worse than all 8). The rank is averaged per
     family and value = 0.5 mean CEC rank + 0.5 mean engineering rank. Optuna minimizes it.
  5. TPE with seed 42, 200 trials. Each trial reseeds the sampler with 42 + trial number, so
     the study is the same even if it is interrupted and relaunched.

Usage
  python -m experiments.tuning run       runs the missing trials (can be interrupted and relaunched)
  python -m experiments.tuning analyze   writes the params json, trials.csv, study.json and the figures

The study of the paper is in results/tuning/study.db. TPE may propose other trials with
another Optuna version, so a rerun from scratch is only guaranteed with the pinned versions.
"""

import json
import os
import sqlite3
import sys

import numpy as np
import optuna
from optuna.samplers import TPESampler

from algorithms import CLASSICAL
from core import protocol as pr
from core.stats import tuning_metric

N_TRIALS = 200
N_RUNS_TUNE = 5 # runs per cell inside each trial
ENG_WEIGHT = 0.5 # weight of the engineering family in the value of a trial
TPE_SEED = 42
FOLDER = os.path.join(pr.RESULTS, 'tuning')
DB = os.path.join(FOLDER, 'study.db')
STORAGE = f'sqlite:///{DB}'
STUDY = f'uedo_es_{pr.BUDGET}'
SPACE = {'N': (5, 30), 'sigma0': (0.005, 1.0), 'phi': (0.1, 2.0), 'c': (1.1, 2.5)}


class ReproducibleTPE(TPESampler):
    """TPE that reseeds its generator in each trial, trial k depends only on the k previous ones."""

    def before_trial(self, study, trial):
        seed = TPE_SEED + trial.number
        self._rng.rng.seed(seed)
        self._random_sampler._rng.rng.seed(seed)
        super().before_trial(study, trial)


def suggest(trial):
    return {'N': trial.suggest_int('N', *SPACE['N']),
            'sigma0': trial.suggest_float('sigma0', *SPACE['sigma0'], log = True),
            'phi': trial.suggest_float('phi', *SPACE['phi']),
            'c': trial.suggest_float('c', *SPACE['c'], log = True)}


def panel():
    """{(problem, dim): array with the median of each panel algorithm over its 30 runs}."""
    df = pr.current_rows(pr.read_runs(), CLASSICAL)
    train = set(pr.train_cells())
    df = df[[(p, d) in train for p, d in zip(df['problem'], df['dim'])]].copy()
    df['m'] = [tuning_metric(f, e) for f, e in zip(df['family'], df['error'])]
    n = df.groupby(['problem', 'dim', 'algorithm']).size()
    assert len(n) == len(train) * len(CLASSICAL) and (n == pr.N_RUNS).all(), 'panel runs missing'
    med = df.groupby(['problem', 'dim', 'algorithm'])['m'].median().unstack('algorithm')
    return {c: med.loc[c].values for c in train}


def rank(m, panel_medians):
    """Position of UEDO-ES among the 8 panel algorithms, from 1 to 9, ties count half."""
    return 1.0 + np.sum(panel_medians < m) + 0.5 * np.sum(panel_medians == m)


def value(uedo_medians, pan):
    """uedo_medians, {(problem, dim): median of UEDO-ES}. Returns (value, CEC rank, eng rank)."""
    r = {'cec': [], 'eng': []}
    for c, m in uedo_medians.items():
        r['eng' if c[0].startswith('eng-') else 'cec'].append(rank(m, pan[c]))
    r_cec, r_eng = float(np.mean(r['cec'])), float(np.mean(r['eng']))
    return (1 - ENG_WEIGHT) * r_cec + ENG_WEIGHT * r_eng, r_cec, r_eng


def trial_value(params, pool = None):
    """Runs UEDO-ES with params in the TRAIN cells and returns (value, CEC rank, eng rank)."""
    tasks = [('UEDO-ES', n, d, s, pr.BUDGET, params) for n, d in pr.train_cells() for s in range(N_RUNS_TUNE)]
    errors = {}
    for row in pr.execute(tasks, pool = pool):
        errors.setdefault((row['problem'], int(row['dim'])), []).append(tuning_metric(row['family'], float(row['error'])))
    return value({c: float(np.median(e)) for c, e in errors.items()}, panel())


def clean_study():
    """Deletes from study.db the trials left unfinished (cut in the middle of a trial)."""
    con = sqlite3.connect(DB)
    ids = [r[0] for r in con.execute("select trial_id from trials where state != 'COMPLETE'")]
    for table in ['trial_params', 'trial_values', 'trial_user_attributes', 'trial_system_attributes',
                  'trial_intermediate_values', 'trial_heartbeats']:
        try:
            con.executemany(f'delete from {table} where trial_id = ?', [(i,) for i in ids])
        except sqlite3.OperationalError: # table missing in this Optuna version
            pass
    con.executemany('delete from trials where trial_id = ?', [(i,) for i in ids])
    con.commit()
    print('unfinished trials deleted', len(ids))


def run():
    os.makedirs(FOLDER, exist_ok = True)
    pan = panel()
    if os.path.exists(DB):
        clean_study() # a trial cut in the middle is deleted and asked again with the same number
    study = optuna.create_study(direction = 'minimize', sampler = ReproducibleTPE(seed = TPE_SEED),
                                storage = STORAGE, study_name = STUDY, load_if_exists = True)
    done = len(study.trials)
    from concurrent.futures import ProcessPoolExecutor

    def objective(trial):
        params = suggest(trial)
        tasks = [('UEDO-ES', n, d, s, pr.BUDGET, params) for n, d in pr.train_cells() for s in range(N_RUNS_TUNE)]
        errors = {}
        for row in pr.execute(tasks, pool = pool):
            errors.setdefault((row['problem'], int(row['dim'])), []).append(tuning_metric(row['family'], float(row['error'])))
        v, r_cec, r_eng = value({c: float(np.median(e)) for c, e in errors.items()}, pan)
        trial.set_user_attr('rank_cec', r_cec)
        trial.set_user_attr('rank_eng', r_eng)
        print(f'trial {trial.number}, value {v:.3f}, {params}', flush = True)
        return v

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with ProcessPoolExecutor(max_workers = pr.PROCESSES) as pool:
        study.optimize(objective, n_trials = N_TRIALS - done)


def analyze():
    """Chosen parameters, table of trials and figures of the study (history and each parameter against the value)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    study = optuna.load_study(study_name = STUDY, storage = STORAGE)
    trials = study.trials_dataframe()
    trials.to_csv(os.path.join(FOLDER, 'trials.csv'), index = False)
    best = suggest(optuna.trial.FixedTrial(study.best_trial.params))
    with open(pr.UEDO_PARAMS, 'w') as fh:
        json.dump(best, fh, indent = 2)
    importance = optuna.importance.get_param_importances(study, evaluator = optuna.importance.FanovaImportanceEvaluator(seed = 0))
    with open(os.path.join(FOLDER, 'study.json'), 'w') as fh:
        json.dump({'best': best, 'value': study.best_value, 'trial': study.best_trial.number,
                   'rank_cec_train': study.best_trial.user_attrs['rank_cec'],
                   'rank_eng_train': study.best_trial.user_attrs['rank_eng'],
                   'fanova_importance': importance, 'n_trials': len(trials), 'n_runs_tune': N_RUNS_TUNE,
                   'eng_weight': ENG_WEIGHT, 'tpe_seed': TPE_SEED, 'budget': pr.BUDGET,
                   'space': SPACE, 'optuna': optuna.__version__, 'train_cells': pr.train_cells()},
                  fh, indent = 2)
    # figure 1, value of each trial and best so far
    v = trials['value'].values
    fig, ax = plt.subplots(figsize = (6.5, 3))
    ax.scatter(trials['number'], v, s = 9, color = '#9aa0a8', label = 'trial')
    ax.plot(trials['number'], np.minimum.accumulate(v), color = '#2a6fdb', linewidth = 2, label = 'best so far')
    ax.set_xlabel('trial'); ax.set_ylabel('objective (mean rank)'); ax.legend(frameon = False)
    ax.grid(color = '#e3e5e8', linewidth = 0.5); fig.tight_layout()
    fig.savefig(os.path.join(FOLDER, 'tuning_history.pdf')); plt.close(fig)
    # figure 2, each parameter against the value of the trial, color = trial number
    names = {'N': 'population size $\\bar N$', 'sigma0': 'initial step $\\sigma_0$', 'phi': 'explorer scale $\\phi$',
             'c': 'success factor $c$'}
    fig, axs = plt.subplots(1, 4, figsize = (10, 2.8), sharey = True)
    for ax, p in zip(axs, SPACE):
        sc = ax.scatter(trials[f'params_{p}'], v, c = trials['number'], cmap = 'viridis', s = 9)
        ax.axvline(best[p], color = '#c0392b', linewidth = 1)
        if p == 'sigma0':
            ax.set_xscale('log')
        ax.set_xlabel(names[p]); ax.grid(color = '#e3e5e8', linewidth = 0.5)
        ax.set_title(f'fANOVA importance {importance[p]:.2f}', fontsize = 8)
    axs[0].set_ylabel('objective (mean rank)')
    fig.colorbar(sc, ax = axs, label = 'trial', shrink = 0.9)
    fig.savefig(os.path.join(FOLDER, 'tuning_params.pdf'), bbox_inches = 'tight'); plt.close(fig)
    print(json.dumps({'best': best, 'value': study.best_value, 'trial': study.best_trial.number,
                      'importance': importance}, indent = 2))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze, 'clean': clean_study}[sys.argv[1]]()
