# UEDO-ES: code, raw runs and analysis

https://doi.org/10.5281/zenodo.25019134

Code and data to reproduce every result of the paper

> J. F. Agudelo, D. F. Fonseca, D. Sanin-Villa. *UEDO-ES: a simple elitist algorithm with fixed
> parameters, competitive with adaptive differential evolution under a short evaluation budget.*

UEDO-ES is compared with 12 algorithms (8 classical metaheuristics and 4 SHADE variants) on
119 CEC 2005, 2020 and 2022 function and dimension pairs, 8 constrained engineering problems and
a photovoltaic allocation problem in the 69-bus network, with 15 000 evaluations per run.

## Layout

```
algorithms/            one file per algorithm, each opens with its parameters and the page or
                       equation of its paper
  __init__.py          REGISTRY, the 13 algorithms of the paper
  uedo_es.py           the proposed algorithm (Section 3)
  uedo_es_ablation.py  variants for the ablation study
problems/              benchmark problems
  cec.py               CEC 2005, 2020 and 2022, a port of the organizers' official code
  engineering.py       the 8 engineering problems with Deb's feasibility rules
  pv69.py              PV siting and sizing in the 69-bus network, 24 hours
  data/                official CEC data files and MATPOWER case69.m
core/
  protocol.py          budget, seeds, initial population, TRAIN/TEST split, runner, raw file
  stats.py             metric, Friedman, signed-rank, Mann-Whitney, Holm
experiments/           scripts that produce the raw results (steps 1 to 6 below)
analysis/report.py     every table and figure of the paper from the raw results
params/                parameters of UEDO-ES chosen by the tuning
results/               raw results of the paper (see below) and the generated report
validation/            checks of the CEC port, the ports of the competitors and the engineering
                       problems against official and authors' code (validation/README.md)
```

## Installation

Python 3.10 or later.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate   (Linux, macOS)
pip install -r requirements.txt
```

All commands run from the root of the repository.

## Reproducing the paper

The raw results of the paper are included, so the tables and figures can be rebuilt in minutes
without rerunning anything.

```
python -m analysis.report
```

writes `results/report/` (see "Tables and figures" below). The convergence curves are stored in
`results/report/curves.pkl`; without that file the report reruns them, about an hour with 2
processes.

To rerun the experiments from scratch, delete or rename the files of `results/` and run the steps
in order. Every step can be interrupted and relaunched, it only runs what is missing.
`PROCESSES` sets the number of parallel runs (default 2), for example `set PROCESSES=7` on
Windows or `export PROCESSES=7` on Linux.

| Step | Command | Writes | Paper section |
|---|---|---|---|
| 1 | `python -m experiments.comparison` | `results/runs.csv` (competitors, needed by the tuning panel) | Results, Engineering Application |
| 2 | `python -m experiments.tuning run` then `python -m experiments.tuning analyze` | `results/tuning/`, `params/uedo_es_15000.json` | Tuning of UEDO-ES |
| 3 | `python -m experiments.comparison` (again, now runs UEDO-ES) | `results/runs.csv` | Results, Engineering Application |
| 4 | `python -m experiments.ablation run` | `results/ablation.csv` | Ablation study |
| 5 | `python -m experiments.hand_set` | rows of the hand-set UEDO-ES in `results/runs.csv` | Discussion |
| 6 | `python -m experiments.timing` | `results/timing.csv` (run alone on one machine) | Engineering Application, run times |
| 7 | `python -m experiments.pv_allocation` | `results/pv_runs.csv` | Engineering Application, PV allocation |
| 7b | `python -m experiments.pv_reference` | `results/pv_reference.json` | Engineering Application, best known value of the PV case (about 75 s, 3 processes) |
| 8 | `python -m analysis.report` | `results/report/` | all tables and figures |

## Protocol

| | |
|---|---|
| Budget | 15 000 evaluations per run on CEC and engineering (`BUDGET` in `core/protocol.py`) |
| Runs | 30 independent runs per cell |
| CEC | 2005 F1-F25 in D = 10, 30, 50, 2020 F1-F10 and 2022 F1-F12 in D = 10, 20, 119 cells |
| Engineering | pressure vessel, welded beam, spring, three-bar truss, speed reducer, cantilever beam, I-beam, disc clutch brake |
| Seeds | crc32 of "problem, dimension, run". All algorithms start from the same initial population |
| Competitors | parameters of their papers, not tuned (defaults of each file in `algorithms/`) |
| UEDO-ES | 4 parameters chosen with Optuna on the TRAIN split only |

## Raw results

| File | Content |
|---|---|
| `results/runs.csv` | one row per run, 13 algorithms plus the hand-set UEDO-ES, 127 cells, 30 runs (53 340 rows). Column `params` holds the effective parameters of the run |
| `results/tuning/study.db` | Optuna study of the tuning, 200 trials (best trial 88, value 1.40) |
| `results/ablation.csv` | 5 variants of UEDO-ES, 127 cells, 30 runs |
| `results/timing.csv` | run 0 of every cell and algorithm, timed on one machine |
| `results/pv_runs.csv` | PV case, 13 algorithms, 30 runs, best design and exact convergence trace |
| `results/pv_reference.json` | PV case, the three SciPy differential evolution runs behind the best known value |

`python -m experiments.check_runs` reruns 3 random rows per algorithm and checks that they match
bit for bit. Any row of `runs.csv` can be reproduced on its own:

```python
from core import protocol as pr
pr.run_one(('jSO', '05-F9-Rastrigin', 30, 7, pr.BUDGET, {}))
```

## Tables and figures

`analysis/report.py` writes one file per table or figure in `results/report/pieces/`, named after
the LaTeX label of the manuscript, so each enters the paper with `\input{pieces/<file>}`. The
figures they include are in `results/report/fig/` (`convergence_by_type.pdf`, `history_2d_F9.pdf`,
`history_2d_F15.pdf`, `box_eng.pdf`), so copy both folders next to the manuscript.

| Paper | Piece |
|---|---|
| Friedman mean rank by suite and dimension | `tab_friedman.tex` |
| Rank per function, CEC 2005 D = 30, CEC 2020 and 2022 D = 20 | `tab_rangos2005.tex`, `tab_rangos2020.tex`, `tab_rangos2022.tex` |
| Mean rank by function type | `tab_tipos.tex` |
| Mann-Whitney counts | `tab_mw.tex` |
| Wilcoxon signed-rank across functions | `tab_wilcoxon.tex` |
| Mean, standard deviation and Mann-Whitney marks | `tab_cec2005.tex`, `tab_cec2020.tex`, `tab_cec2022.tex` |
| Mann-Whitney p-values | `tab_p_cec2005.tex`, `tab_p_cec2020.tex`, `tab_p_cec2022.tex` |
| Convergence by function type | `fig_conv_tipos.tex`, `tab_convergencia.tex` |
| 2D search history | `fig_hist_F9.tex`, `fig_hist_F15.tex` |
| Ablation | `tab_ablacion.tex` |
| Engineering problems | `tab_ing.tex`, `tab_p_ing.tex`, `tab_disenos.tex`, `fig_box_ing.tex` |
| Run times | `tab_tiempos.tex` |
| Tuning history and parameters | `fig/tuning_history.pdf`, `fig/tuning_params.pdf` (written by `experiments.tuning analyze`) |
| PV case, hand-set run, tuning numbers quoted in the text | `summary.txt` |
| Supplementary material | `supplementary.tex` |

## Notes on reproducibility

- **Platforms.** The runs of the paper were made on Windows (Python 3.12.10, NumPy 2.2.6). On the same
  platform every run is reproduced bit for bit. Between Windows and Linux some runs differ in the
  last digits, because the math libraries round sine, cosine and similar functions differently and
  the search amplifies it. This happens most often with GBO, NRBO and RUN and on functions such as
  CEC 2005 F12, with the same distribution of results.
- **Seeds of the engineering problems and the PV case** use the labels these problems had when the
  runs were made (`core/protocol.py`, `SEED_LABELS`, and `experiments/pv_allocation.py`,
  `SEED_NAME`), so every stored row can be reproduced.
- **Hand-set run.** `summary.txt` gives its signed-rank p-values unadjusted and with the Holm
  adjustment (the values quoted in the Discussion). It uses `normalize = False`, the version of
  UEDO-ES that works on the original box, as stated in the paper.
- **Tuning.** Each trial reseeds the TPE sampler, so the study does not depend on interruptions.
  Another Optuna version may propose other trials; the stored study is in `results/tuning/study.db`.
  The fANOVA importances depend slightly on the scikit-learn version (third decimal).
- **CEC functions** come from `problems/cec.py`, a port of the official code validated against the
  compiled official code on 23 919 points (maximum relative error 1.6e-10,
  `python -m validation.cec_official.validate`). opfunu 1.0.4 is not used because it implements 31
  of the 47 functions incorrectly.

## License

MIT, see `LICENSE`. If you use this code or data, please cite the article.
