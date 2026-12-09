"""
Every table and figure of the paper and of the supplementary material, as LaTeX pieces.

Writes to results/report/
  pieces/<label>.tex   one file per table or figure, named after its LaTeX label
  fig/                 figures in PDF, used by the pieces as fig/...
  supplementary.tex    standalone supplementary material
  summary.txt          numbers quoted in the text (hand-set run, PV case, tuning)
  curves.pkl           convergence curves, reused when present (about an hour to rerun)

The pieces need booktabs, adjustbox, multirow, float, rotating and graphicx.
Metric and tests are in core/stats.py.

Usage: python -m analysis.report
"""

import json
import os
import pickle
import textwrap
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt # noqa: E402
import numpy as np # noqa: E402
import pandas as pd # noqa: E402
from matplotlib.colors import LogNorm # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter # noqa: E402

from algorithms import REGISTRY # noqa: E402
from core import protocol as pr # noqa: E402
from core.stats import add_metric, friedman, holm, rank_sum, signed_rank # noqa: E402
from problems import ENGINEERING, build, engineering # noqa: E402

FOLDER = os.path.join(pr.RESULTS, 'report')
PIECES = os.path.join(FOLDER, 'pieces')
FIG = os.path.join(FOLDER, 'fig')
ALG = list(REGISTRY)
RIV = ALG[1:]
CLOSEST = ['jSOa', 'jSO', 'L-SHADE'] # the 3 closest to UEDO-ES in the overall Friedman (all CEC)
ZOOM_FROM = 0.1 # curves are shown from this fraction of the budget, the first cut of the convergence table
DIMS = {2005: [10, 30, 50], 2020: [10, 20], 2022: [10, 20]}
MAIN_DIM = {2005: 30, 2020: 20, 2022: 20} # dimension shown in the paper
FLOOR = 1e-8
HOLM_TXT = 'p-values adjusted with the Holm procedure over the 12 comparisons, '
# variants within a suite that share a data file (same base function or same composition)
FAMILIES_05 = [{2, 4}, {15, 16, 17}, {18, 19, 20}, {21, 22, 23}, {24, 25}]

HC = 'Rotated Hybrid Composition'
NAMES = { # Suganthan et al. (2005), Yue et al. (2019), Kumar et al. (2021)
    2005: ['Shifted Sphere', 'Shifted Schwefel 1.2', 'Shifted Rotated High Conditioned Elliptic',
           'Shifted Schwefel 1.2 with Noise', 'Schwefel 2.6 with Optimum on Bounds', 'Shifted Rosenbrock',
           'Shifted Rotated Griewank without Bounds', 'Shifted Rotated Ackley with Optimum on Bounds',
           'Shifted Rastrigin', 'Shifted Rotated Rastrigin', 'Shifted Rotated Weierstrass', 'Schwefel 2.13',
           'Expanded Extended Griewank plus Rosenbrock', 'Shifted Rotated Expanded Scaffer F6',
           'Hybrid Composition 1', f'{HC} 1', f'{HC} 1 with Noise', f'{HC} 2',
           f'{HC} 2 with Narrow Basin', f'{HC} 2 with Optimum on Bounds', f'{HC} 3',
           f'{HC} 3 with High Condition Number', f'Non-Continuous {HC} 3', f'{HC} 4',
           f'{HC} 4 without Bounds'],
    2020: ['Shifted and Rotated Bent Cigar', 'Shifted and Rotated Schwefel',
           'Shifted and Rotated Lunacek bi-Rastrigin', 'Expanded Rosenbrock plus Griewank',
           'Hybrid Function 1', 'Hybrid Function 2', 'Hybrid Function 3',
           'Composition Function 1', 'Composition Function 2', 'Composition Function 3'],
    2022: ['Shifted and full Rotated Zakharov', 'Shifted and full Rotated Rosenbrock',
           'Shifted and full Rotated Expanded Schaffer f6', 'Shifted and full Rotated Non-Continuous Rastrigin',
           'Shifted and full Rotated Levy', 'Hybrid Function 1', 'Hybrid Function 2', 'Hybrid Function 3',
           'Composition Function 1', 'Composition Function 2', 'Composition Function 3', 'Composition Function 4'],
}
GROUPS = { # (type, first, last)
    2005: [('Unimodal functions', 1, 5), ('Basic multimodal functions', 6, 12),
           ('Expanded multimodal functions', 13, 14), ('Hybrid composition functions', 15, 25)],
    2020: [('Unimodal function', 1, 1), ('Basic functions', 2, 4), ('Hybrid functions', 5, 7),
           ('Composition functions', 8, 10)],
    2022: [('Unimodal function', 1, 1), ('Basic functions', 2, 5), ('Hybrid functions', 6, 8),
           ('Composition functions', 9, 12)],
}
ENG = [(n, engineering.LABELS[n]) for n in ENGINEERING]
# functions of the convergence curves, one per type
CURVE_CELLS = [('05-F1-Sphere', 30), ('05-F9-Rastrigin', 30), ('05-F13-GriewankRosenbrock', 30), ('05-F21-RotComp3', 30),
               ('20-F1-BentCigar', 20), ('20-F3-LunacekBiRastrigin', 20), ('20-F6-Hybrid2', 20), ('20-F9-Comp2', 20),
               ('22-F1-Zakharov', 20), ('22-F4-Rastrigin', 20), ('22-F7-Hybrid2', 20), ('22-F10-Comp2', 20)]
# main convergence figure, one row per type and three cases chosen by a rule (cells_by_type)
SOTA = ['L-SHADE', 'jSO', 'jSOa', 'NL-SHADE-LBC'] # reference of the selection rule
TYPES = [('unimodal', 'Unimodal'), ('multimodal', 'Multimodal'), ('hybrid', 'Hybrid'), ('composition', 'Composition')]
CASES = ['best case', 'median case', 'worst case']
# functions of the 2D history (no rotation matrix needed), the first 2 go to the paper
HISTORY = [('05-F9-Rastrigin', 9), ('05-F15-Comp1', 15), ('05-F1-Sphere', 1), ('05-F13-GriewankRosenbrock', 13)]
BUDGET_2D = 3_000

SIG = {'+': '$^{+}$', '=': '$^{\\approx}$', '-': '$^{-}$'}
MW = ('Mann-Whitney U test (Wilcoxon rank-sum) of UEDO-ES vs each algorithm, $\\alpha = 0.05$. '
      '$^{+}$ UEDO-ES significantly better, $^{\\approx}$ no significant difference, $^{-}$ UEDO-ES significantly worse')
VERS = {'mean': ('Ave', 'Std', 'mean', 'standard deviation'), 'median': ('Med', 'IQR', 'median', 'interquartile range')}
UEDO, OTHER, INK, GREY = '#2a6fdb', '#b9bec7', '#3a3f47', '#7d838c'
STYLE = {'UEDO-ES': (UEDO, '-', 2.2), 'jSO': ('#2e9e6a', '--', 1.5), 'jSOa': ('#d9822b', ':', 1.8),
         'L-SHADE': ('#8e5bb8', '-.', 1.5), 'NL-SHADE-LBC': ('#c0392b', (0, (5, 1, 1, 1)), 1.5)}
PREAMBLE = ('\\documentclass[10pt]{article}\n\\usepackage[margin=1.5cm]{geometry}\n'
            '\\usepackage{booktabs,adjustbox,multirow,graphicx,float,amsmath,rotating}\n')


# ---------------------------------------------------------------- data and statistics

def data():
    """Runs of the paper comparison with the column metric and the CEC suite year."""
    df = add_metric(pr.current_rows(pr.read_runs()))
    df['year'] = np.where(df['family'] == 'cec',
                          2000 + pd.to_numeric(df['problem'].str[:2], errors = 'coerce').fillna(0), 0).astype(int)
    return df


def function_type(year, k):
    """Type of function k of the suite, with the 4 types of the paper (basic and expanded multimodal together)."""
    title = next(t for t, i0, i1 in GROUPS[year] if i0 <= k <= i1).lower()
    if 'unimodal' in title:
        return 'unimodal'
    if 'composition' in title:
        return 'composition'
    if 'hybrid' in title:
        return 'hybrid'
    return 'multimodal'


def cells_by_type(df):
    """
    Declared rule of the convergence figure. In each CEC cell
    r = log10((median of UEDO-ES + FLOOR) / (lowest median of SOTA + FLOOR)), and in each type the
    cell with the smallest r (best case of UEDO-ES), the median r and the largest r (worst case).
    """
    g = df[df['family'] == 'cec']
    med = g.groupby(['problem', 'dim', 'algorithm'])['metric'].median().unstack()
    r = np.log10((med['UEDO-ES'] + FLOOR) / (med[SOTA].min(axis = 1) + FLOOR))
    kind = {(n, d): function_type(2000 + int(n[:2]), int(n.split('-')[1][1:])) for n, d in r.index}
    sel = {}
    for t, _ in TYPES:
        rt = r[[kind[i] == t for i in r.index]].sort_values(kind = 'stable')
        sel[t] = [(n, int(d)) for n, d in (rt.index[0], rt.index[(len(rt) - 1) // 2], rt.index[-1])] # best, median, worst
    return sel


def cell(df, year, d):
    return df[(df['family'] == 'cec') & (df['year'] == year) & (df['dim'] == d)]


def iqr(x):
    return np.subtract(*np.percentile(x, [75, 25]))


def summary(g, which):
    """Center and spread per (problem, algorithm)."""
    gr = g.groupby(['problem', 'algorithm'])['metric']
    if which == 'mean':
        return gr.mean().unstack()[ALG], gr.std(ddof = 1).unstack()[ALG]
    return gr.median().unstack()[ALG], gr.agg(iqr).unstack()[ALG]


def is_train_variant(name):
    """True if it is TEST and shares a data file with a TRAIN function of its suite (near copy)."""
    if pr.is_train(name) or not name.startswith('05-'):
        return False
    k = int(name.split('-')[1][1:])
    train = {int(n.split('-')[1][1:]) for n in pr.TRAIN_CEC if n.startswith('05-')}
    return any(k in fam and fam & train for fam in FAMILIES_05)


def mann_whitney(g, base = 'UEDO-ES', rivals = None):
    """p and sign of Mann-Whitney per (problem, rival), p adjusted with Holm over the rivals of each problem."""
    rivals = rivals or RIV
    p, s = {}, {}
    for prob, h in g.groupby('problem'):
        x = h[h['algorithm'] == base]['metric'].values
        res = {a: rank_sum(x, h[h['algorithm'] == a]['metric'].values) for a in rivals}
        adj = holm([res[a][0] for a in rivals])
        p[prob] = dict(zip(rivals, adj))
        # Holm only raises the p-values, so a sign can only change from +/- to =
        s[prob] = {a: (res[a][1] if pa < 0.05 else '=') for a, pa in zip(rivals, adj)}
    return pd.DataFrame(p).T[rivals], pd.DataFrame(s).T[rivals]


def signed_rank_row(M, base = 'UEDO-ES', rivals = None):
    """Signed-rank of base against each rival with Holm. Returns {rival: (p, sign)}."""
    rivals = rivals or RIV
    res = {a: signed_rank(M[base], M[a]) for a in rivals}
    adj = holm([res[a][3] for a in rivals])
    return {a: (pa, res[a][4] if pa < 0.05 else '=') for a, pa in zip(rivals, adj)}


def signed_rank_groups(df, which):
    """Matrix cells x algorithms per suite (all its dimensions) and for all CEC."""
    M = {year: pd.concat([summary(cell(df, year, d), which)[0] for d in dims]) for year, dims in DIMS.items()}
    return [(f'CEC {year}', m) for year, m in M.items()] + [('All CEC', pd.concat(M.values()))]


def count(sg, rivals = None):
    return {a: [int((sg[a] == s).sum()) for s in '+=-'] for a in (rivals or RIV)}


# ---------------------------------------------------------------- latex

num = lambda v: f'{v:.2E}'


def bold_best(vals, fmt):
    b = fmt(min(vals)) # tie at the shown precision
    return [f'\\textbf{{{fmt(v)}}}' if fmt(v) == b else fmt(v) for v in vals]


def table(title, label, cols, rows, align, height = None, sideways = False):
    """sideways = True puts the table on a landscape page (sidewaystable), for the wide ones."""
    if sideways:
        box, env = 'max width=\\textheight, max totalheight=0.9\\textwidth', 'sidewaystable'
    else:
        box, env = 'max width=\\textwidth' + (f', max totalheight={height}\\textheight' if height else ''), 'table'
    s = [f'\\begin{{{env}}}' + ('' if sideways else '[H]'), '\\centering', f'\\caption{{{title}}}', f'\\label{{{label}}}',
         f'\\begin{{adjustbox}}{{{box}}}', f'\\begin{{tabular}}{{{align}}}', '\\toprule',
         ' & '.join(cols) + ' \\\\', '\\midrule']
    s += [r if isinstance(r, str) else ' & '.join(r) + ' \\\\' for r in rows]
    return '\n'.join(s + ['\\bottomrule', '\\end{tabular}', '\\end{adjustbox}', f'\\end{{{env}}}']) + '\n'


def figure(file, title, label):
    return ('\\begin{figure}[H]\n\\centering\n'
            f'\\includegraphics[width=\\textwidth]{{fig/{file}}}\n\\caption{{{title}}}\n\\label{{{label}}}\n'
            '\\end{figure}\n')


def group(title, ncols):
    return f'\\midrule\n\\multicolumn{{{ncols}}}{{l}}{{\\textit{{{title}}}}} \\\\\n\\midrule'


def function_keys(index):
    return {p.split('-')[1]: p for p in index}


def table_friedman(df, which, label):
    _, _, word, _ = VERS[which]
    rows, every = [], []
    for year, dims in DIMS.items():
        for d in dims:
            cen, _ = summary(cell(df, year, d), which)
            Rj, chi2, p = friedman(cen)
            every.append(cen)
            rows.append([f'CEC {year} D={d}'] + bold_best([Rj[a] for a in ALG], lambda v: f'{v:.2f}')
                        + [f'{chi2:.2f}', f'{p:.1E}'])
    M = pd.concat(every)
    Rj, chi2, p = friedman(M)
    rows += ['\\midrule', ['All CEC'] + bold_best([Rj[a] for a in ALG], lambda v: f'{v:.2f}') + [f'{chi2:.2f}', f'{p:.1E}']]
    return table(f'Friedman mean rank on the {word} error (lower is better), Friedman statistic $\\chi^2_F$ '
                 f'({len(ALG) - 1} degrees of freedom) with its p-value. '
                 f'{pr.BUDGET} evaluations, 30 runs', label,
                 ['Suite'] + ALG + ['$\\chi^2_F$', 'Friedman $p$'], rows, 'l' + 'c' * (len(ALG) + 2))


def table_signed_rank(df, which, label):
    _, _, word, _ = VERS[which]
    rows = []
    for name, M in signed_rank_groups(df, which):
        row = [name, str(len(M))]
        for a, (p, s) in signed_rank_row(M).items():
            row.append((f'\\textbf{{{p:.1E}}}' if p >= 0.05 else f'{p:.1E}') + SIG[s])
        if name == 'All CEC':
            rows.append('\\midrule')
        rows.append(row)
    return table(f'Wilcoxon signed-rank test of UEDO-ES vs each algorithm across functions, on the {word} error of '
                 'each function (all dimensions of each suite together), two-sided, $\\alpha = 0.05$, ' + HOLM_TXT + '$p \\geq 0.05$ '
                 'in bold. $^{+}$ UEDO-ES significantly better, $^{\\approx}$ no significant difference, $^{-}$ UEDO-ES '
                 'significantly worse', label, ['Suite', 'Functions'] + [f'vs {a}' for a in RIV], rows, 'lc' + 'c' * len(RIV))


def table_mw_count(df, label):
    rows, total = [], {a: [0, 0, 0] for a in RIV}
    for year, dims in DIMS.items():
        for d in dims:
            c = count(mann_whitney(cell(df, year, d))[1])
            rows.append([f'CEC {year} D={d}'] + ['/'.join(map(str, c[a])) for a in RIV])
            for a in RIV:
                total[a] = [x + y for x, y in zip(total[a], c[a])]
    rows += ['\\midrule', ['Total'] + ['/'.join(map(str, total[a])) for a in RIV]]
    return table('Mann-Whitney U test (Wilcoxon rank-sum) of UEDO-ES vs each algorithm per function, '
                 '$\\alpha = 0.05$, +/$\\approx$/$-$ = number of functions where UEDO-ES is significantly '
                 'better / not different / significantly worse. All $p$-values and marks are adjusted with the Holm '
                 'procedure over the twelve competitors of each function', label, ['Suite'] + RIV, rows, 'l' + 'c' * len(RIV))


def table_split(df, label):
    """
    Friedman, signed-rank and Mann-Whitney counts separating the functions seen by the tuning
    (TRAIN, core.protocol.TRAIN_CEC and TRAIN_ENG) from those it never saw (TEST).
    """
    M = pd.concat([summary(cell(df, a, d), 'mean')[0] for a, ds in DIMS.items() for d in ds])
    train = M.index.map(pr.is_train).values.astype(bool)
    variant = M.index.map(is_train_variant).values.astype(bool)
    parts = [('TEST', M[~train]), ('TEST strict', M[~train & ~variant]), ('TRAIN', M[train]), ('All', M)]
    nc = len(ALG) + 4
    rows = [group('Friedman mean rank on the mean error (CEC)', nc).split('\n', 1)[1]]
    for name, m in parts:
        Rj, chi2, p = friedman(m)
        rows.append([name, str(len(m))] + bold_best([Rj[a] for a in ALG], lambda v: f'{v:.2f}') + [f'{chi2:.2f}', f'{p:.1E}'])
    rows.append(group('Wilcoxon signed-rank p-value, UEDO-ES vs each algorithm (CEC)', nc))
    for name, m in parts:
        row = [name, str(len(m)), '--']
        for a, (p, s) in signed_rank_row(m).items():
            row.append((f'\\textbf{{{p:.1E}}}' if p >= 0.05 else f'{p:.1E}') + SIG[s])
        rows.append(row + ['', ''])
    rows.append(group('Mann-Whitney U per function, +/$\\approx$/$-$', nc))
    sg = pd.concat([mann_whitney(cell(df, a, d))[1] for a, ds in DIMS.items() for d in ds])
    sg_eng = mann_whitney(df[df['family'] == 'eng'])[1]
    for name, s in [('CEC TEST', sg[~sg.index.map(pr.is_train).values.astype(bool)]),
                    ('Eng. TEST', sg_eng[~sg_eng.index.map(pr.is_train).values.astype(bool)]),
                    ('Eng. TRAIN', sg_eng[sg_eng.index.map(pr.is_train).values.astype(bool)])]:
        c = count(s)
        rows.append([name, str(len(s)), '--'] + ['/'.join(map(str, c[a])) for a in RIV] + ['', ''])
    return table(f'Results split by tuning partition. TRAIN are the {int(train.sum())} CEC function and dimension pairs '
                 '(2 functions of each type, every dimension) and the 4 engineering problems seen by the tuner, '
                 f'TEST are the remaining {int((~train).sum())} CEC pairs and 4 engineering problems, never used during tuning. '
                 f'TEST strict also removes the {int((~train & variant).sum())} pairs of CEC 2005 functions that share their data '
                 'file with a TRAIN function of the same suite (F15 and F17 with F16, F25 with F24). ' + HOLM_TXT +
                 'Wilcoxon $p \\geq 0.05$ in bold, $^{+}$ UEDO-ES significantly better, $^{\\approx}$ no significant '
                 'difference, $^{-}$ UEDO-ES significantly worse', label,
                 ['Set', 'Functions'] + ALG + ['$\\chi^2_F$', 'Friedman $p$'], rows, 'lc' + 'c' * (len(ALG) + 2), sideways = True)


def table_positions(df, label):
    """How many functions UEDO-ES leaves at each position (1 to 13) by mean error, per group."""
    rows, total = [], np.zeros(len(ALG), int)
    for year, dims in DIMS.items():
        for d in dims:
            cen, _ = summary(cell(df, year, d), 'mean')
            pos = 1 + (cen[RIV].values < cen[['UEDO-ES']].values).sum(axis = 1) # ties share the better position
            c = np.bincount(pos, minlength = len(ALG) + 1)[1:]
            total += c
            rows.append([f'CEC {year} D={d}', str(len(cen))] + [str(v) if v else '' for v in c])
    rows += ['\\midrule', ['All CEC', str(total.sum())] + [str(v) if v else '' for v in total]]
    return table(f'Number of functions on which UEDO-ES takes each position among the {len(ALG)} algorithms, by mean error. '
                 'Position = 1 + number of algorithms with a strictly lower mean error, so ties share the better position',
                 label, ['Suite', 'Functions'] + [str(k) for k in range(1, len(ALG) + 1)], rows, 'lc' + 'c' * len(ALG))


def table_ranks(df, year, d, label):
    """Rank of each algorithm on each function by mean error (ties with the average rank), and the Friedman mean rank."""
    cen, _ = summary(cell(df, year, d), 'mean')
    R = cen.rank(axis = 1)
    keys = function_keys(cen.index)
    fmt = lambda v: f'{v:.0f}' if v == int(v) else f'{v:.1f}'
    rows = []
    for title, i0, i1 in GROUPS[year]:
        rows.append(group(title, len(ALG) + 1) if rows else group(title, len(ALG) + 1).split('\n', 1)[1])
        for i in range(i0, i1 + 1):
            p = keys[f'F{i}']
            rows.append([f'F{i} {NAMES[year][i - 1]}'] + bold_best(list(R.loc[p]), fmt))
    Rj = R.mean()
    rows += ['\\midrule', ['Mean rank'] + bold_best([Rj[a] for a in ALG], lambda v: f'{v:.2f}'),
             ['Position'] + [str(v) for v in Rj.rank(method = 'min').astype(int)]]
    return table(f'CEC {year}, D = {d}. Rank of each algorithm on each function by mean error over 30 runs '
                 '(1 = lowest error, ties share the average rank), best rank in bold. The mean rank is the Friedman mean rank',
                 label, ['Function'] + ALG, rows, 'l' + 'c' * len(ALG))


def table_types(df, label):
    """Friedman mean rank per function type, all suites and dimensions together."""
    cen = pd.concat([summary(cell(df, a, d), 'mean')[0].assign(cls = cell(df, a, d).groupby('problem')['class'].first())
                     for a, ds in DIMS.items() for d in ds])
    kinds = [('unimodal', 'Unimodal'), ('multimodal', 'Multimodal (basic and expanded)'), ('hybrid', 'Hybrid'),
             ('composition', 'Composition')]
    rows = []
    for key, name in kinds:
        g = cen[cen['cls'] == key][ALG]
        Rj, chi2, p = friedman(g)
        rows.append([name, str(len(g))] + bold_best([Rj[a] for a in ALG], lambda v: f'{v:.2f}'))
    return table('Friedman mean rank on the mean error by function type, all CEC suites and dimensions together '
                 '(lower is better)', label, ['Type', 'Functions'] + ALG, rows, 'lc' + 'c' * len(ALG))


def table_convergence(df, label):
    """Algorithm with the lowest median error at three moments of the run, in each panel of the figure by type."""
    sel = cells_by_type(df)
    D = curves([c for t, _ in TYPES for c in sel[t]])
    x, C = D['grid'], D['curves']
    moments = [int(0.1 * pr.BUDGET), int(0.5 * pr.BUDGET), pr.BUDGET]
    rows = []
    for type_name, case, (n, d) in [(nt, c, cl) for t, nt in TYPES for c, cl in zip(CASES, sel[t])]:
        year = 2000 + int(n[:2])
        k = int(n.split('-')[1][1:])
        med = {a: np.median(np.array([np.maximum(C[(a, n, d, s)][0], FLOOR) for s in range(pr.N_RUNS)]), axis = 0)
               for a in ['UEDO-ES'] + CLOSEST}
        row = [type_name, case, f'CEC {year} F{k}', str(d)]
        for e in moments:
            i = int(np.searchsorted(x, e, side = 'right')) - 1
            order = sorted(med, key = lambda a: (np.nan_to_num(med[a][i], nan = np.inf), a != 'UEDO-ES'))
            row.append(order[0])
        rows.append(row)
    return table('Algorithm with the lowest median error among UEDO-ES, ' + ', '.join(CLOSEST) + ' at 10\\%, 50\\% '
                 'and 100\\% of the budget, on the functions of Figure~\\ref{fig:conv_tipos}', label,
                 ['Type', 'Case', 'Function', 'D'] + [f'{e} evaluations' for e in moments], rows, 'lllcccc')


def table_cec(df, year, d, which, label):
    C, Dd, word, spread = VERS[which]
    g = cell(df, year, d)
    cen, dis = summary(g, which)
    _, sg = mann_whitney(g)
    keys = function_keys(cen.index)
    Rj, _, _ = friedman(cen)
    rows = []
    for title, i0, i1 in GROUPS[year]:
        rows.append(group(title, len(ALG) + 2))
        for i in range(i0, i1 + 1):
            p = keys[f'F{i}']
            c = bold_best(list(cen.loc[p]), num)
            c = [c[0]] + [x + SIG[sg.loc[p, a]] for x, a in zip(c[1:], RIV)]
            rows.append(f'\\multirow{{2}}{{*}}{{F{i} {NAMES[year][i - 1]}}} & {C} & ' + ' & '.join(c) + ' \\\\')
            rows.append(f' & {Dd} & ' + ' & '.join(num(v) for v in dis.loc[p]) + ' \\\\')
    cnt = count(sg)
    rows += ['\\midrule', ['+/$\\approx$/$-$', '', '--'] + ['/'.join(map(str, cnt[a])) for a in RIV],
             ['Friedman mean rank', ''] + bold_best([Rj[a] for a in ALG], lambda v: f'{v:.2f}'),
             ['Rank', ''] + [str(v) for v in Rj.rank(method = 'min').astype(int)]]
    return table(f'CEC {year}, D = {d}. {word.capitalize()} ({C}) and {spread} ({Dd}) of the error '
                 f'$|f(x^*) - f^*|$, with $x^*$ the best point of the run, over 30 runs, {pr.BUDGET} evaluations, best {word} in bold. '
                 f'Friedman rank on the {word} error. {MW}. All $p$-values and marks are adjusted with the Holm procedure '
                 'over the twelve competitors of each function', label,
                 ['Function', ''] + ALG, rows, 'll' + 'r' * len(ALG), sideways = True)


def table_eng(df, which, label):
    C, Dd, word, spread = VERS[which]
    g = df[df['family'] == 'eng']
    cen, dis = summary(g, which)
    _, sg = mann_whitney(g)
    rows = []
    for p, name in ENG:
        c = bold_best(list(cen.loc[p]), lambda v: f'{v:.5E}')
        c = [c[0]] + [x + SIG[sg.loc[p, a]] for x, a in zip(c[1:], RIV)]
        rows.append([f'\\multirow{{2}}{{*}}{{{name}}}', C] + c)
        rows.append(['', Dd] + [f'{v:.2E}' for v in dis.loc[p]])
    Rj, _, _ = friedman(cen.loc[[p for p, _ in ENG]])
    cnt = count(sg)
    rows += ['\\midrule', ['+/$\\approx$/$-$', '', '--'] + ['/'.join(map(str, cnt[a])) for a in RIV],
             ['Friedman mean rank', ''] + bold_best([Rj[a] for a in ALG], lambda v: f'{v:.2f}')]
    return table(f'Engineering design problems. {word.capitalize()} ({C}) and {spread} ({Dd}) of the best '
                 f'feasible cost over 30 runs, best {word} in bold. {MW}. All $p$-values and marks are adjusted with the '
                 'Holm procedure over the twelve competitors of each function', label,
                 ['Problem', ''] + ALG, rows, 'll' + 'c' * len(ALG), sideways = True)


def recover_x(name, dim, run):
    """Repeats the run of UEDO-ES (same seed) to recover the best x, the raw file only stores f."""
    prob = pr.cached_problem(name, dim)
    eff = pr.effective_params('UEDO-ES', pr.uedo_params())
    seed = pr.seed_of(name, dim, run)
    np.random.seed(seed)
    P0 = pr.initial_population(prob['lb'], prob['ub'], eff['N'], seed)
    x, fx, _ = REGISTRY['UEDO-ES'](prob['f'], prob['lb'], prob['ub'], pr.BUDGET, P0, seed, **eff)
    return np.asarray(x, float), float(fx)


def discrete(name, x):
    """Values the formulation uses for the discrete variables (problems/engineering.py)."""
    x = x.copy()
    if name == 'eng-PressureVessel':
        x[:2] = np.round(x[:2] / 0.0625) * 0.0625
    elif name == 'eng-SpeedReducer':
        x[2] = np.round(x[2])
    elif name == 'eng-DiscClutchBrake':
        x[0], x[1], x[2], x[3], x[4] = np.round(x[0]), np.round(x[1]), np.round(x[2] / 0.5) * 0.5, \
            np.round(x[3] / 10.0) * 10.0, np.round(x[4])
    return x


def table_designs(df, label):
    g = df[(df['family'] == 'eng') & (df['algorithm'] == 'UEDO-ES')]
    rows = []
    for p, name in ENG:
        h = g[g['problem'] == p]
        r = h.loc[h['f_best'].idxmin()]
        x, fx = recover_x(p, int(r['dim']), int(r['run']))
        x = discrete(p, x)
        f_ref = ENGINEERING[p][3]
        assert np.isclose(fx, r['f_best'], rtol = 1e-6), p # the repeated run gives the same cost
        gap = 100.0 * (r['f_best'] - f_ref) / abs(f_ref)
        rows.append([name, f'{f_ref:.6f}', f'{r["f_best"]:.6f}', f'{gap:.1E}',
                     ', '.join(f'{v:.6g}' for v in x)])
    return table('Engineering design problems. Best design found by UEDO-ES in the 30 runs, its cost, the best '
                 'known cost $f^*$ of the formulation (the published optimum, confirmed by SLSQP from 200 starting points on the '
                 'continuous problems) and the relative gap $100 (f - f^*) / |f^*|$ in percent. '
                 'Discrete variables are shown with the value used by the formulation', label,
                 ['Problem', 'Best known $f^*$', 'UEDO-ES $f$', 'Gap (\\%)', 'Design $x$'], rows,
                 'lrrrp{6.2cm}')


def table_p(df, year, d, label):
    """Mann-Whitney p-values. year = None for engineering."""
    g = df[df['family'] == 'eng'] if year is None else cell(df, year, d)
    pv, sg = mann_whitney(g)
    cell_p = lambda p, s: (f'\\textbf{{{p:.2E}}}' if p >= 0.05 else f'{p:.2E}') + SIG[s]
    rows = []
    if year is None:
        rows = [[name] + [cell_p(pv.loc[p, a], sg.loc[p, a]) for a in RIV] for p, name in ENG]
        title = 'Engineering design problems'
    else:
        keys = function_keys(pv.index)
        for t, i0, i1 in GROUPS[year]:
            rows.append(group(t, len(RIV) + 1))
            for i in range(i0, i1 + 1):
                p = keys[f'F{i}']
                rows.append([f'F{i} {NAMES[year][i - 1]}'] + [cell_p(pv.loc[p, a], sg.loc[p, a]) for a in RIV])
        title = f'CEC {year}, D = {d}'
    cnt = count(sg)
    rows += ['\\midrule', ['+/$\\approx$/$-$'] + ['/'.join(map(str, cnt[a])) for a in RIV]]
    return table(f'{title}. p-values of the two-sided Mann-Whitney U test (Wilcoxon rank-sum) of UEDO-ES vs each '
                 'algorithm over the 30 runs, $p \\geq 0.05$ in bold. $^{+}$ UEDO-ES significantly better, '
                 '$^{\\approx}$ no significant difference, $^{-}$ UEDO-ES significantly worse. All $p$-values and marks are '
                 'adjusted with the Holm procedure over the twelve competitors of each function', label,
                 ['Function' if year else 'Problem'] + [f'vs {a}' for a in RIV], rows, 'l' + 'r' * len(RIV), sideways = True)


def table_times(label):
    """Mean run time from results/timing.csv (experiments/timing.py, all on one machine), sorted by the CEC time."""
    df = pd.read_csv(os.path.join(pr.RESULTS, 'timing.csv'))
    current = {a: pr.params_text(a, pr.uedo_params() if a == 'UEDO-ES' else None) for a in ALG}
    df = df[df['params'] == df['algorithm'].map(current)]
    cec = df[df['family'] == 'cec'].groupby('algorithm')['time_s'].mean()
    eng = df[df['family'] == 'eng'].groupby('algorithm')['time_s'].mean()
    rows = [[a, f'{cec[a]:.2f}', f'{eng[a]:.2f}'] for a in cec.sort_values().index]
    return table('Mean wall-clock time across problems in seconds, one timed run per problem, 15\\,000 evaluations, same '
                 'machine, averaged separately over the 119 CEC pairs and the 8 engineering problems', label,
                 ['Algorithm', 'CEC (119 functions)', 'Engineering (8 problems)'], rows, 'lcc')


def table_ablation(df, label):
    """Ablation (experiments/ablation.py), the variants against UEDO-ES on the same cells and runs."""
    from experiments.ablation import ABLATION_CSV, LABELS, VARIANTS, cells
    full = df[df['algorithm'] == 'UEDO-ES'].copy()
    ab = pd.read_csv(ABLATION_CSV)
    ab['metric'] = add_metric(ab.assign(f_best = ab['f_best'].astype(float), error = ab['error'].astype(float)))['metric']
    keys = set(cells())
    full = full[[(p, d) in keys for p, d in zip(full['problem'], full['dim'])]].copy()
    full['variant'] = 'full'
    full = full[full['run'] < pr.N_RUNS]
    ab = ab[ab['run'] < pr.N_RUNS]
    cols = ['variant', 'family', 'problem', 'dim', 'run', 'metric']
    d = pd.concat([full[cols], ab[cols]])
    n = d.groupby('variant').size()
    assert (n == len(cells()) * pr.N_RUNS).all(), f'runs missing\n{n}'
    order = ['full'] + VARIANTS
    rows = []
    for fam, title in [('cec', 'CEC (119 functions)'), ('eng', 'Engineering (8 problems)')]:
        g = d[d['family'] == fam]
        M = g.groupby(['problem', 'dim', 'variant'])['metric'].mean().unstack()[order]
        Rj = M.rank(axis = 1).mean()
        rows.append(group(title, 5).split('\n', 1)[1] if not rows else group(title, 5))
        for v in order:
            if v == 'full':
                rows.append([LABELS[v], f'{Rj[v]:.2f}', '--', '--', '--'])
                continue
            _, _, _, p, s = signed_rank(M['full'], M[v], exact_below = 16)
            tally = {'+': 0, '=': 0, '-': 0}
            for _, h in g.groupby(['problem', 'dim']):
                x = h[h['variant'] == 'full']['metric'].values
                y = h[h['variant'] == v]['metric'].values
                tally[rank_sum(x, y)[1]] += 1
            rows.append([LABELS[v], f'{Rj[v]:.2f}',
                         f'{(M["full"] < M[v]).sum()}/{(M["full"] == M[v]).sum()}/{(M["full"] > M[v]).sum()}',
                         '/'.join(str(tally[k]) for k in '+=-'),
                         (f'\\textbf{{{p:.1E}}}' if p >= 0.05 else f'{p:.1E}') + SIG[s]])
    return table('Ablation of UEDO-ES on the 119 CEC functions and the 8 engineering problems, 30 runs with the same seeds, '
                 'parameters and budget as the main comparison. '
                 'Rank is the Friedman mean rank among the six versions on the mean error. Mean compares the mean error '
                 'of UEDO-ES with that of the variant (functions where UEDO-ES is lower/equal/higher). Mann-Whitney counts '
                 'the functions where UEDO-ES is significantly better/not different/significantly worse than the variant, '
                 'and Wilcoxon is the signed-rank test across functions on the mean error, exact when fewer than 16 differences are non-zero, $p \\geq 0.05$ in bold',
                 label, ['Version', 'Rank', 'Mean', 'Mann-Whitney', 'Wilcoxon $p$'], rows, 'lcccc')


def hand_set_summary():
    """Numbers of the hand-set run (experiments/hand_set.py) quoted in the discussion."""
    from experiments.hand_set import PARAMS
    raw = add_metric(pr.read_runs())
    raw = raw[raw['n_evals'].map(pr.full_budget)]
    hand = raw[(raw['algorithm'] == 'UEDO-ES') & (raw['params'] == pr.params_text('UEDO-ES', PARAMS))].copy()
    assert len(hand) == 127 * pr.N_RUNS, 'hand-set runs missing'
    hand['algorithm'] = 'UEDO-ES hand-set'
    df = data()
    cec = lambda g: g[g['family'] == 'cec'].groupby(['problem', 'dim', 'algorithm'])['metric'].mean().unstack()
    M = cec(pd.concat([df[df['algorithm'] != 'UEDO-ES'], hand]))[['UEDO-ES hand-set'] + RIV]
    Rj, _, _ = friedman(M)
    test = signed_rank_row(M, 'UEDO-ES hand-set')
    raw = {a: signed_rank(M['UEDO-ES hand-set'], M[a]) for a in RIV}
    both = cec(pd.concat([df[df['algorithm'] == 'UEDO-ES'], hand]))
    _, _, _, p_tuned, s_tuned = signed_rank(both['UEDO-ES'], both['UEDO-ES hand-set'])
    lines = ['Hand-set UEDO-ES (normalize = False) in place of the tuned one, 119 CEC pairs',
             '  Friedman mean rank: ' + ', '.join(f'{a} {v:.2f}' for a, v in Rj.sort_values().items()),
             '  signed-rank, hand-set vs: ' + ', '.join(f'{a} p={raw[a][3]:.2g}{raw[a][4]}' for a in RIV),
             '  same with Holm over the 12: ' + ', '.join(f'{a} p={p:.2g}{s}' for a, (p, s) in test.items()),
             f'  tuned vs hand-set signed-rank p={p_tuned:.2g} ({s_tuned} for the tuned version)']
    return '\n'.join(lines)


def pv_summary():
    """Table and reference of the PV case (experiments/pv_allocation.py)."""
    from experiments.pv_allocation import table as pv_table
    import io, contextlib
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        pv_table()
    return 'Photovoltaic allocation, 69-bus network\n' + out.getvalue()


def tuning_summary():
    path = os.path.join(pr.RESULTS, 'tuning', 'study.json')
    if not os.path.exists(path):
        return 'Tuning, run python -m experiments.tuning analyze first'
    s = json.load(open(path))
    return (f"Tuning, best trial {s['trial']}, value {s['value']}, CEC TRAIN rank {s['rank_cec_train']}, "
            f"engineering TRAIN rank {s['rank_eng_train']}\n  parameters {s['best']}\n  fANOVA {s['fanova_importance']}")


# ---------------------------------------------------------------- figures

def axes_style(ax):
    ax.grid(color = '#e3e5e8', linewidth = 0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def box(ax, values, log):
    b = ax.boxplot(values, widths = 0.6, patch_artist = True, showfliers = False,
                   medianprops = {'color': INK, 'linewidth': 1.2},
                   whiskerprops = {'color': GREY, 'linewidth': 0.8}, capprops = {'color': GREY, 'linewidth': 0.8})
    for i, p in enumerate(b['boxes']):
        p.set_facecolor(UEDO if i == 0 else OTHER)
        p.set_edgecolor(INK if i == 0 else GREY)
        p.set_linewidth(0.7)
    y = np.concatenate([w.get_ydata() for w in b['whiskers']]) # drawn range without outliers
    if log and y.min() > 0 and y.max() / y.min() > 100: # log only if it spans more than two decades
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(numticks = 5))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.ticklabel_format(axis = 'y', style = 'sci', scilimits = (-3, 4), useOffset = False)
    ax.set_xticks(range(1, len(ALG) + 1), ALG, rotation = 90)
    axes_style(ax)


def box_figure(panels, file, log, nc = 4):
    nr = int(np.ceil(len(panels) / nc))
    fig, axs = plt.subplots(nr, nc, figsize = (7.3, 2.6 * nr), squeeze = False)
    for ax, (title, values) in zip(axs.flat, panels):
        box(ax, values, log)
        ax.set_title(title)
    for ax in list(axs.flat)[len(panels):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, file))
    plt.close(fig)


def boxplots(df):
    """One figure per suite, dimension and function type, plus engineering. Returns the LaTeX."""
    tex = []
    for year, dims in DIMS.items():
        for d in dims:
            g = cell(df, year, d)
            keys = function_keys(g['problem'].unique())
            for k, (title, i0, i1) in enumerate(GROUPS[year]):
                panels = []
                for i in range(i0, i1 + 1):
                    h = g[g['problem'] == keys[f'F{i}']]
                    panels.append((textwrap.fill(f'F{i} {NAMES[year][i - 1]}', 26),
                                   [np.maximum(h[h['algorithm'] == a]['metric'].values, FLOOR) for a in ALG]))
                file = f'box_{year}_d{d}_{k}.pdf'
                box_figure(panels, file, True)
                tex.append(figure(file, f'CEC {year}, D = {d}, {title.lower()}. Error over 30 runs, outliers not '
                                        'shown, log scale when the panel spans more than two decades, errors below '
                                        '1e-8 drawn at 1e-8', f'fig:box_{year}_{d}_{k}'))
    g = df[df['family'] == 'eng']
    box_figure([(name, [g[(g['problem'] == p) & (g['algorithm'] == a)]['metric'].values for a in ALG])
                for p, name in ENG], 'box_eng.pdf', False)
    tex.append(figure('box_eng.pdf', 'Engineering design problems. Best feasible cost over 30 runs, outliers not shown',
                      'fig:box_ing'))
    return tex


def run_curve(t):
    """One run of the comparison (same seed) storing the best error on a grid of evaluations."""
    alg, name, dim, run, grid = t
    prob = pr.cached_problem(name, dim)
    eff = pr.effective_params(alg, pr.uedo_params() if alg == 'UEDO-ES' else {})
    seed = pr.seed_of(name, dim, run)
    np.random.seed(seed)
    P0 = pr.initial_population(prob['lb'], prob['ub'], eff['N'], seed)
    _, fb, curve = REGISTRY[alg](prob['f'], prob['lb'], prob['ub'], pr.BUDGET, P0, seed, **eff)
    c = np.array(curve, float)
    idx = np.searchsorted(c[:, 0], grid, side = 'right') - 1 # step, best value known at that evaluation
    y = np.where(idx >= 0, c[np.maximum(idx, 0), 1], np.nan)
    return (alg, name, dim, run), (y - prob['f_opt'], float(fb) - prob['f_opt'])


def curves(extra = ()):
    """Curves stored in curves.pkl. Only the missing ones are run."""
    path = os.path.join(FOLDER, 'curves.pkl')
    D = {'grid': np.unique(np.geomspace(1, pr.BUDGET, 300).astype(int)), 'cells': CURVE_CELLS, 'curves': {}}
    if os.path.exists(path):
        with open(path, 'rb') as fh:
            D = pickle.load(fh)
    current = pr.params_text('UEDO-ES', pr.uedo_params()) + open(os.path.join(pr.ROOT, 'algorithms', 'uedo_es.py')).read()
    if D.get('uedo_es') != current: # UEDO-ES changed (parameters or code), its curves are redone
        D['curves'] = {k: v for k, v in D['curves'].items() if k[0] != 'UEDO-ES'}
        D['uedo_es'] = current
    tasks = [(a, n, d, s, D['grid']) for n, d in list(CURVE_CELLS) + [c for c in extra if c not in CURVE_CELLS]
             for a in ['UEDO-ES'] + CLOSEST
             for s in range(pr.N_RUNS) if (a, n, d, s) not in D['curves']]
    if tasks:
        print(f'convergence curves, {len(tasks)} runs missing', flush = True)
        with ProcessPoolExecutor(pr.PROCESSES) as pool:
            D['curves'].update(dict(pool.map(run_curve, tasks, chunksize = 4)))
        with open(path, 'wb') as fh:
            pickle.dump(D, fh)
    return D


def check_curves(df, D):
    """Each stored curve must end at the f_best of its run in runs.csv."""
    same = []
    for (a, n, d, s), (y, e) in D['curves'].items():
        ref = df[(df['algorithm'] == a) & (df['problem'] == n) & (df['dim'] == d) & (df['run'] == s)]['error'].iloc[0]
        same.append(np.isclose(abs(e), ref, rtol = 1e-6, atol = 1e-10))
    print(f'curves identical to runs.csv: {sum(same)} of {len(same)}')


def convergence_panel(ax, x, C, n, d, title):
    """Median over the 30 runs of UEDO-ES and CLOSEST in one cell, from ZOOM_FROM of the budget."""
    start = x >= ZOOM_FROM * pr.BUDGET
    medians = []
    for a in ['UEDO-ES'] + CLOSEST:
        Y = np.array([np.maximum(C[(a, n, d, s)][0], FLOOR) for s in range(pr.N_RUNS)])
        c, ls, lw = STYLE[a]
        med = np.median(Y[:, start], axis = 0)
        ax.plot(x[start], med, color = c, linestyle = ls, linewidth = lw, label = a, zorder = 3 if a == 'UEDO-ES' else 2)
        medians.append(med)
    lo, hi = min(m.min() for m in medians), max(m.max() for m in medians)
    ax.set_xlim(ZOOM_FROM * pr.BUDGET, pr.BUDGET)
    if hi / max(lo, FLOOR) > 100: # log if the medians span more than 2 decades
        ax.set_yscale('log')
        ax.set_ylim(lo / 2, hi * 2)
    else:
        pad = 0.08 * (hi - lo) if hi > lo else 0.05 * max(abs(hi), 1e-12)
        ax.set_ylim(lo - pad, hi + pad)
        ax.ticklabel_format(axis = 'y', style = 'sci', scilimits = (-3, 4))
    ax.ticklabel_format(axis = 'x', style = 'sci', scilimits = (-3, 4))
    ax.set_title(title)
    axes_style(ax)


def figure_types(df):
    """Convergence by function type, best, median and worst case of UEDO-ES (cells_by_type)."""
    sel = cells_by_type(df)
    D = curves([c for t, _ in TYPES for c in sel[t]])
    check_curves(df, D)
    x, C = D['grid'], D['curves']
    fig, axs = plt.subplots(len(TYPES), len(CASES), figsize = (7.3, 9.6))
    for i, (t, type_name) in enumerate(TYPES):
        for j, (case, (n, d)) in enumerate(zip(CASES, sel[t])):
            year, k = 2000 + int(n[:2]), int(n.split('-')[1][1:])
            title = textwrap.fill(f'{type_name}, {case}', 30) + '\n' + textwrap.fill(f'CEC {year} F{k}, D = {d}', 30)
            ax = axs[i, j]
            convergence_panel(ax, x, C, n, d, title)
            if i == len(TYPES) - 1:
                ax.set_xlabel('function evaluations')
            if j == 0:
                ax.set_ylabel('median error')
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc = 'lower center', ncol = 4, frameon = False, fontsize = 9)
    fig.tight_layout(rect = (0, 0.05, 1, 1))
    file = 'convergence_by_type.pdf'
    fig.savefig(os.path.join(FIG, file))
    plt.close(fig)
    return figure(file, 'Convergence of UEDO-ES, ' + ', '.join(CLOSEST[:-1]) + f' and {CLOSEST[-1]} by function '
                  'type. In each type the three panels are the CEC function and dimension pair where the ratio between '
                  'the median final error of UEDO-ES and the lowest median final error of the four SHADE variants is '
                  'smallest (best case of UEDO-ES), median (median case) and largest (worst case). Median over the 30 '
                  'runs of the error of the best solution vs function evaluations, from '
                  f'{int(ZOOM_FROM * pr.BUDGET)} evaluations on (logarithmic scale when the medians span more than '
                  'two orders of magnitude). With an even number of pairs the median case is the lower of the two middle pairs. '
                  'NL-SHADE-LBC enters the ratio but is not drawn', 'fig:conv_tipos')


def run_2d(name):
    """One run of UEDO-ES in 2D storing every evaluated point."""
    prob = build(name, 2)
    eff = pr.effective_params('UEDO-ES', pr.uedo_params())
    seed = pr.seed_of(name, 2, 0)
    np.random.seed(seed)
    P0 = pr.initial_population(prob['lb'], prob['ub'], eff['N'], seed)
    points = []

    def f(x):
        points.append(np.array(x, float))
        return prob['f'](x)
    REGISTRY['UEDO-ES'](f, prob['lb'], prob['ub'], BUDGET_2D, P0, seed, **eff)
    P = np.array(points)
    fx = np.array([prob['f'](p) for p in P]) - prob['f_opt']
    ib = np.array([int(np.argmin(fx[:i + 1])) for i in range(len(fx))]) # index of the best up to each evaluation
    return prob, P, np.minimum.accumulate(fx), P[ib]


def figures_2d():
    tex = []
    for name, k in HISTORY:
        prob, P, best_f, best = run_2d(name)
        lb, ub = prob['lb'], prob['ub']
        X, Y = np.meshgrid(np.linspace(lb[0], ub[0], 200), np.linspace(lb[1], ub[1], 200))
        Z = np.array([[prob['f'](np.array([a, b])) for a, b in zip(fa, fb)] for fa, fb in zip(X, Y)]) - prob['f_opt']
        Z = np.maximum(Z, FLOOR)
        levels = np.geomspace(max(Z.min(), 1e-3), Z.max(), 18)
        fig = plt.figure(figsize = (7.3, 6.2))
        ax = fig.add_subplot(2, 2, 1, projection = '3d')
        ax.plot_surface(X, Y, np.log10(Z), cmap = 'Greys', linewidth = 0, rstride = 2, cstride = 2)
        ax.set_title('Function landscape'); ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$'); ax.set_zlabel('$\\log_{10}$ error')
        ax.view_init(elev = 35, azim = -60)
        ax = fig.add_subplot(2, 2, 2)
        ax.contourf(X, Y, Z, levels = levels, norm = LogNorm(), cmap = 'Greys', alpha = 0.3, extend = 'both')
        ax.contour(X, Y, Z, levels = levels, norm = LogNorm(), colors = '#8a9099', linewidths = 0.35)
        sc = ax.scatter(P[:, 0], P[:, 1], c = np.arange(1, len(P) + 1), cmap = 'Blues', s = 4, linewidths = 0,
                        vmin = -0.3 * len(P), vmax = len(P))
        ax.plot(best[:, 0], best[:, 1], color = INK, linewidth = 1)
        ax.plot(*prob['x_opt'][:2], marker = '*', color = '#c0392b', markersize = 12, markeredgecolor = 'white',
                markeredgewidth = 0.7)
        ax.set_xlim(lb[0], ub[0]); ax.set_ylim(lb[1], ub[1]); ax.set_aspect('equal')
        ax.set_title('Search history'); ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
        cb = fig.colorbar(sc, ax = ax, fraction = 0.046, pad = 0.03)
        cb.set_label('evaluation'); cb.ax.set_ylim(1, len(P))
        ev = np.arange(1, len(best) + 1)
        ax = fig.add_subplot(2, 2, 3)
        ax.plot(ev, best[:, 0], color = UEDO, linewidth = 1.4, label = '$x_1$ of the best solution')
        ax.axhline(prob['x_opt'][0], color = '#c0392b', linewidth = 1, linestyle = '--', label = '$x_1^*$')
        ax.set_title('Trajectory in the first dimension'); ax.set_xlabel('evaluations')
        ax.set_ylabel('$x_1$'); ax.legend(frameon = False, fontsize = 8)
        axes_style(ax)
        ax = fig.add_subplot(2, 2, 4)
        ax.plot(ev, best_f, color = UEDO, linewidth = 1.6)
        ax.ticklabel_format(axis = 'both', style = 'sci', scilimits = (-3, 4))
        ax.set_title('Convergence'); ax.set_xlabel('evaluations'); ax.set_ylabel('error of the best solution')
        axes_style(ax)
        fig.suptitle(f'CEC 2005 F{k} {NAMES[2005][k - 1]}, D = 2', fontsize = 11, fontweight = 'bold')
        fig.tight_layout(rect = (0, 0, 1, 0.97), h_pad = 2.5, w_pad = 2.5)
        file = f'history_2d_F{k}.pdf'
        fig.savefig(os.path.join(FIG, file))
        plt.close(fig)
        tex.append(figure(file, f'UEDO-ES on CEC 2005 F{k} in 2 dimensions, one run, {BUDGET_2D} evaluations, '
                                f'parameters tuned for {pr.BUDGET} evaluations. Landscape of $\\log_{{10}}$ of the '
                                'error. Search history with every evaluated solution, darker is later, black line is '
                                'the path of the best solution and the red star the global optimum. Trajectory of '
                                '$x_1$ of the best solution. Convergence of the error of the best solution',
                          f'fig:hist_F{k}'))
    return tex


# ---------------------------------------------------------------- output

def write_piece(tex):
    """Writes one table or figure to pieces/<label>.tex, the label with ':' replaced by '_'."""
    label = tex.split('\\label{')[1].split('}')[0]
    with open(os.path.join(PIECES, label.replace(':', '_') + '.tex'), 'w', encoding = 'utf-8') as fh:
        fh.write('% generated by analysis/report.py, do not edit by hand\n' + tex)


def main():
    os.makedirs(FIG, exist_ok = True)
    os.makedirs(PIECES, exist_ok = True)
    for name in ['tuning_history.pdf', 'tuning_params.pdf']: # figures of the tuning (experiments.tuning analyze)
        src = os.path.join(pr.RESULTS, 'tuning', name)
        if os.path.exists(src):
            with open(src, 'rb') as a, open(os.path.join(FIG, name), 'wb') as b:
                b.write(a.read())
    plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 8.5, 'axes.edgecolor': '#9aa0a8',
                         'axes.linewidth': 0.6, 'xtick.color': INK, 'ytick.color': INK})
    df = data()
    assert len(df) == len(ALG) * pr.N_RUNS * 127, 'runs missing in runs.csv'

    # paper
    paper = [table_friedman(df, 'mean', 'tab:friedman')]
    paper += [table_ranks(df, a, d, f'tab:rangos{a}') for a, d in MAIN_DIM.items()]
    paper += [table_types(df, 'tab:tipos'), table_mw_count(df, 'tab:mw'), table_signed_rank(df, 'mean', 'tab:wilcoxon')]
    for year, d in MAIN_DIM.items():
        paper += [table_cec(df, year, d, 'mean', f'tab:cec{year}'), table_p(df, year, d, f'tab:p_cec{year}')]
    plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 8.5})
    paper += [table_convergence(df, 'tab:convergencia'), figure_types(df)]
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10})
    hist = figures_2d()
    plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 8.5})
    boxes = boxplots(df)
    paper += hist[:2] + [table_eng(df, 'mean', 'tab:ing'), table_p(df, None, None, 'tab:p_ing'),
                         table_designs(df, 'tab:disenos'), boxes[-1], table_ablation(df, 'tab:ablacion'),
                         table_times('tab:tiempos')]
    for tex in paper:
        write_piece(tex)

    # supplementary
    sup = ['\\section*{Supplementary material}', '\\subsection*{Friedman test on the median error}',
           table_friedman(df, 'median', 'tab:s_friedman'), table_signed_rank(df, 'median', 'tab:s_wilcoxon'),
           '\\subsection*{Ranks on each function}', table_positions(df, 'tab:s_positions')]
    sup += [table_ranks(df, a, d, f'tab:s_rangos_{a}_{d}') for a, ds in DIMS.items() for d in ds if d != MAIN_DIM[a]]
    sup += ['\\clearpage', '\\subsection*{Functions seen and not seen during tuning}', table_split(df, 'tab:s_particion'),
            '\\clearpage', '\\subsection*{Mean and standard deviation, other dimensions}']
    for year, dims in DIMS.items():
        sup += [x for d in dims if d != MAIN_DIM[year] for x in (table_cec(df, year, d, 'mean', f'tab:s_ave_{year}_{d}'), '\\clearpage')]
    sup.append('\\subsection*{Median and interquartile range}')
    for year, dims in DIMS.items():
        sup += [x for d in dims for x in (table_cec(df, year, d, 'median', f'tab:s_med_{year}_{d}'), '\\clearpage')]
    sup += [table_eng(df, 'median', 'tab:s_med_ing'), '\\clearpage', '\\subsection*{Mann-Whitney U p-values, other dimensions}']
    for year, dims in DIMS.items():
        sup += [x for d in dims if d != MAIN_DIM[year] for x in (table_p(df, year, d, f'tab:s_p_{year}_{d}'), '\\clearpage')]
    sup += ['\\subsection*{Boxplots}'] + boxes[:-1] + ['\\clearpage', '\\subsection*{Search history}'] + hist[2:]
    with open(os.path.join(FOLDER, 'supplementary.tex'), 'w', encoding = 'utf-8') as fh:
        fh.write(PREAMBLE + '\\renewcommand{\\thetable}{S\\arabic{table}}\n\\renewcommand{\\thefigure}{S\\arabic{figure}}\n'
                 '\\begin{document}\n' + '\n'.join(sup) + '\n\\end{document}\n')

    text = '\n\n'.join([tuning_summary(), hand_set_summary(), pv_summary()])
    with open(os.path.join(FOLDER, 'summary.txt'), 'w', encoding = 'utf-8') as fh:
        fh.write(text + '\n')
    print(text)
    print('done in', FOLDER)


if __name__ == '__main__':
    main()
