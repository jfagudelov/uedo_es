"""
The 13 algorithms of the paper. REGISTRY maps the label used in the tables to the function.
Every function has the signature f(objective, lb, ub, max_evals, P0, seed, **params) and
returns (x_best, f_best, curve). The competitors run with the defaults of their file, which
are the values of their papers.
"""

from algorithms.uedo_es import uedo_es
from algorithms.mvo import mvo
from algorithms.gbo import gbo
from algorithms.nrbo import nrbo
from algorithms.run import run
from algorithms.gwo import gwo
from algorithms.pso import pso
from algorithms.abc_colony import abc
from algorithms.ga import ga
from algorithms.lshade import lshade
from algorithms.jso import jso
from algorithms.jsoa import jsoa
from algorithms.nl_shade_lbc import nl_shade_lbc

REGISTRY = {'UEDO-ES': uedo_es, 'MVO': mvo, 'GBO': gbo, 'NRBO': nrbo, 'RUN': run,
            'GWO': gwo, 'PSO': pso, 'ABC': abc, 'GA': ga,
            'L-SHADE': lshade, 'jSO': jso, 'jSOa': jsoa, 'NL-SHADE-LBC': nl_shade_lbc}
CLASSICAL = ['MVO', 'GBO', 'NRBO', 'RUN', 'GWO', 'PSO', 'ABC', 'GA'] # also the tuning panel
SHADE = ['L-SHADE', 'jSO', 'jSOa', 'NL-SHADE-LBC']
COMPETITORS = CLASSICAL + SHADE
