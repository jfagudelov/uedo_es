# Validation

Checks behind the statements of the paper about the benchmark code and the ports. None of them
is needed to reproduce the results, they show that the code implements what it claims.

| Folder | Paper | Needs | Result |
|---|---|---|---|
| `cec_official/` | Section 4.1, port checked on 23 919 points | gcc, g++ | `cec_validation.csv`, max relative error 1.6e-10 |
| `authors_code/` | Section 4.3, ports run next to the authors' code | Octave (GWO, GBO, RUN, NRBO) | `ports_vs_authors.csv` |
| `engineering_rw/` | Section 4.2 and Table 24, official CEC 2020 RW code and SLSQP optima | Octave for part 2 | `check_output.txt` |

Run from the root of the repository.

## CEC functions against the official code

```
python -m validation.cec_official.validate
```

Compiles the official CEC 2005, 2020 and 2022 code (`code/`, from P. N. Suganthan's repositories
`CEC2005`, `2020-Bound-Constrained-Opt-Benchmark` and `2022-SO-BO`) with the small programs of
`harness/`, which read points and print $f(x)$. The CEC 2005 noise is set to zero on both sides.
Each of the 119 cells is evaluated at $x^\ast$, 100 random points and 100 points near the optimum,
23 919 points in total. Largest relative difference 1.6e-10 (rounding, the CEC 2005 code uses
long double).

## Ports against the authors' code

```
python -m validation.authors_code.compare            all (Octave needed for 4 of them)
python -m validation.authors_code.compare MVO PSO    Python only
```

`third_party/` holds the code published by the authors: the `.m` files of GWO, GBO, RUN and NRBO,
MVO and PSO of EvoloPy (Apache 2.0, `LICENSE_EvoloPy.txt`), and the C++ and MATLAB code of jSO,
jSOa and NL-SHADE-LBC used to port the SHADE variants. Sphere, Rosenbrock, Rastrigin and Ackley,
$D = 30$, 500 iterations. The generators differ, so the test is on the distribution (medians and
Mann-Whitney). In `ports_vs_authors.csv` GWO, GBO, RUN and NRBO used 10 or 15 runs per side (Octave
is slow), MVO and PSO 15.

Every port matches except PSO, whose only code difference is the velocity limit, 0.1 of the range
here and an absolute $V_{\max} = 6$ in EvoloPy. With $V_{\max} = 6$ (rows `PSO-Vmax6`) the
difference disappears on F1, F9 and F10. On F5 the box is $[-30, 30]$, so both limits are already 6,
and its $p = 0.04$ with 15 runs became $p = 0.30$ with 40 runs per side. ABC and GA were written
from their papers and have no reference code here.

## Engineering problems

```
python -m validation.engineering_rw.check
```

Part 1 checks $f(x^\ast) = f^\ast$ with $x^\ast$ feasible and runs SLSQP from 200 starts on the
continuous problems. Part 2 compares with the official code of the CEC 2020 real-world constrained
suite (`cec20_func.m`, `Cal_par.m`) under Octave, on 2000 random points per problem. Recorded
result of part 2:

| Problem | Official | Result |
|---|---|---|
| Spring | RC17, same formulation | f 2.6e-16, g 1.3e-14 (max relative error) |
| Pressure vessel | RC18, same formulation | f 0, g 7.6e-15 |
| Three-bar truss | RC20, same formulation | f 0, g 0 |
| Speed reducer | RC15, variant with 7.477 and 16.91e6 | f minus 0.0007 $(x_6^3 + x_7^3)$ 1.8e-12, 10 of 11 rescaled g 5.6e-16 |
| Welded beam | RC19, variant with 5 constraints | f 0 |
| Disc clutch brake | RC21, variant in units of g4 to g8 | f 0, g1 to g3 0 |
