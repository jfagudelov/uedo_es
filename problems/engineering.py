"""
Eight constrained engineering design problems (section Engineering design problems and the appendix).

Constraints are handled with Deb's feasibility rules in scalar form
  F(x) = f(x) if v(x) = 0, 1e10 + v(x) if v(x) > 0,  v(x) = sum max(0, g_i) / norm_i
Comparing two points by F is exactly Deb's rule. Feasible <=> F < 1e10.
"""

import numpy as np

DEB_OFFSET = 1e10


def pressure_vessel(x):
    """Sandgren (1990), Coello (2000). Discrete thicknesses, multiples of 0.0625."""
    ts = np.round(x[0] / 0.0625) * 0.0625
    th = np.round(x[1] / 0.0625) * 0.0625
    r, l = x[2], x[3]
    f = 0.6224 * ts * r * l + 1.7781 * th * r ** 2 + 3.1661 * ts ** 2 * l + 19.84 * ts ** 2 * r
    g = [-ts + 0.0193 * r, -th + 0.00954 * r,
         -np.pi * r ** 2 * l - (4.0 / 3.0) * np.pi * r ** 3 + 1296000.0, l - 240.0]
    return f, np.array(g)


def welded_beam(x):
    """
    Ragsdell and Phillips (1976), 7-constraint form of Coello (2000). Cantilever deflection
    delta = 4 P L^3 / (E t^3 b) (P L^3 / 3 E I with I = b t^3 / 12).
    """
    h, l, t, b = x
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    f = 1.10471 * h ** 2 * l + 0.04811 * t * b * (14.0 + l)
    tau_p = P / (np.sqrt(2.0) * h * l)
    M = P * (L + l / 2.0)
    R = np.sqrt(l ** 2 / 4.0 + ((h + t) / 2.0) ** 2)
    J = 2.0 * (np.sqrt(2.0) * h * l * (l ** 2 / 12.0 + ((h + t) / 2.0) ** 2))
    tau_pp = M * R / J
    tau = np.sqrt(tau_p ** 2 + 2.0 * tau_p * tau_pp * (l / (2.0 * R)) + tau_pp ** 2)
    sigma = 6.0 * P * L / (b * t ** 2)
    delta = 4.0 * P * L ** 3 / (E * t ** 3 * b)
    p_c = (4.013 * E * np.sqrt(t ** 2 * b ** 6 / 36.0) / L ** 2
           * (1.0 - (t / (2.0 * L)) * np.sqrt(E / (4.0 * G))))
    g = [tau - 13600.0, sigma - 30000.0, h - b,
         0.10471 * h ** 2 + 0.04811 * t * b * (14.0 + l) - 5.0, 0.125 - h,
         delta - 0.25, P - p_c]
    return f, np.array(g)


def spring(x):
    """Tension/compression spring. Belegundu (1982), Arora (1989), Coello (2000)."""
    dw, dm, n = x
    f = (n + 2.0) * dm * dw ** 2
    g = [1.0 - dm ** 3 * n / (71785.0 * dw ** 4),
         (4.0 * dm ** 2 - dw * dm) / (12566.0 * (dm * dw ** 3 - dw ** 4))
         + 1.0 / (5108.0 * dw ** 2) - 1.0,
         1.0 - 140.45 * dw / (dm ** 2 * n), (dw + dm) / 1.5 - 1.0]
    return f, np.array(g)


def three_bar_truss(x):
    """Nowacki (1980), Ray and Saini (2001). l = 100, P = sigma = 2."""
    x1, x2 = x
    sqrt2 = np.sqrt(2.0)
    f = (2.0 * sqrt2 * x1 + x2) * 100.0
    den = sqrt2 * x1 ** 2 + 2.0 * x1 * x2
    den = den if abs(den) > 1e-300 else 1e-300
    g = [(sqrt2 * x1 + x2) / den * 2.0 - 2.0, x2 / den * 2.0 - 2.0,
         1.0 / (sqrt2 * x2 + x1) * 2.0 - 2.0]
    return f, np.array(g)


def speed_reducer(x):
    """Golinski (1970), Mezura-Montes and Coello (2005). x3 integer (pinion teeth)."""
    x1, x2, x3, x4, x5, x6, x7 = x[0], x[1], np.round(x[2]), x[3], x[4], x[5], x[6]
    f = (0.7854 * x1 * x2 ** 2 * (3.3333 * x3 ** 2 + 14.9334 * x3 - 43.0934)
         - 1.508 * x1 * (x6 ** 2 + x7 ** 2) + 7.4777 * (x6 ** 3 + x7 ** 3)
         + 0.7854 * (x4 * x6 ** 2 + x5 * x7 ** 2))
    g = [27.0 / (x1 * x2 ** 2 * x3) - 1.0, 397.5 / (x1 * x2 ** 2 * x3 ** 2) - 1.0,
         1.93 * x4 ** 3 / (x2 * x3 * x6 ** 4) - 1.0, 1.93 * x5 ** 3 / (x2 * x3 * x7 ** 4) - 1.0,
         np.sqrt((745.0 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110.0 * x6 ** 3) - 1.0,
         np.sqrt((745.0 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85.0 * x7 ** 3) - 1.0,
         x2 * x3 / 40.0 - 1.0, 5.0 * x2 / x1 - 1.0, x1 / (12.0 * x2) - 1.0,
         (1.5 * x6 + 1.9) / x4 - 1.0, (1.1 * x7 + 1.9) / x5 - 1.0]
    return f, np.array(g)


def cantilever_beam(x):
    """
    Fleury and Braibant (1986), Chickermane and Gea (1996). Coefficients 0.0624 and 37, not
    0.6224 and 27 (typos of the MVO appendix). With 37 the analytic optimum 1.3399564 matches
    the x* reported by MMA, GCA, CS, SOS and MVO.
    """
    f = 0.0624 * float(np.sum(x))
    g = [61.0 / x[0] ** 3 + 37.0 / x[1] ** 3 + 19.0 / x[2] ** 3 + 7.0 / x[3] ** 3
         + 1.0 / x[4] ** 3 - 1.0]
    return f, np.array(g)


def i_beam(x):
    """
    Gold and Krishnamurty (1997), Gandomi, Yang and Alavi (2013). Vertical deflection of the
    I-beam, P = 600 kN, Q = 50 kN, L = 200 cm, E = 2e4 kN/cm2, allowable stress 6 kN/cm2.
    Stress = M_y (h/2) / I_y + M_z (b/2) / I_z with 12 I_y = tw (h - 2tf)^3 + 2 b tf (4 tf^2
    + 3 h (h - 2tf)) (the same inertia of the objective) and 12 I_z = (h - 2tf) tw^3 + 2 tf b^3.
    Many reproductions write tw instead of tf in those two terms.
    """
    b, h, tw, tf = x
    inertia = (tw * (h - 2.0 * tf) ** 3 / 12.0 + b * tf ** 3 / 6.0
               + 2.0 * b * tf * ((h - tf) / 2.0) ** 2)
    f = 5000.0 / inertia
    g = [2.0 * b * tf + tw * (h - 2.0 * tf) - 300.0,
         18e4 * h / (tw * (h - 2.0 * tf) ** 3
                     + 2.0 * b * tf * (4.0 * tf ** 2 + 3.0 * h * (h - 2.0 * tf)))
         + 15e3 * b / ((h - 2.0 * tf) * tw ** 3 + 2.0 * tf * b ** 3) - 6.0]
    return f, np.array(g)


def disc_clutch_brake(x):
    """
    Multiple disc clutch brake. Osyczka (2002), Deb and Srinivasan (2006). Discrete
    variables. Mh and vsr are converted from N mm and mm/s to N m and m/s (factor 1e-3)
    before comparing them with Ms = 40 and Vsr = 10.
    """
    ri, ro = np.round(x[0]), np.round(x[1])
    t = np.round(x[2] / 0.5) * 0.5
    force = np.round(x[3] / 10.0) * 10.0
    z = np.round(x[4])
    area = ro ** 2 - ri ** 2
    area = area if abs(area) > 1e-12 else 1e-12
    f = np.pi * area * t * (z + 1.0) * 7.8e-6
    m_h = 2.0 / 3.0 * 0.6 * force * z * (ro ** 3 - ri ** 3) / area * 1e-3
    p_rz = force / (np.pi * area)
    v_sr = 2.0 * np.pi * 250.0 * (ro ** 3 - ri ** 3) / (90.0 * area) * 1e-3
    time = 55.0 * np.pi * 250.0 / (30.0 * (m_h + 3.0))
    g = [20.0 - (ro - ri), (z + 1.0) * (t + 0.5) - 30.0, p_rz - 1.0, p_rz * v_sr - 10.0,
         v_sr - 10.0, time - 15.0, 1.5 * 40.0 - m_h, -time]
    return f, np.array(g)


# name: (evaluate, lb, ub, f_opt, x_opt, constraint norms, label in the tables)
ENGINEERING = {
    'eng-PressureVessel': (pressure_vessel, [0.0625, 0.0625, 10.0, 10.0],
                           [6.1875, 6.1875, 200.0, 200.0], 6059.714335048436,
                           [0.8125, 0.4375, 42.098446, 176.636596], [1.0, 1.0, 1296000.0, 240.0],
                           'Pressure vessel'),
    'eng-WeldedBeam': (welded_beam, [0.1] * 4, [2.0, 10.0, 10.0, 2.0], 1.7248523086,
                       [0.2057296398, 3.4704886656, 9.0366239104, 0.2057296398],
                       [13600.0, 30000.0, 1.0, 5.0, 0.125, 0.25, 6000.0], 'Welded beam'),
    'eng-Spring': (spring, [0.05, 0.25, 2.0], [2.0, 1.3, 15.0], 0.0126652328,
                   [0.0516890594, 0.3567176984, 11.2889681798], [1.0] * 4,
                   'Tension/compression spring'),
    'eng-ThreeBarTruss': (three_bar_truss, [1e-8, 1e-8], [1.0, 1.0], 263.8958433765,
                          [0.788675134594813, 0.408248290463863], [2.0, 2.0, 2.0], 'Three-bar truss'),
    'eng-SpeedReducer': (speed_reducer, [2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0],
                         [3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5], 2994.4710664,
                         [3.5, 0.7, 17.0, 7.3, 7.7153199108, 3.3502146661, 5.2866544645], [1.0] * 11,
                         'Speed reducer'),
    'eng-CantileverBeam': (cantilever_beam, [0.01] * 5, [100.0] * 5, 1.3399563606,
                           [6.01601589, 5.30917386, 4.49432957, 3.50147497, 2.15266533], [1.0],
                           'Cantilever beam'),
    'eng-IBeam': (i_beam, [10.0, 10.0, 0.9, 0.9], [50.0, 80.0, 5.0, 5.0], 0.0130741189052,
                  [50.0, 80.0, 0.9, 2.32179226], [300.0, 6.0], 'I-beam'),
    'eng-DiscClutchBrake': (disc_clutch_brake, [60.0, 90.0, 1.0, 600.0, 2.0],
                            [80.0, 110.0, 3.0, 1000.0, 9.0], 0.235242458,
                            [70.0, 90.0, 1.0, 970.0, 2.0],
                            [20.0, 30.0, 1.0, 10.0, 10.0, 15.0, 60.0, 15.0],
                            'Multiple disc clutch brake'),
}
LABELS = {name: v[6] for name, v in ENGINEERING.items()}


def deb_objective(evaluate, norms, x):
    """Deb's rules in scalar form."""
    f, g = evaluate(np.asarray(x, float))
    v = float(np.sum(np.maximum(0.0, g) / norms))
    return float(f) if v == 0.0 else DEB_OFFSET + v


def build(name):
    evaluate, lb, ub, f_opt, x_opt, norms, _ = ENGINEERING[name]
    norms = np.asarray(norms, float)
    return {'f': lambda x: deb_objective(evaluate, norms, x),
            'lb': np.asarray(lb, float), 'ub': np.asarray(ub, float), 'f_opt': f_opt,
            'x_opt': np.asarray(x_opt, float), 'dim': len(lb), 'name': name,
            'family': 'eng', 'class': 'engineering'}
