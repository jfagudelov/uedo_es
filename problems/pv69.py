"""
Siting and sizing of photovoltaic generation in the 69-bus network of Baran and Wu, with
24-hour profiles (section Engineering Application).

NETWORK. Baran, M.E., Wu, F.F. (1989). Optimal capacitor placement on radial distribution
systems. IEEE Trans. Power Delivery 4(1), 725-734. doi:10.1109/61.19265
Data unchanged from MATPOWER, data/case69.m (v2, 2020-09-30), copied in
problems/data/case69/case69.m. 12.66 kV, S_base = 10 MVA, 68 radial branches, peak load
3802.1 kW + j2694.7 kVAr. Base case checked, losses 224.99 kW, minimum voltage 0.9092 p.u.
at bus 65.

PROFILES (hours 0-23, local time)
  Load. IEEE RTS (Grigg et al. 1999, Table 4), "Hourly Peak Load in Percent of Daily
  Peak", weekday column of summer weeks (peak at noon, as in a tropical climate).
  The same fraction at every bus.
  PV. Clear-sky global irradiance, Ineichen model with the Linke turbidity of pvlib 0.16.1,
  Leticia (Amazonas, non-interconnected zone, -4.215, -69.940, 96 m), 2024-03-20, hourly
  mean of one-minute values. PV power = capacity * GHI / 1000 W/m2.
  Values generated with pv_profile() and fixed here so the code does not depend on pvlib.

PROBLEM. n_pv PV units, each with bus b_k in {2..69}, capacity C_k in kW and power factor
pf_k (the inverter injects Q = P tan(acos pf)). x = [b_1..b_n, C_1..C_n, pf_1..pf_n].
  min  E = sum_t P_losses,t * 1 h          (kWh per day)
  s.t. 0.90 <= |V_i,t| <= 1.10    for every bus i and hour t (limits of case69.m. With 0.95 the
                                  problem is infeasible, at night PV does not help and the
                                  voltage drops to 0.91-0.94 with the load of those hours)
       P_substation,t >= 0        no reverse flow toward the grid, every hour
The power balance is satisfied by the load flow (backward/forward sweep with the BIBC
matrix, Teng 2003), so there are no equality constraints. Constraints with Deb's rules
(problems.engineering.deb_objective).
"""

import os
import re

import numpy as np

CASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'case69', 'case69.m')
V_BASE, S_BASE = 12.66e3, 10e6 # V, VA
V_MIN, V_MAX = 0.90, 1.10 # bus limits in case69.m (columns Vmin, Vmax)

LOAD = np.array([64, 60, 58, 56, 56, 58, 64, 76, 87, 95, 99, 100,
                 99, 100, 100, 97, 96, 96, 93, 92, 92, 93, 87, 72]) / 100.0
GHI = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 81.3, 319.3, 563.5, 764.2, 901.7, 964.5,
                947.8, 852.9, 687.3, 465.3, 213.5, 23.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
PV = GHI / 1000.0 # p.u. of the installed capacity


def pv_profile():
    """Reproduces GHI (needs pvlib, not in requirements.txt)."""
    import pandas as pd
    import pvlib
    site = pvlib.location.Location(-4.215, -69.940, tz = 'America/Bogota', altitude = 96)
    t = pd.date_range('2024-03-20 00:00', '2024-03-20 23:59', freq = '1min', tz = 'America/Bogota')
    return site.get_clearsky(t, model = 'ineichen')['ghi'].resample('1h').mean().round(1).values


def read_case(path = CASE_PATH):
    """Buses and branches of case69.m. Loads in kW and kVAr, impedances in ohm."""
    text = open(path).read()

    def block(name):
        b = re.search(r'mpc\.' + name + r' = \[(.*?)\];', text, re.S).group(1)
        rows = [l.split('%')[0].strip().rstrip(';') for l in b.split('\n')]
        return np.array([[float(v) for v in r.split()] for r in rows if r])

    return block('bus'), block('branch')


def build_network():
    """Matrix DLF = BIBC^T diag(Z) BIBC (Teng 2003), peak loads in p.u. and bus order."""
    buses, branches = read_case()
    n = len(buses)
    frm, to = branches[:, 0].astype(int) - 1, branches[:, 1].astype(int) - 1
    Z = (branches[:, 2] + 1j * branches[:, 3]) / (V_BASE ** 2 / S_BASE)
    # BIBC[k, j] = 1 if the current of bus j flows through branch k
    parent = {to[k]: (frm[k], k) for k in range(len(to))}
    BIBC = np.zeros((len(to), n))
    for j in range(1, n):
        i = j
        while i != 0:
            p, k = parent[i]
            BIBC[k, j] = 1.0
            i = p
    BIBC = BIBC[:, 1:] # without the substation
    DLF = BIBC.T @ (Z[:, None] * BIBC)
    S_peak = (buses[1:, 2] + 1j * buses[1:, 3]) * 1e3 / S_BASE
    return {'DLF': DLF, 'BIBC': BIBC, 'Z': Z, 'S_peak': S_peak, 'n': n}


NET = build_network()


def load_flow(S, tol = 1e-10, max_iter = 50):
    """
    Backward/forward sweep in matrix form, all hours at once.
    S, net demanded power per bus (without the substation) and hour, p.u., shape (n - 1, T).
    Returns voltages (n - 1, T), branch currents (branches, T) and losses per hour (p.u.).
    """
    V = np.ones(S.shape, complex)
    for _ in range(max_iter):
        I = np.conj(S / V)
        V_new = 1.0 - NET['DLF'] @ I
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Ib = NET['BIBC'] @ np.conj(S / V)
    losses = (NET['Z'].real[:, None] * np.abs(Ib) ** 2).sum(axis = 0)
    return V, Ib, losses


def decode(x, n_pv):
    """Buses rounded to {2..69}, capacities in kW and power factors."""
    x = np.asarray(x, float)
    bus = np.clip(np.rint(x[:n_pv]), 2, NET['n']).astype(int)
    return bus, x[n_pv:2 * n_pv], x[2 * n_pv:3 * n_pv]


def evaluate(x, n_pv):
    """(daily loss energy in kWh, constraint vector g <= 0)."""
    bus, cap, pf = decode(x, n_pv)
    S = NET['S_peak'][:, None] * LOAD[None, :]
    for b, c, p in zip(bus, cap, pf):
        P = c * 1e3 / S_BASE * PV # p.u. per hour
        S[b - 2, :] -= P + 1j * P * np.tan(np.arccos(p)) # PV reduces the net demand
    V, Ib, losses = load_flow(S)
    Vm = np.abs(V)
    p_sub = S.real.sum(axis = 0) + losses # power delivered by the substation
    g = np.concatenate([V_MIN - Vm.min(axis = 0), Vm.max(axis = 0) - V_MAX, -p_sub])
    return float(losses.sum() * S_BASE / 1e3), g


def base_case():
    """Without PV. Peak losses (kW), minimum voltage and its bus, daily energy (kWh)."""
    V, _, losses = load_flow(NET['S_peak'][:, None] * np.ones((1, 1)))
    Vm = np.abs(V[:, 0])
    E, _ = evaluate(np.zeros(0), 0)
    return losses[0] * S_BASE / 1e3, Vm.min(), int(np.argmin(Vm)) + 2, E
