# SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
# University of California, and others. SPDX-License-Identifier: BSD-3-Clause
"""CircAdapt wall segment: ChamberSphereCircAdapt and ChamberTriSeg.

The blocks are inflated quasi-statically (constant inflows, closed outlets,
no inertia) and every output step is compared with an independent
evaluation of the wall segment of Lumens et al. (2009), Eqs. (9)-(16): the
cap height comes from a bracketing root finder instead of the closed form,
the myofiber stress from the numerically differentiated strain energy
(test_chamber_materials.sphere_energy) instead of the material's stress
tensor, and the TriSeg junction from a general nonlinear solver. A last test
checks that Newton converges in a few iterations, which it cannot do with a
wrong tangent.
"""

import copy
import os
import sys

import numpy as np
import pytest
from scipy.optimize import brentq, fsolve

import svzerod

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_chamber_materials import MATERIALS, dW_dlambda, sphere_energy  # noqa: E402

# --- independent reference of the wall segment -----------------------------


def fiber_stress(lam, mat):
    """sigma_f = lambda W'(lambda) of the equibiaxial wall stretch."""
    return lam * dW_dlambda(lam, mat)


def tension(Am, Cm, Vw, Am_ref, mat, Am_dead=0.0):
    """Midwall tension T_m (Lumens et al. 2009, Eqs. 15-16); with a
    non-contractile area the myocardium has the midwall area Am - Am_dead."""
    At = Am - Am_dead
    z = 1.5 * Cm * Vw / At
    ef = 0.5 * np.log(At / Am_ref) - z**2 / 12.0 - 0.019 * z**4
    return Vw * fiber_stress(np.exp(ef), mat) / (2.0 * At) * (1.0 + z**2 / 3.0 + z**4 / 5.0)


def cap_height(Vm, y):
    """x of V_m = pi/6 x (x^2 + 3 y^2), by bracketing."""
    L = 2.0 * (6.0 * abs(Vm) / np.pi) ** (1.0 / 3.0) + 2.0 * y
    return brentq(lambda x: np.pi / 6.0 * x * (x * x + 3.0 * y * y) - Vm, -L, L,
                  xtol=1e-15, rtol=1e-14)


def cap(Vm, y, Vw, Am_ref, mat, Am_dead=0.0):
    """Junction tension components (T_x, T_y) of a cap (Eqs. 9-13)."""
    x = cap_height(Vm, y)
    q = x * x + y * y
    Tm = tension(np.pi * q, 2.0 * x / q, Vw, Am_ref, mat, Am_dead)
    return Tm * 2.0 * x * y / q, Tm * (y * y - x * x) / q


def sphere_pressure(V, Vw, Am_ref, mat):
    """Closed spherical wall: P = 2 T_m C_m with V_m = V + V_w / 2."""
    r = (3.0 * (V + 0.5 * Vw) / (4.0 * np.pi)) ** (1.0 / 3.0)
    return 2.0 * tension(4.0 * np.pi * r * r, 1.0 / r, Vw, Am_ref, mat) / r


def sphere_am_ref(V0, Vw):
    """Reference midwall area of a closed wall stress free at V0."""
    Vm = V0 + 0.5 * Vw
    r = (3.0 * Vm / (4.0 * np.pi)) ** (1.0 / 3.0)
    z = Vw / (2.0 * Vm)
    return 4.0 * np.pi * r * r * np.exp(-2.0 * (z**2 / 12.0 + 0.019 * z**4))


def vm_walls(V_lv, V_rv, vms, Vw):
    """Midwall volumes (LW, SW, RW) of the caps (Eqs. 3-4)."""
    return (vms - V_lv - 0.5 * (Vw[0] + Vw[1]), vms,
            vms + V_rv + 0.5 * (Vw[2] + Vw[1]))


def triseg_pressures(V_lv, V_rv, Vw, Am_ref, mat, guess, dead=(0.0, 0.0, 0.0)):
    """(P_LV, P_RV, Vm_SW, y_m) of the TriSeg composite at given volumes;
    dead: non-contractile midwall areas of (LW, SW, RW)."""

    # unknowns scaled to order one
    sv, sy = sum(Vw), guess[1]

    def junction(u):
        vms, y = u[0] * sv, u[1] * sy
        T = [cap(v, y, Vw[i], Am_ref[i], mat, dead[i])
             for i, v in enumerate(vm_walls(V_lv, V_rv, vms, Vw))]
        # scaled to pressures as in the block
        return [2.0 * sum(t[0] for t in T) / y, 2.0 * sum(t[1] for t in T) / y]

    u, info, ier, msg = fsolve(junction, [guess[0] / sv, 1.0], full_output=True,
                               xtol=1e-10)
    assert ier == 1, msg
    vms, y = u[0] * sv, u[1] * sy
    vml, _, vmr = vm_walls(V_lv, V_rv, vms, Vw)
    p_lw = 2.0 * cap(vml, y, Vw[0], Am_ref[0], mat, dead[0])[0] / y
    p_rw = 2.0 * cap(vmr, y, Vw[2], Am_ref[2], mat, dead[2])[0] / y
    return -p_lw, p_rw, vms, y


# --- stress-free reference configuration of the TriSeg test ----------------

Y0 = 0.03                          # junction radius [m]
X0 = (-0.035, 0.008, 0.045)        # cap heights LW, SW, RW [m]
VW = (60e-6, 30e-6, 25e-6)         # wall volumes LW, SW, RW [m^3]
DEAD = (15e-4, 0.0, 12e-4)         # non-contractile areas LW, SW, RW [m^2]
NO_DEAD = (0.0, 0.0, 0.0)


def reference_triseg(dead=NO_DEAD, Vw=VW):
    """Cavity volumes, junction unknowns and A_m,ref of a composite that is
    stress free in the configuration given by Y0, X0 and the wall volumes."""
    vm = [np.pi / 6.0 * x * (x * x + 3.0 * Y0 * Y0) for x in X0]
    V_lv = vm[1] - vm[0] - 0.5 * (Vw[0] + Vw[1])
    V_rv = vm[2] - vm[1] - 0.5 * (Vw[2] + Vw[1])
    am_ref = []
    for x, vw, ad in zip(X0, Vw, dead):
        q = x * x + Y0 * Y0
        At, Cm = np.pi * q - ad, 2.0 * x / q
        z = 1.5 * Cm * vw / At
        am_ref.append(At * np.exp(-2.0 * (z**2 / 12.0 + 0.019 * z**4)))
    return V_lv, V_rv, vm[1], am_ref


# --- svZeroDSolver configurations ------------------------------------------

SIM = {
    "number_of_cardiac_cycles": 1, "cardiac_period": 1.0,
    "output_variable_based": True, "output_all_cycles": True,
    "steady_initial": False, "absolute_tolerance": 1e-10,
    "max_iter_error_to_warning": False, "rho_infty": 0.0,
}
VALVE = {"R_forward": 1.0, "R_reverse": 1.001}


def material_block(mat):
    m = {"type": "holzapfel_ogden"}
    for k in ("a", "b", "a4f", "b4f", "a4s", "b4s", "afs", "bfs", "k"):
        m[k] = float(mat.get(k, 0.0))
    for a, b in (("a4f", "b4f"), ("a4s", "b4s"), ("afs", "bfs")):
        if m[a] == 0.0 and m[b] == 0.0:
            m[b] = 1.0
    return m


def vessel(i, name, bc):
    return {"vessel_id": i, "vessel_name": name, "vessel_length": 1.0,
            "boundary_conditions": bc, "zero_d_element_type": "BloodVessel",
            "zero_d_element_values": {"R_poiseuille": 0.0, "C": 0.0}}


def flow_bc(name, q):
    return {"bc_name": name, "bc_type": "FLOW",
            "bc_values": {"Q": [q, q], "t": [0.0, 1.0]}}


def sphere_circuit(mat, V0, Vw, dV, n=41):
    ch = {"type": "ChamberSphereCircAdapt", "name": "ca",
          "values": {"Vw": Vw, "Am_ref": sphere_am_ref(V0, Vw)},
          "material": material_block(mat)}
    return {
        "simulation_parameters": {**SIM, "number_of_time_pts_per_cardiac_cycle": n},
        "boundary_conditions": [flow_bc("IN", dV), flow_bc("OUT", 0.0)],
        "vessels": [vessel(0, "up", {"inlet": "IN"}), vessel(1, "down", {"outlet": "OUT"})],
        "chambers": [ch],
        "valves": [
            {"type": "ValveDiode", "name": "vin",
             "params": {**VALVE, "upstream_block": "up", "downstream_block": "ca"}},
            {"type": "ValveDiode", "name": "vout",
             "params": {**VALVE, "upstream_block": "ca", "downstream_block": "down"}}],
        "junctions": [],
        "initial_condition": {"volume:ca": V0},
    }


def triseg_circuit(mat, dV_lv, dV_rv, n=41, dead=NO_DEAD, Vw=VW):
    V_lv, V_rv, vms, am_ref = reference_triseg(dead, Vw)
    ch = {"type": "ChamberTriSeg", "name": "tri",
          "values": {"Vw_LW": Vw[0], "Vw_SW": Vw[1], "Vw_RW": Vw[2],
                     "Am_ref_LW": am_ref[0], "Am_ref_SW": am_ref[1],
                     "Am_ref_RW": am_ref[2]},
          "material": material_block(mat)}
    if dead != NO_DEAD:
        ch["values"].update(Am_dead_LW=dead[0], Am_dead_RW=dead[2])
    valves = []
    # order of the connections: left ventricle first
    for side in ("L", "R"):
        valves.append({"type": "ValveDiode", "name": "vin" + side,
                       "params": {**VALVE, "upstream_block": "up" + side,
                                  "downstream_block": "tri"}})
    for side in ("L", "R"):
        valves.append({"type": "ValveDiode", "name": "vout" + side,
                       "params": {**VALVE, "upstream_block": "tri",
                                  "downstream_block": "down" + side}})
    return {
        "simulation_parameters": {**SIM, "number_of_time_pts_per_cardiac_cycle": n},
        "boundary_conditions": [flow_bc("INL", dV_lv), flow_bc("INR", dV_rv),
                                flow_bc("OUTL", 0.0), flow_bc("OUTR", 0.0)],
        "vessels": [vessel(0, "upL", {"inlet": "INL"}), vessel(1, "upR", {"inlet": "INR"}),
                    vessel(2, "downL", {"outlet": "OUTL"}),
                    vessel(3, "downR", {"outlet": "OUTR"})],
        "chambers": [ch],
        "valves": valves,
        "junctions": [],
        "initial_condition": {"volume_lv:tri": V_lv, "volume_rv:tri": V_rv,
                              "vm_sw:tri": vms, "y_m:tri": Y0},
    }


def run(config):
    res = svzerod.simulate(config)
    return {k: g["y"].to_numpy() for k, g in res.groupby("name")}


# --- tests -----------------------------------------------------------------


@pytest.mark.parametrize("name", ["neo_hookean", "isotropic", "fiber"])
def test_sphere_circadapt(name):
    """Closed CircAdapt wall: P = 2 T_m C_m at every volume, P(V0) = 0."""
    mat = MATERIALS[name]
    V0, Vw = 50e-6, 100e-6
    out = run(sphere_circuit(mat, V0, Vw, 70e-6))
    V = out["volume:ca"]
    P = out["pressure:vin:ca"]
    # the volume trails the inflow by half a step (zero initial dV/dt)
    assert V[0] == pytest.approx(V0)
    assert np.all(np.diff(V) > 0.0) and V[-1] > V0 + 0.95 * 70e-6
    ref = np.array([sphere_pressure(v, Vw, sphere_am_ref(V0, Vw), mat) for v in V])
    assert abs(ref[0]) < 1e-6 * ref[-1]
    np.testing.assert_allclose(P[1:], ref[1:], rtol=1e-6)


def test_sphere_circadapt_thick_limit():
    """At small strain the CircAdapt sphere approximates the uniform-stress
    thick sphere, P = sigma_f ln(1 + V_w/V) / 3, to the truncation of the
    polynomial approximations (z = 1/3 here)."""
    mat = MATERIALS["neo_hookean"]
    V0, Vw = 50e-6, 50e-6
    am = sphere_am_ref(V0, Vw)
    V = V0 * 1.001
    Vm = V + 0.5 * Vw
    r = (3.0 * Vm / (4.0 * np.pi)) ** (1.0 / 3.0)
    z = 1.5 * Vw / (4.0 * np.pi * r**3)
    ef = 0.5 * np.log(4.0 * np.pi * r * r / am) - z**2 / 12.0 - 0.019 * z**4
    exact = fiber_stress(np.exp(ef), mat) * np.log(1.0 + Vw / V) / 3.0
    assert sphere_pressure(V, Vw, am, mat) == pytest.approx(exact, rel=2e-3)


@pytest.mark.parametrize("dead", [NO_DEAD, DEAD])
@pytest.mark.parametrize("name", ["isotropic", "fiber"])
@pytest.mark.parametrize("dV", [(60e-6, 0.0), (0.0, 50e-6), (60e-6, 40e-6)])
def test_triseg(name, dV, dead):
    """TriSeg composite: junction equilibrium and cavity pressures at every
    step, from a stress-free reference, with and without non-contractile
    areas of the free walls."""
    mat = MATERIALS[name]
    out = run(triseg_circuit(mat, *dV, dead=dead))
    V_lv, V_rv = out["volume_lv:tri"], out["volume_rv:tri"]
    P_lv, P_rv = out["pressure:vinL:tri"], out["pressure:vinR:tri"]
    vms, ym = out["vm_sw:tri"], out["y_m:tri"]
    V0_lv, V0_rv, vms0, am_ref = reference_triseg(dead)
    assert V_lv[-1] >= V0_lv + 0.95 * dV[0] and V_rv[-1] >= V0_rv + 0.95 * dV[1]
    guess = (vms0, Y0)
    pmax = max(np.max(np.abs(P_lv)), np.max(np.abs(P_rv)))
    for k in range(1, len(V_lv), 5):
        ref = triseg_pressures(V_lv[k], V_rv[k], VW, am_ref, mat, guess, dead)
        guess = ref[2:]
        np.testing.assert_allclose([P_lv[k], P_rv[k]], ref[:2], rtol=1e-6,
                                   atol=1e-8 * pmax)
        np.testing.assert_allclose([vms[k], ym[k]], ref[2:], rtol=1e-7)
    # the inflated side carries the higher pressure
    if dV[1] == 0.0:
        assert P_lv[-1] > P_rv[-1] > 0.0
    if dV[0] == 0.0:
        assert P_rv[-1] > 0.0


def test_triseg_dead_area_work():
    """Thin walls (z -> 0) make the composite hyperelastic: along a joint
    inflation, the work of the cavity pressures equals the change of the wall
    energy sum_w V_w W(lambda_w), with lambda_w from the myocardial area
    only; the non-contractile areas store no energy."""
    mat = MATERIALS["fiber"]
    Vw = tuple(0.02 * v for v in VW)
    V0_lv, V0_rv, _, am_ref = reference_triseg(DEAD, Vw)
    out = run(triseg_circuit(mat, 30e-6, 20e-6, n=161, dead=DEAD, Vw=Vw))
    V_lv, V_rv = out["volume_lv:tri"], out["volume_rv:tri"]
    P_lv, P_rv = out["pressure:vinL:tri"], out["pressure:vinR:tri"]
    vms, ym = out["vm_sw:tri"], out["y_m:tri"]

    def energy(k):
        W = 0.0
        for i, v in enumerate(vm_walls(V_lv[k], V_rv[k], vms[k], Vw)):
            x = cap_height(v, ym[k])
            q = x * x + ym[k] ** 2
            At = np.pi * q - DEAD[i]
            z = 1.5 * (2.0 * x / q) * Vw[i] / At
            ef = 0.5 * np.log(At / am_ref[i]) - z**2 / 12.0 - 0.019 * z**4
            # the energy of the tests carries a constant (W(1) != 0)
            W += Vw[i] * (sphere_energy(np.exp(ef), mat) - sphere_energy(1.0, mat))
        return W

    work = np.trapezoid(P_lv, V_lv) + np.trapezoid(P_rv, V_rv)
    assert energy(0) == pytest.approx(0.0, abs=1e-9 * work)
    assert work == pytest.approx(energy(len(V_lv) - 1), rel=1e-3)


def test_triseg_newton(capfd):
    """Exact tangent: Newton converges in few iterations per step."""
    mat = MATERIALS["fiber"]
    cfg = triseg_circuit(mat, 60e-6, 40e-6, n=11)
    cfg["simulation_parameters"]["maximum_nonlinear_iterations"] = 6
    cfg["simulation_parameters"]["max_iter_error_to_warning"] = False
    out = run(cfg)  # raises if any step needs more than 6 iterations
    assert np.all(np.isfinite(out["pressure:vinL:tri"]))
