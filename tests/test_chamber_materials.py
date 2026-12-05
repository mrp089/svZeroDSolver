# SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
# University of California, and others. SPDX-License-Identifier: BSD-3-Clause
"""Holzapfel-Ogden wall of the chamber blocks against closed forms.

The spherical blocks are run through a quasi-static inflation: a constant
inflow fills the chamber, whose outlet is closed, and the wall has no
inertia, viscosity or active stress, so its equation is algebraic and the
cavity pressure at every step must equal the static inflation pressure at
the current stretch. The references take the energy route: the strain
energy of the svMultiPhysics ``HolzapfelOgden`` law, written here
independently of the block's stress, differentiated numerically along the
spherical stretch and integrated through the wall. The blocks evaluate the
stress tensor of the material instead, so the test checks the material, the
kinematics and the quadrature together. A last test checks that Newton
converges in a few iterations with all terms active, which it cannot do with
a wrong tangent.
"""

import copy
import json
import os

import numpy as np
import pytest
from scipy.integrate import quad

import svzerod

THIS_DIR = os.path.abspath(os.path.dirname(__file__))

# Holzapfel-Ogden parameters [Pa] of the cases (svMultiPhysics names)
MATERIALS = {
    "neo_hookean": {"a": 2.0e3, "b": 0.0},
    "isotropic": {"a": 1.0e3, "b": 5.0},
    "fiber": {"a": 1.0e3, "b": 5.0, "a4f": 4.0e3, "b4f": 8.0},
    "fiber_sheet_switch": {
        "a": 1.0e3, "b": 5.0, "a4f": 4.0e3, "b4f": 8.0, "a4s": 2.0e3,
        "b4s": 4.0, "afs": 1.0e3, "bfs": 4.0, "k": 50.0,
    },
}


def ho_energy(I1, I4f, I4s, I8, a=0.0, b=0.0, a4f=0.0, b4f=0.0, a4s=0.0,
              b4s=0.0, afs=0.0, bfs=0.0, k=0.0):
    """Holzapfel-Ogden energy of svMultiPhysics (incompressible, J = 1)."""
    if b > 0.0:
        W = a / (2.0 * b) * np.exp(b * (I1 - 3.0))
    else:
        W = 0.5 * a * (I1 - 3.0)
    for ai, bi, I4 in ((a4f, b4f, I4f), (a4s, b4s, I4s)):
        if ai != 0.0:
            chi = 1.0 / (1.0 + np.exp(-k * (I4 - 1.0)))
            W += ai / (2.0 * bi) * chi * np.expm1(bi * (I4 - 1.0) ** 2)
    if afs != 0.0:
        W += afs / (2.0 * bfs) * np.expm1(bfs * I8 ** 2)
    return W


def sphere_energy(lam, mat):
    """Energy per reference volume at the equibiaxial wall stretch lambda.

    Fibers lie in the wall plane (I4f = lambda^2), sheets along the normal
    (I4s = lambda^-4), and I8 = 0.
    """
    return ho_energy(2.0 * lam**2 + lam**-4, lam**2, lam**-4, 0.0, **mat)


def dW_dlambda(lam, mat, h=1e-6):
    return (sphere_energy(lam + h, mat) - sphere_energy(lam - h, mat)) / (2 * h)


def p_thin(lam, gamma, mat):
    """Static pressure of ChamberSphere: P = gamma W'(lambda) / lambda^2."""
    return gamma * dW_dlambda(lam, mat) / lam**2


def p_thick(r_i, R_i, R_e, mat):
    """Exact thick sphere: P = int_{lambda_e}^{lambda_i} W'/(lambda^3-1)."""
    c = r_i**3 - R_i**3
    lam_i = r_i / R_i
    lam_e = (R_e**3 + c) ** (1.0 / 3.0) / R_e
    if abs(lam_i - 1.0) < 1e-12:
        return 0.0
    f = lambda lam: dW_dlambda(lam, mat) / (lam**3 - 1.0)
    return quad(f, lam_e, lam_i, epsabs=1e-12, epsrel=1e-10, limit=200)[0]


def static_circuit(chamber, dV, n=81):
    """Quasi-static inflation by a constant inflow, outlet closed.

    The valves are nearly plain resistors (R_reverse ~ R_forward) so that
    the closed outlet (zero flow) leaves no node pressure undetermined.
    """
    valve = {"R_forward": 1.0, "R_reverse": 1.001}
    return {
        "simulation_parameters": {
            "number_of_cardiac_cycles": 1,
            "number_of_time_pts_per_cardiac_cycle": n,
            "cardiac_period": 1.0,
            "output_variable_based": True,
            "output_all_cycles": True,
            "steady_initial": False,
            "absolute_tolerance": 1e-10,
            "max_iter_error_to_warning": False,
            # L-stable generalized-alpha (alpha_f = 1): the algebraic wall
            # equation then holds at the output state of every step
            "rho_infty": 0.0,
        },
        "boundary_conditions": [
            {"bc_name": "IN", "bc_type": "FLOW",
             "bc_values": {"Q": [dV, dV], "t": [0.0, 1.0]}},
            {"bc_name": "OUT", "bc_type": "FLOW",
             "bc_values": {"Q": [0.0, 0.0], "t": [0.0, 1.0]}},
        ],
        "vessels": [
            {"vessel_id": 0, "vessel_name": "up", "vessel_length": 1.0,
             "boundary_conditions": {"inlet": "IN"},
             "zero_d_element_type": "BloodVessel",
             "zero_d_element_values": {"R_poiseuille": 0.0, "C": 0.0}},
            {"vessel_id": 1, "vessel_name": "down", "vessel_length": 1.0,
             "boundary_conditions": {"outlet": "OUT"},
             "zero_d_element_type": "BloodVessel",
             "zero_d_element_values": {"R_poiseuille": 0.0, "C": 0.0}},
        ],
        "chambers": [chamber],
        "valves": [
            {"type": "ValveDiode", "name": "vin",
             "params": {**valve, "upstream_block": "up",
                        "downstream_block": chamber["name"]}},
            {"type": "ValveDiode", "name": "vout",
             "params": {**valve, "upstream_block": chamber["name"],
                        "downstream_block": "down"}},
        ],
        "junctions": [],
    }


def passive_chamber(type_, values, mat):
    return {
        "type": type_,
        "name": "lv",
        "values": values,
        "activation_function": {"type": "double_tanh", "tsys": 0.17,
                                "tdias": 0.484, "steepness": 0.005},
        "material": {"type": "holzapfel_ogden", **mat},
        "active_stress": {"type": "strain_independent", "alpha_max": 30.0,
                          "alpha_min": -30.0, "sigma_max": 0.0},
    }


def run(config):
    res = svzerod.simulate(config)
    return {k: g["y"].to_numpy() for k, g in res.groupby("name")}


@pytest.mark.parametrize("name", MATERIALS.keys())
def test_sphere_thin(name):
    """ChamberSphere with the Holzapfel-Ogden wall against P = gamma W'/lambda^2."""
    mat = MATERIALS[name]
    r0, d0 = 0.03, 0.01
    V0 = 4.0 / 3.0 * np.pi * r0**3
    ch = passive_chamber("ChamberSphere",
                         {"rho": 0.0, "thick0": d0, "radius0": r0, "eta": 0.0},
                         mat)
    out = run(static_circuit(ch, 1.2 * V0))
    lam = 1.0 + out["radius:lv"] / r0
    P = out["pressure:vin:lv"]
    P_ref = np.array([p_thin(l, d0 / r0, mat) for l in lam])
    assert lam.max() > 1.25
    assert np.max(np.abs(P - P_ref)) < 1e-6 * np.max(np.abs(P_ref))


@pytest.mark.parametrize("name", MATERIALS.keys())
def test_sphere_thick(name):
    """ChamberSphereThick with the Holzapfel-Ogden wall against the exact
    thick sphere (radial equilibrium integrated in the stretch)."""
    mat = MATERIALS[name]
    Ri, Re = 0.025, 0.04
    V0 = 4.0 / 3.0 * np.pi * Ri**3
    ch = passive_chamber("ChamberSphereThick",
                         {"Ri": Ri, "Re": Re, "gamma": 0.0, "density": 0.0,
                          "num_elements": 32}, mat)
    out = run(static_circuit(ch, 1.2 * V0))
    r_i = Ri + out["radius:lv"]  # radius = endocardial displacement rho
    P = out["pressure:vin:lv"]
    # the volume is algebraic in rho (it starts unset at t = 0)
    V = out["volume:lv"][1:]
    assert np.allclose(V, 4.0 / 3.0 * np.pi * r_i[1:] ** 3, rtol=1e-12)
    P_ref = np.array([p_thick(r, Ri, Re, mat) for r in r_i])
    assert r_i.max() / Ri > 1.25
    # composite 3-point Gauss with 32 elements: quadrature error ~1e-8
    assert np.max(np.abs(P - P_ref)) < 1e-6 * np.max(np.abs(P_ref))


@pytest.mark.parametrize("name", MATERIALS.keys())
def test_sphere_one_fiber(name):
    """ChamberSphereOneFiber against the one-fiber relation of Arts et al.

    P = sigma_f / (1 + 3 V / Vw) with sigma_f = lambda W'(lambda) and
    lambda^3 = (V + Vw/3) / (V0 + Vw/3).
    """
    mat = MATERIALS[name]
    Ri, Re = 0.025, 0.04
    V0 = 4.0 / 3.0 * np.pi * Ri**3
    Vw = 4.0 / 3.0 * np.pi * (Re**3 - Ri**3)
    ch = passive_chamber("ChamberSphereOneFiber",
                         {"Ri": Ri, "Re": Re, "gamma": 0.0, "density": 0.0},
                         mat)
    out = run(static_circuit(ch, 1.2 * V0))
    V = 4.0 / 3.0 * np.pi * (Ri + out["radius:lv"]) ** 3
    lam = ((V + Vw / 3.0) / (V0 + Vw / 3.0)) ** (1.0 / 3.0)
    P_ref = np.array([l * dW_dlambda(l, mat) for l in lam]) / (1.0 + 3.0 * V / Vw)
    P = out["pressure:vin:lv"]
    assert np.max(np.abs(P - P_ref)) < 1e-6 * np.max(np.abs(P_ref))


def cylinder_energy(lt, lz, mat, a_endo, a_epi):
    """Membrane energy averaged over the helix angle (exact quadrature)."""
    lr2 = 1.0 / (lt * lz) ** 2

    def W(xi):
        al = np.deg2rad(a_endo + (a_epi - a_endo) * xi)
        I4f = lt**2 * np.cos(al) ** 2 + lz**2 * np.sin(al) ** 2
        return ho_energy(lr2 + lt**2 + lz**2, I4f, lr2, 0.0, **mat)

    return quad(W, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12)[0]


@pytest.mark.parametrize("name", ["neo_hookean", "isotropic", "fiber",
                                  "fiber_sheet_switch"])
def test_cylinder_thin(name):
    """ChamberCylinderThin against the energy route of a closed thin tube.

    In static equilibrium Vw dW/dlt / Ri = P dV/drho (radial) and
    Vw dW/dlz = P dV/deps (axial, lids loaded by the cavity pressure), with
    V = pi r^2 L lz and W averaged over the helix angle.
    """
    mat = MATERIALS[name]
    Ri, t0, L, a_endo, a_epi = 0.02, 0.012, 0.06, 60.0, -60.0
    V0 = np.pi * Ri**2 * L
    Vw = 2.0 * np.pi * Ri * t0 * L
    ch = passive_chamber(
        "ChamberCylinderThin",
        {"Ri": Ri, "thick0": t0, "length": L, "alpha_endo": a_endo,
         "alpha_epi": a_epi, "gamma": 0.0, "num_elements": 8, "density": 0.0},
        mat)
    out = run(static_circuit(ch, 1.0 * V0, n=41))
    rho, eps, P = out["radius:lv"], out["eps:lv"], out["pressure:vin:lv"]
    h = 1e-6
    P_rad, res_ax = [], []
    for r_, e_, p_ in zip(rho, eps, P):
        lt, lz = 1.0 + r_ / Ri, 1.0 + e_
        r = Ri + r_
        dWt = (cylinder_energy(lt + h, lz, mat, a_endo, a_epi)
               - cylinder_energy(lt - h, lz, mat, a_endo, a_epi)) / (2 * h)
        dWz = (cylinder_energy(lt, lz + h, mat, a_endo, a_epi)
               - cylinder_energy(lt, lz - h, mat, a_endo, a_epi)) / (2 * h)
        P_rad.append(Vw * dWt / Ri / (2.0 * np.pi * r * L * lz))
        res_ax.append(Vw * dWz - p_ * np.pi * r**2 * L)
    P_rad = np.array(P_rad)
    Pmax = np.max(np.abs(P))
    assert 1.0 + rho.max() / Ri > 1.2
    assert np.max(np.abs(P - P_rad)) < 1e-6 * Pmax
    # axial balance, scaled by the lid force
    assert np.max(np.abs(res_ax)) < 1e-6 * Pmax * np.pi * Ri**2 * L


def test_cylinder_newton():
    """ChamberCylinder with every Holzapfel-Ogden term and helical fibers.

    The helix (+60 to -60 degrees) makes the wall twist and shear through the
    thickness, so all invariants (I1, I4f, I4s, I8) vary and every term of the
    exact tangent is exercised. Newton must converge in a few iterations per
    step, which it cannot do with a wrong tangent.
    """
    Ri, Re, L = 0.019, 0.033, 0.057
    ch = passive_chamber(
        "ChamberCylinder",
        {"Ri": Ri, "Re": Re, "length": L, "alpha_endo": 60.0,
         "alpha_epi": -60.0, "gamma": 0.0, "num_elements": 6, "density": 1.0},
        MATERIALS["fiber_sheet_switch"])
    V0 = np.pi * Ri**2 * L
    config = static_circuit(ch, 0.8 * V0, n=41)
    solver = svzerod.Solver(config)
    solver.run()
    iters = np.array(solver.get_nonlinear_iterations())
    res = solver.get_full_result()
    P = res[res["name"] == "pressure:vin:lv"]["y"].to_numpy()
    assert P.max() > 1e3  # the wall is loaded well into the exponential range
    assert iters.max() <= 6


# Guccione walls [Pa] of Land et al. (2015): problem 2 (isotropic) and the
# transversely isotropic law of problem 3
GUCCIONE = {
    "isotropic": {"c": 10e3, "bf": 1.0, "bt": 1.0, "bfs": 1.0},
    "transverse": {"c": 2e3, "bf": 8.0, "bt": 2.0, "bfs": 4.0},
}


def guccione_sphere_energy(lam, mat):
    """Guccione energy at the equibiaxial wall stretch lambda with an
    in-plane fiber: E = diag(E_rr, E_t, E_t), Q = bf E_t^2 + bt (E_rr^2 + E_t^2)."""
    e_t = 0.5 * (lam**2 - 1.0)
    e_r = 0.5 * (lam**-4 - 1.0)
    Q = mat["bf"] * e_t**2 + mat["bt"] * (e_r**2 + e_t**2)
    return 0.5 * mat["c"] * np.expm1(Q)


def guccione_chamber(type_, values, mat):
    ch = passive_chamber(type_, values, {})
    ch["material"] = {"type": "guccione", **mat}
    return ch


@pytest.mark.parametrize("name", GUCCIONE.keys())
def test_sphere_thick_guccione(name):
    """ChamberSphereThick with the Guccione wall against the exact thick
    sphere, energy route."""
    mat = GUCCIONE[name]
    Ri, Re = 0.025, 0.04
    V0 = 4.0 / 3.0 * np.pi * Ri**3
    ch = guccione_chamber("ChamberSphereThick",
                          {"Ri": Ri, "Re": Re, "gamma": 0.0, "density": 0.0,
                           "num_elements": 32}, mat)
    out = run(static_circuit(ch, 1.0 * V0))
    r_i = Ri + out["radius:lv"]
    P = out["pressure:vin:lv"]

    def dW(lam, h=1e-6):
        return (guccione_sphere_energy(lam + h, mat)
                - guccione_sphere_energy(lam - h, mat)) / (2.0 * h)

    def p_ref(r):
        c = r**3 - Ri**3
        lam_i, lam_e = r / Ri, (Re**3 + c) ** (1.0 / 3.0) / Re
        if abs(lam_i - 1.0) < 1e-12:
            return 0.0
        return quad(lambda l: dW(l) / (l**3 - 1.0), lam_e, lam_i,
                    epsabs=1e-12, epsrel=1e-10, limit=200)[0]

    P_ref = np.array([p_ref(r) for r in r_i])
    assert r_i.max() / Ri > 1.2
    assert np.max(np.abs(P - P_ref)) < 1e-6 * np.max(np.abs(P_ref))


def test_cylinder_newton_guccione():
    """ChamberCylinder with the transversely isotropic Guccione wall and
    helical fibers: exact tangent, Newton converges in a few iterations."""
    Ri, Re, L = 0.019, 0.033, 0.057
    ch = guccione_chamber(
        "ChamberCylinder",
        {"Ri": Ri, "Re": Re, "length": L, "alpha_endo": 60.0,
         "alpha_epi": -60.0, "gamma": 0.0, "num_elements": 6, "density": 1.0},
        GUCCIONE["transverse"])
    V0 = np.pi * Ri**2 * L
    solver = svzerod.Solver(static_circuit(ch, 0.6 * V0, n=41))
    solver.run()
    iters = np.array(solver.get_nonlinear_iterations())
    res = solver.get_full_result()
    P = res[res["name"] == "pressure:vin:lv"]["y"].to_numpy()
    assert P.max() > 1e3
    assert iters.max() <= 6
