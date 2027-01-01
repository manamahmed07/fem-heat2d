"""Thick-cylinder thermal stress: the closed form must satisfy the governing
equations of thermoelasticity, and the two implementations must agree."""

import numpy as np
import pytest

from femheat2d import (
    HeatModel,
    Material,
    annulus_mesh,
    surface_hoop_stress,
    thermal_stress_from_profile,
    thermal_stress_log_profile,
)
from femheat2d import analytical as an

A, B = 0.020, 0.030
E, ALPHA, NU = 200e9, 12e-6, 0.3
T_IN, T_OUT = 350.0, 150.0


def _fields(n=4001):
    r = np.linspace(A, B, n)
    T = an.hollow_cylinder_temperature(r, A, B, T_IN, T_OUT)
    return r, T, thermal_stress_log_profile(r, A, B, T_IN, T_OUT, E, ALPHA, NU)


def test_traction_free_surfaces_and_zero_axial_force():
    r, _, s = _fields()
    scale = E * ALPHA * (T_IN - T_OUT)
    assert abs(s.sigma_r[0]) < 1e-12 * scale and abs(s.sigma_r[-1]) < 1e-12 * scale
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 / NumPy 1
    axial_force = trapezoid(s.sigma_z * 2 * np.pi * r, r)
    assert abs(axial_force) < 1e-6 * scale * np.pi * (B**2 - A**2)
    assert np.allclose(s.sigma_z, s.sigma_r + s.sigma_theta, rtol=1e-12, atol=1e-9 * scale)


def test_radial_equilibrium():
    """d(sigma_r)/dr + (sigma_r - sigma_theta)/r = 0."""
    r, _, s = _fields()
    residual = np.gradient(s.sigma_r, r, edge_order=2) + (s.sigma_r - s.sigma_theta) / r
    assert np.abs(residual).max() < 1e-5 * np.abs(s.sigma_theta / r).max()


def test_compatibility_and_uniform_axial_strain():
    """Strains from Hooke's law with thermal expansion: eps_r = d(r eps_theta)/dr
    (a single-valued radial displacement u = r eps_theta exists) and eps_z constant."""
    r, T, s = _fields()
    eps_r = (s.sigma_r - NU * (s.sigma_theta + s.sigma_z)) / E + ALPHA * T
    eps_t = (s.sigma_theta - NU * (s.sigma_r + s.sigma_z)) / E + ALPHA * T
    eps_z = (s.sigma_z - NU * (s.sigma_r + s.sigma_theta)) / E + ALPHA * T
    assert np.ptp(eps_z) < 1e-10 * np.abs(eps_z).max()
    du_dr = np.gradient(r * eps_t, r, edge_order=2)
    assert np.abs(du_dr - eps_r).max() < 1e-5 * np.abs(eps_r).max()


def test_closed_form_surface_values_and_signs():
    s_i, s_o = surface_hoop_stress(A, B, T_IN, T_OUT, E, ALPHA, NU)
    ln = np.log(B / A)
    c = E * ALPHA * (T_IN - T_OUT) / (2 * (1 - NU) * ln)
    assert s_i == pytest.approx(c * (1 - 2 * B**2 / (B**2 - A**2) * ln), rel=1e-12)
    assert s_o == pytest.approx(c * (1 - 2 * A**2 / (B**2 - A**2) * ln), rel=1e-12)
    assert s_i < 0.0 < s_o  # hot inside: compression inside, tension outside
    # reversing the temperature difference reverses the stresses
    r_i, r_o = surface_hoop_stress(A, B, T_OUT, T_IN, E, ALPHA, NU)
    assert r_i == pytest.approx(-s_i) and r_o == pytest.approx(-s_o)
    # a uniform temperature produces no stress
    assert surface_hoop_stress(A, B, 300.0, 300.0, E, ALPHA, NU) == (0.0, 0.0)


def test_thin_wall_limit():
    """sigma_theta -> -/+ E alpha dT / (2 (1 - nu)) as the wall becomes thin."""
    limit = E * ALPHA * (T_IN - T_OUT) / (2 * (1 - NU))
    s_i, s_o = surface_hoop_stress(1.0, 1.0005, T_IN, T_OUT, E, ALPHA, NU)
    assert s_i == pytest.approx(-limit, rel=1e-3)
    assert s_o == pytest.approx(limit, rel=1e-3)


def test_general_profile_integration_matches_closed_form():
    r, T, s = _fields(2001)
    num = thermal_stress_from_profile(r, T, E, ALPHA, NU)
    scale = np.abs(s.sigma_theta).max()
    for name in ("sigma_r", "sigma_theta", "sigma_z"):
        assert np.abs(getattr(num, name) - getattr(s, name)).max() < 1e-5 * scale
    assert np.all(num.von_mises >= 0.0)


def test_stress_from_finite_element_temperature_profile():
    """Radial profile sampled from a FE tube-wall solution gives the same stresses."""
    mesh = annulus_mesh(A, B, 40, 16, theta_start=0.0, theta_end=np.pi / 8)
    model = HeatModel(mesh, Material(k=45.0))
    model.add_temperature("inner", T_IN)
    model.add_temperature("outer", T_OUT)
    res = model.solve_steady()
    nodes = mesh.boundary_nodes("theta_start")
    r = mesh.nodes[nodes, 0]
    order = np.argsort(r)
    num = thermal_stress_from_profile(r[order], res.T[nodes][order], E, ALPHA, NU)
    s_i, s_o = surface_hoop_stress(A, B, T_IN, T_OUT, E, ALPHA, NU)
    assert num.sigma_theta[0] == pytest.approx(s_i, rel=2e-3)
    assert num.sigma_theta[-1] == pytest.approx(s_o, rel=2e-3)


def test_input_validation():
    with pytest.raises(ValueError):
        surface_hoop_stress(0.03, 0.02, 1.0, 0.0, E, ALPHA, NU)
    with pytest.raises(ValueError):
        surface_hoop_stress(A, B, 1.0, 0.0, E, ALPHA, 0.5)
    with pytest.raises(ValueError):
        thermal_stress_from_profile(np.array([0.02, 0.01]), np.array([1.0, 0.0]), E, ALPHA, NU)
