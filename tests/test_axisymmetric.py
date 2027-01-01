"""Axisymmetric (r, z) formulation against cylinder and sphere solutions."""

import numpy as np
import pytest

from femheat2d import HeatModel, Material, annulus_mesh, l2_error, rectangle_mesh
from femheat2d import analytical as an


def test_axial_slab_is_exact():
    """Purely axial conduction in a solid cylinder: linear in z, Q = k pi R^2 dT / H."""
    R, H, k = 0.03, 0.1, 12.0
    mesh = rectangle_mesh(R, H, 4, 6)
    model = HeatModel(mesh, Material(k=k), axisymmetric=True)
    model.add_temperature("bottom", 200.0)
    model.add_temperature("top", 50.0)
    res = model.solve_steady()
    assert np.allclose(res.T, 200.0 - 150.0 * mesh.nodes[:, 1] / H, atol=1e-10)
    q = k * np.pi * R**2 * 150.0 / H
    assert res.heat_rate("bottom") == pytest.approx(q, rel=1e-10)
    assert res.heat_rate("top") == pytest.approx(-q, rel=1e-10)
    assert res.heat_rate("left") == 0.0  # the axis
    assert model.heat_rate_from_gradient(res.T, "bottom") == pytest.approx(q, rel=1e-10)


def test_hollow_cylinder_radial_conduction():
    """Log profile and Q = 2 pi k H (T_i - T_o) / ln(r_o/r_i), second order."""
    r_i, r_o, H, k = 0.02, 0.03, 0.05, 15.0
    q_exact = an.hollow_cylinder_heat_rate(k, r_i, r_o, 300.0, 100.0) * H
    q_err, t_err = [], []
    for n in (4, 8, 16):  # refined in both directions (square cells)
        mesh = rectangle_mesh(r_o - r_i, H, n, 5 * n, origin=(r_i, 0.0))
        model = HeatModel(mesh, Material(k=k), axisymmetric=True)
        model.add_temperature("left", 300.0)
        model.add_temperature("right", 100.0)
        res = model.solve_steady()
        exact = an.hollow_cylinder_temperature(mesh.nodes[:, 0], r_i, r_o, 300.0, 100.0)
        t_err.append(np.abs(res.T - exact).max() / 200.0)
        q_err.append(abs(res.heat_rate("left") / q_exact - 1.0))
        assert res.energy_balance().relative < 1e-10
    assert q_err[1] < 5e-4 and t_err[1] < 2e-4  # 8 x 40 cells: 0.022 % / 0.010 %
    assert np.all(np.log2(np.array(q_err[:-1]) / np.array(q_err[1:])) > 1.9)
    assert np.all(np.log2(np.array(t_err[:-1]) / np.array(t_err[1:])) > 1.8)


def test_hollow_cylinder_convection_both_sides():
    r_i, r_o, H, k = 0.02, 0.03, 0.05, 15.0
    q_exact, _ = an.cylinder_series_heat_rate([r_i, r_o], [k], 500.0, 300.0, 50.0, 20.0)
    mesh = rectangle_mesh(r_o - r_i, H, 16, 4, origin=(r_i, 0.0))
    model = HeatModel(mesh, Material(k=k), axisymmetric=True)
    model.add_convection("left", 500.0, 300.0)
    model.add_convection("right", 50.0, 20.0)
    res = model.solve_steady()
    assert res.heat_rate("left") == pytest.approx(q_exact * H, rel=1e-4)
    assert res.heat_rate("right") == pytest.approx(-res.heat_rate("left"), rel=1e-10)


def test_solid_cylinder_uniform_generation():
    """T(r) = T_s + q (R^2 - r^2) / (4 k); all generated heat leaves through r = R.

    The L2 error converges at second order.  The largest nodal error sits on
    the axis, where the pointwise rate of linear axisymmetric elements is
    slightly below two.
    """
    R, H, k, q, T_s = 0.01, 0.02, 30.0, 2.0e7, 50.0
    rise = q * R**2 / (4 * k)
    exact = lambda r, z: T_s + q * (R**2 - r**2) / (4 * k)  # noqa: E731
    centre_err, l2 = [], []
    for n in (8, 16, 32):  # square cells
        mesh = rectangle_mesh(R, H, n, 2 * n)
        model = HeatModel(mesh, Material(k=k), axisymmetric=True)
        model.add_temperature("right", T_s)
        model.add_heat_generation(q)
        res = model.solve_steady()
        centre_err.append(abs((res.T_max - T_s) / rise - 1.0))
        l2.append(l2_error(mesh, res.T, exact) / (rise * np.sqrt(R * H)))
        assert model.generation_rate() == pytest.approx(q * np.pi * R**2 * H, rel=1e-12)
        assert res.heat_rate("right") == pytest.approx(-q * np.pi * R**2 * H, rel=1e-10)
    assert centre_err[1] < 6e-3 and centre_err[2] < 2e-3  # 0.54 % and 0.16 %
    assert np.all(np.log2(np.array(centre_err[:-1]) / np.array(centre_err[1:])) > 1.6)
    assert np.all(np.log2(np.array(l2[:-1]) / np.array(l2[1:])) > 1.9)


def test_hollow_sphere_from_annulus_sector():
    """A half annulus revolved about the axis is a spherical shell:
    Q = 4 pi k (T_i - T_o) / (1/r_i - 1/r_o)."""
    r_i, r_o, k = 0.05, 0.10, 2.0
    q_exact = an.hollow_sphere_heat_rate(k, r_i, r_o, 200.0, 50.0)
    q_err, t_err = [], []
    for n_r, n_t in ((8, 32), (16, 64), (32, 128)):
        mesh = annulus_mesh(r_i, r_o, n_r, n_t, theta_start=-np.pi / 2, theta_end=np.pi / 2)
        model = HeatModel(mesh, Material(k=k), axisymmetric=True)
        model.add_temperature("inner", 200.0)
        model.add_temperature("outer", 50.0)
        res = model.solve_steady()
        r = np.hypot(*mesh.nodes.T)
        exact = 200.0 - 150.0 * (1 / r_i - 1 / r) / (1 / r_i - 1 / r_o)
        q_err.append(abs(res.heat_rate("inner") / q_exact - 1.0))
        t_err.append(np.abs(res.T - exact).max() / 150.0)
        assert res.energy_balance().relative < 1e-10
    assert q_err[1] < 1e-3 and t_err[1] < 2.5e-3
    assert np.all(np.log2(np.array(q_err[:-1]) / np.array(q_err[1:])) > 1.9)
    assert np.all(np.log2(np.array(t_err[:-1]) / np.array(t_err[1:])) > 1.6)


@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_transient_solid_cylinder_bessel_series(theta):
    """Centre-line temperature after a sudden surface change, Fo = 0.1 and 0.3."""
    R = 0.02
    mat = Material(k=40.0, rho=7800.0, cp=500.0)
    mesh = rectangle_mesh(R, 0.002, 40, 2)
    model = HeatModel(mesh, mat, axisymmetric=True)
    model.add_temperature("right", 20.0)
    n_steps = 300
    dt = 0.3 * R**2 / mat.diffusivity / n_steps
    res = model.solve_transient(200.0, dt, n_steps, theta=theta)
    centre = res.interpolate([[0.0, 0.001]])[:, 0]
    for fo, index in ((0.1, 100), (0.3, 300)):
        value = (centre[index] - 20.0) / 180.0
        assert value == pytest.approx(float(an.cylinder_transient_centre(fo)), rel=1e-2)


def test_negative_radius_is_rejected():
    mesh = rectangle_mesh(1.0, 1.0, 2, 2, origin=(-0.5, 0.0))
    with pytest.raises(ValueError):
        HeatModel(mesh, Material(k=1.0), axisymmetric=True)
