"""Tube-wall (annulus) benchmarks in plane geometry."""

import numpy as np
import pytest

from femheat2d import HeatModel, Material, annulus_mesh
from femheat2d import analytical as an

R_I, R_O, K = 0.02, 0.03, 15.0


def _dirichlet(n_r, n_t, **kw):
    mesh = annulus_mesh(R_I, R_O, n_r, n_t, **kw)
    model = HeatModel(mesh, Material(k=K))
    model.add_temperature("inner", 300.0)
    model.add_temperature("outer", 100.0)
    return mesh, model.solve_steady()


def test_hollow_cylinder_fixed_temperatures_converges():
    """T(r) = T_i + (T_o - T_i) ln(r/r_i)/ln(r_o/r_i); q' = 2 pi k dT / ln(r_o/r_i)."""
    q_exact = an.hollow_cylinder_heat_rate(K, R_I, R_O, 300.0, 100.0)
    q_err, t_err = [], []
    for n_r, n_t in ((4, 32), (8, 64), (16, 128)):
        mesh, res = _dirichlet(n_r, n_t)
        r = np.hypot(*mesh.nodes.T)
        t_exact = an.hollow_cylinder_temperature(r, R_I, R_O, 300.0, 100.0)
        t_err.append(np.abs(res.T - t_exact).max() / 200.0)
        q_err.append(abs(res.heat_rate("inner") / q_exact - 1.0))
        assert res.heat_rate("outer") == pytest.approx(-res.heat_rate("inner"), rel=1e-10)
        assert res.energy_balance().relative < 1e-10
    # moderate mesh (8 x 64): 0.10 % in heat rate, 2.2e-5 in temperature
    assert q_err[1] < 5e-3 and q_err[1] < 1.5e-3
    assert t_err[1] < 1e-4
    # errors decrease at second order
    assert np.all(np.log2(np.array(q_err[:-1]) / np.array(q_err[1:])) > 1.9)
    assert np.all(np.log2(np.array(t_err[:-1]) / np.array(t_err[1:])) > 1.9)


def test_quarter_sector_equals_full_ring():
    """Symmetry planes are adiabatic by default: a 90 degree sector carries 1/4."""
    _, full = _dirichlet(8, 64)
    mesh, sector = _dirichlet(8, 16, theta_start=0.0, theta_end=np.pi / 2)
    assert 4.0 * sector.heat_rate("inner") == pytest.approx(full.heat_rate("inner"), rel=1e-10)
    assert sector.heat_rate("theta_start") == 0.0
    # heat flows radially: flux vector parallel to the centroid position vector
    c = mesh.centroids()
    q = sector.element_flux()
    cos = np.einsum("ij,ij->i", c, q) / (np.hypot(*c.T) * np.hypot(*q.T))
    assert cos.min() > 0.999


def test_hollow_cylinder_convection_both_sides():
    """Series resistances 1/(2 pi r_i h_i) + ln(r_o/r_i)/(2 pi k) + 1/(2 pi r_o h_o)."""
    h_i, T_i, h_o, T_o = 500.0, 300.0, 50.0, 20.0
    q_exact, t_surf = an.cylinder_series_heat_rate([R_I, R_O], [K], h_i, T_i, h_o, T_o)
    errs = []
    for n_r, n_t in ((4, 32), (8, 64), (16, 128)):
        mesh = annulus_mesh(R_I, R_O, n_r, n_t)
        model = HeatModel(mesh, Material(k=K))
        model.add_convection("inner", h_i, T_i)
        model.add_convection("outer", h_o, T_o)
        res = model.solve_steady()
        errs.append(abs(res.heat_rate("inner") / q_exact - 1.0))
        assert res.heat_rate("outer") == pytest.approx(-res.heat_rate("inner"), rel=1e-10)
    assert errs[1] < 5e-3 and errs[1] < 5e-4  # 0.035 % on the 8 x 64 mesh
    assert np.all(np.log2(np.array(errs[:-1]) / np.array(errs[1:])) > 1.9)
    assert res.T[mesh.boundary_nodes("inner")].mean() == pytest.approx(t_surf[0], abs=0.01)
    assert res.T[mesh.boundary_nodes("outer")].mean() == pytest.approx(t_surf[1], abs=0.01)


def test_two_layer_tube_with_fouling_layer():
    """Fouling layer (region 0) inside a steel tube (region 1), convection both sides."""
    r = [0.0195, 0.020, 0.024]
    k_f, k_s = 0.2, 45.0
    h_i, T_g, h_o, T_sat = 150.0, 450.0, 5000.0, 120.0
    q_exact, t_surf = an.cylinder_series_heat_rate(r, [k_f, k_s], h_i, T_g, h_o, T_sat)
    mesh = annulus_mesh(r[0], r[2], [4, 6], 96, interfaces=[r[1]])
    model = HeatModel(mesh, {0: Material(k=k_f), 1: Material(k=k_s)})
    model.add_convection("inner", h_i, T_g)
    model.add_convection("outer", h_o, T_sat)
    res = model.solve_steady()
    assert res.heat_rate("inner") == pytest.approx(q_exact, rel=2e-3)
    assert res.energy_balance().relative < 1e-10
    rn = np.hypot(*mesh.nodes.T)
    for radius, t_ref in zip(r, t_surf):
        assert res.T[np.isclose(rn, radius)].mean() == pytest.approx(t_ref, abs=0.1)


def test_circumferentially_varying_film_coefficient_is_bounded_by_1d_limits():
    """A genuinely 2D case: poor outside film coefficient over the crown of the tube.

    The balance must close, the hot spot must sit on the gas side at the crown,
    and every wall temperature must lie between the two axisymmetric solutions
    obtained with the low and with the high coefficient all round.
    """
    r_i, r_o, k = 0.020, 0.024, 45.0
    h_i, T_g, T_sat, h_lo, h_hi = 150.0, 450.0, 120.0, 150.0, 5000.0
    mesh = annulus_mesh(r_i, r_o, 4, 72)
    model = HeatModel(mesh, Material(k=k))
    model.add_convection("inner", h_i, T_g)
    model.add_convection("outer", lambda x, y: np.where(y > 0.02, h_lo, h_hi), T_sat)
    res = model.solve_steady()
    assert res.energy_balance().relative < 1e-10
    hottest = mesh.nodes[np.argmax(res.T)]
    assert abs(hottest[0]) < 1e-9 and hottest[1] == pytest.approx(r_i)
    coldest = mesh.nodes[np.argmin(res.T)]
    assert abs(coldest[0]) < 1e-9 and coldest[1] == pytest.approx(-r_o)
    _, t_hot = an.cylinder_series_heat_rate([r_i, r_o], [k], h_i, T_g, h_lo, T_sat)
    _, t_cold = an.cylinder_series_heat_rate([r_i, r_o], [k], h_i, T_g, h_hi, T_sat)
    assert t_cold[1] < res.T_min < res.T_max < t_hot[0]
    assert res.T_max - res.T_min > 20.0  # strong circumferential variation
    q_lo, _ = an.cylinder_series_heat_rate([r_i, r_o], [k], h_i, T_g, h_lo, T_sat)
    q_hi, _ = an.cylinder_series_heat_rate([r_i, r_o], [k], h_i, T_g, h_hi, T_sat)
    assert q_lo < res.heat_rate("inner") < q_hi
