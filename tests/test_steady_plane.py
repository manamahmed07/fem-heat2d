"""Steady plane conduction against textbook solutions."""

import numpy as np
import pytest

from femheat2d import (
    HeatModel,
    Material,
    l2_error,
    rectangle_mesh,
    rectangle_mesh_from_coords,
)
from femheat2d import analytical as an


def test_slab_fixed_temperature_and_convection_is_exact():
    """1D slab: T(0) = T0, convection at x = L.  Linear elements are exact."""
    L, H, k, T0, h, T_inf = 0.1, 0.02, 2.0, 100.0, 25.0, 20.0
    mesh = rectangle_mesh(L, H, 7, 3)
    model = HeatModel(mesh, Material(k=k))
    model.add_temperature("left", T0)
    model.add_convection("right", h, T_inf)
    res = model.solve_steady()

    T_exact, q = an.slab_fixed_convection(mesh.nodes[:, 0], L, k, T0, h, T_inf)
    assert np.abs(res.T - T_exact).max() / (T0 - T_inf) < 1e-10
    assert np.allclose(res.element_flux(), [q, 0.0], rtol=1e-10, atol=1e-8)
    assert res.heat_rate("left") / H == pytest.approx(q, rel=1e-10)
    assert res.heat_rate("right") / H == pytest.approx(-q, rel=1e-10)
    assert res.heat_rate("top") == 0.0 and res.heat_rate("bottom") == 0.0
    assert model.heat_rate_from_gradient(res.T, "left") / H == pytest.approx(q, rel=1e-10)
    assert res.T_max == pytest.approx(T0) and res.T_min == pytest.approx(T0 - q * L / k)


def test_slab_prescribed_flux_and_thickness_scaling():
    """Flux q_in at x = 0, fixed temperature at x = L: T(0) = T_L + q L / k."""
    L, H, k, q_in, T_L, t = 0.05, 0.01, 0.8, 1500.0, 30.0, 0.25
    mesh = rectangle_mesh(L, H, 5, 2)
    model = HeatModel(mesh, Material(k=k), thickness=t)
    model.add_heat_flux("left", q_in)
    model.add_temperature("right", T_L)
    res = model.solve_steady()
    assert np.allclose(res.T, T_L + q_in * (L - mesh.nodes[:, 0]) / k, rtol=1e-11)
    assert res.heat_rate("left") == pytest.approx(q_in * H * t, rel=1e-12)
    assert res.heat_rate("right") == pytest.approx(-q_in * H * t, rel=1e-10)
    assert res.energy_balance().relative < 1e-10


def test_composite_wall_series_resistance():
    """Two layers in series with convection on both faces (multi-material)."""
    L1, L2, k1, k2 = 0.02, 0.08, 45.0, 0.05  # steel plate + insulation
    h1, T1, h2, T2 = 200.0, 300.0, 10.0, 25.0
    x = np.concatenate([np.linspace(0.0, L1, 4), np.linspace(L1, L1 + L2, 7)[1:]])
    mesh = rectangle_mesh_from_coords(x, np.linspace(0.0, 0.03, 3))
    mesh.set_regions(lambda xc, yc: (xc > L1).astype(int))
    model = HeatModel(mesh, {0: Material(k=k1), 1: Material(k=k2)})
    model.add_convection("left", h1, T1)
    model.add_convection("right", h2, T2)
    res = model.solve_steady()

    q = (T1 - T2) / (1 / h1 + L1 / k1 + L2 / k2 + 1 / h2)
    assert res.heat_rate("left") / 0.03 == pytest.approx(q, rel=1e-10)
    interface = np.isclose(mesh.nodes[:, 0], L1)
    assert np.allclose(res.T[interface], T1 - q * (1 / h1 + L1 / k1), rtol=1e-10)
    flux = res.element_flux()
    assert np.allclose(flux[:, 0], q, rtol=1e-9)  # same flux in both materials
    with pytest.raises(ValueError):
        HeatModel(mesh, {0: Material(k=k1)})  # region 1 has no material


def test_slab_uniform_generation():
    """T_max - T_s = q L^2 / (2 k), L = half-thickness.

    With a uniform diagonal direction the nodal values are exact (as for 1D
    linear elements); the union-jack pattern converges at second order.
    """
    L, k, q, T_s, H = 0.02, 20.0, 5.0e6, 80.0, 0.01
    rise_exact = q * L**2 / (2.0 * k)

    def solve(nx, diagonal):
        mesh = rectangle_mesh(2 * L, H, nx, 2, diagonal=diagonal)
        model = HeatModel(mesh, Material(k=k))
        model.add_temperature("left", T_s)
        model.add_temperature("right", T_s)
        model.add_heat_generation(q)
        res = model.solve_steady()
        bal = res.energy_balance()
        assert bal.generation == pytest.approx(q * 2 * L * H, rel=1e-12)
        assert res.heat_rate("left") + res.heat_rate("right") == pytest.approx(
            -bal.generation, rel=1e-10
        )
        assert bal.relative < 1e-10
        profile = an.slab_generation(mesh.nodes[:, 0] - L, L, k, q, T_s)
        return res, np.abs(res.T - profile).max() / rise_exact

    res, err = solve(16, "right")
    assert (res.T_max - T_s) == pytest.approx(rise_exact, rel=1e-10)
    assert err < 1e-10
    assert res.heat_rate("left") == pytest.approx(-q * L * H, rel=1e-10)

    errors = [solve(nx, "alternate")[1] for nx in (16, 32, 64)]
    assert errors[0] < 5e-3 and errors[2] < 5e-4
    assert np.all(np.log2(np.array(errors[:-1]) / np.array(errors[1:])) > 1.5)


def test_generation_restricted_to_one_region():
    mesh = rectangle_mesh(1.0, 1.0, 4, 4)
    mesh.set_regions(lambda xc, yc: (xc > 0.5).astype(int))
    model = HeatModel(mesh, Material(k=1.0), thickness=2.0)
    model.add_heat_generation(10.0, region=1)
    model.add_heat_generation(lambda x, y: 0.0 * x + 3.0)
    assert model.generation_rate() == pytest.approx(2.0 * (10.0 * 0.5 + 3.0 * 1.0))


def test_laplace_unit_square_second_order_convergence():
    """T = sin(pi x) on the top edge, 0 elsewhere: L2 error order ~ 2."""
    errors = []
    for n in (8, 16, 32):
        mesh = rectangle_mesh(1.0, 1.0, n, n)
        model = HeatModel(mesh, Material(k=1.0))
        for group in ("left", "right", "bottom"):
            model.add_temperature(group, 0.0)
        model.add_temperature("top", lambda x, y: np.sin(np.pi * x))
        res = model.solve_steady()
        errors.append(l2_error(mesh, res.T, an.laplace_square_sine))
        assert res.energy_balance().relative < 1e-10
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert errors[-1] < 4e-4
    assert np.all(np.abs(orders - 2.0) < 0.05), orders

    # heat rates per side converge to the analytical values (k = 1, unit depth):
    #   bottom: -2 / sinh(pi);  left = right: -(cosh(pi) - 1) / sinh(pi)
    # (the top value is their negative sum by the exact discrete balance)
    rates = res.heat_rates()
    assert rates["bottom"] == pytest.approx(-2.0 / np.sinh(np.pi), rel=5e-3)
    side = -(np.cosh(np.pi) - 1.0) / np.sinh(np.pi)
    assert rates["left"] == pytest.approx(rates["right"], rel=1e-12)
    assert rates["left"] == pytest.approx(side, rel=0.03)


@pytest.mark.parametrize("nx, ny", [(25, 2), (100, 4)])
def test_straight_fin_adiabatic_tip(nx, ny):
    """Fin efficiency tanh(mL)/(mL), m = sqrt(2h/(k t)), at Bi = 2.5e-4."""
    k, t, L, h, T_b, T_inf = 200.0, 0.002, 0.05, 50.0, 100.0, 20.0
    mesh = rectangle_mesh(L, t, nx, ny)
    model = HeatModel(mesh, Material(k=k))
    model.add_temperature("left", T_b)
    model.add_convection("top", h, T_inf)
    model.add_convection("bottom", h, T_inf)
    res = model.solve_steady()

    m = an.fin_parameter(h, k, t)
    eta_exact = an.fin_efficiency_adiabatic_tip(m, L)
    eta = res.heat_rate("left") / (h * 2.0 * L * (T_b - T_inf))
    assert eta == pytest.approx(eta_exact, rel=1e-3)  # requirement: 1 %

    xs = np.linspace(0.0, L, 11)
    centre = res.interpolate(np.column_stack([xs, np.full_like(xs, t / 2)]))
    theta = (centre - T_inf) / (T_b - T_inf)
    assert np.abs(theta - an.fin_temperature_adiabatic_tip(xs, m, L)).max() < 1e-3
    # heat entering at the base leaves through the two convecting faces
    assert res.heat_rate("top") + res.heat_rate("bottom") == pytest.approx(
        -res.heat_rate("left"), rel=1e-10
    )


def test_energy_balance_mixed_conditions_and_generation():
    """sum(boundary heat rates) + generation = 0 to round-off, all BC types."""
    mesh = rectangle_mesh(0.3, 0.2, 12, 9)
    mesh.set_regions(lambda xc, yc: (yc > 0.1).astype(int))
    model = HeatModel(mesh, {0: Material(k=3.0), 1: Material(k=0.4)})
    model.add_temperature("left", lambda x, y: 50.0 + 100.0 * y)
    model.add_heat_flux("bottom", lambda x, y: 2000.0 * x)
    model.add_convection("right", 40.0, 15.0)
    model.add_convection("top", lambda x, y: 10.0 + 50.0 * x, lambda x, y: 5.0 + 20.0 * x)
    model.add_heat_generation(1.0e4, region=0)
    res = model.solve_steady()
    bal = res.energy_balance()
    assert bal.generation == pytest.approx(1.0e4 * 0.3 * 0.1)
    assert bal.boundary["bottom"] == pytest.approx(2000.0 * 0.3**2 / 2.0)
    assert abs(bal.residual) < 1e-9 * max(abs(v) for v in bal.boundary.values())
    assert bal.relative < 1e-10
    # free nodes carry no residual
    fixed, _ = model.dirichlet_dofs()
    free = np.setdiff1d(np.arange(mesh.n_nodes), fixed)
    assert np.abs(res.nodal_reactions()[free]).max() < 1e-9


def test_steady_problem_without_reference_temperature_is_rejected():
    model = HeatModel(rectangle_mesh(1.0, 1.0, 2, 2), Material(k=1.0))
    model.add_heat_flux("left", 10.0)
    with pytest.raises(ValueError):
        model.solve_steady()
    with pytest.raises(KeyError):
        model.add_temperature("nowhere", 0.0)
