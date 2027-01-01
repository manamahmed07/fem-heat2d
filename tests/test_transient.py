"""Transient conduction: Fourier-series benchmark, stability, consistency."""

import numpy as np
import pytest

from femheat2d import HeatModel, Material, rectangle_mesh
from femheat2d import analytical as an

STEEL = Material(k=40.0, rho=7800.0, cp=500.0)
L_HALF = 0.05  # slab half-thickness [m]
T_INIT, T_SURF = 200.0, 20.0


def _slab_model(nx=40):
    mesh = rectangle_mesh(2 * L_HALF, 0.01, nx, 2)
    model = HeatModel(mesh, STEEL)
    model.add_temperature("left", T_SURF)
    model.add_temperature("right", T_SURF)
    return mesh, model


@pytest.mark.parametrize(
    "theta, lumped",
    [(1.0, False), (1.0, True), (0.5, False), (0.5, True)],
    ids=["BE-consistent", "BE-lumped", "CN-consistent", "CN-lumped"],
)
def test_slab_sudden_surface_temperature_fourier_series(theta, lumped):
    """Mid-plane temperature at Fo = 0.1 and 0.3 within 1 % of the series solution."""
    mesh, model = _slab_model(40)
    alpha = STEEL.diffusivity
    n_steps = 300  # dFo = 0.001
    dt = 0.3 * L_HALF**2 / alpha / n_steps
    res = model.solve_transient(T_INIT, dt, n_steps, theta=theta, lumped_mass=lumped)
    mid = res.interpolate([[L_HALF, 0.005]])[:, 0]
    fo = res.times * alpha / L_HALF**2
    for target in (0.1, 0.3):
        i = int(np.argmin(np.abs(fo - target)))
        assert fo[i] == pytest.approx(target, rel=1e-9)
        theta_fe = (mid[i] - T_SURF) / (T_INIT - T_SURF)
        theta_exact = float(an.slab_transient(0.0, target))
        assert theta_fe == pytest.approx(theta_exact, rel=2.5e-3)  # requirement: 1 %


def test_fourier_series_reference_values():
    """Independent check of the series: one-term approximation for Fo > 0.2."""
    one_term = 4.0 / np.pi * np.exp(-((np.pi / 2) ** 2) * 0.3)
    assert float(an.slab_transient(0.0, 0.3)) == pytest.approx(one_term, rel=1e-3)
    assert float(an.slab_transient(0.0, 1e-4, n_terms=2000)) == pytest.approx(1.0, abs=1e-6)
    assert float(an.slab_transient(1.0, 0.2)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("lumped", [False, True])
def test_backward_euler_is_unconditionally_stable(lumped):
    """No growth for time steps up to 1e6 times the explicit stability limit."""
    mesh, model = _slab_model(40)
    alpha = STEEL.diffusivity
    dx = 2 * L_HALF / 40
    dt_explicit = dx**2 / (4.0 * alpha)  # order of the forward-Euler limit
    m = model.mass_matrix(lumped=lumped)
    for factor in (1.0, 1e2, 1e4, 1e6):
        res = model.solve_transient(T_INIT, factor * dt_explicit, 40, lumped_mass=lumped)
        d = res.T - T_SURF
        norm = np.sqrt(np.einsum("si,si->s", d, (m @ d.T).T))
        assert np.all(np.isfinite(res.T))
        assert np.all(np.diff(norm) <= 1e-12 * norm[0])  # energy norm never grows
        if lumped:  # discrete maximum principle on this non-obtuse mesh
            assert res.T.max() <= T_INIT + 1e-9 and res.T.min() >= T_SURF - 1e-9
    # the largest step lands on the steady state (uniform T_SURF) at once
    assert np.abs(res.T_final - T_SURF).max() < 1e-3


def test_explicit_scheme_blows_up_above_its_limit():
    """Contrast case showing the stability test is meaningful."""
    mesh, model = _slab_model(40)
    dx = 2 * L_HALF / 40
    dt = 5.0 * dx**2 / (4.0 * STEEL.diffusivity)
    res = model.solve_transient(T_INIT, dt, 60, theta=0.0, lumped_mass=True)
    assert np.abs(res.T_final).max() > 1e6


def _mixed_model():
    mesh = rectangle_mesh(0.06, 0.02, 12, 4)
    model = HeatModel(mesh, Material(k=15.0, rho=8000.0, cp=480.0))
    model.add_temperature("left", 150.0)
    model.add_convection("top", 120.0, 25.0)
    model.add_convection("right", 60.0, 25.0)
    model.add_heat_flux("bottom", 3000.0)
    model.add_heat_generation(2.0e5)
    return mesh, model


@pytest.mark.parametrize("theta, lumped", [(1.0, False), (1.0, True), (0.5, False)])
def test_transient_reaches_the_steady_solution(theta, lumped):
    mesh, model = _mixed_model()
    steady = model.solve_steady()
    # time constant ~ L^2 / alpha = 0.06^2 / 3.9e-6 ~ 920 s; run for ~ 50 of them
    res = model.solve_transient(25.0, 50.0, 1000, theta=theta, lumped_mass=lumped, save_every=100)
    assert np.abs(res.T_final - steady.T).max() < 1e-8 * np.abs(steady.T).max()
    assert res.heat_rate("top") == pytest.approx(steady.heat_rate("top"), rel=1e-9)
    assert res.times[-1] == pytest.approx(50000.0)
    assert len(res.times) == 11


@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_discrete_energy_conservation(theta):
    """(E^{n+1} - E^n)/dt = theta Q^{n+1} + (1 - theta) Q^n for the theta scheme."""
    mesh = rectangle_mesh(0.06, 0.02, 12, 4)
    model = HeatModel(mesh, Material(k=15.0, rho=8000.0, cp=480.0))
    model.add_convection("top", 120.0, 25.0)
    model.add_convection("right", lambda x, y: 60.0 + 1000.0 * y, 400.0)
    model.add_heat_flux("bottom", 3000.0)
    model.add_heat_generation(2.0e5)
    dt = 7.0
    res = model.solve_transient(lambda x, y: 100.0 + 500.0 * x, dt, 25, theta=theta)
    energy = res.stored_energy()
    rate = np.array(
        [
            sum(res.heat_rate(g, i) for g in ("top", "right", "bottom", "left"))
            + model.generation_rate()
            for i in range(len(res.times))
        ]
    )
    lhs = np.diff(energy) / dt
    rhs = theta * rate[1:] + (1.0 - theta) * rate[:-1]
    assert np.allclose(lhs, rhs, rtol=1e-9, atol=1e-9 * np.abs(rhs).max())


def test_temporal_convergence_orders():
    """Backward Euler is first order, Crank-Nicolson second order in dt.

    Smooth initial field sin(pi x / W) with both faces at 0; the reference is
    the solution of the *spatially discrete* system with a very small
    Crank-Nicolson step, so only the time error is measured.  Crank-Nicolson
    reaches its asymptotic order only once dt is small enough to damp the
    highest mesh modes (its amplification factor tends to -1 for large dt),
    hence the finer steps used for it.
    """
    W = 0.1
    mesh = rectangle_mesh(W, 0.01, 20, 1)
    model = HeatModel(mesh, STEEL)
    model.add_temperature("left", 0.0)
    model.add_temperature("right", 0.0)
    t0 = lambda x, y: np.sin(np.pi * x / W)  # noqa: E731
    t_end = 0.2 * W**2 / STEEL.diffusivity
    ref = model.solve_transient(t0, t_end / 8192, 8192, theta=0.5, save_every=8192).T_final
    orders = {}
    for theta, steps in ((1.0, (8, 16, 32, 64)), (0.5, (64, 128, 256))):
        err = []
        for n in steps:
            sol = model.solve_transient(t0, t_end / n, n, theta=theta, save_every=n).T_final
            err.append(np.abs(sol - ref).max())
        orders[theta] = np.log2(np.array(err[:-1]) / np.array(err[1:]))
    assert np.all(np.abs(orders[1.0] - 1.0) < 0.05), orders
    assert np.all(np.abs(orders[0.5] - 2.0) < 0.05), orders
    # and the fine reference agrees with the PDE solution exp(-alpha pi^2 t / W^2)
    decay = np.exp(-STEEL.diffusivity * np.pi**2 * t_end / W**2)
    assert np.abs(ref - decay * t0(*mesh.nodes.T)).max() < 2e-3


def test_lumped_capacitance_cooling():
    """Small-Biot body: T follows exp(-h A t / (rho c V)) (Bi = 1.25e-3)."""
    a = 0.01
    mat = Material(k=200.0, rho=2700.0, cp=900.0)
    mesh = rectangle_mesh(a, a, 6, 6)
    model = HeatModel(mesh, mat)
    h, T_inf, T0 = 50.0, 20.0, 300.0
    for g in ("left", "right", "bottom", "top"):
        model.add_convection(g, h, T_inf)
    tau = mat.rho * mat.cp * a * a / (h * 4 * a)
    res = model.solve_transient(T0, tau / 200, 400, theta=0.5)
    mean = (res.T.mean(axis=1) - T_inf) / (T0 - T_inf)
    exact = an.lumped_capacitance(res.times, h, 4 * a, mat.rho, mat.cp, a * a)
    assert np.abs(mean - exact).max() < 2e-3


def test_load_factor_surface_temperature_ramp():
    """Faces rising as T_s = b t: centre temperature against the series solution.

    Temperatures are compared in units of b L^2 / alpha, the natural scale of
    the problem (the centre finally lags the surface by half of it).  The
    error must be small on that scale and fall at second order with the mesh.
    """
    alpha = STEEL.diffusivity
    t_end = 2.0 * L_HALF**2 / alpha
    scale = T_SURF * L_HALF**2 / alpha  # the prescribed value T_SURF acts as the rate b
    n_steps = 400
    errors = []
    for nx in (40, 80):
        mesh, model = _slab_model(nx)
        res = model.solve_transient(
            0.0, t_end / n_steps, n_steps, theta=0.5, load_factor=lambda t: t
        )
        centre = res.interpolate([[L_HALF, 0.005]])[:, 0] / scale
        exact = an.slab_ramp_centre(res.times * alpha / L_HALF**2)
        errors.append(np.abs(centre - exact).max())
        assert np.allclose(res.T[:, mesh.boundary_nodes("left")], (T_SURF * res.times)[:, None])
    assert errors[0] < 1.5e-4  # 0.03 % of the final lag of 0.5
    assert errors[0] / errors[1] > 3.5
    # lag of the centre behind the surface (surface value = Fo in these units):
    # 0.4963 at Fo = 2, tending to 1/2, i.e. b L^2 / (2 alpha)
    assert 2.0 - centre[-1] == pytest.approx(2.0 - float(an.slab_ramp_centre(2.0)), rel=1e-4)
    assert 20.0 - float(an.slab_ramp_centre(20.0)) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize("theta, lumped", [(0.5, False), (1.0, True)])
def test_load_factor_gradual_ambient_change(theta, lumped):
    """Small-Biot body with T_inf(t) = T_a (1 - exp(-a t)):
    T/T_a = 1 - exp(-a t)/(1 - a tau) + a tau exp(-t/tau)/(1 - a tau)."""
    side = 0.01
    mat = Material(k=200.0, rho=2700.0, cp=900.0)
    mesh = rectangle_mesh(side, side, 6, 6)
    model = HeatModel(mesh, mat)
    h, T_a = 50.0, 80.0
    for g in ("left", "right", "bottom", "top"):
        model.add_convection(g, h, T_a)
    tau = mat.rho * mat.cp * side / (4 * h)
    a = 2.5 / tau
    n_steps = 2000 if theta == 1.0 else 400
    res = model.solve_transient(
        0.0, 3 * tau / n_steps, n_steps, theta=theta, lumped_mass=lumped,
        load_factor=lambda t: 1.0 - np.exp(-a * t),
    )
    t = res.times
    exact = 1 - np.exp(-a * t) / (1 - a * tau) + a * tau * np.exp(-t / tau) / (1 - a * tau)
    assert np.abs(res.T.mean(axis=1) / T_a - exact).max() < 2e-3


def test_constant_load_factor_equals_default():
    mesh, model = _mixed_model()
    ref = model.solve_transient(25.0, 20.0, 30, theta=0.5)
    same = model.solve_transient(25.0, 20.0, 30, theta=0.5, load_factor=lambda t: 1.0)
    assert np.array_equal(ref.T, same.T)


def test_transient_input_validation():
    mesh, model = _slab_model(4)
    with pytest.raises(ValueError):
        model.solve_transient(0.0, -1.0, 5)
    with pytest.raises(ValueError):
        model.solve_transient(0.0, 1.0, 5, theta=1.5)
    with pytest.raises(ValueError):
        model.solve_transient(np.zeros(3), 1.0, 5)
    no_capacity = HeatModel(mesh, Material(k=1.0))
    with pytest.raises(ValueError):
        no_capacity.solve_transient(0.0, 1.0, 5)
