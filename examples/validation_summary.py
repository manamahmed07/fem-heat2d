"""Print the benchmark table quoted in the README (analytical solutions).

Each line repeats, on the stated mesh, one of the comparisons that the test
suite asserts.  Run:  python examples/validation_summary.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    import femheat2d  # noqa: F401
except ImportError:  # running from a source checkout without installation
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from femheat2d import (
    HeatModel,
    Material,
    annulus_mesh,
    l2_error,
    rectangle_mesh,
    surface_hoop_stress,
    thermal_stress_from_profile,
)
from femheat2d import analytical as an

ROWS: list[tuple[str, str, float, float]] = []


def row(name: str, mesh: str, reference: float, computed: float) -> None:
    ROWS.append((name, mesh, reference, computed))


def main() -> None:
    # 1D slab, fixed temperature / convection
    mesh = rectangle_mesh(0.1, 0.02, 7, 3)
    model = HeatModel(mesh, Material(k=2.0))
    model.add_temperature("left", 100.0)
    model.add_convection("right", 25.0, 20.0)
    res = model.solve_steady()
    t_ex, q = an.slab_fixed_convection(mesh.nodes[:, 0], 0.1, 2.0, 100.0, 25.0, 20.0)
    row("slab T0/convection: heat flux [W/m2]", "7x3", q, res.heat_rate("left") / 0.02)
    row("slab T0/convection: T at x=L [degC]", "7x3", t_ex.min(), res.T_min)

    # hollow cylinder
    r_i, r_o, k = 0.02, 0.03, 15.0
    for n_r, n_t in ((4, 32), (8, 64), (16, 128)):
        mesh = annulus_mesh(r_i, r_o, n_r, n_t)
        model = HeatModel(mesh, Material(k=k))
        model.add_temperature("inner", 300.0)
        model.add_temperature("outer", 100.0)
        res = model.solve_steady()
        row(
            "hollow cylinder, fixed T: q' [W/m]",
            f"{n_r}x{n_t}",
            an.hollow_cylinder_heat_rate(k, r_i, r_o, 300.0, 100.0),
            res.heat_rate("inner"),
        )
    mesh = annulus_mesh(r_i, r_o, 8, 64)
    model = HeatModel(mesh, Material(k=k))
    model.add_convection("inner", 500.0, 300.0)
    model.add_convection("outer", 50.0, 20.0)
    q_ex, _ = an.cylinder_series_heat_rate([r_i, r_o], [k], 500.0, 300.0, 50.0, 20.0)
    row("hollow cylinder, convection both sides: q' [W/m]", "8x64", q_ex,
        model.solve_steady().heat_rate("inner"))

    # Laplace on the unit square
    errors = []
    for n in (8, 16, 32):
        mesh = rectangle_mesh(1.0, 1.0, n, n)
        model = HeatModel(mesh, Material(k=1.0))
        for g in ("left", "right", "bottom"):
            model.add_temperature(g, 0.0)
        model.add_temperature("top", lambda x, y: np.sin(np.pi * x))
        errors.append(l2_error(mesh, model.solve_steady().T, an.laplace_square_sine))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))

    # slab with uniform generation
    L, kg, qg, ts = 0.02, 20.0, 5.0e6, 80.0
    for diag in ("right", "alternate"):
        mesh = rectangle_mesh(2 * L, 0.01, 16, 2, diagonal=diag)
        model = HeatModel(mesh, Material(k=kg))
        model.add_temperature("left", ts)
        model.add_temperature("right", ts)
        model.add_heat_generation(qg)
        res = model.solve_steady()
        row(f"slab, uniform generation: T_max - T_s [K] ({diag})", "16x2",
            qg * L**2 / (2 * kg), res.T_max - ts)

    # fin
    kf, t, lf, h, tb, tinf = 200.0, 0.002, 0.05, 50.0, 100.0, 20.0
    mesh = rectangle_mesh(lf, t, 100, 4)
    model = HeatModel(mesh, Material(k=kf))
    model.add_temperature("left", tb)
    model.add_convection("top", h, tinf)
    model.add_convection("bottom", h, tinf)
    res = model.solve_steady()
    m = an.fin_parameter(h, kf, t)
    row("fin efficiency, adiabatic tip, Bi = 2.5e-4 [-]", "100x4",
        an.fin_efficiency_adiabatic_tip(m, lf), res.heat_rate("left") / (h * 2 * lf * (tb - tinf)))
    balance = res.energy_balance()

    # transient slab
    steel = Material(k=40.0, rho=7800.0, cp=500.0)
    lh = 0.05
    mesh = rectangle_mesh(2 * lh, 0.01, 40, 2)
    model = HeatModel(mesh, steel)
    model.add_temperature("left", 20.0)
    model.add_temperature("right", 20.0)
    dt = 0.3 * lh**2 / steel.diffusivity / 300
    for label, theta, lumped in (("backward Euler", 1.0, False), ("backward Euler, lumped", 1.0, True),
                                 ("Crank-Nicolson", 0.5, False)):
        tr = model.solve_transient(200.0, dt, 300, theta=theta, lumped_mass=lumped)
        mid = (tr.interpolate([[lh, 0.005]])[:, 0] - 20.0) / 180.0
        for fo, i in ((0.1, 100), (0.3, 300)):
            row(f"transient slab, mid-plane theta, Fo={fo} ({label})", "40x2, dFo=0.001",
                float(an.slab_transient(0.0, fo)), mid[i])

    # axisymmetric
    mesh = rectangle_mesh(r_o - r_i, 0.05, 8, 40, origin=(r_i, 0.0))
    model = HeatModel(mesh, Material(k=k), axisymmetric=True)
    model.add_temperature("left", 300.0)
    model.add_temperature("right", 100.0)
    row("axisymmetric hollow cylinder: Q [W]", "8x40",
        an.hollow_cylinder_heat_rate(k, r_i, r_o, 300.0, 100.0) * 0.05,
        model.solve_steady().heat_rate("left"))
    mesh = annulus_mesh(0.05, 0.10, 16, 64, theta_start=-np.pi / 2, theta_end=np.pi / 2)
    model = HeatModel(mesh, Material(k=2.0), axisymmetric=True)
    model.add_temperature("inner", 200.0)
    model.add_temperature("outer", 50.0)
    row("axisymmetric hollow sphere: Q [W]", "16x64",
        an.hollow_sphere_heat_rate(2.0, 0.05, 0.10, 200.0, 50.0),
        model.solve_steady().heat_rate("inner"))
    rc = 0.02
    mesh = rectangle_mesh(rc, 0.002, 40, 2)
    model = HeatModel(mesh, steel, axisymmetric=True)
    model.add_temperature("right", 20.0)
    tr = model.solve_transient(200.0, 0.3 * rc**2 / steel.diffusivity / 300, 300, theta=0.5)
    centre = (tr.interpolate([[0.0, 0.001]])[:, 0] - 20.0) / 180.0
    for fo, i in ((0.1, 100), (0.3, 300)):
        row(f"transient cylinder, centre theta, Fo={fo} (Crank-Nicolson)", "40x2, dFo=0.001",
            float(an.cylinder_transient_centre(fo)), centre[i])

    # thermal stress from an FE profile
    a, b = 0.020, 0.030
    mesh = annulus_mesh(a, b, 40, 16, theta_start=0.0, theta_end=np.pi / 8)
    model = HeatModel(mesh, Material(k=45.0))
    model.add_temperature("inner", 350.0)
    model.add_temperature("outer", 150.0)
    res = model.solve_steady()
    nodes = mesh.boundary_nodes("theta_start")
    order = np.argsort(mesh.nodes[nodes, 0])
    num = thermal_stress_from_profile(
        mesh.nodes[nodes, 0][order], res.T[nodes][order], 200e9, 12e-6, 0.3
    )
    s_i, s_o = surface_hoop_stress(a, b, 350.0, 150.0, 200e9, 12e-6, 0.3)
    row("hoop stress at bore from FE profile [MPa]", "40x16 sector", s_i / 1e6,
        num.sigma_theta[0] / 1e6)
    row("hoop stress at outer surface from FE profile [MPa]", "40x16 sector", s_o / 1e6,
        num.sigma_theta[-1] / 1e6)

    print(f"{'benchmark':<66} {'mesh':>16} {'reference':>12} {'computed':>12} {'error':>10}")
    for name, mesh_label, ref, val in ROWS:
        print(f"{name:<66} {mesh_label:>16} {ref:12.5g} {val:12.5g} {100 * (val / ref - 1):9.4f}%")
    print()
    print("Laplace on the unit square, T = sin(pi x) on the top edge:")
    print("  L2 errors on 8x8, 16x16, 32x32 cells: " + ", ".join(f"{e:.3e}" for e in errors))
    print("  observed orders: " + ", ".join(f"{o:.3f}" for o in orders))
    print(f"Energy balance of the fin case: residual {balance.residual:.2e} W "
          f"(relative {balance.relative:.1e})")


if __name__ == "__main__":
    main()
