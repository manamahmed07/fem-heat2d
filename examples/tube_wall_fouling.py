"""Tube wall of a waste-heat evaporator: hot gas inside, boiling fluid outside.

Three questions are answered with a 2D model of the tube cross-section:

1. What heat rate per metre of tube does the clean wall transmit, and what is
   the thermal hoop stress caused by the temperature drop across the metal?
2. How much does a gas-side fouling (soot/ash) layer reduce the heat rate?
3. What happens to the metal temperature if the outside film coefficient
   collapses over the crown of the tube (local vapour blanketing)?  This case
   is not axisymmetric and has no simple hand solution.

All input numbers are illustrative assumptions, not data for a specific unit.

Run:  python examples/tube_wall_fouling.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    import femheat2d  # noqa: F401
except ImportError:  # running from a source checkout without installation
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from femheat2d import HeatModel, Material, annulus_mesh, surface_hoop_stress
from femheat2d.analytical import cylinder_series_heat_rate

# ---------------------------------------------------------------- input data
R_I, R_O = 0.020, 0.024  # tube bore and outer radius [m] (48 x 4 mm tube)
K_STEEL = 45.0  # carbon steel [W/(m K)]
K_FOUL = 0.2  # soot/ash deposit, assumed [W/(m K)]
H_GAS, T_GAS = 150.0, 450.0  # gas side [W/(m^2 K)], [degC]
H_BOIL, T_SAT = 5000.0, 120.0  # boiling side [W/(m^2 K)], [degC]
H_BLANKET = 150.0  # outside coefficient under a vapour blanket, assumed
E_STEEL, ALPHA_STEEL, NU_STEEL = 200e9, 12e-6, 0.3  # [Pa], [1/K], [-]
N_THETA = 144


def solve_tube(fouling_thickness: float, h_outer=H_BOIL):
    """Solve the cross-section; returns (mesh, result)."""
    if fouling_thickness > 0.0:
        mesh = annulus_mesh(R_I - fouling_thickness, R_O, [4, 8], N_THETA, interfaces=[R_I])
        materials = {0: Material(k=K_FOUL), 1: Material(k=K_STEEL)}
    else:
        mesh = annulus_mesh(R_I, R_O, 8, N_THETA)
        materials = {0: Material(k=K_STEEL)}
    model = HeatModel(mesh, materials)
    model.add_convection("inner", H_GAS, T_GAS)
    model.add_convection("outer", h_outer, T_SAT)
    return mesh, model.solve_steady()


def metal_surface_temperatures(mesh, result):
    """Nodal temperatures on the metal bore and on the outer surface."""
    r = np.hypot(*mesh.nodes.T)
    return result.T[np.isclose(r, R_I)], result.T[np.isclose(r, R_O)]


def main() -> None:
    print("Tube 48 x 4 mm (bore 40 mm), carbon steel k = 45 W/m K")
    print("gas 450 degC, 150 W/m2K inside; boiling 120 degC, 5000 W/m2K outside")
    print()

    # ------------------------------------------- 1 and 2: clean versus fouled
    print("Effect of a gas-side fouling layer (k = 0.2 W/m K)")
    print(
        f"{'fouling':>8} {'q_FE':>9} {'q_series':>9} {'diff':>7} {'U_o':>8} "
        f"{'loss':>6} {'T_bore':>7} {'dT_wall':>8} {'hoop_i':>7} {'hoop_o':>7}"
    )
    print(
        f"{'[mm]':>8} {'[W/m]':>9} {'[W/m]':>9} {'[%]':>7} {'[W/m2K]':>8} "
        f"{'[%]':>6} {'[degC]':>7} {'[K]':>8} {'[MPa]':>7} {'[MPa]':>7}"
    )
    q_clean = None
    for delta_mm in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
        delta = delta_mm * 1e-3
        mesh, res = solve_tube(delta)
        q_fe = res.heat_rate("inner")  # W per metre of tube
        if delta > 0.0:
            q_ref, _ = cylinder_series_heat_rate(
                [R_I - delta, R_I, R_O], [K_FOUL, K_STEEL], H_GAS, T_GAS, H_BOIL, T_SAT
            )
        else:
            q_ref, _ = cylinder_series_heat_rate([R_I, R_O], [K_STEEL], H_GAS, T_GAS, H_BOIL, T_SAT)
        q_clean = q_fe if q_clean is None else q_clean
        u_o = q_fe / (2.0 * np.pi * R_O * (T_GAS - T_SAT))
        t_bore, t_outer = metal_surface_temperatures(mesh, res)
        s_i, s_o = surface_hoop_stress(
            R_I, R_O, t_bore.mean(), t_outer.mean(), E_STEEL, ALPHA_STEEL, NU_STEEL
        )
        print(
            f"{delta_mm:8.2f} {q_fe:9.1f} {q_ref:9.1f} {100 * (q_fe / q_ref - 1):7.3f} "
            f"{u_o:8.1f} {100 * (1 - q_fe / q_clean):6.1f} {t_bore.mean():7.2f} "
            f"{t_bore.mean() - t_outer.mean():8.3f} {s_i / 1e6:7.2f} {s_o / 1e6:7.2f}"
        )
        assert res.energy_balance().relative < 1e-9
    print("  q_FE: heat rate per metre of tube; q_series: series-resistance formula;")
    print("  U_o: overall coefficient on the outer area; loss: reduction against clean;")
    print("  T_bore, dT_wall: metal bore temperature and drop across the metal;")
    print("  hoop_i/o: thermal hoop stress at bore/outer surface of the metal (free ends).")
    print()

    # --------------------------------- 3: local loss of the outside coefficient
    print(f"Clean tube, outside coefficient reduced to {H_BLANKET:.0f} W/m2K over a crown arc")
    print(f"{'arc':>6} {'q_FE':>9} {'T_metal,max':>12} {'T_metal,min':>12} {'circumf. dT':>12}")
    print(f"{'[deg]':>6} {'[W/m]':>9} {'[degC]':>12} {'[degC]':>12} {'[K]':>12}")
    fields = {}
    for arc_deg in (0.0, 30.0, 60.0, 90.0, 180.0):
        half = np.radians(arc_deg) / 2.0

        def h_outer(x, y, half=half):
            angle_from_crown = np.abs(np.arctan2(x, y))
            return np.where(angle_from_crown < half, H_BLANKET, H_BOIL)

        mesh, res = solve_tube(0.0, h_outer)
        t_bore, _ = metal_surface_temperatures(mesh, res)
        fields[arc_deg] = (mesh, res)
        print(
            f"{arc_deg:6.0f} {res.heat_rate('inner'):9.1f} {res.T_max:12.2f} "
            f"{res.T_min:12.2f} {t_bore.max() - t_bore.min():12.2f}"
        )
        assert res.energy_balance().relative < 1e-9
    print("  circumf. dT: variation of the bore temperature around the tube.")
    print("  With a non-uniform wall temperature the closed-form hoop-stress estimate")
    print("  no longer applies; a thermo-mechanical analysis would be needed.")

    # ------------------------------------------------------------ optional plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    mesh, res = fields[60.0]
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    tc = ax.tripcolor(
        mesh.nodes[:, 0] * 1e3, mesh.nodes[:, 1] * 1e3, mesh.elements, res.T, shading="gouraud"
    )
    fig.colorbar(tc, ax=ax, label="temperature [degC]")
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("Tube wall, poor outside coefficient over a 60 deg crown arc")
    fig.tight_layout()
    fig.savefig(out / "tube_wall_temperature.png", dpi=150)
    print("\nplot written to examples/output/tube_wall_temperature.png")


if __name__ == "__main__":
    main()
