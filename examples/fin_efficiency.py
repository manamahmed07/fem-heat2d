"""Straight rectangular fin: 2D finite-element solution versus 1D fin theory.

The fin (length L, thickness t, unit depth) is attached to a wall at T_b and
cooled by convection on both faces.  The script reports

* the centre-line temperature profile against cosh(m (L - x)) / cosh(m L),
* the fin efficiency against tanh(mL)/(mL), m = sqrt(2 h / (k t)), for a range
  of film coefficients, which shows where the 1D assumption (small Biot
  number h t / (2 k)) starts to fail,
* the heat rate with a convecting tip against the corrected-length formula.

Run:  python examples/fin_efficiency.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    import femheat2d  # noqa: F401
except ImportError:  # running from a source checkout without installation
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from femheat2d import HeatModel, Material, rectangle_mesh
from femheat2d.analytical import (
    fin_efficiency_adiabatic_tip,
    fin_parameter,
    fin_temperature_adiabatic_tip,
)

L, T_FIN = 0.040, 0.002  # fin length and thickness [m]
K_FIN = 180.0  # aluminium alloy [W/(m K)]
K_STAINLESS = 15.0  # [W/(m K)]
T_BASE, T_INF = 120.0, 25.0  # [degC]
NX, NY = 200, 8
H_VALUES = (10.0, 50.0, 200.0, 1000.0, 5000.0)


def solve_fin(h: float, k: float = K_FIN, convecting_tip: bool = False):
    mesh = rectangle_mesh(L, T_FIN, NX, NY)
    model = HeatModel(mesh, Material(k=k))
    model.add_temperature("left", T_BASE)
    model.add_convection("top", h, T_INF)
    model.add_convection("bottom", h, T_INF)
    if convecting_tip:
        model.add_convection("right", h, T_INF)
    return mesh, model.solve_steady()


def main() -> None:
    print(
        f"Fin L = {L * 1e3:.0f} mm, t = {T_FIN * 1e3:.0f} mm, "
        f"T_b = {T_BASE} degC, T_inf = {T_INF} degC"
    )
    print(f"mesh {NX} x {NY} cells ({2 * NX * NY} triangles)")
    print()

    # ------------------------------------------------------ temperature profile
    h = 50.0
    mesh, res = solve_fin(h)
    m = fin_parameter(h, K_FIN, T_FIN)
    xs = np.linspace(0.0, L, 9)
    centre = res.interpolate(np.column_stack([xs, np.full_like(xs, T_FIN / 2)]))
    exact = T_INF + (T_BASE - T_INF) * fin_temperature_adiabatic_tip(xs, m, L)
    print(
        f"Centre-line temperature, k = {K_FIN} W/m K, h = {h} W/m2K, "
        f"adiabatic tip (mL = {m * L:.3f})"
    )
    print(f"{'x [mm]':>8} {'T_FE [degC]':>12} {'T_1D [degC]':>12} {'diff [K]':>10}")
    for x, a, b in zip(xs, centre, exact):
        print(f"{x * 1e3:8.1f} {a:12.4f} {b:12.4f} {a - b:10.4f}")
    print()

    # ---------------------------------------------- efficiency versus Biot number
    print("Fin efficiency, adiabatic tip: FE (2D) versus tanh(mL)/(mL)")
    print(f"{'k':>7} {'h':>8} {'Bi':>9} {'mL':>7} {'eta_FE':>8} {'eta_1D':>8} {'diff':>7}")
    print(f"{'[W/mK]':>7} {'[W/m2K]':>8} {'[-]':>9} {'[-]':>7} {'[-]':>8} {'[-]':>8} {'[%]':>7}")
    sweep = {}
    for k in (K_FIN, K_STAINLESS):
        for h in H_VALUES:
            _, res = solve_fin(h, k)
            m = fin_parameter(h, k, T_FIN)
            eta_fe = res.heat_rate("left") / (h * 2.0 * L * (T_BASE - T_INF))
            eta_1d = fin_efficiency_adiabatic_tip(m, L)
            biot = h * T_FIN / (2.0 * k)
            sweep[(k, h)] = (biot, eta_fe, eta_1d)
            print(
                f"{k:7.0f} {h:8.0f} {biot:9.5f} {m * L:7.3f} {eta_fe:8.4f} {eta_1d:8.4f} "
                f"{100 * (eta_fe / eta_1d - 1):7.2f}"
            )
            assert res.energy_balance().relative < 1e-9
    print("  Bi = h t / (2 k).  The 1D theory over-predicts the efficiency as Bi grows")
    print("  because it neglects the temperature drop across the fin thickness.")
    print()

    # ------------------------------------------------------------ convecting tip
    h = 50.0
    _, res = solve_fin(h, convecting_tip=True)
    m = fin_parameter(h, K_FIN, T_FIN)
    l_c = L + T_FIN / 2.0
    q_corr = np.sqrt(2.0 * h * K_FIN * T_FIN) * (T_BASE - T_INF) * np.tanh(m * l_c)
    q_fe = res.heat_rate("left")
    print(f"Convecting tip, k = {K_FIN} W/m K, h = {h} W/m2K (per metre of fin depth)")
    print(f"  FE heat rate at the base          : {q_fe:9.3f} W/m")
    print(
        f"  corrected length L_c = L + t/2    : {q_corr:9.3f} W/m  "
        f"({100 * (q_fe / q_corr - 1):+.3f} %)"
    )

    # ------------------------------------------------------------ optional plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for k, marker in ((K_FIN, "o"), (K_STAINLESS, "s")):
        bi = [sweep[(k, h)][0] for h in H_VALUES]
        ratio = [sweep[(k, h)][1] / sweep[(k, h)][2] for h in H_VALUES]
        ax.semilogx(bi, ratio, marker + "-", label=f"k = {k:.0f} W/m K")
    ax.set_xlabel("Biot number h t / (2 k)")
    ax.set_ylabel("eta (2D FE) / eta (1D theory)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fin_efficiency_ratio.png", dpi=150)
    print("\nplot written to examples/output/fin_efficiency_ratio.png")


if __name__ == "__main__":
    main()
