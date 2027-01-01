"""Solver against published measurements and an industry benchmark.

Part 1 -- NAFEMS benchmark T4 (two-dimensional heat transfer with convection).
          A code-verification benchmark, not a measurement.

Part 2 -- Heated slender rods in a wind tunnel (Tomanek and Stutts, 2021/2022,
          Mendeley Data, CC BY 4.0).  Six thermocouples along a 3.175 mm rod
          of stainless steel 304, aluminium 6061-T6 or copper 110, heated at
          one end in a 5 m/s air stream; the files hold the temperature rise
          above ambient every 0.2 s.

          The rod is modelled as an axisymmetric (r, z) body.  The measured
          history of the first thermocouple is imposed at z = 0 and the
          temperatures at the other five thermocouples are predicted, for the
          steady state and for the whole transient, with two parameter sets:

          "independent"  k from the NIST cryogenic-properties curve fit at
                         300 K, h from the Churchill-Bernstein correlation for
                         a cylinder in cross-flow -- nothing is taken from the
                         temperature records except the boundary history;
          "authors"      k and h as estimated by the experimenters themselves
                         from the same records with their 1D model.

No input was adjusted to improve the agreement.  Sources and licences are
listed in data/SOURCES.md.

Run:  python examples/real_case.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import femheat2d  # noqa: F401
except ImportError:  # running from a source checkout without installation
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from femheat2d import HeatModel, Material, rectangle_mesh, rectangle_mesh_from_coords
from femheat2d.correlations import cylinder_crossflow_h

DATA = Path(__file__).resolve().parents[1] / "data"
ROD_DIR = DATA / "tomanek_stutts_2021"
N_STEADY = 20  # samples averaged for the steady state (last 4 s), as the authors do


# --------------------------------------------------------------------------
# Part 1: NAFEMS T4
# --------------------------------------------------------------------------
def nafems_t4(cells_per_0p1m: int) -> float:
    """Temperature [degC] at the target point for a mesh with square cells."""
    spec = json.loads((DATA / "nafems_t4.json").read_text(encoding="utf-8"))
    w, h = spec["width_m"], spec["height_m"]
    mesh = rectangle_mesh(w, h, round(10 * w) * cells_per_0p1m, round(10 * h) * cells_per_0p1m)
    model = HeatModel(mesh, Material(k=spec["conductivity_W_per_mK"]))
    model.add_temperature("bottom", spec["bottom_edge_temperature_degC"])
    for edge in ("right", "top"):
        model.add_convection(
            edge, spec["film_coefficient_W_per_m2K"], spec["ambient_temperature_degC"]
        )
    result = model.solve_steady()
    assert result.energy_balance().relative < 1e-9
    return float(result.interpolate([spec["target_point_m"]])[0])


# --------------------------------------------------------------------------
# Part 2: heated rods
# --------------------------------------------------------------------------
def nist_conductivity(material: str, T_kelvin: float) -> float:
    """Thermal conductivity [W/(m K)] from the transcribed NIST curve fits."""
    fit = json.loads((DATA / "nist_cryogenic_fits.json").read_text(encoding="utf-8"))[material]
    c = fit["coefficients"]
    if fit["form"] == "log10_polynomial":
        x = np.log10(T_kelvin)
        return float(10.0 ** sum(ci * x**i for i, ci in enumerate(c)))
    if fit["form"] == "rational_sqrt":
        s = np.sqrt(T_kelvin)
        num = c["a"] + c["c"] * s + c["e"] * s**2 + c["g"] * s**3 + c["i"] * s**4
        den = 1.0 + c["b"] * s + c["d"] * s**2 + c["f"] * s**3 + c["h"] * s**4
        return float(10.0 ** (num / den))
    raise ValueError(f"unknown fit form {fit['form']}")


@dataclass
class RodRun:
    """One measured run: times [s], temperature rise [K] at six thermocouples."""

    name: str
    material: str
    time: np.ndarray  # (S,)
    rise: np.ndarray  # (S, 6)
    positions: np.ndarray  # (6,) distance from thermocouple 1 [m]
    rho: float
    cp: float
    radius: float
    length: float
    k_nist: float
    h_correlation: float
    k_authors: float
    h_authors: float

    @property
    def steady(self) -> np.ndarray:
        """Mean of the last ``N_STEADY`` samples at each thermocouple [K]."""
        return self.rise[-N_STEADY:].mean(axis=0)

    def parameters(self, which: str) -> tuple[float, float]:
        """Return ``(k, h)`` of the "independent" or the "authors" parameter set."""
        if which == "independent":
            return self.k_nist, self.h_correlation
        if which == "authors":
            return self.k_authors, self.h_authors
        raise ValueError(which)


def load_run(name: str) -> RodRun:
    """Read a measurement file and the transcribed experiment parameters."""
    par = json.loads((ROD_DIR / "parameters.json").read_text(encoding="utf-8"))
    run = par["runs"][name]
    table = np.loadtxt(ROD_DIR / run["file"], delimiter=",", skiprows=1)
    air = par["air_properties_used_by_authors"]
    h_corr = cylinder_crossflow_h(
        par["wind_speed_m_per_s"],
        par["rod_diameter_m"],
        air["rho_kg_per_m3"],
        air["mu_Pa_s"],
        air["k_W_per_mK"],
        air["Pr"],
    )
    return RodRun(
        name=name,
        material=run["material"],
        time=table[:, 0],
        rise=table[:, 1:7],
        positions=np.array(run["thermocouple_positions_m"]),
        rho=run["rho_kg_per_m3"],
        cp=run["cp_J_per_kgK"],
        radius=par["rod_diameter_m"] / 2.0,
        length=par["model_length_m"],
        k_nist=nist_conductivity(run["nist_material"], 300.0),
        h_correlation=h_corr,
        k_authors=run["authors_estimate"]["k_W_per_mK"],
        h_authors=run["authors_estimate"]["h_W_per_m2K"],
    )


def rod_model(run: RodRun, which: str, n_r: int = 2, dz: float = 0.5e-3):
    """Axisymmetric model of the rod in excess temperature (ambient = 0).

    z = 0 is the first thermocouple, where the measured steady temperature
    rise is prescribed; the lateral surface convects with ``h``; the far end
    (z = 0.150 m, as in the authors' model) is adiabatic.
    """
    k, h = run.parameters(which)
    r = np.linspace(0.0, run.radius, n_r + 1)
    z = np.linspace(0.0, run.length, int(round(run.length / dz)) + 1)
    mesh = rectangle_mesh_from_coords(r, z)
    model = HeatModel(mesh, Material(k=k, rho=run.rho, cp=run.cp), axisymmetric=True)
    model.add_temperature("bottom", float(run.steady[0]))
    model.add_convection("right", h, 0.0)
    probes = np.column_stack([np.full(6, run.radius), run.positions])  # rod surface
    return mesh, model, probes


def steady_prediction(run: RodRun, which: str, **mesh_kw) -> np.ndarray:
    """Predicted steady temperature rise [K] at the six thermocouples."""
    _, model, probes = rod_model(run, which, **mesh_kw)
    return model.solve_steady().interpolate(probes)


def transient_prediction(run: RodRun, which: str, dt: float = 0.5, **mesh_kw):
    """Predicted histories [K], shape ``(S, 6)``, and their times ``(S,)``.

    The measured thermocouple-1 history drives the model through
    ``load_factor``; backward Euler with step ``dt``.
    """
    _, model, probes = rod_model(run, which, **mesh_kw)
    base = float(run.steady[0])
    n_steps = int(np.floor(run.time[-1] / dt))
    result = model.solve_transient(
        0.0,
        dt,
        n_steps,
        theta=1.0,
        load_factor=lambda t: float(np.interp(t, run.time, run.rise[:, 0])) / base,
    )
    return result.times, result.interpolate(probes)


def transient_errors(run: RodRun, which: str, **kw) -> tuple[float, float]:
    """RMS and maximum |prediction - measurement| [K] over thermocouples 2-6."""
    times, pred = transient_prediction(run, which, **kw)
    measured = np.column_stack([np.interp(times, run.time, run.rise[:, j]) for j in range(1, 6)])
    diff = pred[:, 1:] - measured
    return float(np.sqrt(np.mean(diff**2))), float(np.abs(diff).max())


def main() -> None:
    # ------------------------------------------------------------------ part 1
    spec = json.loads((DATA / "nafems_t4.json").read_text(encoding="utf-8"))
    target = spec["target_temperature_degC"]
    print("Part 1: NAFEMS benchmark T4 (industry benchmark, not a measurement)")
    print(f"  published target at (0.6 m, 0.2 m): {target:.1f} degC")
    print(f"{'cell size [m]':>14} {'nodes':>7} {'T [degC]':>9} {'T/target':>9}")
    for cells in (1, 2, 4, 8, 16):
        value = nafems_t4(cells)
        nodes = (6 * cells + 1) * (10 * cells + 1)
        print(f"{0.1 / cells:14.5f} {nodes:7d} {value:9.3f} {value / target:9.4f}")
    print()

    # ------------------------------------------------------------------ part 2
    print("Part 2: heated rods in a 5 m/s air stream (Tomanek and Stutts, measured)")
    runs = [load_run(n) for n in ("75ss1", "75al1", "75cu1")]
    print(f"{'run':>6} {'material':>24} {'k_NIST':>7} {'h_corr':>7} {'k_auth':>7} {'h_auth':>7}")
    for run in runs:
        print(
            f"{run.name:>6} {run.material:>24} {run.k_nist:7.1f} {run.h_correlation:7.1f} "
            f"{run.k_authors:7.1f} {run.h_authors:7.1f}"
        )
    print("  k in W/(m K), h in W/(m2 K); k_NIST at 300 K, h_corr Churchill-Bernstein")
    print()

    print("Steady temperature rise above ambient [K] at the thermocouples")
    for run in runs:
        print(f"  {run.name} ({run.material}), positions [mm]: "
              + " ".join(f"{1e3 * x:6.1f}" for x in run.positions))
        measured = run.steady
        print("    measured           : " + " ".join(f"{v:6.2f}" for v in measured))
        for which in ("independent", "authors"):
            pred = steady_prediction(run, which)
            diff = pred - measured
            rms = np.sqrt(np.mean(diff[1:] ** 2))
            print(f"    FE, {which:<11}    : " + " ".join(f"{v:6.2f}" for v in pred)
                  + f"   rms diff {rms:4.2f} K ({100 * rms / measured[0]:.1f} % of TC1)")
    print("  (TC1 is the imposed boundary value)")
    print()

    print("Transient, model driven by the measured TC1 history; difference to")
    print("the measured TC2-TC6 histories over the whole record")
    print(f"{'run':>6} {'duration':>9} {'parameters':>12} {'rms [K]':>8} {'max [K]':>8} {'rms/TC1':>8}")
    for run in runs:
        for which in ("independent", "authors"):
            rms, worst = transient_errors(run, which)
            print(
                f"{run.name:>6} {run.time[-1]:8.0f}s {which:>12} {rms:8.2f} {worst:8.2f} "
                f"{100 * rms / run.steady[0]:7.1f}%"
            )
    print()

    run = runs[0]
    base = steady_prediction(run, "independent")
    fine = steady_prediction(run, "independent", n_r=4, dz=0.25e-3)
    rms_dt, _ = transient_errors(run, "independent", dt=0.25)
    rms_ref, _ = transient_errors(run, "independent")
    print("Numerical checks (75ss1, independent parameters)")
    print(f"  steady prediction, mesh halved    : max change {np.abs(fine - base).max():.4f} K")
    print(f"  transient rms, time step halved   : {rms_ref:.4f} K -> {rms_dt:.4f} K")

    # ------------------------------------------------------------ optional plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), sharey=True)
    for ax, run in zip(axes, runs):
        times, pred = transient_prediction(run, "independent")
        for j in range(6):
            ax.plot(run.time[::10], run.rise[::10, j], ".", color="0.6", markersize=2)
            ax.plot(times, pred[:, j], "-", color="C3" if j else "k", linewidth=1.0)
        ax.set_title(f"{run.name}: {run.material}")
        ax.set_xlabel("time [s]")
    axes[0].set_ylabel("temperature rise above ambient [K]")
    fig.suptitle("Measured (grey) and predicted (red; black = imposed TC1), independent k and h")
    fig.tight_layout()
    fig.savefig(out / "real_case_rods.png", dpi=150)
    print("\nplot written to examples/output/real_case_rods.png")


if __name__ == "__main__":
    main()
