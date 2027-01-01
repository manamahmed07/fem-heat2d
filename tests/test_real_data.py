"""Tests against real, published data committed under data/ (run offline).

* Measured temperature histories of heated rods in a wind tunnel
  (Tomanek and Stutts, Mendeley Data, CC BY 4.0).
* NIST curve fits of measured thermal conductivity.
* NAFEMS benchmark T4 -- an industry benchmark, not a measurement.

See data/SOURCES.md.  The bounds asserted on the comparison with the
measurements are regression bounds slightly above the discrepancies that
were found (listed in the README); no model input was tuned to obtain them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from femheat2d.correlations import churchill_bernstein_nusselt, cylinder_crossflow_h

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

_spec = importlib.util.spec_from_file_location("real_case", ROOT / "examples" / "real_case.py")
real_case = importlib.util.module_from_spec(_spec)
sys.modules["real_case"] = real_case  # dataclasses look the module up by name
_spec.loader.exec_module(real_case)

RUNS = ("75ss1", "75al1", "75cu1")


@pytest.fixture(scope="module")
def runs():
    return {name: real_case.load_run(name) for name in RUNS}


# ------------------------------------------------------------------ the data
def test_measurement_files_are_the_published_ones():
    par = json.loads((DATA / "tomanek_stutts_2021" / "parameters.json").read_text("utf-8"))
    for name in RUNS:
        run = par["runs"][name]
        raw = (DATA / "tomanek_stutts_2021" / run["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == run["sha256"]


def test_measurement_records_are_plausible(runs):
    for run in runs.values():
        assert run.rise.shape[1] == 6 and len(run.time) == len(run.rise) > 1000
        assert np.allclose(np.diff(run.time), 0.2, atol=0.02)  # 5 Hz sampling
        assert np.abs(run.rise[0]).max() < 1.0  # first sample: still at ambient
        steady = run.steady
        assert np.all(np.diff(steady) < 0.0)  # cooler away from the heater
        assert 50.0 < steady[0] < 70.0
        # close to steady at the end: less than 0.5 K change over the last 100 s
        earlier = run.rise[run.time > run.time[-1] - 100.0][:20].mean(axis=0)
        assert np.abs(steady - earlier).max() < 0.5


# ---------------------------------------------------------- property inputs
def test_nist_conductivity_fits():
    """Values of the transcribed NIST fits at 300 K and at 77 K [W/(m K)]."""
    k = real_case.nist_conductivity
    assert k("304_stainless", 300.0) == pytest.approx(15.31, abs=0.01)
    assert k("6061_T6_aluminum", 300.0) == pytest.approx(155.32, abs=0.01)
    assert k("ofhc_copper_rrr50", 300.0) == pytest.approx(392.37, abs=0.01)
    assert k("304_stainless", 77.0) == pytest.approx(7.92, abs=0.01)
    # conductivity of the alloys rises monotonically up to room temperature
    T = np.linspace(20.0, 300.0, 50)
    for material in ("304_stainless", "6061_T6_aluminum"):
        assert np.all(np.diff([k(material, t) for t in T]) > 0.0)


def test_churchill_bernstein_correlation(runs):
    # for Pr -> large the bracket [1 + (0.4/Pr)^(2/3)]^(1/4) tends to one:
    # Nu -> 0.3 + 0.62 Re^0.5 Pr^(1/3) [1 + (Re/282000)^(5/8)]^(4/5)
    high_re_factor = (1.0 + (10.0 / 282000.0) ** 0.625) ** 0.8
    assert churchill_bernstein_nusselt(10.0, 1e6) == pytest.approx(
        0.3 + 0.62 * 10.0**0.5 * 100.0 * high_re_factor, rel=1e-4
    )
    assert churchill_bernstein_nusselt(4000.0, 0.7) > churchill_bernstein_nusselt(1000.0, 0.7)
    with pytest.raises(ValueError):
        churchill_bernstein_nusselt(0.1, 0.7)
    # experiment: Re = 1091, Nu = 16.74, h = 137.2 W/(m2 K)
    h = cylinder_crossflow_h(5.0, 0.003175, 1.23, 1.789e-5, 0.02602, 0.71)
    assert h == pytest.approx(137.2, abs=0.1)
    assert all(run.h_correlation == pytest.approx(h) for run in runs.values())


# ----------------------------------------------------------------- NAFEMS T4
def test_nafems_t4_industry_benchmark():
    """Published target 18.3 degC at (0.6, 0.2); the solver converges to 18.25."""
    target = json.loads((DATA / "nafems_t4.json").read_text("utf-8"))["target_temperature_degC"]
    coarse, medium, fine = (real_case.nafems_t4(c) for c in (2, 4, 8))
    assert fine == pytest.approx(target, rel=5e-3)
    assert fine == pytest.approx(18.25, abs=0.02)
    # monotone convergence, error falling by about four per refinement
    assert coarse < medium < fine
    assert 3.0 < (medium - coarse) / (fine - medium) < 5.0


# --------------------------------------------------- rods: steady and transient
@pytest.mark.parametrize("name", RUNS)
@pytest.mark.parametrize("which, bound", [("independent", 0.05), ("authors", 0.025)])
def test_rod_steady_profile_against_measurement(runs, name, which, bound):
    """Predicted steady temperature rise at thermocouples 2-6.

    Found: rms difference 0.9-4.1 % of the TC1 rise with independent k and h,
    1.0-2.0 % with the experimenters' own estimates.
    """
    run = runs[name]
    measured = run.steady
    predicted = real_case.steady_prediction(run, which)
    assert predicted[0] == pytest.approx(measured[0], abs=1e-9)  # imposed
    assert np.all(np.diff(predicted) < 0.0)
    rms = np.sqrt(np.mean((predicted[1:] - measured[1:]) ** 2))
    assert rms < bound * measured[0]


@pytest.mark.parametrize("name", RUNS)
@pytest.mark.parametrize("which, bound", [("independent", 0.05), ("authors", 0.025)])
def test_rod_transient_against_measurement(runs, name, which, bound):
    """Whole temperature histories at thermocouples 2-6, model driven by TC1."""
    run = runs[name]
    times, predicted = real_case.transient_prediction(run, which)
    measured = np.column_stack([np.interp(times, run.time, run.rise[:, j]) for j in range(6)])
    assert np.allclose(predicted[:, 0], measured[:, 0], atol=1e-9)  # imposed history
    rms = np.sqrt(np.mean((predicted[:, 1:] - measured[:, 1:]) ** 2))
    assert rms < bound * run.steady[0]
    # the end of the transient agrees with the steady solution of the same model
    steady = real_case.steady_prediction(run, which)
    assert np.abs(predicted[-1] - steady).max() < 0.3


def test_rod_prediction_is_mesh_independent(runs):
    run = runs["75ss1"]
    base = real_case.steady_prediction(run, "independent")
    fine = real_case.steady_prediction(run, "independent", n_r=4, dz=0.25e-3)
    assert np.abs(fine - base).max() < 0.01  # K


def test_rod_model_agrees_with_fin_theory(runs):
    """At Bi = h R / k << 1 the axisymmetric FE model reduces to the 1D fin."""
    run = runs["75al1"]
    k, h = run.parameters("independent")
    m = np.sqrt(2.0 * h / (k * run.radius))
    fin = run.steady[0] * np.cosh(m * (run.length - run.positions)) / np.cosh(m * run.length)
    assert np.abs(real_case.steady_prediction(run, "independent") - fin).max() < 0.05
