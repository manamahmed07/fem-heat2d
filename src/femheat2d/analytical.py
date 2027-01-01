"""Closed-form conduction solutions used as benchmarks and for quick checks.

All functions use SI units and the sign conventions stated in their
docstrings.  They are independent of the finite-element code.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.special import j1, jn_zeros

__all__ = [
    "slab_fixed_convection",
    "slab_generation",
    "hollow_cylinder_temperature",
    "hollow_cylinder_heat_rate",
    "cylinder_series_heat_rate",
    "hollow_sphere_heat_rate",
    "laplace_square_sine",
    "fin_parameter",
    "fin_efficiency_adiabatic_tip",
    "fin_temperature_adiabatic_tip",
    "slab_transient",
    "slab_ramp_centre",
    "cylinder_transient_centre",
    "lumped_capacitance",
]


def slab_fixed_convection(
    x: np.ndarray, L: float, k: float, T_0: float, h: float, T_inf: float
) -> tuple[np.ndarray, float]:
    """Plane wall, ``T(0) = T_0``, convection ``(h, T_inf)`` at ``x = L``.

    Returns ``(T(x), q)`` with the heat flux in the +x direction [W/m^2]::

        q = (T_0 - T_inf) / (L/k + 1/h),      T(x) = T_0 - q x / k
    """
    q = (T_0 - T_inf) / (L / k + 1.0 / h)
    return T_0 - q * np.asarray(x, dtype=float) / k, q


def slab_generation(x: np.ndarray, L: float, k: float, q_gen: float, T_s: float) -> np.ndarray:
    """Plane wall of half-thickness ``L`` with uniform generation, faces at ``T_s``.

    ``x`` is measured from the mid-plane::

        T(x) = T_s + q_gen (L^2 - x^2) / (2 k),   T_max - T_s = q_gen L^2 / (2 k)
    """
    return T_s + q_gen * (L**2 - np.asarray(x, dtype=float) ** 2) / (2.0 * k)


def hollow_cylinder_temperature(
    r: np.ndarray, r_i: float, r_o: float, T_i: float, T_o: float
) -> np.ndarray:
    """Steady radial temperature in a hollow cylinder with fixed surface temperatures.

    ``T(r) = T_i + (T_o - T_i) ln(r/r_i) / ln(r_o/r_i)``
    """
    return T_i + (T_o - T_i) * np.log(np.asarray(r, dtype=float) / r_i) / np.log(r_o / r_i)


def hollow_cylinder_heat_rate(k: float, r_i: float, r_o: float, T_i: float, T_o: float) -> float:
    """Radially outward heat rate per unit length [W/m]:

    ``q' = 2 pi k (T_i - T_o) / ln(r_o/r_i)``
    """
    return 2.0 * np.pi * k * (T_i - T_o) / np.log(r_o / r_i)


def cylinder_series_heat_rate(
    radii: Sequence[float],
    conductivities: Sequence[float],
    h_i: float,
    T_inf_i: float,
    h_o: float,
    T_inf_o: float,
) -> tuple[float, np.ndarray]:
    """Multi-layer tube with convection on both sides (series resistances).

    Parameters
    ----------
    radii:
        ``[r_0, r_1, ..., r_n]`` layer boundaries from the inside out [m].
    conductivities:
        ``[k_1, ..., k_n]`` of the layers [W/(m K)].

    Returns
    -------
    (q', T_surfaces)
        ``q'`` is the outward heat rate per unit length [W/m],

            q' = (T_inf_i - T_inf_o) /
                 (1/(2 pi r_0 h_i) + sum_j ln(r_j/r_{j-1})/(2 pi k_j) + 1/(2 pi r_n h_o))

        and ``T_surfaces`` the temperatures at the radii in ``radii``.
    """
    radii = np.asarray(radii, dtype=float)
    k = np.asarray(conductivities, dtype=float)
    if len(k) != len(radii) - 1:
        raise ValueError("need one conductivity per layer")
    r_conv_i = 1.0 / (2.0 * np.pi * radii[0] * h_i)
    r_layers = np.log(radii[1:] / radii[:-1]) / (2.0 * np.pi * k)
    r_conv_o = 1.0 / (2.0 * np.pi * radii[-1] * h_o)
    q = (T_inf_i - T_inf_o) / (r_conv_i + r_layers.sum() + r_conv_o)
    temps = T_inf_i - q * (r_conv_i + np.concatenate([[0.0], np.cumsum(r_layers)]))
    return float(q), temps


def hollow_sphere_heat_rate(k: float, r_i: float, r_o: float, T_i: float, T_o: float) -> float:
    """Outward heat rate through a spherical shell [W]:

    ``Q = 4 pi k (T_i - T_o) / (1/r_i - 1/r_o)``
    """
    return 4.0 * np.pi * k * (T_i - T_o) / (1.0 / r_i - 1.0 / r_o)


def laplace_square_sine(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Laplace solution on the unit square, ``T = sin(pi x)`` on ``y = 1``, 0 elsewhere.

    ``T(x, y) = sin(pi x) sinh(pi y) / sinh(pi)``
    """
    return np.sin(np.pi * np.asarray(x)) * np.sinh(np.pi * np.asarray(y)) / np.sinh(np.pi)


def fin_parameter(h: float, k: float, t: float) -> float:
    """Fin parameter of a straight rectangular fin of thickness ``t`` (wide fin):

    ``m = sqrt(2 h / (k t))`` [1/m]
    """
    return float(np.sqrt(2.0 * h / (k * t)))


def fin_efficiency_adiabatic_tip(m: float, L: float) -> float:
    """Efficiency of a straight fin of length ``L`` with adiabatic tip: ``tanh(mL)/(mL)``."""
    return float(np.tanh(m * L) / (m * L))


def fin_temperature_adiabatic_tip(x: np.ndarray, m: float, L: float) -> np.ndarray:
    """Dimensionless excess temperature along a fin with adiabatic tip.

    ``(T - T_inf)/(T_b - T_inf) = cosh(m (L - x)) / cosh(m L)``, ``x`` from the base.
    """
    return np.cosh(m * (L - np.asarray(x, dtype=float))) / np.cosh(m * L)


def slab_transient(xi: np.ndarray | float, Fo: np.ndarray | float, n_terms: int = 200) -> np.ndarray:
    """Plane wall initially at ``T_i`` whose faces are suddenly held at ``T_s``.

    ``xi = x / L`` from the mid-plane (``L`` = half-thickness), ``Fo = alpha t / L^2``::

        (T - T_s)/(T_i - T_s) = sum_{n>=0} 4 (-1)^n / ((2n+1) pi)
                                 exp(-((2n+1) pi / 2)^2 Fo) cos((2n+1) pi xi / 2)

    Returns the dimensionless temperature, broadcast over ``xi`` and ``Fo``.
    The series converges slowly for ``Fo`` close to zero.
    """
    xi = np.asarray(xi, dtype=float)[..., None]
    fo = np.asarray(Fo, dtype=float)[..., None]
    n = np.arange(n_terms)
    lam = (2 * n + 1) * np.pi / 2.0
    terms = 2.0 * (-1.0) ** n / lam * np.exp(-(lam**2) * fo) * np.cos(lam * xi)
    return terms.sum(axis=-1)


def slab_ramp_centre(Fo: np.ndarray | float, n_terms: int = 200) -> np.ndarray:
    """Mid-plane temperature of a slab whose faces rise linearly in time.

    Slab of half-thickness ``L`` initially at zero, faces at ``T_s = b t``.
    Returns ``T_c alpha / (b L^2)`` as a function of ``Fo = alpha t / L^2``::

        T_c alpha/(b L^2) = Fo - 1/2 [1 - (32/pi^3) sum_{n>=0} (-1)^n/(2n+1)^3
                                          exp(-((2n+1) pi/2)^2 Fo)]

    For large ``Fo`` the centre lags the surface by ``b L^2 / (2 alpha)``.
    """
    fo = np.asarray(Fo, dtype=float)[..., None]
    n = np.arange(n_terms)
    lam = (2 * n + 1) * np.pi / 2.0
    series = (32.0 / np.pi**3 * (-1.0) ** n / (2 * n + 1) ** 3 * np.exp(-(lam**2) * fo)).sum(-1)
    return fo[..., 0] - 0.5 * (1.0 - series)


def cylinder_transient_centre(Fo: np.ndarray | float, n_terms: int = 60) -> np.ndarray:
    """Centre-line temperature of a long solid cylinder, surface suddenly at ``T_s``.

    ``Fo = alpha t / R^2``, ``lambda_n`` the positive zeros of ``J_0``::

        (T_c - T_s)/(T_i - T_s) = sum_n 2 / (lambda_n J_1(lambda_n)) exp(-lambda_n^2 Fo)
    """
    fo = np.asarray(Fo, dtype=float)[..., None]
    lam = jn_zeros(0, n_terms)
    return (2.0 / (lam * j1(lam)) * np.exp(-(lam**2) * fo)).sum(axis=-1)


def lumped_capacitance(
    t: np.ndarray, h: float, area: float, rho: float, cp: float, volume: float
) -> np.ndarray:
    """Lumped-capacitance cooling (valid for Biot number << 0.1).

    ``(T - T_inf)/(T_0 - T_inf) = exp(-h A t / (rho c V))``
    """
    return np.exp(-h * area * np.asarray(t, dtype=float) / (rho * cp * volume))
