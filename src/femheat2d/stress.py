"""Thermal stress in a tube wall from its radial temperature distribution.

This module is *not* a finite-element stress solver.  It evaluates the
classical closed-form thermoelastic solution for a long hollow circular
cylinder whose temperature depends on the radius only (Timoshenko & Goodier,
*Theory of Elasticity*, thermal stress in a long circular cylinder; Boley &
Weiner, *Theory of Thermal Stresses*).

With inner radius ``a``, outer radius ``b``, Young's modulus ``E``, Poisson's
ratio ``nu``, linear expansion coefficient ``alpha`` and

    I(r) = int_a^r T(rho) rho d rho ,

the stresses for traction-free cylindrical surfaces and zero net axial force
("free ends", generalised plane strain) are::

    sigma_r     = E alpha/(1-nu) [ (r^2 - a^2)/(r^2 (b^2 - a^2)) I(b) - I(r)/r^2 ]
    sigma_theta = E alpha/(1-nu) [ (r^2 + a^2)/(r^2 (b^2 - a^2)) I(b) + I(r)/r^2 - T(r) ]
    sigma_z     = E alpha/(1-nu) [ 2 I(b)/(b^2 - a^2) - T(r) ] = sigma_r + sigma_theta

For the steady logarithmic profile of a wall with inner temperature ``T_i``
and outer temperature ``T_o`` (``dT = T_i - T_o``, ``C = E alpha dT /
(2 (1-nu) ln(b/a))``) they reduce to::

    sigma_r     = C [ -ln(b/r) - a^2/(b^2-a^2) (1 - b^2/r^2) ln(b/a) ]
    sigma_theta = C [ 1 - ln(b/r) - a^2/(b^2-a^2) (1 + b^2/r^2) ln(b/a) ]
    sigma_z     = C [ 1 - 2 ln(b/r) - 2 a^2/(b^2-a^2) ln(b/a) ]

so that the hoop stress at the surfaces is::

    sigma_theta(a) = C [ 1 - 2 b^2/(b^2-a^2) ln(b/a) ]   (compressive if T_i > T_o)
    sigma_theta(b) = C [ 1 - 2 a^2/(b^2-a^2) ln(b/a) ]   (tensile if T_i > T_o)

and both tend to ``-/+ E alpha dT / (2 (1-nu))`` for a thin wall.

Assumptions: linear elasticity, homogeneous isotropic material with constant
``E``, ``alpha`` and ``nu``; temperature a function of radius only; cylinder
long compared with its diameter and evaluated away from the ends; no
mechanical (pressure) load -- superpose the Lame solution for pressure; a
uniform temperature change produces no stress.  Stresses are in Pa when ``E``
is in Pa; tension is positive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "CylinderStress",
    "thermal_stress_log_profile",
    "thermal_stress_from_profile",
    "surface_hoop_stress",
]


@dataclass(frozen=True)
class CylinderStress:
    """Stress components at the radii ``r`` [Pa], tension positive."""

    r: np.ndarray
    sigma_r: np.ndarray
    sigma_theta: np.ndarray
    sigma_z: np.ndarray

    @property
    def von_mises(self) -> np.ndarray:
        """Von Mises equivalent stress [Pa] (the three components are principal)."""
        a, b, c = self.sigma_r, self.sigma_theta, self.sigma_z
        return np.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2))


def _check(r_i: float, r_o: float, E: float, nu: float) -> None:
    if not 0.0 < r_i < r_o:
        raise ValueError("require 0 < r_i < r_o")
    if not E > 0.0:
        raise ValueError("E must be positive")
    if not -1.0 < nu < 0.5:
        raise ValueError("nu must be in (-1, 0.5)")


def thermal_stress_log_profile(
    r: np.ndarray | float,
    r_i: float,
    r_o: float,
    T_i: float,
    T_o: float,
    E: float,
    alpha: float,
    nu: float,
) -> CylinderStress:
    """Thermal stresses for the steady logarithmic wall temperature.

    Parameters
    ----------
    r:
        Radii at which to evaluate, ``r_i <= r <= r_o`` [m].
    r_i, r_o:
        Inner and outer radius [m].
    T_i, T_o:
        Inner- and outer-surface temperature of the wall [K or degC].
    E, alpha, nu:
        Young's modulus [Pa], linear expansion coefficient [1/K], Poisson's ratio.

    See the module docstring for the formulae and assumptions.
    """
    _check(r_i, r_o, E, nu)
    r = np.atleast_1d(np.asarray(r, dtype=float))
    a, b = r_i, r_o
    ln_ba = np.log(b / a)
    c = E * alpha * (T_i - T_o) / (2.0 * (1.0 - nu) * ln_ba)
    g = a**2 / (b**2 - a**2) * ln_ba
    ln_br = np.log(b / r)
    sigma_r = c * (-ln_br - g * (1.0 - b**2 / r**2))
    sigma_t = c * (1.0 - ln_br - g * (1.0 + b**2 / r**2))
    sigma_z = c * (1.0 - 2.0 * ln_br - 2.0 * g)
    return CylinderStress(r, sigma_r, sigma_t, sigma_z)


def thermal_stress_from_profile(
    r: np.ndarray, T: np.ndarray, E: float, alpha: float, nu: float
) -> CylinderStress:
    """Thermal stresses for an arbitrary radial temperature profile ``T(r)``.

    ``r`` must increase from the inner radius ``r[0]`` to the outer radius
    ``r[-1]``; ``T`` holds the temperatures at these radii (for example
    sampled from a finite-element solution).  The integrals ``I(r)`` are
    evaluated with the trapezoidal rule, so the radial sampling controls the
    accuracy (second order).
    """
    r = np.asarray(r, dtype=float)
    T = np.asarray(T, dtype=float)
    if r.ndim != 1 or r.shape != T.shape or len(r) < 2:
        raise ValueError("r and T must be 1D arrays of equal length >= 2")
    if np.any(np.diff(r) <= 0.0):
        raise ValueError("r must be strictly increasing")
    a, b = float(r[0]), float(r[-1])
    _check(a, b, E, nu)
    f = T * r
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(r))])
    total = integral[-1]
    c = E * alpha / (1.0 - nu)
    d = b**2 - a**2
    sigma_r = c * ((r**2 - a**2) / (r**2 * d) * total - integral / r**2)
    sigma_t = c * ((r**2 + a**2) / (r**2 * d) * total + integral / r**2 - T)
    sigma_z = c * (2.0 * total / d - T)
    return CylinderStress(r, sigma_r, sigma_t, sigma_z)


def surface_hoop_stress(
    r_i: float, r_o: float, T_i: float, T_o: float, E: float, alpha: float, nu: float
) -> tuple[float, float]:
    """Thermal hoop stress at the inner and outer surface, ``(sigma_i, sigma_o)`` [Pa].

    Logarithmic steady profile; at the free surfaces ``sigma_r = 0`` and the
    axial stress equals the hoop stress.
    """
    s = thermal_stress_log_profile(np.array([r_i, r_o]), r_i, r_o, T_i, T_o, E, alpha, nu)
    return float(s.sigma_theta[0]), float(s.sigma_theta[1])
