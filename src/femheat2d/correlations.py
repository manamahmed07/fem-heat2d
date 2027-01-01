"""Convection correlations for estimating film coefficients.

Only a correlation that the package itself uses in its real-data example is
provided; the solver accepts any film coefficient.
"""

from __future__ import annotations

__all__ = ["churchill_bernstein_nusselt", "cylinder_crossflow_h"]


def churchill_bernstein_nusselt(Re: float, Pr: float) -> float:
    """Average Nusselt number of a circular cylinder in cross-flow.

    Churchill and Bernstein (1977), as given in Incropera et al.,
    *Fundamentals of Heat and Mass Transfer*::

        Nu_D = 0.3 + 0.62 Re^(1/2) Pr^(1/3) / [1 + (0.4/Pr)^(2/3)]^(1/4)
                     * [1 + (Re/282000)^(5/8)]^(4/5)

    Valid for ``Re Pr > 0.2``; properties at the film temperature.  Like all
    such correlations it carries an uncertainty of the order of 20 %.
    """
    if Re <= 0.0 or Pr <= 0.0:
        raise ValueError("Re and Pr must be positive")
    if Re * Pr <= 0.2:
        raise ValueError("Churchill-Bernstein correlation requires Re * Pr > 0.2")
    return 0.3 + 0.62 * Re**0.5 * Pr ** (1.0 / 3.0) / (1.0 + (0.4 / Pr) ** (2.0 / 3.0)) ** 0.25 * (
        1.0 + (Re / 282000.0) ** 0.625
    ) ** 0.8


def cylinder_crossflow_h(
    velocity: float, diameter: float, rho: float, mu: float, k_fluid: float, Pr: float
) -> float:
    """Average film coefficient [W/(m^2 K)] of a cylinder in cross-flow.

    ``h = Nu_D k_fluid / D`` with ``Re = rho V D / mu`` and the
    Churchill-Bernstein Nusselt number.  ``velocity`` [m/s], ``diameter`` [m],
    ``rho`` [kg/m^3], ``mu`` [Pa s], ``k_fluid`` [W/(m K)].
    """
    Re = rho * velocity * diameter / mu
    return churchill_bernstein_nusselt(Re, Pr) * k_fluid / diameter
