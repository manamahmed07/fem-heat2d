"""femheat2d -- compact finite-element solver for 2D heat conduction.

Linear triangles, sparse assembly, steady and transient (theta scheme)
analysis with prescribed-temperature, heat-flux and convection boundary
conditions, plane or axisymmetric geometry, several materials, and a
closed-form thermal-stress estimate for tube walls.

Typical use::

    from femheat2d import annulus_mesh, Material, HeatModel

    mesh = annulus_mesh(r_i=0.020, r_o=0.024, n_r=8, n_theta=96)
    model = HeatModel(mesh, Material(k=45.0))
    model.add_convection("inner", h=150.0, T_inf=450.0)
    model.add_convection("outer", h=5000.0, T_inf=120.0)
    result = model.solve_steady()
    print(result.heat_rate("inner"))      # W per metre of tube
"""

from . import analytical, correlations, post, stress
from .mesh import Mesh, annulus_mesh, rectangle_mesh, rectangle_mesh_from_coords
from .model import EnergyBalance, HeatModel, Material, SteadyResult, TransientResult
from .post import element_gradients, l2_error, nodal_average
from .stress import (
    CylinderStress,
    surface_hoop_stress,
    thermal_stress_from_profile,
    thermal_stress_log_profile,
)

__version__ = "0.1.0"

__all__ = [
    "Mesh",
    "rectangle_mesh",
    "rectangle_mesh_from_coords",
    "annulus_mesh",
    "Material",
    "HeatModel",
    "SteadyResult",
    "TransientResult",
    "EnergyBalance",
    "element_gradients",
    "nodal_average",
    "l2_error",
    "CylinderStress",
    "thermal_stress_log_profile",
    "thermal_stress_from_profile",
    "surface_hoop_stress",
    "analytical",
    "correlations",
    "post",
    "stress",
    "__version__",
]
