"""Finite-element model of 2D heat conduction (steady and transient).

Governing equations
-------------------
Steady::

    -div(k grad T) = q_gen                                  in the domain

Transient::

    rho c dT/dt - div(k grad T) = q_gen                     in the domain

Boundary conditions (``n`` = outward unit normal)::

    T = T_bar                                 prescribed temperature
    -k grad T . n = -q_in                     prescribed heat flux INTO the body
    -k grad T . n = h (T - T_inf)             convection (Robin)
    -k grad T . n = 0                         adiabatic (default)

Units: T in K or degC (used consistently), k [W/(m K)], rho [kg/m^3],
c [J/(kg K)], q_gen [W/m^3], q_in [W/m^2], h [W/(m^2 K)], lengths [m], time [s].

Discretisation
--------------
Galerkin method with linear 3-node triangles, ``T = sum_j N_j T_j``:

    M dT/dt + (K + H) T = f

    K_ij = int k grad N_i . grad N_j w dA        conduction
    H_ij = int_conv h N_i N_j w ds               convection surface
    M_ij = int rho c N_i N_j w dA                heat capacity
    f_i  = int q_gen N_i w dA + int_flux q_in N_i w ds + int_conv h T_inf N_i w ds

with the weight ``w = thickness`` for a plane model and ``w = 2 pi r`` for an
axisymmetric (r, z) model.  All element integrals are evaluated in closed form.
Heat rates are therefore in W for the stated thickness (W per metre depth with
the default ``thickness = 1``) or in W for the full revolution.

Sign convention: every heat rate returned by this package is positive when
heat flows INTO the body.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Union

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .mesh import Mesh
from .post import element_gradients

__all__ = ["Material", "HeatModel", "SteadyResult", "TransientResult", "EnergyBalance"]

Field = Union[float, Callable[[np.ndarray, np.ndarray], np.ndarray]]


@dataclass(frozen=True)
class Material:
    """Isotropic, temperature-independent thermal properties.

    Attributes
    ----------
    k:
        Thermal conductivity [W/(m K)].
    rho:
        Density [kg/m^3] (only needed for transient analysis).
    cp:
        Specific heat capacity [J/(kg K)] (only needed for transient analysis).
    """

    k: float
    rho: float | None = None
    cp: float | None = None

    def __post_init__(self) -> None:
        if not self.k > 0.0:
            raise ValueError("conductivity k must be positive")
        for name in ("rho", "cp"):
            v = getattr(self, name)
            if v is not None and not v > 0.0:
                raise ValueError(f"{name} must be positive")

    @property
    def diffusivity(self) -> float:
        """Thermal diffusivity ``alpha = k / (rho c)`` [m^2/s]."""
        if self.rho is None or self.cp is None:
            raise ValueError("rho and cp are required for the diffusivity")
        return self.k / (self.rho * self.cp)


def _evaluate(value: Field, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate a constant or a callable ``f(x, y)`` on coordinate arrays."""
    if callable(value):
        out = np.asarray(value(x, y), dtype=float)
        return np.broadcast_to(out, np.shape(x)).astype(float)
    return np.full(np.shape(x), float(value))


@dataclass(frozen=True)
class EnergyBalance:
    """Steady-state heat balance of a solution.

    Attributes
    ----------
    boundary:
        Heat rate into the body through every boundary group [W].
    generation:
        Total internal heat generation [W].
    residual:
        ``sum(boundary) + generation`` [W]; zero for an exact balance.
    relative:
        ``|residual|`` divided by the largest individual term (0 if all vanish).
    """

    boundary: dict[str, float]
    generation: float
    residual: float
    relative: float


class HeatModel:
    """2D heat-conduction problem on a triangular mesh.

    Parameters
    ----------
    mesh:
        The :class:`~femheat2d.mesh.Mesh`.
    materials:
        One :class:`Material` for the whole mesh, or a mapping
        ``region id -> Material``.
    thickness:
        Out-of-plane thickness [m] of a plane model (default 1, i.e. results
        per metre depth).  Ignored for axisymmetric models.
    axisymmetric:
        If true the mesh coordinates are ``(r, z)`` and the body is the solid
        of revolution about ``r = 0``; heat rates refer to the full 2 pi.
        Edges on the axis need no boundary condition.
    """

    def __init__(
        self,
        mesh: Mesh,
        materials: Material | Mapping[int, Material],
        *,
        thickness: float = 1.0,
        axisymmetric: bool = False,
    ) -> None:
        self.mesh = mesh
        region_ids = [int(r) for r in np.unique(mesh.regions)]
        if isinstance(materials, Material):
            materials = {r: materials for r in region_ids}
        missing = [r for r in region_ids if r not in materials]
        if missing:
            raise ValueError(f"no material given for region(s) {missing}")
        self.materials: dict[int, Material] = {int(r): m for r, m in materials.items()}
        if not thickness > 0.0:
            raise ValueError("thickness must be positive")
        self.thickness = float(thickness)
        self.axisymmetric = bool(axisymmetric)
        if self.axisymmetric:
            r = mesh.nodes[:, 0]
            if r.min() < -1e-12 * max(1.0, np.abs(r).max()):
                raise ValueError("axisymmetric model requires r = x >= 0 at all nodes")

        self._dirichlet: list[tuple[str, Field]] = []
        self._flux: list[tuple[str, Field]] = []
        self._convection: list[tuple[str, Field, Field]] = []
        self._generation: list[tuple[Field, int | None]] = []

    # ---------------------------------------------------- problem definition
    def add_temperature(self, group: str, T: Field) -> None:
        """Prescribe the temperature ``T`` [K or degC] on boundary ``group``.

        ``T`` is a constant or a callable ``T(x, y)`` evaluated at the nodes.
        Where two temperature groups share a node, the later call wins.  A
        prescribed temperature overrides flux/convection at the same nodes.
        """
        self.mesh._edges(group)
        self._dirichlet.append((group, T))

    def add_heat_flux(self, group: str, q: Field) -> None:
        """Prescribe the heat flux ``q`` [W/m^2], positive into the body.

        ``q`` is a constant or a callable ``q(x, y)`` evaluated at the nodes
        and interpolated linearly along each edge.
        """
        self.mesh._edges(group)
        self._flux.append((group, q))

    def add_convection(self, group: str, h: Field, T_inf: Field) -> None:
        """Convection ``q_in = h (T_inf - T)`` on boundary ``group``.

        ``h`` [W/(m^2 K)] is a constant or a callable ``h(x, y)`` evaluated at
        edge midpoints (constant per edge); ``T_inf`` is a constant or a
        callable evaluated at the nodes.  A linearised radiation coefficient
        can be supplied through ``h``.
        """
        self.mesh._edges(group)
        if not callable(h) and h < 0.0:
            raise ValueError("h must be non-negative")
        self._convection.append((group, h, T_inf))

    def add_heat_generation(self, q: Field, region: int | None = None) -> None:
        """Add volumetric heat generation ``q`` [W/m^3].

        ``q`` is a constant or a callable ``q(x, y)`` evaluated at element
        centroids (constant per element).  ``region`` restricts it to one
        material region; several calls accumulate.
        """
        if region is not None and int(region) not in self.materials:
            raise ValueError(f"unknown region {region}")
        self._generation.append((q, None if region is None else int(region)))

    # ------------------------------------------------------ element routines
    def _element_property(self, name: str) -> np.ndarray:
        out = np.empty(self.mesh.n_elements)
        for rid, mat in self.materials.items():
            value = getattr(mat, name)
            mask = self.mesh.regions == rid
            if value is None:
                if mask.any():
                    raise ValueError(
                        f"material of region {rid} has no '{name}' (needed for transient analysis)"
                    )
                continue
            out[mask] = value
        return out

    def _scatter(self, local: np.ndarray, conn: np.ndarray) -> sp.csr_matrix:
        """Assemble ``(E, n, n)`` local matrices with connectivity ``(E, n)``."""
        n = conn.shape[1]
        rows = np.repeat(conn, n, axis=1).ravel()
        cols = np.tile(conn, (1, n)).ravel()
        size = self.mesh.n_nodes
        return sp.coo_matrix((local.ravel(), (rows, cols)), shape=(size, size)).tocsr()

    def conductivity_matrix(self) -> sp.csr_matrix:
        """Conduction matrix ``K_ij = int k grad N_i . grad N_j w dA`` [W/K].

        Per element ``K_e = k W / (4 A) (b b^T + c c^T)`` with ``W = thickness``
        (plane) or ``W = 2 pi r_c`` (axisymmetric, ``r_c`` the centroid radius;
        exact because ``int r dA = r_c A`` and the gradients are constant).
        """
        b, c, area = self.mesh.shape_gradients()
        k = self._element_property("k")
        if self.axisymmetric:
            w = 2.0 * np.pi * self.mesh.centroids()[:, 0]
        else:
            w = np.full(self.mesh.n_elements, self.thickness)
        coef = k * w / (4.0 * area)
        ke = coef[:, None, None] * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
        return self._scatter(ke, self.mesh.elements)

    def mass_matrix(self, lumped: bool = False) -> sp.csr_matrix:
        """Heat-capacity matrix ``M_ij = int rho c N_i N_j w dA`` [J/K].

        Plane, consistent: ``M_e = rho c t A / 12 [[2,1,1],[1,2,1],[1,1,2]]``.
        Axisymmetric, consistent (r varies linearly, ``S = r_1 + r_2 + r_3``)::

            M_ii = 2 pi rho c A / 30 (2 r_i + S)
            M_ij = 2 pi rho c A / 60 (r_i + r_j + S)      (i != j)

        ``lumped=True`` returns the row-sum diagonal matrix.
        """
        area = self.mesh.areas()
        rhoc = self._element_property("rho") * self._element_property("cp")
        if self.axisymmetric:
            r = self.mesh.nodes[self.mesh.elements][:, :, 0]
            s = r.sum(axis=1)
            me = s[:, None, None] + r[:, :, None] + r[:, None, :]
            idx = np.arange(3)
            me[:, idx, idx] += 2.0 * r + s[:, None]
            me *= (2.0 * np.pi * rhoc * area / 60.0)[:, None, None]
        else:
            pattern = np.ones((3, 3)) + np.eye(3)
            me = (rhoc * self.thickness * area / 12.0)[:, None, None] * pattern[None, :, :]
        if lumped:
            diag = np.zeros(self.mesh.n_nodes)
            np.add.at(diag, self.mesh.elements, me.sum(axis=2))
            return sp.diags(diag, format="csr")
        return self._scatter(me, self.mesh.elements)

    def generation_vector(self) -> np.ndarray:
        """Load vector of the heat generation, ``f_i = int q_gen N_i w dA`` [W].

        Plane: ``q t A / 3`` per node.  Axisymmetric:
        ``2 pi q A / 12 (r_i + r_1 + r_2 + r_3)``.
        """
        mesh = self.mesh
        f = np.zeros(mesh.n_nodes)
        if not self._generation:
            return f
        cen = mesh.centroids()
        q = np.zeros(mesh.n_elements)
        for value, region in self._generation:
            qe = _evaluate(value, cen[:, 0], cen[:, 1])
            if region is not None:
                qe = np.where(mesh.regions == region, qe, 0.0)
            q += qe
        area = mesh.areas()
        if self.axisymmetric:
            r = mesh.nodes[mesh.elements][:, :, 0]
            fe = (2.0 * np.pi * q * area / 12.0)[:, None] * (r + r.sum(axis=1)[:, None])
        else:
            fe = np.repeat((q * self.thickness * area / 3.0)[:, None], 3, axis=1)
        np.add.at(f, mesh.elements, fe)
        return f

    def _edge_matrices(self, edges: np.ndarray) -> np.ndarray:
        """Edge matrices ``E_ij = int N_i N_j w ds``, shape ``(E, 2, 2)``.

        Plane: ``t L / 6 [[2, 1], [1, 2]]``.  Axisymmetric (r linear on the edge)::

            2 pi L [[r1/4 + r2/12, (r1 + r2)/12], [(r1 + r2)/12, r1/12 + r2/4]]
        """
        p = self.mesh.nodes[edges]
        length = np.hypot(p[:, 1, 0] - p[:, 0, 0], p[:, 1, 1] - p[:, 0, 1])
        em = np.empty((len(edges), 2, 2))
        if self.axisymmetric:
            r1, r2 = p[:, 0, 0], p[:, 1, 0]
            c = 2.0 * np.pi * length
            em[:, 0, 0] = c * (r1 / 4.0 + r2 / 12.0)
            em[:, 0, 1] = em[:, 1, 0] = c * (r1 + r2) / 12.0
            em[:, 1, 1] = c * (r1 / 12.0 + r2 / 4.0)
        else:
            c = self.thickness * length / 6.0
            em[:, 0, 0] = em[:, 1, 1] = 2.0 * c
            em[:, 0, 1] = em[:, 1, 0] = c
        return em

    def _edge_field(self, edges: np.ndarray, value: Field, midpoint: bool) -> np.ndarray:
        p = self.mesh.nodes[edges]
        if midpoint:
            mid = p.mean(axis=1)
            return _evaluate(value, mid[:, 0], mid[:, 1])
        return _evaluate(value, p[:, :, 0], p[:, :, 1])

    def boundary_terms(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """Convection matrix ``H`` [W/K] and boundary load vector [W].

        The load contains the prescribed-flux and ``h T_inf`` contributions.
        """
        n = self.mesh.n_nodes
        f = np.zeros(n)
        h_mat = sp.csr_matrix((n, n))
        for group, q in self._flux:
            edges = self.mesh._edges(group)
            em = self._edge_matrices(edges)
            qn = self._edge_field(edges, q, midpoint=False)
            np.add.at(f, edges, np.einsum("eij,ej->ei", em, qn))
        for group, h, t_inf in self._convection:
            edges = self.mesh._edges(group)
            he = self._edge_field(edges, h, midpoint=True)
            if np.any(he < 0.0):
                raise ValueError("h must be non-negative")
            hm = he[:, None, None] * self._edge_matrices(edges)
            tn = self._edge_field(edges, t_inf, midpoint=False)
            np.add.at(f, edges, np.einsum("eij,ej->ei", hm, tn))
            h_mat = h_mat + self._scatter(hm, edges)
        return h_mat, f

    def dirichlet_dofs(self) -> tuple[np.ndarray, np.ndarray]:
        """Node indices with prescribed temperature and their values."""
        values = np.full(self.mesh.n_nodes, np.nan)
        for group, value in self._dirichlet:
            nodes = self.mesh.boundary_nodes(group)
            xy = self.mesh.nodes[nodes]
            values[nodes] = _evaluate(value, xy[:, 0], xy[:, 1])
        fixed = np.flatnonzero(~np.isnan(values))
        return fixed, values[fixed]

    def assemble(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """Return ``(K + H, f)`` before prescribed temperatures are imposed."""
        h_mat, f_b = self.boundary_terms()
        return (self.conductivity_matrix() + h_mat).tocsr(), f_b + self.generation_vector()

    # ---------------------------------------------------------------- solvers
    def solve_steady(self) -> "SteadyResult":
        """Solve ``(K + H) T = f`` with a sparse direct (LU) solver.

        Raises ``ValueError`` if neither a temperature nor a convection
        condition is present (the temperature level would be undetermined).
        """
        if not self._dirichlet and not self._convection:
            raise ValueError(
                "steady problem needs at least one temperature or convection boundary condition"
            )
        a, f = self.assemble()
        fixed, values = self.dirichlet_dofs()
        n = self.mesh.n_nodes
        T = np.empty(n)
        T[fixed] = values
        free = np.setdiff1d(np.arange(n), fixed)
        if free.size:
            a_free = a[free]
            rhs = f[free] - a_free[:, fixed] @ values
            T[free] = splu(a_free[:, free].tocsc()).solve(rhs)
        return SteadyResult(self, T)

    def solve_transient(
        self,
        T0: Field | np.ndarray,
        dt: float,
        n_steps: int,
        *,
        theta: float = 1.0,
        lumped_mass: bool = False,
        save_every: int = 1,
        load_factor: Callable[[float], float] | None = None,
    ) -> "TransientResult":
        """Integrate ``M dT/dt + (K + H) T = f`` with the theta scheme.

        Each step solves::

            (M/dt + theta A) T^{n+1} = (M/dt - (1 - theta) A) T^n + f,   A = K + H

        ``theta = 1`` is backward Euler (first order, unconditionally stable,
        non-oscillatory for a lumped mass on a non-obtuse mesh);
        ``theta = 0.5`` is Crank-Nicolson (second order, unconditionally
        stable, but it can oscillate after a sudden change unless ``dt`` is
        small).  ``theta < 0.5`` is only conditionally stable.  The system
        matrix is constant and is factorised once.

        Boundary conditions and heat generation are constant in time unless
        ``load_factor`` is given.  With ``load_factor = g`` every driving term
        is multiplied by the scalar ``g(t)``: prescribed temperatures become
        ``g(t) T_bar``, fluxes ``g(t) q_in``, ambient temperatures
        ``g(t) T_inf`` and the generation ``g(t) q_gen`` (film coefficients
        are not scaled).  The step then reads::

            (M/dt + theta A) T^{n+1} = (M/dt - (1 - theta) A) T^n
                                       + (theta g^{n+1} + (1 - theta) g^n) f

        with the prescribed nodes following ``g(t) T_bar``.  This covers a
        single time-varying excitation, e.g. a heater that is switched on
        gradually or a measured surface-temperature history; formulate the
        problem in excess temperature (``T_inf = 0``) if the ambient is to
        stay constant.

        Parameters
        ----------
        T0:
            Initial temperature: constant, callable ``T0(x, y)`` or an array of
            nodal values.  Nodes with a prescribed temperature take the
            prescribed value from ``t = 0`` on (a sudden surface change).
        dt:
            Time step [s].
        n_steps:
            Number of steps; the end time is ``n_steps * dt``.
        theta:
            Time-integration parameter in ``[0, 1]``.
        lumped_mass:
            Use the row-sum lumped heat-capacity matrix instead of the
            consistent one.
        save_every:
            Store every ``save_every``-th step (the initial and the final
            state are always stored).
        load_factor:
            Optional callable ``g(t)`` (t in seconds) scaling all driving
            terms, see above.
        """
        if not dt > 0.0:
            raise ValueError("dt must be positive")
        if n_steps < 1 or save_every < 1:
            raise ValueError("n_steps and save_every must be >= 1")
        if not 0.0 <= theta <= 1.0:
            raise ValueError("theta must be in [0, 1]")
        mesh = self.mesh
        n = mesh.n_nodes
        if isinstance(T0, np.ndarray):
            if T0.shape != (n,):
                raise ValueError("T0 array must have one value per node")
            T = T0.astype(float).copy()
        else:
            T = _evaluate(T0, mesh.nodes[:, 0], mesh.nodes[:, 1]).copy()

        a, f = self.assemble()
        m = self.mass_matrix(lumped=lumped_mass)
        fixed, values = self.dirichlet_dofs()
        g_old = 1.0 if load_factor is None else float(load_factor(0.0))
        T[fixed] = g_old * values
        free = np.setdiff1d(np.arange(n), fixed)

        times = [0.0]
        history = [T.copy()]
        if free.size:
            a_free = a[free]
            a_ff = a_free[:, free]
            m_free = m[free]
            m_ff = m_free[:, free]
            lhs = splu((m_ff / dt + theta * a_ff).tocsc())
            rhs_mat = (m_ff / dt - (1.0 - theta) * a_ff).tocsr()
            load = f[free] - a_free[:, fixed] @ values  # spatial pattern of the drive
            mass_fixed = m_free[:, fixed] @ values  # coupling to moving prescribed nodes
            tf = T[free]
        for step in range(1, n_steps + 1):
            g_new = 1.0 if load_factor is None else float(load_factor(step * dt))
            if free.size:
                rhs = rhs_mat @ tf + (theta * g_new + (1.0 - theta) * g_old) * load
                if g_new != g_old:
                    rhs -= (g_new - g_old) / dt * mass_fixed
                tf = lhs.solve(rhs)
                T[free] = tf
            T[fixed] = g_new * values
            g_old = g_new
            if step % save_every == 0 or step == n_steps:
                times.append(step * dt)
                history.append(T.copy())
        return TransientResult(self, np.array(times), np.array(history), theta, lumped_mass)

    # -------------------------------------------------------- post-processing
    def element_flux(self, T: np.ndarray) -> np.ndarray:
        """Heat-flux vector ``q = -k grad T`` per element, shape ``(M, 2)`` [W/m^2]."""
        return -self._element_property("k")[:, None] * element_gradients(self.mesh, T)

    def generation_rate(self) -> float:
        """Total internal heat generation [W]."""
        return float(self.generation_vector().sum())

    def _applied_heat_rate(self, T: np.ndarray, group: str) -> float:
        """Heat into the body through ``group`` from its flux/convection conditions."""
        total = 0.0
        for g, q in self._flux:
            if g == group:
                edges = self.mesh._edges(g)
                qn = self._edge_field(edges, q, midpoint=False)
                total += float(np.einsum("eij,ej->", self._edge_matrices(edges), qn))
        for g, h, t_inf in self._convection:
            if g == group:
                edges = self.mesh._edges(g)
                he = self._edge_field(edges, h, midpoint=True)
                tn = self._edge_field(edges, t_inf, midpoint=False)
                em = self._edge_matrices(edges)
                total += float(np.einsum("e,eij,ej->", he, em, tn - T[edges]))
        return total

    def heat_rate_from_gradient(self, T: np.ndarray, group: str) -> float:
        """Heat rate into the body through ``group`` from element gradients [W].

        ``Q_in = sum_edges k (grad T . n) int w ds`` with the gradient of the
        element adjacent to each edge and ``n`` the outward normal.  This is
        first-order accurate in the mesh size and is valid at any instant of a
        transient; for steady solutions :meth:`SteadyResult.heat_rate` is
        more accurate on prescribed-temperature boundaries.
        """
        mesh = self.mesh
        edges = mesh._edges(group)
        owner = mesh.edge_owner_elements(edges)
        p = mesh.nodes[edges]
        tangent = p[:, 1] - p[:, 0]
        normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])  # length = edge length
        to_centroid = mesh.centroids()[owner] - p.mean(axis=1)
        normal[np.einsum("ij,ij->i", normal, to_centroid) > 0.0] *= -1.0
        if self.axisymmetric:
            w = 2.0 * np.pi * p[:, :, 0].mean(axis=1)
        else:
            w = self.thickness
        k = self._element_property("k")[owner]
        grad = element_gradients(mesh, T)[owner]
        return float(np.sum(k * w * np.einsum("ij,ij->i", grad, normal)))

    def dirichlet_groups(self) -> list[str]:
        """Names of the groups that carry a prescribed temperature."""
        seen: list[str] = []
        for g, _ in self._dirichlet:
            if g not in seen:
                seen.append(g)
        return seen


class SteadyResult:
    """Steady-state solution.

    Attributes
    ----------
    model:
        The :class:`HeatModel` that produced it.
    T:
        Nodal temperatures, shape ``(N,)``.
    """

    def __init__(self, model: HeatModel, T: np.ndarray) -> None:
        self.model = model
        self.T = T
        self._reactions: np.ndarray | None = None

    @property
    def T_min(self) -> float:
        """Minimum nodal temperature."""
        return float(self.T.min())

    @property
    def T_max(self) -> float:
        """Maximum nodal temperature."""
        return float(self.T.max())

    def element_flux(self) -> np.ndarray:
        """Heat-flux vectors ``q = -k grad T`` per element, ``(M, 2)`` [W/m^2]."""
        return self.model.element_flux(self.T)

    def flux_magnitude(self) -> np.ndarray:
        """Magnitude of the element heat flux, ``(M,)`` [W/m^2]."""
        return np.hypot(*self.element_flux().T)

    def interpolate(self, points: np.ndarray, tol: float = 1e-8) -> np.ndarray:
        """Temperature at arbitrary ``points`` ``(P, 2)`` inside the mesh."""
        return self.model.mesh.interpolation_matrix(points, tol) @ self.T

    def nodal_reactions(self) -> np.ndarray:
        """Residual ``(K + H) T - f`` at the nodes [W].

        It vanishes at free nodes; at a node with prescribed temperature it is
        the heat that the constraint supplies to the body (the consistent
        nodal heat rate), which satisfies the discrete energy balance exactly.
        """
        if self._reactions is None:
            a, f = self.model.assemble()
            self._reactions = a @ self.T - f
        return self._reactions

    def heat_rate(self, group: str) -> float:
        """Heat rate INTO the body through boundary ``group`` [W].

        * Flux and convection groups: the boundary condition integrated over
          the group, ``int q_in w ds`` or ``int h (T_inf - T) w ds``.
        * Prescribed-temperature groups: the sum of the nodal reactions of the
          group.  A node shared by two prescribed-temperature groups (a
          corner) has its reaction split in proportion to the adjacent edge
          measure ``int N_i w ds`` of each group.
        * A group without any condition is adiabatic and returns 0.

        For a plane model the value refers to the model thickness (W per
        metre depth by default); for an axisymmetric model to the full 2 pi.
        """
        model = self.model
        model.mesh._edges(group)
        d_groups = model.dirichlet_groups()
        if group not in d_groups:
            return model._applied_heat_rate(self.T, group)
        n = model.mesh.n_nodes
        own = np.zeros(n)
        total = np.zeros(n)
        count_own = np.zeros(n)
        count = np.zeros(n)
        for g in d_groups:
            edges = model.mesh._edges(g)
            w = np.zeros(n)
            np.add.at(w, edges, model._edge_matrices(edges).sum(axis=2))
            nodes = np.unique(edges)
            total += w
            count[nodes] += 1.0
            if g == group:
                own = w
                count_own[nodes] = 1.0
        nodes = model.mesh.boundary_nodes(group)
        share = np.where(
            total[nodes] > 0.0,
            own[nodes] / np.where(total[nodes] > 0.0, total[nodes], 1.0),
            count_own[nodes] / count[nodes],
        )
        # Any flux/convection declared on the same group acts on constrained
        # nodes only; adding it back gives the net heat crossing the boundary.
        applied = model._applied_heat_rate(self.T, group)
        return float(np.sum(share * self.nodal_reactions()[nodes])) + applied

    def heat_rates(self) -> dict[str, float]:
        """Heat rate into the body for every boundary group of the mesh [W]."""
        return {g: self.heat_rate(g) for g in self.model.mesh.boundaries}

    def energy_balance(self) -> EnergyBalance:
        """Steady heat balance ``sum(boundary heat rates) + generation = 0``."""
        boundary = self.heat_rates()
        gen = self.model.generation_rate()
        residual = sum(boundary.values()) + gen
        scale = max([abs(v) for v in boundary.values()] + [abs(gen)])
        return EnergyBalance(boundary, gen, residual, abs(residual) / scale if scale else 0.0)


class TransientResult:
    """Transient solution.

    Attributes
    ----------
    model:
        The :class:`HeatModel` that produced it.
    times:
        Stored time levels [s], shape ``(S,)`` (``times[0] == 0``).
    T:
        Nodal temperatures at the stored times, shape ``(S, N)``.
    theta, lumped_mass:
        Scheme parameters used.
    """

    def __init__(
        self, model: HeatModel, times: np.ndarray, T: np.ndarray, theta: float, lumped_mass: bool
    ) -> None:
        self.model = model
        self.times = times
        self.T = T
        self.theta = theta
        self.lumped_mass = lumped_mass

    @property
    def T_final(self) -> np.ndarray:
        """Nodal temperatures at the last time level."""
        return self.T[-1]

    def interpolate(self, points: np.ndarray, tol: float = 1e-8) -> np.ndarray:
        """Temperature histories at ``points`` ``(P, 2)``, shape ``(S, P)``."""
        mat = self.model.mesh.interpolation_matrix(points, tol)
        return (mat @ self.T.T).T

    def stored_energy(self) -> np.ndarray:
        """Thermal energy ``int rho c T w dA`` at every stored time [J].

        Relative to the zero of the temperature scale in use; only differences
        are meaningful.  Uses the same mass matrix as the time integration.
        """
        m = self.model.mass_matrix(lumped=self.lumped_mass)
        return np.asarray(self.T @ (m @ np.ones(m.shape[0])))

    def heat_rate(self, group: str, index: int = -1) -> float:
        """Heat rate INTO the body through ``group`` at stored level ``index`` [W].

        Flux and convection groups are integrated from the boundary
        condition; prescribed-temperature groups use
        :meth:`HeatModel.heat_rate_from_gradient`.
        """
        model = self.model
        if group in model.dirichlet_groups():
            return model.heat_rate_from_gradient(self.T[index], group)
        model.mesh._edges(group)
        return model._applied_heat_rate(self.T[index], group)

    def element_flux(self, index: int = -1) -> np.ndarray:
        """Element heat-flux vectors at stored level ``index``, ``(M, 2)`` [W/m^2]."""
        return self.model.element_flux(self.T[index])
