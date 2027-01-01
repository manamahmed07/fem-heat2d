"""Triangular meshes for 2D heat conduction.

A :class:`Mesh` holds

* ``nodes``      -- ``(N, 2)`` float array of coordinates in metres.  In a plane
  model the columns are ``(x, y)``; in an axisymmetric model they are
  ``(r, z)``.
* ``elements``   -- ``(M, 3)`` integer array of node indices of linear (3-node)
  triangles, stored counter-clockwise.
* ``regions``    -- ``(M,)`` integer material-region id of every element.
* ``boundaries`` -- ``dict`` mapping a group name to an ``(E, 2)`` integer
  array of boundary edges (pairs of node indices).

Structured generators are provided for a rectangle and for an annulus or
annulus sector (tube wall).  Any other triangulation can be supplied directly
to :class:`Mesh`; boundary groups are then defined with
:meth:`Mesh.add_boundary` or :meth:`Mesh.add_boundary_where`.
"""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

__all__ = [
    "Mesh",
    "rectangle_mesh",
    "rectangle_mesh_from_coords",
    "annulus_mesh",
]


class Mesh:
    """Mesh of linear triangles with named boundary edge groups.

    Parameters
    ----------
    nodes:
        ``(N, 2)`` node coordinates [m].
    elements:
        ``(M, 3)`` node indices.  Clockwise elements are reordered to
        counter-clockwise; zero-area elements raise ``ValueError``.
    regions:
        ``(M,)`` integer region id per element (default: all zero).
    boundaries:
        Mapping ``name -> (E, 2)`` array of edges.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        elements: np.ndarray,
        regions: np.ndarray | None = None,
        boundaries: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        nodes = np.array(nodes, dtype=float)
        elements = np.array(elements, dtype=np.int64)
        if nodes.ndim != 2 or nodes.shape[1] != 2:
            raise ValueError("nodes must have shape (N, 2)")
        if elements.ndim != 2 or elements.shape[1] != 3:
            raise ValueError("elements must have shape (M, 3) (linear triangles)")
        if elements.size == 0:
            raise ValueError("mesh has no elements")
        if elements.min() < 0 or elements.max() >= len(nodes):
            raise ValueError("element node index out of range")

        self.nodes = nodes
        det = self._double_areas(nodes, elements)
        scale = np.abs(det).max()
        if np.any(np.abs(det) <= 1e-14 * scale):
            raise ValueError("mesh contains a degenerate (zero-area) element")
        flip = det < 0.0
        elements[flip] = elements[flip][:, [0, 2, 1]]
        self.elements = elements

        if regions is None:
            self.regions = np.zeros(len(elements), dtype=np.int64)
        else:
            regions = np.asarray(regions, dtype=np.int64)
            if regions.shape != (len(elements),):
                raise ValueError("regions must have shape (M,)")
            self.regions = regions.copy()

        self.boundaries: dict[str, np.ndarray] = {}
        for name, edges in (boundaries or {}).items():
            self.add_boundary(name, edges)

    # ------------------------------------------------------------------ basic
    @staticmethod
    def _double_areas(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
        p1, p2, p3 = (nodes[elements[:, i]] for i in range(3))
        return (p2[:, 0] - p1[:, 0]) * (p3[:, 1] - p1[:, 1]) - (
            p3[:, 0] - p1[:, 0]
        ) * (p2[:, 1] - p1[:, 1])

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        """Number of elements."""
        return len(self.elements)

    def areas(self) -> np.ndarray:
        """Element areas [m^2], shape ``(M,)``."""
        return 0.5 * self._double_areas(self.nodes, self.elements)

    def centroids(self) -> np.ndarray:
        """Element centroids [m], shape ``(M, 2)``."""
        return self.nodes[self.elements].mean(axis=1)

    def shape_gradients(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(b, c, area)`` of the linear shape functions.

        For element nodes 1, 2, 3 (counter-clockwise)::

            b = [y2 - y3, y3 - y1, y1 - y2]
            c = [x3 - x2, x1 - x3, x2 - x1]
            grad N_i = (b_i, c_i) / (2 A)

        ``b`` and ``c`` have shape ``(M, 3)`` [m]; ``area`` has shape ``(M,)``.
        """
        p = self.nodes[self.elements]
        x, y = p[:, :, 0], p[:, :, 1]
        b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
        c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
        return b, c, self.areas()

    # ------------------------------------------------------------- boundaries
    def free_edges(self) -> np.ndarray:
        """All edges that belong to exactly one element, shape ``(E, 2)``.

        Each edge is returned in the orientation it has in its element, so the
        domain lies to the left when walking from the first to the second node.
        """
        e = self.elements
        edges = np.concatenate([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]], axis=0)
        key = np.sort(edges, axis=1)
        key = key[:, 0] * self.n_nodes + key[:, 1]
        _, first, counts = np.unique(key, return_index=True, return_counts=True)
        return edges[np.sort(first[counts == 1])]

    def add_boundary(self, name: str, edges: np.ndarray) -> None:
        """Define (or replace) boundary group ``name`` from an ``(E, 2)`` edge array."""
        edges = np.array(edges, dtype=np.int64)
        if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0:
            raise ValueError(f"boundary '{name}': edges must have shape (E, 2), E >= 1")
        if edges.min() < 0 or edges.max() >= self.n_nodes:
            raise ValueError(f"boundary '{name}': node index out of range")
        self.boundaries[name] = edges

    def add_boundary_where(
        self, name: str, predicate: Callable[[np.ndarray, np.ndarray], np.ndarray]
    ) -> int:
        """Define group ``name`` from the free edges whose midpoint satisfies ``predicate``.

        ``predicate(x_mid, y_mid)`` receives arrays of edge-midpoint coordinates
        and returns a boolean array.  Returns the number of edges selected.
        """
        edges = self.free_edges()
        mid = self.nodes[edges].mean(axis=1)
        mask = np.asarray(predicate(mid[:, 0], mid[:, 1]), dtype=bool)
        if not mask.any():
            raise ValueError(f"boundary '{name}': predicate selected no free edge")
        self.add_boundary(name, edges[mask])
        return int(mask.sum())

    def boundary_nodes(self, name: str) -> np.ndarray:
        """Sorted unique node indices of boundary group ``name``."""
        return np.unique(self._edges(name))

    def boundary_length(self, name: str) -> float:
        """Total length [m] of boundary group ``name``."""
        p = self.nodes[self._edges(name)]
        return float(np.hypot(*(p[:, 1] - p[:, 0]).T).sum())

    def _edges(self, name: str) -> np.ndarray:
        try:
            return self.boundaries[name]
        except KeyError:
            raise KeyError(
                f"unknown boundary group '{name}'; available: {sorted(self.boundaries)}"
            ) from None

    def edge_owner_elements(self, edges: np.ndarray) -> np.ndarray:
        """Index of the element that contains each edge of ``edges``.

        Raises ``ValueError`` if an edge is not an element edge.  For an
        interior edge (shared by two elements) one of the two is returned.
        """
        e = self.elements
        all_edges = np.concatenate([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]], axis=0)
        owner = np.tile(np.arange(self.n_elements), 3)
        key = np.sort(all_edges, axis=1)
        key = key[:, 0] * self.n_nodes + key[:, 1]
        order = np.argsort(key, kind="stable")
        key_sorted = key[order]
        q = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
        q = q[:, 0] * self.n_nodes + q[:, 1]
        pos = np.searchsorted(key_sorted, q)
        pos_c = np.minimum(pos, len(key_sorted) - 1)
        if np.any(key_sorted[pos_c] != q):
            raise ValueError("edge does not belong to any element")
        return owner[order[pos_c]]

    # ---------------------------------------------------------------- regions
    def set_regions(self, fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> None:
        """Assign region ids from element centroids: ``regions = fn(xc, yc)``."""
        c = self.centroids()
        regions = np.asarray(fn(c[:, 0], c[:, 1]), dtype=np.int64)
        if regions.shape != (self.n_elements,):
            raise ValueError("region function must return one integer per element")
        self.regions = regions

    # ---------------------------------------------------------- interpolation
    def interpolation_matrix(self, points: np.ndarray, tol: float = 1e-8) -> sp.csr_matrix:
        """Sparse ``(P, N)`` matrix that interpolates nodal values at ``points``.

        ``values_at_points = matrix @ nodal_values`` with the linear element
        shape functions.  A point is accepted if its smallest barycentric
        coordinate in the best element is ``>= -tol``; otherwise ``ValueError``
        is raised.  (On an annulus the mesh boundary is a polygon, so a point
        on the true circle between two nodes lies slightly outside the mesh;
        pass a larger ``tol`` to extrapolate from the nearest element.)

        The search is brute force, O(P * M); it is meant for probing a modest
        number of points, not for mesh-to-mesh transfer.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        if pts.shape[1] != 2:
            raise ValueError("points must have shape (P, 2)")
        b, c, area = self.shape_gradients()
        p3 = self.nodes[self.elements[:, 2]]
        n_p, n_e = len(pts), self.n_elements
        elem = np.empty(n_p, dtype=np.int64)
        bary = np.empty((n_p, 3))
        chunk = max(1, int(2_000_000 // n_e))
        for start in range(0, n_p, chunk):
            sl = slice(start, start + chunk)
            dx = pts[sl, 0][:, None] - p3[None, :, 0]
            dy = pts[sl, 1][:, None] - p3[None, :, 1]
            l1 = (b[None, :, 0] * dx + c[None, :, 0] * dy) / (2.0 * area[None, :])
            l2 = (b[None, :, 1] * dx + c[None, :, 1] * dy) / (2.0 * area[None, :])
            l3 = 1.0 - l1 - l2
            lmin = np.minimum(np.minimum(l1, l2), l3)
            best = np.argmax(lmin, axis=1)
            rows = np.arange(len(best))
            elem[sl] = best
            bary[sl] = np.stack([l1[rows, best], l2[rows, best], l3[rows, best]], axis=1)
        bad = bary.min(axis=1) < -tol
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(f"point {tuple(pts[i])} lies outside the mesh")
        rows = np.repeat(np.arange(n_p), 3)
        cols = self.elements[elem].ravel()
        return sp.csr_matrix((bary.ravel(), (rows, cols)), shape=(n_p, self.n_nodes))

    def __repr__(self) -> str:
        return (
            f"Mesh(n_nodes={self.n_nodes}, n_elements={self.n_elements}, "
            f"regions={np.unique(self.regions).tolist()}, "
            f"boundaries={sorted(self.boundaries)})"
        )


# --------------------------------------------------------------------------
# structured generators
# --------------------------------------------------------------------------
def _structured(
    n_i: int, n_j: int, wrap_j: bool, diagonal: str
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Topology of an ``n_i`` x ``n_j`` grid of quads, each split in two triangles.

    Node ``(i, j)`` has index ``j * (n_i + 1) + i``.  With ``wrap_j`` the last
    row of nodes coincides with the first (closed ring).  Returns the elements,
    the four edge sets ``i0, i1, j0, j1`` and the ``i`` index of every element.
    """
    if diagonal not in ("alternate", "right", "left"):
        raise ValueError("diagonal must be 'alternate', 'right' or 'left'")
    ni1 = n_i + 1
    n_rows = n_j if wrap_j else n_j + 1
    ii, jj = np.meshgrid(np.arange(n_i), np.arange(n_j), indexing="xy")
    ii, jj = ii.ravel(), jj.ravel()
    jn = (jj + 1) % n_rows
    n00 = jj * ni1 + ii
    n10 = n00 + 1
    n01 = jn * ni1 + ii
    n11 = n01 + 1
    if diagonal == "right":
        right = np.ones(ii.shape, dtype=bool)
    elif diagonal == "left":
        right = np.zeros(ii.shape, dtype=bool)
    else:
        right = (ii + jj) % 2 == 0
    t1 = np.where(right[:, None], np.stack([n00, n10, n11], 1), np.stack([n00, n10, n01], 1))
    t2 = np.where(right[:, None], np.stack([n00, n11, n01], 1), np.stack([n10, n11, n01], 1))
    elements = np.empty((2 * len(ii), 3), dtype=np.int64)
    elements[0::2] = t1
    elements[1::2] = t2
    elem_i = np.repeat(ii, 2)

    j = np.arange(n_j)
    jn = (j + 1) % n_rows
    i = np.arange(n_i)
    edges = {
        "i0": np.stack([jn * ni1, j * ni1], axis=1),
        "i1": np.stack([j * ni1 + n_i, jn * ni1 + n_i], axis=1),
    }
    if not wrap_j:
        edges["j0"] = np.stack([i, i + 1], axis=1)
        edges["j1"] = np.stack([n_j * ni1 + i + 1, n_j * ni1 + i], axis=1)
    return elements, edges, elem_i


def rectangle_mesh_from_coords(
    x: Sequence[float], y: Sequence[float], diagonal: str = "right"
) -> Mesh:
    """Tensor-product triangulation of a rectangle from grid-line coordinates.

    Parameters
    ----------
    x, y:
        Strictly increasing grid-line coordinates [m].  Non-uniform spacing is
        allowed, which makes it easy to put a grid line on a material
        interface or to refine towards a surface.
    diagonal:
        How each grid cell is split into two triangles: ``"right"`` (default,
        all diagonals from lower-left to upper-right), ``"left"`` or
        ``"alternate"`` (union-jack pattern).  With a uniform direction every
        interior node has the same six-element patch, so consistent loads and
        lumped heat capacities are uniform on a uniform grid; the mirror-
        symmetric ``"alternate"`` pattern gives nodes with eight and with four
        elements in turn, which adds an O(h^2) ripple to problems with
        distributed sources.

    Returns
    -------
    Mesh
        With boundary groups ``"left"`` (x = x[0]), ``"right"`` (x = x[-1]),
        ``"bottom"`` (y = y[0]) and ``"top"`` (y = y[-1]).  All elements are in
        region 0; use :meth:`Mesh.set_regions` for several materials.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("x and y must be 1D arrays with at least two entries")
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("x and y must be strictly increasing")
    xx, yy = np.meshgrid(x, y, indexing="xy")
    nodes = np.column_stack([xx.ravel(), yy.ravel()])
    elements, edges, _ = _structured(len(x) - 1, len(y) - 1, False, diagonal)
    boundaries = {
        "left": edges["i0"],
        "right": edges["i1"],
        "bottom": edges["j0"],
        "top": edges["j1"],
    }
    return Mesh(nodes, elements, boundaries=boundaries)


def rectangle_mesh(
    lx: float,
    ly: float,
    nx: int,
    ny: int,
    origin: tuple[float, float] = (0.0, 0.0),
    diagonal: str = "right",
) -> Mesh:
    """Uniform triangulation of the rectangle ``[x0, x0+lx] x [y0, y0+ly]``.

    ``nx`` and ``ny`` are the numbers of divisions; the mesh has
    ``(nx+1)(ny+1)`` nodes and ``2 nx ny`` triangles.  Boundary groups:
    ``"left"``, ``"right"``, ``"bottom"``, ``"top"``.
    """
    if lx <= 0 or ly <= 0:
        raise ValueError("lx and ly must be positive")
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be >= 1")
    x = origin[0] + np.linspace(0.0, lx, nx + 1)
    y = origin[1] + np.linspace(0.0, ly, ny + 1)
    return rectangle_mesh_from_coords(x, y, diagonal)


def annulus_mesh(
    r_i: float,
    r_o: float,
    n_r: int | Sequence[int],
    n_theta: int,
    *,
    interfaces: Sequence[float] = (),
    theta_start: float = 0.0,
    theta_end: float | None = None,
    diagonal: str = "right",
) -> Mesh:
    """Structured mesh of an annulus (tube wall) or an annulus sector.

    Parameters
    ----------
    r_i, r_o:
        Inner and outer radius [m], ``0 < r_i < r_o``.
    n_r:
        Number of radial divisions.  With ``interfaces`` given it is the
        number of divisions *per layer* (an int applies to every layer, a
        sequence gives one value per layer, innermost first).
    n_theta:
        Number of circumferential divisions over the modelled angle.
    interfaces:
        Radii of material interfaces, ``r_i < r_1 < ... < r_o`` [m].  A grid
        circle is placed on each, and the layers get region ids 0, 1, ...
        from the inside outwards (e.g. fouling layer = 0, tube metal = 1).
    theta_start, theta_end:
        Angular extent [rad].  The default ``theta_end = theta_start + 2 pi``
        gives the closed ring.
    diagonal:
        Quad-splitting pattern, see :func:`rectangle_mesh_from_coords`.

    Returns
    -------
    Mesh
        Boundary groups ``"inner"`` (r = r_i) and ``"outer"`` (r = r_o); a
        sector additionally has ``"theta_start"`` and ``"theta_end"``, which
        are symmetry (adiabatic) planes unless a condition is applied.

    Notes
    -----
    The circles are represented by ``n_theta`` straight chords, so lengths and
    heat rates carry a geometric error of order ``(dtheta)^2``.
    """
    if not 0.0 < r_i < r_o:
        raise ValueError("require 0 < r_i < r_o")
    radii = np.array([r_i, *interfaces, r_o], dtype=float)
    if np.any(np.diff(radii) <= 0):
        raise ValueError("interfaces must be strictly increasing and inside (r_i, r_o)")
    n_layers = len(radii) - 1
    if np.isscalar(n_r):
        n_per_layer = [int(n_r)] * n_layers
    else:
        n_per_layer = [int(n) for n in n_r]  # type: ignore[union-attr]
        if len(n_per_layer) != n_layers:
            raise ValueError("n_r must give one value per radial layer")
    if min(n_per_layer) < 1:
        raise ValueError("n_r must be >= 1")

    if theta_end is None:
        theta_end = theta_start + 2.0 * np.pi
    span = theta_end - theta_start
    if span <= 0.0 or span > 2.0 * np.pi * (1.0 + 1e-12):
        raise ValueError("require 0 < theta_end - theta_start <= 2 pi")
    full = abs(span - 2.0 * np.pi) < 1e-12
    if n_theta < (3 if full else 1):
        raise ValueError("n_theta too small")

    r_parts = [np.array([radii[0]])]
    layer_of_div: list[int] = []
    for layer, n in enumerate(n_per_layer):
        r_parts.append(np.linspace(radii[layer], radii[layer + 1], n + 1)[1:])
        layer_of_div += [layer] * n
    r = np.concatenate(r_parts)
    n_i = len(r) - 1
    if full:
        theta = theta_start + span * np.arange(n_theta) / n_theta
    else:
        theta = np.linspace(theta_start, theta_end, n_theta + 1)
    rr, tt = np.meshgrid(r, theta, indexing="xy")
    nodes = np.column_stack([(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()])

    elements, edges, elem_i = _structured(n_i, n_theta, full, diagonal)
    boundaries = {"inner": edges["i0"], "outer": edges["i1"]}
    if not full:
        boundaries["theta_start"] = edges["j0"]
        boundaries["theta_end"] = edges["j1"]
    regions = np.asarray(layer_of_div, dtype=np.int64)[elem_i]
    return Mesh(nodes, elements, regions=regions, boundaries=boundaries)
