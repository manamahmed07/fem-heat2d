"""Post-processing helpers that need only a mesh and a nodal field."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .mesh import Mesh

__all__ = ["element_gradients", "nodal_average", "l2_error", "TRIANGLE_RULE_7"]

# Seven-point, degree-5 symmetric quadrature rule for the triangle
# (Dunavant 1985).  Rows of the first array are barycentric coordinates, the
# second array holds the weights (they sum to 1; multiply by the area).
_A1, _B1 = 0.059715871789770, 0.470142064105115
_A2, _B2 = 0.797426985353087, 0.101286507323456
TRIANGLE_RULE_7: tuple[np.ndarray, np.ndarray] = (
    np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [_A1, _B1, _B1],
            [_B1, _A1, _B1],
            [_B1, _B1, _A1],
            [_A2, _B2, _B2],
            [_B2, _A2, _B2],
            [_B2, _B2, _A2],
        ]
    ),
    np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3),
)


def element_gradients(mesh: Mesh, T: np.ndarray) -> np.ndarray:
    """Temperature gradient in every element, shape ``(M, 2)`` [K/m].

    With linear triangles the gradient is constant per element:
    ``grad T = sum_i T_i (b_i, c_i) / (2 A)``.
    """
    T = np.asarray(T, dtype=float)
    b, c, area = mesh.shape_gradients()
    te = T[mesh.elements]
    gx = (b * te).sum(axis=1) / (2.0 * area)
    gy = (c * te).sum(axis=1) / (2.0 * area)
    return np.column_stack([gx, gy])


def nodal_average(mesh: Mesh, element_values: np.ndarray) -> np.ndarray:
    """Area-weighted average of element values at the nodes.

    ``element_values`` has shape ``(M,)`` or ``(M, d)``; the result has shape
    ``(N,)`` or ``(N, d)``.  Useful for plotting a smoothed heat-flux field.
    Values are averaged across material interfaces as well, where the true
    flux component tangential to the interface is discontinuous.
    """
    v = np.asarray(element_values, dtype=float)
    squeeze = v.ndim == 1
    v = v.reshape(mesh.n_elements, -1)
    area = mesh.areas()
    num = np.zeros((mesh.n_nodes, v.shape[1]))
    den = np.zeros(mesh.n_nodes)
    for i in range(3):
        np.add.at(num, mesh.elements[:, i], v * area[:, None])
        np.add.at(den, mesh.elements[:, i], area)
    out = num / den[:, None]
    return out[:, 0] if squeeze else out


def l2_error(
    mesh: Mesh, T: np.ndarray, exact: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> float:
    """L2 norm of ``T_h - exact`` over the mesh, ``sqrt(int (T_h - T)^2 dA)``.

    The integral is evaluated with a 7-point degree-5 rule in every element,
    ``T_h`` being the piecewise-linear finite-element field.
    """
    T = np.asarray(T, dtype=float)
    bary, w = TRIANGLE_RULE_7
    p = mesh.nodes[mesh.elements]  # (M, 3, 2)
    te = T[mesh.elements]  # (M, 3)
    xq = np.einsum("qi,mi->mq", bary, p[:, :, 0])
    yq = np.einsum("qi,mi->mq", bary, p[:, :, 1])
    tq = np.einsum("qi,mi->mq", bary, te)
    diff = tq - np.asarray(exact(xq, yq), dtype=float)
    return float(np.sqrt(np.sum(mesh.areas()[:, None] * w[None, :] * diff**2)))
