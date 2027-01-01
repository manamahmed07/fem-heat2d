"""Element-level checks: quadrature rule, closed-form matrices, patch test."""

import numpy as np
import pytest
from scipy.spatial import Delaunay

from femheat2d import HeatModel, Material, Mesh, rectangle_mesh
from femheat2d.post import TRIANGLE_RULE_7


def _quad_points(mesh):
    bary, w = TRIANGLE_RULE_7
    p = mesh.nodes[mesh.elements]
    xq = np.einsum("qi,mi->mq", bary, p[:, :, 0])
    yq = np.einsum("qi,mi->mq", bary, p[:, :, 1])
    return bary, w, xq, yq


def test_seven_point_rule_is_exact_to_degree_five():
    # int over the unit right triangle of x^a y^b = a! b! / (a + b + 2)!
    from math import factorial

    bary, w = TRIANGLE_RULE_7
    assert w.sum() == pytest.approx(1.0, abs=1e-14)
    x, y = bary[:, 1], bary[:, 2]
    for a in range(6):
        for b in range(6 - a):
            exact = factorial(a) * factorial(b) / factorial(a + b + 2)
            assert 0.5 * np.sum(w * x**a * y**b) == pytest.approx(exact, rel=1e-12)


def _skewed_mesh():
    mesh = rectangle_mesh(0.7, 0.4, 3, 2, origin=(0.2, 0.1))
    rng = np.random.default_rng(3)
    nodes = mesh.nodes + 0.03 * (rng.random(mesh.nodes.shape) - 0.5)
    return Mesh(nodes, mesh.elements)


@pytest.mark.parametrize("axisymmetric", [False, True])
def test_mass_matrix_matches_numerical_quadrature(axisymmetric):
    mesh = _skewed_mesh()
    mat = Material(k=1.0, rho=3.0, cp=7.0)
    model = HeatModel(mesh, mat, thickness=0.5, axisymmetric=axisymmetric)
    bary, w, xq, _ = _quad_points(mesh)
    weight = 2.0 * np.pi * xq if axisymmetric else np.full_like(xq, 0.5)
    ref = np.zeros((mesh.n_nodes, mesh.n_nodes))
    area = mesh.areas()
    for e, conn in enumerate(mesh.elements):
        local = np.einsum("q,qi,qj->ij", w * weight[e], bary, bary) * area[e] * 21.0
        ref[np.ix_(conn, conn)] += local
    m = model.mass_matrix().toarray()
    assert np.allclose(m, ref, rtol=1e-12, atol=1e-15)
    lumped = model.mass_matrix(lumped=True).toarray()
    assert np.allclose(np.diag(lumped), m.sum(axis=1), rtol=1e-12)
    assert np.count_nonzero(lumped - np.diag(np.diag(lumped))) == 0


@pytest.mark.parametrize("axisymmetric", [False, True])
def test_generation_vector_matches_numerical_quadrature(axisymmetric):
    mesh = _skewed_mesh()
    model = HeatModel(mesh, Material(k=1.0), axisymmetric=axisymmetric)
    model.add_heat_generation(4.0)
    bary, w, xq, _ = _quad_points(mesh)
    weight = 2.0 * np.pi * xq if axisymmetric else np.ones_like(xq)
    ref = np.zeros(mesh.n_nodes)
    for e, conn in enumerate(mesh.elements):
        ref[conn] += 4.0 * mesh.areas()[e] * np.einsum("q,qi->i", w * weight[e], bary)
    assert np.allclose(model.generation_vector(), ref, rtol=1e-12)


def test_axisymmetric_edge_matrix_matches_gauss_quadrature():
    mesh = rectangle_mesh(0.3, 0.2, 2, 2, origin=(0.1, 0.0))
    model = HeatModel(mesh, Material(k=1.0), axisymmetric=True)
    edges = np.array([[0, 4], [2, 3], [5, 1]])
    em = model._edge_matrices(edges)
    g, gw = np.polynomial.legendre.leggauss(3)
    s = 0.5 * (g + 1.0)
    shape = np.stack([1.0 - s, s], axis=1)
    for e, (i, j) in enumerate(edges):
        p1, p2 = mesh.nodes[i], mesh.nodes[j]
        length = np.hypot(*(p2 - p1))
        r = p1[0] + s * (p2[0] - p1[0])
        ref = np.einsum("q,qi,qj->ij", 0.5 * gw * 2.0 * np.pi * r * length, shape, shape)
        assert np.allclose(em[e], ref, rtol=1e-12)


def test_conductivity_matrix_is_symmetric_with_zero_row_sums():
    mesh = _skewed_mesh()
    for axi in (False, True):
        k = HeatModel(mesh, Material(k=2.5), axisymmetric=axi).conductivity_matrix()
        assert abs(k - k.T).max() < 1e-12
        assert np.allclose(k @ np.ones(mesh.n_nodes), 0.0, atol=1e-12)


def test_patch_test_on_unstructured_user_mesh():
    """A linear temperature field must be reproduced exactly on any mesh."""
    rng = np.random.default_rng(1)
    interior = rng.random((60, 2)) * 0.9 + 0.05
    s = np.linspace(0.0, 1.0, 9)
    border = np.concatenate(
        [
            np.column_stack([s, 0 * s]),
            np.column_stack([s, 0 * s + 1]),
            np.column_stack([0 * s[1:-1], s[1:-1]]),
            np.column_stack([0 * s[1:-1] + 1, s[1:-1]]),
        ]
    )
    pts = np.vstack([interior, border])
    mesh = Mesh(pts, Delaunay(pts).simplices)
    mesh.add_boundary_where("all", lambda x, y: np.ones_like(x, dtype=bool))
    exact = lambda x, y: 20.0 + 35.0 * x - 12.0 * y  # noqa: E731
    k = 4.0
    model = HeatModel(mesh, Material(k=k))
    model.add_temperature("all", exact)
    res = model.solve_steady()
    assert np.allclose(res.T, exact(*mesh.nodes.T), atol=1e-10)
    assert np.allclose(res.element_flux(), [-k * 35.0, k * 12.0], atol=1e-8)
    assert abs(res.heat_rate("all")) < 1e-9  # divergence-free field: no net heat
