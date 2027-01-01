"""Mesh generators, boundary groups, regions and interpolation."""

import numpy as np
import pytest

from femheat2d import Mesh, annulus_mesh, rectangle_mesh, rectangle_mesh_from_coords


def test_rectangle_counts_area_and_boundaries():
    mesh = rectangle_mesh(2.0, 1.0, 8, 4, origin=(1.0, -0.5))
    assert mesh.n_nodes == 9 * 5
    assert mesh.n_elements == 2 * 8 * 4
    assert np.all(mesh.areas() > 0.0)
    assert mesh.areas().sum() == pytest.approx(2.0)
    assert mesh.boundary_length("left") == pytest.approx(1.0)
    assert mesh.boundary_length("right") == pytest.approx(1.0)
    assert mesh.boundary_length("bottom") == pytest.approx(2.0)
    assert mesh.boundary_length("top") == pytest.approx(2.0)
    assert np.allclose(mesh.nodes[mesh.boundary_nodes("left"), 0], 1.0)
    assert np.allclose(mesh.nodes[mesh.boundary_nodes("top"), 1], 0.5)
    # the four groups together are exactly the free edges of the mesh
    n_group_edges = sum(len(e) for e in mesh.boundaries.values())
    assert n_group_edges == len(mesh.free_edges()) == 2 * (8 + 4)


@pytest.mark.parametrize("diagonal", ["alternate", "right", "left"])
def test_rectangle_diagonal_patterns_are_valid(diagonal):
    mesh = rectangle_mesh(1.0, 1.0, 3, 5, diagonal=diagonal)
    assert np.all(mesh.areas() > 0.0)
    assert mesh.areas().sum() == pytest.approx(1.0)


def test_graded_rectangle_and_regions():
    x = np.array([0.0, 0.1, 0.25, 0.5, 1.0])
    y = np.array([0.0, 0.3, 1.0])
    mesh = rectangle_mesh_from_coords(x, y)
    mesh.set_regions(lambda xc, yc: (xc > 0.25).astype(int))
    area = mesh.areas()
    assert area[mesh.regions == 0].sum() == pytest.approx(0.25)
    assert area[mesh.regions == 1].sum() == pytest.approx(0.75)


def test_full_annulus_geometry():
    r_i, r_o, n_t = 0.02, 0.03, 96
    mesh = annulus_mesh(r_i, r_o, 5, n_t)
    assert mesh.n_nodes == 6 * n_t
    assert mesh.n_elements == 2 * 5 * n_t
    assert set(mesh.boundaries) == {"inner", "outer"}
    assert np.allclose(np.hypot(*mesh.nodes[mesh.boundary_nodes("inner")].T), r_i)
    assert np.allclose(np.hypot(*mesh.nodes[mesh.boundary_nodes("outer")].T), r_o)
    # chords of a regular polygon: perimeter = 2 n r sin(pi / n)
    assert mesh.boundary_length("inner") == pytest.approx(2 * n_t * r_i * np.sin(np.pi / n_t))
    # polygonal area converges to the annulus area from below, O(dtheta^2)
    exact = np.pi * (r_o**2 - r_i**2)
    assert 0.0 < 1.0 - mesh.areas().sum() / exact < 1e-3
    assert len(mesh.free_edges()) == 2 * n_t


def test_annulus_sector_layers_and_groups():
    mesh = annulus_mesh(
        0.01, 0.02, [2, 3], 12, interfaces=[0.012], theta_start=0.0, theta_end=np.pi / 2
    )
    assert set(mesh.boundaries) == {"inner", "outer", "theta_start", "theta_end"}
    rc = np.hypot(*mesh.centroids().T)
    assert np.all(rc[mesh.regions == 0] < 0.012)
    assert np.all(rc[mesh.regions == 1] > 0.012 * np.cos(np.pi / 48))
    assert np.allclose(mesh.nodes[mesh.boundary_nodes("theta_start"), 1], 0.0)
    assert np.allclose(mesh.nodes[mesh.boundary_nodes("theta_end"), 0], 0.0, atol=1e-15)
    assert mesh.boundary_length("theta_start") == pytest.approx(0.01)


def test_clockwise_elements_are_reoriented_and_degenerate_rejected():
    nodes = [[0, 0], [1, 0], [0, 1], [1, 1]]
    mesh = Mesh(nodes, [[0, 2, 1], [1, 2, 3]])  # both clockwise
    assert np.all(mesh.areas() > 0.0)
    with pytest.raises(ValueError):
        Mesh([[0, 0], [1, 0], [2, 0]], [[0, 1, 2]])


def test_add_boundary_where_on_user_mesh():
    nodes = [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]
    elements = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    mesh = Mesh(nodes, elements)
    assert mesh.add_boundary_where("west", lambda x, y: x < 1e-9) == 1
    assert mesh.add_boundary_where("rest", lambda x, y: x > 1e-9) == 3
    assert sorted(mesh.boundary_nodes("west")) == [0, 3]
    with pytest.raises(ValueError):
        mesh.add_boundary_where("none", lambda x, y: x > 5.0)
    with pytest.raises(KeyError):
        mesh.boundary_nodes("missing")


def test_interpolation_reproduces_linear_field():
    mesh = rectangle_mesh(2.0, 1.0, 7, 5)
    f = lambda x, y: 3.0 - 2.0 * x + 5.0 * y  # noqa: E731
    rng = np.random.default_rng(0)
    pts = rng.random((50, 2)) * [2.0, 1.0]
    vals = mesh.interpolation_matrix(pts) @ f(*mesh.nodes.T)
    assert np.allclose(vals, f(pts[:, 0], pts[:, 1]), atol=1e-12)
    with pytest.raises(ValueError):
        mesh.interpolation_matrix([[3.0, 0.5]])
