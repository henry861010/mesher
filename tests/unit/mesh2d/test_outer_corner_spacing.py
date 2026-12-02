"""Regression cases for normal corner projections and fixed outer boundaries."""

import unittest

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import generate_layer_adaptive_mesh


def rectangle_grid(x, y):
    nx, ny = len(x), len(y)
    nodes = [[a, b] for b in y for a in x]
    quads = [[i, i + 1, i + 1 + nx, i + nx]
             for j in range(ny - 1) for i in range(j * nx, (j + 1) * nx - 1)]
    loop = [*range(0, nx * ny, nx), *range((ny - 1) * nx + 1, nx * ny),
            *range((ny - 1) * nx - 1, 0, -nx), *range(nx - 2, 0, -1)]
    return Mesh2D(nodes, quads), loop


def anchored_rectangle():
    mesh, loop = rectangle_grid([0, .9], [0, .6])
    guides = [[[-5, .6], [5, .6]], [[.9, -5], [.9, 5]], [[-.5, -5], [-.5, 5]]]
    return mesh, loop, guides


class TestOuterCornerSpacing(unittest.TestCase):
    def test_worse_current_aspect_preserves_normal_contacts(self):
        mesh, loop = rectangle_grid([0, 1], [0, 1])
        result = generate_layer_adaptive_mesh(mesh, loop, 2)
        for section in result.diagnostics["section_details"]:
            if section["kind"] == "OUTER":
                for key in ("left_ids", "right_ids"):
                    a, b = mesh.nodes[np.array(section[key])[[0, -1]], :2]
                    self.assertAlmostEqual(float(np.min(np.abs(a - b))), 0.)
        self.assertAlmostEqual(result.diagnostics["quality"]["max_aspect_ratio"], 2.)
        self.assertFalse(result.diagnostics.get("balanced_outer_contacts"))

    def test_fixed_target_keeps_its_uneven_intervals_and_node_ids(self):
        mesh, loop, guides = anchored_rectangle()
        target = np.array([[-.5, -1], [-.5, 0], [-.5, .6], [-.5, 1.6], [0, 1.6], [.9, 1.6],
                           [1.9, 1.6], [1.9, .6], [1.9, 0], [1.9, -1], [.9, -1], [0, -1]])
        target_ids = np.arange(mesh.node_count, mesh.node_count + len(target))
        mesh.nodes = np.vstack((mesh.nodes, np.column_stack((target, np.zeros(len(target))))))
        result = generate_layer_adaptive_mesh(mesh, loop, 1, pattern_lines=guides,
                                              outline_o=target_ids, fixed_outer_boundary=True)
        first = result.outline.index(target_ids[0])
        np.testing.assert_array_equal(np.roll(result.outline, -first), target_ids)
        np.testing.assert_array_equal(mesh.nodes[target_ids, :2], target)
        self.assertFalse(result.diagnostics.get("balanced_outer_contacts"))
