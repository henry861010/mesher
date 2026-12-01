"""Regression cases for tangential spacing of free OUTER corner contacts."""

import unittest
from unittest.mock import patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, generate_layer_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.adapter.layer import _mesher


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


def outer_section(result, source_id):
    return next(section for section in result.diagnostics["section_details"]
                if section["kind"] == "OUTER" and section["source_chains"] == [[source_id]])


def max_aspect(mesh, cells):
    xy = mesh.nodes[cells, :2]
    edges = np.linalg.norm(np.roll(xy, -1, axis=1) - xy, axis=2)
    return np.max(edges.max(axis=1) / edges.min(axis=1))


class TestOuterCornerSpacing(unittest.TestCase):
    def test_contacts_slide_on_both_supports_and_improve_the_following_layer(self):
        mesh, loop, guides = anchored_rectangle()
        old_nodes, old_quads = mesh.nodes.copy(), mesh.elements.copy()
        preview = plan_quad_sections(mesh, loop, 1, pattern_lines=guides)
        np.testing.assert_array_equal(mesh.nodes, old_nodes)
        np.testing.assert_array_equal(mesh.elements, old_quads)
        preview_corner = next(section for section in preview.sections
                              if section.kind == "OUTER" and section.source_chains == ((0,),))
        first = generate_layer_adaptive_mesh(mesh, loop, 1, pattern_lines=guides)
        corner = outer_section(first, 0)
        bottom, vertex, left = corner["outer_ids"]
        # The left contact slides along x=-.5 even though a finite guide covers that support.
        # Both contacts equalize their two neighboring intervals, originally (.5,.9) and (1,.6).
        np.testing.assert_allclose(mesh.nodes[[bottom, vertex, left], :2],
                                   [[.2, -1], [-.5, -1], [-.5, -.2]], atol=1e-12)
        np.testing.assert_allclose(preview_corner.outer_boundary,
                                   mesh.nodes[corner["outer_ids"], :2], atol=1e-12)
        for seam_id, node_id in [(preview_corner.left_seam, bottom), (preview_corner.right_seam, left)]:
            np.testing.assert_allclose(preview.seams[seam_id].points[-1], mesh.nodes[node_id, :2])
        np.testing.assert_array_equal(mesh.nodes[:len(old_nodes)], old_nodes)
        np.testing.assert_array_equal(mesh.elements[:len(old_quads)], old_quads)
        self.assertTrue(first.diagnostics["balanced_outer_contacts"])
        self.assertGreater(first.diagnostics["quality"]["min_scaled_jacobian"], 0)
        ring = mesh.elements[np.isin(mesh.elements, [bottom, left]).any(axis=1)]
        self.assertLess(max_aspect(mesh, ring), 2.0 - 1e-8)

        second = generate_layer_adaptive_mesh(mesh, first.outline, 2, pattern_lines=guides)
        # The two new LINEs attached to the southwest vertex previously had maximum aspect 4.
        sections = [section for section in second.diagnostics["section_details"]
                    if section["kind"] == "LINE" and vertex in section["source_chains"][0]]
        self.assertEqual(len(sections), 2)
        adjacent = np.vstack([mesh.elements[section["element_start"]:section["element_end"]]
                              for section in sections])
        self.assertLess(max_aspect(mesh, adjacent), 4.0 - 1e-8)
        self.assertGreater(second.diagnostics["quality"]["min_scaled_jacobian"], 0)

    def test_transverse_pattern_pins_just_one_arm(self):
        mesh, loop, guides = anchored_rectangle()
        guides.append([[0, -5], [0, 0]])
        result = generate_layer_adaptive_mesh(mesh, loop, 1, pattern_lines=guides)
        corner = outer_section(result, 0)
        bottom_seam = mesh.nodes[corner["left_ids"], :2]
        np.testing.assert_allclose(bottom_seam[:, 0], 0., atol=1e-12)
        np.testing.assert_allclose(bottom_seam[[0, -1]], [[0, 0], [0, -1]], atol=1e-12)
        left = mesh.nodes[corner["right_ids"][-1], :2]
        self.assertAlmostEqual(left[0], -.5)
        self.assertLess(left[1], -1e-8)

    def test_balancing_backtracks_and_moves_seam_midpoint_with_the_endpoint(self):
        mesh, loop = rectangle_grid([0, .25, 1, 2, 3, 4], [0, .15, 1, 2, 3, 4])
        guides = [[[.25, -10], [.25, 0]], [[-10, .15], [0, .15]],
                  [[-.5, 2], [-.5, 3]], [[2, -.5], [3, -.5]]]
        result = generate_layer_adaptive_mesh(mesh, loop, 1, pattern_lines=guides)
        corner = outer_section(result, 0)
        seam = mesh.nodes[corner["right_ids"], :2]
        self.assertEqual(len(seam), 3)
        self.assertAlmostEqual(seam[-1, 0], -.5)
        # A full midpoint move to y=-.175 worsens the local aspect. A smaller step is feasible.
        self.assertGreater(seam[-1, 1], -.175 + 1e-8)
        self.assertLess(seam[-1, 1], -1e-8)
        np.testing.assert_allclose(seam[1], (seam[0] + seam[-1]) / 2, atol=1e-12)
        adjacent = mesh.elements[np.isin(mesh.elements, corner["right_ids"][1:]).any(axis=1)]
        self.assertLessEqual(max_aspect(mesh, adjacent), 2.0 + 1e-12)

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

    def test_certification_failure_restores_original_contacts_and_diagnostics(self):
        mesh, loop, guides = anchored_rectangle()
        check = _mesher._validate_patch
        rejected = []

        def reject_shifted_corner(source, nodes, cells, outline, data):
            check(source, nodes, cells, outline, data)
            world = data["_represented_world_nodes"][:, :2]
            on_bottom = np.isclose(world[:, 1], -1, rtol=0, atol=1e-12)
            if np.any(on_bottom & (world[:, 0] > 1e-8) & (world[:, 0] < .9 - 1e-8)):
                rejected.append(True)
                raise QuadLayerError("unable to certify adjusted corner")

        with patch.object(_mesher, "_validate_patch", side_effect=reject_shifted_corner):
            result = generate_layer_adaptive_mesh(mesh, loop, 1, pattern_lines=guides)
        self.assertTrue(rejected)
        corner = outer_section(result, 0)
        np.testing.assert_allclose(mesh.nodes[corner["outer_ids"], :2],
                                   [[0, -1], [-.5, -1], [-.5, 0]], atol=1e-12)
        self.assertFalse(result.diagnostics.get("balanced_outer_contacts"))
        self.assertAlmostEqual(result.diagnostics["quality"]["min_scaled_jacobian"], 1.)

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
