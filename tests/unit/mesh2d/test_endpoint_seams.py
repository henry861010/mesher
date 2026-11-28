"""AM-003: finite hard guides and source corners can share an interior seam."""
from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

from mesher.mesh2d.adapter import QuadLayerError, generate_layer_adaptive_mesh
from mesher.mesh2d.adapter.layer import _mesher
from mesher.mesh2d.quality import MeshQualityChecker
from tests.unit.mesh2d.test_extend_quad_layer import _target_ids
from tests.unit.mesh2d.test_min_expand_ratio import _seed


def _guides(dx):
    return np.array([[(1., 3.2), (3., 3.2)], [(1. + dx, 3.4), (3. + dx, 3.4)]])


def _build(lines, *, rotate=False, **options):
    mesh, loop = _seed((0, 0, 4, 3), .25)
    if rotate:
        mesh.nodes[:, :2] = mesh.nodes[:, 1::-1] * [-1, 1]
        lines = np.asarray(lines)[..., ::-1] * [-1, 1]
    old_nodes, old_elements = mesh.nodes.copy(), mesh.elements.copy()
    result = generate_layer_adaptive_mesh(mesh, loop, 1., min_expand_ratio=.5,
                                          pattern_lines=lines, tolerance=.001, **options)
    np.testing.assert_array_equal(mesh.nodes[:len(old_nodes)], old_nodes)
    np.testing.assert_array_equal(mesh.elements[:len(old_elements)], old_elements)
    if rotate:
        mesh.nodes[:, :2] = mesh.nodes[:, 1::-1] * [1, -1]
    new = np.arange(len(old_elements), mesh.element_count)
    ar = MeshQualityChecker(mesh).calculate_aspect_ratio(new).values
    return mesh, result, ar


class EndpointSeamTests(unittest.TestCase):
    def assert_shared_chain(self, mesh, start, end):
        """Every subsegment has two owners, also at an imprinted intersection."""
        xy = mesh.nodes[:, :2]
        delta = np.subtract(end, start)
        offset = xy - start
        t = offset @ delta / (delta @ delta)
        on = abs(offset[:, 0] * delta[1] - offset[:, 1] * delta[0]) < 1e-12
        ids = np.flatnonzero(on & (t >= -1e-12) & (t <= 1 + 1e-12))
        ids = ids[np.argsort(t[ids])]
        np.testing.assert_allclose(xy[ids[[0, -1]]], [start, end], atol=1e-12, rtol=0)
        owners = Counter(tuple(sorted((a, b))) for cell in mesh.elements
                         for a, b in zip(cell, np.roll(cell, -1)))
        for a, b in zip(ids, ids[1:]):
            self.assertEqual(owners[tuple(sorted((a, b)))], 2)

    def test_aligned_and_shifted_guides(self):
        aligned, _, ar = _build(_guides(0.))
        self.assertLessEqual(ar.max(), 10. + 1e-9)
        # The two aligned guide intervals inherit the seed pitch in both rows.
        for x in np.arange(1., 3.01, .25):
            self.assert_shared_chain(aligned, (x, 3.), (x, 3.4))
        for shift in (-.002, .002):
            for rotate, reverse in ((False, False), (True, False), (False, True)):
                with self.subTest(shift=shift, rotate=rotate, reverse=reverse):
                    guides = _guides(shift)
                    mesh, result, ar = _build(guides[::-1] if reverse else guides, rotate=rotate)
                    self.assertLessEqual(ar.max(), 20.)
                    self.assertLess(np.percentile(ar, 95), 41.5)
                    front = mesh.nodes[result.outline, :2]
                    np.testing.assert_allclose(front[:, 1].max(), 4.4)
                    for guide in guides:
                        self.assert_shared_chain(mesh, *guide)
                    for lower, upper in zip(*guides):
                        self.assert_shared_chain(mesh, lower, upper)
                        self.assert_shared_chain(mesh, upper, [upper[0], 4.4])
                        self.assertFalse(np.any(np.all(np.isclose(front, [lower[0], 4.4]), axis=1)))
                    cells = np.round(mesh.nodes[mesh.elements, :2], decimals=12)
                    topology = {frozenset(map(tuple, cell)) for cell in cells}
                    if not rotate and not reverse:
                        reference = topology
                    else:
                        self.assertEqual(topology, reference)

    def test_seed_corner(self):
        guide = np.array([(.005, 3.125), (.21, 3.125)])
        mesh, result, ar = _build([guide])
        self.assertLess(ar.max(), 200.)
        self.assert_shared_chain(mesh, *guide)
        self.assert_shared_chain(mesh, (0., 3.), guide[0])
        self.assert_shared_chain(mesh, guide[0], (.005, 4.125))
        front = mesh.nodes[result.outline, :2]
        self.assertFalse(np.any(np.all(np.isclose(front, [0., 4.125]), axis=1)))

    def test_crossing_guides_and_junctions(self):
        for blocker in ([[(.5, 3.3), (3.5, 3.3)]], [[(3., 3.2), (3., 3.6)]],
                        [[(3., 3.1), (3., 3.6)]]):
            with self.subTest(blocker=blocker):
                guides = np.concatenate((_guides(.002), blocker))
                mesh, result, _ = _build(guides)
                for guide in guides:
                    self.assert_shared_chain(mesh, *guide)
                front = mesh.nodes[result.outline, :2]
                for x in (3., 3.002):
                    self.assertTrue(np.any(np.all(np.isclose(front, [x, 4.4]), axis=1)))

    def test_pinned_front(self):
        guides = _guides(.002)
        baseline, result, _ = _build(np.concatenate((guides, [[(.5, 3.3), (3.5, 3.3)]])))
        points = baseline.nodes[result.outline, :2]
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                mesh, loop = _seed((0, 0, 4, 3), .25)
                target = _target_ids(mesh, points)
                result = generate_layer_adaptive_mesh(mesh, loop, 1., min_expand_ratio=.5,
                                                      pattern_lines=guides, outline_o=target,
                                                      fixed_outer_boundary=fixed)
                self.assertTrue(set(target).issubset(result.outline))
                np.testing.assert_array_equal(mesh.nodes[target, :2], points)

    def test_only_faces_near_the_endpoints_change(self):
        guides = _guides(.002)
        with patch("mesher.mesh2d.adapter._constrained.shared_endpoint_partition", return_value=None):
            original, _, _ = _build(guides)
        repaired, _, _ = _build(guides)

        def bottom_and_side_cells(mesh):
            cells = mesh.nodes[mesh.elements, :2]
            selected = cells[cells[:, :, 1].max(axis=1) <= 3.]
            return {frozenset(map(tuple, cell)) for cell in selected}

        self.assertEqual(bottom_and_side_cells(original), bottom_and_side_cells(repaired))

    def test_rejected_candidate_replays_original_and_preserves_budget(self):
        validate = _mesher._validate_patch

        def reject_trial(working, nodes, quads, outline, data):
            if check.call_count == 1:
                raise QuadLayerError("trial rejected at final validation")
            return validate(working, nodes, quads, outline, data)

        # This corner guide has no complete projected source edge. Its first
        # candidate exercises the endpoint-seam repair and its own fallback.
        guide = [[(.005, 3.125), (.21, 3.125)]]
        with patch.object(_mesher, "_validate_patch", side_effect=reject_trial) as check:
            mesh, result, ar = _build(guide)
        self.assertEqual(check.call_count, 2)
        self.assertAlmostEqual(ar.max(), 200.)
        self.assertNotIn("shared_endpoint_seams", result.diagnostics["constrained_region"])
        self.assert_shared_chain(mesh, *guide[0])

        # The original corner partition fits exactly. The extra trial element
        # would exceed the limit, so the original 93 cells must still succeed.
        _, _, ar = _build(guide, max_added_elements=93)
        self.assertEqual(len(ar), 93)
        self.assertAlmostEqual(ar.max(), 200.)
        mesh, loop = _seed((0, 0, 4, 3), .25)
        old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
        with self.assertRaises(QuadLayerError) as error:
            generate_layer_adaptive_mesh(mesh, loop, 1., pattern_lines=guide,
                                         min_expand_ratio=.5, max_added_elements=92)
        self.assertEqual(error.exception.code, "element_limit_exceeded")
        np.testing.assert_array_equal(mesh.nodes, old_nodes)
        np.testing.assert_array_equal(mesh.elements, old_cells)
