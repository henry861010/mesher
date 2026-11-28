"""Actual one-row bridges between compatible frozen or previously sampled fronts."""
import unittest

import numpy as np

from mesher.mesh2d.adapter import generate_full_adaptive_mesh
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle


class ContactBridgeTests(unittest.TestCase):
    def _mesh(self, gap, *, floor=None, offset=0., sizes=(1.,), patterns=(), reverse=False,
              right_pitch=1.):
        left = _cell_mesh(_block(), spacing=1.)
        right = generate_rectilinear_mesh(right_pitch, [0., 4.], [0., 4.])
        right.nodes[:, :2] += [4. + gap, offset]
        mesh = EditorMesh2D.merge(right, left) if reverse else EditorMesh2D.merge(left, right)
        nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_full_adaptive_mesh(
            mesh, sizes, outer_outline=_rectangle(-4., -4., 12., 9.),
            min_expand_ratio=floor, pattern_lines=patterns)
        np.testing.assert_array_equal(nodes, mesh.nodes[:len(nodes)])
        np.testing.assert_array_equal(cells, mesh.elements[:len(cells)])
        return mesh.nodes[mesh.elements[len(cells):], :2], result

    def _strip(self, cells, x0, x1, low, high):
        centers = cells.mean(axis=1)
        return cells[(centers[:, 0] > x0) & (centers[:, 0] < x1)
                     & (centers[:, 1] > low) & (centers[:, 1] < high)]

    def assert_direct_row(self, cells, x0, x1, low, high):
        strip = self._strip(cells, x0, x1, low, high)
        self.assertGreater(len(strip), 0)
        np.testing.assert_allclose(np.sort(strip[:, :, 0], axis=1),
                                   np.tile([x0, x0, x1, x1], (len(strip), 1)))
        for cap in [low, high]:
            ends = strip[np.isclose(strip[:, :, 1], cap)]
            self.assertEqual(len(ends), 2)
            np.testing.assert_allclose(np.sort(ends[:, 0]), [x0, x1])
        return strip

    def test_single_row_across_frozen_lips_and_end_caps_in_all_modes(self):
        for floor in [None, 0., .5]:
            with self.subTest(floor=floor):
                cells, result = self._mesh(.2, floor=floor, offset=1.)
                strip = self.assert_direct_row(cells, 4., 4.2, 1., 4.)
                self.assertEqual(len(strip), 3)
                reports = [r["contact_bridges"][0] for r in result.diagnostics["layers"][0]]
                self.assertEqual(reports[0], reports[1])
                self.assertEqual(reports[0]["added_elements"], 3)

    def test_edge_pitch_threshold_and_order_invariance(self):
        forward, _ = self._mesh(1., sizes=[2.])
        reverse, _ = self._mesh(1., sizes=[2.], reverse=True)
        for cells in (forward, reverse):
            self.assertEqual(len(self.assert_direct_row(cells, 4., 5., 0., 4.)), 4)
        beyond, _ = self._mesh(1.0001, sizes=[2.])
        strip = self._strip(beyond, 4., 5.0001, 0., 4.)
        self.assertTrue(np.isclose(strip[:, :, 0], 4.50005).any())

    def test_parallel_hard_line_and_incompatible_lips_take_constrained_path(self):
        for patterns, pitch in [([[(4.1, 0.), (4.1, 4.)]], 1.), ([], .5)]:
            with self.subTest(patterns=patterns, pitch=pitch):
                cells, result = self._mesh(.2, patterns=patterns, right_pitch=pitch)
                self.assertNotIn("contact_bridges", result.diagnostics["layers"][0][0])
                strip = self._strip(cells, 4., 4.2, 0., 4.)
                self.assertTrue(np.any(np.isclose(strip[:, :, 0], 4.1)))

    def test_transverse_hard_line_is_a_paired_edge_in_the_single_row(self):
        cells, _ = self._mesh(.2, patterns=[[(4., 2.), (4.2, 2.)]])
        strip = self.assert_direct_row(cells, 4., 4.2, 0., 4.)
        self.assertEqual(len(strip), 4)
        on_guide = strip[np.isclose(strip[:, :, 1], 2.)]
        np.testing.assert_allclose(np.sort(on_guide[:, 0]), [4., 4., 4.2, 4.2])

    def test_finite_crossing_inside_the_gap_preserves_both_endpoints(self):
        cells, _ = self._mesh(.2, patterns=[[(4.05, 2.), (4.15, 2.)]])
        for x in [4.05, 4.15]:
            self.assertTrue(np.any(np.all(np.isclose(cells, [x, 2.]), axis=-1)))

    def test_a_finite_guide_preserves_direct_pairs_at_both_ends_of_a_long_channel(self):
        for guide in ([(4.05, 6.), (4.15, 6.)], [(4.1, 5.), (4.1, 7.)]):
            with self.subTest(guide=guide):
                left = generate_rectilinear_mesh(1., [0., 4.], [0., 12.])
                right = generate_rectilinear_mesh(1., [4.2, 8.2], [0., 12.])
                mesh = EditorMesh2D.merge(left, right)
                original = mesh.elements.copy()
                result = generate_full_adaptive_mesh(
                    mesh, [1.], outer_outline=_rectangle(-4., -4., 12., 16.),
                    pattern_lines=[guide], min_expand_ratio=.5)
                np.testing.assert_array_equal(mesh.elements[:len(original)], original)
                cells = mesh.nodes[mesh.elements[len(original):], :2]
                for lo, hi in ((0., 4.), (8., 12.)):
                    self.assertEqual(len(self.assert_direct_row(cells, 4., 4.2, lo, hi)), 4)
                for tip in guide:
                    self.assertEqual(np.count_nonzero(np.all(np.isclose(mesh.nodes[:, :2], tip), axis=1)), 1)
                for layer in result.diagnostics["layers"][0]:
                    constrained = [r for r in layer["narrow_band_runs"] if r["target_kind"] == "seed"
                                   and r["method"] == "constrained"]
                    self.assertTrue(any(r["reason"] == "hard_constraint" for r in constrained))
                    for r in constrained:
                        lo, hi = np.asarray(r["target_segment"])[:, 1]
                        self.assertGreaterEqual(lo, 4.)
                        self.assertLessEqual(hi, 8.)

    def test_free_wall_finite_guide_and_opposite_seed_share_one_contact_patch(self):
        left = _cell_mesh(_block(), spacing=1.)
        right = generate_rectilinear_mesh(1., [4.2, 8.2], [0., 4.])
        mesh = EditorMesh2D.merge(left, right)
        nodes, original = mesh.nodes.copy(), mesh.elements.copy()
        guide = [(.25, 4.125), (3., 4.125)]
        result = generate_full_adaptive_mesh(
            mesh, [1.], min_expand_ratio=.5, pattern_lines=[guide], tolerance=.001,
            outer_outline=_rectangle(-.1, -4., 12., 9.))
        np.testing.assert_array_equal(mesh.nodes[:len(nodes)], nodes)
        np.testing.assert_array_equal(mesh.elements[:len(original)], original)
        cells = mesh.nodes[mesh.elements[len(original):], :2]
        self.assertEqual(len(self.assert_direct_row(cells, -.1, 0., 0., 4.)), 4)
        self.assertEqual(len(self.assert_direct_row(cells, 4., 4.2, 0., 4.)), 4)
        self.assertEqual(len(self.assert_direct_row(cells[:, :, ::-1], 4., 4.125, 1., 3.)), 2)
        for tip in guide:
            self.assertEqual(np.count_nonzero(np.all(np.isclose(mesh.nodes[:, :2], tip), axis=1)), 1)
        runs = [r for layer in result.diagnostics["layers"][0] for r in layer["narrow_band_runs"]]
        self.assertEqual({r["target_kind"] for r in runs if r["method"] == "direct"},
                         {"outline", "pattern", "seed"})
        self.assertTrue(any(r["target_kind"] == "pattern" and r["method"] == "constrained" for r in runs))
        for r in runs:
            if r["method"] == "direct":
                np.testing.assert_allclose(r["edge_length_range"], [1., 1.])

    def test_second_layer_uses_previously_sampled_lips(self):
        for floor in (None, .5):
            cells, result = self._mesh(1.2, floor=floor, sizes=[.5, .5])
            bridge, = result.diagnostics["layers"][1][0]["contact_bridges"]
            (x0, low), (x1, high) = bridge["bounds"]
            np.testing.assert_allclose([x0, x1], [4.5, 4.7])
            self.assert_direct_row(cells, x0, x1, low, high)
