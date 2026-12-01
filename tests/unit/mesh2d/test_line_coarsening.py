"""Free cuts beside two material guides on a growing Quad4 front."""
import unittest
from unittest.mock import patch

import numpy as np

from mesher.mesh2d.adapter import _full, generate_full_adaptive_mesh, generate_layer_adaptive_mesh
from mesher.mesh2d.adapter.layer import _mesher
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh


def _seed():
    # The two LINEs bordering x=-20 each have two source intervals.
    return generate_rectilinear_mesh(1000, [-37.5, -25, -20, -5, 0, 65], [0, 30, 60])


def _guides(bottom, hard_x):
    return np.array([[(x, bottom), (x, 900)] for x in hard_x], dtype=float)


def _full_mesh(*, next_size=500, bottom=-520, hard_x=(-20, 0), orientation=None, seed=None):
    if seed is None:
        seed = _seed()
    outer = np.array([[-650, bottom], [750, bottom], [750, 900], [-650, 900]], dtype=float)
    guides = _guides(bottom, hard_x)
    orientation = np.eye(2) if orientation is None else np.asarray(orientation)
    # The node setter also restores CCW element order after a reflection.
    seed.nodes = seed.nodes[:, :2] @ orientation.T
    result = generate_full_adaptive_mesh(
        seed, [125, next_size, 400], outer_outline=outer @ orientation.T,
        pattern_lines=guides @ orientation.T,
    )
    return result, seed.nodes[:, :2] @ orientation


def _first_front_stations(xy, outline):
    points = xy[outline]
    mask = (np.isclose(points[:, 1], -62.5) &
            (points[:, 0] >= -37.5 - 1e-8) & (points[:, 0] <= 1e-8))
    return np.sort(points[mask, 0])


class LineCoarseningTests(unittest.TestCase):
    def test_pair_absorbs_free_cuts_before_a_thick_layer(self):
        for name, orientation in (("original", None), ("quarter turn", [[0, -1], [1, 0]]),
                                  ("mirror", [[-1, 0], [0, 1]])):
            with self.subTest(orientation=name):
                result, xy = _full_mesh(orientation=orientation)
                outline, = result.layer_outlines[0]
                np.testing.assert_allclose(_first_front_stations(xy, outline), [-37.5, -20, 0])

                # The bottom face of the 125-unit layer feeds a 250-deep band.
                quads = xy[result.mesh.elements]
                lo, hi = quads.min(axis=1), quads.max(axis=1)
                strip = ((lo[:, 0] >= -20 - 1e-8) & (hi[:, 0] <= 1e-8) &
                         (lo[:, 1] < -185) & (hi[:, 1] > -185))
                self.assertEqual(strip.sum(), 1)
                np.testing.assert_allclose(hi[strip] - lo[strip], [[20, 250]])

                patch = ((lo[:, 0] >= -37.5 - 1e-8) & (hi[:, 0] <= 1e-8) &
                         (lo[:, 1] >= -62.5 - 1e-8) & (hi[:, 1] <= 1e-8))
                ratios = EditorMesh2D.jacobian_ratios(result.mesh, np.flatnonzero(patch), sampling="gauss")
                self.assertGreaterEqual(ratios.min(), .4)
                layer = result.diagnostics["layers"][0][0]
                bottom_sections = {s["section_id"] for s in layer["section_details"]
                                   if patch[s["element_start"]]}
                record, = [r for r in layer["line_coarsenings"]
                           if set(r["section_ids"]) == bottom_sections]
                self.assertAlmostEqual(record["next_depth"], 250)
                self.assertGreaterEqual(record["before_ratio"], 20)
                self.assertLessEqual(record["after_ratio"], .5 * record["before_ratio"])
                self.assertAlmostEqual(record["min_gauss_jacobian_ratio"], ratios.min())

    def test_shallow_or_wall_limited_next_step_preserves_straight_cuts(self):
        for options in (dict(next_size=125), dict(bottom=-76)):
            with self.subTest(**options):
                result, xy = _full_mesh(**options)
                outline, = result.layer_outlines[0]
                np.testing.assert_allclose(_first_front_stations(xy, outline),
                                           [-37.5, -25, -20, -5, 0])

    def test_short_interval_between_free_lines_does_not_trigger(self):
        # Only x=-20 is a pattern. The two 8-wide intervals border free
        # seams, while both free cuts are 20 units away from the pattern.
        stations = [-48, -40, -20, 0, 8]
        seed = generate_rectilinear_mesh(1000, stations, [0, 30, 60])
        result, xy = _full_mesh(seed=seed, hard_x=(-20,))
        self.assertFalse(result.diagnostics["layers"][0][0].get("line_coarsenings"))
        points = xy[result.layer_outlines[0][0]]
        on_span = (np.isclose(points[:, 1], -62.5) &
                   (points[:, 0] >= -48 - 1e-8) & (points[:, 0] <= 8 + 1e-8))
        np.testing.assert_allclose(np.sort(points[on_span, 0]), stations)

    def test_ordinary_ring_fits_when_budget_excludes_optional_pair(self):
        # This seed's ordinary 125-unit ring uses 14 straight cells and four corners.
        generate = _full._generate_layer_adaptive_mesh

        def limit_first_ring(mesh, outline, size, **options):
            if size == 125:
                options["max_added_elements"] = 18
            return generate(mesh, outline, size, **options)

        with patch.object(_full, "_generate_layer_adaptive_mesh", limit_first_ring):
            result, xy = _full_mesh()
        record, = result.diagnostics["layers"][0]
        self.assertEqual(record["added_elements"], 18)
        self.assertFalse(record.get("line_coarsenings"))
        np.testing.assert_allclose(_first_front_stations(xy, result.layer_outlines[0][0]),
                                   [-37.5, -25, -20, -5, 0])

    def test_world_quality_failure_rebuilds_unmodified_front(self):
        # Reject the committed pair after smoothing. Candidate checks still
        # see actual quality, so the first selection must be built and retried.
        jacobians = _mesher._quad_jacobian_ratios
        rejected = []

        def fail_bottom_pair(quads, sampling):
            values = jacobians(quads, sampling)
            if (len(quads) == 6 and np.allclose(quads.min(axis=(0, 1)), [-37.5, -62.5]) and
                    np.allclose(quads.max(axis=(0, 1)), [0, 0])):
                rejected.append(values.min())
                values[0] = .39
            return values

        with patch.object(_mesher, "_quad_jacobian_ratios", fail_bottom_pair):
            result, xy = _full_mesh()
        self.assertTrue(rejected)
        self.assertGreaterEqual(min(rejected), .4)
        self.assertFalse(result.diagnostics["layers"][0][0].get("line_coarsenings"))
        np.testing.assert_allclose(_first_front_stations(xy, result.layer_outlines[0][0]),
                                   [-37.5, -25, -20, -5, 0])

    def test_required_interior_cut_remains_a_material_interface(self):
        result, xy = _full_mesh(hard_x=(-20, -5, 0))
        for outline, in result.layer_outlines[:2]:
            points = xy[outline]
            bottom = points[np.isclose(points[:, 1], points[:, 1].min()), 0]
            for required in (-20, -5, 0):
                self.assertTrue(np.any(np.isclose(bottom, required)))

    def test_standalone_layer_uses_ordinary_line_selection(self):
        seed = _seed()
        outline, = EditorMesh2D.outlines(seed)
        result = generate_layer_adaptive_mesh(seed, outline, 125, expand_size=62.5,
                                              pattern_lines=_guides(-520, (-20, 0)))
        np.testing.assert_allclose(_first_front_stations(seed.nodes[:, :2], result.outline),
                                   [-37.5, -25, -20, -5, 0])
        self.assertFalse(result.diagnostics.get("line_coarsenings"))
