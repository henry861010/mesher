import math
import unittest
from unittest.mock import patch

import numpy as np

from mesher.mesh2d.generators import generate_rectilinear_mesh_adjust as generate
from mesher.mesh2d.generators import generate_rectilinear_mesh_optimal
from mesher.mesh2d.generators import rectilinear_adjust
from mesher.mesh2d.generators._adjust_boundary import boundary_proposals
from mesher.mesh2d.generators._adjust_tracks import Supports
from mesher.mesh2d.generators._holed_geometry import OrthogonalDomain
from mesher.mesh2d.utils.segment_coverage import Segment, missing_constraint
from mesher.tolerance import resolve_tolerance


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def edge_ids(mesh):
    edges = np.stack((mesh.elements, np.roll(mesh.elements, -1, axis=1)), axis=2)
    return np.unique(np.sort(edges.reshape(-1, 2), axis=1), axis=0, return_counts=True)


def has_edge_chain(mesh, a, b):
    """Require an edge between each consecutive node on the requested segment."""
    xy = mesh.nodes[:, :2]
    a, b = np.asarray(a), np.asarray(b)
    delta = b - a
    offsets = xy - a
    length = np.linalg.norm(delta)
    cross = offsets[:, 0]*delta[1] - offsets[:, 1]*delta[0]
    along = offsets @ delta / (length*length)
    selected = np.flatnonzero((np.abs(cross) <= 1e-12*length)
                              & (along >= -1e-12) & (along <= 1 + 1e-12))
    nodes = selected[np.argsort(along[selected])]
    if len(nodes) < 2 or not np.all(xy[nodes[0]] == a) or not np.all(xy[nodes[-1]] == b):
        return False
    edges = set(map(tuple, edge_ids(mesh)[0]))
    return all(tuple(sorted(pair)) in edges for pair in zip(nodes, nodes[1:]))


class AdjustedGridTests(unittest.TestCase):
    def setUp(self):
        self.outer = rectangle(0, 0, 8, 4)
        self.patterns = np.array([[[1, 2.1], [3, 2.1]], [[5, 1.9], [7, 1.9]]])

    def assert_conforming(self, result, expected_area, target):
        mesh = result.mesh
        xy = mesh.nodes[mesh.elements, :2]
        edges = np.roll(xy, -1, axis=1) - xy
        directions = np.roll(edges, -1, axis=1)
        self.assertTrue(np.all(edges[..., 0]*directions[..., 1] > edges[..., 1]*directions[..., 0]))
        self.assertLessEqual(np.linalg.norm(edges, axis=2).max(), target*(1+1e-12))
        a, b = xy[:, 2]-xy[:, 0], xy[:, 3]-xy[:, 1]
        self.assertAlmostEqual(np.sum(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2, expected_area)
        self.assertTrue(np.all(mesh.nodes[:, 2] == 0))
        ids, counts = edge_ids(mesh)
        self.assertTrue(np.all((counts == 1) | (counts == 2)))
        boundary = set(map(tuple, ids[counts == 1]))
        for i, loop in enumerate([result.outer_outline, *result.hole_outlines]):
            self.assertEqual(len(loop) % 2, 0)
            pts = mesh.nodes[loop, :2]
            area = np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
            self.assertTrue(area > 0 if i else area < 0)
            for a, b in zip(loop, np.roll(loop, -1)):
                boundary.remove(tuple(sorted((a, b))))
        self.assertFalse(boundary)

    def test_sketch_and_transpose(self):
        for dim in ([0, 1], [1, 0]):
            p = self.patterns[:, :, dim]
            o = self.outer[:, dim]
            straight = generate_rectilinear_mesh_optimal(3, o, pattern_lines=p)
            result = generate(3, o, pattern_lines=p)
            self.assertEqual(straight.mesh.element_count, 15)
            self.assertEqual(result.mesh.element_count, 10)
            self.assertAlmostEqual(result.diagnostics["quality"]["maximum_aspect_ratio"], 2.1)
            self.assert_conforming(result, 32, 3)
            mesh = result.mesh
            edges = {tuple(map(tuple, pair)) for pair in mesh.nodes[edge_ids(mesh)[0], :2]}
            for a, b in [*p, [p[0, 1], p[1, 0]]]:
                self.assertIn(tuple(sorted((tuple(a), tuple(b)))), edges)

    def test_staggered_hole_tops_remove_thin_strip_in_both_axes(self):
        outer = rectangle(0, 0, 16, 10)
        for near_x, target, straight_count, count_limit, aspect_limit in (
            (10, 5., 17, 13, 1.4), (9, 3., 22, 22, 2.),
        ):
            holes = [rectangle(3, 3, 6, 7), rectangle(near_x, 3, 13, 7.1)]
            area = 160 - 12 - (13-near_x)*4.1
            for transform in (np.eye(2), np.array([[0, 1], [-1, 0]])):
                with self.subTest(near_x=near_x, transform=transform.tolist()):
                    rings = [hole @ transform for hole in holes]
                    outline = outer @ transform
                    straight = generate(target, outline, holes=rings, max_adjust_angle=0)
                    self.assertEqual(straight.mesh.element_count, straight_count)
                    self.assertGreater(straight.diagnostics["quality"]["maximum_aspect_ratio"], 29.)
                    result = generate(target, outline, holes=rings, max_elements=count_limit)
                    self.assert_conforming(result, area, target)
                    self.assertLessEqual(result.mesh.element_count, count_limit)
                    self.assertLessEqual(result.diagnostics["quality"]["maximum_aspect_ratio"],
                                         aspect_limit*(1+1e-12))
                    a, b = np.array([[6., 7.], [near_x, 7.1]]) @ transform
                    self.assertTrue(has_edge_chain(result.mesh, a, b))
                    self.assertEqual(len(result.hole_outlines), len(rings))
                    for ring, ids in zip(rings, result.hole_outlines):
                        self.assertTrue(set(map(tuple, ring)) <= set(map(tuple, result.mesh.nodes[ids, :2])))

    def test_concave_hole_tips_can_connect_through_material(self):
        # The solid material enters the slot between the two arms of one hole.
        hole = [[3, 2], [13, 2], [13, 7.1], [10, 7.1],
                [10, 3], [6, 3], [6, 7], [3, 7]]
        result = generate(5, rectangle(0, 0, 16, 10), holes=[hole])
        self.assert_conforming(result, 125.7, 5)
        self.assertTrue(has_edge_chain(result.mesh, [6, 7], [10, 7.1]))
        self.assertTrue(set(map(tuple, hole)) <= set(map(tuple, result.mesh.nodes[result.hole_outlines[0], :2])))

    def test_unchanged_thin_strip_cannot_mask_an_equal_count_improvement(self):
        # The bottom wall is only 0.05 below the holes. Its worst elements
        # still have AR 60 after the thin band near the upper corners is gone.
        outer = rectangle(0, 2.95, 16, 10)
        holes = [rectangle(3, 3, 6, 7), rectangle(9, 3, 13, 7.1)]
        straight = generate(3, outer, holes=holes, max_adjust_angle=0)
        result = generate(3, outer, holes=holes)
        self.assertEqual(result.mesh.element_count, straight.mesh.element_count)
        self.assertAlmostEqual(result.diagnostics["quality"]["maximum_aspect_ratio"], 60.)
        self.assertTrue(has_edge_chain(result.mesh, [6, 7], [9, 7.1]))
        self.assert_conforming(result, 84.4, 3)

    def test_tight_budget_cannot_override_the_quality_veto(self):
        outer = rectangle(0, 0, 14, 9.5)
        holes = [rectangle(1, 3.5, 5.5, 5.5), rectangle(9.5, 3.5, 12, 7)]
        opts = dict(holes=holes, max_adjust_distance=1.55, max_adjust_angle=43.83)
        straight = generate(4, outer, max_elements=20, **opts)
        self.assertEqual(straight.mesh.element_count, 20)
        self.assertAlmostEqual(straight.diagnostics["quality"]["maximum_aspect_ratio"], 3.5)
        # The only bridge fits in 18 elements, but raises the worst aspect
        # ratio of the affected cells from 2.67 to 4.
        with self.assertRaisesRegex(ValueError, "max_elements"):
            generate(4, outer, max_elements=18, **opts)

    def test_two_displacement_tiers_can_jointly_fit_tight_budget(self):
        outer = [[0, 0], [36, 0], [36, 10], [20, 10],
                 [20, 1], [16, 1], [16, 10], [0, 10]]
        holes = [rectangle(3, 3, 6, 7), rectangle(10, 3, 13, 7.03125),
                 rectangle(23, 3, 26, 7), rectangle(30, 3, 33, 7.25)]
        opts = dict(holes=holes, max_adjust_distance=.3)
        straight = generate(5, outer, max_adjust_angle=0, **opts)
        self.assertEqual(straight.mesh.element_count, 45)
        # Each merge alone needs 41 cells. A coarse-only first improvement
        # must survive until the second displacement tier can supply the rest.
        result = generate(5, outer, max_elements=37, **opts)
        self.assertEqual(result.mesh.element_count, 37)
        self.assertTrue(has_edge_chain(result.mesh, [6, 7], [10, 7.03125]))
        self.assertTrue(has_edge_chain(result.mesh, [26, 7], [30, 7.25]))
        self.assert_conforming(result, 275.15625, 5)
        with self.assertRaisesRegex(ValueError, "stage=adjusted_subdivision") as caught:
            generate(5, outer, max_elements=36, **opts)
        self.assertEqual(caught.exception.required, 37)
        self.assertEqual(caught.exception.diagnostics["boundary_joins"], 2)

    def test_tight_budget_preserves_pattern_quality_gate_in_other_room(self):
        outer = [[0, 0], [26, 0], [26, 10], [10, 10], [10, 1],
                 [7.5, 1], [7.5, 6.5], [0, 6.5]]
        holes = [rectangle(13, 3, 16, 7), rectangle(20, 3, 23, 7.125)]
        patterns = [[(1.5, 4), (3, 4)], [(5, 5), (6.5, 5)]]
        opts = dict(holes=holes, pattern_lines=patterns, max_adjust_distance=1.01, max_adjust_angle=31.)
        relaxed = generate(5, outer, **opts)
        self.assertEqual(relaxed.mesh.element_count, 39)
        self.assertGreaterEqual(relaxed.diagnostics["discarded_merges"], 1)
        self.assertFalse(has_edge_chain(relaxed.mesh, [3, 4], [5, 5]))
        # Keeping the vetoed pattern merge would use 34 cells, while
        # increasing the worst local aspect ratio from 3 to 4.
        with self.assertRaisesRegex(ValueError, "max_elements") as caught:
            generate(5, outer, max_elements=34, **opts)
        self.assertGreaterEqual(caught.exception.diagnostics["discarded_merges"], 1)

    def test_hole_connectors_respect_angle_and_group_span_limits(self):
        outer = rectangle(0, 0, 16, 10)
        holes = [rectangle(3, 3, 6, 7), rectangle(10, 3, 13, 7.125)]
        limit = math.degrees(math.atan(.125/4))
        for angle, distance, expected in [(limit, 1., True), (limit-.01, 1., False),
                                          (30., .125, False), (30., 0., False)]:
            with self.subTest(angle=angle, distance=distance):
                r = generate(5, outer, holes=holes, max_adjust_angle=angle,
                             max_adjust_distance=distance)
                self.assert_conforming(r, 135.625, 5)
                self.assertEqual(has_edge_chain(r.mesh, [6, 7], [10, 7.125]), expected)

    def test_staggered_hole_to_pattern_preserves_hard_crossing(self):
        hole = rectangle(3, 3, 6, 7)
        patterns = [[[10, 7.1], [13, 7.1]], [[11, 5], [11, 9]]]
        result = generate(5, rectangle(0, 0, 16, 10), holes=[hole], pattern_lines=patterns)
        self.assert_conforming(result, 148., 5)
        for a, b in patterns:
            self.assertTrue(has_edge_chain(result.mesh, a, b))
        self.assertIn((11, 7.1), set(map(tuple, result.mesh.nodes[:, :2])))
        self.assertTrue(has_edge_chain(result.mesh, [6, 7], [10, 7.1]))

    def test_perpendicular_pattern_splits_hole_connector_at_shared_node(self):
        holes = [rectangle(3, 3, 6, 7), rectangle(10, 3, 13, 7.1)]
        vertical = [[8., 0.], [8., 10.]]
        result = generate(5, rectangle(0, 0, 16, 10), holes=holes, pattern_lines=[vertical])
        self.assert_conforming(result, 135.7, 5)
        self.assertTrue(has_edge_chain(result.mesh, *vertical))
        self.assertTrue(has_edge_chain(result.mesh, [6, 7], [10, 7.1]))
        xy = result.mesh.nodes[:, :2]
        crossing, = np.flatnonzero(np.all(np.isclose(xy, [8, 7.05], rtol=0, atol=1e-12), axis=1))
        self.assertEqual(np.count_nonzero(result.mesh.elements == crossing), 4)

    def test_both_hole_track_families_meet_at_a_fixed_corner(self):
        holes = [rectangle(3, 3, 6, 7), rectangle(10, 3, 13, 7.1),
                 rectangle(3, 11, 6.1, 14)]
        result = generate(5, rectangle(0, 0, 16, 17), holes=holes)
        self.assert_conforming(result, 238.4, 5)
        for endpoint in ([10, 7.1], [6.1, 11]):
            self.assertTrue(has_edge_chain(result.mesh, [6, 7], endpoint))
        self.assertLess(result.diagnostics["quality"]["maximum_aspect_ratio"], 1.4)

    def test_intervening_hole_blocks_oblique_connector(self):
        holes = [rectangle(3, 3, 6, 7), rectangle(10, 3, 13, 7.1),
                 rectangle(7.5, 6.7, 8.5, 7.3)]
        result = generate(5, rectangle(0, 0, 16, 10), holes=holes)
        self.assert_conforming(result, 135.1, 5)
        self.assertFalse(has_edge_chain(result.mesh, [6, 7], [10, 7.1]))
        self.assertEqual(len(result.hole_outlines), len(holes))
        for hole, ids in zip(holes, result.hole_outlines):
            self.assertTrue(set(map(tuple, hole)) <= set(map(tuple, result.mesh.nodes[ids, :2])))

    def test_outer_outline_does_not_supply_a_boundary_connector(self):
        outer = [[0, 0], [16, 0], [16, 7.1], [10, 7.1], [10, 10], [0, 10]]
        result = generate(5, outer, holes=[rectangle(3, 3, 6, 7)])
        self.assert_conforming(result, 130.6, 5)
        self.assertFalse(has_edge_chain(result.mesh, [6, 7], [10, 7.1]))

    def test_equal_count_improves_pattern_aspect_ratio(self):
        outer = rectangle(0, 0, 8, 5)
        straight = generate(2.05, outer, pattern_lines=self.patterns, max_adjust_angle=0)
        result = generate(2.05, outer, pattern_lines=self.patterns)
        self.assertEqual(straight.mesh.element_count, 20)
        self.assertEqual(result.mesh.element_count, 20)
        self.assertLess(result.diagnostics["quality"]["maximum_aspect_ratio"], 2.12)
        self.assertTrue(has_edge_chain(result.mesh, self.patterns[0, 1], self.patterns[1, 0]))
        self.assert_conforming(result, 40, 2.05)

    def test_competing_merges_prefer_quality_within_straight_count(self):
        patterns = [[[1, 2], [2, 2]], [[4, 2.3], [5, 2.3]], [[8, 2.6], [9, 2.6]]]
        outer = rectangle(0, 0, 10, 5)
        straight = generate(3, outer, pattern_lines=patterns, max_adjust_angle=0)
        result = generate(3, outer, pattern_lines=patterns, max_adjust_distance=.5,
                          max_elements=straight.mesh.element_count)
        # The left merge gives 21 quads at aspect ratio 10. The right merge
        # leaves 24 at 6.67. Both fit below the common straight reference of 28.
        self.assertLessEqual(result.mesh.element_count, straight.mesh.element_count)
        self.assertLess(result.diagnostics["quality"]["maximum_aspect_ratio"], 6.67)
        self.assertTrue(has_edge_chain(result.mesh, [5, 2.3], [8, 2.6]))

    def test_competing_patterns_at_one_hole_corner_prefer_better_shape(self):
        outer = rectangle(0, 0, 16, 10)
        hole = rectangle(2, 3, 6, 7)
        patterns = [[(7, 7.5), (10, 7.5)], [(11, 6.875), (12, 6.875)]]
        result = generate(5, outer, holes=[hole], pattern_lines=patterns, max_adjust_distance=1.)
        # Both choices save cells compared to 33 at baseline. Reaching the
        # closer pattern would give 26 cells but a worse aspect ratio of 8.94.
        self.assertEqual(result.mesh.element_count, 27)
        self.assertAlmostEqual(result.diagnostics["quality"]["maximum_aspect_ratio"], 8.)
        self.assertTrue(has_edge_chain(result.mesh, [6, 7], [11, 6.875]))
        self.assertFalse(has_edge_chain(result.mesh, [6, 7], [7, 7.5]))

    def test_independent_same_offset_merges_must_each_fit_straight_count(self):
        # Two rooms communicate only below y=1. The left join saves five
        # cells. The right join would add a cell because its gap is target.
        # Combining both into one trial must not subsidize the second join.
        outer = [[0, 0], [36, 0], [36, 10], [20, 10],
                 [20, 1], [16, 1], [16, 10], [0, 10]]
        holes = [rectangle(3, 3, 6, 7), rectangle(10, 3, 13, 7.125),
                 rectangle(23, 3, 26, 7), rectangle(29, 3, 35, 7.125)]
        for levels, expected in (([], 56), ([1.5, 1.75, 2., 2.25, 2.5], 86)):
            with self.subTest(levels=levels):
                # Extra fixed rows in the right room make the combined trial
                # larger than straight. The good left merge must still survive.
                patterns = [[[20, y], [36, y]] for y in levels]
                result = generate(3, outer, holes=holes, max_adjust_distance=.18,
                                  pattern_lines=patterns)
                self.assertTrue(has_edge_chain(result.mesh, [6, 7], [10, 7.125]))
                self.assertFalse(has_edge_chain(result.mesh, [26, 7], [29, 7.125]))
                self.assertEqual(result.mesh.element_count, expected)
                self.assert_conforming(result, 262.875, 3)

    def test_independent_hole_ports_prefer_different_alternatives(self):
        outer = [[0, 0], [36, 0], [36, 10], [20, 10],
                 [20, 1], [16, 1], [16, 10], [0, 10]]
        holes = [rectangle(2, 3, 6, 7), rectangle(22, 3, 26, 7)]
        patterns = [[(7, 7.125), (8, 7.125)], [(9, 6.75), (10, 6.75)],
                    [(27, 7.25), (28, 7.25)], [(29, 6.875), (30, 6.875)]]
        result = generate(5, outer, holes=holes, pattern_lines=patterns, max_adjust_distance=.6)
        # Keeping both initial choices gives AR 16. Replacing both gives AR
        # 32. Replacing only the second port gives a worst ratio below 8.25.
        self.assertTrue(has_edge_chain(result.mesh, [6, 7], [7, 7.125]))
        self.assertTrue(has_edge_chain(result.mesh, [26, 7], [27, 7.25]))
        self.assertLess(result.diagnostics["quality"]["maximum_aspect_ratio"], 8.25)
        self.assert_conforming(result, 292., 5)

    def test_angle_and_distance_boundaries(self):
        outer = rectangle(0, 0, 8, 6)
        p = [[[1, 3.125], [3, 3.125]], [[5, 2.875], [7, 2.875]]]
        limit = math.degrees(math.atan(.125))
        for angle, distance, merges in [(limit, 1, 1), (limit-.001, 1, 0),
                                        (30, .25, 0), (30, .2501, 1), (0, 1, 0)]:
            result = generate(4, outer, pattern_lines=p, max_adjust_angle=angle,
                              max_adjust_distance=distance)
            self.assertEqual(result.diagnostics["shared_grid_lines"], merges)
        for height, gap in [(8, 20), (.25, .25), (1, 5), (.25, -1)]:
            p = [[[1, 1], [3, 1]], [[3+gap, 1+height], [5+gap, 1+height]]]
            r = generate(1, rectangle(0, 0, 28, 10), pattern_lines=p)
            self.assertEqual(r.diagnostics["shared_grid_lines"], 0)

    def test_size_limits_the_diagonal(self):
        p = [[[0, 1.1], [3, 1.1]], [[9, .9], [12, .9]]]
        for target, splits in [(4, 2), (7, 1)]:
            r = generate(target, rectangle(0, 0, 12, 2), pattern_lines=p)
            self.assert_conforming(r, 24, target)
            mesh = r.mesh
            pairs = mesh.nodes[edge_ids(mesh)[0], :2]
            oblique = np.all(pairs[:, 1] != pairs[:, 0], axis=1)
            self.assertEqual(oblique.sum(), splits)

    def test_competing_layout_and_cumulative_drift(self):
        p = [[[1, 2], [2, 2]], [[4, 2.3], [5, 2.3]], [[8, 2.6], [9, 2.6]]]
        result = generate(3, rectangle(0, 0, 10, 5), pattern_lines=p,
                          max_adjust_distance=.5, max_elements=21)
        self.assertEqual(result.mesh.element_count, 21)
        self.assertEqual(result.diagnostics["shared_grid_lines"], 1)
        self.assertGreater(result.diagnostics["competing_layouts"], 0)
        # The steeper left-hand bridge saves more sized elements than the right.
        edges = result.mesh.nodes[edge_ids(result.mesh)[0], :2]
        self.assertTrue(np.any(np.all(edges == [[2, 2], [4, 2.3]], axis=(1, 2))))

    def test_sizing_can_veto_an_angle_compatible_merge(self):
        result = generate(1, self.outer, pattern_lines=self.patterns)
        self.assertEqual(result.diagnostics["shared_grid_lines"], 0)
        self.assertGreater(result.diagnostics["discarded_merges"], 0)

    def test_hole_blocks_extension_and_original_crossings_survive(self):
        outer = rectangle(0, 0, 12, 8)
        hole = rectangle(4, 2, 8, 6)
        for end, on_right in [(3, False), (11, True)]:
            p = [[[-1, 4.25], [end, 4.25]], [[2, 0], [2, 7.5]],
                 [[4, 2.5], [4, 3.25]], [[5, 3.1], [6, 3.1]]]
            r = generate(3, outer, holes=[hole], pattern_lines=p)
            self.assert_conforming(r, 80, 3)
            mesh = r.mesh
            coords = set(map(tuple, mesh.nodes[:, :2]))
            expected = {(2, 4.25), (4, 4.25), (0, 4.25), (4, 2.5), (4, 3.25)}
            if end == 3:
                expected.add((3, 4.25))
            self.assertTrue(expected <= coords)
            self.assertEqual((8, 4.25) in coords, on_right)
            self.assertNotIn((5, 3.1), coords)
            centers = mesh.nodes[mesh.elements, :2].mean(axis=1)
            self.assertFalse(np.any((4 < centers[:,0]) & (centers[:,0] < 8)
                                    & (2 < centers[:,1]) & (centers[:,1] < 6)))

    def test_two_odd_holes_share_one_repair_strip(self):
        outer = rectangle(0, 0, 16, 10)
        holes = [rectangle(3, 3, 6, 7), rectangle(10, 3, 13, 7)]
        r = generate(10, outer, holes=holes, pattern_lines=[[[6, 5], [10, 5]]])
        self.assert_conforming(r, 136, 10)
        self.assertEqual(r.diagnostics["boundary_node_counts_before"], [16, 5, 5])
        self.assertEqual(r.diagnostics["boundary_node_counts_after"], [16, 6, 6])
        self.assertEqual(set(r.diagnostics["parity_repairs"][0]["boundaries"]), {1, 2})
        for loop, ids in zip(holes, r.hole_outlines):
            self.assertTrue(set(map(tuple, loop)) <= set(map(tuple, r.mesh.nodes[ids, :2])))

    def test_concave_outline_and_hole_boundary_anchors(self):
        outer = [[0,0], [12,0], [12,7], [9,7], [9,10], [0,10]]
        hole = [[2,2], [4,2], [6,2], [6,4], [4,4], [4,6], [2,6]]
        r = generate(2.6, outer[::-1], holes=[hole], pattern_lines=[[[1, 1], [9.5, 1]]])
        self.assert_conforming(r, 99, 2.6)
        self.assertIn((4, 2), set(map(tuple, r.mesh.nodes[r.hole_outlines[0], :2])))

    def test_reproducibility_and_input_validation(self):
        p = self.patterns.copy()
        r = generate(3, self.outer, pattern_lines=p)
        repeats = np.concatenate((p[::-1, ::-1], p, p+0.00001))
        again = generate(3, self.outer, pattern_lines=repeats)
        np.testing.assert_array_equal(p, self.patterns)
        np.testing.assert_array_equal(r.mesh.nodes, again.mesh.nodes)
        np.testing.assert_array_equal(r.mesh.elements, again.mesh.elements)
        self.assert_conforming(generate(2, self.outer), 32, 2)
        for opts in [dict(max_adjust_distance=-1), dict(max_adjust_angle=45),
                     dict(max_adjust_angle=True), dict(max_adjust_angle=float("nan")),
                     dict(holes=[rectangle(-1, 1, 3, 3)]), dict(pattern_lines=[[[1,1],[2,2]]]),
                     dict(max_elements=0), dict(tolerance=5)]:
            with self.assertRaises(ValueError):
                generate(3, self.outer, **opts)
        with self.assertRaisesRegex(ValueError, "max_elements"):
            generate(3, self.outer, pattern_lines=p, max_elements=9)

    def test_both_axis_families_share_and_preserve_a_hard_crossing(self):
        patterns = [[[1, 4.9], [4, 4.9]], [[6, 5.1], [9, 5.1]],
                    [[4.9, 1], [4.9, 4]], [[5.1, 6], [5.1, 9]],
                    [[2.5, 1], [2.5, 9]]]
        r = generate(6, rectangle(0, 0, 10, 10), pattern_lines=patterns)
        self.assert_conforming(r, 100, 6)
        self.assertEqual(r.diagnostics["shared_grid_lines"], 2)
        nodes = set(map(tuple, r.mesh.nodes[:, :2]))
        self.assertIn((2.5, 4.9), nodes)
        self.assertIn((5., 5.), nodes)

    def test_sparse_5000_finishes_inside_the_output_budget(self):
        lines = [[(4*i+1+.004*j, 2*j+2+.004*i), (4*i+3+.004*j, 2*j+2+.004*i)]
                 for j in range(100) for i in range(50)]
        r = generate(3, rectangle(0, 0, 200, 202), pattern_lines=lines, max_elements=100_000)
        self.assertEqual(r.mesh.element_count, 10_201)
        self.assertLess(r.diagnostics["candidate_comparisons"], 100_000)
        self.assert_conforming(r, 200*202, 3)

    def test_concentrated_pattern_levels_do_not_compare_against_every_hole(self):
        # Count planner work directly. These crowded fixed segments would
        # also impose an unrelated, large lower bound on final fine cells.
        holes = [rectangle(4*i+1, 3, 4*i+2, 7+.0001*(i % 2)) for i in range(800)]
        domain = OrthogonalDomain(rectangle(0, 0, 3206, 10), holes, resolve_tolerance(1e-6))
        patterns = [[(3201, 7.12+j*1e-5), (3203, 7.12+j*1e-5)] for j in range(5000)]
        stats = {}
        joins = boundary_proposals(domain, Supports(domain, patterns), 1., .5, stats)
        self.assertTrue(any(j.axis == 0 and j.first.end == 3198 and j.first.level == 7.0001
                            and j.second.start == 3201 and j.second.level == 7.12 for j in joins))
        self.assertLess(stats["boundary_candidate_comparisons"], 5000)
        self.assertLess(stats["boundary_intersection_checks"], 25000)

    def test_dense_budget_fails_before_coarse_allocation(self):
        n = 2500
        p = [[(0, i), (n+1, i)] for i in range(1, n+1)]
        p += [[(i, 0), (i, n+1)] for i in range(1, n+1)]
        with patch.object(rectilinear_adjust, "Grid", side_effect=AssertionError("allocated cells")):
            with self.assertRaisesRegex(ValueError, "stage=mandatory_crossings"):
                generate(n+1, rectangle(0, 0, n+1, n+1), pattern_lines=p, max_elements=100_000)

    def test_coverage_checks_edge_chains_even_if_endpoints_exist(self):
        mesh = generate(4, self.outer).mesh
        edges, _ = edge_ids(mesh)
        p = Segment(0, 0., 0., 8., "pattern_lines", 0)
        self.assertIsNone(missing_constraint(mesh, edges, [p]))
        keep = np.any(mesh.nodes[edges, 1] != 0, axis=1)
        self.assertIsNotNone(missing_constraint(mesh, edges[keep], [p]))
