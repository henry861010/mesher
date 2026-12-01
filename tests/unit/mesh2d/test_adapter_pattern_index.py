"""Search contracts and deterministic work regressions for adaptive pattern guides."""
import unittest
from unittest.mock import patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import generate_full_adaptive_mesh, generate_layer_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.adapter.layer._old_mesh import old_pattern_geometry
from mesher.mesh2d.adapter.layer._pattern_index import PatternFrame, PatternIndex, measure_pattern_work
from mesher.mesh2d.adapter.layer._patterns import AxisPattern, union_patterns
from mesher.mesh2d.adapter.layer._planning.source import _prepare, _validate_old_patterns
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh


class AdapterPatternIndexTests(unittest.TestCase):
    def test_section_output_matches_unfiltered_geometry(self):
        mesh = generate_rectilinear_mesh(1., [0, 4], [0, 4])
        outline, = EditorMesh2D.outlines(mesh)
        lines = [[[2, -200], [2, 200]], [[-2, 5], [2, 5]], [[2, 5], [6, 5]],
                 [[6, 5], [2, 5]], [[200, 200], [202, 200]]]
        def plan():
            return plan_quad_sections(mesh, outline, 1., pattern_lines=lines)
        indexed = plan()
        with patch.object(PatternFrame, "nearby", lambda frame, *a, **kw: list(frame)), \
             patch.object(PatternFrame, "merged_near", lambda frame, points: union_patterns(frame, frame.tol)), \
             patch.object(PatternFrame, "anchors", lambda frame, points: np.vstack([p.points for p in frame])):
            scanned = plan()
        np.testing.assert_array_equal(indexed.front, scanned.front)
        self.assertEqual(indexed.edge_expansion, scanned.edge_expansion)
        self.assertEqual(len(indexed.seams), len(scanned.seams))
        self.assertEqual(len(indexed.sections), len(scanned.sections))
        for actual, expected in zip(indexed.seams, scanned.seams):
            np.testing.assert_array_equal(actual.points, expected.points)
            self.assertEqual((actual.owners, actual.pattern_ids), (expected.owners, expected.pattern_ids))
        for actual, expected in zip(indexed.sections, scanned.sections):
            np.testing.assert_array_equal(actual.outer_boundary, expected.outer_boundary)
            self.assertEqual((actual.source_chains, actual.left_seam, actual.right_seam, actual.pattern_ids),
                             (expected.source_chains, expected.left_seam, expected.right_seam, expected.pattern_ids))

    def test_candidates_match_scan_for_all_query_types(self):
        rng = np.random.default_rng(192)
        starts = rng.integers(-40, 40, (128, 2))
        ends = starts.copy()
        ends[np.arange(128), np.arange(128) % 2] += rng.integers(1, 50, 128)
        lines = np.stack((starts, ends), axis=1)
        lines = np.concatenate((lines, lines[::13, ::-1]))
        index = PatternIndex(lines)
        for point in rng.uniform(-35, 35, (40, 2)):
            lo, hi = point-3, point+3
            expected = np.all((lines.max(axis=1) >= lo-.1) & (lines.min(axis=1) <= hi+.1), axis=1)
            np.testing.assert_array_equal(index.query(lo, hi, .1), np.flatnonzero(expected))
            tips = lines.reshape(-1, 2)
            np.testing.assert_array_equal(index.query(lo, hi, .1, endpoints=True),
                                         np.flatnonzero(np.all((tips >= lo-.1) & (tips <= hi+.1), axis=1)))
            for axis in (0, 1):
                edge = lo.copy()
                edge[axis] = hi[axis]
                np.testing.assert_array_equal(index.parallel(lo, edge, 1, 6., .1),
                                             np.flatnonzero(expected & (index.axes == axis)))
        self.assertEqual(PatternIndex([[[-100, 0], [100, 0]]]).query([-1, -1], [1, 1]).tolist(), [0])

    def test_merged_chain_provenance_outside_box_and_rounded_frame(self):
        for gap in (0., .0009):
            origin, scale = np.array([1e7, -3e7]), 5.
            lines = np.array([[[0, 0], [2, 0]], [[2+gap, 0], [4, 0]],
                              [[6, 0], [4, 0]], [[0, 0], [2, 0]]]) + origin
            frame = PatternFrame(PatternIndex(lines), origin, scale, .001 / scale)
            local = (lines - origin) / scale
            expected = union_patterns([AxisPattern.from_points(line, (i,)) for i, line in enumerate(local)],
                                      frame.tol)
            self.assertEqual(frame.merged_near([[-.1, -.1], [.1, .1]]), expected)

    def test_restarting_outward_search_preserves_ids_and_finite_reach(self):
        lines = [[[0, y], [3, y]] for y in (.2, .4, .6, 1.5, 20.)]
        for sign in (-1, 1):
            index = PatternIndex(np.asarray(lines) * [1, sign])
            ids = index.outward([0., 0.], [2., 0.], sign, 1., .3, .001)
            np.testing.assert_array_equal(ids, [0, 1, 2, 3])

    def test_query_padding_near_tolerance_is_independent_of_remote_extent(self):
        guides = [[[0., 1.0010000001], [1., 1.0010000001]]]
        for extra in ([], [[[100000., 0.], [100001., 0.]]]):
            frame = PatternFrame(PatternIndex(guides + extra), np.zeros(2), 1., .001)
            box = [[0., 0.], [1., 1.]]
            self.assertEqual(frame.nearby(box), [])
            self.assertEqual(frame.merged_near(box), [])
            self.assertEqual(len(frame.anchors(box)), 0)

    def test_canonicalization_checks_ordinates_even_on_a_distant_line(self):
        lines = [[[0, 0], [4, 0]], [[2, 100], [3, 100]]]
        index = PatternIndex(lines)
        local = [[0, 0], [4, 4]]
        np.testing.assert_array_equal(index.canonical_candidates(local, .001), [0])
        # The globally shared X coordinate could change a snap in this patch.
        self.assertIsNone(index.canonical_candidates([*local, [2.0008, 1]], .001))
        attempts = []
        def fail(rows):
            attempts.append(len(rows))
            raise ValueError(f"last guide {len(rows)-1}")
        with self.assertRaisesRegex(ValueError, "last guide 1"):
            index.canonical_region(local, .001, 0., fail)
        self.assertEqual(attempts, [1, 2])

    def test_remote_guides_do_not_add_local_predicates(self):
        square = generate_rectilinear_mesh(1., [0, 4], [0, 4])
        outline, = EditorMesh2D.outlines(square)
        guides = np.asarray([[[2, -2], [2, 6]], [[-2, 5], [6, 5]],
                             [[4.5, 4.75], [4.5, 6]], [[4.5, 4.75], [6, 4.75]]], dtype=float)
        reference = None
        for copies in (1, 16, 100):
            offsets = 100 * np.arange(copies)
            patterns = np.concatenate([guides + [d, d] for d in offsets])
            nodes = np.vstack([square.nodes + [d, d, 0] for d in offsets])
            elements = np.vstack([square.elements + i*square.node_count for i in range(copies)])
            mesh = Mesh2D(nodes, elements)
            with measure_pattern_work() as counts:
                plan = plan_quad_sections(mesh, outline, 1., pattern_lines=patterns)
                generate_layer_adaptive_mesh(mesh, outline, 1., pattern_lines=patterns)
            local = tuple(counts[k] for k in ("section_edge_tests", "anchor_tests", "visibility_tests",
                                              "corner_visibility_tests"))
            self.assertTrue(all(local))
            self.assertEqual(counts["physical_versions"], 2)
            added = mesh.elements[len(elements):].copy()
            added[added >= len(nodes)] -= len(nodes) - square.node_count
            geometry = plan.front, mesh.nodes[len(nodes):], added
            if reference is None:
                reference = local, *geometry
            self.assertEqual(local, reference[0])
            for got, expected in zip(geometry, reference[1:]):
                np.testing.assert_array_equal(got, expected)

    def test_distant_copies_do_not_visit_all_leaves(self):
        lines = np.array([[[-1, 0], [2, 0]], [[0, -1], [0, 2]]])
        for copies in (16, 100, 400):
            tiled = (lines + np.arange(copies)[:, None, None, None] * 100).reshape(-1, 2, 2)
            with measure_pattern_work() as work:
                ids = PatternIndex(tiled).query([0, 0], [1, 1], .001)
            np.testing.assert_array_equal(ids, [0, 1])
            self.assertLessEqual(work["leaf_items"], 32)
            self.assertLessEqual(work["visited_nodes"], 2 * np.ceil(np.log2(len(tiled))) + 1)

    def test_full_call_shares_physical_index_across_boundaries_and_layers(self):
        unit = generate_rectilinear_mesh(1., [0, 4], [0, 4])
        mesh = Mesh2D(np.vstack((unit.nodes, unit.nodes + [16, 0, 0])),
                      np.vstack((unit.elements, unit.elements + unit.node_count)))
        with measure_pattern_work() as work:
            generate_full_adaptive_mesh(mesh, [2, 4], outer_outline=[
                [-8, -8], [28, -8], [28, 12], [-8, 12]],
                pattern_lines=[[[-8, 2], [28, 2]]], min_expand_ratio=.004)
        self.assertEqual(work["physical_versions"], 1)
        self.assertGreater(work["section_edge_tests"], 0)

    def test_snapshot_invalidates_after_coordinates_or_elements_change(self):
        index = PatternIndex([[[0, 0], [2, 0]]])
        frame = PatternFrame(index, np.zeros(2), 1., .001)
        mesh = generate_rectilinear_mesh(1., [0, 1], [0, 1])
        with measure_pattern_work() as counts:
            first = old_pattern_geometry(mesh, frame, .001)
            self.assertIs(old_pattern_geometry(mesh, frame, .001), first)
            mesh.nodes = mesh.nodes + [10, 0, 0]
            second = old_pattern_geometry(mesh, frame, .001)
            self.assertEqual(second.candidate_pairs(index), {})
            mesh.elements = mesh.elements.copy()
            self.assertIsNot(old_pattern_geometry(mesh, frame, .001), second)
            self.assertEqual(counts["old_snapshot_builds"], 3)

    def test_exact_coverage_certificate_is_scoped_to_mesh_frame_tolerance_and_patterns(self):
        unit = generate_rectilinear_mesh(1., [0, 4], [0, 4])
        mesh = Mesh2D(np.vstack((unit.nodes, unit.nodes + [20., 0., 0.])),
                      np.vstack((unit.elements, unit.elements + unit.node_count)))
        outline, other = EditorMesh2D.outlines(mesh)
        index = PatternIndex([[[1., 1.], [3., 1.]]])
        with measure_pattern_work() as counts:
            def validate(ids, tolerance=.001, guides=index):
                data = _prepare(mesh, ids, 1., guides, 1.5, tolerance)
                _validate_old_patterns(mesh, data)
                return counts["old_coverage_checks"]
            first = validate(outline)
            self.assertGreater(first, 0)
            self.assertEqual(validate(outline), first)
            self.assertGreater(validate(other), first)
            self.assertEqual(counts["old_snapshot_builds"], 1)
            validate(outline, tolerance=.002)
            validate(outline, guides=PatternIndex(index.lines))
            mesh.elements = mesh.elements.copy()
            validate(outline, tolerance=.002)
            self.assertEqual(counts["old_snapshot_builds"], 4)
