"""Minimum physical thickness of a pattern-limited adaptive ring."""

from collections import defaultdict
import unittest

import numpy as np

from mesher.mesh2d.adapter import QuadLayerError, generate_layer_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh
from mesher.mesh2d.quality import MeshQualityChecker
from tests.unit.mesh2d.imprint_line import test_debug_fillet as debug_fillet
from tests.unit.mesh2d.test_extend_quad_layer import _segments
from tests.unit.mesh2d.test_fixed_layer_boundary import _global_target
from tests.unit.mesh2d.test_full_adaptive_mesh import _ring


def _seed(bounds, spacing):
    x, y, right, top = bounds
    mesh = generate_rectilinear_mesh(spacing, [x, right], [y, top])
    outline, = EditorMesh2D.outlines(mesh)
    return mesh, outline


def _p95_quality(mesh, first_new):
    checker = MeshQualityChecker(mesh)
    new = np.arange(first_new, mesh.element_count)
    aspect = checker.calculate_aspect_ratio(new).values
    edges = defaultdict(list)
    for cell_id, cell in enumerate(mesh.elements):
        for a, b in zip(cell, np.roll(cell, -1)):
            edges[min(a, b), max(a, b)].append(cell_id)
    pairs = np.array([ids for ids in edges.values() if len(ids) == 2 and max(ids) >= first_new])
    xy = mesh.nodes[mesh.elements, :2]
    # Translate before evaluating the signed area of small fillet cells.
    local = xy - xy[:, :1]
    after = np.roll(local, -1, axis=1)
    area = .5 * np.sum(local[..., 0] * after[..., 1] - local[..., 1] * after[..., 0], axis=1)
    sizes = np.sqrt(area[pairs])
    return np.percentile(aspect, 95), np.percentile(sizes.max(axis=1) / sizes.min(axis=1), 95)


class MinExpandRatioTests(unittest.TestCase):
    def test_disabled_equivalent_and_sufficient_clearance_keeps_geometry(self):
        for gap, ratios in ((.125, (None, 0)), (.5, (None, 0, .5)), (.75, (.5,))):
            baseline = None
            for options in ({}, *(dict(min_expand_ratio=r) for r in ratios)):
                with self.subTest(gap=gap, options=options):
                    mesh, loop = _seed((0, 0, 4, 3), .5)
                    patterns = [[[1., 3. + gap], [2., 3. + gap]]]
                    plan = plan_quad_sections(mesh, loop, 1, pattern_lines=patterns, **options)
                    result = generate_layer_adaptive_mesh(mesh, loop, 1, pattern_lines=patterns, **options)
                    self.assertAlmostEqual(plan.front[:, 1].max(), 3 + gap)
                    values = (plan.front, plan.edge_expansion, mesh.nodes, mesh.elements, result.outline)
                    if baseline is None:
                        baseline = values
                    else:
                        for value, original in zip(values, baseline):
                            np.testing.assert_array_equal(value, original)

    def test_unconstrained_side_keeps_explicit_expand_size(self):
        mesh, loop = _seed((0, 0, 4, 3), .5)
        plan = plan_quad_sections(mesh, loop, 1., expand_size=.25, min_expand_ratio=.5)
        np.testing.assert_allclose(plan.edge_expansion, .25)

    def test_guide_beyond_short_baseline_can_still_be_skipped(self):
        mesh, loop = _seed((0, 0, 4, 3), .5)
        # In reach (.5) and below the skip threshold (.5), even though the
        # first guide is farther from the source than the .25 fallback step.
        lines = [[(-3., 3.375), (7., 3.375)]]
        plan = plan_quad_sections(mesh, loop, 1., pattern_lines=lines, min_expand_ratio=.5,
                                  expand_size=.25, expand_ratio=2.)
        self.assertAlmostEqual(plan.front[:, 1].max(), 3.625)

    def test_free_interval_is_measured_after_the_last_close_guide(self):
        mesh, loop = _seed((0, 0, 400, 200), 50.)
        # The 430-wide second interval is also too narrow for the requested 500.
        patterns = [[[-2000., y], [2400., y]] for y in (250., 680.)]
        kwargs = dict(pattern_lines=patterns, min_expand_ratio=.5)
        plan = plan_quad_sections(mesh, loop, 1000., **kwargs)
        self.assertAlmostEqual(plan.front[:, 1].max(), 1680.)
        result = generate_layer_adaptive_mesh(mesh, loop, 1000., **kwargs)
        self.assertAlmostEqual(mesh.nodes[result.outline, 1].max(), 1680.)
        self.assertAlmostEqual(mesh.nodes[result.outline, 1].min(), -1000.)

    def test_restarted_search_uses_local_reach_and_element_skip_threshold(self):
        # Each case starts by skipping 3.125. A guide exactly at the lower
        # or upper limit of the acceptable snap interval is a valid target.
        cases = (
            ((), 1., 1., 4.125),
            ((4.1,), 1., 1., 4.1),
            ((3.624,), 1., 1., 4.624),
            ((3.625,), 1., 1., 3.625),
            ((3.627,), 1., 1., 3.627),
            ((4.625,), 1., 1.5, 4.625),
            ((4.626,), 1., 1.5, 4.125),
            ((3.5,), .25, 2., 3.75),
            ((3.7,), .25, 2., 3.375),
        )
        for extra, baseline, ratio, expected in cases:
            with self.subTest(extra=extra, baseline=baseline, ratio=ratio):
                mesh, loop = _seed((0, 0, 4, 3), .5)
                lines = [[(-3., y), (7., y)] for y in (*extra, 3.125)]
                plan = plan_quad_sections(mesh, loop, 1., pattern_lines=lines, min_expand_ratio=.5,
                                          expand_size=baseline, expand_ratio=ratio)
                self.assertAlmostEqual(plan.front[:, 1].max(), expected)

    def test_closed_fillet_loops_widen_all_four_sides(self):
        mesh, loop = _seed((0., 0., 2., 2.), .5)
        patterns = []
        for gap in (.125, .25, .375, .875):
            corners = [(-gap, -gap), (-gap, 2 + gap), (2 + gap, 2 + gap), (2 + gap, -gap)]
            patterns.extend(zip(corners, corners[1:] + corners[:1]))
        # The last interval is exactly the target clearance. Its far guide
        # may coincide with the outer front and requires no additional step.
        options = dict(pattern_lines=patterns, min_expand_ratio=.5)
        plan = plan_quad_sections(mesh, loop, 1., **options)
        np.testing.assert_allclose(plan.edge_expansion, .875)
        result = generate_layer_adaptive_mesh(mesh, loop, 1., **options)
        exterior, = EditorMesh2D.outlines(mesh)
        self.assertEqual(_segments(exterior), _segments(result.outline))
        for band in result.diagnostics['narrow_bands']:
            np.testing.assert_allclose(band['guide_offsets'], (.125, .25, .375))
            self.assertAlmostEqual(band['available_width'], .5)

    def test_budget_failure_preserves_source_arrays(self):
        mesh, loop = _seed((0, 0, 4, 3), .5)
        nodes, cells = mesh.nodes, mesh.elements
        old_nodes, old_cells = nodes.copy(), cells.copy()
        with self.assertRaises(QuadLayerError) as failure:
            generate_layer_adaptive_mesh(mesh, loop, 1., max_added_elements=5,
                                         min_expand_ratio=.5,
                                         pattern_lines=[[[-2., 3.125], [6., 3.125]]])
        self.assertEqual(failure.exception.code, 'element_limit_exceeded')
        self.assertIs(mesh.nodes, nodes)
        self.assertIs(mesh.elements, cells)
        np.testing.assert_array_equal(mesh.nodes, old_nodes)
        np.testing.assert_array_equal(mesh.elements, old_cells)

    def test_counterclockwise_hole_grows_into_the_void(self):
        mesh = _ring()
        outer, hole = sorted(EditorMesh2D.outlines(mesh), key=lambda loop: mesh.nodes[loop, 0].min())
        kwargs = dict(pattern_lines=[[[1.5, 1.0625], [4.5, 1.0625]]], min_expand_ratio=.5)
        plan = plan_quad_sections(mesh, hole, .5, **kwargs)
        self.assertAlmostEqual(plan.front[:, 1].min(), 1.5625)
        result = generate_layer_adaptive_mesh(mesh, hole, .5, **kwargs)
        self.assertAlmostEqual(mesh.nodes[result.outline, 1].min(), 1.5625)
        actual = [frozenset(_segments(loop)) for loop in EditorMesh2D.outlines(mesh)]
        self.assertCountEqual(actual, [frozenset(_segments(outer)), frozenset(_segments(result.outline))])

    def test_near_axis_source_retains_dense_endpoints_and_outer_spacing(self):
        mesh = generate_rectilinear_mesh(2., [0., 1., 1.1, 1.2, 1.3, 2., 4.], [0., 1., 2.])
        loop, = EditorMesh2D.outlines(mesh)
        top = mesh.nodes[:, 1] == 2.
        mesh.nodes[top, 1] += .0003 * mesh.nodes[top, 0] / 4.
        source_nodes = mesh.nodes.copy()
        kwargs = dict(min_expand_ratio=.5, small_element_size=.2,
                      pattern_lines=[[[1., 2.125], [2., 2.125]]])
        plan = plan_quad_sections(mesh, loop, 1., **kwargs)
        targets = [(x, y) for x in (1., 1.3) for y in (-1., 3.125)]
        self.assertEqual(set(map(tuple, np.round([s.points[-1] for s in plan.seams], 8))), set(targets))
        result = generate_layer_adaptive_mesh(mesh, loop, 1., min_size_ratio=.25, max_size_ratio=1.2, **kwargs)
        np.testing.assert_array_equal(mesh.nodes[:len(source_nodes)], source_nodes)
        front = mesh.nodes[result.outline, :2]
        self.assertTrue(set(targets).issubset(set(map(tuple, np.round(front, 8)))))
        length = np.linalg.norm(np.roll(front, -1, axis=0) - front, axis=1)
        self.assertGreaterEqual(length.min(), .25 - 1e-8)
        self.assertLessEqual(length.max(), 1.2 + 1e-8)

    def test_fixed_target_keeps_every_id_and_edge(self):
        mesh, loop = _seed((0, 0, 4, 3), .5)
        # This target deliberately lies closer than the requested automatic floor.
        ids, _ = _global_target(mesh, loop, .25)
        coords = mesh.nodes[ids].copy()
        result = generate_layer_adaptive_mesh(
            mesh, loop, 1., outline_o=ids, fixed_outer_boundary=True, min_expand_ratio=.5,
            pattern_lines=[[[1., 3.125], [2., 3.125]]])
        self.assertEqual(_segments(result.outline), _segments(ids))
        np.testing.assert_array_equal(mesh.nodes[ids], coords)
        edges = np.stack((mesh.elements, np.roll(mesh.elements, -1, axis=1)), axis=-1)
        edges = mesh.nodes[np.unique(np.sort(edges.reshape(-1, 2), axis=1), axis=0), :2]
        intervals = np.sort(edges[np.all(np.isclose(edges[:, :, 1], 3.125, atol=1e-8, rtol=0),
                                         axis=1), :, 0], axis=1)
        cursor = 1.
        for left, right in sorted(map(tuple, intervals)):
            if left <= cursor + 1e-8:
                cursor = max(cursor, right)
        self.assertGreaterEqual(cursor, 2. - 1e-8)

    def test_invalid_values_do_not_mutate_source(self):
        for api in (plan_quad_sections, generate_layer_adaptive_mesh):
            for value in (True, np.bool_(False), -.1, np.nan, np.inf, '0.5', [0.5]):
                with self.subTest(api=api.__name__, value=value):
                    mesh, loop = _seed((0, 0, 4, 3), 1.)
                    nodes, elements = mesh.nodes, mesh.elements
                    with self.assertRaises(QuadLayerError) as failure:
                        api(mesh, loop, 1., min_expand_ratio=value)
                    self.assertEqual(failure.exception.code, 'invalid_input')
                    self.assertEqual(failure.exception.context['parameter'], 'min_expand_ratio')
                    self.assertIs(mesh.nodes, nodes)
                    self.assertIs(mesh.elements, elements)

    @unittest.skipUnless(debug_fillet.HAS_GEOMETRY, 'requires package geometry')
    def test_package_fillet_ring_preserves_all_guides_and_improves_quality(self):
        from shapely import set_precision, union_all
        from shapely.geometry import LineString, Polygon

        example = debug_fillet.example
        boxes = example._get_die_boxes()
        patterns = []
        for x, y, right, top in boxes:
            ring = [(x, y), (right, y), (right, top), (x, top)]
            patterns.extend(zip(ring, ring[1:] + ring[:1]))
        # The grouping step in the imprint demo consumes some of these guides.
        patterns.extend(example._get_fillet_pattern_lines(boxes))
        cases = (((25772.5, 10935., 25822.5, 11055.), False),
                 ((26197.5, 41305., 26247.5, 41355.), True))
        for bounds, top_limited in cases:
            with self.subTest(bounds=bounds):
                old, old_loop = _seed(bounds, 5.)
                mesh, loop = _seed(bounds, 5.)
                old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
                baseline = generate_layer_adaptive_mesh(old, old_loop, 1000., pattern_lines=patterns)
                self.assertAlmostEqual(old.nodes[baseline.outline, 0].max() - bounds[2], 50.)
                kwargs = dict(pattern_lines=patterns, min_expand_ratio=.5)
                plan = plan_quad_sections(mesh, loop, 1000., **kwargs)
                np.testing.assert_array_equal(mesh.nodes, old_nodes)
                np.testing.assert_array_equal(mesh.elements, old_cells)
                result = generate_layer_adaptive_mesh(mesh, loop, 1000., **kwargs)
                front = mesh.nodes[result.outline, :2]
                np.testing.assert_allclose(front.min(axis=0), plan.front.min(axis=0), rtol=0, atol=1e-6)
                np.testing.assert_allclose(front.max(axis=0), plan.front.max(axis=0), rtol=0, atol=1e-6)
                np.testing.assert_array_equal(mesh.nodes[:len(old_nodes)], old_nodes)
                np.testing.assert_array_equal(mesh.elements[:len(old_cells)], old_cells)
                self.assertAlmostEqual(front[:, 0].max() - bounds[2], 1275.)
                if top_limited:
                    self.assertAlmostEqual(front[:, 1].max() - bounds[3], 1275.)
                    # Two finite fillet guides cross in the enlarged northeast corner.
                    junction = np.array([bounds[2] + 50., bounds[3] + 50.])
                    hits = np.max(np.abs(mesh.nodes[:, :2] - junction), axis=1) < 1e-7
                    self.assertEqual(hits.sum(), 1)

                self.assertTrue(np.all(mesh.element_types == 4))
                exterior, = EditorMesh2D.outlines(mesh)
                self.assertEqual(_segments(result.outline), _segments(exterior))
                self.assertGreater(MeshQualityChecker(mesh).calculate_scaled_jacobian().values.min(), 0)
                # On the occupied domain each original finite pattern must be a chain of mesh edges.
                edge_ids = np.stack((mesh.elements, np.roll(mesh.elements, -1, axis=1)), axis=-1)
                edge_ids = np.unique(np.sort(edge_ids.reshape(-1, 2), axis=1), axis=0)
                xy = mesh.nodes[edge_ids, :2]
                axis_aligned = np.min(np.abs(xy[:, 1] - xy[:, 0]), axis=1) < 1e-8
                domain = Polygon(front)
                coverage = union_all([LineString(edge) for edge in xy[axis_aligned]], grid_size=1e-7)
                for segment in patterns:
                    required = set_precision(LineString(segment).intersection(domain), 1e-7)
                    self.assertLess(required.difference(coverage).length, 1e-6, segment)

                first_new = len(old_cells)
                old_aspect, old_size_jump = _p95_quality(old, first_new)
                aspect, size_jump = _p95_quality(mesh, first_new)
                self.assertLess(aspect, old_aspect)
                self.assertLess(size_jump, old_size_jump)


if __name__ == '__main__':
    unittest.main()
