"""Public adapter regressions for one-to-one mapping in narrow bands (AM-006)."""
import unittest

import numpy as np

from mesher.mesh2d.adapter import QuadLayerError, generate_layer_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.quality import MeshQualityChecker
from tests.unit.mesh2d import test_extend_quad_layer as checks
from tests.unit.mesh2d.test_fixed_layer_boundary import _global_target
from tests.unit.mesh2d.test_min_expand_ratio import _seed


def _thin_frame(extra_top=()):
    mesh, outline = _seed((0, 0, 4, 3), .25)
    target = checks._target_ids(mesh, [
        (-.1, -.1), (-.1, 3.1), *((x, 3.1) for x in extra_top), (4.1, 3.1), (4.1, -.1),
    ])
    options = dict(outline_o=target, tolerance=.001, min_expand_ratio=.5,
                   min_size_ratio=.5, max_size_ratio=1.5, fixed_outer_boundary=False)
    return mesh, outline, options


def _cell_vertices(mesh, start):
    return {frozenset(map(tuple, np.round(points, 10)))
            for points in mesh.nodes[mesh.elements[start:], :2]}


class DirectNarrowBandTests(unittest.TestCase):
    assert_layer = checks.ExtendQuadLayerTests.assert_layer
    assert_pattern_covered = checks.ExtendQuadLayerTests.assert_pattern_covered

    def assert_cell(self, cells, vertices):
        key = frozenset(map(tuple, np.round(vertices, 10)))
        self.assertTrue(key in cells, f'missing Quad4 with vertices {sorted(key)}')

    def test_resampleable_frame_inherits_every_frozen_edge_and_closes_four_corners(self):
        mesh, outline, options = _thin_frame()
        nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
        preview = plan_quad_sections(mesh, outline, 1., outline_o=options['outline_o'],
                                     min_expand_ratio=.5, tolerance=.001)
        np.testing.assert_array_equal(mesh.nodes, nodes)
        np.testing.assert_array_equal(mesh.elements, elements)
        result = generate_layer_adaptive_mesh(mesh, outline, 1., **options)
        self.assert_layer(mesh, outline, result, nodes, elements)
        self.assertTrue(set(options['outline_o']) <= set(result.outline))
        self.assertEqual(len(result.outline), 64)
        cells = _cell_vertices(mesh, len(elements))
        self.assertEqual(len(cells), 60)
        for axis, upper in [(0, 4.), (1, 3.)]:
            for base, offset in [(0., -.1), (upper, .1)]:
                side = nodes[outline, :2]
                side = side[side[:, axis] == base]
                side = side[np.argsort(side[:, 1-axis])]
                normal = np.zeros(2)
                normal[axis] = offset
                for a, b in zip(side, side[1:]):
                    self.assert_cell(cells, [a, b, a + normal, b + normal])
        for x, dx in [(0., -.1), (4., .1)]:
            for y, dy in [(0., -.1), (3., .1)]:
                self.assert_cell(cells, [(x, y), (x + dx, y), (x, y + dy), (x + dx, y + dy)])
        added = np.arange(len(elements), mesh.element_count)
        checker = MeshQualityChecker(mesh)
        self.assertAlmostEqual(checker.calculate_scaled_jacobian(added).values.min(), 1.)
        self.assertAlmostEqual(checker.calculate_aspect_ratio(added).values.max(), 2.5)
        xy = mesh.nodes[result.outline, :2]
        front_lengths = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
        np.testing.assert_allclose(np.sort(front_lengths), [.1] * 8 + [.25] * 56)
        self.assertTrue(result.diagnostics['line_policy_active'])
        preview_anchors = set(map(tuple, np.round(preview.front_anchors, 10)))
        self.assertTrue(preview_anchors <= set(map(tuple, np.round(xy, 10))))
        runs = [r for r in result.diagnostics['narrow_band_runs'] if r['method'] == 'direct']
        self.assertTrue(runs)
        for run in runs:
            self.assertEqual(run['target_kind'], 'outline')
            self.assertTrue(run['spacing_exception'])
            np.testing.assert_allclose(run['edge_length_range'], [.25, .25])

    def test_next_layer_reuses_first_outline_as_an_exact_interface(self):
        mesh, outline, options = _thin_frame()
        first = generate_layer_adaptive_mesh(mesh, outline, 1., **options)
        nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
        second = generate_layer_adaptive_mesh(mesh, first.outline, .5, tolerance=.001)
        self.assert_layer(mesh, first.outline, second, nodes, elements)

    def test_inherited_pitch_can_exceed_requested_maximum(self):
        mesh, outline, options = _thin_frame()
        first = mesh.element_count
        options.update(min_expand_ratio=.75, min_size_ratio=None, max_size_ratio=1.)
        result = generate_layer_adaptive_mesh(mesh, outline, .2, **options)
        self.assertEqual(len(result.outline), 64)
        self.assertEqual(mesh.element_count - first, 60)
        runs = [r for r in result.diagnostics['narrow_band_runs'] if r['method'] == 'direct']
        self.assertTrue(runs)
        for run in runs:
            self.assertTrue(run['spacing_exception'])
            np.testing.assert_allclose(run['edge_length_range'], [.25, .25])

    def test_unaligned_required_outline_anchor_keeps_unaffected_straight_runs(self):
        mesh, outline, options = _thin_frame(extra_top=[1.125])
        nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_layer_adaptive_mesh(mesh, outline, 1., **options)
        self.assert_layer(mesh, outline, result, nodes, elements)
        self.assertTrue(set(options['outline_o']) <= set(result.outline))
        cells = _cell_vertices(mesh, len(elements))
        for x in (0., 1., 2., 3.75):
            self.assert_cell(cells, [(x, 0.), (x + .25, 0.), (x + .25, -.1), (x, -.1)])
        for x in (.25, 2.5):
            self.assert_cell(cells, [(x, 3.), (x + .25, 3.), (x + .25, 3.1), (x, 3.1)])
        runs = result.diagnostics['narrow_band_runs']
        self.assertTrue(any(r['method'] == 'constrained' and r['reason'] for r in runs))

    def test_one_narrow_side_preserves_spacing_bounds_on_wide_sides(self):
        mesh, outline = _seed((0, 0, 4, 3), .25)
        ids = checks._target_ids(mesh, [(-1., -1.), (-1., 3.1), (5., 3.1), (5., -1.)])
        nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_layer_adaptive_mesh(mesh, outline, 1., outline_o=ids,
                                              min_expand_ratio=.5, min_size_ratio=.5,
                                              max_size_ratio=1.5, tolerance=.001)
        self.assert_layer(mesh, outline, result, nodes, elements)
        xy = mesh.nodes[result.outline, :2]
        bottom = np.sort(xy[np.isclose(xy[:, 1], -1.), 0])
        self.assertGreaterEqual(np.diff(bottom).min(), .5 - 1e-9)
        self.assertLessEqual(np.diff(bottom).max(), 1.5 + 1e-9)
        cells = _cell_vertices(mesh, len(elements))
        for x in (1., 2., 3.):
            self.assert_cell(cells, [(x, 3.), (x + .25, 3.), (x + .25, 3.1), (x, 3.1)])

    def test_t_and_crossing_guides_keep_intersection_and_endpoint_nodes(self):
        for y in (3.05, 3.02):
            with self.subTest(start_y=y):
                mesh, outline, options = _thin_frame()
                nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
                guides = [[(1., 3.05), (2., 3.05)], [(1.5, y), (1.5, 3.09)]]
                result = generate_layer_adaptive_mesh(mesh, outline, 1., pattern_lines=guides, **options)
                self.assert_layer(mesh, outline, result, nodes, elements)
                used = mesh.nodes[np.unique(mesh.elements), :2]
                for guide in guides:
                    self.assert_pattern_covered(mesh, guide)
                    for point in guide:
                        self.assertEqual(np.count_nonzero(np.max(np.abs(used - point), axis=1) < 1e-9), 1)
                self.assertEqual(np.count_nonzero(np.max(abs(used - (1.5, 3.05)), axis=1) < 1e-9), 1)
                self.assert_cell(_cell_vertices(mesh, len(elements)),
                                 [(2., 0.), (2.25, 0.), (2.25, -.1), (2., -.1)])

    def test_finite_internal_guide_only_uses_complete_visible_source_edges(self):
        mesh, outline = _seed((0, 0, 4, 3), .25)
        guide = [(1.125, 3.125), (2.75, 3.125)]
        nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_layer_adaptive_mesh(mesh, outline, 1., min_expand_ratio=.5,
                                              tolerance=.001, pattern_lines=[guide])
        self.assert_layer(mesh, outline, result, nodes, elements)
        self.assert_pattern_covered(mesh, guide)
        for point in guide:
            self.assertEqual(np.count_nonzero(np.max(np.abs(mesh.nodes[:, :2] - point), axis=1) < 1e-9), 1)
        runs = [r for r in result.diagnostics['narrow_band_runs']
                if r['method'] == 'direct' and r['target_kind'] == 'pattern']
        self.assertTrue(runs)
        for run in runs:
            segment = np.asarray(run['target_segment'])
            self.assertGreaterEqual(segment[:, 0].min(), 1.125 - 1e-9)
            self.assertLessEqual(segment[:, 0].max(), 2.75 + 1e-9)
            np.testing.assert_allclose(segment[:, 1], 3.125)
        cells = _cell_vertices(mesh, len(elements))
        for x in (1.5, 1.75, 2.):
            self.assert_cell(cells, [(x, 3.), (x + .25, 3.), (x + .25, 3.125), (x, 3.125)])

    def test_fixed_target_retains_the_supplied_edges_and_node_ids(self):
        mesh, outline = _seed((0, 0, 4, 3), .5)
        ids, _ = _global_target(mesh, outline, .25)
        nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_layer_adaptive_mesh(mesh, outline, 1., min_expand_ratio=.5,
                                              outline_o=ids, fixed_outer_boundary=True)
        self.assertEqual(checks._segments(result.outline), checks._segments(ids))
        self.assertFalse(result.diagnostics['line_policy_active'])
        self.assert_layer(mesh, outline, result, nodes, elements)

    def test_fixed_target_pairs_slightly_staggered_interior_stations(self):
        mesh, outline = _seed((0, 0, 4, 3), .25)
        x = np.arange(17) * .25
        y = np.arange(13) * .25
        points = [(-.1, -.1), *((-.1, pos) for pos in y), (-.1, 3.1),
                  *((1.27 if pos == 1.25 else pos, 3.1) for pos in x), (4.1, 3.1),
                  *((4.1, pos) for pos in y[::-1]), (4.1, -.1), *((pos, -.1) for pos in x[::-1])]
        ids = checks._target_ids(mesh, points)
        nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_layer_adaptive_mesh(mesh, outline, 1., min_expand_ratio=.5,
                                              outline_o=ids, fixed_outer_boundary=True)
        self.assert_layer(mesh, outline, result, nodes, elements)
        self.assertEqual(checks._segments(result.outline), checks._segments(ids))
        cells = _cell_vertices(mesh, len(elements))
        self.assert_cell(cells, [(1., 3.), (1.25, 3.), (1.27, 3.1), (1., 3.1)])
        self.assert_cell(cells, [(1.25, 3.), (1.5, 3.), (1.5, 3.1), (1.27, 3.1)])
        top = [np.asarray(run['source_segment']) for run in result.diagnostics['narrow_band_runs']
               if run['method'] == 'direct' and run['target_kind'] == 'outline']
        self.assertTrue(any(np.allclose(segment[:, 1], 3.) and segment[:, 0].min() <= 1.
                            and segment[:, 0].max() >= 1.5 for segment in top))

    def test_direct_frame_budget_failure_is_atomic(self):
        mesh, outline, options = _thin_frame()
        nodes, elements = mesh.nodes, mesh.elements
        old_nodes, old_elements = nodes.copy(), elements.copy()
        with self.assertRaises(QuadLayerError) as failure:
            generate_layer_adaptive_mesh(mesh, outline, 1., max_added_elements=59, **options)
        self.assertEqual(failure.exception.code, 'element_limit_exceeded')
        self.assertIs(mesh.nodes, nodes)
        self.assertIs(mesh.elements, elements)
        np.testing.assert_array_equal(nodes, old_nodes)
        np.testing.assert_array_equal(elements, old_elements)
