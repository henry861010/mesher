"""Cross-stage join contracts checked on the arrays returned by the public API."""
from collections import defaultdict
import unittest

import numpy as np

from mesher.mesh2d.adapter import QuadLayerError, _full, generate_full_adaptive_mesh
from mesher.tolerance import GeometryTolerance
from mesher.mesh2d.editor import EditorMesh2D
from tests.unit.mesh2d import test_full_adaptive_mesh as full_checks
from tests.unit.mesh2d import test_quad_layer_patterns as pattern_checks
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle
from tests.unit.mesh2d.test_join_lookahead import block
from tests.unit.mesh2d.test_join_shapes import sampled_pair


def merges(result):
    return [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']


def swept_pair(x):
    first, second = _cell_mesh(_block()), _cell_mesh(_block())
    second.nodes[:, :2] += [x, 4.]
    return EditorMesh2D.merge(first, second)


class JoinIntegrationTests(unittest.TestCase):
    def test_visible_normal_clearance_closes_at_the_inclusive_threshold(self):
        exact = 2.**-10  # binary-exact end positions on both sides of the threshold
        cases = ((1.9995, .001, True), (2.-exact, exact, True),
                 (2.-exact-1e-7, exact, False), (1.995, .001, False))
        for x, shape in ((0., 'rectangle'), (3.4, 'corner_extension')):
            for size, tolerance, joined in cases:
                with self.subTest(x=x, size=size):
                    mesh = swept_pair(x)
                    result = full_checks.FullAdaptiveMeshTests().run_full(
                        mesh, [size], _rectangle(-6, -6, 13, 14), tolerance=tolerance)
                    self.assertEqual([e['shape'] for e in merges(result)], [shape] if joined else [])
                    if not joined:
                        a, b = result.front_chains[0]
                        clearance = mesh.nodes[b[0].nodes, 1].min() - mesh.nodes[a[0].nodes, 1].max()
                        self.assertAlmostEqual(clearance, 2.-size)

    def test_clearance_patch_retains_a_crossing_pattern(self):
        mesh = swept_pair(0.)
        guide = [(1., 2.), (1., 4.)]
        result = full_checks.FullAdaptiveMeshTests().run_full(
            mesh, [1.9995], _rectangle(-6, -6, 13, 14), pattern_lines=[guide], tolerance=.001)
        self.assertEqual([e['shape'] for e in merges(result)], ['rectangle'])
        pattern_checks.QuadLayerPatternRegressionTests.assert_axis_covered(self, mesh, *guide)

    def test_point_identity_survives_nearby_ordinates_and_final_fill(self):
        for remote in ('lower_line', 'upper_line', 'seed'):
            for sizes in ([2.], [2., 1.]):
                with self.subTest(remote=remote, sizes=sizes):
                    mesh = swept_pair(4.)
                    guides = []
                    if remote == 'seed':
                        third = _cell_mesh(_block())
                        third.nodes[:, :2] += [10., 2.9993]
                        mesh = EditorMesh2D.merge(mesh, third)
                    else:
                        y = 2.9993 if remote == 'lower_line' else 3.0007
                        guides = [[(9., y), (12., y)]]
                    result = full_checks.FullAdaptiveMeshTests().run_full(
                        mesh, sizes, _rectangle(-6, -6, 16 if remote == 'seed' else 13, 14),
                        pattern_lines=guides, tolerance=.001)
                    self.assertFalse(merges(result))
                    event, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'point_contact']
                    self.assertEqual((event['layer_index'], event['added_elements'], event['patch_area']), (0, 0, 0.))
                    a, b = result.front_chains[0][:2]
                    self.assertEqual(set(a[0].nodes) & set(b[0].nodes), {event['node_id']})
                    np.testing.assert_array_equal(mesh.nodes[event['node_id'], :2], [3., 3.])
                    for guide in guides:
                        pattern_checks.QuadLayerPatternRegressionTests.assert_axis_covered(self, mesh, *guide)

    def test_remote_seed_preserves_positive_corner_overlap(self):
        third = _cell_mesh(_block())
        third.nodes[:, :2] += [10., 2.9993]
        mesh = EditorMesh2D.merge(swept_pair(4.), third)
        result = full_checks.FullAdaptiveMeshTests().run_full(
            mesh, [2.0004], _rectangle(-6, -6, 16, 14), tolerance=.001)
        event, = merges(result)
        self.assertEqual(event['shape'], 'corner_extension')
        self.assertGreater(event['added_elements'], 0)
        self.assertGreater(event['repair_area'], 0.)

    def test_validation_rejects_a_pattern_shift_smaller_than_model_tolerance(self):
        mesh = swept_pair(4.)
        source = mesh.nodes.copy(), mesh.elements.copy()
        guide = np.array([[(9., 2.9993), (12., 2.9993)]])
        outer = _rectangle(-6, -6, 13, 14)
        result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=outer, pattern_lines=guide, tolerance=.001)
        x, y = mesh.nodes[:, :2].T
        shift = (x >= 9.) & (x <= 12.) & (abs(y-2.9993) < 1e-12)
        self.assertTrue(shift.any())
        mesh.nodes[shift, 1] = 3.
        with self.assertRaisesRegex(QuadLayerError, 'pattern') as caught:
            _full._validate_complete(mesh, *source, outer, result.outer_outline, patterns=guide,
                                     tolerance=GeometryTolerance(.001))
        self.assertEqual(caught.exception.context['pattern_index'], 0)

    def test_parallel_and_corner_sweeps_use_the_planned_front(self):
        # A distant guide changes the canonical face ordinate, while the
        # material support that determines the top edge's advance is y=2.
        guide = [(9., 1.9992), (12., 1.9992)]
        for x, shape, area in ((0., 'rectangle', 4.), (3.4, 'corner_extension', 8.4)):
            for sizes in ([2.], [2.0004], [2., 1.]):
                with self.subTest(x=x, sizes=sizes):
                    mesh = swept_pair(x)
                    original = mesh.nodes.copy()
                    result = generate_full_adaptive_mesh(mesh, sizes, outer_outline=_rectangle(-6, -6, 13, 14),
                                                         pattern_lines=[guide], tolerance=.001)
                    event, = merges(result)
                    self.assertEqual((event['layer_index'], event['shape']), (0, shape))
                    for layer in result.diagnostics['active_fronts']:
                        front, = layer
                        self.assertEqual(front['boundary_indices'], [0, 1])
                    self.check_patch_and_neighbors(mesh, event, area)
                    pattern_checks.QuadLayerPatternRegressionTests.assert_axis_covered(self, mesh, *guide)
                    np.testing.assert_array_equal(mesh.nodes[:len(original)], original)

    def test_swept_tips_share_a_single_node(self):
        mesh = swept_pair(4.)
        result = generate_full_adaptive_mesh(mesh, [2., 1.], outer_outline=_rectangle(-6, -6, 13, 14),
                                             pattern_lines=[[(9., 1.9992), (12., 1.9992)]])
        self.assertFalse(merges(result))
        event, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'point_contact']
        self.assertEqual((event['layer_index'], event['added_elements']), (0, 0))
        a, b = result.front_chains[0]
        self.assertEqual(set(a[0].nodes) & set(b[0].nodes), {event['node_id']})
        np.testing.assert_array_equal(mesh.nodes[event['node_id'], :2], [3., 3.])

    def test_distant_material_support_does_not_shorten_a_reachable_sweep(self):
        # The overlay contains this ordinate even though the third seed
        # is entirely outside both swept regions.
        remote = _cell_mesh(_block())
        remote.nodes[:, :2] += [10., 2.9993]
        for x, shape in ((0., 'rectangle'), (3.4, 'corner_extension')):
            with self.subTest(x=x):
                mesh = EditorMesh2D.merge(swept_pair(x), remote)
                result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=_rectangle(-6, -6, 16, 14))
                event, = merges(result)
                self.assertEqual((event['layer_index'], event['boundary_indices'], event['shape']),
                                 (0, [0, 1], shape))

    def test_interior_source_node_sets_the_swept_support(self):
        for x in (0., 3.4):
            with self.subTest(x=x):
                mesh = swept_pair(x)
                xy = mesh.nodes[:, :2]
                xy[xy[:, 1] >= 4., 1] += .0004
                # The top side's endpoints stay at y=2. Only its interior
                # node makes the planned advance reach the opposing front.
                xy[(xy[:, 0] == 1.) & (xy[:, 1] == 2.), 1] += .0008
                result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=_rectangle(-6, -6, 13, 14))
                event, = merges(result)
                self.assertEqual((event['layer_index'], event['boundary_indices']), (0, [0, 1]))

    def test_separated_and_occluded_sweeps_keep_distinct_fronts(self):
        # The opposing guides move both face supports toward the middle.
        # Although those proxy sweeps overlap, the real fronts have .0015 clearance.
        guides = [[(9., y), (12., y)] for y in (2.0008, 3.9992)]
        # The wall forces local scheduling in the gap control. Its notch
        # separates even overlapping sweeps in the second geometry.
        wall = _rectangle(-.75, -6, 13, 14)
        notch = [(-6,-6), (13,-6), (13,14), (-6,14), (-6,3.4), (6,3.4), (6,2.6), (-6,2.6)]
        for x in (0., 3.4):
            for size, outer in ((1.9985, wall), (1.9995, notch), (2.0004, notch)):
                with self.subTest(x=x, size=size):
                    result = generate_full_adaptive_mesh(swept_pair(x), [size], outer_outline=outer,
                                                         pattern_lines=guides, tolerance=.001)
                    events = {e['kind'] for e in result.diagnostics['contact_events']}
                    self.assertIn('constrained_layer', events)
                    self.assertTrue(events.isdisjoint({'region_merge', 'point_contact'}))

    def check_patch_and_neighbors(self, mesh, event, expected_area):
        start, end = event['element_start'], event['element_end']
        cells = mesh.elements
        adjacency = defaultdict(list)
        for i, quad in enumerate(cells):
            for a, b in zip(quad, np.roll(quad, -1)):
                adjacency[tuple(sorted((a, b)))].append(i)
        perimeter = [owners for owners in adjacency.values() if sum(start <= i < end for i in owners) == 1]
        self.assertTrue(perimeter)
        self.assertTrue(all(len(owners) == 2 for owners in perimeter))
        neighbors = {i for owners in perimeter for i in owners if i < start or i >= end}
        self.assertTrue(any(i < start for i in neighbors))
        self.assertTrue(any(i >= end for i in neighbors))
        xy = mesh.nodes[cells[[*range(start, end), *sorted(neighbors)]], :2]
        edges = np.roll(xy, -1, axis=1) - xy
        lengths = np.linalg.norm(edges, axis=2)
        self.assertLessEqual((lengths.max(axis=1) / lengths.min(axis=1)).max(), 10 + 1e-10)
        following = np.roll(edges, -1, axis=1)
        self.assertTrue(np.all(edges[..., 0]*following[..., 1] - edges[..., 1]*following[..., 0] > 0))
        patch = xy[:end - start]
        d1, d2 = patch[:, 2] - patch[:, 0], patch[:, 3] - patch[:, 1]
        self.assertAlmostEqual(.5*np.sum(d1[:, 0]*d2[:, 1] - d1[:, 1]*d2[:, 0]), expected_area)

    def test_hole_reserves_then_joins_its_island_and_keeps_growing(self):
        ring = _cell_mesh(_block(-1, -1, 14, 14) - _block(0, 0, 12, 12), spacing=1.)
        mesh = EditorMesh2D.merge(ring, block(2.8, 4.3, 2, 2))
        original = mesh.nodes.copy()
        result = generate_full_adaptive_mesh(mesh, [1.2, 1.8, 1.2], outer_outline=_rectangle(-6, -6, 19, 19),
                                             fixed_node_ids=range(mesh.node_count))
        hole, = [b['boundary_index'] for b in result.diagnostics['boundaries'] if b['kind'] == 'hole']
        island, = [b['boundary_index'] for b in result.diagnostics['boundaries'] if b['parent_index'] == hole]
        outer, = [b['boundary_index'] for b in result.diagnostics['boundaries'] if b['parent_index'] is None]
        reservations = result.diagnostics['layers'][0][hole]['join_reserved_points']
        np.testing.assert_allclose(reservations, [[.6, 3.7], [.6, 6.9]])
        self.assertFalse(result.diagnostics['layers'][0][outer].get('join_reserved_points'))
        hole_nodes = result.front_chains[0][hole][0].nodes
        for point in reservations:
            self.assertLess(np.linalg.norm(mesh.nodes[hole_nodes, :2] - point, axis=1).min(), 1e-12)
        event, = merges(result)
        self.assertEqual((event['layer_index'], event['shape']), (1, 'rectangle'))
        self.assertEqual(set(event['boundary_indices']), {hole, island})
        self.check_patch_and_neighbors(mesh, event, (2.8 - 2*.6) * (2 + 2*.6))
        for k in (1, 2):
            self.assertTrue(any(set(front['boundary_indices']) == {hole, island}
                                for front in result.diagnostics['active_fronts'][k]))
        np.testing.assert_array_equal(mesh.nodes[:len(original)], original)

    def test_decreasing_layers_reserve_only_before_a_reachable_join(self):
        for final, contact in ((1.18, False), (1.2, True)):
            with self.subTest(final=final):
                mesh = EditorMesh2D.merge(block(0, 0, 2, 7), block(5.2, 2.6, 2, 2))
                result = generate_full_adaptive_mesh(mesh, [2., final], outer_outline=_rectangle(-6, -6, 14, 14),
                                                     fixed_node_ids=range(mesh.node_count))
                points = [p for row in result.diagnostics['layers'][0] for p in row.get('join_reserved_points', ())]
                events = merges(result)
                if not contact:
                    self.assertEqual((points, events), ([], []))
                    self.assertEqual(len(result.diagnostics['active_fronts'][1]), 2)
                    continue
                np.testing.assert_allclose(points, [[3., 1.6], [3., 5.6]])
                event, = events
                self.assertEqual((event['layer_index'], event['shape']), (1, 'rectangle'))
                self.check_patch_and_neighbors(mesh, event, 1.2 * 4.)

    def test_equal_lip_counts_with_unequal_counts_either_side_of_a_guide(self):
        mesh, _ = sampled_pair(range(7), [0, .75, 1.5, 2.8, 3, 4.5, 6], 4, axis=0)
        original = mesh.nodes.copy()
        result = generate_full_adaptive_mesh(mesh, [5], outer_outline=_rectangle(-12, -12, 18, 20),
                                             pattern_lines=[[(3, 0), (3, 4)]],
                                             fixed_node_ids=range(mesh.node_count))
        event, = merges(result)
        self.assertEqual(event['shape'], 'rectangle')
        self.check_patch_and_neighbors(mesh, event, expected_area=24)
        np.testing.assert_array_equal(mesh.nodes[:len(original)], original)

        patch = mesh.elements[event['element_start']:event['element_end']]
        edges = np.stack((patch, np.roll(patch, -1, axis=1)), axis=2).reshape(-1, 2)
        guide_edges = edges[np.all(mesh.nodes[edges, 0] == 3, axis=1)]
        segments, counts = np.unique(np.sort(mesh.nodes[guide_edges, 1], axis=1), axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))
        self.assertEqual((segments[0, 0], segments[-1, 1]), (0, 4))
        np.testing.assert_array_equal(segments[:-1, 1], segments[1:, 0])

    def test_material_crossing_an_oblique_patch_is_a_shared_edge_chain(self):
        mesh, _ = sampled_pair([0, 1, 2, 3], [.3, 1.3, 2.3, 3.3], 2.)
        lines = np.array([[[.5, 1.5], [1.5, 1.5]], [[1., 1.2], [1., 2.3]]])
        result = generate_full_adaptive_mesh(mesh, [2.6, 1.8], outer_outline=_rectangle(-6, -6, 8, 11),
                                             pattern_lines=lines, tolerance=1e-6, fixed_node_ids=range(mesh.node_count))
        event, = merges(result)
        self.assertEqual(event['shape'], 'oblique')
        self.check_patch_and_neighbors(mesh, event, 6.)
        xy = mesh.nodes[:, :2]
        patch = mesh.elements[event['element_start']:event['element_end']]
        ids = np.stack((patch, np.roll(patch, -1, axis=1)), axis=2).reshape(-1, 2)
        for axis, line in enumerate(lines):
            support = line[0, 1-axis]
            along = xy[ids, axis]
            on = np.all(np.isclose(xy[ids, 1-axis], support, rtol=0., atol=1e-12), axis=1)
            within = (along.min(axis=1) >= line[0, axis] - 1e-12) & (along.max(axis=1) <= line[1, axis] + 1e-12)
            edges, counts = np.unique(np.sort(ids[on & within], axis=1), axis=0, return_counts=True)
            self.assertTrue(np.all(counts == 2))
            ordered = sorted((min(xy[e, axis]), max(xy[e, axis])) for e in edges)
            self.assertTrue(ordered)
            starts, stops = np.asarray(ordered).T
            self.assertAlmostEqual(starts[0], line[0, axis])
            self.assertAlmostEqual(stops[-1], line[1, axis])
            np.testing.assert_allclose(starts[1:], stops[:-1])
        cross = np.flatnonzero(np.all(np.isclose(xy, [1., 1.5], rtol=0., atol=1e-12), axis=1))
        self.assertEqual(len(cross), 1)
        self.assertIn(cross[0], patch)

    def test_independent_collisions_match_their_isolated_patch_cells(self):
        left, _ = sampled_pair([0, 1, 2, 3, 4], [1, 2, 3], 1.)
        right, _ = sampled_pair([0, 1, 2, 3], [.3, 1.3, 2.3, 3.3], 2., origin=(12., 0.))
        together = EditorMesh2D.merge(left, right)

        def actual_patches(mesh):
            result = generate_full_adaptive_mesh(mesh, [2.6, 2.2], outer_outline=_rectangle(-6, -6, 22, 11),
                                                 tolerance=1e-6, fixed_node_ids=range(mesh.node_count))
            geometries = {}
            for event in merges(result):
                shape = event['shape']
                self.assertNotIn(shape, geometries)
                self.check_patch_and_neighbors(mesh, event, {'rectangle': 2., 'oblique': 6.}[shape])
                patch = mesh.elements[event['element_start']:event['element_end']]
                geometries[shape] = {tuple(sorted(map(tuple, points.round(12)))) for points in mesh.nodes[patch, :2]}
            return geometries

        combined = actual_patches(together)
        self.assertEqual(set(combined), {'rectangle', 'oblique'})
        self.assertEqual(combined, actual_patches(left) | actual_patches(right))
