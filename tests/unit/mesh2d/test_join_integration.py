"""Cross-stage join contracts checked on the arrays returned by the public API."""
from collections import defaultdict
import unittest

import numpy as np

from mesher.mesh2d.adapter import generate_full_adaptive_mesh
from mesher.mesh2d.editor import EditorMesh2D
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle
from tests.unit.mesh2d.test_join_lookahead import block
from tests.unit.mesh2d.test_join_shapes import sampled_pair


def merges(result):
    return [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']


class JoinIntegrationTests(unittest.TestCase):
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
