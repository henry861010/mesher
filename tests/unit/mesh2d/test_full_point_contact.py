"""Exact corner contacts use one node and no material outside the two true sweeps."""
import unittest

import numpy as np

from mesher.mesh2d.adapter import generate_full_adaptive_mesh
from mesher.mesh2d.adapter.layer._geometry import area, point_location
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle


class PointContactTests(unittest.TestCase):
    def build(self, sizes, *, remote=False, scale=1., offset=0.):
        cells = _block() | _block(8, 8)
        if remote:
            cells |= _block(24, 0)
        mesh = _cell_mesh(cells)
        mesh.nodes[:, :2] = mesh.nodes[:, :2]*scale + offset
        return generate_full_adaptive_mesh(mesh, np.asarray(sizes)*scale,
                                           outer_outline=_rectangle(-5,-5,19,14)*scale + offset,
                                           tolerance=.001*scale)

    def check_point(self, result, k, *, scale=1., offset=0.):
        mesh = result.mesh
        event, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'point_contact']
        self.assertEqual((event['layer_index'], event['added_elements'], event['patch_area']), (k, 0, 0.))
        p = event['node_id']
        np.testing.assert_allclose(mesh.nodes[p, :2], np.array([3.,3.])*scale+offset)
        self.assertEqual(np.count_nonzero(np.all(mesh.nodes == mesh.nodes[p], axis=1)), 1)
        fronts = [result.front_chains[k][i][0] for i in (0, 1)]
        self.assertEqual(set(fronts[0].nodes) & set(fronts[1].nodes), {p})
        group, = [f for f in result.diagnostics['active_fronts'][k] if 0 in f['boundary_indices']]
        self.assertEqual(group['boundary_indices'], [0, 1])
        walk = group['nodes']
        self.assertEqual(walk.count(p), 2)
        self.assertEqual(group['chains'], [walk])
        original = [{edge for edge in zip(f.nodes, f.nodes[1:] + f.nodes[:1])} for f in fronts]
        visited = list(zip(walk, walk[1:] + walk[:1]))
        self.assertEqual(set(visited), original[0] | original[1])
        self.assertEqual(len(visited), len(original[0]) + len(original[1]))
        for i, node in enumerate(walk):
            if node == p:
                self.assertNotEqual(visited[i-1] in original[0], visited[i] in original[0])
        for front, support in zip(fronts, (-1., 3.)):
            xy = (mesh.nodes[front.nodes, :2] - offset) / scale
            self.assertTrue(front.closed)
            np.testing.assert_allclose(xy.min(axis=0), [support, support])
            np.testing.assert_allclose(xy.max(axis=0), [support + 4, support + 4])
            self.assertAlmostEqual(abs(area(xy)), 16.)
        # After the remaining sectors are filled, the incident cells have a
        # single circular vertex link, with no gaps or vertex-only welds.
        cells = mesh.elements[np.any(mesh.elements == p, axis=1)]
        links = {int(cell[(i-1) % 4]): int(cell[(i+1) % 4]) for cell in cells for i in np.flatnonzero(cell == p)}
        node = start = next(iter(links))
        for _ in cells:
            node = links.pop(node)
        self.assertEqual(node, start)
        self.assertFalse(links)

    def test_contact_on_first_middle_and_final_layer(self):
        for sizes, index in (([2.],0), ([2.,2.],0), ([1.,1.,2.],1), ([1.,1.],1)):
            with self.subTest(sizes=sizes):
                self.check_point(self.build(sizes), index)

    def test_following_layer_covers_the_union_of_the_true_sweeps(self):
        for size in (1., 2., 4.):
            with self.subTest(next_size=size):
                result = self.build([2., size, 2.])
                self.check_point(result, 0)
                front, = result.diagnostics['active_fronts'][1]
                self.assertEqual(front['boundary_indices'], [0,1])
                xy = result.mesh.nodes[front['nodes'], :2]
                self.assertAlmostEqual(abs(area(xy)), 2 * (4 + size)**2 - size**2)

    def test_last_layer_with_distant_component(self):
        self.check_point(self.build([2.], remote=True), 0)

    def test_three_diagonal_seeds_share_two_points_then_one_front(self):
        mesh = _cell_mesh(_block() | _block(8, 8) | _block(16, 16))
        result = generate_full_adaptive_mesh(mesh, [2., 1.], outer_outline=_rectangle(-5, -5, 16, 16))
        events = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'point_contact']
        self.assertEqual({tuple(e['point']) for e in events}, {(3., 3.), (7., 7.)})
        self.assertTrue(all(e['patch_area'] == 0. and e['added_elements'] == 0 for e in events))
        point_front, = result.diagnostics['active_fronts'][0]
        self.assertEqual(point_front['boundary_indices'], [0, 1, 2])
        self.assertEqual([point_front['nodes'].count(e['node_id']) for e in events], [2, 2])
        front, = result.diagnostics['active_fronts'][1]
        self.assertEqual(front['boundary_indices'], [0, 1, 2])

    def test_wall_extending_into_free_sector(self):
        wall = [(-5, -5), (15, -5), (15, 15), (2.75, 15), (2.75, 3.5),
                (2.25, 3.5), (2.25, 15), (-5, 15)]
        for sizes in ([2.], [2., 2.]):
            with self.subTest(sizes=sizes):
                mesh = _cell_mesh(_block() | _block(8, 8))
                result = generate_full_adaptive_mesh(mesh, sizes, outer_outline=wall)
                self.check_point(result, 0)
                centers = mesh.nodes[mesh.elements, :2].mean(axis=1)
                self.assertFalse(np.any((centers[:, 0] > 2.25) & (centers[:, 0] < 2.75) & (centers[:, 1] > 3.5)))

    def test_next_collision_preserves_the_first_points_actual_sweep(self):
        for other, expected in (((18, 8), 'region_merge'), ((20, 20), 'point_contact')):
            with self.subTest(other=other):
                mesh = _cell_mesh(_block() | _block(8, 8) | _block(*other))
                result = generate_full_adaptive_mesh(mesh, [2., 2., 2.], outer_outline=_rectangle(-5, -5, 20, 20))
                events = [e for e in result.diagnostics['contact_events']
                          if e['layer_index'] == 1 and e['kind'] == expected]
                self.assertEqual(len(events), 1)
                front, = result.diagnostics['active_fronts'][1]
                self.assertEqual(front['boundary_indices'], [0, 1, 2])
                # Both original fronts are 1.5 away from this point. A
                # second growth from a provisional corner would swallow it.
                xy = mesh.nodes[front['nodes'], :2]
                self.assertEqual(point_location(np.array([1.5, 4.5]), xy, 0.), -1)

    def test_scaled_and_translated_point(self):
        self.check_point(self.build([2.,1.], scale=.001, offset=1.), 0, scale=.001, offset=1.)

    def test_layer_size_distinguishes_gap_point_and_area_at_same_corners(self):
        for size, kind in ((1.98, None), (2., 'point_contact'), (2.02, 'region_merge')):
            with self.subTest(size=size):
                result = self.build([size])
                events = [e for e in result.diagnostics['contact_events']
                          if e['kind'] in ('point_contact', 'region_merge')]
                if kind is None:
                    self.assertEqual(events, [])
                    self.assertEqual(len(result.diagnostics['active_fronts'][0]), 2)
                elif kind == 'point_contact':
                    self.check_point(result, 0)
                else:
                    event, = events
                    self.assertEqual(event['kind'], kind)
                    self.assertGreater(event['repair_area'], 0.)
                    self.assertGreater(event['added_elements'], 0)
