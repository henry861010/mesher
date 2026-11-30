"""One layer of geometric preview, then construction from the public entry."""
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, _local_layers, generate_full_adaptive_mesh
from mesher.mesh2d.adapter._free_faces import PatchAttachment
from mesher.mesh2d.adapter._full_geometry import ComplementDomain
from mesher.mesh2d.adapter._join_transaction import check_continuations
from mesher.mesh2d.adapter._lookahead import contact_anchors, front_sides
from mesher.mesh2d.adapter._quality import quad_shape
from mesher.mesh2d.adapter.layer._pattern_index import PatternIndex
from mesher.mesh2d.editor import EditorMesh2D
from mesher.tolerance import GeometryTolerance


def box(x, y, right, top):
    return np.array([[x, y], [x, top], [right, top], [right, y]], dtype=float)


def block(x, y, columns, rows):
    nodes = [(x+i, y+j) for i in range(columns+1) for j in range(rows+1)]
    stride = rows + 1
    cells = [(a, a+stride, a+stride+1, a+1)
             for i in range(columns) for a in range(i*stride, i*stride+rows)]
    return Mesh2D(nodes, cells)


class JoinLookaheadTests(unittest.TestCase):
    def assert_measured_quality(self, mesh, elements, quality):
        quads = mesh.nodes[mesh.elements[list(elements)], :2]
        edges = np.roll(quads, -1, axis=1) - quads
        lengths = np.linalg.norm(edges, axis=2)
        unit = edges / lengths[:, :, None]
        following = np.roll(unit, -1, axis=1)
        jacobian = unit[:, :, 0]*following[:, :, 1] - unit[:, :, 1]*following[:, :, 0]
        self.assertEqual(quality['element_count'], len(quads))
        self.assertAlmostEqual(quality['min_edge_length'], lengths.min())
        self.assertAlmostEqual(quality['max_aspect_ratio'], (lengths.max(axis=1) / lengths.min(axis=1)).max())
        self.assertAlmostEqual(quality['min_scaled_jacobian'], jacobian.min())

    def test_adjacent_element_touching_two_projected_edges_counts_once(self):
        mesh = block(0., 0., 2, 2)
        event = dict(kind='region_merge', element_end=3)
        # The first three elements form an L. The fourth shares two of its edges.
        local = SimpleNamespace(mesh=mesh, events=[event], policy=GeometryTolerance(absolute=1e-6),
                                layer_trials=[((), [0, 1], [(4, 5), (4, 7), (5, 4)], 3)])
        check_continuations(local)
        self.assert_measured_quality(mesh, [3], event['adjacent_band_quality'])

    def test_patch_and_actual_cap_neighbors_report_final_element_quality(self):
        mesh = EditorMesh2D.merge(block(-1., 0., 1, 3), block(2., .3, 1, 3))
        result = generate_full_adaptive_mesh(mesh, [1., 1.2], outer_outline=box(-6., -6., 8., 9.),
                                             fixed_node_ids=range(mesh.node_count))
        event, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
        patch_cells = set(range(event['element_start'], event['element_end']))
        self.assert_measured_quality(mesh, patch_cells, event['patch_quality'])

        incidents = defaultdict(list)
        for row, quad in enumerate(mesh.elements):
            for i, j in zip(quad, np.roll(quad, -1)):
                incidents[tuple(sorted((i, j)))].append(row)
        neighbors = set()
        for start, end in np.asarray(event['caps']):
            along = end - start
            normal = np.array([-along[1], along[0]])
            cap_neighbors = set()
            for edge, rows in incidents.items():
                if not patch_cells.intersection(rows):
                    continue
                relative = mesh.nodes[list(edge), :2] - start
                positions = relative @ along / (along @ along)
                if (np.allclose(relative @ normal, 0., atol=1.e-12)
                        and np.all((positions >= -1.e-12) & (positions <= 1. + 1.e-12))):
                    outside = set(rows) - patch_cells
                    self.assertEqual(len(outside), 1)
                    cap_neighbors.update(outside)
            self.assertTrue(cap_neighbors)
            neighbors.update(cap_neighbors)
        self.assert_measured_quality(mesh, neighbors, event['adjacent_band_quality'])

    def test_failed_boundary_preflight_never_assembles_the_full_mesh(self):
        mesh = EditorMesh2D.merge(block(-1., 0., 1, 3), block(2., .3, 1, 3))
        nodes, elements = mesh.nodes, mesh.elements
        failure = QuadLayerError("reject the predicted cavity", code="topology_change")
        with patch.object(_local_layers, "faces_from_outlines", side_effect=failure) as validate:
            with patch.object(PatchAttachment, "commit") as assemble, self.assertRaises(QuadLayerError) as caught:
                generate_full_adaptive_mesh(mesh, [2.], outer_outline=box(-6., -6., 8., 9.),
                                            fixed_node_ids=range(mesh.node_count))
        self.assertEqual(caught.exception.code, "unmeshable_contact")
        self.assertGreater(validate.call_count, 1)
        assemble.assert_not_called()
        self.assertIs(mesh.nodes, nodes)
        self.assertIs(mesh.elements, elements)

    def test_hole_boundary_reserves_only_on_its_inner_face(self):
        hole, island = box(0, 0, 12, 12)[::-1], box(2, 3, 6, 6)
        domain = ComplementDomain(0, hole, (1,), [island])
        sides = [*front_sides(hole, [0]*4), *front_sides(island, [1]*4)]
        points = contact_anchors(domain, sides, 2., PatternIndex.of(()), 1.5, 0.,
                                 GeometryTolerance(absolute=1e-6))
        self.assertEqual(points, {0: [(0., 3.), (0., 6.)]})

    def test_reserve_only_the_visible_part_of_a_reachable_overlap(self):
        left, right = box(0, 0, 1, 5), box(3, .4, 4, 4)
        sides = [*front_sides(left, [0]*4), *front_sides(right, [1]*4)]
        policy = GeometryTolerance(absolute=1e-6)
        guides = PatternIndex.of([])
        for blocker, size, expected in (
            ([], .99, {}),
            ([], 1. - policy.absolute / 4, {}),
            ([], 1., {0: [(1., .4), (1., 4.)]}),
            ([box(1.5, 2., 2., 6.)], 1., {0: [(1., .4), (1., 2.)], 1: [(3., 2.)]}),
            ([box(1.5, -.5, 2., 6.)], 1., {}),
        ):
            with self.subTest(blocker=blocker, size=size):
                domain = ComplementDomain(None, box(-5, -5, 8, 8)[::-1], (), [left, right, *blocker])
                result = contact_anchors(domain, sides, 2 * size, guides, 1.5, 0., policy)
                self.assertEqual(result, expected)

    def test_rectangle_uses_the_previous_layer_samples_including_wall_clipping(self):
        for wall in (-6., -.125):
            for gap, expected in ((1.375, True), (1.625, False)):
                with self.subTest(wall=wall, gap=gap):
                    mesh = EditorMesh2D.merge(block(0., 0., 2, 4), block(2+gap, 1.5, 2, 2))
                    result = generate_full_adaptive_mesh(mesh, [.5, 1.], outer_outline=box(wall, -6, 12, 12),
                                                         fixed_node_ids=range(mesh.node_count))
                    joins = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
                    predicted = [p for r in result.diagnostics['layers'][0]
                                 for p in r.get('join_reserved_points', ())]
                    self.assertEqual(len(joins), int(expected))
                    if expected:
                        np.testing.assert_allclose(predicted, [[2.25, 1.25], [2.25, 3.75]])
                        for point in predicted:
                            self.assertTrue(np.any(np.linalg.norm(mesh.nodes[:, :2]-point, axis=1) < 1e-12))
                        self.assertEqual(joins[0]['shape'], 'rectangle')
                        self.assertEqual(joins[0]['layer_index'], 1)
                        self.assertAlmostEqual(joins[0]['repair_area'], (gap - .5) * 2.5)
                    else:
                        self.assertEqual(predicted, [])

    def test_oblique_join_continues_to_an_ordinary_or_clipped_global_interface(self):
        for wall in (-6., -1.5):
            for sizes in ([2.], [2., 2.4]):
                with self.subTest(wall=wall, sizes=sizes):
                    mesh = EditorMesh2D.merge(block(-1., 0., 1, 3), block(2., .3, 1, 3))
                    original = mesh.nodes.copy()
                    result = generate_full_adaptive_mesh(mesh, sizes, outer_outline=box(wall, -6., 8., 9.),
                                                         fixed_node_ids=range(mesh.node_count))
                    event, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
                    self.assertEqual(event['shape'], 'oblique')
                    np.testing.assert_array_equal(original, mesh.nodes[:len(original)])
                    quads = mesh.nodes[mesh.elements, :2]
                    _, jacobians = quad_shape(quads)
                    self.assertGreater(jacobians.min(), 0.)
                    self.assertEqual(len(EditorMesh2D.outlines(mesh)), 1)

    def test_a_merged_front_reserves_only_at_the_step_before_its_next_join(self):
        first_pair = EditorMesh2D.merge(block(0, 0, 2, 5), block(3, 0, 2, 5))
        mesh = EditorMesh2D.merge(first_pair, block(8, 1.4, 2, 3))
        result = generate_full_adaptive_mesh(mesh, [1., 1.2, 2.], outer_outline=box(-6, -6, 16, 12))
        joins = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
        self.assertEqual([(e['layer_index'], e['shape']) for e in joins], [(0, 'rectangle'), (2, 'rectangle')])
        self.assertEqual(sorted(map(len, joins[1]['source_groups'])), [1, 2])
        layers = result.diagnostics['layers']
        self.assertFalse(any(r.get('join_reserved_points') for r in layers[0]))
        predicted = sorted({tuple(p) for record in layers[1] for p in record.get('join_reserved_points', ())})
        np.testing.assert_allclose(predicted, [[6.1, .3], [6.1, 5.5]])
