"""A contact repair must leave unrelated layers on the ordinary builder."""
import unittest
import numpy as np

from mesher.mesh2d.adapter import generate_full_adaptive_mesh
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle


class LocalContactTests(unittest.TestCase):
    def test_collision_retries_same_layer_and_preserves_distant_quads(self):
        sizes = [25, 125, 150, 150]
        outer = _rectangle(-800, -800, 2500, 950)
        distant = _block(60, 0)
        combined = _cell_mesh(_block() | _block(9, 0) | distant, spacing=25)
        isolated = _cell_mesh(distant, spacing=25)
        result, control = [generate_full_adaptive_mesh(m, sizes, outer_outline=outer)
                           for m in (combined, isolated)]
        for layer in (1, 2):
            record = result.diagnostics["layers"][layer][2]
            self.assertTrue(record["line_policy_active"])
            for candidate, owner in ((result, 2), (control, 0)):
                sections = candidate.diagnostics["layers"][layer][owner]["section_details"]
                ids = np.concatenate([np.arange(s["element_start"], s["element_end"]) for s in sections])
                cells = candidate.mesh.nodes[candidate.mesh.elements[ids], :2]
                geometry = {tuple(sorted(map(tuple, q.round(9)))) for q in cells}
                if candidate is result:
                    actual = geometry
                else:
                    self.assertEqual(actual, geometry)
        event, = result.diagnostics["contact_events"]
        self.assertEqual(event["boundary_indices"], [0, 1])
        self.assertEqual((event["layer_index"], event["repair_size"]), (1, 25))
        for layer in (1, 2):
            groups = result.diagnostics["active_fronts"][layer]
            self.assertTrue(any(f["boundary_indices"] == [0, 1] and f["closed"] for f in groups))

    def test_unequal_frozen_sides_use_the_finer_first_layer_pitch(self):
        from mesher import Mesh2D
        from mesher.mesh2d.adapter._quality import quad_shape
        for n, worst in [(8, 1.001), (7, 2.51), (6, 1.75), (5, 3.05)]:
            with self.subTest(segments=n):
                points, cells, lips = [], [], []
                for offset, rows in ((0, 8), (275, n)):
                    start = len(points)
                    points.extend((x, y) for x in np.linspace(offset, offset+200, 9)
                                  for y in np.linspace(0, 200, rows+1))
                    stride = rows+1
                    for i in range(8):
                        for j in range(rows):
                            k = start+i*stride+j
                            cells.append((k, k+stride, k+stride+1, k+1))
                    lip = start + (8*stride if offset == 0 else 0)
                    lips.append(range(lip, lip+stride))
                mesh = Mesh2D(points, cells)
                before = mesh.nodes.copy()
                result = generate_full_adaptive_mesh(
                    mesh, [125, 150], outer_outline=_rectangle(-500, -500, 1000, 800))
                event, = result.diagnostics['contact_events']
                self.assertEqual(event['repair_size'], 25)
                self.assertEqual(event['layer_index'], 0)
                np.testing.assert_array_equal(mesh.nodes[:len(before)], before)
                patch = mesh.elements[event['element_start']:event['element_end']]
                aspect, jac = quad_shape(mesh.nodes[patch, :2])
                self.assertLessEqual(max(aspect.max(), 1/jac.min()), worst)
                edges = [tuple(sorted((a, b))) for q in patch for a, b in zip(q, np.roll(q, 1))]
                for lip in lips:
                    for a, b in zip(lip, lip[1:]):
                        self.assertEqual(edges.count((a, b)), 1)
                self.assertTrue(result.diagnostics['layers'][0][0]['line_policy_active'])

    def test_wall_does_not_clip_a_distant_region(self):
        mesh = _cell_mesh(_block() | _block(60, 0), spacing=25)
        result = generate_full_adaptive_mesh(
            mesh, [125, 150, 100], outer_outline=_rectangle(-50, -700, 2200, 900))
        for layer, index in zip(result.front_chains[:2], [0, 1]):
            chain, = layer[0]
            self.assertFalse(chain.closed)
            xy = mesh.nodes[chain.nodes, :2]
            np.testing.assert_allclose(xy[[0, -1], 0], -50)
            self.assertAlmostEqual(xy[:, 0].max(), [162.5, 237.5][index])
            self.assertTrue(result.diagnostics['layers'][index][1]['line_policy_active'])

    def test_offset_and_diagonal_contacts_have_positive_area_and_retry(self):
        for x, y in ((9, 3), (9, 5)):
            with self.subTest(position=(x, y)):
                mesh = _cell_mesh(_block() | _block(x, y), spacing=25)
                result = generate_full_adaptive_mesh(
                    mesh, [125, 150], outer_outline=_rectangle(-600, -600, 1000, 1100))
                event, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
                self.assertGreater(event['added_elements'], 0)
                self.assertGreater(event['min_scaled_jacobian'], 0)
                self.assertEqual(result.diagnostics['active_fronts'][0][0]['boundary_indices'], [0, 1])

    def test_independent_pairs_do_not_share_repairs(self):
        mesh = _cell_mesh(_block() | _block(9, 0) | _block(60, 0) | _block(69, 0), spacing=25)
        result = generate_full_adaptive_mesh(
            mesh, [25, 125, 100], outer_outline=_rectangle(-600, -700, 2500, 900))
        self.assertEqual([e['boundary_indices']
                         for e in result.diagnostics['contact_events']], [[0, 1], [2, 3]])

    def test_remote_slanted_slot_keeps_ordinary_repair(self):
        from mesher.mesh2d.editor import EditorMesh2D
        from mesher.mesh2d.generators import generate_rectilinear_mesh
        from tests.unit.mesh2d.test_slot_repair import _c_slot

        slot, _ = _c_slot(2.25)
        left = generate_rectilinear_mesh(.5, [10, 12], [0, 2])
        right = generate_rectilinear_mesh(.5, [12.75, 14.75], [0, 2])
        outer = _rectangle(-3, -3, 18, 6)
        combined = EditorMesh2D.merge(slot, EditorMesh2D.merge(left, right))
        separate = generate_full_adaptive_mesh(slot, [1., 1.], outer_outline=outer)
        joined = generate_full_adaptive_mesh(combined, [1., 1.], outer_outline=outer)
        for result in (separate, joined):
            first = result.diagnostics["layers"][0][0]
            repair, = first["slot_repairs"]
            ends = np.asarray(repair["mouth_points"])[[0, -1]]
            self.assertTrue(np.all(np.ptp(ends, axis=0) > .001))
        expected = separate.mesh.nodes[separate.layer_outlines[0][0]]
        actual = joined.mesh.nodes[joined.layer_outlines[0][0]]
        self.assertEqual(set(map(tuple, expected)), set(map(tuple, actual)))

    def test_three_contacts_recompute_the_next_pair(self):
        mesh = _cell_mesh(_block() | _block(9, 0) | _block(18, 0), spacing=25)
        result = generate_full_adaptive_mesh(mesh, [25, 125, 100],
                                             outer_outline=_rectangle(-600, -700, 1300, 900))
        events = result.diagnostics["contact_events"]
        self.assertEqual([(e["layer_index"], len(e["boundary_indices"])) for e in events],
                         [(1, 2), (1, 3)])
        merged, = result.diagnostics["active_fronts"][1]
        self.assertEqual(merged["boundary_indices"], [0, 1, 2])
        self.assertTrue(merged["closed"])

    def test_two_fronts_on_one_wall_meet_only_when_their_gap_closes(self):
        mesh = _cell_mesh(_block() | _block(9, 0), spacing=25)
        result = generate_full_adaptive_mesh(mesh, [25, 125, 100],
                                             outer_outline=_rectangle(-600, -12.5, 1200, 900))
        layers = result.diagnostics["active_fronts"]
        self.assertEqual(sorted(f["boundary_indices"] for f in layers[0]), [[0], [1]])
        self.assertTrue(all(not f["closed"] for f in layers[0]))
        event, = (e for e in result.diagnostics["contact_events"] if e["kind"] == "region_merge")
        self.assertEqual((event["layer_index"], event["repair_size"]), (1, 25))
        self.assertEqual([f["boundary_indices"] for f in layers[1]], [[0, 1]])

    def test_later_pair_failure_discards_the_first_repair(self):
        from unittest.mock import patch
        from mesher.mesh2d.adapter import QuadLayerError, _local_layers

        mesh = _cell_mesh(_block() | _block(9, 0) | _block(60, 0) | _block(69, 0), spacing=25)
        original_nodes, original_cells = mesh.nodes.copy(), mesh.elements.copy()
        build = _local_layers.build_join
        repaired = []

        def fail_second_pair(staged, layout, *args):
            if min(p[0] for p in layout.perimeter) > 1000:
                raise QuadLayerError("infeasible frozen interface", code="fixed_boundary_conflict")
            result = build(staged, layout, *args)
            repaired.append(result[2]["added_elements"])
            return result

        with patch.object(_local_layers, "build_join", fail_second_pair), self.assertRaises(QuadLayerError) as error:
            generate_full_adaptive_mesh(mesh, [25, 125, 100], outer_outline=_rectangle(-600, -700, 2500, 900))
        self.assertTrue(repaired)
        self.assertEqual(error.exception.code, "unmeshable_contact")
        self.assertEqual(error.exception.context["boundary_indices"], [2, 3])
        np.testing.assert_array_equal(mesh.nodes, original_nodes)
        np.testing.assert_array_equal(mesh.elements, original_cells)

    def test_translated_and_rescaled_gap_preserves_patch_topology(self):
        geometries = []
        for scale, offset in ((1., 0.), (.001, 1e3)):
            mesh = _cell_mesh(_block() | _block(9, 3), spacing=25)
            mesh.nodes[:, :2] = mesh.nodes[:, :2] * scale + offset
            outer = np.asarray(_rectangle(-600, -600, 1000, 1000)) * scale + offset
            result = generate_full_adaptive_mesh(mesh, np.array([25., 125., 100.]) * scale,
                                                 outer_outline=outer, tolerance=.001 * scale)
            event, = [e for e in result.diagnostics["contact_events"] if e["kind"] == "region_merge"]
            cells = mesh.elements[event["element_start"]:event["element_end"]]
            xy = ((mesh.nodes[cells, :2] - offset) / scale).round(6)
            geometries.append({tuple(sorted(map(tuple, quad))) for quad in xy})
        self.assertEqual(*geometries)

    def test_concave_wall_separates_overlapping_sweep_boxes(self):
        from mesher.mesh2d.editor import EditorMesh2D
        from mesher.mesh2d.generators import generate_rectilinear_mesh

        left = generate_rectilinear_mesh(25, [-100, -50], [100, 150])
        right = generate_rectilinear_mesh(25, [50, 100], [100, 150])
        outer = [(-500, -500), (500, -500), (500, 400), (20, 400),
                 (20, 0), (-20, 0), (-20, 400), (-500, 400)]
        result = generate_full_adaptive_mesh(EditorMesh2D.merge(left, right), [75, 10], outer_outline=outer)
        self.assertFalse(any(e["kind"] == "region_merge" for e in result.diagnostics["contact_events"]))
        self.assertEqual(sorted(f["boundary_indices"] for f in result.diagnostics["active_fronts"][0]),
                         [[0], [1]])
