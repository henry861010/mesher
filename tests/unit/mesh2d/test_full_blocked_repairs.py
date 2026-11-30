"""Repairs use the unmeshed component shared by a seed and its neighbors."""
import unittest

import numpy as np

from mesher.mesh2d.adapter import (QuadLayerError, generate_full_adaptive_mesh,
                                   generate_layer_adaptive_mesh, plan_quad_sections)
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh
from tests.unit.mesh2d import test_full_min_expand_ratio
from tests.unit.mesh2d.test_corner_repair import _step
from tests.unit.mesh2d.test_slot_repair import _blocks, _c_slot


OUTER = [(-2, -2), (5, -2), (5, 5), (-2, 5)]
CASES = (
    ("slot", _c_slot, .5, ([1.5, 2], [1.25, 1.75]),
     [(-2, -2), (5, -2), (5, 1.25), (2, 1.25), (2, 1.75), (5, 1.75), (5, 5), (-2, 5)]),
    ("corner", _step, 1., ([.25, .75], [1.5, 2.5]),
     [(-2, -2), (5, -2), (5, 5), (-2, 5), (-2, 2.5), (.5, 2.5), (.5, 1.5), (-2, 1.5)]),
)


class FullBlockedRepairTests(unittest.TestCase):
    assert_complete = test_full_min_expand_ratio.FullMinExpandRatioTests.assert_complete

    def test_empty_repair_and_enclosed_material(self):
        for kind, fixture, size, inside, _ in CASES:
            for floor in (None, .5):
                for obstructed in (False, True):
                    with self.subTest(kind=kind, floor=floor, obstructed=obstructed):
                        mesh, _ = fixture()
                        if obstructed:
                            mesh = EditorMesh2D.merge(mesh, generate_rectilinear_mesh(.25, *inside))
                        nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
                        result = generate_full_adaptive_mesh(mesh, [2 * size], outer_outline=OUTER,
                                                             min_expand_ratio=floor)
                        self.assert_complete(result, OUTER, nodes, cells)
                        left = result.diagnostics["layers"][0][0]
                        self.assertEqual(len(left[kind + "_repairs"]), int(not obstructed))
                        if obstructed:
                            blocked, = left["blocked_repairs"]
                            self.assertEqual(blocked["repair_kind"], kind)
                            self.assertEqual(blocked["blocker"], {"kind": "seed", "boundary_index": 1})
                            # Joining the insert to the step creates a new slot below it.
                            # The original obstructed corner still has no accepted cap.
                            if kind == "corner":
                                slot, = left["slot_repairs"]
                                self.assertLessEqual(np.max(np.asarray(slot["polygon"])[:, 1]), inside[1][0])
                                self.assertEqual(left["repair_added_elements"], slot["element_end"] - slot["element_start"])
                            else:
                                self.assertEqual(left["repair_added_elements"], 0)

    def test_concave_wall_blocks_repair_before_construction(self):
        for kind, fixture, size, _, wall in CASES:
            for floor in (0., .5):
                with self.subTest(kind=kind, floor=floor):
                    mesh, _ = fixture()
                    nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
                    result = generate_full_adaptive_mesh(mesh, [2 * size], outer_outline=wall,
                                                         min_expand_ratio=floor)
                    np.testing.assert_array_equal(mesh.nodes[:len(nodes)], nodes)
                    np.testing.assert_array_equal(mesh.elements[:len(cells)], cells)
                    record, = result.diagnostics["layers"][0]
                    blocked, = record["blocked_repairs"]
                    self.assertEqual(blocked["repair_kind"], kind)
                    self.assertEqual(blocked["blocker"]["kind"], "wall")
                    self.assertEqual(record["repair_added_elements"], 0)
                    # All original wall supports occur on the actual exterior.
                    boundary = mesh.nodes[result.outer_outline, :2]
                    for vertex in wall:
                        self.assertTrue(np.any(np.all(boundary == vertex, axis=1)))

    def test_blocked_slot_can_coexist_with_a_successful_repair_on_one_source(self):
        body, _ = _blocks([(np.arange(0, 5.1, .5), [0, .5, 1]),
                           *[(np.arange(x, x+1.1, .5), np.arange(1, 3.1, .5)) for x in (0, 2, 4)]])
        insert = generate_rectilinear_mesh(.25, [1.25, 1.75], [1.5, 2])
        outer = [(-2, -2), (7, -2), (7, 5), (-2, 5)]
        for pair in ((body, insert), (insert, body)):
            mesh = EditorMesh2D.merge(*pair)
            nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
            result = generate_full_adaptive_mesh(mesh, [1.], outer_outline=outer)
            self.assert_complete(result, outer, nodes, cells)
            record, = [r for r in result.diagnostics["layers"][0] if r["slot_repairs"]]
            accepted, = record["slot_repairs"]
            blocked, = record["blocked_repairs"]
            self.assertAlmostEqual(np.asarray(accepted["polygon"])[:, 0].min(), 3.)
            self.assertEqual(blocked["blocker"]["kind"], "seed")

    def test_competing_corner_caps_share_free_space_independent_of_owner_order(self):
        first, _ = _step()
        second, _ = _step()
        second.nodes[:, :2] = [.75, 4.5] - second.nodes[:, :2]
        outer = [(-5, -2), (5, -2), (5, 7), (-5, 7)]
        meshes = []
        for pair in ((first, second), (second, first)):
            mesh = EditorMesh2D.merge(*pair)
            nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
            result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=outer)
            self.assert_complete(result, outer, nodes, cells)
            for owner, record in enumerate(result.diagnostics["layers"][0]):
                self.assertEqual(record["corner_repairs"], [])
                blocked, = record["blocked_repairs"]
                self.assertEqual(blocked["blocker"], {"kind": "repair", "boundary_index": 1-owner})
            meshes.append({tuple(sorted(map(tuple, quad))) for quad in mesh.nodes[mesh.elements, :2]})
        self.assertEqual(*meshes)

    def test_slanted_slot_mouth_can_advance_independently_or_defer_in_contact(self):
        for wall, meets_wall in ((-2., False), (-.25, True)):
            mesh, _ = _c_slot(2.25)
            outer = [(wall, -2), (5, -2), (5, 5), (wall, 5)]
            nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
            result = generate_full_adaptive_mesh(mesh, [1.], outer_outline=outer)
            self.assert_complete(result, outer, nodes, cells)
            record, = result.diagnostics["layers"][0]
            if meets_wall:
                blocked, = record["blocked_repairs"]
                self.assertEqual(blocked["blocker"]["kind"], "contact_support")
                self.assertEqual(record["slot_repairs"], [])
            else:
                repair, = record["slot_repairs"]
                ends = np.asarray(repair["mouth_points"])[[0, -1]]
                self.assertTrue(np.all(np.ptp(ends, axis=0) > .001))

    def test_standalone_preview_and_generation_report_blocked_seed_atomically(self):
        for kind, fixture, size, inside, _ in CASES:
            for api in (plan_quad_sections, generate_layer_adaptive_mesh):
                with self.subTest(kind=kind, api=api.__name__):
                    mesh, outline = fixture()
                    mesh = EditorMesh2D.merge(mesh, generate_rectilinear_mesh(.25, *inside))
                    nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
                    with self.assertRaises(QuadLayerError) as raised:
                        api(mesh, outline, size)
                    self.assertEqual(raised.exception.context["reason"], "blocked_repair")
                    blocker = raised.exception.context["blocker"]
                    self.assertEqual(blocker["kind"], "seed")
                    insert, = [ids for ids in EditorMesh2D.outlines(mesh) if set(ids).isdisjoint(outline)]
                    self.assertIn(frozenset(blocker["edge"]),
                                  {frozenset(edge) for edge in zip(insert, np.roll(insert, -1))})
                    np.testing.assert_array_equal(mesh.nodes, nodes)
                    np.testing.assert_array_equal(mesh.elements, cells)

    def test_prescribed_wall_retains_an_open_slot_or_identifies_a_blocked_stair(self):
        for kind, fixture, size, _, wall in CASES:
            for api in (plan_quad_sections, generate_layer_adaptive_mesh):
                with self.subTest(kind=kind, api=api.__name__):
                    mesh, outline = fixture()
                    wall_ids = np.arange(mesh.node_count, mesh.node_count + len(wall))
                    points = np.column_stack((wall, np.zeros(len(wall))))
                    mesh.replace_data(nodes=np.vstack((mesh.nodes, points)), elements=mesh.elements)
                    nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
                    if kind == "slot":
                        # This prescribed C-shaped annulus leaves 0.5 between its walls.
                        result = api(mesh, outline, size, outline_o=wall_ids)
                        self.assertEqual(result.diagnostics["slot_repairs"], [])
                        if api is plan_quad_sections:
                            self.assertEqual(set(map(tuple, result.front[:, :2])), set(wall))
                        else:
                            self.assertTrue(set(wall_ids) <= set(result.outline))
                        np.testing.assert_array_equal(mesh.nodes[:len(nodes)], nodes)
                        np.testing.assert_array_equal(mesh.elements[:len(cells)], cells)
                        continue
                    with self.assertRaises(QuadLayerError) as raised:
                        api(mesh, outline, size, outline_o=wall_ids)
                    self.assertEqual(raised.exception.context["reason"], "blocked_repair")
                    blocker = raised.exception.context["blocker"]
                    self.assertEqual(blocker["kind"], "wall")
                    edges = {frozenset(edge) for edge in zip(wall_ids, np.roll(wall_ids, -1))}
                    self.assertIn(frozenset(blocker["edge"]), edges)
                    np.testing.assert_array_equal(mesh.nodes, nodes)
                    np.testing.assert_array_equal(mesh.elements, cells)

    def test_standalone_front_touch_and_enclosure_are_reported_in_preview(self):
        for gap in (2., 1.):
            for api in (plan_quad_sections, generate_layer_adaptive_mesh):
                with self.subTest(gap=gap, api=api.__name__):
                    left = generate_rectilinear_mesh(.5, [0, 2], [0, 2])
                    outline, = EditorMesh2D.outlines(left)
                    right = generate_rectilinear_mesh(.25, [2+gap, 2.5+gap], [.75, 1.25])
                    mesh = EditorMesh2D.merge(left, right)
                    nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
                    with self.assertRaises(QuadLayerError) as raised:
                        api(mesh, outline, 2.)
                    self.assertEqual(raised.exception.context["reason"], "blocked_front")
                    np.testing.assert_array_equal(mesh.nodes, nodes)
                    np.testing.assert_array_equal(mesh.elements, cells)
