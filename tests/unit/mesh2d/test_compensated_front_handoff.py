"""All builders grow the same exposed ID edges after stair and slot compensation."""
import unittest
from unittest.mock import patch

import numpy as np

from mesher.mesh2d.adapter import (QuadLayerError, generate_full_adaptive_mesh,
                                  generate_layer_adaptive_mesh, plan_quad_sections)
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh
from tests.unit.mesh2d.test_corner_repair import _step
from tests.unit.mesh2d.test_extend_quad_layer import _target_ids
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle, _segments
from tests.unit.mesh2d.test_local_corner_sections import _slot, _step as _uneven_stair
from tests.unit.mesh2d.test_slot_repair import _c_slot


def _chain_edges(chain):
    return {tuple(sorted((a, b))) for a, b in zip(chain, chain[1:])}


def _section_source_edges(record):
    return {edge for section in record["section_details"] for chain in section["source_chains"]
            for edge in _chain_edges(chain)}


def _disjoint_sources(remote_join):
    slot, _ = _c_slot()
    stair, _ = _step(.5, 2., nonuniform=True)
    stair.nodes[:, 0] += 12.
    mesh = EditorMesh2D.merge(slot, stair)
    if remote_join:
        for xs in ([22., 24.], [24.75, 26.75]):
            mesh = EditorMesh2D.merge(mesh, generate_rectilinear_mesh(.5, xs, [0., 2.]))
    return mesh


class CompensatedFrontHandoffTests(unittest.TestCase):
    def assert_repaired_edges(self, mesh, record, patch):
        active = _segments(record["prepared_outline"])
        self.assertEqual(_section_source_edges(record), active)
        self.assertTrue(_chain_edges(patch["mouth_node_ids"]) <= active)
        for buried in patch["source_chains"]:
            self.assertTrue(_chain_edges(buried).isdisjoint(active))
        np.testing.assert_array_equal(mesh.nodes[patch["mouth_node_ids"], :2], patch["mouth_points"])

    def test_disjoint_compensations_keep_source_ids_across_contact_scheduler_and_two_layers(self):
        fronts = []
        for remote_join in (False, True):
            mesh = _disjoint_sources(remote_join)
            old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
            result = generate_full_adaptive_mesh(
                mesh, [1., 1.5], outer_outline=_rectangle(-4, -4, 32, 7))
            np.testing.assert_array_equal(mesh.nodes[:len(old_nodes)], old_nodes)
            np.testing.assert_array_equal(mesh.elements[:len(old_cells)], old_cells)
            first, second = result.diagnostics["layers"]
            shapes = []
            for owner, field in enumerate(("slot_repairs", "corner_repairs")):
                record = first[owner]
                repair, = record[field]
                self.assert_repaired_edges(mesh, record, repair)
                self.assertEqual(record["repair_added_elements"], repair["element_end"] - repair["element_start"])
                outline = result.layer_outlines[0][owner]
                self.assertEqual(_segments(outline), _section_source_edges(second[owner]))
                self.assertEqual(second[owner]["repair_added_elements"], 0)
                shapes.append(set(map(tuple, mesh.nodes[outline, :2])))
            fronts.append(shapes)
        self.assertEqual(*fronts)

    def test_newly_joined_stair_uses_exposed_mouth_in_same_layer(self):
        mesh = _cell_mesh(_block(width=4, height=6) | _block(5, 0, width=3, height=4), spacing=1.)
        result = generate_full_adaptive_mesh(mesh, [4., 3.], outer_outline=_rectangle(-8, -8, 18, 17))
        join, = (event for event in result.diagnostics["contact_events"] if event["kind"] == "region_merge")
        first, second = result.diagnostics["layers"]
        owner, = [r for r in first if r["corner_repairs"]]
        repair, = owner["corner_repairs"]
        self.assertGreaterEqual(repair["element_start"], join["element_end"])
        self.assertEqual(sum(r["repair_added_elements"] for r in first), repair["element_end"] - repair["element_start"])
        self.assert_repaired_edges(mesh, owner, repair)
        front, = result.diagnostics["active_fronts"][0]
        self.assertTrue(front["closed"])
        self.assertEqual(set(front["boundary_indices"]), {0, 1})
        self.assertEqual(_section_source_edges(second[0]), _segments(front["nodes"]))

    def test_positive_slot_opening_is_carried_into_next_layer_before_compensation(self):
        for remote_join in (False, True):
            with self.subTest(remote_join=remote_join):
                mesh, _ = _slot(5.1)
                if remote_join:
                    for xs in ([30., 34.], [35., 39.]):
                        mesh = EditorMesh2D.merge(mesh, generate_rectilinear_mesh(1., xs, [0., 4.]))
                result = generate_full_adaptive_mesh(mesh, [5., 5.], outer_outline=_rectangle(-13, -13, 55, 23),
                                                     max_transition_count=18, min_size_ratio=.001, max_size_ratio=100.)
                self.assertEqual(result.diagnostics["layers"][0][0]["slot_repairs"], [])
                first = result.layer_outlines[0][0]
                points = mesh.nodes[first, :2]
                ends = np.flatnonzero(np.isclose(points[:, 1], 2.5))
                np.testing.assert_allclose(np.sort(points[ends, 0]), [2.5, 2.6])
                opening = tuple(sorted(first[i] for i in ends))
                self.assertIn(opening, _segments(first))
                second = result.diagnostics["layers"][1][0]
                repair, = second["slot_repairs"]
                self.assertIn(opening, _chain_edges(repair["source_chains"][1]))
                self.assert_repaired_edges(mesh, second, repair)

    def test_prescribed_open_front_overrides_an_automatic_closure(self):
        for fixture, length, field in ((_slot, 5.1, "slot_repairs"), (_uneven_stair, 2.6, "corner_repairs")):
            reference, source = fixture(length)
            self.assertTrue(plan_quad_sections(reference, source, 5., expand_size=3.).diagnostics[field])
            opened = generate_layer_adaptive_mesh(reference, source, 5., expand_size=2.5)
            target_xy = reference.nodes[opened.outline, :2]
            for fixed in (False, True):
                with self.subTest(shape=field, fixed=fixed):
                    mesh, source = fixture(length)
                    target = np.roll(_target_ids(mesh, target_xy), 5)[::-1]
                    options = dict(outline_o=target, fixed_outer_boundary=fixed, expand_size=3.)
                    old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
                    preview = plan_quad_sections(mesh, source, 5., **options)
                    self.assertIsNone(preview.prepared_source)
                    self.assertEqual(preview.diagnostics[field], [])
                    np.testing.assert_array_equal(mesh.nodes, old_nodes)
                    result = generate_layer_adaptive_mesh(mesh, source, 5., **options)
                    self.assertEqual(result.diagnostics[field], [])
                    self.assertTrue(set(target) <= set(result.outline))
                    if fixed:
                        self.assertEqual(_segments(target), _segments(result.outline))
                    np.testing.assert_array_equal(mesh.nodes[:len(old_nodes)], old_nodes)
                    np.testing.assert_array_equal(mesh.elements[:len(old_cells)], old_cells)

    def test_later_failure_discards_staged_repairs_and_layers(self):
        mesh = _disjoint_sources(True)
        old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
        with patch("mesher.mesh2d.adapter._full._validate_complete", side_effect=ValueError("reject completed mesh")):
            with self.assertRaisesRegex(QuadLayerError, "reject completed mesh"):
                generate_full_adaptive_mesh(mesh, [1., 1.5], outer_outline=_rectangle(-4, -4, 32, 7))
        np.testing.assert_array_equal(mesh.nodes, old_nodes)
        np.testing.assert_array_equal(mesh.elements, old_cells)


if __name__ == "__main__":
    unittest.main()
