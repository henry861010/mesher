"""Retain chosen free-corner contacts when the global grid supplies more nodes."""

import unittest
from unittest.mock import patch

import numpy as np

from mesher.mesh2d.adapter import QuadLayerError, _full, generate_full_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.editor import EditorMesh2D
from tests.unit.mesh2d.test_slot_repair import _blocks


class FullCornerSpacingTests(unittest.TestCase):
    guides = [[[-6., .25], [0., .25]], [[.25, -6.], [.25, 0.]],
              [[-.25, 2.], [-.25, 3.]], [[-6., 0.], [-.26, 0.]]]
    outer = [[-6., -6.], [11.5, -6.], [11.5, 10.], [-6., 10.]]

    def seed(self, with_wall_contact=False):
        stations = [0., .25, 1., 2., 3., 4.]
        blocks = [(stations, stations)]
        if with_wall_contact:
            # This second focus clips against the right wall and activates LocalLayers.
            blocks.append((np.arange(9., 11.5, .5), np.arange(1., 3.5, .5)))
        return _blocks(blocks)[0]

    def test_closer_global_node_preserves_previewed_contact_in_both_schedulers(self):
        for clipped in (False, True):
            with self.subTest(clipped=clipped):
                mesh = self.seed(clipped)
                source = EditorMesh2D.outlines(mesh)[0]
                plan = plan_quad_sections(mesh, source, 2., expand_size=1., expand_ratio=1.5,
                                          pattern_lines=self.guides)
                chosen = next(r for r in plan.diagnostics["balanced_outer_contacts"]
                              if r["corner"] == 0 and r["side"] == "outgoing")
                expected = plan.seams[chosen["seam_id"]].points[-1]
                self.assertLess(expected[1], 0.)
                result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=self.outer,
                                                     pattern_lines=self.guides)
                self.assertEqual(bool(result.diagnostics["contact_events"]), clipped)
                layer = result.diagnostics["layers"][0][0]
                mapping = next(r for r in layer["corner_mappings"]
                               if (r["corner"], r["side"]) == (chosen["corner"], chosen["side"]))
                outline = result.layer_outlines[0][0]
                self.assertIn(mapping["target_node"], outline)
                np.testing.assert_allclose(mesh.nodes[mapping["target_node"], :2], expected)
                # The fourth finite guide ends short of the band. Its global grid
                # line inserts the original normal projection in the final interface.
                self.assertTrue(np.any(np.all(np.isclose(mesh.nodes[outline, :2], [-.25, 0.]), axis=1)))

    def test_infeasible_preferred_fixed_layout_retries_with_same_global_interface(self):
        mesh = self.seed()
        original = _full._generate_layer_adaptive_mesh
        attempted = []

        def build(*args, **kwargs):
            if kwargs.get("fixed_outer_boundary"):
                preferred = kwargs["_prepared_source"].get("balanced_outer_targets")
                attempted.append((bool(preferred), tuple(kwargs["outline_o"])))
                if preferred:
                    raise QuadLayerError("infeasible fixed partition", code="unmeshable_section_layout")
            return original(*args, **kwargs)

        with patch.object(_full, "_generate_layer_adaptive_mesh", side_effect=build):
            result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=self.outer, pattern_lines=self.guides)
        self.assertEqual([preferred for preferred, _ in attempted], [True, False])
        self.assertEqual(attempted[0][1], attempted[1][1])
        self.assertEqual(set(result.layer_outlines[0][0]), set(attempted[1][1]))

    def test_remote_guides_remain_distinct_when_balanced_front_bridges_their_tolerance(self):
        # Each guide lies within tolerance of the free contact at y=-.125.
        # The two guide supports themselves are more than one tolerance apart.
        guides = self.guides[:3] + [[[-6., y], [-4., y]] for y in (-.12575, -.12425)]
        for clipped in (False, True):
            with self.subTest(clipped=clipped):
                mesh = self.seed(clipped)
                seed_nodes, seed_cells = mesh.nodes.copy(), mesh.elements.copy()
                source = EditorMesh2D.outlines(mesh)[0]
                plan = plan_quad_sections(mesh, source, 2., expand_size=1., expand_ratio=1.5,
                                          pattern_lines=guides)
                contact = next(r for r in plan.diagnostics["balanced_outer_contacts"]
                               if r["corner"] == 0 and r["side"] == "outgoing")
                np.testing.assert_allclose(plan.seams[contact["seam_id"]].points[-1], [-.25, -.125])
                result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=self.outer,
                                                     pattern_lines=guides)
                layer = result.diagnostics["layers"][0][0]
                actual = next(r for r in layer["corner_mappings"] if r["corner"] == 0 and r["side"] == "outgoing")
                np.testing.assert_array_equal(actual["target"], [-.25, 0.])
                np.testing.assert_array_equal(mesh.nodes[:len(seed_nodes)], seed_nodes)
                np.testing.assert_array_equal(mesh.elements[:len(seed_cells)], seed_cells)
                for guide in guides[-2:]:
                    for point in guide:
                        self.assertTrue(np.any(np.all(mesh.nodes[:, :2] == point, axis=1)))

    def test_replanning_after_global_validation_discards_staged_layers_and_node_ids(self):
        original = _full._validate_complete
        for clipped in (False, True):
            with self.subTest(clipped=clipped):
                mesh = self.seed(clipped)
                attempts = []

                def validate(trial, *args, **kwargs):
                    has_contact = np.any(np.all(trial.nodes[:, :2] == [-.25, -.125], axis=1))
                    attempts.append(has_contact)
                    if has_contact:
                        raise QuadLayerError("incompatible final interface", code="invalid_full_mesh")
                    return original(trial, *args, **kwargs)

                with patch.object(_full, "_validate_complete", side_effect=validate):
                    result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=self.outer,
                                                         pattern_lines=self.guides)
                self.assertTrue(attempts[0])
                self.assertFalse(attempts[-1])
                self.assertEqual(len(result.diagnostics["layers"]), 1)
                np.testing.assert_array_equal(np.unique(mesh.elements), np.arange(mesh.node_count))
