import unittest
from unittest.mock import patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, generate_full_adaptive_mesh
from mesher.mesh2d.adapter._join_movement import JoinMovement
from mesher.mesh2d.adapter._merge_patch import Run
from mesher.mesh2d.adapter.layer._pattern_index import PatternIndex
from mesher.tolerance import resolve_tolerance


class JoinMovementTests(unittest.TestCase):
    def setUp(self):
        self.wall = np.array([[-3., -3.], [3., -3.], [3., 4.], [-3., 4.]])
        self.nodes = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [0., 2.], [1., 2.]])
        self.cells = [[0, 1, 3, 2], [2, 3, 5, 4]]

    def ledger(self, nodes=None, patterns=(), locked=()):
        mesh = Mesh2D(self.nodes if nodes is None else nodes, self.cells)
        ledger = JoinMovement(locked, self.wall, PatternIndex(patterns), resolve_tolerance(1e-6))
        ledger.bind(mesh)
        return mesh, ledger

    def front(self, mesh):
        return Run([1, 3, 5], mesh.nodes[[1, 3, 5], :2], 1, 1)

    def test_path_budget_counts_both_directions_and_restores_trials(self):
        mesh, ledger = self.ledger()
        p = self.front(mesh)
        np.testing.assert_allclose(ledger.interval(p, 1), [.9, 1.1])
        with self.assertRaises(QuadLayerError):
            with ledger.trial({3: (1., 1.100001)}):
                self.fail("over-budget trial")
        for y in (1.06, 1.02):
            old = mesh.nodes.copy()
            moves = {3: (1., y)}
            with ledger.trial(moves) as costs:
                next_mesh = Mesh2D(mesh.nodes, mesh.elements)
            np.testing.assert_array_equal(old, mesh.nodes)
            ledger.commit(moves, costs)
            mesh = next_mesh
            ledger.bind(mesh)
            interval = ledger.interval(self.front(mesh), 1)
        np.testing.assert_allclose(interval, [1.02, 1.02])
        self.assertAlmostEqual(ledger.spent[3], .1)
        with self.assertRaises(QuadLayerError):
            with ledger.trial({3: (1., 1.021)}):
                self.fail("spent path budget")

    def test_adjacent_quad_limit_and_geometric_anchors(self):
        nodes = self.nodes.copy()
        nodes[:, 0] *= .1
        mesh, ledger = self.ledger(nodes)
        run = self.front(mesh)
        np.testing.assert_allclose(ledger.quality_interval(run, 1), [1., 1.])
        with self.assertRaises(QuadLayerError):
            with ledger.trial({3: (.1, 1.05)}):
                self.fail("changed Quad4 has aspect ratio above ten")
        np.testing.assert_array_equal(mesh.nodes[:, :2], nodes)
        for patterns, locked in (([[(.5, 1.), (1.5, 1.)]], ()),
                                 ([[(1., 1.), (1., 1.6)]], ()), ((), (3,))):
            mesh, ledger = self.ledger(patterns=patterns, locked=locked)
            self.assertEqual(ledger.interval(self.front(mesh), 1), (1., 1.))
        mesh, ledger = self.ledger()
        self.assertEqual(ledger.interval(self.front(mesh), 0), (0., 0.))

    def test_near_axis_line_uses_its_physical_tangent_and_locks_a_bend(self):
        nodes = self.nodes.copy()
        nodes[:, 0] += 1.e-5 * nodes[:, 1]
        mesh, ledger = self.ledger(nodes)
        p = self.front(mesh)
        self.assertGreater(ledger.interval(p, 1)[1], 1.)
        with ledger.trial({3: (nodes[3, 0], 1.05)}):
            self.assertAlmostEqual(mesh.nodes[3, 0], 1. + 1.05e-5, places=14)
        nodes[3, 0] += 1.e-7
        mesh, ledger = self.ledger(nodes)
        self.assertEqual(ledger.interval(self.front(mesh), 1), (1., 1.))

    def test_fixed_node_ids_are_validated_even_without_contact(self):
        for invalid in ([-1], [6], [1.2], [True], 2):
            with self.subTest(invalid=invalid):
                mesh = Mesh2D(self.nodes, self.cells)
                original_nodes, original_elements = mesh.nodes, mesh.elements
                with self.assertRaises(QuadLayerError) as failure:
                    generate_full_adaptive_mesh(mesh, [1.], outer_outline=self.wall, fixed_node_ids=invalid)
                self.assertEqual(failure.exception.context['stage'], 'input_validation')
                self.assertIs(mesh.nodes, original_nodes)
                self.assertIs(mesh.elements, original_elements)

    def test_final_interface_veto_releases_the_trial_move(self):
        from mesher.mesh2d.adapter import _full
        from tests.unit.mesh2d.test_join_shapes import FullJoinShapeTests, sampled_pair

        mesh, _ = sampled_pair([0, 1, 2, 3, 4], [1.04, 2, 3], .9)
        original = mesh.nodes.copy()
        validate = _full._validate_complete
        trials = []

        def reject_first(*args, **kwargs):
            trials.append(dict(kwargs['moved_nodes']))
            if len(trials) == 1:
                raise QuadLayerError("infeasible final interface", code="fixed_boundary_conflict")
            return validate(*args, **kwargs)

        with patch.object(_full, '_validate_complete', reject_first):
            result = generate_full_adaptive_mesh(mesh, [1.7], outer_outline=FullJoinShapeTests.frame,
                                                 tolerance=1e-6)
        self.assertTrue(trials[0])
        self.assertEqual(trials[1:], [{}])
        self.assertEqual(result.diagnostics['join_node_travel'], {})
        self.assertEqual(result.diagnostics['contact_events'][0]['shape'], 'oblique')
        np.testing.assert_array_equal(mesh.nodes[:len(original)], original)
