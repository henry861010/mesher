"""User-defined target fronts preserve geometry and every supplied boundary point."""

import unittest
from unittest.mock import patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, generate_layer_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.adapter.layer import _mesher
from mesher.mesh2d.editor import EditorMesh2D
from tests.unit.mesh2d import test_extend_quad_layer as layer_checks
from tests.unit.mesh2d.test_extend_quad_layer import _target_ids
from tests.unit.mesh2d.test_corner_repair import _step
from tests.unit.mesh2d.test_slot_repair import _blocks, _c_slot


def _target():
    return np.array([[-.7, -.4], [-.7, 3.8], [4.9, 3.8], [4.9, -.4]])


def _mixed_recess_target(kind, *, blocker=False):
    def grid(lo, hi):
        return np.arange(lo, hi + .125, .25)
    xmax = 5 if kind == "slot" else 3.5
    blocks = [(grid(0, xmax), grid(-1, 0)), (grid(0, 1), grid(0, 2)),
              (grid(2, 3), grid(0, 2))]
    if kind == "slot":
        blocks.append((grid(4, 5), grid(0, 2)))
    if blocker:
        blocks.append(([1.25, 1.5], [.5, .75]))
    mesh, outline = _blocks(blocks)
    # Both features close at the automatic reach .6. Only the left U is
    # filled: the supplied right-hand recess starts *above* the old lips.
    target = [(-.5, -1.5), (-.5, 2.5), (3.25, 2.5), (3.25, 2.25)]
    if kind == "slot":
        target.extend([(3.75, 2.25), (3.75, 2.5), (5.5, 2.5)])
    else:
        target.append((4., 2.25))
    target.append((xmax + .5, -1.5))
    return mesh, outline, _target_ids(mesh, target)


class OutlineTargetTests(unittest.TestCase):
    assert_layer = layer_checks.ExtendQuadLayerTests.assert_layer
    assert_pattern_covered = layer_checks.ExtendQuadLayerTests.assert_pattern_covered
    assert_unchanged = layer_checks.ExtendQuadLayerTests.assert_unchanged
    run_layer = layer_checks.ExtendQuadLayerTests.run_layer
    _snapshot = staticmethod(layer_checks.ExtendQuadLayerTests._snapshot)

    def assert_target(self, mesh, result, target):
        ids = np.asarray(target, dtype=np.int64)
        self.assertTrue(set(ids).issubset(result.outline))
        target = mesh.nodes[ids, :2]
        if np.array_equal(target[0], target[-1]):
            target = target[:-1]
        front = mesh.nodes[layer_checks._outline_nodes(result.outline), :2]
        scale = float(np.max(np.ptp(target, axis=0)))
        origin = target[0]
        normalized_target = (target - origin) / scale
        normalized_front = (front - origin) / scale
        for point in normalized_target:
            matches = np.linalg.norm(normalized_front - point, axis=1) <= 1e-10
            self.assertEqual(np.count_nonzero(matches), 1,
                             "every supplied target point must be one front node")
        # Check the entire returned boundary, not only its extrema or vertices.
        for point in normalized_front:
            on_target = False
            for first, second in zip(normalized_target, np.roll(normalized_target, -1, axis=0)):
                vector, delta = second - first, point - first
                projection = float(delta @ vector / (vector @ vector))
                if (abs(layer_checks._cross(vector, delta)) <= 1e-10
                        and -1e-10 <= projection <= 1 + 1e-10):
                    on_target = True
                    break
            self.assertTrue(on_target, "the generated front must follow the supplied polygon")

    def test_none_retains_automatic_extension(self):
        automatic, outline = layer_checks._rectangle()
        explicit, _ = layer_checks._rectangle()
        first = generate_layer_adaptive_mesh(automatic, outline, .5)
        second = generate_layer_adaptive_mesh(explicit, outline, .5, outline_o=None)
        np.testing.assert_array_equal(automatic.nodes, explicit.nodes)
        np.testing.assert_array_equal(automatic.elements, explicit.elements)
        for before, after in zip(first.outline, second.outline):
            np.testing.assert_array_equal(before, after)
        mesh, outline = layer_checks._rectangle()
        np.testing.assert_array_equal(plan_quad_sections(mesh, outline, .5).front,
                                      plan_quad_sections(mesh, outline, .5, outline_o=None).front)

    def test_target_geometry_is_independent_of_element_size(self):
        counts = []
        for size in (.4, .8):
            with self.subTest(size=size):
                mesh, outline = layer_checks._rectangle()
                target = _target()
                original = target.copy()
                ids = _target_ids(mesh, target)
                result = self.run_layer(mesh, outline, h=size, outline_o=ids)
                self.assert_target(mesh, result, ids)
                np.testing.assert_array_equal(target, original)
                counts.append(len(layer_checks._outline_nodes(result.outline)))
        self.assertGreater(counts[0], counts[1])

    def test_nonuniform_anchors_on_lines_corner_arms_and_seam_contacts_survive(self):
        target = np.array([
            [-.5, -.5], [-.5, -.25], [-.5, 0.], [-.5, 1.3], [-.5, 3.],
            [-.5, 3.5], [-.2, 3.5], [0., 3.5], [1.25, 3.5], [1.4, 3.5],
            [4., 3.5], [4.5, 3.5], [4.5, 3.2], [4.5, 3.], [4.5, 1.7],
            [4.5, 0.], [4.5, -.5], [4., -.5], [2.3, -.5], [0., -.5],
        ])
        mesh, outline = layer_checks._rectangle()
        ids = _target_ids(mesh, target)
        result = self.run_layer(mesh, outline, outline_o=ids)
        self.assert_target(mesh, result, ids)
        self.assertGreater(len(layer_checks._outline_nodes(result.outline)), len(target))

    def test_target_accepts_cyclic_starts_winding_and_explicit_closure(self):
        target = np.insert(_target(), 1, [-.7, 1.2], axis=0)
        baseline = None
        for reverse, start, closed in ((False, 0, False), (False, 1, True),
                                       (True, 2, False), (True, 4, True)):
            with self.subTest(reverse=reverse, start=start, closed=closed):
                mesh, outline = layer_checks._rectangle()
                ids = _target_ids(mesh, target)
                supplied = np.roll(ids[::-1] if reverse else ids, start)
                if closed:
                    supplied = np.r_[supplied, supplied[0]]
                supplied.setflags(write=False)
                saved = supplied.copy()
                result = self.run_layer(mesh, outline,
                                        outline_o=supplied if reverse else supplied.tolist())
                self.assert_target(mesh, result, ids)
                np.testing.assert_array_equal(supplied, saved)
                if baseline is None:
                    baseline = mesh.nodes.copy(), mesh.elements.copy()
                else:
                    np.testing.assert_array_equal(mesh.nodes, baseline[0])
                    np.testing.assert_array_equal(mesh.elements, baseline[1])

    def test_preview_contains_anchors_is_readonly_and_does_not_mutate(self):
        mesh, outline = layer_checks._rectangle()
        target = np.insert(_target(), 2, [1.3, 3.8], axis=0)
        ids = _target_ids(mesh, target)
        snapshot = self._snapshot(mesh)
        plan = plan_quad_sections(mesh, outline, .5, outline_o=ids)
        self.assert_unchanged(mesh, snapshot)
        np.testing.assert_allclose(plan.front, _target())
        np.testing.assert_allclose(plan.edge_expansion, [.7, .8, .9, .4])
        boundaries = np.concatenate([section.outer_boundary for section in plan.sections])
        for point in target:
            self.assertTrue(np.any(np.linalg.norm(boundaries - point, axis=1) < 1e-12))
        for points in (plan.front, *(section.outer_boundary for section in plan.sections),
                       *(seam.points for seam in plan.seams)):
            self.assertFalse(points.flags.writeable)
        result = self.run_layer(mesh, outline, outline_o=ids)
        self.assert_target(mesh, result, ids)

    def test_returned_outline_can_be_extended_again(self):
        mesh, outline = layer_checks._rectangle()
        first = self.run_layer(mesh, outline, outline_o=_target_ids(mesh, _target()))
        target = np.array([[-1., -.7], [-1., 4.1], [5.2, 4.1], [5.2, -.7]])
        ids = _target_ids(mesh, target)
        second = self.run_layer(mesh, first.outline, h=.3, outline_o=ids)
        self.assert_target(mesh, second, ids)

    def test_complete_pattern_chords_end_at_custom_front(self):
        mesh, outline, _ = layer_checks._polyomino({(x, y) for x in range(4) for y in range(3)})
        patterns = [[[1., 3.], [1., 3.8]], [[3., 3.], [3., 3.8]]]
        ids = _target_ids(mesh, _target())
        result = self.run_layer(mesh, outline, h=.5, outline_o=ids, pattern_lines=patterns)
        self.assert_target(mesh, result, ids)
        for pattern in patterns:
            self.assert_pattern_covered(mesh, pattern)

    def test_parallel_pattern_beyond_target_does_not_snap_custom_front(self):
        mesh, outline = layer_checks._rectangle()
        pattern = [[1., 4.], [2., 4.]]
        ids = _target_ids(mesh, _target())
        result = self.run_layer(mesh, outline, h=.5, outline_o=ids,
                                pattern_lines=[pattern], expand_ratio=2.)
        self.assert_target(mesh, result, ids)

    def test_hole_target_preserves_user_points(self):
        cells = {(x, y) for x in range(12) for y in range(12)
                 if x < 4 or x >= 8 or y < 4 or y >= 8}
        mesh, _, lookup = layer_checks._polyomino(cells)
        mesh.nodes[:, :2] /= 4
        outline = ([lookup[x, 4] for x in range(4, 8)]
                   + [lookup[8, y] for y in range(4, 8)]
                   + [lookup[x, 8] for x in range(8, 4, -1)]
                   + [lookup[4, y] for y in range(8, 4, -1)])
        target = np.array([[1.15, 1.2], [1.5, 1.2], [1.8, 1.2],
                           [1.8, 1.85], [1.15, 1.85]])
        ids = _target_ids(mesh, target)
        result = self.run_layer(mesh, outline, h=.2, outline_o=ids)
        self.assert_target(mesh, result, ids)

    def test_small_resolved_hole_target_matches_automatic_front(self):
        cells = {(x, y) for x in range(5) for y in range(5)
                 if x in (0, 4) or y in (0, 4)}
        mesh, _, _ = layer_checks._polyomino(cells)
        radius, target_radius = 2.**19, .0625
        axis = np.array([-2 * radius, -radius, -target_radius, target_radius, radius, 2 * radius])
        mesh.nodes[:, :2] = axis[mesh.nodes[:, :2].astype(int)]
        outline = next(loop for loop in EditorMesh2D.outlines(mesh)
                       if mesh.nodes[loop, :2].max() == radius)
        target = target_radius * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        ids = _target_ids(mesh, target)
        size = radius - target_radius
        automatic = Mesh2D(mesh.nodes.copy(), mesh.elements.copy())
        snapshot = self._snapshot(mesh)

        plan = plan_quad_sections(mesh, outline, size, outline_o=ids)
        np.testing.assert_array_equal(plan.front, target)
        self.assert_unchanged(mesh, snapshot)
        generated = generate_layer_adaptive_mesh(automatic, outline, size)
        specified = generate_layer_adaptive_mesh(mesh, outline, size, outline_o=ids)
        np.testing.assert_array_equal(mesh.nodes[:len(snapshot[2])], snapshot[2])
        np.testing.assert_array_equal(mesh.elements[:len(snapshot[3])], snapshot[3])
        np.testing.assert_array_equal(specified.outline, ids)
        np.testing.assert_array_equal(automatic.nodes[generated.outline, :2], target)
        np.testing.assert_array_equal(mesh.nodes[mesh.elements], automatic.nodes[automatic.elements])

    def test_concave_target_matches_the_source_corner_sequence(self):
        coarse = {(0, 0), (1, 0), (0, 1)}
        cells = {(3*x+dx, 3*y+dy) for x, y in coarse for dx in range(3) for dy in range(3)}
        mesh, outline, _ = layer_checks._polyomino(cells)
        mesh.nodes[:, :2] /= 3
        target = np.array([[-.2, -.2], [-.2, 2.2], [1.2, 2.2],
                           [1.2, 1.2], [2.2, 1.2], [2.2, -.2]])
        ids = _target_ids(mesh, target)
        result = self.run_layer(mesh, outline, h=.2, outline_o=ids)
        self.assert_target(mesh, result, ids)

    def test_target_applies_after_slot_and_corner_repair(self):
        for fixture, size, key in ((_c_slot, .5, 'slot_repairs'), (_step, 1., 'corner_repairs')):
            with self.subTest(repair=key):
                mesh, outline = fixture()
                target = np.array([[-.6, -.6], [-.6, 3.6], [3.6, 3.6], [3.6, -.6]])
                ids = _target_ids(mesh, target)
                baseline = plan_quad_sections(mesh, outline, size)
                snapshot = self._snapshot(mesh)
                preview = plan_quad_sections(mesh, outline, size, outline_o=ids)
                self.assert_unchanged(mesh, snapshot)
                self.assertIsNotNone(preview.prepared_source)
                np.testing.assert_array_equal(preview.prepared_source.nodes, baseline.prepared_source.nodes)
                np.testing.assert_array_equal(preview.prepared_source.elements, baseline.prepared_source.elements)
                result = self.run_layer(mesh, outline, h=size, outline_o=ids)
                self.assertEqual(len(result.diagnostics[key]), 1)
                self.assert_target(mesh, result, ids)

    def test_custom_target_does_not_enable_otherwise_untriggered_repair(self):
        mesh, outline = _step()
        # At .75 the existing automatic expansion does not repair this step.
        # A rectangular target therefore has incompatible corner topology.
        target = np.array([[-1., -1.], [-1., 4.], [4., 4.], [4., -1.]])
        ids = _target_ids(mesh, target)
        snapshot = self._snapshot(mesh)
        for operation in (plan_quad_sections, generate_layer_adaptive_mesh):
            with self.subTest(operation=operation.__name__):
                with self.assertRaises(QuadLayerError):
                    operation(mesh, outline, .75, outline_o=ids)
                self.assert_unchanged(mesh, snapshot)

    def test_one_target_keeps_one_recess_and_closes_another(self):
        for kind in ("slot", "corner"):
            with self.subTest(retained=kind):
                mesh, outline, ids = _mixed_recess_target(kind)
                before = self._snapshot(mesh)
                options = dict(expand_size=.6, outline_o=ids)
                plan = plan_quad_sections(mesh, outline, 1.2, **options)
                self.assert_unchanged(mesh, before)
                result = generate_layer_adaptive_mesh(mesh, outline, 1.2, **options)
                for info in (plan.diagnostics, result.diagnostics):
                    self.assertEqual(len(info["slot_repairs"]), 1)
                    self.assertEqual(info["corner_repairs"], [])
                    polygon = np.asarray(info["slot_repairs"][0]["polygon"])
                    np.testing.assert_allclose(polygon.min(axis=0), [1., 0.])
                    np.testing.assert_allclose(polygon.max(axis=0), [2., 2.])
                self.assert_target(mesh, result, ids)

    def test_mixed_target_does_not_hide_a_blocked_repair(self):
        mesh, outline, ids = _mixed_recess_target("slot", blocker=True)
        snapshot = self._snapshot(mesh)
        for operation in (plan_quad_sections, generate_layer_adaptive_mesh):
            with self.assertRaises(QuadLayerError) as caught:
                operation(mesh, outline, 1.2, expand_size=.6, outline_o=ids)
            self.assertEqual(caught.exception.context["reason"], "blocked_repair")
            self.assertEqual(caught.exception.context["blocker"]["kind"], "seed")
            self.assert_unchanged(mesh, snapshot)

    def test_misaligned_slot_target_matches_six_prepared_edges(self):
        mesh, outline = _c_slot(2.25)
        target = np.array([[-.6, -.4], [-.6, 3.6], [1.3, 3.6], [3.6, 3.6],
                           [3.6, 1.6], [2.85, 1.6], [2.85, -.4]])
        ids = _target_ids(mesh, target)
        baseline = plan_quad_sections(mesh, outline, .5)
        self.assertEqual(len(baseline.front), 6)
        snapshot = self._snapshot(mesh)
        preview = plan_quad_sections(mesh, outline, .5, outline_o=ids)
        self.assert_unchanged(mesh, snapshot)
        self.assertEqual(len(preview.front), 6)
        np.testing.assert_array_equal(preview.prepared_source.nodes, baseline.prepared_source.nodes)
        np.testing.assert_array_equal(preview.prepared_source.elements, baseline.prepared_source.elements)
        result = self.run_layer(mesh, outline, outline_o=ids)
        self.assertEqual(len(result.diagnostics['slot_repairs']), 1)
        self.assertEqual(len(layer_checks._corners(mesh, result.outline)), 6)
        self.assert_target(mesh, result, ids)

    def test_target_is_scale_translation_and_rotation_invariant(self):
        for scale, shift, rotate in ((1e-7, np.array([0., 0.]), False),
                                      (1e6, np.array([0., 0.]), True),
                                      (1., np.array([1e6, -2e6]), False)):
            with self.subTest(scale=scale, shift=shift, rotate=rotate):
                mesh, outline = layer_checks._rectangle()
                target = np.insert(_target(), 2, [1.3, 3.8], axis=0)
                rotation = np.array([[0., -1.], [1., 0.]]) if rotate else np.eye(2)
                mesh.nodes[:, :2] = mesh.nodes[:, :2] @ rotation.T * scale + shift
                target = target @ rotation.T * scale + shift
                ids = _target_ids(mesh, target)
                result = self.run_layer(mesh, outline, h=.5*scale, outline_o=ids, tolerance=.001 * scale)
                self.assert_target(mesh, result, ids)

    def test_invalid_target_id_inputs_are_typed_and_atomic(self):
        for operation in (plan_quad_sections, generate_layer_adaptive_mesh):
            mesh, outline = layer_checks._rectangle()
            ids = _target_ids(mesh, _target())
            invalid = ([], 4, ids.astype(float), ids.astype(str), [True] * 4,
                       ids[:, None], _target(), [[4, 5], [6]], ids[:3],
                       [-1, *ids[1:]], [mesh.node_count, *ids[1:]],
                       [10 ** 100, *ids[1:]], np.r_[ids, ids[1]],
                       np.r_[ids, ids[0], ids[0]])
            snapshot = self._snapshot(mesh)
            for supplied in invalid:
                with self.subTest(operation=operation.__name__, supplied=repr(supplied)):
                    with self.assertRaises(QuadLayerError) as caught:
                        operation(mesh, outline, .5, outline_o=supplied)
                    self.assertEqual(caught.exception.code, "invalid_input")
                    self.assertEqual(caught.exception.context["parameter"], "outline_o")
                    self.assertEqual(caught.exception.context["stage"], "input_validation")
                    self.assert_unchanged(mesh, snapshot)

    def test_invalid_target_geometry_and_topology_are_atomic(self):
        invalid = (
            [[-.5, -.5], [-.5, np.nan], [4.5, 3.5], [4.5, -.5]],
            [[-.5, -.5], [-.5, 3.5], [np.inf, 3.5], [4.5, -.5]],
            [[-.5, -.5], [-.5, -.5], [-.5, 3.5], [4.5, 3.5], [4.5, -.5]],
            [[-.5, -.5], [-.4, 3.5], [4.5, 3.5], [4.5, -.5]],
            [[-.5, -.5], [-.5, 3.5], [4.5, 3.5], [-.5, -.5], [4.5, -.5]],
            [[0., -.5], [0., 3.5], [4.5, 3.5], [4.5, -.5]],
            [[.5, -.5], [.5, 3.5], [4.5, 3.5], [4.5, -.5]],
            [[1., 1.], [1., 2.], [3., 2.], [3., 1.]],
            [[-.5, -.5], [-.5, 3.5], [2., 3.5], [2., 4.], [4.5, 4.], [4.5, -.5]],
            [[-.5, -.5], [-.5, 3.5], [3., 3.5], [3., -1.], [5., -1.], [5., 4.],
             [4.5, 4.], [4.5, -.5]],
        )
        for index, target in enumerate(invalid):
            for operation in (plan_quad_sections, generate_layer_adaptive_mesh):
                with self.subTest(target=index, operation=operation.__name__):
                    mesh, outline = layer_checks._rectangle()
                    ids = _target_ids(mesh, target)
                    snapshot = self._snapshot(mesh)
                    with self.assertRaises(QuadLayerError):
                        operation(mesh, outline, .5, outline_o=ids)
                    self.assert_unchanged(mesh, snapshot)

    def test_incomplete_pattern_to_custom_target_is_atomic(self):
        mesh, outline, _ = layer_checks._polyomino({(x, y) for x in range(4) for y in range(3)})
        ids = _target_ids(mesh, _target())
        snapshot = self._snapshot(mesh)
        for operation in (plan_quad_sections, generate_layer_adaptive_mesh):
            with self.subTest(operation=operation.__name__):
                with self.assertRaises(QuadLayerError):
                    operation(mesh, outline, .5, outline_o=ids,
                              pattern_lines=[[[1., 3.], [1., 3.5]]])
                self.assert_unchanged(mesh, snapshot)

    def test_custom_target_honors_output_budget_atomically(self):
        baseline, outline = layer_checks._rectangle()
        ids = _target_ids(baseline, _target())
        count = generate_layer_adaptive_mesh(baseline, outline, .5, outline_o=ids).diagnostics['added_elements']
        mesh, outline = layer_checks._rectangle()
        ids = _target_ids(mesh, _target())
        snapshot = self._snapshot(mesh)
        with self.assertRaises(QuadLayerError):
            generate_layer_adaptive_mesh(mesh, outline, .5, outline_o=ids, max_added_elements=count-1)
        self.assert_unchanged(mesh, snapshot)
        result = self.run_layer(mesh, outline, outline_o=ids, max_added_elements=count)
        self.assertEqual(result.diagnostics['added_elements'], count)

    def test_late_custom_target_validation_failure_is_atomic(self):
        mesh, outline = layer_checks._rectangle()
        ids = _target_ids(mesh, _target())
        snapshot = self._snapshot(mesh)
        with patch.object(_mesher, '_validate_patch', side_effect=QuadLayerError('injected failure')):
            with self.assertRaisesRegex(QuadLayerError, 'injected failure'):
                generate_layer_adaptive_mesh(mesh, outline, .5, outline_o=ids)
        self.assert_unchanged(mesh, snapshot)


    @staticmethod
    def _attached_target(reverse_cells=False):
        mesh, outline = layer_checks._rectangle()
        ids = _target_ids(mesh, [
            [-.5, -.5], [-.5, 3.5], [0., 3.5], [.5, 3.5],
            [1., 3.5], [4., 3.5], [4.5, 3.5], [4.5, -.5],
        ])
        first = mesh.node_count
        mesh.nodes = np.vstack((mesh.nodes, [[1., 4., 0.], [.5, 4., 0.]]))
        cell = [int(ids[3]), int(ids[4]), first, first + 1]
        mesh.elements = np.vstack((mesh.elements, cell[::-1] if reverse_cells else cell))
        return mesh, outline, ids

    def test_target_nodes_already_used_by_elements_join_at_shared_edge(self):
        for reverse in (False, True):
            with self.subTest(reverse_cells=reverse):
                mesh, outline, ids = self._attached_target(reverse)
                snapshot = self._snapshot(mesh)
                plan_quad_sections(mesh, outline, .5, outline_o=ids)
                self.assert_unchanged(mesh, snapshot)
                result = self.run_layer(mesh, outline, outline_o=ids)
                self.assert_target(mesh, result, ids)
                edge = set(map(int, ids[3:5]))
                owners = [(int(a), int(b)) for quad in mesh.elements
                          for a, b in zip(quad, np.roll(quad, -1)) if {a, b} == edge]
                self.assertEqual(len(owners), 2)
                if not reverse:
                    self.assertEqual(owners[0], owners[1][::-1])

    def test_subdivision_of_existing_target_edge_fails_atomically(self):
        mesh, outline, ids = self._attached_target()
        snapshot = self._snapshot(mesh)
        with self.assertRaises(QuadLayerError) as caught:
            generate_layer_adaptive_mesh(mesh, outline, .25, outline_o=ids)
        self.assertEqual(caught.exception.code, "topology_change")
        self.assert_unchanged(mesh, snapshot)

    def test_nonmanifold_target_edge_fails_atomically(self):
        mesh, outline, ids = self._attached_target()
        mesh.elements = np.vstack((mesh.elements, mesh.elements[-1]))
        snapshot = self._snapshot(mesh)
        with self.assertRaises(QuadLayerError) as caught:
            generate_layer_adaptive_mesh(mesh, outline, .5, outline_o=ids)
        self.assertEqual(caught.exception.code, "topology_change")
        self.assertEqual(caught.exception.context["parameter"], "outline_o")
        self.assert_unchanged(mesh, snapshot)

    def test_target_corner_requires_a_continuous_fan_of_cells(self):
        outline = [0, 3, 2, 1]
        target = np.arange(4, 16)
        # Node 10 is the top right target corner (2, 2).
        points = [[0, 0], [1, 0], [1, 1], [0, 1],
                  [-1, -1], [-1, 0], [-1, 1], [-1, 2], [0, 2], [1, 2],
                  [2, 2], [2, 1], [2, 0], [2, -1], [1, -1], [0, -1]]
        for fixed in (False, True):
            with self.subTest(fixed=fixed):
                # A diagonal cell would share a temperature DOF at one point.
                mesh = Mesh2D(points + [[3, 2], [3, 3], [2, 3]],
                              [[0, 1, 2, 3], [10, 16, 17, 18]])
                snapshot = self._snapshot(mesh)
                with self.assertRaises(QuadLayerError) as caught:
                    generate_layer_adaptive_mesh(mesh, outline, 1., outline_o=target,
                                                 fixed_outer_boundary=fixed)
                self.assertEqual(caught.exception.code, "topology_change")
                self.assertEqual(caught.exception.context["node_id"], 10)
                self.assertEqual(caught.exception.context["boundary_degree"], 4)
                self.assert_unchanged(mesh, snapshot)

                # Two old cells meeting at a point are valid here: the new layer
                # joins both along full edges and connects their fans at node 10.
                mesh = Mesh2D(points + [[2, 3], [1, 3], [3, 1], [3, 2]],
                              [[0, 1, 2, 3], [9, 10, 16, 17], [11, 18, 19, 10]])
                result = generate_layer_adaptive_mesh(mesh, outline, 1., outline_o=target,
                                                      fixed_outer_boundary=fixed)
                self.assertTrue(set(target).issubset(result.outline))
                self.assertEqual(len(EditorMesh2D.outlines(mesh)), 1)

    def test_existing_element_on_the_layer_side_of_target_fails_atomically(self):
        mesh, outline, ids = self._attached_target()
        mesh.nodes[-2:, 1] = 3.25
        snapshot = self._snapshot(mesh)
        with self.assertRaises(QuadLayerError) as caught:
            generate_layer_adaptive_mesh(mesh, outline, .5, outline_o=ids)
        self.assertEqual(caught.exception.code, "topology_change")
        self.assert_unchanged(mesh, snapshot)

    def test_nonconsecutive_target_ids_ignore_unrelated_duplicate_coordinates(self):
        mesh, outline = layer_checks._rectangle()
        target = np.insert(_target(), 1, [-.7, 1.2], axis=0)
        # Register a shuffled set interleaved with unrelated duplicate coordinates.
        order = np.array([3, 1, 4, 0, 2])
        first = mesh.node_count
        pairs = np.repeat(target[order], 2, axis=0)
        _target_ids(mesh, pairs)
        ids = first + 2 * np.argsort(order) + 1
        original = mesh.nodes.copy()
        result = self.run_layer(mesh, outline, outline_o=ids)
        self.assert_target(mesh, result, ids)
        np.testing.assert_array_equal(mesh.nodes[:len(original)], original)
        self.assertTrue(set(range(first, first + len(pairs), 2)).isdisjoint(result.outline))

    def test_final_validation_rejects_coordinate_only_anchor_substitution(self):
        mesh, outline = layer_checks._rectangle()
        ids = _target_ids(mesh, _target())
        duplicate = mesh.node_count
        mesh.nodes = np.vstack((mesh.nodes, mesh.nodes[ids[0]]))
        snapshot = self._snapshot(mesh)
        original_fill = _mesher.fill_sections

        def substituted(*args, **kwargs):
            nodes, quads, boundary, diagnostics = original_fill(*args, **kwargs)
            quads = quads.copy()
            quads[quads == ids[0]] = duplicate
            boundary = [[duplicate if node == ids[0] else node for node in chain]
                        for chain in boundary]
            return nodes, quads, boundary, diagnostics

        with patch.object(_mesher, "fill_sections", side_effect=substituted):
            with self.assertRaises(QuadLayerError) as caught:
                generate_layer_adaptive_mesh(mesh, outline, .5, outline_o=ids)
        self.assertEqual(caught.exception.context["parameter"], "outline_o")
        self.assert_unchanged(mesh, snapshot)


if __name__ == '__main__':
    unittest.main()
