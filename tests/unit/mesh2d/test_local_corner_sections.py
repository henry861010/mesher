"""Local section selection on independently sampled steps and unequal-height U slots."""

import unittest
from unittest.mock import patch

import numpy as np

from mesher.mesh2d.adapter import QuadLayerError, plan_quad_sections
from mesher.mesh2d.adapter.layer import _mesher
from mesher.mesh2d.adapter.layer._construction import sections as construction
from mesher.mesh2d.adapter.layer._planning.sections import partition_sections
from mesher.mesh2d.editor import EditorMesh2D
from tests.unit.mesh2d import test_extend_quad_layer as checks
from tests.unit.mesh2d import test_fixed_layer_boundary as fixed_checks
from tests.unit.mesh2d.test_slot_repair import _blocks


def _step(depth):
    # The two regions join at y=0. Give each arm genuinely different source pitches.
    wall = np.array([-1., -.66, -.34, 0.]) * depth
    top = [0., .5, 1.25, 2.]
    return _blocks([
        ([-2., -1., 0.], np.r_[wall[:-1], top]),
        ([0., .75, 1.4, 2.15, 2.8, 3.5, 4.25, 5.], top),
    ])


def _slot(width, *, swap=False, floor=None):
    def samples(start, end):
        return np.linspace(start, end, round((end - start) / .5) + 1)

    left, right = samples(-2., 0.), samples(width, width + 2.)
    bottom = np.r_[left, samples(0., width)[1:-1] if floor is None else floor, right]
    left_height, right_height = (9., 4.) if swap else (4., 9.)
    return _blocks([
        (bottom, samples(-2., 0.)),
        (left, samples(0., left_height)),
        (right, samples(0., right_height)),
    ])


def _inside_frame(seed, *, attach_at_bottom):
    """Join a protrusion to a rectangular material frame to obtain one genuine cavity."""
    source = seed.nodes[seed.elements, :2]
    low, high = source.min(axis=1), source.max(axis=1)
    xs = np.unique(source[:, :, 0])
    ys = np.unique(source[:, :, 1])
    grid_x = np.r_[[-14., -12., -9., -6., -4.], xs, [10., 13., 16., 18.]]
    grid_y = np.r_[[-14., -12., -9., -6.], ys, np.linspace(ys[-1], 18., 5)[1:], 20.]
    material = []
    for x0, x1 in zip(grid_x, grid_x[1:]):
        for y0, y1 in zip(grid_y, grid_y[1:]):
            frame = x0 < -12 or x1 > 16 or y0 < -12 or y1 > 18
            if attach_at_bottom:
                bridge = xs[0] <= x0 < x1 <= xs[-1] and y1 <= ys[0]
            else:
                bridge = x1 <= xs[0] and ys[0] <= y0 < y1 <= ys[-1]
            midpoint = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            if frame or bridge or np.any(np.all((midpoint > low) & (midpoint < high), axis=1)):
                material.append(([x0, x1], [y0, y1]))
    mesh, _ = _blocks(material)
    hole, = [loop for loop in EditorMesh2D.outlines(mesh) if checks._area(mesh.nodes[loop, :2]) > 0]
    return mesh, hole


class LocalCornerSectionsTests(unittest.TestCase):
    assert_layer = checks.ExtendQuadLayerTests.assert_layer
    run_layer = checks.ExtendQuadLayerTests.run_layer
    assert_pattern_covered = checks.ExtendQuadLayerTests.assert_pattern_covered
    assert_exact_interface = fixed_checks.FixedLayerBoundaryTests.assert_exact_interface

    def test_l_shared_corner_preserves_front_and_next_layer_quality(self):
        # Translate, rotate, reflect and rescale the same nonuniform source.
        for matrix, scale, shift in (
            ([[1., 0.], [0., 1.]], 1., [0., 0.]),
            ([[0., 1.], [-1., 0.]], 3., [122., -77.]),
            ([[-1., 0.], [0., 1.]], .25, [-41., 59.]),
        ):
            with self.subTest(matrix=matrix, scale=scale):
                mesh, _ = _step(2.6)
                matrix = np.array(matrix)
                mesh.nodes[:, :2] = mesh.nodes[:, :2] @ matrix * scale + shift
                if np.linalg.det(matrix) < 0.:
                    mesh.elements = mesh.elements[:, ::-1].copy()
                outline = np.roll(EditorMesh2D.outlines(mesh)[0], 3)
                count = mesh.element_count
                first = self.run_layer(mesh, outline, h=5. * scale, expand_size=2.5 * scale)
                front = (mesh.nodes[first.outline, :2] - shift) @ matrix.T / scale
                pitch = np.linalg.norm(np.roll(front, -1, axis=0) - front, axis=1)
                self.assertTrue(np.any(np.all(np.isclose(front, (2.5, -2.5)), axis=1)))
                # The old orphaned vertical segment had length 0.1 and is optional:
                # both section interfaces can share the source-side endpoint.
                self.assertGreater(pitch.min(), .1 + 1e-8)
                kinds = [section['kind'] for section in first.diagnostics['section_details']]
                at = kinds.index('INNER')
                self.assertIn('LINE', (kinds[at - 1], kinds[(at + 1) % len(kinds)]))
                gauss = EditorMesh2D.jacobian_ratios(mesh, sampling='gauss')
                self.assertGreater(gauss[count:].min(), .4)
                count = mesh.element_count
                second = self.run_layer(mesh, first.outline, h=10. * scale, expand_size=5. * scale)
                self.assertEqual(len(second.diagnostics['corner_repairs']), 1)
                gauss = EditorMesh2D.jacobian_ratios(mesh, sampling='gauss')
                self.assertGreater(gauss[count:].min(), .4)

    def test_corner_selection_preserves_or_improves_an_affordable_ordinary_candidate(self):
        def ordinary_only(data, *, repaired_source):
            yield partition_sections(data, repaired_source=repaired_source), frozenset()

        def build(**options):
            mesh, source = _step(3.2)
            start = mesh.element_count
            result = self.run_layer(mesh, source, h=5., expand_size=2.5, **options)
            front = mesh.nodes[result.outline, :2]
            # Evaluate the same world-coordinate notch, independent of section IDs.
            centers = mesh.nodes[mesh.elements[start:], :2].mean(axis=1)
            affected = ((centers[:, 0] > 0.) & (centers[:, 0] < 5.) &
                        (centers[:, 1] < 0.) & (centers[:, 1] > -3.2))
            gauss = EditorMesh2D.jacobian_ratios(mesh, sampling='gauss')[start:]
            corners = front[checks._corners(mesh, result.outline)]
            remote = mesh.nodes[mesh.elements[start:][centers[:, 1] > 2.], :2]
            following = np.roll(front, -1, axis=0)
            mid = (front + following) / 2
            notch = (mid[:, 0] > 0.) & (mid[:, 0] < 5.) & (mid[:, 1] < 0.) & (mid[:, 1] > -3.2)
            return (set(map(tuple, corners)), gauss[affected].min(),
                    np.linalg.norm((following - front)[notch], axis=1).min(),
                    mesh.element_count - start, remote)

        with patch.object(_mesher, 'partition_section_candidates', ordinary_only):
            old_front, old_quality, old_edge, budget, old_remote = build()
        front, quality, edge, _, remote = build()
        self.assertEqual(front, old_front)
        np.testing.assert_array_equal(remote, old_remote)
        self.assertGreaterEqual(quality, old_quality - 1e-8)
        if abs(quality - old_quality) <= 1e-8:
            self.assertGreaterEqual(edge, old_edge - 1e-8)
        mesh, source = _step(3.2)
        preview = plan_quad_sections(mesh, source, 5., expand_size=2.5)
        report = preview.diagnostics['local_section_selection']
        self.assertGreater(report['feasible_candidates'], 1)
        for label, ratio, length in [('ordinary', old_quality, old_edge), ('selected', quality, edge)]:
            self.assertAlmostEqual(report[label]['min_gauss_jacobian_ratio'], ratio)
            self.assertAlmostEqual(report[label]['shortest_optional_outer_edge'], length)
        # A candidate that exceeds the budget cannot discard the feasible ordinary layout.
        limited_front, limited_quality, _, count, _ = build(max_added_elements=budget)
        self.assertEqual(limited_front, old_front)
        self.assertLessEqual(count, budget)
        self.assertGreaterEqual(limited_quality + 1e-8, old_quality)

    def test_same_local_reservations_work_while_growing_into_a_hole(self):
        for slot in (False, True):
            with self.subTest(slot=slot):
                seed, _ = _slot(5.1, floor=[2.55]) if slot else _step(2.6)
                mesh, hole = _inside_frame(seed, attach_at_bottom=slot)
                result = self.run_layer(mesh, hole, h=5., expand_size=2.5)
                self.assertFalse(result.diagnostics['corner_repairs'])
                self.assertFalse(result.diagnostics['slot_repairs'])
                front = mesh.nodes[result.outline, :2]
                self.assertGreater(checks._area(front), 0.)
                if slot:
                    joint, = [s for s in result.diagnostics['section_details'] if s['kind'] == 'U_SLOT']
                    opening = mesh.nodes[joint['outer_ids'], :2]
                    np.testing.assert_allclose([opening[:, 0].min(), opening[:, 0].max()], [2.5, 2.6])
                    np.testing.assert_allclose(opening[:, 1], 2.5)
                else:
                    self.assertTrue(np.any(np.all(np.isclose(front, (2.5, -2.5)), axis=1)))
                    self.assertFalse(np.any(np.all(np.isclose(front, (2.5, -2.6)), axis=1)))

    def test_l_actual_reach_controls_compensation_across_size_ratios(self):
        # h stays 5: straddle x/h=0.5 and 1.2, and vary reach independently.
        for depth, advance in ((.5, 2.5), (2.45, 2.5), (2.5, 2.5), (2.6, 1.5),
                               (5.95, 2.5), (6., 2.5), (6.05, 2.5)):
            with self.subTest(depth=depth, advance=advance):
                mesh, source = _step(depth)
                plan = plan_quad_sections(mesh, source, 5., expand_size=advance)
                self.assertEqual(bool(plan.diagnostics['corner_repairs']), depth <= advance)
                self.assertEqual(len(plan.front), 4 if depth <= advance else 6)
        # This same unresolved 0.1-long residual needs a shared seam on either
        # side of the priority band (x/h = 2.6 and 0.26).
        for size in (1., 10.):
            with self.subTest(size=size):
                mesh, source = _step(2.6)
                plan = plan_quad_sections(mesh, source, size, expand_size=2.5)
                self.assertFalse(plan.diagnostics['corner_repairs'])
                self.assertEqual(len(plan.diagnostics['shared_short_edges']), 1)

    def test_fixed_guide_and_explicit_front_keep_their_edges(self):
        mesh, source = _step(2.6)
        guide = np.array([[2.8, 0.], [2.8, -2.5]])
        mesh_copy, copy_source = _step(2.6)
        generated = self.run_layer(mesh_copy, copy_source, h=5., expand_size=2.5, pattern_lines=[guide])
        points = mesh_copy.nodes[generated.outline, :2]
        target = checks._target_ids(mesh, points)
        supplied = np.roll(target, 5)
        result = self.run_layer(mesh, source, h=5., expand_size=2.5, outline_o=supplied,
                                fixed_outer_boundary=True, pattern_lines=[guide])
        self.assert_exact_interface(mesh, result, target)
        self.assert_pattern_covered(mesh, guide)

        # Remove the required guide endpoint from an otherwise feasible target.
        # Failed candidate retries must leave source, supplied IDs and target unchanged.
        mesh, source = _step(2.6)
        keep = ~np.all(np.isclose(points, guide[-1]), axis=1)
        self.assertEqual(np.count_nonzero(~keep), 1)
        invalid = checks._target_ids(mesh, points[keep])
        nodes, cells = mesh.nodes, mesh.elements
        old_nodes, old_cells, old_ids = nodes.copy(), cells.copy(), invalid.copy()
        with self.assertRaises(QuadLayerError):
            self.run_layer(mesh, source, h=5., expand_size=2.5, outline_o=invalid,
                           fixed_outer_boundary=True, pattern_lines=[guide])
        self.assertIs(mesh.nodes, nodes)
        self.assertIs(mesh.elements, cells)
        np.testing.assert_array_equal(mesh.nodes, old_nodes)
        np.testing.assert_array_equal(mesh.elements, old_cells)
        np.testing.assert_array_equal(invalid, old_ids)

    def test_asymmetric_slot_uses_joint_residual_and_shorter_lip(self):
        # Width 5.1 leaves 0.1 between mandatory front corners; unlike the L's
        # collinear residue that short edge is necessary to retain the opening.
        for width, swapped in ((4., False), (5., True), (5.1, False), (5.1, True), (8.5, False)):
            with self.subTest(width=width, swapped=swapped):
                mesh, outline = _slot(width, swap=swapped)
                matrix = np.array([[0., 1.], [-1., 0.]]) if swapped else np.eye(2)
                scale = 2. if swapped else 1.
                shift = [17., 21.] if swapped else [0., 0.]
                mesh.nodes[:, :2] = mesh.nodes[:, :2] @ matrix * scale + shift
                result = self.run_layer(mesh, outline, h=5. * scale, expand_size=2.5 * scale)
                repairs = result.diagnostics['slot_repairs']
                if width <= 5.:
                    self.assertEqual(len(repairs), 1)
                    mouth = (np.array(repairs[0]['mouth_points']) - shift) @ matrix.T / scale
                    np.testing.assert_allclose(mouth[:, 1], 4.)
                    np.testing.assert_allclose([mouth[:, 0].min(), mouth[:, 0].max()], [0., width])
                else:
                    self.assertFalse(repairs)
                    front = (mesh.nodes[result.outline, :2] - shift) @ matrix.T / scale
                    at_floor = front[np.isclose(front[:, 1], 2.5), 0]
                    self.assertGreaterEqual(len(at_floor), 2)
                    np.testing.assert_allclose([at_floor.min(), at_floor.max()], [2.5, width - 2.5])

    def test_infeasible_fixed_slot_reports_world_location_and_rolls_back(self):
        reference, source = _slot(5.1, floor=[2.55])
        layer = self.run_layer(reference, source, h=5., expand_size=2.5)
        points = reference.nodes[layer.outline, :2]
        # Drop a collinear outer point, leaving an odd total boundary count.
        keep = ~np.all(np.isclose(points, [-4.5, -2.]), axis=1)
        self.assertEqual(np.count_nonzero(~keep), 1)
        shift = [17., 21.]
        mesh, source = _slot(5.1, floor=[2.55])
        mesh.nodes[:, :2] += shift
        ids = checks._target_ids(mesh, points[keep] + shift)
        for api in (plan_quad_sections, _mesher.generate_layer_adaptive_mesh):
            nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
            with self.assertRaisesRegex(QuadLayerError, 'parity') as failed:
                api(mesh, source, 5., expand_size=2.5, outline_o=ids, fixed_outer_boundary=True)
            floor, = failed.exception.context['slot_floor_segments']
            np.testing.assert_allclose(floor, np.asarray([[0., 0.], [5.1, 0.]]) + shift)
            np.testing.assert_array_equal(mesh.nodes, nodes)
            np.testing.assert_array_equal(mesh.elements, cells)

    def test_joint_slot_keeps_internal_guide_as_shared_seam(self):
        mesh, source = _slot(5.1, floor=[2.55])
        guide = [[2.55, 0.], [2.55, 1.], [2.55, 2.5]]
        patterns = [guide[:2], guide[1:]]
        template = construction.plan_corner

        def unavailable_inner(kind, *args, **options):
            # Exercise the fallback after the ordinary pattern-specific templates
            # fail to assemble. Other sections and the cyclic solver are real.
            if kind.startswith('INNER'):
                return []
            return template(kind, *args, **options)

        with patch.object(construction, 'plan_corner', unavailable_inner):
            result = self.run_layer(mesh, source, h=5., expand_size=2.5, pattern_lines=patterns)
        pieces = [s for s in result.diagnostics['section_details'] if s['kind'] == 'U_SLOT']
        self.assertEqual(len(pieces), 2)
        self.assertEqual(pieces[0]['right_ids'], pieces[1]['left_ids'])
        shared = mesh.nodes[pieces[0]['right_ids'], :2]
        for point in guide:
            self.assertTrue(np.any(np.all(np.isclose(shared, point), axis=1)))
        for section in pieces:
            self.assertEqual(section['pattern_ids'], [0, 1])
        for line in patterns:
            self.assert_pattern_covered(mesh, line)

        fixed_mesh, source = _slot(5.1, floor=[2.55])
        target = checks._target_ids(fixed_mesh, mesh.nodes[result.outline, :2])
        with patch.object(construction, 'plan_corner', unavailable_inner):
            fixed_result = self.run_layer(fixed_mesh, source, h=5., expand_size=2.5,
                                          pattern_lines=patterns, outline_o=target, fixed_outer_boundary=True)
        self.assert_exact_interface(fixed_mesh, fixed_result, target)
        for line in patterns:
            self.assert_pattern_covered(fixed_mesh, line)

    def test_coarse_slot_fallback_stays_inside_floor_and_is_repeatable(self):
        def build(patterns):
            mesh, source = _slot(5.1, floor=[2.55])
            layer = self.run_layer(mesh, source, h=5., expand_size=2.5, pattern_lines=patterns)
            return mesh, layer.diagnostics['section_details']

        first, sections = build([])
        again, replay = build([])
        np.testing.assert_array_equal(first.nodes, again.nodes)
        np.testing.assert_array_equal(first.elements, again.elements)
        self.assertEqual(sections, replay)
        joint, = [row for row in sections if row['kind'] == 'U_SLOT']
        local = first.nodes[first.elements[joint['element_start']:joint['element_end']], :2]
        np.testing.assert_allclose(local.min(axis=(0, 1)), [0., 0.], atol=1e-9)
        np.testing.assert_allclose(local.max(axis=(0, 1)), [5.1, 2.5], atol=1e-9)
        outer = first.nodes[joint['outer_ids'], :2]
        np.testing.assert_allclose(np.sort(outer[:, 0]), [2.5, 2.6])
        np.testing.assert_allclose(outer[:, 1], 2.5)

        # With a common hard seam at the single interior station, two ordinary
        # corners can solve this same region. Compare the actual cells handled
        # by all common sections outside it, independent of generated node IDs.
        guide = [[2.55, 0.], [2.55, 2.5]]
        direct, ordinary = build([guide])
        self.assert_pattern_covered(direct, guide)
        self.assertFalse(any(row['kind'] == 'U_SLOT' for row in ordinary))

        def endpoints(mesh, rows):
            return [mesh.nodes[np.asarray(row[field])[[0, -1]], :2]
                    for row in rows if row['kind'] in ('LINE', 'OUTER')
                    for field in ('left_ids', 'right_ids')]

        # The ring may redistribute cells outside the slot. Geometric section
        # boundaries are fixed by the same source/front and corner reservations.
        np.testing.assert_allclose(endpoints(first, sections), endpoints(direct, ordinary),
                                   rtol=0., atol=1e-9)

    def test_slot_partition_decision_survives_all_cardinal_orientations(self):
        rotation = np.array([[0., 1.], [-1., 0.]])
        shift = np.array([83., -41.])
        scale = 1.25
        for mirrored in (False, True):
            transform = np.diag([-1., 1.]) if mirrored else np.eye(2)
            for turn in range(4):
                with self.subTest(mirrored=mirrored, turn=turn):
                    mesh, _ = _slot(5.1, floor=[2.55])
                    mesh.nodes[:, :2] = mesh.nodes[:, :2] @ transform * scale + shift
                    if mirrored:
                        mesh.elements = mesh.elements[:, ::-1].copy()
                    source = np.roll(EditorMesh2D.outlines(mesh)[0], turn + 3)
                    result = self.run_layer(mesh, source, h=5. * scale, expand_size=2.5 * scale)
                    self.assertTrue(result.diagnostics['joint_slot_fallback'])
                    xy = (mesh.nodes[result.outline, :2] - shift) @ transform.T / scale
                    np.testing.assert_allclose(np.sort(xy[np.isclose(xy[:, 1], 2.5), 0]), [2.5, 2.6])
                transform = transform @ rotation

    def test_two_open_coarse_slots_keep_both_openings(self):
        def samples(a, b):
            return np.linspace(a, b, round((b - a) / .5) + 1)

        left, middle, right = [samples(a, b) for a, b in ((-2., 0.), (5.1, 7.1), (12.2, 14.2))]
        floor = np.r_[left, 2.55, middle, 9.65, right]
        mesh, source = _blocks([(floor, samples(-2., 0.)), (left, samples(0., 4.)),
                                (middle, samples(0., 8.)), (right, samples(0., 4.))])
        layer = self.run_layer(mesh, source, h=5., expand_size=2.5)
        floors = [mesh.nodes[row['outer_ids'], :2] for row in layer.diagnostics['section_details']
                  if row['kind'] == 'U_SLOT']
        self.assertEqual(len(floors), 2)
        np.testing.assert_allclose(sorted((p[:, 0].min(), p[:, 0].max()) for p in floors),
                                   [(2.5, 2.6), (9.6, 9.7)])
        for p in floors:
            np.testing.assert_allclose(p[:, 1], 2.5)


if __name__ == '__main__':
    unittest.main()
