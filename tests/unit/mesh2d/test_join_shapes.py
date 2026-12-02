"""Independent contact shapes on pairs of sampled, parallel material boundaries."""
import unittest

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import generate_full_adaptive_mesh
from mesher.mesh2d.adapter._join_shapes import layout_order, lip_layouts, prefer_unconfined_seal
from mesher.mesh2d.adapter._merge_patch import Run, build_join
from mesher.mesh2d.adapter.layer._pattern_index import PatternIndex
from mesher.mesh2d.adapter.layer._types import QuadLayerError
from mesher.tolerance import GeometryTolerance


def sampled_pair(first, second, width, axis=1, scale=1., origin=(0., 0.)):
    def points(stations, fixed):
        values = np.empty((len(stations), 2))
        values[:, axis] = stations
        values[:, 1 - axis] = fixed
        return np.asarray(origin) + scale * values
    lips = [points(first, 0), points(second, width)]
    shift = np.zeros(2)
    shift[1-axis] = scale
    boundaries = []
    nodes, quads = [], []
    for k, lip in enumerate(lips):
        start, count = len(nodes), len(lip)
        nodes.extend(lip)
        nodes.extend(lip + (2*k-1)*shift)
        for i in range(count - 1):
            a = start + i
            q = [a, a+1, a+count+1, a+count]
            if (k == 1) == (axis == 1):
                q.reverse()
            quads.append(q)
        boundaries.append(Run(list(range(start, start+count)), lip, axis, 1 if k == 0 else -1))
    return Mesh2D(nodes, quads), boundaries


def layouts(runs, tol=1e-6, movement=None):
    axis = runs[0].axis
    lo = max(run.points[0, axis] for run in runs)
    hi = min(run.points[-1, axis] for run in runs)
    options = list(lip_layouts(*runs, lo, hi, (4, 7), tol, movement, None))
    return sorted(prefer_unconfined_seal(options), key=layout_order)


class ShapeTests(unittest.TestCase):
    def test_overlap_only_rectangle_and_corner_extension(self):
        _, runs = sampled_pair([0, 1, 2, 3, 4], [1, 2, 3], 1)
        best = layouts(runs)[0]
        self.assertEqual(best.shape, "rectangle")
        self.assertEqual(best.area, 2)
        _, runs = sampled_pair([0, 1, 2], [.3, 1.3, 2.3], .3)
        result = layouts(runs)
        self.assertTrue(result)
        self.assertEqual({layout.shape for layout in result}, {"corner_extension"})
        np.testing.assert_allclose(np.asarray(result[0].caps)[:, :, 1], [[0, 0], [2.3, 2.3]])

    def test_angle_boundary_and_distinct_frozen_lip_counts(self):
        for delta, has_oblique in [(np.tan(np.pi/6), True), (np.tan(np.pi/6)+.0001, False)]:
            mesh, runs = sampled_pair([0, 3, 6], [delta, 2+delta, 4+delta, 6+delta], 1)
            result = layouts(runs)
            self.assertEqual(any(q.shape == 'oblique' for q in result), has_oblique)
            if has_oblique:
                layout = result[0]
                self.assertAlmostEqual(max(layout.cap_angles), 30)
                _, _, info = build_join(mesh, layout, PatternIndex.of([]), None, 1., GeometryTolerance(1e-6), 20)
                self.assertLessEqual(info['max_aspect_ratio'], 10)
                self.assertGreater(info['min_scaled_jacobian'], 0)

    def test_angle_cutoff_uses_the_actual_weld(self):
        shift = np.tan(np.radians(29.998))
        mesh, runs = sampled_pair([0, 2, 4], np.array([0, 2, 4])+shift, 1.)
        layout = layouts(runs)[0]
        self.assertLess(max(layout.cap_angles), 30.)
        # A near-axis canonical support is close to, but not exactly at, the
        # original fixed input positions. Only one cap crosses the cutoff.
        corner = layout.right_ids[0]
        mesh.nodes[corner, 0] -= .0005
        with self.assertRaises(QuadLayerError) as caught:
            build_join(mesh, layout, PatternIndex.of([]), None, 1., GeometryTolerance(.001), 20)
        self.assertEqual(caught.exception.code, 'cap_angle_exceeded')
        mesh.nodes[corner, 0] += .001
        joined, _, event = build_join(mesh, layout, PatternIndex.of([]), None, 1., GeometryTolerance(.001), 20)
        self.assertAlmostEqual(event['cap_angles'][0], np.degrees(np.arctan2(shift, 1.0005)))
        np.testing.assert_array_equal(event['caps'][0][1], mesh.nodes[corner, :2])
        patch = joined.nodes[joined.elements[event['element_start']:event['element_end']], :2]
        d1, d2 = patch[:, 2] - patch[:, 0], patch[:, 3] - patch[:, 1]
        area = .5 * np.sum(d1[:, 0]*d2[:, 1] - d1[:, 1]*d2[:, 0])
        self.assertAlmostEqual(event['repair_area'], area)
        self.assertNotAlmostEqual(event['repair_area'], layout.area)

    def test_blended_band_and_weld_are_invariant(self):
        for axis in (0, 1):
            for scale, origin in ((1., (0, 0)), (5., (120, -60))):
                mesh, runs = sampled_pair([0, 1, 2, 3], [.3, 1.3, 2.3, 3.3], 2, axis, scale, origin)
                layout = layouts(runs, 1e-6 * scale)[0]
                self.assertEqual(layout.shape, 'oblique')
                joined, free, info = build_join(mesh, layout, PatternIndex.of([]), None, scale,
                                                GeometryTolerance(1e-6 * scale), 20)
                self.assertAlmostEqual(max(layout.cap_angles), np.degrees(np.arctan(.15)))
                self.assertAlmostEqual(info['repair_area'] / scale**2, 6)
                np.testing.assert_array_equal(joined.elements[:mesh.element_count], mesh.elements)
                self.assertGreater(info['min_scaled_jacobian'], .98)
                self.assertLess(info['max_aspect_ratio'], 1.02)
                for a, b in free:
                    vector = np.abs(joined.nodes[a, :2] - joined.nodes[b, :2])
                    self.assertAlmostEqual(vector[axis] / vector[1-axis], .15)

    def test_tangential_movement_and_narrow_band_preference(self):
        class Movement:
            def interval(self, run, i):
                pitch = min(np.diff(run.points[i-1:i+2, run.axis]))
                p = run.points[i, run.axis]
                return p-.1*pitch, p+.1*pitch

            quality_interval = interval

        for offset, shape in [(.1, 'slid_rectangle'), (.1001, 'oblique')]:
            _, runs = sampled_pair([0, 1, 2, 3, 4], [1+offset, 2, 3], 1)
            best = layouts(runs, movement=Movement())[0]
            self.assertEqual(best.shape, shape)
            self.assertLessEqual(best.total_displacement, .100000001)
        _, runs = sampled_pair([0, .2, 1.2, 2.2], [.2, 1.2, 2.2], 1)
        result = layouts(runs)
        self.assertTrue(any(q.shape == 'rectangle' and q.narrow_band for q in result))
        self.assertEqual(result[0].shape, 'oblique')
        self.assertFalse(result[0].narrow_band)

    def test_finite_guide_in_a_narrow_gap_retains_welds_at_both_scales(self):
        from mesher.mesh2d.adapter._quality import quad_shape
        from mesher.mesh2d.adapter.layer._patterns import AxisPattern, covered_intervals
        from mesher.mesh2d.adapter.layer._geometry import intervals_cover

        for axis, scale in ((1, 1.), (0, 4.)):
            for guide in ([[.05, 4.], [.15, 4.]], [[.1, 3.], [.1, 5.]]):
                origin = np.array([105., -60.])
                mesh, runs = sampled_pair(np.arange(9.), np.arange(9.), .2, axis, scale, origin)
                line = np.asarray(guide)
                line = (line if axis == 1 else line[:, ::-1]) * scale + origin
                layout = layouts(runs)[0]
                tol = scale * 1e-6
                joined, _, event = build_join(mesh, layout, PatternIndex.of([line]), None, scale,
                                              GeometryTolerance(tol), 20)
                cells = joined.nodes[joined.elements[event['element_start']:event['element_end']], :2]
                aspect, jac = quad_shape(cells, min_edge=tol)
                self.assertLessEqual(aspect.max(), 10*(1+1e-12))
                self.assertGreater(jac.min(), 0)
                edges = np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2, 2)
                pattern = AxisPattern.from_points(line)
                self.assertTrue(intervals_cover([(pattern.lo, pattern.hi)], covered_intervals(pattern, edges, tol), tol))
                for tip in line:
                    self.assertEqual(np.sum(np.all(joined.nodes[:, :2] == tip, axis=1)), 1)
                diagonals = cells[:, 2] - cells[:, 0], cells[:, 3] - cells[:, 1]
                a, b = diagonals
                area = .5 * np.sum(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])
                self.assertAlmostEqual(area, .2*8*scale**2)

    def test_oblique_caps_preserve_crossing_guide_edges(self):
        from mesher.mesh2d.adapter.layer._patterns import AxisPattern, covered_intervals
        from mesher.mesh2d.adapter.layer._geometry import intervals_cover

        mesh, runs = sampled_pair([0, 1, 2, 3], [.3, 1.3, 2.3, 3.3], 2.)
        guides = np.array([[[.5, 1.5], [1.5, 1.5]], [[1., 1.2], [1., 2.3]]])
        layout = layouts(runs)[0]
        joined, _, event = build_join(mesh, layout, PatternIndex.of(guides), None, 1., GeometryTolerance(1e-6), 20)
        cells = joined.nodes[joined.elements[event['element_start']:event['element_end']], :2]
        edges = np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2, 2)
        for line in guides:
            pattern = AxisPattern.from_points(line)
            self.assertTrue(intervals_cover([(pattern.lo, pattern.hi)], covered_intervals(pattern, edges, 1e-6), 1e-6))
        for point in [*guides.reshape(-1, 2), (1., 1.5)]:
            self.assertTrue(np.any(np.all(joined.nodes[:, :2] == point, axis=1)))

    def test_multiple_guide_windows_remain_independent(self):
        from mesher.mesh2d.adapter._join_guide_rows import finite_guide_strip

        mesh, runs = sampled_pair(np.arange(11.), np.arange(11.), .2)
        layout = layouts(runs)[0]
        a = np.array([[.05, 2.], [.15, 2.]])
        b = np.array([[.1, 5.], [.1, 7.]])
        joined, _, event = build_join(mesh, layout, PatternIndex.of([a, b]), None, 1.,
                                      GeometryTolerance(1e-6), 20)
        self.assertLessEqual(event['max_aspect_ratio'], 10*(1+1e-12))
        for tip in np.vstack((a, b)):
            self.assertTrue(np.any(np.all(joined.nodes[:, :2] == tip, axis=1)))

        # Crossing guides need a common constrained partition, including
        # their intersection. Neither overlapping window may be discarded.
        crossing = np.array([[.05, 6.], [.15, 6.]])
        self.assertIsNone(finite_guide_strip(layout, [b, crossing], 1, 1e-6, 20, 1000))

    def test_forced_thin_rectangle_retains_its_best_valid_fill(self):
        for width in (.1, .099):
            mesh, runs = sampled_pair([0, 1, 2], [0, 1, 2], width)
            _, _, info = build_join(mesh, layouts(runs)[0], PatternIndex.of([]), None, 1.,
                                    GeometryTolerance(1e-6), 20)
            self.assertAlmostEqual(info['max_aspect_ratio'], 1. / width)
            self.assertAlmostEqual(info['min_scaled_jacobian'], 1.)

    def test_lower_distortion_fill_wins_when_both_exceed_ten(self):
        mesh, runs = sampled_pair([0, .04, 1, 2], [0, .03, 1, 2], 1.)
        _, _, info = build_join(mesh, layouts(runs)[0], PatternIndex.of([]), None, 1.,
                                GeometryTolerance(1e-6), 20)
        # The ordinary fill has a worst edge ratio of 22.24. The strip
        # fill uses the same fixed nodes and cuts it to 11.112.
        self.assertLessEqual(info['max_aspect_ratio'], 11.112)
        self.assertGreater(info['min_scaled_jacobian'], 0.)


class FullJoinShapeTests(unittest.TestCase):
    frame = np.array([(-6., -6.), (8., -6.), (8., 11.), (-6., 11.)])

    def test_first_contact_shapes_and_actual_next_band(self):
        fixtures = [
            ('rectangle', [0, 1, 2, 3, 4], [1, 2, 3], 1., 1.),
            ('slid_rectangle', [0, 1, 2, 3, 4], [1.04, 2, 3], .9, .85),
            ('oblique', [0, 1, 2, 3], [.3, 1.3, 2.3, 3.3], 2., 1.3),
            ('corner_extension', [0, 1, 2], [.3, 1.3, 2.3], .3, 1.),
            ('corner_extension', [0, 1, 2], [3, 4, 5], .6, 1.),
        ]
        for shape, a, b, gap, h in fixtures:
            with self.subTest(shape=shape, gap=gap):
                mesh, _ = sampled_pair(a, b, gap)
                before, elements = mesh.nodes.copy(), mesh.elements.copy()
                result = generate_full_adaptive_mesh(mesh, [2 * h, 2 * h], outer_outline=self.frame,
                         tolerance=1e-6, fixed_node_ids=None if shape == 'slid_rectangle' else range(len(before)))
                event, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
                self.assertEqual((event['layer_index'], event['shape']), (0, shape))
                self.assertGreater(event['repair_area'], 0)
                self.assertLessEqual(event['max_aspect_ratio'], 10)
                np.testing.assert_array_equal(mesh.elements[:len(elements)], elements)
                if shape == 'slid_rectangle':
                    delta = np.linalg.norm(mesh.nodes[:len(before)]-before, axis=1)
                    self.assertAlmostEqual(delta.max(), .04)
                    self.assertEqual(set(np.flatnonzero(delta)), set(result.diagnostics['join_node_travel']))
                else:
                    np.testing.assert_array_equal(mesh.nodes[:len(before)], before)
                cells = mesh.nodes[mesh.elements, :2]
                turns = np.roll(cells, -1, axis=1) - cells
                cross = turns[:, :, 0]*np.roll(turns[:, :, 1], -1, axis=1) - turns[:, :, 1]*np.roll(turns[:, :, 0], -1, axis=1)
                self.assertTrue(np.all(cross > 0))
                area = .5*np.sum(cells[:, :, 0]*np.roll(cells[:, :, 1], -1, axis=1)
                                 - cells[:, :, 1]*np.roll(cells[:, :, 0], -1, axis=1))
                self.assertAlmostEqual(area, np.prod(np.ptp(self.frame, axis=0)))

    def test_a_wall_or_common_guide_absorbs_the_short_step_on_the_actual_next_interface(self):
        from mesher.mesh2d.adapter.layer._patterns import AxisPattern, covered_intervals
        from mesher.mesh2d.adapter.layer._geometry import intervals_cover

        for boundary_y, guides, shape, station in (
                (-4., [], 'oblique', None), (-.5, [], 'rectangle', -.5),
                (-4., [[[-2., -.6], [3., -.6]]], 'rectangle', -.6)):
            mesh, _ = sampled_pair([0, .2, 1.2, 2.2], [.2, 1.2, 2.2], 1)
            original_count = mesh.element_count
            wall = [(-4., boundary_y), (6., boundary_y), (6., 8.), (-4., 8.)]
            result = generate_full_adaptive_mesh(mesh, [2., 2.], tolerance=1e-6, outer_outline=wall,
                                                 pattern_lines=guides, fixed_node_ids=range(mesh.node_count))
            event, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
            self.assertEqual(event['shape'], shape)
            if station is None:
                continue
            comparison, = event['band_projection']
            self.assertAlmostEqual(comparison['source_separation'], .2)
            self.assertAlmostEqual(comparison['cap_front'], station)
            self.assertAlmostEqual(comparison['corner_front'], station)
            self.assertAlmostEqual(comparison['front_separation'], 0.)
            self.assertFalse(event['narrow_band'])
            # Both physical positions reach the same wall or guide in the
            # actual output, including the interval straddling the old lip.
            first_layer_end = original_count + sum(r['added_elements'] for r in result.diagnostics['layers'][0])
            cells = mesh.nodes[mesh.elements[original_count:first_layer_end], :2]
            edges = np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2, 2)
            support = AxisPattern(0, station, -.5, .5)
            self.assertTrue(intervals_cover([(-.5,.5)], covered_intervals(support, edges, 1e-6), 1e-6))

    def test_three_sloping_contacts_recheck_actual_material_after_first_join(self):
        from mesher.mesh2d.editor import EditorMesh2D
        from mesher.mesh2d.generators import generate_rectilinear_mesh

        frame = [(-4., -4.), (16., -4.), (16., 9.), (-4., 9.)]
        blocked = [(-4., -4.), (16., -4.), (16., 9.), (7.3, 9.), (7.3, -2.5),
                   (6.7, -2.5), (6.7, 9.), (-4., 9.)]
        for last, wall, reverse, expected in ((8., frame, False, [0, 0]), (8., frame, True, [0, 0]),
                                             (10., frame, False, [0, 1]), (8., blocked, False, [0])):
            seeds = [generate_rectilinear_mesh(1, [x, x+2], [y, y+3])
                     for x, y in zip((0., 4., last), (0., .3, .6))]
            if reverse:
                seeds.reverse()
            mesh = EditorMesh2D.merge(EditorMesh2D.merge(*seeds[:2]), seeds[2])
            result = generate_full_adaptive_mesh(mesh, [2.6, 2.], outer_outline=wall,
                                                 fixed_node_ids=range(mesh.node_count))
            events = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
            self.assertEqual([e['layer_index'] for e in events], expected)
            self.assertEqual([e['shape'] for e in events], ['oblique'] * len(expected))
            if last == 8:
                np.testing.assert_allclose([e['repair_area'] for e in events], [6.]*len(events))
            if len(events) == 2:
                self.assertEqual(events[-1]['boundary_indices'], [0, 1, 2])

    def test_partial_and_complete_occlusion_at_same_gap(self):
        for wall_tip, expected_extent in ((2.5, 2.), (1.5, 1.), (-3., None)):
            mesh, _ = sampled_pair([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], 1.)
            wall = [(-5, -5), (7, -5), (7, 10), (.65, 10), (.65, wall_tip),
                    (.35, wall_tip), (.35, 10), (-5, 10)]
            result = generate_full_adaptive_mesh(mesh, [.6, .6], outer_outline=wall, tolerance=1e-6,
                                                 fixed_node_ids=range(mesh.node_count))
            patches = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
            if expected_extent is None:
                self.assertEqual(patches, [])
            else:
                patch, = patches
                upper = np.asarray(patch['caps'])[1, :, 1]
                self.assertTrue(np.all(upper < wall_tip - 1e-6))
                if wall_tip == 2.5:
                    self.assertEqual(patch['shape'], 'rectangle')
                    np.testing.assert_allclose(upper, expected_extent)
                else:
                    # The two resampled lips have different stations below
                    # the wall tip. The last usable cap can be oblique.
                    self.assertIn(patch['shape'], ('rectangle', 'slid_rectangle', 'oblique'))
                    self.assertTrue(np.all(np.abs(upper - expected_extent) <= .3))

    def test_independent_joins_include_the_best_valid_thin_fill(self):
        from mesher.mesh2d.editor import EditorMesh2D

        good, _ = sampled_pair([0, 1, 2, 3, 4], [1.04, 2, 3], .9)
        thin, _ = sampled_pair([0, 1, 2], [0, 1, 2], .05, origin=(13., 0.))
        mesh = EditorMesh2D.merge(good, thin)
        result = generate_full_adaptive_mesh(mesh, [.85, .85], outer_outline=[(-5,-5), (19,-5), (19,10), (-5,10)],
                                             tolerance=1e-6)
        joins = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
        self.assertEqual(len(joins), 2)
        self.assertAlmostEqual(max(e['max_aspect_ratio'] for e in joins), 20.)

    def test_rotated_reflected_reindexed_and_scaled_oblique_contact(self):
        for scale, flip, swap in ((1., False, False), (3., True, False), (.5, True, True)):
            mesh, _ = sampled_pair([0, 1, 2, 3], [.3, 1.3, 2.3, 3.3], 2.)
            def transform(points):
                points = points.copy() * scale
                if flip:
                    points[:, 0] *= -1
                return (points[:, ::-1] if swap else points) + [101., -90.]
            cells = mesh.elements.copy()
            if flip != swap:
                cells = cells[:, ::-1]
            xy = transform(mesh.nodes[:, :2])
            mesh = Mesh2D(xy[::-1], (len(xy)-1 - cells)[::-1])
            result = generate_full_adaptive_mesh(mesh, np.array([2.6, 2.6])*scale,
                        outer_outline=transform(self.frame), tolerance=1e-6*scale, fixed_node_ids=range(len(xy)))
            patch, = [e for e in result.diagnostics['contact_events'] if e['kind'] == 'region_merge']
            self.assertEqual(patch['shape'], 'oblique')
            self.assertAlmostEqual(patch['repair_area']/scale**2, 6.)
            self.assertAlmostEqual(max(patch['cap_angles']), np.degrees(np.arctan(.15)))


if __name__ == '__main__':
    unittest.main()
