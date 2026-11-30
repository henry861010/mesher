"""Global interfaces when growing focus regions meet each other or the domain."""

from itertools import product
import unittest

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, generate_full_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.quality import MeshQualityChecker
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle, _ring, _segments


class FullMinExpandRatioTests(unittest.TestCase):
    def assert_complete(self, result, outer, old_nodes, old_cells):
        mesh = result.mesh
        np.testing.assert_array_equal(mesh.nodes[:len(old_nodes)], old_nodes)
        np.testing.assert_array_equal(mesh.elements[:len(old_cells)], old_cells)
        self.assertTrue(np.all(mesh.element_types == 4))
        self.assertGreater(MeshQualityChecker(mesh).calculate_scaled_jacobian().values.min(), 0.)
        cells = mesh.nodes[mesh.elements, :2]
        local = cells - cells[:, :1]
        after = np.roll(local, -1, axis=1)
        twice_area = np.sum(local[..., 0] * after[..., 1] - local[..., 1] * after[..., 0])
        self.assertAlmostEqual(twice_area / 2, np.prod(np.ptp(outer, axis=0)), places=7)
        edges = np.stack((mesh.elements, np.roll(mesh.elements, -1, axis=1)), axis=-1)
        keys, counts = np.unique(np.sort(edges.reshape(-1, 2), axis=1), axis=0, return_counts=True)
        self.assertLessEqual(counts.max(), 2)
        self.assertEqual(set(map(tuple, keys[counts == 1])), _segments(result.outer_outline))
        exterior, = EditorMesh2D.outlines(mesh)
        self.assertEqual(_segments(exterior), _segments(result.outer_outline))
        return keys, counts

    def assert_axis_coverage(self, points, axis, support, low, high):
        on = np.all(np.isclose(points[:, :, 1-axis], support, rtol=0, atol=1e-8), axis=1)
        segments = np.sort(points[on, :, axis], axis=1)
        covered = low
        for left, right in sorted(map(tuple, segments)):
            if left <= covered + 1e-8:
                covered = max(covered, right)
        self.assertGreaterEqual(covered, high - 1e-8)

    def test_restarted_search_snaps_before_a_thin_exterior_strip(self):
        outer = _rectangle(-3., -3., 7., 7.)
        patterns = [[(-3., y), (7., y)] for y in (3.125, 3.625)]
        for ratio, sizes in product((1., 1.5, 2., 4.), ([1.], [1., 1.])):
            with self.subTest(ratio=ratio, sizes=sizes):
                mesh = _cell_mesh(_block(width=8, height=6), spacing=.5)
                nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
                result = generate_full_adaptive_mesh(mesh, sizes, outer_outline=outer, pattern_lines=patterns,
                                                     expand_ratio=ratio, min_expand_ratio=.5)
                keys, counts = self.assert_complete(result, outer, nodes, cells)
                for y in (3.125, 3.625):
                    self.assert_axis_coverage(mesh.nodes[keys[counts == 2], :2], 0, y, -3., 7.)
                tops = [mesh.nodes[layer[0], 1].max() for layer in result.layer_outlines]
                np.testing.assert_allclose(tops, [3.625, 4.125][:len(sizes)])
                diagnostics = result.diagnostics["layers"][0][0]
                top = diagnostics["snapped_patterns"].index(1)
                band = diagnostics["narrow_bands"][top]
                np.testing.assert_allclose(band["guide_offsets"], [.125])
                self.assertAlmostEqual(band["available_width"], .5)
                self.assertFalse(band["limited_by_target"])
                new_cells = np.arange(len(cells), mesh.element_count)
                aspect = MeshQualityChecker(mesh).calculate_aspect_ratio(new_cells).values
                self.assertLessEqual(aspect.max(), 8. + 1e-10)

    def test_wall_clips_the_baseline_after_a_skipped_guide(self):
        mesh = _cell_mesh(_block(width=8, height=6), spacing=.5)
        nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
        outer = _rectangle(-3., -3., 7., 3.623)
        result = generate_full_adaptive_mesh(mesh, [1., 1.], outer_outline=outer, min_expand_ratio=.5,
                                             pattern_lines=[[(-3., 3.125), (7., 3.125)]])
        keys, counts = self.assert_complete(result, outer, nodes, cells)
        self.assert_axis_coverage(mesh.nodes[keys[counts == 2], :2], 0, 3.125, -3., 7.)
        widths = result.diagnostics["layers"][0][0]["edge_widths"]
        top, = [side for side in widths if all(y == 3. for x, y in side["source_segment"])]
        self.assertAlmostEqual(top["requested_width"], .625)
        for span in top["widths"]:
            self.assertAlmostEqual(span["actual_width"], .623)
            self.assertAlmostEqual(span["available_width"], .498)

    def test_only_free_chains_continue_after_two_facing_regions_meet(self):
        # The two parallel source faces at x=4 and x=10 have six units between them.
        mesh = _cell_mesh(_block() | _block(x0=10), spacing=1.)
        outer = _rectangle(-20, -20, 34, 24)
        old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_full_adaptive_mesh(mesh, [10., 10.], outer_outline=outer, min_expand_ratio=.5)
        keys, counts = self.assert_complete(result, outer, old_nodes, old_cells)
        points = mesh.nodes[keys, :2]
        on_midline = np.all(np.isclose(points[:, :, 0], 7., rtol=0, atol=1e-8), axis=1)
        covered = 0.
        for ends, count in zip(points[on_midline], counts[on_midline]):
            lo, hi = sorted(ends[:, 1])
            length = max(0., min(hi, 4.) - max(lo, 0.))
            if length > 0:
                self.assertEqual(count, 2)
                covered += length
        self.assertAlmostEqual(covered, 4.)
        self.assertEqual(len(result.front_chains), 2)
        free_tops = []
        for layer, outlines in zip(result.front_chains, result.layer_outlines):
            self.assertEqual(len(layer), 2)
            top = -np.inf
            for chains, outline in zip(layer, outlines):
                self.assertEqual(outline, [])
                self.assertTrue(chains)
                for chain in chains:
                    self.assertFalse(chain.closed)
                    pts = mesh.nodes[chain.nodes, :2]
                    top = max(top, pts[:, 1].max())
                    self.assertGreaterEqual(len(pts), 2)
                    # A sealed stretch cannot seed another layer.
                    on_seam = np.isclose(pts[:, 0], 7., atol=1e-8, rtol=0)
                    self.assertFalse(np.any(on_seam & (pts[:, 1] > 0) & (pts[:, 1] < 4)))
            free_tops.append(top)
        self.assertGreater(free_tops[1], free_tops[0])

    def test_pattern_inside_opposite_seed_does_not_move_the_shared_seam(self):
        outer = _rectangle(-30., -30., 44., 34.)
        for floor, search, bottom in product((None, .5), (1., 1.5), (None, 1., 0.)):
            with self.subTest(floor=floor, search=search, bottom=bottom):
                patterns = [] if bottom is None else [[(11., bottom), (11., 3.)]]
                mesh = _cell_mesh(_block() | _block(x0=10), spacing=1.)
                nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
                result = generate_full_adaptive_mesh(mesh, [20.], outer_outline=outer, expand_ratio=search,
                                                     pattern_lines=patterns, min_expand_ratio=floor)
                keys, counts = self.assert_complete(result, outer, nodes, cells)
                edges = mesh.nodes[keys, :2]
                # The first-layer repair inherits the frozen edge pitch. The
                # hidden guide must not change the geometry of any gap cell.
                self.assert_axis_coverage(edges[counts == 2], 1, 7., 0., 4.)
                event, = result.diagnostics["contact_events"]
                self.assertEqual(event["repair_size"], 1.)
                patch = mesh.nodes[mesh.elements[event["element_start"]:event["element_end"]], :2]
                expected = {(x,y) for x in range(4,11) for y in range(5)}
                self.assertEqual(set(map(tuple,patch.reshape(-1,2))), expected)

    def test_far_seed_guides_preserve_feasible_rows_and_reject_forced_thin_cells(self):
        outer = _rectangle(-10., -10., 34., 24.)
        for gap, length in product((1., .02), (None, 2., 3.)):
            with self.subTest(gap=gap, length=length):
                x = 4. + gap
                left = _cell_mesh(_block(), spacing=1.)
                right = _cell_mesh(_block(), spacing=1.)
                right.nodes[:, 0] += x
                mesh = EditorMesh2D.merge(left, right)
                nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
                patterns = [] if length is None else [[(x + 1., 1.), (x + 1. + length, 1.)]]
                if gap == .02:
                    with self.assertRaises(QuadLayerError) as error:
                        generate_full_adaptive_mesh(mesh, [4.], outer_outline=outer, pattern_lines=patterns,
                                                    expand_ratio=1.5, min_expand_ratio=.5, tolerance=.001)
                    self.assertEqual(error.exception.code, "unmeshable_contact")
                    reasons = [r for attempt in error.exception.context["candidates"]
                               for r in attempt.get("context", {}).get("reasons", []) if isinstance(r, dict)]
                    self.assertTrue(any(r.get("max_aspect_ratio", 0.) > 10 for r in reasons))
                    np.testing.assert_array_equal(mesh.nodes, nodes)
                    np.testing.assert_array_equal(mesh.elements, cells)
                    continue
                result = generate_full_adaptive_mesh(mesh, [4.], outer_outline=outer, pattern_lines=patterns,
                                                     expand_ratio=1.5, min_expand_ratio=.5, tolerance=.001)
                self.assert_complete(result, outer, nodes, cells)
                quads = mesh.nodes[mesh.elements, :2]
                cx, cy = quads.mean(axis=1).T
                channel = np.flatnonzero((cx > 4.) & (cx < x) & (cy > 0.) & (cy < 4.))
                channel = channel[np.argsort(cy[channel])]
                self.assertEqual(len(channel), 4)
                for y, quad in enumerate(quads[channel]):
                    self.assertEqual(set(map(tuple, quad)), {(4., y), (x, y), (x, y + 1), (4., y + 1)})
                aspect = MeshQualityChecker(mesh).calculate_aspect_ratio(channel).values
                self.assertAlmostEqual(aspect.max(), 1. / gap)
                for owner in result.diagnostics["layers"][0]:
                    bridge, = owner["contact_bridges"]
                    self.assertEqual(bridge["added_elements"], 4)

    def test_pattern_through_seed_retains_both_exposed_ends(self):
        mesh = _cell_mesh(_block() | _block(x0=10), spacing=1.)
        nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
        outer = _rectangle(-30., -30., 44., 34.)
        result = generate_full_adaptive_mesh(mesh, [20.], outer_outline=outer, min_expand_ratio=.5,
                                             pattern_lines=[[(11., 5.5), (11., -1.5)]])
        keys, counts = self.assert_complete(result, outer, nodes, cells)
        self.assert_axis_coverage(mesh.nodes[keys[counts == 2], :2], 1, 11., -1.5, 5.5)
        for y in (-1.5, 0., 4., 5.5):
            self.assertTrue(np.any(np.all(mesh.nodes[:, :2] == (11., y), axis=1)))

    def test_pattern_cutting_seed_still_fails_atomically(self):
        mesh = _cell_mesh(_block() | _block(x0=10), spacing=1.)
        nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
        with self.assertRaises(QuadLayerError) as caught:
            generate_full_adaptive_mesh(mesh, [20.], outer_outline=_rectangle(-30., -30., 44., 34.),
                                        pattern_lines=[[(11., 0.), (11., 3.)], [(11.2, 1.5), (12.5, 1.5)]])
        self.assertEqual(caught.exception.code, "fixed_boundary_conflict")
        self.assertEqual(caught.exception.context["pattern_index"], 1)
        np.testing.assert_array_equal(mesh.nodes, nodes)
        np.testing.assert_array_equal(mesh.elements, cells)

    def test_hidden_guide_cannot_trigger_contact_between_separate_fronts(self):
        outer = _rectangle(-10., -10., 24., 14.)
        for floor in (None, .5):
            fronts = []
            for patterns in ([], [[(11., 1.), (11., 3.)]]):
                mesh = _cell_mesh(_block() | _block(x0=10), spacing=1.)
                result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=outer, expand_ratio=4.,
                                                     pattern_lines=patterns, min_expand_ratio=floor)
                self.assertTrue(all(result.layer_outlines[0]))
                fronts.append([set(map(tuple, mesh.nodes[outline, :2])) for outline in result.layer_outlines[0]])
            self.assertEqual(*fronts)

    def test_partially_occluded_pattern_influences_only_the_visible_interval(self):
        mesh = _cell_mesh(_block() | _block(x0=10, height=2), spacing=1.)
        nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
        outer = _rectangle(-30., -30., 44., 34.)
        result = generate_full_adaptive_mesh(mesh, [20.], outer_outline=outer,
                                             pattern_lines=[[(11., 0.), (11., 4.)]], min_expand_ratio=.5)
        edges, counts = self.assert_complete(result, outer, nodes, cells)
        self.assert_axis_coverage(mesh.nodes[edges[counts == 2], :2], 1, 7., 0., 2.)
        self.assert_axis_coverage(mesh.nodes[edges, :2], 1, 11., 0., 4.)
        event, = [e for e in result.diagnostics["contact_events"] if e["kind"] == "region_merge"]
        patch = mesh.nodes[mesh.elements[event["element_start"]:event["element_end"]], :2]
        # Only the opposing interval is repaired; the exposed end of the
        # physical guide is imprinted by the subsequent layer.
        np.testing.assert_allclose(patch.min(axis=(0,1)), [4.,0.])
        np.testing.assert_allclose(patch.max(axis=(0,1)), [10.,2.])

    def test_sealed_neck_retains_the_pocket_as_a_separate_growing_chain(self):
        cells = {(x, y) for x in range(8) for y in range(7)
                 if not (2 <= x < 6 and 1 <= y < 6 or x >= 6 and y == 3)}
        mesh = _cell_mesh(cells, spacing=1.)
        nodes, elements = mesh.nodes.copy(), mesh.elements.copy()
        outer = _rectangle(-4., -4., 12., 11.)
        result = generate_full_adaptive_mesh(mesh, [1., 1.], outer_outline=outer)
        self.assert_complete(result, outer, nodes, elements)
        for index, layer in enumerate(result.front_chains):
            self.assertEqual(len(layer[0]), 2)
            self.assertTrue(all(chain.closed for chain in layer[0]))
            boxes = [np.ptp(mesh.nodes[c.nodes, :2], axis=0) for c in layer[0]]
            np.testing.assert_allclose(min(boxes, key=np.prod), [3.-index, 4.-index])

    def test_nearby_artificial_cuts_do_not_refine_the_entire_contact_domain(self):
        counts = []
        for x in (10., 9.998):
            a = _cell_mesh(_block(), spacing=1.)
            b = _cell_mesh(_block(), spacing=1.)
            b.nodes[:, :2] += [x, .6981]
            mesh = EditorMesh2D.merge(a, b)
            result = generate_full_adaptive_mesh(mesh, [6., 4.], outer_outline=_rectangle(-12., -14., 25., 14.),
                                                 min_expand_ratio=.5)
            points = mesh.nodes[mesh.elements, :2]
            shortest = np.linalg.norm(np.roll(points, -1, axis=1) - points, axis=2).min()
            self.assertGreater(shortest, result.tolerance.absolute)
            counts.append(result.diagnostics["added_elements"])
        self.assertLess(counts[1], 2 * counts[0])

    def test_equal_corner_arrivals_weld_on_mirror_plane(self):
        mesh = _cell_mesh(_block() | _block(x0=10), spacing=1.)
        result = generate_full_adaptive_mesh(mesh, [12.], outer_outline=_rectangle(-20., -20., 34., 24.),
                                             min_expand_ratio=.5)
        for chains in result.front_chains[0]:
            chain, = chains
            self.assertFalse(chain.closed)
            ends = mesh.nodes[np.asarray(chain.nodes)[[0, -1]], :2]
            np.testing.assert_allclose(ends[:, 0], 7.)
            np.testing.assert_allclose(sorted(ends[:, 1]), [-6., 10.])

    def test_close_fillets_on_opposing_sides_share_remaining_clearance(self):
        mesh = _cell_mesh(_block() | _block(x0=10), spacing=1.)
        outer = _rectangle(-20., -20., 34., 24.)
        nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
        guides = [[(x, 0.), (x, 4.)] for x in (4.5, 5.5, 8.5, 9.5)]
        result = generate_full_adaptive_mesh(mesh, [10.], outer_outline=outer,
                                             min_expand_ratio=.5, pattern_lines=guides)
        edges, counts = self.assert_complete(result, outer, nodes, cells)
        xy = mesh.nodes[edges, :2]
        for x in (4.5, 5.5, 8.5, 9.5):
            on = np.all(np.isclose(xy[:, :, 0], x, rtol=0, atol=1e-8), axis=1)
            spans = np.sort(xy[on, :, 1], axis=1)
            lengths = np.minimum(4., spans[:, 1]) - np.maximum(0., spans[:, 0])
            self.assertAlmostEqual(lengths[lengths > 0].sum(), 4.)
            self.assertTrue(np.all(counts[on][lengths > 0] == 2))
        event, = result.diagnostics["contact_events"]
        self.assertEqual(event["boundary_indices"], [0,1])
        self.assertEqual(event["repair_size"], 1.)
        self.assertTrue(result.diagnostics["active_fronts"][0][0]["closed"])

    def test_clipped_front_stops_on_outer_boundary(self):
        mesh = _cell_mesh(_block(), spacing=1.)
        outer = _rectangle(-1., -10., 14., 14.)
        old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_full_adaptive_mesh(mesh, [2.], outer_outline=outer, min_expand_ratio=.5)
        self.assert_complete(result, outer, old_nodes, old_cells)
        self.assertEqual(result.layer_outlines[0][0], [])
        chains = result.front_chains[0][0]
        self.assertTrue(chains)
        for chain in chains:
            self.assertFalse(chain.closed)
            points = mesh.nodes[chain.nodes, :2]
            np.testing.assert_allclose(points[[0, -1], 0], -1., atol=1e-8)
            self.assertTrue(np.any(points[:, 0] > -1.))

    def test_clipping_a_near_axis_source_preserves_its_frozen_coordinates(self):
        mesh = _cell_mesh(_block(), spacing=1.)
        left_midpoints = ((mesh.nodes[:, 0] == 0) & (mesh.nodes[:, 1] > 0)
                          & (mesh.nodes[:, 1] < 4))
        mesh.nodes[left_midpoints, 0] += 1e-4
        old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
        outer = _rectangle(-1., -6., 22., 12.)
        result = generate_full_adaptive_mesh(mesh, [2.5], outer_outline=outer, min_expand_ratio=.5)
        self.assert_complete(result, outer, old_nodes, old_cells)
        self.assertFalse(result.front_chains[0][0][0].closed)

    def test_corner_clipping_with_crossing_guides_and_different_layer_sizes(self):
        mesh = _cell_mesh(_block(), spacing=1.)
        outer = _rectangle(-1., -1., 9., 9.)
        old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
        patterns = [[[-1.5, -.5], [6., -.5]], [[-.75, -2.], [-.75, 6.]]]
        result = generate_full_adaptive_mesh(mesh, [2., 1.], outer_outline=outer,
                                             pattern_lines=patterns, min_expand_ratio=.5)
        keys, _ = self.assert_complete(result, outer, old_nodes, old_cells)
        points = mesh.nodes[keys, :2]
        self.assert_axis_coverage(points, 0, -.5, -1., 6.)
        self.assert_axis_coverage(points, 1, -.75, -1., 6.)
        junction = np.max(np.abs(mesh.nodes[:, :2] - [-.75, -.5]), axis=1) < 1e-8
        self.assertEqual(junction.sum(), 1)
        for layer, reach in zip(result.front_chains, [5., 5.5]):
            chain, = layer[0]
            self.assertFalse(chain.closed)
            xy = mesh.nodes[chain.nodes, :2]
            self.assertEqual(set(map(tuple, xy[[0, -1]])), {(-1., reach), (reach, -1.)})

    def test_full_fillet_preserves_planned_anchors_and_hard_line_crossings(self):
        mesh = _cell_mesh(_block(width=8, height=8), spacing=.5)
        outer = _rectangle(-3., -3., 7., 7.)
        old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
        loop, = EditorMesh2D.outlines(mesh)
        patterns = [[[-3., 4.125], [7., 4.125]], [[-3., 4.25], [7., 4.25]],
                    [[2., 4.], [2., 7.]]]
        options = dict(pattern_lines=patterns, min_expand_ratio=.5)
        preview = plan_quad_sections(mesh, loop, 1., expand_size=.5, **options)
        self.assertAlmostEqual(preview.front[:, 1].max(), 4.75)
        result = generate_full_adaptive_mesh(mesh, [1.], outer_outline=outer, **options)
        keys, counts = self.assert_complete(result, outer, old_nodes, old_cells)
        chain, = result.front_chains[0][0]
        self.assertTrue(chain.closed)
        front = mesh.nodes[chain.nodes, :2]
        # The globally fixed boundary contains the original guide intersections,
        # and the same node IDs serve cells in the adapter and surrounding grid.
        for point in [*preview.front, [2., 4.75], [-.5, 4.125], [4.5, 4.25]]:
            self.assertEqual(np.count_nonzero(np.max(np.abs(front - point), axis=1) < 1e-8), 1)
        interior = set(map(tuple, keys[counts == 2]))
        self.assertTrue(_segments(chain.nodes).issubset(interior))
        edges = mesh.nodes[keys, :2]
        self.assert_axis_coverage(edges, 0, 4.125, -3., 7.)
        self.assert_axis_coverage(edges, 0, 4.25, -3., 7.)
        self.assert_axis_coverage(edges, 1, 2., 4., 7.)

    def test_three_facing_seeds_are_invariant_to_focus_order(self):
        cells = _block(-5, -2, 2, 4) | _block(3, -2, 2, 4) | _block(-2, 5, 4, 2)
        seed = _cell_mesh(cells, spacing=1.)
        reverse = np.arange(seed.node_count - 1, -1, -1)
        reordered = Mesh2D(seed.nodes[reverse], reverse[seed.elements[::-1]])
        outer = _rectangle(-12., -12., 12., 15.)
        geometries = []
        for mesh in (seed, reordered):
            old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
            result = generate_full_adaptive_mesh(mesh, [4., 2.], outer_outline=outer, min_expand_ratio=.5)
            self.assert_complete(result, outer, old_nodes, old_cells)
            for layer in result.front_chains:
                self.assertEqual(len(layer), 3)
                ends = []
                for front in layer:
                    chain, = front
                    self.assertFalse(chain.closed)
                    ends.extend((chain.nodes[0], chain.nodes[-1]))
                # Every endpoint of the combined front is welded to its neighbour.
                _, multiplicity = np.unique(ends, return_counts=True)
                np.testing.assert_array_equal(multiplicity, [2, 2, 2])
            geometries.append({tuple(sorted(map(tuple, xy.round(8)))) for xy in
                               mesh.nodes[mesh.elements[len(old_cells):], :2]})
        self.assertEqual(*geometries)

    def test_filled_hole_has_no_remaining_front(self):
        mesh = _ring()
        outer = _rectangle(-10., -10., 16., 16.)
        old_nodes, old_cells = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_full_adaptive_mesh(mesh, [6., 1.], outer_outline=outer, min_expand_ratio=.5)
        self.assert_complete(result, outer, old_nodes, old_cells)
        hole, = [r['boundary_index'] for r in result.diagnostics['boundaries'] if r['kind'] == 'hole']
        for chains, outlines in zip(result.front_chains, result.layer_outlines):
            self.assertEqual(chains[hole], [])
            self.assertEqual(outlines[hole], [])

    def test_nested_island_and_hole_seal_in_a_later_layer(self):
        mesh = _ring(with_island=True)
        outer = _rectangle(-10., -10., 16., 16.)
        nodes, cells = mesh.nodes.copy(), mesh.elements.copy()
        result = generate_full_adaptive_mesh(mesh, [.8, 1.], outer_outline=outer, min_expand_ratio=.5)
        self.assert_complete(result, outer, nodes, cells)
        self.assertTrue(all(len(chains) == 1 and chains[0].closed for chains in result.front_chains[0]))
        final = result.front_chains[1]
        self.assertEqual(sum(bool(chains) for chains in final), 1)
        self.assertEqual([len(loop) == 0 for loop in result.layer_outlines[1]],
                         [not chains for chains in final])

    def test_ordinary_front_exposes_the_closed_id_cycle(self):
        mesh = _cell_mesh(_block(), spacing=.5)
        outer = _rectangle(-2., -2., 4., 4.)
        result = generate_full_adaptive_mesh(mesh, [.5], outer_outline=outer, min_expand_ratio=.5)
        chain, = result.front_chains[0][0]
        self.assertTrue(chain.closed)
        self.assertEqual(_segments(chain.nodes), _segments(result.layer_outlines[0][0]))

    def test_invalid_ratios_fail_before_one_fixed_layer(self):
        mesh = _cell_mesh(_block(), spacing=.5)
        outer = _rectangle(-2., -2., 4., 4.)
        nodes, cells = mesh.nodes, mesh.elements
        for bad in (np.bool_(True), -1., np.nan, np.inf):
            with self.subTest(bad=bad), self.assertRaises(QuadLayerError) as failure:
                generate_full_adaptive_mesh(mesh, [.5], outer_outline=outer, min_expand_ratio=bad)
            self.assertEqual(failure.exception.context['parameter'], 'min_expand_ratio')
            self.assertIs(mesh.nodes, nodes)
            self.assertIs(mesh.elements, cells)


if __name__ == '__main__':
    unittest.main()
