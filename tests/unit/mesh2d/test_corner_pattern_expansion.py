"""Finite patterns can first become visible in the miter between two advancing sides."""
import unittest

import numpy as np

from mesher.mesh2d.adapter import QuadLayerError, generate_full_adaptive_mesh, generate_layer_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.adapter._contact import _advance, _sides
from mesher.mesh2d.adapter._full_geometry import ComplementDomain
from mesher.mesh2d.adapter._growth_space import GrowthSpace
from mesher.mesh2d.adapter.layer._pattern_index import PatternIndex
from mesher.mesh2d.generators import generate_rectilinear_mesh
from mesher.tolerance import resolve_tolerance
from tests.unit.mesh2d.test_extend_quad_layer import _rectangle
from tests.unit.mesh2d import test_quad_layer_patterns as pattern_checks


def _guides(dx, dy):
    x, y = 4. + dx, 3. + dy
    return np.array([[(x, y), (x + 4., y)], [(x, y), (x, y + 4.)]])


class CornerPatternExpansionTests(unittest.TestCase):
    assert_axis_covered = pattern_checks.QuadLayerPatternRegressionTests.assert_axis_covered

    def test_drawn_l_in_every_quadrant(self):
        rotation = np.array([[0, -1], [1, 0]])
        for turns in range(4):
            with self.subTest(turns=turns):
                transform = np.linalg.matrix_power(rotation, turns)
                mesh, loop = _rectangle()
                mesh.nodes[:, :2] = mesh.nodes[:, :2] @ transform
                old = mesh.nodes.copy()
                guides = _guides(.25, .3125) @ transform
                preview = plan_quad_sections(mesh, loop, .5, pattern_lines=guides)
                np.testing.assert_array_equal(mesh.nodes, old)
                built = generate_layer_adaptive_mesh(mesh, loop, .5, pattern_lines=guides)
                for xy in (preview.front, mesh.nodes[built.outline, :2]):
                    restored = xy @ transform.T
                    np.testing.assert_allclose(restored.min(axis=0), [-.5, -.5])
                    np.testing.assert_allclose(restored.max(axis=0), [4.25, 3.3125])
                self.assertCountEqual(built.diagnostics["snapped_patterns"], [0, 1, None, None])
                self.assertEqual(preview.diagnostics["snapped_patterns"], built.diagnostics["snapped_patterns"])
                np.testing.assert_allclose(preview.edge_expansion, built.diagnostics["edge_expansion"])
                np.testing.assert_array_equal(mesh.nodes[:len(old)], old)

    def test_proactive_inclusive_world_reach(self):
        for translation in (0., 1e12):
            for gap, expected in ((1.5, 1.5), (2., 2.), (2. + 2.**-12, 1.)):
                with self.subTest(translation=translation, gap=gap):
                    mesh, loop = _rectangle()
                    mesh.nodes[:, :2] += translation
                    guides = _guides(gap, gap) + translation
                    built = generate_layer_adaptive_mesh(mesh, loop, 1., expand_ratio=2., pattern_lines=guides)
                    self.assertEqual(built.diagnostics["edge_expansion"], [1., expected, expected, 1.])
                    self.assertEqual(built.diagnostics["snapped_patterns"],
                                     [None, 0, 1, None] if expected == gap else [None]*4)

    def test_skipped_corner_lines_are_meshed_and_restart_both_searches(self):
        for following in ("none", "corner", "straight"):
            with self.subTest(following=following):
                mesh, loop = _rectangle()
                guides = _guides(.25, .3125).tolist()
                right, top = 4.75, 3.8125
                snaps = [None, None, None, None]
                if following == "corner":
                    guides.extend(_guides(.6875, .75))
                    right, top = 4.6875, 3.75
                    snaps = [None, 2, 3, None]
                if following == "straight":
                    guides.append([(1., 3.75), (2., 3.75)])
                    top = 3.75
                    snaps[1] = 2
                options = dict(pattern_lines=guides, min_expand_ratio=.75)
                preview = plan_quad_sections(mesh, loop, .5, **options)
                built = generate_layer_adaptive_mesh(mesh, loop, .5, **options)
                np.testing.assert_allclose(preview.edge_expansion, [.5, top-3., right-4., .5])
                np.testing.assert_allclose(mesh.nodes[built.outline, :2].max(axis=0), [right, top])
                self.assertEqual(built.diagnostics["snapped_patterns"], snaps)
                self.assert_axis_covered(mesh, (4.25, 3.3125), (right, 3.3125))
                self.assert_axis_covered(mesh, (4.25, 3.3125), (4.25, top))

        mesh, loop = _rectangle()
        plan = plan_quad_sections(mesh, loop, .5, pattern_lines=_guides(.25, .3125), min_expand_ratio=.5)
        np.testing.assert_allclose(plan.edge_expansion, [.5, .3125, .25, .5])

    def test_finite_segment_requires_contact_with_the_selected_side(self):
        # The two disjoint guides cannot both touch the final front. The
        # nearer horizontal support wins even if the guide order is reversed.
        h = [(4.875, 3.25), (5.25, 3.25)]
        v = [(4.75, 3.875), (4.75, 4.25)]
        for guides in ([h], [h, v], [v[::-1], h[::-1]]):
            with self.subTest(guides=guides):
                mesh, loop = _rectangle()
                result = generate_layer_adaptive_mesh(mesh, loop, 1., pattern_lines=guides)
                np.testing.assert_allclose(result.diagnostics["edge_expansion"], [1., .25, 1., 1.])
        mesh, loop = _rectangle()
        # In normal reach, but the finite line starts beyond the right side.
        plan = plan_quad_sections(mesh, loop, 1., expand_ratio=2.,
                                  pattern_lines=[[(5.25, 3.5), (6., 3.5)]])
        np.testing.assert_allclose(plan.edge_expansion, [1.]*4)

    def test_competing_attraction_leaves_a_boundary_tip_on_the_front(self):
        mesh, loop = _rectangle()
        guides = [[(4.25, 3.125), (5.5, 3.125)], [(4.3125, 4.125), (4.3125, 6.1875)],
                  [(5.125, 3.6875), (5.25, 3.6875)], [(4.0625, 4.5625), (5.375, 4.5625)]]
        result = generate_layer_adaptive_mesh(mesh, loop, 1., pattern_lines=guides,
                                              expand_ratio=2., min_expand_ratio=.375)
        np.testing.assert_allclose(result.diagnostics["edge_expansion"], [1., 1.125, 1., 1.])
        self.assert_axis_covered(mesh, (4.25, 3.125), (5., 3.125))
        self.assertIn((4.3125, 4.125), map(tuple, mesh.nodes[result.outline, :2]))

        # A non-skipped horizontal guide can also end on the right side.
        # Forcing it to set the top would make the chosen right guide unreachable.
        mesh, loop = _rectangle()
        guides = [[(4.0625, 3.3125), (5.25, 3.3125)], [(4.875, 3.5625), (6.625, 3.5625)],
                  [(4.6875, 3.75), (6.25, 3.75)], [(4.6875, 4.125), (4.6875, 4.5)]]
        result = generate_layer_adaptive_mesh(mesh, loop, 1., pattern_lines=guides,
                                              expand_ratio=2., min_expand_ratio=.375)
        np.testing.assert_allclose(result.diagnostics["edge_expansion"], [1., 1.3125, .6875, 1.])
        self.assertIn((4.6875, 3.75), map(tuple, mesh.nodes[result.outline, :2]))

        # Moving the vertical guide farther right puts a positive length of
        # the horizontal guide inside. Neither proposed rectangle is legal.
        mesh, loop = _rectangle()
        old_nodes, old_elements = mesh.nodes, mesh.elements
        guides[-1] = [(4.72, 4.125), (4.72, 4.5)]
        with self.assertRaises(QuadLayerError) as caught:
            generate_layer_adaptive_mesh(mesh, loop, 1., pattern_lines=guides,
                                         expand_ratio=2., min_expand_ratio=.375)
        self.assertEqual(caught.exception.context["stage"], "expansion")
        self.assertEqual(caught.exception.context["pattern_ids"], [0, 1, 2, 3])
        self.assertIs(mesh.nodes, old_nodes)
        self.assertIs(mesh.elements, old_elements)

    def test_two_full_layers_and_clipped_sweeps(self):
        guides = _guides(.25, .3125)
        for left, top_wall, expected in ((-2., 6., (4.25, 3.3125)),
                                         (-.25, 6., (4.25, 3.3125)),
                                         (-2., 3.1875, (4.5, 3.1875))):
            with self.subTest(left=left, top_wall=top_wall):
                mesh = generate_rectilinear_mesh(.5, [0, 4], [0, 3])
                outer = [[left, -2], [7, -2], [7, top_wall], [left, top_wall]]
                result = generate_full_adaptive_mesh(mesh, [1., 1.], outer_outline=outer,
                                                     pattern_lines=guides, expand_ratio=1.)
                first, second = result.front_chains
                def extent(chains):
                    return np.vstack([mesh.nodes[c.nodes, :2] for c in chains[0]]).max(axis=0)
                np.testing.assert_allclose(extent(first), expected)
                np.testing.assert_allclose(extent(second), [expected[0]+.5, min(expected[1]+.5, top_wall)])
                snaps = result.diagnostics["layers"][0][0]["snapped_patterns"]
                self.assertEqual({j for j in snaps if j is not None}, {0, 1} if top_wall == 6. else set())

        mesh = generate_rectilinear_mesh(.5, [0, 4], [0, 3])
        outer = [[-.25, -2], [7, -2], [7, 6], [-.25, 6]]
        result = generate_full_adaptive_mesh(mesh, [1.], outer_outline=outer, pattern_lines=guides,
                                             expand_ratio=1., min_expand_ratio=.375)
        chains = result.front_chains[0][0]
        np.testing.assert_allclose(np.vstack([mesh.nodes[c.nodes, :2] for c in chains]).max(axis=0),
                                   [4.75, 3.8125])
        self.assert_axis_covered(mesh, (4.25, 3.3125), (4.75, 3.3125))
        self.assert_axis_covered(mesh, (4.25, 3.3125), (4.25, 3.8125))

    def test_seed_and_previously_filled_corner_shadow(self):
        mesh, loop = _rectangle()
        corner = mesh.nodes[loop, :2]
        obstacle = np.array([[4.25, 3.25], [4.75, 3.25], [4.75, 3.75], [4.25, 3.75]])
        wall = np.array([[-4., -4.], [12., -4.], [12., 12.], [-4., 12.]])
        policy = resolve_tolerance(.001)
        axes = [np.array([-4., 4.25, 4.75, 12.]), np.array([-4., 3.25, 3.75, 12.])]
        filled = np.zeros((3, 3))
        filled[1, 1] = 1.
        guides = PatternIndex([[(5.5, 4.5), (5.6, 4.5)], [(5.5, 4.5), (5.5, 4.6)]])
        for holes, occupied in (([corner, obstacle], None), ([corner], (axes, filled))):
            domain = ComplementDomain(None, wall, tuple(range(len(holes))), holes)
            space = GrowthSpace(domain, policy)
            sweeps, _ = _advance(_sides(corner, 0), 2., guides, 2., 0., policy, space, occupied)
            outer = np.array([s.bounds[2:] for s in sweeps]).max(axis=0)
            np.testing.assert_allclose(outer, [5., 4.])

    def test_partially_visible_finite_guide_must_reach_the_final_side(self):
        mesh, loop = _rectangle()
        seed = mesh.nodes[loop, :2]
        obstacle = np.array([[4.45, 3.45], [4.55, 3.45], [4.55, 3.55], [4.45, 3.55]])
        wall = np.array([[-4., -4.], [12., -4.], [12., 12.], [-4., 12.]])
        policy = resolve_tolerance(.001)
        space = GrowthSpace(ComplementDomain(None, wall, (0, 1), [seed, obstacle]), policy)
        for right, expected_top in ((5.7, 4.), (6., 4.5)):
            guides = PatternIndex([[(5.5, 4.5), (6.25, 4.5)], [(right, 1.), (right, 2.)]])
            sweeps, _ = _advance(_sides(seed, 0), 2., guides, 2., 0., policy, space, None)
            np.testing.assert_allclose(np.max([s.bounds[2:] for s in sweeps], axis=0), [right, expected_top])
