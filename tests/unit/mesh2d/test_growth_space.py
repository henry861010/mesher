"""Visibility is confined to the free interval of the current layer."""
import unittest
from types import SimpleNamespace

import numpy as np

from mesher import GeometryTolerance, Mesh2D
from mesher.mesh2d.adapter import generate_full_adaptive_mesh, generate_layer_adaptive_mesh, plan_quad_sections
from mesher.mesh2d.adapter._growth_space import GrowthSpace
from mesher.mesh2d.editor import EditorMesh2D
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle


class GrowthSpaceTests(unittest.TestCase):
    def test_partial_shadow_and_earlier_layer_occupancy(self):
        domain = SimpleNamespace(outer_outline=[(0, 0), (8, 0), (8, 5), (0, 5)],
                                 holes=[[(4, 0.5), (5, 0.5), (5, 2), (4, 2)]],
                                 boundary_index=None, hole_boundary_indices=[1])
        space = GrowthSpace(domain, GeometryTolerance(.001))
        guide = np.array([[(6, 1), (6, 4)]])
        start, end = (1, 1), (1, 4)
        strips = space.intervals(start, end, 1, guide)
        self.assertEqual([(s.lo, s.hi, s.clearance, s.pattern_ids) for s in strips],
                         [(1, 2, 3, ()), (2, 4, 7, (0,))])

        axes = [np.array([0, 1, 3, 4, 5, 8]), np.array([0, .5, 1, 2, 4, 5])]
        sizes = np.zeros((5, 5))
        sizes[2, 3] = 2
        strips = space.intervals(start, end, 1, guide, occupied=(axes, sizes))
        self.assertEqual([(s.clearance, s.pattern_ids) for s in strips], [(3, ()), (2, ())])

    def test_partial_guide_preserves_whole_side_when_no_barrier_intervenes(self):
        domain = SimpleNamespace(outer_outline=[(0, 0), (8, 0), (8, 5), (0, 5)],
                                 holes=[[(4, 0.5), (5, 0.5), (5, 2), (4, 2)]],
                                 boundary_index=None, hole_boundary_indices=[1])
        space = GrowthSpace(domain, GeometryTolerance(.001))
        guide = np.array([[(2, 1.1), (2, 1.5)]])
        strips = space.intervals((1, 1), (1, 4), 1, guide)
        self.assertTrue(all(s.pattern_ids == (0,) for s in strips))

    def test_existing_oblique_boundary_blocks_only_projected_part_of_guide(self):
        nodes = [(0, 0), (1, 0), (1, 4), (0, 4), (3, 1), (4, 1), (8, 2), (7, 2)]
        mesh = Mesh2D(nodes, [[0, 1, 2, 3], [4, 5, 6, 7]])
        space = GrowthSpace.from_mesh(mesh, [0, 3, 2, 1], None, GeometryTolerance(.001))
        guide = np.array([[(6, 1.2), (6, 1.4)], [(6, 1.8), (6, 1.9)]])
        self.assertEqual(space.visible_pattern_ids((1, 0), (1, 4), 1, guide), {1})

    def test_free_endpoint_snaps_only_when_the_ray_is_clear(self):
        for floor, expected in ((None, 4.25), (.5, 5.25)):
            options = dict(pattern_lines=[[(-1, 4.25), (0, 4.25)]], min_expand_ratio=floor)
            mesh = _cell_mesh(_block(), 1.)
            outline, = EditorMesh2D.outlines(mesh)
            plan = plan_quad_sections(mesh, outline, 1, **options)
            self.assertEqual(plan.front[:, 1].max(), expected)
            layer = generate_layer_adaptive_mesh(mesh, outline, 1, **options)
            self.assertEqual(mesh.nodes[layer.outline, 1].max(), expected)
            mesh = _cell_mesh(_block(), 1.)
            result = generate_full_adaptive_mesh(mesh, [1], outer_outline=_rectangle(-5, -5, 10, 10),
                                                 **options)
            self.assertEqual(mesh.nodes[result.layer_outlines[0][0], 1].max(), 4.25 if floor is None else 4.75)

        # The guide touches the projection at y=2, exactly along the top of
        # another seed. A small step above it would see free space.
        domain = SimpleNamespace(outer_outline=_rectangle(-5, -5, 14, 14),
                                 holes=[_rectangle(4, 0, 5, 2)],
                                 boundary_index=None, hole_boundary_indices=[1])
        space = GrowthSpace(domain, GeometryTolerance(.001))
        guide = np.array([[(6, 0), (6, 2)]])
        self.assertEqual(space.visible_pattern_ids((1, 2), (1, 4), 1, guide), set())

    def test_hidden_second_guide_cannot_split_a_visible_guides_influence(self):
        guide = [(4.5, .25), (4.5, 1.75)]
        hidden = [(11, 0), (11, 2)]
        facing = []
        for patterns in ([guide], [guide, hidden]):
            mesh = _cell_mesh(_block() | _block(x0=10, height=2), 1.)
            result = generate_full_adaptive_mesh(mesh, [2], outer_outline=_rectangle(-10, -10, 24, 14),
                                                 pattern_lines=patterns, min_expand_ratio=.5)
            points = mesh.nodes[result.layer_outlines[0][0], :2]
            facing.append(set(map(tuple, points)))
            self.assertEqual(points[:, 0].max(), 5.5)
        self.assertEqual(facing[0], facing[1])
