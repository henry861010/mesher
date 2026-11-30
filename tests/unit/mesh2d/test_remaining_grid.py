"""Physical grid-line pairings at a resampleable final adaptive interface."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, _full, _local_layers, generate_full_adaptive_mesh
from mesher.mesh2d.adapter._quality import quad_shape
from mesher.mesh2d.adapter._remaining_grid import align_remaining_grid
from mesher.mesh2d.generators.holed_rectilinear import RectilinearHolesResult
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle


def corridor(matrix, *, straight=False):
    # The bottom rail is anchored at x=3.5. The top rail must pass x=7.75.
    # The x=8.5 lower corner is prescribed; its extension to the top is free.
    bottom = np.array([0., 3.5, 8.5, 12.75])
    top = bottom if straight else np.array([0., 7.75, 8.5, 12.75])
    heights = (0., 5., 13., 20.)
    rows = [np.column_stack((bottom + y / 20 * (top - bottom), np.full(4, y))) for y in heights]
    nodes = np.vstack(rows) @ matrix
    cells = [[i, i + 1, i + 5, i + 4] for i in range(12) if i % 4 != 3]
    ring = np.array([0, 4, 8, 12, 13, 14, 15, 11, 7, 3, 2, 1])
    contour = nodes[ring[ring != 14]]
    return RectilinearHolesResult(Mesh2D(nodes, cells), ring, [], {}), contour


class RemainingGridTests(unittest.TestCase):
    def test_ordered_transfer_uses_actual_spacing_in_all_orientations(self):
        for swap in (True, False):
            for a in (1., -1.):
                for b in (1., -1.):
                    matrix = np.diag([a, b])
                    if swap:
                        matrix = matrix[::-1]
                    with self.subTest(matrix=matrix.tolist()):
                        grid, contour = corridor(matrix)
                        result = align_remaining_grid(grid, [contour], [], 10., .001)
                        self.assertEqual(result.diagnostics["aligned_corridors"], 1)
                        local = result.mesh.nodes[:, :2] @ matrix.T
                        heights = local[::4, 1]
                        np.testing.assert_equal(local[1::4, 0], 3.5)
                        np.testing.assert_allclose(local[2::4, 0], 8.5 - heights / 20 * .75)
                        self.assertEqual((grid.mesh.nodes[13, :2] @ matrix.T)[0], 7.75)
                        np.testing.assert_array_equal(result.mesh.elements, grid.mesh.elements)
                        self.assertTrue(set(map(tuple, contour)).issubset(map(tuple, result.mesh.nodes[:, :2])))
                        self.assertLess(quad_shape(local[result.mesh.elements])[0].max(), 3.)

    def test_straight_grid_and_prescribed_narrow_band(self):
        grid, contour = corridor(np.eye(2), straight=True)
        self.assertIs(align_remaining_grid(grid, [contour], [], 10., .001), grid)
        grid, contour = corridor(np.eye(2))
        vertical = [[8.5, 0.], [8.5, 20.]]
        self.assertIs(align_remaining_grid(grid, [contour], [vertical], 10., .001), grid)
        self.assertIs(align_remaining_grid(grid, [contour], [], 10., .001, frozen=[vertical]), grid)

    def test_straightening_cannot_create_a_worse_sliver(self):
        # The narrow foot sits in a shallow row. Projecting it straight up
        # would put a 0.5-wide cell in the 9-unit-tall row.
        rows = [[[0., y], [.5 + .35*y, y], [10., y]] for y in (0., 1., 10.)]
        cells = [[i, i+1, i+4, i+3] for i in (0, 1, 3, 4)]
        mesh = Mesh2D(np.vstack(rows), cells)
        ring = np.array([0, 3, 6, 7, 8, 5, 2, 1])
        grid = RectilinearHolesResult(mesh, ring, [], {})
        contour = mesh.nodes[ring[ring != 7], :2]
        self.assertIs(align_remaining_grid(grid, [contour], [], 12., .001), grid)

    def test_infeasible_aligned_interface_retries_original_grid(self):
        for joined in (False, True):
            cells = _block() | (_block(6, 0) if joined else set())
            sizes = [.7, 1.] if joined else [.5]
            outer = _rectangle(-2, -2, 7, 4)
            reference = generate_full_adaptive_mesh(_cell_mesh(cells), sizes, outer_outline=outer)
            original = _full._build_prepared_layer
            failed = []

            def propose(grid, *args, **kwargs):
                return replace(grid, diagnostics=dict(grid.diagnostics, aligned_corridors=1))

            def reject_once(*args, **kwargs):
                if kwargs.get("fixed_outer_boundary") and not failed:
                    failed.append(True)
                    raise QuadLayerError("trial cannot close its section ring", code="unmeshable_seam_assignment")
                return original(*args, **kwargs)

            with self.subTest(joined=joined), patch.object(_full, "_build_prepared_layer", reject_once), \
                    patch.object(_local_layers if joined else _full, "align_remaining_grid", side_effect=propose) as trial:
                result = generate_full_adaptive_mesh(_cell_mesh(cells), sizes, outer_outline=outer)
                self.assertTrue(trial.called and failed)
                np.testing.assert_array_equal(result.mesh.nodes, reference.mesh.nodes)
                np.testing.assert_array_equal(result.mesh.elements, reference.mesh.elements)
                self.assertFalse(any("aligned_corridors" in r["diagnostics"] for r in result.diagnostics["global_regions"]))
