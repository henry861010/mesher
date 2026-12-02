"""Equivalence of the adapter's batched geometry checks and scalar predicates."""

import unittest

import numpy as np

from mesher.mesh2d.adapter.layer import _validation
from mesher.mesh2d.adapter.layer._geometry import BoxIndex, intervals_cover
from mesher.mesh2d.adapter.layer._old_mesh import counted_edge_keys
from mesher.mesh2d.adapter.layer._packed_boxes import PackedBoxes
from mesher.mesh2d.adapter.layer._patterns import AxisPattern, cells_covered, covered_intervals, occupied_intervals
from mesher.mesh2d.adapter.layer._types import QuadLayerError


class PackedValidationTests(unittest.TestCase):
    def test_ordered_pairs_match_brute_force_for_long_tied_and_touching_boxes(self):
        rng = np.random.default_rng(104)
        lower = rng.integers(-80, 80, size=(3101, 2)).astype(float)
        upper = lower + rng.integers(0, 5, size=lower.shape)
        lower[::5, 0], upper[::5, 0] = -1000., 1000.
        lower[-3:], upper[-3:] = 0., 1.
        tol = 0.25
        queries = np.vstack((lower[::11], [1.25, 1.25], np.nextafter([1.25, 1.25], np.inf)))
        query_max = queries.copy()
        query_max[:8] += 150.
        tree = PackedBoxes(lower, upper, tol)
        expected = [np.flatnonzero(np.all((lower - tol <= hi) & (upper + tol >= lo), axis=1))
                    for lo, hi in zip(queries, query_max)]
        rows = np.repeat(np.arange(len(queries)), [len(ids) for ids in expected])
        batches = list(tree.batches(queries, query_max))
        np.testing.assert_array_equal(np.concatenate([i for i, _ in batches]), rows)
        np.testing.assert_array_equal(np.concatenate([j for _, j in batches]), np.concatenate(expected))
        np.testing.assert_array_equal(tree.query(queries[-1], query_max[-1]), expected[-1])
        # Keep leading, trailing, and whole-batch misses in correspondence
        # with their finite guides, even if the hit iterator skipped them.
        misses = np.full((260, 2), 2000.)
        lower_queries = np.vstack((misses, queries, misses))
        upper_queries = np.vstack((misses, query_max, misses))
        hits = list(tree.query_many(lower_queries, upper_queries))
        self.assertEqual(len(hits), len(lower_queries))
        self.assertFalse(any(len(row) for row in hits[:260] + hits[-260:]))
        for actual, wanted in zip(hits[260:-260], expected):
            np.testing.assert_array_equal(actual, wanted)
        empty = PackedBoxes(lower[:0], upper[:0])
        self.assertEqual(empty.query([0., 0.], [1., 1.]).size, 0)

    def test_dense_batches_split_without_losing_or_repeating_pairs(self):
        points = np.zeros((2300, 2))
        queries = points[:256]
        index = PackedBoxes(points, points)
        batches = list(index.batches(queries, queries))
        self.assertGreater(len(batches), 1)
        rows = np.concatenate([i for i, _ in batches])
        ids = np.concatenate([j for _, j in batches])
        np.testing.assert_array_equal(rows, np.repeat(np.arange(len(queries)), len(points)))
        np.testing.assert_array_equal(ids, np.tile(np.arange(len(points)), len(queries)))

    def test_edge_counting_retains_order_and_counts_at_largest_mesh_id(self):
        high = np.iinfo(np.int32).max
        cells = np.array([[high, 9, 8, 2], [2, 8, 9, 1]], dtype=np.int32)
        keys, counts = counted_edge_keys(cells)
        np.testing.assert_array_equal(keys, [[1, 2], [1, 9], [2, 8], [2, high], [8, 9], [9, high]])
        np.testing.assert_array_equal(counts, [1, 1, 2, 1, 2, 1])

    def test_bad_pairs_preserve_first_error_across_old_and_new_geometry(self):
        # New edge 0 crosses old edge 0. Another pair of new edges crosses
        # later; the reported failure must still be the one for row 0.
        edges = np.array([[[0., 0.], [2., 0.]], [[4., 0.], [6., 0.]], [[5., -1.], [5., 1.]]])
        cells = np.array([[[0., 0.], [2., 0.], [2., 2.], [0., 2.]]])
        new_cells = np.concatenate((cells, cells + [4., 0.], cells + [5., 1.]))
        old_cells = cells + [.5, .5]

        def failures(index_type):
            def boxes(points):
                return index_type(points.min(axis=1), points.max(axis=1), 1e-6)
            keys = np.arange(6).reshape(-1, 2)
            old_edges = np.array([[[1., -1.], [1., 1.]]])
            with self.assertRaises(QuadLayerError) as edge_error:
                _validation._check_edge_geometry(keys, edges, np.array([[6, 7]]), old_edges,
                                                 boxes(edges), boxes(old_edges), 1e-6)
            with self.assertRaises(QuadLayerError) as cell_error:
                _validation._check_overlaps(new_cells, old_cells, boxes(new_cells), boxes(old_cells), 1e-6)
            return [(str(e.exception), e.exception.context) for e in (edge_error, cell_error)]

        self.assertEqual(failures(PackedBoxes), failures(BoxIndex))

    def test_finite_guide_coverage_matches_clipping_for_sloped_and_axis_aligned_cells(self):
        square = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
        diamond = np.array([[2., 1.], [3., 0.], [4., 1.], [3., 2.]])
        cells = np.array([square, diamond[::-1]])
        edges = np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2, 2)
        tol = 0.001
        for axis in (0, 1):
            for support in (0., tol, np.nextafter(tol, np.inf), 1., 2.):
                for start, end in ((-1., 5.), (.25, .75), (2.05, 2.25)):
                    guide = AxisPattern(axis, support, start, end)
                    required = occupied_intervals(guide, cells, tol)
                    for subset in (edges, edges[1:], edges[:0]):
                        expected = intervals_cover(required, covered_intervals(guide, subset, tol), tol)
                        self.assertEqual(cells_covered(guide, cells, subset, tol), expected)

    def test_coverage_preserves_numeric_range_error_for_extreme_coordinates(self):
        cells = np.array([[[0., 0.], [1e200, 0.], [1e200, 1e200], [0., 1e200]]])
        edges = np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2, 2)
        guide = AxisPattern(0, 0., 0., 1e200)
        with self.assertRaises(QuadLayerError) as error:
            cells_covered(guide, cells, edges, .001)
        self.assertEqual(error.exception.code, 'numeric_range_exceeded')
