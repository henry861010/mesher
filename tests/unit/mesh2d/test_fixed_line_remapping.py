"""Fixed LINE correspondences on independent straight strips and a closed ring."""

import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch as mock_patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, generate_layer_adaptive_mesh
from mesher.mesh2d.adapter.layer import _mesher
from mesher.mesh2d.adapter.layer._construction.line import plan_line
from mesher.mesh2d.adapter.layer._construction.strip import build_strip
from mesher.mesh2d.adapter.layer._construction.units import quality_score
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh
from tests.unit.mesh2d.test_extend_quad_layer import _target_ids


def _rows(inner_pitch, outer_pitch, gap=1., seam_nodes=(2, 2)):
    def row(pitch, y):
        x = np.r_[0., np.cumsum(pitch)]
        return np.column_stack((x, np.full_like(x, y), np.zeros_like(x)))

    inner, outer = row(inner_pitch, 0.), row(outer_pitch, gap)
    return (inner, outer, np.linspace(inner[0], outer[0], seam_nodes[0]),
            np.linspace(inner[-1], outer[-1], seam_nodes[1]))


def _bridges(nodes, quads, inner_ids, outer_ids):
    """Actual internal edges spanning both chains, including edges within units."""
    edges = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    inner = np.isin(edges, inner_ids)
    outer = np.isin(edges, outer_ids)
    select = (inner[:, 0] & outer[:, 1]) | (inner[:, 1] & outer[:, 0])
    endpoints = np.sort([[inner_ids[0], outer_ids[0]], [inner_ids[-1], outer_ids[-1]]])
    for pair in endpoints:
        select &= np.any(edges != pair, axis=1)
    return nodes[edges[select], :2]


def _peak_angle(patch):
    links = _bridges(patch.nodes, patch.quads, patch.source_ids, patch.outer_ids)
    if len(links) == 0:
        return np.inf
    tangent = patch.nodes[patch.outer_ids[-1], :2] - patch.nodes[patch.outer_ids[0], :2]
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    spans = links[:, 1] - links[:, 0]
    return np.degrees(np.arctan2(np.abs(spans @ tangent), np.abs(spans @ normal))).max()


def _reference_angles(rows):
    """Enumerate every monotone pair of subsequences for tiny input chains."""
    inner, outer, left, right = rows
    n, m = len(inner) - 1, len(outer) - 1
    cache = {}
    results = []
    for count in range(min(n, m)):
        for a in combinations(range(1, n), count):
            for b in combinations(range(1, m), count):
                cuts = list(zip((0, *a, n), (0, *b, m)))
                steps = np.diff(cuts, axis=0)
                perimeter = steps.sum(axis=1) + 2
                perimeter[0] += len(left) - 2
                perimeter[-1] += len(right) - 2
                if np.any(steps.min(axis=1) > 2) or np.any(perimeter % 2):
                    continue
                patch = build_strip(*rows, cuts, 0., 1.e-9, cache=cache, stats={})
                if patch is not None:
                    results.append((len(patch.quads), _peak_angle(patch)))
    return results


def _rectangle(x, y, top, bottom, vertical):
    mesh = generate_rectilinear_mesh(max(x[-1], y[-1]), x, y)
    source = EditorMesh2D.outlines(mesh)[0]
    xmax, ymax = x[-1] + 1, y[-1] + 1
    target = _target_ids(mesh, [
        (-1, -1), *((-1, v) for v in vertical), (-1, ymax), *((u, ymax) for u in top),
        (xmax, ymax), *((xmax, v) for v in reversed(vertical)), (xmax, -1),
        *((u, -1) for u in reversed(bottom))])
    return mesh, source, target


class FixedLineRemappingTests(unittest.TestCase):
    def test_mm2_frozen_first_layer_and_12x370_fixed_front(self):
        # Synthetic v1 reproducer, with only the old cells incident on either
        # interface kept. Rebuilds the fixed stage through its public entry.
        path = Path(__file__).with_name("data") / "mm2_12x370_fixed.npz"
        with np.load(path, allow_pickle=False) as data:
            nodes, cells, source, target = (data[key] for key in ("nodes", "elements", "source", "target"))
        for limit in (None, 545):
            with self.subTest(limit=limit):
                mesh = Mesh2D(nodes.copy(), cells.copy())
                budget = {} if limit is None else {"max_added_elements": limit}
                result = generate_layer_adaptive_mesh(mesh, source, 1000., outline_o=target,
                                                      fixed_outer_boundary=True, **budget)
                np.testing.assert_array_equal(mesh.nodes[:len(nodes)], nodes)
                np.testing.assert_array_equal(mesh.elements[:len(cells)], cells)
                def edges(loop):
                    return set(tuple(sorted(edge)) for edge in zip(loop, np.roll(loop, -1)))
                self.assertEqual(edges(result.outline), edges(target))
                diagnostic = result.diagnostics
                if limit is not None:
                    self.assertLessEqual(diagnostic["added_elements"], limit)
                angles = []
                for s in diagnostic["section_details"]:
                    if s["kind"] != "LINE":
                        continue
                    rows = s["source_chains"][0], s["outer_ids"]
                    q = mesh.elements[s["element_start"]:s["element_end"]]
                    links = _bridges(mesh.nodes, q, *rows)
                    axis = int(np.argmax(np.ptp(mesh.nodes[rows[1], :2], axis=0)))
                    disp = abs(links[:, 1] - links[:, 0])
                    deg = np.degrees(np.arctan2(disp[:, axis], disp[:, 1-axis]))
                    self.assertLessEqual(deg.max(), 50.)
                    self.assertAlmostEqual(s["line_bridges"]["max_deg"], deg.max())
                    angles.append(deg)
                self.assertEqual(len(angles), 4)
                deg = np.concatenate(angles)
                stats = diagnostic["line_bridges"]
                self.assertEqual(stats["edge_count"], len(deg))
                self.assertEqual(stats["above_45"], int(np.count_nonzero(deg > 45.)))
                self.assertAlmostEqual(stats["p95_deg"], np.percentile(deg, 95))
                self.assertAlmostEqual(stats["max_deg"], max(deg))
                self.assertGreater(stats["min_scaled_jacobian"], 0.)
                xy = mesh.nodes[stats["worst_edge"], :2]
                np.testing.assert_array_equal(xy, stats["worst_edge_xy"])
                delta = abs(xy[0] - xy[1])
                self.assertAlmostEqual(max(deg), np.degrees(np.arctan2(max(delta), min(delta))))

    def test_local_grouping_fits_when_directional_strips_exceed_the_cap(self):
        inner = np.array([2., 5., 1., 5., 5.])
        outer = np.array([2., 3., 5., 1., 5., 5., 2., 5., 5.])
        rows = _rows(12. * inner / inner.sum(), 12. * outer / outer.sum(), gap=1.1)
        result, = plan_line(*rows, 1., .001, fixed_outer_boundary=True, best_only=True, max_added_elements=11)
        self.assertEqual(len(result.quads), 11)
        self.assertTrue(np.isfinite(quality_score(result.nodes, result.quads)))
        np.testing.assert_array_equal(result.nodes[result.source_ids], rows[0])
        np.testing.assert_array_equal(result.nodes[result.outer_ids], rows[1])

    def test_small_strips_match_constructible_reference_within_budget(self):
        for inner, outer, gap, seams, budgets in (
                ([3, 1, 1, 1], [1, 1, 1, 3], .75, (2, 2), (4, 8)),
                ([1, 1, 1, 1], [1.25, 1, 1, .75], .5, (2, 2), (4, 8)),
                ([1, 1, 1, 1], [1, 1, 1, 1], 1., (3, 3), (12,))):
            rows = _rows(inner, outer, gap, seams)
            feasible = _reference_angles(rows)
            for limit in budgets:
                with self.subTest(inner=inner, outer=outer, seams=seams, limit=limit):
                    reference = min(angle for count, angle in feasible if count <= limit)
                    patch, = plan_line(*rows, 1., 1.e-9, fixed_outer_boundary=True,
                                       best_only=True, max_added_elements=limit)
                    self.assertAlmostEqual(_peak_angle(patch), reference)
                    self.assertLessEqual(len(patch.quads), limit)
                    for ids, prescribed in zip(
                            (patch.source_ids, patch.outer_ids, patch.left_ids, patch.right_ids), rows):
                        np.testing.assert_array_equal(patch.nodes[ids], prescribed)
                    self.assertTrue(np.isfinite(quality_score(patch.nodes, patch.quads)))

    def test_swapped_density_is_independent_of_traversal_and_axis(self):
        rows = _rows([3, 1, 1, 1], [1, 1, 1, 3], .5)
        for reverse in (False, True):
            inner, outer, left, right = rows
            if reverse:
                inner, outer, left, right = inner[::-1], outer[::-1], right, left
            for vertical in (False, True):
                with self.subTest(reverse=reverse, vertical=vertical):
                    args = (inner, outer, left, right)
                    if vertical:
                        args = tuple(row[:, [1, 0, 2]] for row in args)
                    patch, = plan_line(*args, 1., 1.e-9, fixed_outer_boundary=True, best_only=True)
                    self.assertAlmostEqual(_peak_angle(patch), 0.)
                    self.assertEqual(len(patch.quads), 8)

    def test_aligned_and_nested_pitch_in_both_directions(self):
        for inner, outer in (([1] * 9, [1] * 9), ([1] * 15, [5] * 3), ([5] * 3, [1] * 15)):
            with self.subTest(inner=inner, outer=outer):
                rows = _rows(inner, outer, gap=.5)
                patch, = plan_line(*rows, 1., 1.e-9, fixed_outer_boundary=True, best_only=True)
                links = _bridges(patch.nodes, patch.quads, patch.source_ids, patch.outer_ids)
                self.assertEqual(len(links), min(len(inner), len(outer)) - 1)
                self.assertAlmostEqual(_peak_angle(patch), 0.)
                if inner == outer:
                    self.assertEqual(len(patch.quads), len(inner))

    def test_one_output_segment_retains_valid_quads_without_internal_bridge(self):
        for inner, outer in (([1] * 7, [7]), ([7], [1] * 7)):
            rows = _rows(inner, outer)
            patch, = plan_line(*rows, 1., 1.e-9, fixed_outer_boundary=True, best_only=True)
            self.assertTrue(np.isfinite(quality_score(patch.nodes, patch.quads)))
            self.assertTrue(np.isinf(_peak_angle(patch)))
            np.testing.assert_array_equal(patch.nodes[patch.source_ids], rows[0])
            np.testing.assert_array_equal(patch.nodes[patch.outer_ids], rows[1])

    def test_closed_ring_pairs_top_locally_and_preserves_original_mesh(self):
        x = [0, 3, 4, 5, 6]
        y = [0, 1, 2, 3]
        # The top reverses the distribution of the four input intervals.
        # All three other sides have a directly opposing target for each node.
        seed, source, target = _rectangle(x, y, [0, 1, 2, 3, 6], x, y)
        mesh = Mesh2D(seed.nodes.copy(), seed.elements.copy())
        result = generate_layer_adaptive_mesh(mesh, source, 2., outline_o=target,
                                              fixed_outer_boundary=True, repair_slots=False, max_added_elements=22)
        self.assertEqual(result.diagnostics["added_elements"], 22)
        np.testing.assert_array_equal(mesh.nodes[:seed.node_count], seed.nodes)
        np.testing.assert_array_equal(mesh.elements[:seed.element_count], seed.elements)

        def boundary_edges(loop):
            return {tuple(sorted(pair)) for pair in zip(loop, np.roll(loop, -1))}

        self.assertSetEqual(boundary_edges(target), boundary_edges(result.outline))
        generated = mesh.elements[seed.element_count:]
        edges = np.stack((generated, np.roll(generated, -1, axis=1)), axis=-1).reshape(-1, 2)
        keys, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertEqual(counts.max(), 2)
        exposed = set(map(tuple, keys[counts == 1]))
        self.assertSetEqual(exposed, boundary_edges(source) | boundary_edges(target))
        lines = [s for s in result.diagnostics["section_details"] if s["kind"] == "LINE"]
        self.assertEqual(len(lines), 4)
        for section in lines:
            sides = section["source_chains"][0], section["outer_ids"]
            cells = mesh.elements[section["element_start"]:section["element_end"]]
            links = _bridges(mesh.nodes, cells, *sides)
            self.assertGreater(len(links), 0)
            delta = np.abs(links[:, 1] - links[:, 0])
            np.testing.assert_allclose(delta.min(axis=1), 0., atol=1.e-9)
        self.assertGreater(result.diagnostics["quality"]["min_scaled_jacobian"], 0.)
        # A 1:1 top can still close at the minimum count under a tighter cap.
        cheaper = Mesh2D(seed.nodes.copy(), seed.elements.copy())
        result = generate_layer_adaptive_mesh(cheaper, source, 2., outline_o=target,
                                              fixed_outer_boundary=True, repair_slots=False, max_added_elements=18)
        self.assertEqual(result.diagnostics["added_elements"], 18)
        # A budget below the proven boundary-only lower bound must be transactional.
        old_nodes, old_elements = seed.nodes.copy(), seed.elements.copy()
        with self.assertRaises(QuadLayerError) as failure:
            generate_layer_adaptive_mesh(seed, source, 2., outline_o=target, fixed_outer_boundary=True,
                                         repair_slots=False, max_added_elements=17)
        self.assertEqual(failure.exception.code, "element_limit_exceeded")
        np.testing.assert_array_equal(seed.nodes, old_nodes)
        np.testing.assert_array_equal(seed.elements, old_elements)

    def test_affordable_fixed_ring_survives_whole_layer_budget(self):
        inner = [0, 5, 6, 7, 8, 9, 10]
        outer = [0, 1, 2, 3, 4, 5, 10]
        mesh, source, target = _rectangle(inner, inner, outer, outer, outer)
        # Both 1:5 and 5:1 on every side would cost 60 cells. The original
        # layout closes with 48, which the whole layer must still accept.
        result = generate_layer_adaptive_mesh(mesh, source, 2., outline_o=target, fixed_outer_boundary=True,
                                              repair_slots=False, max_added_elements=48)
        self.assertLessEqual(result.diagnostics["added_elements"], 48)
        self.assertGreater(result.diagnostics["quality"]["min_scaled_jacobian"], 0.)

    def test_failed_certification_retries_original_ring_before_commit(self):
        x, y = [0, 3, 4, 5, 6], [0, 1, 2, 3]
        mesh, source, target = _rectangle(x, y, [0, 1, 2, 3, 6], x, y)
        original_nodes = mesh.nodes.copy()
        original_elements = mesh.elements.copy()
        certify = _mesher._certify_layer
        rematched = []

        def reject_first(mesh, plan, data, *args):
            rematched.append(data.get("_selected_fixed_rematch", False))
            if len(rematched) == 1:
                raise QuadLayerError("unresolved rematched patch", code="invalid_section_boundary")
            return certify(mesh, plan, data, *args)

        with mock_patch.object(_mesher, "_certify_layer", side_effect=reject_first):
            result = generate_layer_adaptive_mesh(mesh, source, 2., outline_o=target,
                                                  fixed_outer_boundary=True, repair_slots=False)
        self.assertEqual(rematched, [True, False])
        self.assertFalse(result.diagnostics["fixed_rematched"])
        np.testing.assert_array_equal(mesh.nodes[:len(original_nodes)], original_nodes)
        np.testing.assert_array_equal(mesh.elements[:len(original_elements)], original_elements)


if __name__ == "__main__":
    unittest.main()
