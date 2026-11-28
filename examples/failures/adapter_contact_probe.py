"""Probe AM-001, AM-010 and AM-011 using the public full-mesh API."""

from collections import Counter

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, generate_full_adaptive_mesh
from mesher.mesh2d.generators import generate_rectilinear_mesh
from mesher.mesh2d.quality import MeshQualityChecker


def rectangle(left, right, bottom, top):
    return [(left, bottom), (right, bottom), (right, top), (left, top)]


def edge_counts(elements):
    return Counter(
        tuple(sorted((a, b)))
        for cell in elements
        for a, b in zip(cell, np.roll(cell, -1))
    )


def shared_intervals(mesh, edges, start, end):
    """Portions of an axis-aligned segment shared by two elements."""
    axis = 1 if start[0] == end[0] else 0
    low, high = sorted((start[axis], end[axis]))
    intervals = []
    for (a, b), count in edges.items():
        if count != 2:
            continue
        coords = mesh.nodes[[a, b], :2]
        if np.any(abs(coords[:, 1 - axis] - start[1 - axis]) > 1e-8):
            continue
        lo, hi = sorted(coords[:, axis].tolist())
        if hi > low and lo < high:
            intervals.append((max(lo, low), min(hi, high)))
    return sorted(intervals)


def probe(label, gap, patterns, outer, *, size=4, search=1.5, min_ratio=0.5):
    left = generate_rectilinear_mesh(1, [0, 4], [0, 4])
    x = 4 + gap
    right = generate_rectilinear_mesh(1, [x, x + 4], [0, 4])
    nodes = np.vstack((left.nodes, right.nodes))
    elements = np.vstack((left.elements, right.elements + left.node_count))
    mesh = Mesh2D(nodes.copy(), elements.copy())
    for start, end in patterns:
        print(label, "original shared edges under guide:",
              shared_intervals(mesh, edge_counts(elements), start, end))
    try:
        result = generate_full_adaptive_mesh(
            mesh, [size], outer_outline=outer, pattern_lines=patterns,
            expand_ratio=search, min_expand_ratio=min_ratio, tolerance=0.001,
        )
    except QuadLayerError as error:
        np.testing.assert_array_equal(mesh.nodes, nodes)
        np.testing.assert_array_equal(mesh.elements, elements)
        print(label, error.code, str(error), error.context, "input intact")
        return

    np.testing.assert_array_equal(mesh.nodes[:len(nodes)], nodes)
    np.testing.assert_array_equal(mesh.elements[:len(elements)], elements)
    centers = mesh.nodes[mesh.elements, :2].mean(axis=1)
    channel = np.flatnonzero(
        (centers[:, 0] > 4) & (centers[:, 0] < x)
        & (centers[:, 1] > 0) & (centers[:, 1] < 4)
    )
    aspect = MeshQualityChecker(mesh).calculate_aspect_ratio(channel).values
    worst = mesh.nodes[mesh.elements[channel[np.argmax(aspect)]], :2]
    edges = edge_counts(mesh.elements)
    middle = 4 + gap / 2
    seam = shared_intervals(mesh, edges, (middle, 0), (middle, 4))
    bridges = result.diagnostics["layers"][0][0].get("contact_bridges", [])
    print(
        f"{label}  channel cells={len(channel)}  max AR={max(aspect):.6g}"
        f"  bridge cells={sum(b['added_elements'] for b in bridges)}"
        f"  shared midline intervals={seam}  worst cell={worst.tolist()}"
    )
    for start, end in patterns:
        print("  final shared edges under guide:", shared_intervals(mesh, edges, start, end))


if __name__ == "__main__":
    original = rectangle(-30, 44, -30, 34)
    for search in (1, 1.5):
        for bottom in (None, 1, 0):
            guides = [] if bottom is None else [[(11, bottom), (11, 3)]]
            probe(f"AM-001 search={search} guides={guides}", 6, guides,
                  original, size=20, search=search)

    outer = rectangle(-10, 34, -10, 24)
    for gap in (1, 0.02):
        x = 4 + gap
        for end in (None, x + 3, x + 4):
            guides = [] if end is None else [[(x + 1, 1), (end, 1)]]
            probe(f"AM-001 gap={gap} guides={guides}", gap, guides, outer)

    # Same seam and seeds, with a finite guide well outside the channel.
    for guide_x in (None, 9.9, 9.99):
        guides = [] if guide_x is None else [[(guide_x, 27), (guide_x, 29)]]
        probe(f"AM-010 guide x={guide_x}", 6, guides, rectangle(-10, 24, -10, 40))

    for gap in (0.002, 0.003, 0.004, 0.005):
        probe(f"AM-011 gap={gap}", gap, [], outer)
