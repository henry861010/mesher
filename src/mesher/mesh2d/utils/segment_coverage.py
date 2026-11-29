"""Exact interval coverage and endpoint checks for sorted mesh nodes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    axis: int
    coordinate: float
    start: float
    end: float
    source: str
    index: int


def missing_constraint(mesh, edges, segments):
    """Return the first uncovered segment or missing endpoint, or None."""
    if not segments:
        return
    points = mesh.nodes[edges, :2]
    for axis in (0, 1):
        transverse = 1 - axis
        selected = points[points[:, 0, transverse] == points[:, 1, transverse]]
        starts = np.minimum(selected[:, 0, axis], selected[:, 1, axis])
        ends = np.maximum(selected[:, 0, axis], selected[:, 1, axis])
        coordinates = selected[:, 0, transverse]
        order = np.lexsort((starts, coordinates))
        coordinates, starts, ends = coordinates[order], starts[order], ends[order]
        keys, begin = np.unique(coordinates, return_index=True)
        groups = {}
        for key, lo, hi in zip(keys, begin, np.r_[begin[1:], len(starts)]):
            a, b = starts[lo:hi], ends[lo:hi]
            # Merge contiguous mesh edges into maximal covered intervals.
            gaps = np.r_[True, a[1:] > np.maximum.accumulate(b)[:-1]]
            indices = np.flatnonzero(gaps)
            groups[float(key)] = (a[indices], np.maximum.reduceat(b, indices))
        for s in segments:
            if s.axis != axis or s.start == s.end:
                continue
            group = groups.get(s.coordinate)
            covered = False
            if group is not None:
                a, b = group
                index = np.searchsorted(a, s.start, side="right") - 1
                covered = index >= 0 and b[index] >= s.end
            if not covered:
                return (s, "fixed segment is not covered by mesh edges")

    # Assembly already sorts nodes lexicographically. Search endpoint pairs
    # in bulk without allocating a Python tuple/set for every mesh node.
    dtype = np.dtype([("x", np.float64), ("y", np.float64)])
    nodes = np.ascontiguousarray(mesh.nodes[:, :2]).view(dtype).ravel()
    anchors = np.array([((s.start, s.coordinate), (s.end, s.coordinate)) if s.axis == 0
                        else ((s.coordinate, s.start), (s.coordinate, s.end))
                        for s in segments], dtype=float).reshape(-1, 2)
    query = anchors.view(dtype).ravel()
    ids = np.searchsorted(nodes, query)
    present = (ids < len(nodes)) & (nodes[np.minimum(ids, len(nodes) - 1)] == query)
    if not np.all(present):
        index = int(np.flatnonzero(~present)[0])
        return (segments[index // 2], "fixed endpoint is not a mesh node")
    return None
