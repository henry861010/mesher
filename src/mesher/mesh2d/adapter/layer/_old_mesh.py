"""Array-based old-edge queries without a whole-mesh ownership table."""

import numpy as np

from ._packed_boxes import PackedBoxes
from ._pattern_index import record_work


_EDGE_DTYPE = np.dtype([("a", np.int64), ("b", np.int64)])


def counted_edge_keys(elements):
    """Return sorted node pairs and the number of cells incident to each edge."""
    # Mesh connectivity uses nonnegative int32 node IDs. The high word sorts
    # by the first endpoint, including when the mesh uses the largest valid ID.
    first = np.asarray(elements, dtype=np.int64)
    second = np.roll(first, -1, axis=1)
    lo, hi = np.minimum(first, second), np.maximum(first, second)
    if lo.min(initial=0) < 0 or hi.max(initial=0) > np.iinfo(np.int32).max:
        pairs = np.column_stack((lo.ravel(), hi.ravel()))
        return np.unique(pairs, axis=0, return_counts=True)
    packed = (lo << 32) | hi
    keys, counts = np.unique(packed, return_counts=True)
    return np.column_stack((keys >> 32, keys & 0xffffffff)), counts


def old_edge_keys(elements, data, *, boundary_only=False):
    """Cache canonical edge pairs and the subset owned by exactly one cell."""
    if "old_edge_keys" not in data:
        keys, counts = counted_edge_keys(elements)
        data["old_edge_keys"] = keys
        data["old_boundary_edge_keys"] = keys[counts == 1]
    return data["old_boundary_edge_keys" if boundary_only else "old_edge_keys"]


def edge_membership(keys, sorted_keys):
    """Find canonical edge pairs in a sorted unique inventory, without sets."""
    query = np.ascontiguousarray(keys, dtype=np.int64).reshape(-1, 2).view(_EDGE_DTYPE).ravel()
    inventory = sorted_keys.view(_EDGE_DTYPE).ravel()
    if not len(inventory):
        return np.zeros(len(query), dtype=bool)
    positions = np.searchsorted(inventory, query)
    return (positions < len(inventory)) & (inventory[np.minimum(positions, len(inventory) - 1)] == query)


class OldPatternGeometry:
    """Broad-phase pairs for this transaction's current mesh and physical guides.

    Coordinates and connectivity are replaced together on a successful layer
    commit. Retain just the latest snapshot, shared across source boundaries.
    """
    def __init__(self, mesh, tol):
        record_work("old_snapshot_builds")
        self.nodes, self.elements, self.tol = mesh.nodes, mesh.elements, tol
        self.keys, counts = counted_edge_keys(mesh.elements)
        self.boundary = self.keys[counts == 1]
        xy = mesh.nodes[:, :2]
        cells, edges = xy[mesh.elements], xy[self.keys]
        self.cells = PackedBoxes(cells.min(axis=1), cells.max(axis=1))
        self.edges = PackedBoxes(edges.min(axis=1), edges.max(axis=1))
        self.certified = set()
        self._pairs = None

    def candidate_pairs(self, patterns):
        if self._pairs is not None:
            return self._pairs
        xy, tol = self.nodes[:, :2], self.tol
        # The old local-frame trees expand both the primitive and the query
        # by tol. Include rounding of both transformations and projection of
        # near-axis input onto its mean support. Exact local bounds follow.
        magnitude = max(np.max(np.abs(xy)), np.max(np.abs(patterns.lower)),
                        np.max(np.abs(patterns.upper)), tol)
        pad = 3 * tol + 64 * np.finfo(float).eps * magnitude
        ids = patterns.query(xy.min(axis=0), xy.max(axis=0), pad)
        pairs = {}
        for i in ids:
            line = patterns.lines[i]
            lower, upper = line.min(axis=0) - pad, line.max(axis=0) + pad
            rows = self.cells.query(lower, upper)
            if len(rows):
                pairs[int(i)] = rows, self.edges.query(lower, upper)
        self._pairs = pairs
        return pairs


def old_pattern_geometry(mesh, frame, tol):
    index = frame.index
    snapshot = index.old_snapshot
    if (snapshot is None or snapshot.nodes is not mesh.nodes
            or snapshot.elements is not mesh.elements or snapshot.tol != tol):
        index.old_snapshot = snapshot = OldPatternGeometry(mesh, tol)
    return snapshot


class FramedBoxes:
    """Query a world tree with the exact acceptance bounds of its local frame."""
    def __init__(self, tree, frame):
        self.tree = tree
        self.origin, self.scale = frame.origin, frame.scale
        self.lower = (tree.lower - frame.origin) / frame.scale - frame.tol
        self.upper = (tree.upper - frame.origin) / frame.scale + frame.tol
        self.pad = frame.padding

    def query(self, lower, upper):
        with np.errstate(over="ignore", invalid="ignore"):
            lo, hi = lower * self.scale, upper * self.scale
            pad = self.pad + 16 * np.finfo(float).eps * np.maximum(np.abs(lo), np.abs(hi))
            lo, hi = lo + self.origin - pad, hi + self.origin + pad
        if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
            candidates = self.tree.query(lo, hi)
        else:
            candidates = np.arange(len(self.lower))
        if not len(candidates):
            return candidates
        intersects = np.all((self.upper[candidates] >= lower) & (self.lower[candidates] <= upper), axis=1)
        return candidates[intersects]
