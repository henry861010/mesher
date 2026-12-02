"""Packed XY bounding boxes for batched queries during mesh validation."""

import math

import numpy as np


class PackedBoxes:
    """Sort-tile-recursive packing with inclusive bounds and original primitive IDs."""

    _WIDTH = 16

    @classmethod
    def from_vertices(cls, coordinates, tol=0.):
        """Bound edges or Quad4s across primitives, keeping the XY pairs together."""
        first, second, *remaining = np.moveaxis(coordinates, 1, 0)
        lower, upper = np.minimum(first, second), np.maximum(first, second)
        for vertex in remaining:
            np.minimum(lower, vertex, out=lower)
            np.maximum(upper, vertex, out=upper)
        return cls(lower, upper, tol)

    def __init__(self, lower, upper, tol=0.):
        self.lower = np.asarray(lower).reshape(-1, 2) - tol
        self.upper = np.asarray(upper).reshape(-1, 2) + tol
        size = len(self.lower)
        # Sort vertical slices by Y, then group consecutive IDs into leaves.
        # Each level packs consecutive children in groups of the same width.
        centers = 0.5 * self.lower + 0.5 * self.upper
        order = np.argsort(centers[:, 0], kind="stable")
        slice_width = self._WIDTH * max(1, math.ceil(math.sqrt(size / self._WIDTH)))
        full = size - size % slice_width
        slices = order[:full].reshape(-1, slice_width)
        by_y = np.argsort(centers[slices, 1], axis=1, kind="stable")
        tail = order[full:]
        self._ids = np.concatenate((np.take_along_axis(slices, by_y, axis=1).ravel(),
                                   tail[np.argsort(centers[tail, 1], kind="stable")]))
        low, high = self.lower[self._ids], self.upper[self._ids]
        self._levels = [(low, high)]
        while len(low) > self._WIDTH:
            children = np.arange(0, len(low), self._WIDTH)
            low = np.minimum.reduceat(low, children, axis=0)
            high = np.maximum.reduceat(high, children, axis=0)
            self._levels.append((low, high))

    def _pairs(self, lower, upper):
        """Return sorted (query, primitive) pairs, or request a smaller batch."""
        rows = np.arange(len(lower))
        parents = np.zeros(len(rows), dtype=np.intp)
        offsets = np.arange(self._WIDTH)
        for low, high in reversed(self._levels):
            if len(rows) > 32768 and len(lower) > 1:
                return None
            children = (parents[:, None] * self._WIDTH + offsets).ravel()
            rows = np.repeat(rows, self._WIDTH)
            valid = children < len(low)
            children, rows = children[valid], rows[valid]
            hit = ((high[children, 0] >= lower[rows, 0]) & (low[children, 0] <= upper[rows, 0])
                   & (high[children, 1] >= lower[rows, 1]) & (low[children, 1] <= upper[rows, 1]))
            parents, rows = children[hit], rows[hit]
        ids = self._ids[parents]
        order = np.lexsort((ids, rows))
        return rows[order], ids[order]

    def batches(self, lower, upper):
        """Yield ordered pairs in bounded batches, including touching boxes."""
        start = 0
        while start < len(lower):
            stop = min(start + 256, len(lower))
            while True:
                result = self._pairs(lower[start:stop], upper[start:stop])
                if result is not None:
                    break
                stop = start + (stop - start) // 2
            rows, ids = result
            yield rows + start, ids
            start = stop

    def query(self, lower, upper):
        if len(self._ids) <= 512:
            return np.flatnonzero((self.upper[:, 0] >= lower[0]) & (self.lower[:, 0] <= upper[0])
                                  & (self.upper[:, 1] >= lower[1]) & (self.lower[:, 1] <= upper[1]))
        return self._pairs(np.asarray(lower)[None, :], np.asarray(upper)[None, :])[1]

    def query_many(self, lower, upper):
        """Yield ordered hits per query, including an empty array for misses."""
        next_row = 0
        empty = self._ids[:0]
        for rows, ids in self.batches(lower, upper):
            if not len(rows):
                continue
            last = int(rows[-1]) + 1
            offsets = rows.searchsorted(np.arange(next_row, last + 1))
            for start, stop in zip(offsets, offsets[1:]):
                yield ids[start:stop]
            next_row = last
        for _ in range(next_row, len(lower)):
            yield empty
