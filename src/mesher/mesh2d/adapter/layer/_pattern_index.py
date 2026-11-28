"""Spatial candidates for finite guides. IDs always refer to the input snapshot."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property

import numpy as np

from ._geometry import BoxIndex
from ._patterns import AxisPattern, PATTERN_RANGE_LIMIT, union_patterns

_metrics = ContextVar("adapter_pattern_metrics", default=None)


@contextmanager
def measure_pattern_work():
    """Collect deterministic search work for tests and benchmarks."""
    counts = Counter()
    token = _metrics.set(counts)
    try:
        yield counts
    finally:
        _metrics.reset(token)


def record_work(kind, count=1):
    metrics = _metrics.get()
    if metrics is not None:
        metrics[kind] += count


class PatternIndex:
    """One immutable geometry version in its native coordinate system."""

    def __init__(self, lines):
        self.lines = np.array(lines, dtype=float, copy=True).reshape(-1, 2, 2)
        self.lines.setflags(write=False)
        with np.errstate(over="ignore", invalid="ignore"):
            delta = np.abs(self.lines[:, 1] - self.lines[:, 0])
        self.axes = delta.argmax(axis=1)
        self.lower = self.lines.min(axis=(0, 1), initial=np.inf)
        self.upper = self.lines.max(axis=(0, 1), initial=-np.inf)
        self._exact_axes = bool(np.all(delta.min(axis=1) == 0))
        lengths = delta.max(axis=1)
        self._shortest = lengths.min(initial=np.inf)
        self._longest = lengths.max(initial=0.)
        self._parallel_trees = {}
        self._merged = None
        self.old_snapshot = None
        record_work("index_versions")

    def __len__(self):
        return len(self.lines)

    @classmethod
    def of(cls, lines):
        return lines if isinstance(lines, cls) else cls(lines)

    @cached_property
    def _segments(self):
        record_work("segment_trees")
        return BoxIndex(self.lines.min(axis=1), self.lines.max(axis=1))

    @cached_property
    def _ends(self):
        points = self.lines.reshape(-1, 2)
        return BoxIndex(points, points)

    def query(self, lower, upper, tol=0., *, endpoints=False):
        if not len(self):
            return np.empty(0, dtype=np.intp)
        tree = self._ends if endpoints else self._segments
        ids = tree.query(np.asarray(lower) - tol, np.asarray(upper) + tol, stats=_metrics.get())
        record_work("endpoint_hits" if endpoints else "segment_hits", len(ids))
        return ids

    def regional_lines(self, outline, tol):
        # A malformed remote input still belongs to the generator's global
        # input-validation pass and must keep its original error index.
        if not self._exact_axes or self._shortest <= tol:
            return self.lines
        points = np.asarray(outline)
        return self.lines[self.query(points.min(axis=0), points.max(axis=0), tol)]

    @classmethod
    def region_snapshot(cls, lines, outline, tol):
        """Index the regional part of a newly canonicalized constraint version.

        A trial cap can change support identities, so selection happens after
        canonicalization. Keep invalid rows for the generator's ordered errors.
        """
        valid = np.count_nonzero(lines[:, 0] == lines[:, 1], axis=1) == 1
        if not np.all(valid):
            ids = np.arange(len(lines))
        else:
            lower, upper = outline.min(axis=0) - tol, outline.max(axis=0) + tol
            ids = np.flatnonzero(np.all((lines.max(axis=1) >= lower)
                                        & (lines.min(axis=1) <= upper), axis=1))
        return cls(lines[ids]), ids

    def parallel(self, start, end, sign, reach, tol):
        axis = int(np.argmax(np.abs(np.subtract(end, start))))
        lower, upper = np.minimum(start, end).astype(float), np.maximum(start, end).astype(float)
        normal = 1 - axis
        if sign > 0:
            upper[normal] += reach
        else:
            lower[normal] -= reach
        if axis not in self._parallel_trees:
            rows = np.flatnonzero(self.axes == axis)
            lines = self.lines[rows]
            tree = BoxIndex(lines.min(axis=1), lines.max(axis=1))
            self._parallel_trees[axis] = rows, tree
        rows, tree = self._parallel_trees[axis]
        ids = rows[tree.query(lower - tol, upper + tol, stats=_metrics.get())]
        record_work("parallel_hits", len(ids))
        return ids

    def outward(self, start, end, sign, reach, skip, tol):
        """Bound visible candidates, extending the horizon for chained short gaps."""
        axis = int(np.argmax(np.abs(np.subtract(end, start))))
        normal = 1 - axis
        support = start[normal]
        if not skip or not np.isfinite(reach):
            return self.parallel(start, end, sign, reach, tol)

        cursor, horizon, last_skip = 0., reach, 0.
        batches = []
        while True:
            # Search only the newly reachable strip. A long chain of skipped
            # guides must not rescan its entire prefix at each restart.
            first, last = np.array(start, dtype=float), np.array(end, dtype=float)
            first[normal] += sign * cursor
            last[normal] += sign * cursor
            ids = self.parallel(first, last, sign, horizon - cursor, tol)
            batches.append(ids)
            levels = sign * ((self.lines[ids, 0, normal] - support) * .5
                             + (self.lines[ids, 1, normal] - support) * .5)
            for offset in np.unique(levels[levels > last_skip]):
                if offset - last_skip > min(reach, skip) + 2 * tol:
                    break
                last_skip = offset
            if last_skip + reach <= horizon or not len(ids):
                return batches[0] if len(batches) == 1 else np.unique(np.concatenate(batches))
            cursor, horizon = horizon, last_skip + reach

    def frame_safe(self, origin, scale, tol):
        """Fast sufficient proof of the existing source-relative input contract."""
        if not len(self):
            return True
        if not self._exact_axes:
            return False
        with np.errstate(over="ignore", invalid="ignore"):
            extent = max(np.max(np.abs((self.lower - origin) / scale)),
                         np.max(np.abs((self.upper - origin) / scale)))
            pad = 32 * np.finfo(float).eps * max(1., extent)
            return (extent + pad < PATTERN_RANGE_LIMIT - 1
                    and self._longest / scale + pad < PATTERN_RANGE_LIMIT
                    and self._shortest / scale - pad > tol)

    @cached_property
    def _ordinates(self):
        return tuple(np.unique(self.lines[:, :, a]) for a in (0, 1))

    @cached_property
    def _min_separation(self):
        # If every distinct ordinate is well separated, the same supports and
        # connected intervals merge under every admissible local translation.
        with np.errstate(over="ignore"):
            return min(np.diff(levels).min(initial=np.inf) for levels in self._ordinates)

    def canonical_candidates(self, points, tol, reach=0.):
        """Local physical rows when omitted supports provably cannot change snapping.

        A distant endpoint can change an X or Y representative anywhere. Only
        omit lines if their scalar supports and all introduced coordinates are
        isolated or identical. Ambiguous cases retain the original global pass.
        """
        if not len(self) or not self._exact_axes or self._shortest <= tol:
            return None
        extent = max(np.max(np.abs(self.lower)), np.max(np.abs(self.upper)))
        if 4 * abs(np.spacing(extent)) > tol or self._min_separation <= 2 * tol:
            return None
        points = np.asarray(points).reshape(-1, 2)
        for axis, levels in enumerate(self._ordinates):
            values = np.unique(points[:, axis])
            positions = np.searchsorted(levels, values)
            for neighbor in (np.maximum(0, positions-1), np.minimum(positions, len(levels)-1)):
                gap = np.abs(values - levels[neighbor])
                if np.any((gap > 0.) & (gap <= 2 * tol)):
                    return None
        ids = self.query(points.min(axis=0), points.max(axis=0), reach + 2 * tol)
        return ids if len(ids) < len(self) else None

    def canonical_region(self, points, tol, reach, construct):
        ids = self.canonical_candidates(points, tol, reach)
        if ids is not None:
            try:
                return construct(self.lines[ids])
            except ValueError:
                # Reproduce ordered diagnostics, including generated guide IDs.
                pass
        return construct(self.lines)

    def merged(self):
        if self._merged is None:
            records = union_patterns([AxisPattern.from_points(p, (i,))
                                      for i, p in enumerate(self.lines)], 0.)
            self._merged = (PatternIndex([p.points for p in records]), records)
        return self._merged


class PatternFrame:
    """Exact source-frame records, indexed by conservative world-space bounds."""

    def __init__(self, index, origin, scale, tol, normalized=None):
        self.index, self.origin, self.scale, self.tol = index, origin, scale, tol
        self.normalized = normalized
        self._merged_local = None
        magnitude = max(np.max(np.abs(origin)), scale)
        self.padding = tol * scale + 32 * np.finfo(float).eps * magnitude
        # Certifying a union involves the entire dataset. Candidate windows
        # depend only on their frame and bounds, even at the tolerance limit.
        self.merge_padding = self.padding
        if len(index):
            extent = max(np.max(np.abs(index.lower)), np.max(np.abs(index.upper)))
            self.merge_padding = max(self.padding, tol * scale + 32 * np.finfo(float).eps * extent)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if self.normalized is not None:
            return AxisPattern.from_points(self.normalized[i], (int(i),))
        return AxisPattern.from_points((self.index.lines[i] - self.origin) / self.scale, (int(i),))

    def bounds(self, points):
        points = np.asarray(points)[..., :2].reshape(-1, 2)
        low, high = points.min(axis=0) * self.scale, points.max(axis=0) * self.scale
        return (low + self.origin - 8 * np.spacing(np.abs(low)),
                high + self.origin + 8 * np.spacing(np.abs(high)))

    def nearby(self, points, *, extra=0.):
        ids = self.index.query(*self.bounds(points), self.padding + extra * self.scale)
        return [self[i] for i in ids]

    def anchors(self, points):
        # Normalizing a slightly tilted guide moves its endpoint to the mean
        # support by up to half a tolerance in addition to the contact radius.
        pad = self.padding + (self.tol * self.scale if self.normalized is not None else 0.)
        ids = self.index.query(*self.bounds(points), pad, endpoints=True)
        # Local normalization orients each guide from low to high, including
        # reversed inputs. Preserve the original anchor precedence.
        result = []
        if len(ids):
            guides, first = np.unique(ids // 2, return_index=True)
            for i, hits in zip(guides, np.split(ids % 2, first[1:])):
                p = self[i]
                if len(hits) == 2:
                    result.extend(p.points)
                else:
                    line = self.index.lines[i, :, p.axis]
                    endpoint = int(hits[0]) ^ int(line[1] < line[0])
                    result.append(p.point(p.hi if endpoint else p.lo))
        return np.asarray(result).reshape(-1, 2)

    def merged_near(self, points):
        if not len(self):
            return []
        if self.normalized is None and self.index._min_separation > 4 * self.merge_padding:
            index, records = self.index.merged()
            ids = index.query(*self.bounds(points), self.padding)
            return [AxisPattern.from_points((index.lines[i] - self.origin) / self.scale, records[i].ids)
                    for i in ids]
        # Close supports can merge differently after rounding in each frame.
        if self._merged_local is None:
            records = union_patterns(self, self.tol)
            self._merged_local = PatternIndex([p.points for p in records]), records
        index, records = self._merged_local
        points = np.asarray(points)[:, :2]
        ids = index.query(points.min(axis=0), points.max(axis=0), self.tol)
        return [records[i] for i in ids]
