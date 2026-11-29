"""Fixed support identities and indexed checks of the returned constraints."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.segment_coverage import Segment, missing_constraint
from ._types import ImprintLineError


def _closed_spans(domain, axis, coordinate):
    """Include collinear exterior edges, which visibility intervals exclude."""
    spans = [(i.start, i.end) for i in domain.intervals(axis, coordinate)]
    outline = domain.loops[0]
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        if a[1 - axis] == b[1 - axis] == coordinate:
            spans.append(tuple(sorted((float(a[axis]), float(b[axis])))))
        elif a[axis] == b[axis] and min(a[1 - axis], b[1 - axis]) <= coordinate <= max(a[1 - axis], b[1 - axis]):
            spans.append((float(a[axis]), float(a[axis])))
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def symmetry_segments(domain):
    for axis in (0, 1):
        fixed = 1 - axis
        if domain.bounds[fixed] <= 0 <= domain.bounds[fixed + 2]:
            for lo, hi in _closed_spans(domain, axis, 0.):
                if lo < hi:
                    segment = np.zeros((2, 2))
                    segment[:, axis] = (lo, hi)
                    yield segment


def on_outline(edges, outline):
    """Identify complete mesh edges lying on the orthogonal exterior."""
    accepted = np.zeros(len(edges), dtype=bool)
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        fixed = 0 if a[0] == b[0] else 1
        varying = 1 - fixed
        accepted |= (np.all(edges[:, :, fixed] == a[fixed], axis=1)
                     & np.all(edges[:, :, varying] >= min(a[varying], b[varying]), axis=1)
                     & np.all(edges[:, :, varying] <= max(a[varying], b[varying]), axis=1))
    return accepted


@dataclass(frozen=True)
class Constraints:
    supports: tuple[np.ndarray, np.ndarray]
    segments: tuple[Segment, ...]

    @classmethod
    def capture(cls, domain, bands, cores, patterns):
        levels = [set(map(float, domain.loops[0][:, a])) for a in (0, 1)]
        segments = []
        for core in cores:
            for axis in (0, 1):
                levels[axis].update((core[axis], core[axis + 2]))
        for band in bands:
            levels[1 - band.axis].update(map(float, band.coordinates))
            segments.extend(Segment(band.axis, float(v), band.start, band.end,
                                    "line_pairs", band.sources[0]) for v in band.coordinates)
        for index, p in enumerate(patterns):
            for axis in (0, 1):
                levels[axis].update(map(float, p[:, axis]))
            axis = int(p[0, 0] == p[1, 0])
            coordinate = float(p[0, 1 - axis])
            start, end = sorted(map(float, p[:, axis]))
            source_index = patterns.source_indices[index]
            if source_index is None:
                # Implicit axes were already clipped to the normalized domain.
                segments.append(Segment(axis, coordinate, start, end, "symmetry_axes", 1 - axis))
                continue
            for lo, hi in _closed_spans(domain, axis, coordinate):
                low, high = max(lo, start), min(hi, end)
                if low <= high:
                    segments.append(Segment(axis, coordinate, low, high, "pattern_lines", source_index))
        supports = tuple(np.array(sorted(values)) for values in levels)
        for values in supports:
            values.setflags(write=False)
        return cls(supports, tuple(segments))

    def align_generated(self, axis, values, tolerance):
        """Only generated coordinates may move to a nearby fixed identity."""
        result = np.array(values, dtype=float, copy=True)
        fixed = self.supports[axis]
        if not len(fixed):
            return result
        positions = np.searchsorted(fixed, result)
        left = fixed[np.maximum(0, positions - 1)]
        right = fixed[np.minimum(len(fixed) - 1, positions)]
        closest = np.where(abs(result - left) <= abs(result - right), left, right)
        return np.where(abs(result - closest) <= tolerance, closest, result)

    def validate(self, mesh, edges):
        problem = missing_constraint(mesh, edges, self.segments)
        if problem is not None:
            self._fail(*problem)

    @staticmethod
    def _fail(segment, message):
        raise ImprintLineError(message, code="constraint_not_preserved", stage="validation",
                               source=segment.source, source_index=segment.index,
                               axis=segment.axis, coordinate=segment.coordinate,
                               interval=(segment.start, segment.end))
