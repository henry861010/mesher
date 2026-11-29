"""Visible axis supports and bounded, noncrossing piecewise-linear grid lines."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
import heapq
import math

from ..utils.segment_coverage import Segment
from ._holed_geometry import Interval
from .holed_rectilinear import _Cut


@dataclass(eq=False)
class Track:
    axis: int
    interval: Interval
    levels: tuple
    runs: tuple  # (first, last, fixed transverse coordinate), in along-axis order

    children: tuple = ()

    def __post_init__(self):
        self.starts = tuple(run[0] for run in self.runs)

    @property
    def coordinate(self):
        return self.levels[0]

    def value(self, position):
        if len(self.levels) == 1:
            return self.coordinate
        i = bisect_right(self.starts, position) - 1
        if i < 0:
            return self.runs[0][2]
        _, end, level = self.runs[i]
        if position <= end or i + 1 == len(self.runs):
            return level
        start, _, following = self.runs[i + 1]
        return level + (following - level) * ((position - end) / (start - end))


def _compact(runs):
    result = []
    for begin, end, value in runs:
        if result and value == result[-1][2] and begin <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end), value)
        else:
            result.append((begin, end, value))
    return tuple(result)


class Supports:
    def __init__(self, domain, patterns):
        self.domain = domain
        self.anchors = set()
        self.segments = []
        self.interior = []
        self.raw = defaultdict(set)
        self.fixed = [sorted({p[1-axis] for loop in domain.loops for p in loop})
                      for axis in range(2)]
        self.sections = {}
        for loop in domain.loops:
            for vertex in loop:
                self.anchor(tuple(vertex))
        for index, (p, q) in enumerate(patterns):
            axis = int(p[0] == q[0])
            c, lo, hi = map(float, (p[1-axis], p[axis], q[axis]))
            for interval in self.overlaps(axis, c, lo, hi):
                a, b = max(lo, interval.start), min(hi, interval.end)
                if a < b:
                    self.raw[axis, interval, c].add((a, b, c))
                    self.interior.append((axis, c, a, b))
                self.retain(axis, c, a, b, index)
            for start, end, _ in domain.boundary_spans(axis, c, lo, hi):
                a, b = max(lo, start), min(hi, end)
                if a <= b:
                    self.retain(axis, c, a, b, index)

    def overlaps(self, axis, coordinate, lo, hi):
        key = (axis, coordinate)
        if key not in self.sections:
            intervals = self.domain.intervals(axis, coordinate)
            self.sections[key] = intervals, [i.end for i in intervals]
        intervals, ends = self.sections[key]
        for j in range(bisect_left(ends, lo), len(intervals)):
            if intervals[j].start > hi:
                break
            yield intervals[j]

    def anchor(self, point):
        if point in self.anchors:
            return
        self.anchors.add(point)
        for axis in range(2):
            along, level = point[axis], point[1-axis]
            for interval in self.overlaps(axis, level, along, along):
                self.raw[axis, interval, level].add((along, along, level))

    def retain(self, axis, level, a, b, index):
        self.segments.append(Segment(axis, level, a, b, "pattern_lines", index))
        for v in (a, b):
            self.anchor((v, level) if axis == 0 else (level, v))

    def groups(self):
        buckets = defaultdict(list)
        for (axis, interval, level), runs in self.raw.items():
            fixed = self.fixed[axis]
            i = bisect_left(fixed, level)
            locked = i < len(fixed) and fixed[i] == level
            track = Track(axis, interval, (level,), _compact(sorted(runs)))
            buckets[axis, interval, i, locked].append(track)
        return [sorted(group, key=lambda line: line.coordinate) for group in buckets.values()]


def guard_crossings(segments, budget):
    """Strict interior intersections are a lower bound on Quad4 count (Euler)."""
    by_axis = [defaultdict(list), defaultdict(list)]
    for axis, c, a, b in segments:
        by_axis[axis][c].append((a, b))
    if len(by_axis[0]) * len(by_axis[1]) <= budget.limit:
        return
    levels = sorted(by_axis[0])
    events = []
    for axis, supports in enumerate(by_axis):
        for c, spans in supports.items():
            # Tangent boundary contacts separate open intervals. Overlapping
            # input segments count as one crossing on this support.
            merged = []
            for a, b in sorted(spans):
                if merged and a < merged[-1][1]:
                    merged[-1] = merged[-1][0], max(b, merged[-1][1])
                else:
                    merged.append((a, b))
            for a, b in merged:
                if axis:
                    events.append((c, 1, bisect_right(levels, a), bisect_left(levels, b)))
                else:
                    j = bisect_left(levels, c) + 1
                    events.extend(((a, 2, j, 1), (b, 0, j, -1)))
    tree = [0] * (len(levels) + 1)

    def prefix(i):
        count = 0
        while i:
            count += tree[i]
            i -= i & -i
        return count

    crossings = 0
    for _, kind, i, value in sorted(events):
        if kind == 1:
            crossings += prefix(value) - prefix(i)
            budget.check(crossings, "mandatory_crossings")
        else:
            while i < len(tree):
                tree[i] += value
                i += i & -i


def _join(left, right, distance, slope):
    if right.levels[-1] - left.coordinate >= distance:
        return None
    # The two sets of constraints are already ordered; scan the linear merge.
    runs = tuple(heapq.merge(left.runs, right.runs))
    steepest = 0.
    for (_, end, y), (begin, _, next_y) in zip(runs, runs[1:]):
        if y == next_y:
            continue
        gap = begin - end
        if gap <= 0:
            return None
        gradient = abs(next_y - y) / gap
        if gradient > slope and not math.isclose(gradient, slope, rel_tol=2e-15):
            return None
        steepest = max(steepest, gradient)
    return Track(left.axis, left.interval, left.levels + right.levels, runs, (left, right)), steepest


def plan_groups(buckets, distance, slope, stats):
    """Only adjacent bands can merge without crossing another grid line."""
    result = []
    for bucket in buckets:
        if len(bucket) == 1 or not slope or not distance:
            result.extend(bucket)
            continue
        lines = dict(enumerate(bucket))
        previous = {j: j-1 for j in lines}
        following = {j: j+1 for j in lines}
        proposals = []

        def propose(i, j):
            if i not in lines or j not in lines:
                return
            a, b = lines[i], lines[j]
            if b.levels[-1] - a.coordinate >= distance:
                return
            stats["candidate_comparisons"] += 1
            trial = _join(a, b, distance, slope)
            if trial:
                line, gradient = trial
                heapq.heappush(proposals, (gradient, len(line.levels), i, j, len(a.levels),
                                           len(b.levels), line))

        for i in range(len(bucket)-1):
            propose(i, i+1)
        while proposals:
            _, _, i, j, ni, nj, merged = heapq.heappop(proposals)
            if j not in lines or i not in lines or len(lines[i].levels) != ni or len(lines[j].levels) != nj:
                continue
            lines[i] = merged
            del lines[j]
            after = following[j]
            following[i] = after
            previous[after] = i
            propose(previous[i], i)
            propose(i, after)
        result.extend(lines.values())
    return result


class AdjustmentConflict(ValueError):
    """A mapped constraint that can be recovered by undoing nearby merges."""

    def __init__(self, message, lower, upper):
        super().__init__(message)
        self.lower, self.upper = lower, upper


class Layout:
    def __init__(self, tracks):
        self.tracks = sorted(tracks, key=lambda t: (t.axis, t.coordinate, t.interval.start))
        self.cuts = [_Cut(t.axis, t.coordinate, t.interval, "pattern") for t in self.tracks]
        self.by_support = defaultdict(list)
        for track in self.tracks:
            self.by_support[track.axis, track.coordinate].append(track)
        self.raw_supports = defaultdict(list)
        for t in self.tracks:
            for level in t.levels:
                self.raw_supports[t.axis, level].append(t)
        for group in self.raw_supports.values():
            group.sort(key=lambda t: t.interval.start)
        self.raw_ends = {key: [t.interval.end for t in group]
                         for key, group in self.raw_supports.items()}
        self.ends = {key: [t.interval.end for t in group] for key, group in self.by_support.items()}

    def at(self, axis, coordinate, position):
        key = axis, coordinate
        group = self.by_support.get(key)
        if group:
            i = bisect_left(self.ends[key], position)
            if i < len(group) and group[i].interval.start <= position:
                return group[i]
        return None

    def touching(self, lower, upper):
        return {t for t in self.tracks if len(t.levels) > 1
                and t.coordinate <= upper[1-t.axis] and t.levels[-1] >= lower[1-t.axis]
                and t.interval.start <= upper[t.axis] and t.interval.end >= lower[t.axis]}

    def fixed_nodes(self, anchors):
        fixed = {}
        for anchor in anchors:
            logical = list(anchor)
            for axis in range(2):
                c, p = anchor[1-axis], anchor[axis]
                key = axis, c
                group = self.raw_supports.get(key)
                if group:
                    i = bisect_left(self.raw_ends[key], p)
                    if i < len(group) and group[i].interval.start <= p:
                        logical[1-axis] = group[i].coordinate
            key = tuple(logical)
            if key in fixed and fixed[key] != anchor:
                other = fixed[key]
                raise AdjustmentConflict("adjustment would identify distinct mandatory anchors",
                                         tuple(map(min, zip(other, anchor))),
                                         tuple(map(max, zip(other, anchor))))
            fixed[key] = anchor
        return fixed

    def map(self, x, y):
        h, v = self.at(0, y, x), self.at(1, x, y)
        if h is None or len(h.levels) == 1:
            return (v.value(y) if v else x), y
        if v is None or len(v.levels) == 1:
            return x, h.value(x)
        # x - v(h(x)) is strictly increasing for slopes < 1. Bisect
        # until the root is exact or bracketed by adjacent floating values.
        lo, hi = v.levels[0], v.levels[-1]
        while True:
            mid = lo + (hi-lo) / 2
            height = h.value(mid)
            mapped = v.value(height)
            if mapped == mid or mid == lo or mid == hi:
                return mapped, h.value(mapped)
            if mapped < mid:
                hi = mid
            else:
                lo = mid


def competing_groups(left, right, originals, distance, slope, rejected, stats):
    """Shift the boundary between contiguous groups while all pins still fit.

    Once an entering support conflicts with the receiving group, adding more
    supports on that side cannot restore feasibility.
    """
    def remainder(line, keep):
        if len(keep) == 1:
            return originals[line.axis, line.interval, keep[0]]
        values = set(keep)
        return Track(line.axis, line.interval, keep,
                     tuple(run for run in line.runs if run[2] in values))

    if not slope or not distance:
        return
    if right.levels[-1] - left.coordinate < distance:
        signature = left.axis, left.interval, left.levels + right.levels
        if signature not in rejected:
            stats["candidate_comparisons"] += 1
            whole = _join(left, right, distance, slope)
            if whole:
                yield (whole[0],)
    for donor, receiver, from_left in ((left, right, True), (right, left, False)):
        levels = donor.levels
        while len(levels) > 1:
            if from_left:
                levels, level = levels[:-1], levels[-1]
            else:
                level, levels = levels[0], levels[1:]
            entering = originals[donor.axis, donor.interval, level]
            if max(entering.levels[-1], receiver.levels[-1]) - min(entering.coordinate, receiver.coordinate) >= distance:
                break
            stats["candidate_comparisons"] += 1
            trial = (_join(entering, receiver, distance, slope) if from_left
                     else _join(receiver, entering, distance, slope))
            if trial is None:
                break
            receiver = trial[0]
            other = remainder(donor, levels)
            yield (other, receiver) if from_left else (receiver, other)
