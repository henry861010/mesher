"""Local alignment of finite boundary sides and fixed pattern runs.

The orthogonal sweep works in a logical domain. Every finite constraint in it
retains its physical coordinates. In particular a single logical row can be
horizontal at different heights in the material intervals on opposite sides
of a hole.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ._adjust_tracks import Layout, Supports, Track, _compact, plan_groups
from ._holed_geometry import OrthogonalDomain, _AABBIndex


class BoundaryConflict(ValueError):
    def __init__(self, message, bounds=None, *, regions=()):
        super().__init__(message)
        self.regions = tuple(sorted(set(regions))) if regions else ((bounds,) if bounds else ())
        self.bounds = self.regions[0] if self.regions else None


def _xy(axis, position, level):
    return (position, level) if axis == 0 else (level, position)


def _bounds(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


@dataclass(frozen=True, order=True)
class Run:
    axis: int
    level: float
    start: float
    end: float
    # Outer contour has owner zero; interior patterns have no owner.
    owners: tuple


@dataclass(frozen=True)
class BoundaryJoin:
    first: Run
    second: Run

    @property
    def axis(self):
        return self.first.axis

    @property
    def gradient(self):
        return abs(self.first.level - self.second.level) / (self.second.start - self.first.end)

    @property
    def ports(self):
        return ((self.first, 1), (self.second, -1))

    @property
    def gap_bounds(self):
        return _bounds(_xy(self.axis, self.first.end, self.first.level),
                       _xy(self.axis, self.second.start, self.second.level))

    @property
    def bounds(self):
        return _bounds(_xy(self.axis, self.first.start, self.first.level),
                       _xy(self.axis, self.second.end, self.second.level))


def _finite_runs(domain, supports):
    raw = defaultdict(list)
    boundaries = []
    for owner, loop in enumerate(domain.loops):
        for a, b in zip(loop, np.roll(loop, -1, axis=0)):
            axis = int(a[0] == b[0])
            start, end = sorted((float(a[axis]), float(b[axis])))
            level = float(a[1 - axis])
            raw[axis, level].append((start, end, owner))
            boundaries.append((axis, level, start, end))
            for point in (a, b):
                # Keep perpendicular ports on user-supplied collinear nodes.
                raw[1 - axis, point[axis]].append((point[1 - axis], point[1 - axis], owner))
    for s in supports.segments:
        raw[s.axis, s.coordinate].append((s.start, s.end, -1))
    # A perpendicular support of a pattern endpoint can also terminate a
    # diagonal. Collinear pins have to move with their whole finite side.
    for p in supports.anchors:
        for axis in range(2):
            raw[axis, p[1 - axis]].append((p[axis], p[axis], -1))
    levels = [{}, {}]
    for (axis, level), intervals in raw.items():
        fixed = []
        ordered = iter(sorted(intervals))
        lo, hi, first_owner = next(ordered)
        owners = {first_owner} if first_owner >= 0 else set()
        for a, b, owner in ordered:
            if a > hi:
                fixed.append(Run(axis, level, lo, hi, tuple(sorted(owners))))
                lo, hi = a, b
                owners = set()
            else:
                hi = max(hi, b)
            if owner >= 0:
                owners.add(owner)
        fixed.append(Run(axis, level, lo, hi, tuple(sorted(owners))))
        levels[axis][level] = (fixed, [r.start for r in fixed], [r.end for r in fixed])
    return levels, boundaries


def _crosses(join, axis, level, lo, hi):
    """Test open diagonal against a closed axis-aligned segment in its box."""
    a, b = join.first, join.second
    if axis == join.axis:
        if not min(a.level, b.level) < level < max(a.level, b.level):
            return False
        along = a.end + (b.start - a.end) * ((level - a.level) / (b.level - a.level))
        return lo <= along <= hi
    if not a.end < level < b.start:
        return False
    height = a.level + (b.level - a.level) * ((level - a.end) / (b.start - a.end))
    return lo <= height <= hi


def _stations(runs, endpoint):
    stations = defaultdict(list)
    for r in runs:
        stations[getattr(r, endpoint)].append(r)
    positions = sorted(stations)
    entries = []
    for pos in positions:
        ordered = sorted(stations[pos], key=lambda r: r.level)
        entries.append(([r.level for r in ordered], ordered))
    return positions, entries


def _within_window(sections, heights, transverse, stations, port, stop, forward, visible):
    """Visit the frontier of visible endpoints inside one oriented rectangle.

    At increasing longitudinal gap, an endpoint with a greater or equal
    slope also has a greater or equal transverse offset. A feasible closer
    endpoint screens only those candidates. A longer, shallower connection
    remains an alternative. A blocked endpoint screens none.
    """
    first, last = transverse
    positions, entries = stations
    base = port.end if forward else port.start
    if forward:
        lo, hi = bisect_right(positions, base), bisect_right(positions, stop)
    else:
        lo, hi = bisect_left(positions, stop), bisect_left(positions, base)
    increasing = port.level < heights[first]

    def nearest(group):
        runs, starts, ends = group
        if forward:
            i = bisect_right(starts, base)
            return runs[i] if i < len(runs) and runs[i].start <= stop else None
        i = bisect_left(ends, base) - 1
        return runs[i] if i >= 0 and runs[i].end >= stop else None

    def join(r):
        return BoundaryJoin(port, r) if forward else BoundaryJoin(r, port)

    if hi - lo < last - first:
        best_slope = math.inf
        for k in (range(lo, hi) if forward else range(hi - 1, lo - 1, -1)):
            levels, runs = entries[k]
            begin = bisect_left(levels, heights[first])
            end = bisect_right(levels, heights[last - 1])
            for i in (range(begin, end) if increasing else range(end - 1, begin - 1, -1)):
                offset = abs(levels[i] - port.level)
                gradient = offset / abs(positions[k] - base)
                if gradient >= best_slope:
                    break
                r = runs[i]
                if nearest(sections[r.level]) is r and visible(join(r)):
                    best_slope = gradient
                    break
        return

    # Fewer transverse levels than endpoint stations: find one candidate
    # per level with binary searches, then sweep them in the same gap order.
    candidates = []
    for i in range(first, last):
        r = nearest(sections[heights[i]])
        if r is not None:
            trial = join(r)
            candidates.append((trial.second.start - trial.first.end, trial.gradient, r))
    best_slope = math.inf
    for _, gradient, r in sorted(candidates):
        if gradient < best_slope and visible(join(r)):
            best_slope = gradient


def _nearby_pairs(axis, sections, distance, domain, walls, boundaries, visible):
    """Find material-visible neighbors on both sides of each hole port."""
    heights = sorted(sections)
    all_runs = [r for runs, _, _ in sections.values() for r in runs]
    heads, tails = _stations(all_runs, "start"), _stations(all_runs, "end")
    xmin, xmax = domain.bounds[axis], domain.bounds[axis + 2]
    for i, height in enumerate(heights):
        base, starts, ends = sections[height]
        sides = [(k, r) for k, r in enumerate(base) if r.owners and 0 not in r.owners]
        if not sides:
            continue
        crossing = [boundaries[k] for k in walls.query(_bounds(_xy(axis, xmin, height),
                                                               _xy(axis, xmax, height)))
                    if boundaries[k][0] != axis]
        lower = bisect_left(heights, height - distance)
        upper = bisect_right(heights, height + distance)
        for first, last in ((lower, i), (i + 1, upper)):
            if first == last:
                continue
            ymin, ymax = min(height, heights[first]), max(height, heights[last - 1])
            # A wall spanning this entire transverse window blocks every
            # connector through it. A pin on the source's row also ends the
            # free gap, even if that pin is not on a domain boundary.
            blockers = sorted(x for _, x, lo, hi in crossing if lo <= ymin and ymax <= hi)
            for k, side in sides:
                right = bisect_right(blockers, side.end)
                stop = min(blockers[right] if right < len(blockers) else xmax,
                           starts[k + 1] if k + 1 < len(base) else xmax)
                _within_window(sections, heights, (first, last), heads, side, stop, True, visible)
                left = bisect_left(blockers, side.start) - 1
                stop = max(blockers[left] if left >= 0 else xmin, ends[k - 1] if k else xmin)
                _within_window(sections, heights, (first, last), tails, side, stop, False, visible)


def _segment_index(segments):
    boxes = [_bounds(_xy(axis, a, c), _xy(axis, b, c)) for axis, c, a, b in segments]
    return _AABBIndex(boxes)


def _material_gap(join, section, hard_index, obstacles, walls, boundaries, stats):
    a, b = join.first, join.second
    box = join.gap_bounds
    # Another pin on either of the two rows would change the intended free
    # connector. Hard runs between them cannot be crossed by the same family.
    for k in hard_index.query(box):
        stats["boundary_intersection_checks"] += 1
        axis, level, start, end = obstacles[k]
        pin_in_gap = level in (a.level, b.level) and end > a.end and start < b.start
        if pin_in_gap or _crosses(join, axis, level, start, end):
            return False
    for k in walls.query(box):
        stats["boundary_intersection_checks"] += 1
        if _crosses(join, *boundaries[k]):
            return False
    midpoint = _xy(join.axis, a.end + (b.start - a.end) / 2,
                   a.level + (b.level - a.level) / 2)
    intervals, ends = section(midpoint[1])
    i = bisect_left(ends, midpoint[0])
    return i < len(intervals) and intervals[i].start < midpoint[0] < intervals[i].end


def boundary_proposals(domain, supports, distance, slope, stats):
    if len(domain.loops) == 1 or not distance or not slope:
        return []
    levels, boundaries = _finite_runs(domain, supports)
    walls = _segment_index(boundaries)
    accepted = set()

    @lru_cache(maxsize=128)
    def section(height):
        # Diagonal midpoints may all have distinct heights. They do not
        # belong in the domain's persistent cache of mandatory support rows.
        intervals = domain.section_after(0, height)
        return intervals, tuple(i.end for i in intervals)

    stats.setdefault("boundary_candidate_comparisons", 0)
    stats.setdefault("boundary_intersection_checks", 0)
    for axis, sections in enumerate(levels):
        obstacles = [(axis, c, r.start, r.end) for c, (runs, _, _) in sections.items() for r in runs]
        hard_index = _segment_index(obstacles)
        def visible(join):
            if join in accepted:
                return True
            stats["boundary_candidate_comparisons"] += 1
            if 0 in join.first.owners or 0 in join.second.owners:
                return False
            if abs(join.first.level - join.second.level) >= distance:
                return False
            if join.gradient > slope and not math.isclose(join.gradient, slope, rel_tol=2e-15):
                return False
            if not _material_gap(join, section, hard_index, obstacles, walls, boundaries, stats):
                return False
            accepted.add(join)
            return True

        _nearby_pairs(axis, sections, distance, domain, walls, boundaries, visible)
    # For offsets indistinguishable at input resolution, try the nearest
    # facing endpoint first. Feasibility uses the unrounded quantities above.
    return sorted(accepted, key=lambda j: (
        round(abs(j.second.level - j.first.level) / domain.tolerance),
        j.second.start - j.first.end, j.gradient, j.axis, j.first, j.second))


def _point_mapping(selected, distance):
    parent = {}

    def root(r):
        while r != parent[r]:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    ports = set()
    for j in selected:
        if not ports.isdisjoint(j.ports):
            raise BoundaryConflict("two boundary adjustments require the same port", j.bounds)
        ports.update(j.ports)
        a, b = j.first, j.second
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        parent[root(b)] = root(a)
    grouped = defaultdict(list)
    for r in parent:
        grouped[root(r)].append(r)
    moves = defaultdict(list)
    incoming = {j.second: j for j in selected}
    conflicts = []
    for members in grouped.values():
        level = min(r.level for r in members)
        if max(r.level for r in members) - level >= distance:
            # Locate the junctions at which a left-to-right chain first
            # exceeds its span. Other disconnected chains can remain paired.
            lo = math.inf
            hi = -math.inf
            for r in sorted(members, key=lambda r: r.start):
                lo, hi = min(lo, r.level), max(hi, r.level)
                if hi - lo >= distance:
                    conflicts.append(incoming[r].bounds)
                    lo = hi = r.level
            continue
        for r in members:
            if r.level != level:
                moves[r.axis, r.level].append((r.start, r.end, level))
    if conflicts:
        raise BoundaryConflict("total physical span exceeds max_adjust_distance", regions=conflicts)
    index = {}
    for key, runs in moves.items():
        runs.sort()
        index[key] = runs, [r[0] for r in runs]

    def project(point):
        xy = list(point)
        for axis in range(2):
            p, level = point[axis], point[1 - axis]
            lookup = index.get((axis, level))
            if lookup:
                runs, starts = lookup
                k = bisect_right(starts, p) - 1
                if k >= 0 and p <= runs[k][1]:
                    xy[1 - axis] = runs[k][2]
        return tuple(xy)

    return project


def _crossing_position(first, second, start, end):
    """A witness of intersection on two piecewise linear graphs."""
    initial = first.value(start) - second.value(start)
    if initial == 0:
        return start
    # Between consecutive fixed-run endpoints the difference is linear.
    # Seeing the other sign at any knot proves there is an intersection.
    for curve in (first, second):
        if len(curve.levels) == 1:
            continue
        lo = max(0, bisect_right(curve.starts, start) - 1)
        hi = bisect_left(curve.starts, end)
        for i in range(lo, hi):
            a, b, _ = curve.runs[i]
            for x in (a, b):
                if start < x < end:
                    diff = first.value(x) - second.value(x)
                    if diff == 0 or (diff < 0) != (initial < 0):
                        return x
    final = first.value(end) - second.value(end)
    return end if final == 0 or (final < 0) != (initial < 0) else None


class _PhysicalLayout(Layout):
    def __init__(self, tracks, physical, original_points, sides, joins, project):
        super().__init__(tracks)
        self.physical = physical
        self.original_points = original_points
        self.sides = {}
        for key, entries in sides.items():
            entries.sort()
            self.sides[key] = entries, [r[0] for r in entries]
        self.shared_grid_lines = len(joins) + sum(len(t.levels) - 1 for t in tracks)
        self.joins = tuple(joins)
        self.project = project
        self.track_joins = None
        self._pins = None

    def fixed_nodes(self, anchors):
        if self._pins is None:
            logical = super().fixed_nodes(self.original_points)
            self._pins = {node: self.original_points[p] for node, p in logical.items()}
        return self._pins

    def _line(self, axis, c, p):
        entry = self.sides.get((axis, c))
        if entry:
            runs, starts = entry
            j = bisect_right(starts, p) - 1
            if j >= 0 and p <= runs[j][1]:
                return runs[j][2], None
        t = self.at(axis, c, p)
        if t is None:
            return c, None
        curve = self.physical[t]
        if len(curve.levels) == 1:
            return curve.coordinate, None
        return None, curve

    def _index_dependencies(self):
        # One join also determines constant extensions on the far sides of
        # its two holes. Associate every incident material interval, including
        # the ones which just touch the other end of either finite run.
        self.track_joins = defaultdict(set)
        spans = []
        for join in self.joins:
            axis = join.axis
            a = self.project(_xy(axis, join.first.start, join.first.level))
            b = self.project(_xy(axis, join.second.end, join.second.level))
            spans.append(_bounds(a, b))
            key = axis, a[1 - axis]
            group = self.raw_supports.get(key, ())
            end = b[axis]
            i = bisect_left(self.raw_ends.get(key, ()), a[axis])
            while i < len(group) and group[i].interval.start <= end:
                self.track_joins[group[i]].add(join.bounds)
                i += 1
        # A node inside a finite contour side need not have a material
        # interval in that direction. Its source side still moves with a join.
        self.join_spans = _AABBIndex(spans)

    def conflict_regions(self, logical_corners):
        """Physical join bounds responsible for the supplied logical XY vertices."""
        if self.track_joins is None:
            self._index_dependencies()
        regions = set()
        for x, y in np.unique(np.asarray(logical_corners).reshape(-1, 2), axis=0):
            for t in (self.at(0, y, x), self.at(1, x, y)):
                regions.update(self.track_joins.get(t, ()))
            for i in self.join_spans.query((x, y, x, y)):
                regions.add(self.joins[i].bounds)
        return tuple(sorted(regions))

    def check_order(self):
        """Reject same-family tracks that meet inside their physical material spans."""
        axes = {j.axis for j in self.joins}
        pins = self.fixed_nodes(self.original_points)
        regions = set()
        for axis in axes:
            entries = []
            boxes = []
            for t in self.tracks:
                if t.axis != axis:
                    continue
                curve = self.physical[t]
                ends = []
                for u in (t.interval.start, t.interval.end):
                    xy = _xy(axis, u, t.coordinate)
                    point = pins[xy] if xy in pins else self.map(*xy)
                    # A pinned corner can override the nominal extrapolation.
                    # Let Grid validate this piece against its actual corners.
                    if point[1 - axis] != curve.value(point[axis]):
                        break
                    ends.append(point[axis])
                if len(ends) != 2 or ends[0] >= ends[1]:
                    continue
                moved = len(curve.levels) > 1 or curve.coordinate != t.coordinate
                entries.append((t, curve, ends, moved))
                boxes.append(_bounds(_xy(axis, ends[0], curve.levels[0]),
                                     _xy(axis, ends[1], curve.levels[-1])))
            index = _AABBIndex(boxes)
            for i, (t, curve, ends, moved) in enumerate(entries):
                if not moved:
                    continue
                for k in index.query(boxes[i]):
                    other, other_curve, span, other_moved = entries[k]
                    if other.coordinate == t.coordinate or (other_moved and k < i):
                        continue
                    lo, hi = max(ends[0], span[0]), min(ends[1], span[1])
                    if lo >= hi:
                        continue
                    x = _crossing_position(curve, other_curve, lo, hi)
                    if x is None:
                        continue
                    if self.track_joins is None:
                        self._index_dependencies()
                    implicated = self.track_joins.get(t, set()) | self.track_joins.get(other, set())
                    local = [b for b in implicated if b[axis] <= x <= b[axis + 2]]
                    if local or implicated:
                        regions.update(local or implicated)
                    else:
                        p = _xy(axis, x, curve.value(x))
                        regions.add(_bounds(p, p))
        if regions:
            raise BoundaryConflict("physical tracks of the same family cross or touch", regions=regions)

    def has_connector(self, join, project):
        axis = join.axis
        a, b = join.first, join.second
        p = project(_xy(axis, a.end, a.level))
        q = project(_xy(axis, b.start, b.level))
        if p[1 - axis] != q[1 - axis] or q[axis] <= p[axis]:
            return False
        middle = p[axis] + (q[axis] - p[axis]) / 2
        t = self.at(axis, p[1 - axis], middle)
        if t is None or t.interval.start > p[axis] or t.interval.end < q[axis]:
            return False
        curve = self.physical[t]
        # A straight free connector is exactly the interpolation between two
        # consecutive fixed runs. Any extra pin on either support changes it.
        left = bisect_right(curve.starts, a.end) - 1
        if left < 0 or left + 1 >= len(curve.runs):
            return False
        _, end, start_height = curve.runs[left]
        begin, _, end_height = curve.runs[left + 1]
        return (end, start_height, begin, end_height) == (a.end, a.level, b.start, b.level)

    def map(self, x, y):
        height, h = self._line(0, y, x)
        column, v = self._line(1, x, y)
        if h is None:
            return (column if v is None else v.value(height)), height
        if v is None:
            return column, h.value(column)
        lo, hi = v.levels[0], v.levels[-1]
        while True:
            mid = lo + (hi - lo) / 2
            mapped = v.value(h.value(mid))
            if mapped == mid or mid == lo or mid == hi:
                return mapped, h.value(mapped)
            if mapped < mid:
                hi = mid
            else:
                lo = mid


def _project_domain(domain, supports, project):
    points = {}
    conflicts = []
    for p in supports.anchors:
        q = project(p)
        if q in points and points[q] != p:
            conflicts.append(_bounds(points[q], p))
        points[q] = p
    if conflicts:
        raise BoundaryConflict("distinct mandatory anchors coincide in logical domain", regions=conflicts)

    loops = []
    sides = defaultdict(list)
    for loop in domain.loops:
        changed = np.array([project(p) for p in loop])
        for p, q, a, b in zip(loop, np.roll(loop, -1, axis=0), changed, np.roll(changed, -1, axis=0)):
            axis = int(p[0] == q[0])
            if a[1 - axis] != b[1 - axis] or np.sign(b[axis] - a[axis]) != np.sign(q[axis] - p[axis]):
                conflicts.append(_bounds(p, q))
            lo, hi = sorted((a[axis], b[axis]))
            sides[axis, a[1 - axis]].append((lo, hi, p[1 - axis]))
        loops.append(changed)
    if conflicts:
        raise BoundaryConflict("projected boundary lost its order or orientation", regions=conflicts)
    try:
        logical = OrthogonalDomain(loops[0], loops[1:], domain.policy)
    except ValueError as error:
        raise BoundaryConflict(f"boundary projection changes domain topology: {error}") from error
    for normalized, original in zip(logical.loops, loops):
        first = np.flatnonzero(np.all(original == normalized[0], axis=1))
        if len(first) != 1 or not np.array_equal(normalized, np.roll(original, -first[0], axis=0)):
            raise BoundaryConflict("logical vertices changed coordinates or winding")

    return logical, points, sides


def _project_supports(logical, supports, points, project):
    logical_supports = Supports(logical, ())
    conflicts = []
    physical_runs = defaultdict(set)
    for q, p in points.items():
        logical_supports.anchor(q)
        for axis in range(2):
            along, level = q[axis], q[1 - axis]
            for interval in logical_supports.overlaps(axis, level, along, along):
                physical_runs[axis, interval, level].add((p[axis], p[axis], p[1 - axis]))

    # Clipping has already been done in physical space. Every retained
    # interior segment must remain inside one logical material interval.
    for axis, c, lo, hi in supports.interior:
        a, b = _xy(axis, lo, c), _xy(axis, hi, c)
        p, q = project(a), project(b)
        level = p[1 - axis]
        start, end = p[axis], q[axis]
        if q[1 - axis] != level or start >= end:
            conflicts.append(_bounds(a, b))
            continue
        for interval in logical_supports.overlaps(axis, level, start, end):
            if interval.start <= start and end <= interval.end:
                logical_supports.raw[axis, interval, level].add((start, end, level))
                physical_runs[axis, interval, level].add((lo, hi, c))
                break
        else:
            conflicts.append(_bounds(a, b))
    if conflicts:
        raise BoundaryConflict("projected boundary would move or clip a required pattern",
                               regions=conflicts)
    return logical_supports.groups(), physical_runs


def _accepted_pattern_buckets(buckets, base_tracks):
    if base_tracks is None:
        return buckets
    # A changed hole interval with no corresponding previously accepted
    # pattern merge remains local to its cut.
    membership = {(t.axis, t.interval, level): t for t in base_tracks if len(t.levels) > 1
                  for level in t.levels}
    allowed = []
    for bucket in buckets:
        chunk = []
        last = None
        for t in bucket:
            owner = membership.get((t.axis, t.interval, t.coordinate))
            if chunk and (owner is None or owner is not last):
                allowed.append(chunk)
                chunk = []
            chunk.append(t)
            last = owner
        if chunk:
            allowed.append(chunk)
    return allowed


def _physical_curves(planned, physical_runs, distance, slope):
    conflicts = []
    tracks = []
    curves = {}
    pending = list(planned)
    while pending:
        t = pending.pop()
        runs = sorted({r for level in t.levels for r in physical_runs[t.axis, t.interval, level]})
        if not runs:
            raise BoundaryConflict("logical material track has no physical constraints")
        fixed = _compact(runs)
        levels = tuple(sorted({r[2] for r in fixed}))
        conflict = len(levels) > 1 and levels[-1] - levels[0] >= distance
        for (_, end, c), (begin, _, d) in zip(fixed, fixed[1:]):
            if c == d:
                continue
            gap = begin - end
            gradient = abs(c - d) / gap if gap > 0 else math.inf
            if gradient > slope and not math.isclose(gradient, slope, rel_tol=2e-15):
                conflict = True
                break
        if conflict:
            if t.children:
                pending.extend(t.children)
                continue
            conflicts.append(_bounds(_xy(t.axis, fixed[0][0], levels[0]),
                                     _xy(t.axis, fixed[-1][1], levels[-1])))
            continue
        tracks.append(t)
        curves[t] = Track(t.axis, t.interval, levels, fixed)
    if conflicts:
        raise BoundaryConflict("projected tracks exceed physical join limits", regions=conflicts)
    return tracks, curves


def project_boundary_layout(domain, supports, selected, distance, slope, stats, *, base_tracks=None):
    """Build orthogonal connectivity in the projected domain, with physical tracks."""
    project = _point_mapping(selected, distance)
    logical, points, sides = _project_domain(domain, supports, project)
    buckets, runs = _project_supports(logical, supports, points, project)
    planned = plan_groups(_accepted_pattern_buckets(buckets, base_tracks), distance, slope, stats)
    tracks, curves = _physical_curves(planned, runs, distance, slope)
    layout = _PhysicalLayout(tracks, curves, points, sides, selected, project)
    missing = [join.bounds for join in selected if not layout.has_connector(join, project)]
    if missing:
        raise BoundaryConflict("selected connector is absent from its material interval", regions=missing)
    layout.check_order()
    return logical, layout
