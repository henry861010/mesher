"""Simultaneous orthogonal growth in a connected component of the unmeshed domain.

The overlay uses only support/corner coordinates (never the full seed mesh's
node-coordinate product). Each open slab is assigned once. Its classified
edges supply both hard meshing interfaces and the next layer's free chains.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from typing import NamedTuple

import numpy as np

from ._full_geometry import full_expand_size
from ._growth_space import GrowthSpace
from .layer._geometry import BoxIndex, cross
from .layer._pattern_index import PatternFrame, PatternIndex
from .layer._planning.dense import dense_runs
from .layer._planning.front import _expansion_distances


@dataclass(frozen=True)
class FrontChain:
    """An ordered chain of final mesh node IDs. Closed chains close implicitly."""

    nodes: list[int]
    closed: bool


@dataclass(frozen=True)
class Side:
    start: tuple
    end: tuple
    owner: int
    # A canonical face edge can lie on a nearby guide. Advance from the
    # physical support used by the layer planner, while retaining the face
    # coordinates for visibility partitions, miter connectivity and welding.
    source_support: float | None = None

    @property
    def axis(self):
        return int(self.start[0] == self.end[0])

    @property
    def normal(self):
        axis = self.axis
        forward = 1 if self.end[axis] > self.start[axis] else -1
        return forward if axis == 0 else -forward

    def planning_segment(self):
        if self.source_support is None:
            return self.start, self.end
        segment = np.array((self.start, self.end), dtype=float)
        segment[:, 1 - self.axis] = self.source_support
        return segment


@dataclass(frozen=True)
class Sweep:
    side: Side
    bounds: tuple
    origin: tuple
    expanding_axes: tuple
    signs: tuple
    snapped_pattern: int | None = None

    def arrival(self, x, y):
        coordinates = (x, y)
        return np.maximum.reduce(np.broadcast_arrays(*[
            sign * (coordinates[axis] - self.origin[axis])
            for axis, sign in zip(self.expanding_axes, self.signs)]))

    def source_distance(self, x, y):
        """Break equal normal arrival times using distance to the source feature."""
        axis = self.side.axis
        if len(self.expanding_axes) == 2:
            return np.hypot(x - self.side.end[0], y - self.side.end[1])
        tangent, normal = (x, y) if axis == 0 else (y, x)
        begin, end = sorted((self.side.start[axis], self.side.end[axis]))
        return np.hypot(tangent - np.clip(tangent, begin, end),
                        normal - self.side.start[1-axis])


class SweepPlan(NamedTuple):
    sweeps: list[Sweep]
    guide_offsets: list[list[float]]


def sweep_roundoff(bounds, size):
    """Per-axis rounding of independently restored targets on each local sweep."""
    return 4 * np.spacing(np.maximum(np.maximum(np.abs(bounds[:, :2]), np.abs(bounds[:, 2:])), size))


def logical_loop(points):
    """Keep changes of direction, retaining the original winding."""
    points = np.asarray(points)
    directions = np.sign(np.roll(points, -1, axis=0) - points)
    return points[np.any(directions != np.roll(directions, 1, axis=0), axis=1)]


def _sides(loop, owner):
    return [Side(tuple(a), tuple(b), owner) for a, b in zip(loop, np.roll(loop, -1, axis=0))]


def _visible_sides(sides, space, patterns, occupied, reach, skip):
    """Partition only where an obstacle changes which guides can drive a side."""
    pieces, visible_ids = [], []
    for side in sides:
        axis = side.axis
        spans = space.intervals(*side.planning_segment(), side.normal, patterns, occupied,
                                reach=reach, skip=skip, preserve_partitions=True)
        forward = side.start[axis] < side.end[axis]
        if not forward:
            spans.reverse()
        for ids, group in groupby(spans, key=lambda span: span.pattern_ids):
            runs = list(group)
            a, b = list(side.start), list(side.end)
            a[axis] = runs[0].lo if forward else runs[0].hi
            b[axis] = runs[-1].hi if forward else runs[-1].lo
            pieces.append(Side(tuple(a), tuple(b), side.owner, side.source_support))
            visible_ids.append(ids)
    return pieces, visible_ids


def _advance(sides, size, patterns, ratio, floor, policy, space, occupied):
    expand_size = full_expand_size(size)
    sides, visible_ids = _visible_sides(sides, space, patterns, occupied, expand_size * ratio, size * floor)
    if not sides:
        return SweepPlan([], [])
    chains = np.asarray([s.planning_segment() for s in sides], dtype=float)
    origin = chains[0, 0]
    scale = max(size, float(np.max(np.ptp(chains.reshape(-1, 2), axis=0))))
    directions = np.sign(chains[:, 1] - chains[:, 0])
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))
    data = dict(chains=(chains - origin) / scale, normals=normals, directions=directions,
                visible_pattern_ids=visible_ids,
                h=size / scale, world_h=size, expand_h=expand_size / scale, world_expand_h=expand_size,
                scale=scale, origin=origin, world_patterns=patterns.lines, ratio=ratio, min_expand_ratio=floor,
                tolerance=policy, growth_space=space, occupied=occupied,
                world_source_supports=(chains[:, 0] * normals).sum(axis=1),
                pattern_records=PatternFrame(patterns, origin, scale, policy.normalized(scale)),
                tol=policy.normalized(scale))
    # Only joined sides of the same open or closed chain share a miter.
    starts = {(s.owner, s.start): i for i, s in enumerate(sides)}
    corners = []
    for i, side in enumerate(sides):
        j = starts.get((side.owner, side.end))
        if j is not None and cross(directions[i], directions[j]) < 0:
            corners.append((i, j))
    _expansion_distances(data, corners)
    targets = chains[:, 1] + normals * np.asarray(data["expansion"])[:, None] * scale
    last_guides = np.asarray([b[-1] if b else 0. for b in data["narrow_bands"]])
    anchors = chains[:, 0] + normals * last_guides[:, None] * scale
    sweeps = []
    for i, side in enumerate(sides):
        start, end = side.start, targets[i]
        lo, hi = np.minimum(start, end), np.maximum(start, end)
        sweeps.append(Sweep(side, (*lo, *hi), tuple(anchors[i]), (1 - side.axis,), (side.normal,),
                            data["snapped"][i]))
    # Miter the convex corners of each active chain. A terminated chain end
    # has no successor and cannot extend through the wall or a sealed seam.
    for i, j in corners:
        side = sides[i]
        corner = side.end
        axes = (1 - side.axis, 1 - sides[j].axis)
        end, anchor = np.empty(2), np.empty(2)
        for axis, edge in zip(axes, (i, j)):
            end[axis] = targets[edge, axis]
            anchor[axis] = anchors[edge, axis]
        lo, hi = np.minimum(corner, end), np.maximum(corner, end)
        sweeps.append(Sweep(side, (*lo, *hi), tuple(anchor), axes, (side.normal, sides[j].normal)))
    # Width diagnostics and sizing measure retained guides from the face edge.
    corrections = ((chains[:, 0] - [side.start for side in sides]) * normals).sum(axis=1)
    return SweepPlan(sweeps, [[gap * scale + correction for gap in bands]
                              for bands, correction in zip(data["narrow_bands"], corrections)])


def _merge_sides(sides):
    groups = defaultdict(list)
    for side in sides:
        axis = side.axis
        groups[side.owner, axis, side.normal, side.start[1 - axis]].append(
            tuple(sorted((side.start[axis], side.end[axis]))))
    merged = []
    for (owner, axis, normal, fixed), ranges in sorted(groups.items()):
        ranges.sort()
        lo, hi = ranges[0]

        def append(low, high):
            a = (low, fixed) if axis == 0 else (fixed, low)
            b = (high, fixed) if axis == 0 else (fixed, high)
            forward = normal > 0 if axis == 0 else normal < 0
            merged.append(Side(a, b, owner) if forward else Side(b, a, owner))

        for low, high in ranges[1:]:
            if low == hi:
                hi = high
            else:
                append(lo, hi)
                lo, hi = low, high
        append(lo, hi)
    return merged


def _edges_between(grid, axes, winners, sweeps):
    """Extract material→void fronts and material→material interfaces once."""
    active, interfaces = [], []
    for axis in (0, 1):
        before = grid[:-1, :] if axis == 0 else grid[:, :-1]
        after = grid[1:, :] if axis == 0 else grid[:, 1:]
        w_left = winners[:-1, :] if axis == 0 else winners[:, :-1]
        w_right = winners[1:, :] if axis == 0 else winners[:, 1:]
        contacts = (w_left != w_right) & ((before >= 0) | (after >= 0))
        for i, j in zip(*np.nonzero(contacts)):
            left, right = int(before[i, j]), int(after[i, j])
            if -2 in (left, right):  # Exterior or material from an earlier layer.
                continue
            if left == right:
                # Opposing fronts of one closing hole need an actual weld,
                # restricted to the patch where those two strips meet.
                first, second = sweeps[w_left[i, j]], sweeps[w_right[i, j]]
                if (first.expanding_axes != (axis,) or second.expanding_axes != (axis,)
                        or first.signs == second.signs):
                    continue
            if axis == 0:
                a, b = (axes[0][i+1], axes[1][j+1]), (axes[0][i+1], axes[1][j])
            else:
                a, b = (axes[0][i], axes[1][j+1]), (axes[0][i+1], axes[1][j+1])
            if left >= 0 and right >= 0:
                interfaces.append(Side(a, b, 0))
            elif left >= 0:
                active.append(Side(a, b, left))
            else:
                active.append(Side(b, a, right))
    return _merge_sides(active), _merge_sides(interfaces)


def _axis_values(values, fixed, tolerance):
    """Snap generated round-off to existing world supports, in stable order."""
    ordered = sorted(set(values) | set(fixed))
    result = []
    group = []
    for value in ordered:
        if group and value - group[0] > tolerance:
            result.append(next((p for p in group if p in fixed), group[0]))
            group = []
        group.append(value)
    if group:
        result.append(next((p for p in group if p in fixed), group[0]))
    return np.asarray(result)


def _assign_sweeps(sweeps, mid, labels):
    """Assign each reachable slab by arrival time, then distance to the source."""
    free = labels == -1
    distance = np.full(labels.shape, np.inf)
    proximity = np.full(labels.shape, np.inf)
    winners = np.full(labels.shape, -1, dtype=np.int64)
    # Geometric order resolves equal times deterministically after a
    # rotation of node IDs or a permutation of the input focus meshes.
    order = sorted(range(len(sweeps)), key=lambda i: (sweeps[i].side.start, sweeps[i].side.end, sweeps[i].bounds))
    for index in order:
        sweep = sweeps[index]
        bounds = sweep.bounds
        window = tuple(slice(np.searchsorted(m, bounds[k]), np.searchsorted(m, bounds[k+2]))
                       for k, m in enumerate(mid))
        reachable = free[window]
        if not reachable.size:
            continue
        for axis, sign in zip(sweep.expanding_axes, sweep.signs):
            if sign < 0:
                reachable = np.flip(np.logical_and.accumulate(np.flip(reachable, axis), axis=axis), axis)
            else:
                reachable = np.logical_and.accumulate(reachable, axis=axis)
        x, y = mid[0][window[0]][:, None], mid[1][window[1]][None, :]
        scores = sweep.arrival(x, y)
        secondary = sweep.source_distance(x, y)
        wins = reachable & ((scores < distance[window]) |
                            ((scores == distance[window]) & (secondary < proximity[window])))
        labels[window][wins] = sweep.side.owner
        winners[window][wins] = index
        proximity[window][wins] = np.broadcast_to(secondary, wins.shape)[wins]
        distance[window][wins] = np.broadcast_to(scores, wins.shape)[wins]
    return winners


class RegionGrowth:
    def __init__(self, domain, boundaries, owners, patterns, ratio, floor, policy, dense_size=None, dense_count=0,
                 *, point_contacts=frozenset()):
        self.space = GrowthSpace(domain, policy, point_contacts=point_contacts)
        self.domain = self.space.region
        self.sides = [s for loop, owner in zip(boundaries, owners) for s in _sides(logical_loop(loop), owner)]
        self.initial_sides = tuple(self.sides)
        self.patterns, self.ratio, self.floor, self.policy = PatternIndex.of(patterns), ratio, floor, policy
        loops = np.vstack([logical_loop(loop) for loop in self.domain.loops])
        self.fixed = [set(loops[:, axis]) for axis in (0, 1)]
        self.stride = max(owners) + 1
        self.assignments = None
        self.dense_points = defaultdict(set)
        if dense_size is not None:
            for loop, owner in zip(boundaries, owners):
                for side in _sides(logical_loop(loop), owner):
                    axis = side.axis
                    low, high = sorted((side.start[axis], side.end[axis]))
                    stations = np.sort(loop[(loop[:, 1-axis] == side.start[1-axis])
                                       & (loop[:, axis] >= low) & (loop[:, axis] <= high), axis])
                    for begin, end in dense_runs(stations[:, None], dense_size, dense_count):
                        for station in (stations[begin], stations[end]):
                            if low < station < high:
                                self.dense_points[owner, axis, side.normal].add((side.start[1-axis], station))
        self.history = []
        self.seams_history = []
        self.widths = []
        self.constraints = []
        self.axes = self.sizes = None

    def advance(self, size, *, local=False, planned=None, exact_reach=False):
        occupied = None if self.axes is None else (self.axes, self.sizes)
        if planned is None:
            planned = _advance(self.sides, size, self.patterns, self.ratio, self.floor, self.policy,
                               self.space, occupied)
        sweeps, guides = planned
        if not sweeps:
            self.history.append([])
            self.seams_history.append([])
            self.widths.append({})
            return
        axes = self._overlay_axes(sweeps, local=local, exact_reach=exact_reach)
        mid = [a[:-1] + np.diff(a) * .5 for a in axes]
        shape = tuple(map(len, mid))
        sizes = np.zeros(shape)
        assignments = np.full(shape, -1, dtype=np.int64)
        labels = np.full(shape, -2, dtype=np.int64)
        for i, (_, spans) in enumerate(self.domain.iter_sections_after(1, axes[0][:-1])):
            for span in spans:
                labels[i, (mid[1] > span.start) & (mid[1] < span.end)] = -1
        if self.axes is not None:
            indices = [np.searchsorted(old, new, side="right") - 1 for old, new in zip(self.axes, mid)]
            sizes[:] = self.sizes[np.ix_(*indices)]
            labels[sizes > 0] = -2
            assignments[:] = self.assignments[np.ix_(*indices)]
        winners = _assign_sweeps(sweeps, mid, labels)
        sizes[labels >= 0] = size
        assignments[labels >= 0] = len(self.history) * self.stride + labels[labels >= 0]
        widths = self._measure_widths(axes, mid, sweeps, guides, winners, sizes, size)
        self.widths.append(widths)
        self._advance_dense_points(widths)
        self.assignments = assignments
        self.sides, seams = _edges_between(labels, axes, winners, sweeps)
        self.constraints.extend((s.start, s.end) for s in self.sides + seams)
        self.seams_history.append(seams)
        self.history.append(self.sides)
        self.axes, self.sizes = axes, sizes

    def _overlay_axes(self, sweeps, *, local=False, exact_reach=False):
        values = [set() for _ in range(2)] if self.axes is None else [set(axis) for axis in self.axes]
        for sweep in sweeps:
            for axis in (0, 1):
                values[axis].update((sweep.bounds[axis], sweep.bounds[axis+2]))
        # Insert the true equidistant support for opposing, overlapping
        # strips, even when their overlap contained no input coordinate.
        bounds = np.array([s.bounds for s in sweeps])
        index = BoxIndex(bounds[:, :2], bounds[:, 2:])
        for i, first in enumerate(sweeps):
            if len(first.expanding_axes) != 1:
                continue
            axis, = first.expanding_axes
            for j in index.query(bounds[i, :2], bounds[i, 2:]):
                if j <= i:
                    continue
                second = sweeps[j]
                if (first.expanding_axes != second.expanding_axes or first.signs == second.signs
                        or any(first.bounds[k+2] <= second.bounds[k] or
                               second.bounds[k+2] <= first.bounds[k] for k in (0, 1))):
                    continue
                middle = first.origin[axis] + (second.origin[axis] - first.origin[axis]) * .5
                begin = max(first.bounds[axis], second.bounds[axis])
                end = min(first.bounds[axis + 2], second.bounds[axis + 2])
                if begin <= middle <= end:
                    values[axis].add(middle)
        axes = []
        for coordinates, fixed in zip(values, self.fixed):
            if local:
                levels = sorted(fixed)
                start = max(0, np.searchsorted(levels, min(coordinates)) - 1)
                stop = np.searchsorted(levels, max(coordinates), side="right") + 1
                fixed = set(levels[start:stop])
            lower, upper = min(fixed), max(fixed)
            # For a reachability query, a distant obstacle's ordinate may be
            # within tolerance of the target without clipping the actual sweep.
            # Keep both cuts so that only occupied slabs can truncate its reach.
            tol = 0. if exact_reach else self.policy.absolute
            axes.append(_axis_values((v for v in coordinates if lower <= v <= upper), fixed, tol))
        return axes

    def _measure_widths(self, axes, midpoints, sweeps, guides, winners, sizes, nominal):
        records = defaultdict(list)
        for index, retained in enumerate(guides):
            sweep = sweeps[index]
            side = sweep.side
            tangent = side.axis
            normal = 1 - tangent
            support = side.start[normal]
            end = sweep.bounds[normal + 2] if side.normal > 0 else sweep.bounds[normal]
            requested = abs(end - support)
            offsets = (axes[normal] - support) * side.normal
            maxima = np.maximum(offsets[1:], offsets[:-1])
            nlo, nhi = sorted((support, end))
            span = slice(*np.searchsorted(midpoints[normal], [nlo, nhi]))
            selected = np.moveaxis(winners, tangent, 0)[:, span]
            targets = np.moveaxis(sizes, tangent, 0)[:, span]
            maxima = maxima[span]
            lo, hi = sorted((side.start[tangent], side.end[tangent]))
            widths = []
            for slab in np.flatnonzero((midpoints[tangent] > lo) & (midpoints[tangent] < hi)):
                mask = selected[slab] == index
                actual = min(requested, float(np.max(maxima[mask]))) if mask.any() else 0.
                last = max((g for g in retained if g <= actual + self.policy.absolute), default=0.)
                available = max(0., actual - last)
                if self.floor and actual + self.policy.absolute < requested and available > self.policy.absolute:
                    targets[slab, mask] = min(nominal, available / self.floor)
                low, high = axes[tangent][slab:slab + 2]
                if widths and widths[-1]["actual_width"] == actual:
                    widths[-1]["interval"][1] = high
                else:
                    snap = sweep.snapped_pattern if abs(actual - requested) <= self.policy.absolute else None
                    widths.append(dict(interval=[low, high], actual_width=actual, available_width=available,
                                       snapped_pattern=snap))
            records[side.owner].append(dict(source_segment=(side.start, side.end), requested_width=requested,
                                            guide_offsets=retained, widths=widths))
        return records

    def _advance_dense_points(self, widths):
        """Carry frozen dense-run ends along their normal as far as the assigned patch."""
        following = defaultdict(set)
        for owner, records in widths.items():
            for record in records:
                side = Side(*record["source_segment"], owner)
                axis = side.axis
                key = owner, axis, side.normal
                for support, station in self.dense_points.get(key, ()):
                    if abs(support - side.start[1-axis]) > self.policy.absolute:
                        continue
                    reached = [row["actual_width"] for row in record["widths"]
                               if row["interval"][0] <= station <= row["interval"][1]]
                    if not reached or min(reached) <= self.policy.absolute:
                        continue
                    end = support + min(reached) * side.normal
                    segment = ((station, support), (station, end))
                    self.constraints.append(segment if axis == 0 else tuple(p[::-1] for p in segment))
                    following[key].add((end, station))
        self.dense_points = following

    def size_at(self, x, y, default):
        indices = tuple(int(np.clip(np.searchsorted(a, coord, side="right") - 1, 0, len(a) - 2))
                        for a, coord in zip(self.axes, (x, y)))
        return self.sizes[indices] or default
