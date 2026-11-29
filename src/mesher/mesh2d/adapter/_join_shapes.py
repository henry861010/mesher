"""Endpoint and cap geometry for a pair of facing, sampled straight runs."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import atan2, degrees, tan, radians

import numpy as np

from .layer._patterns import AxisPattern, occupied_intervals
from .layer._types import QuadLayerError


MAX_CAP_ANGLE = 30.


@dataclass
class JoinLayout:
    distance: float
    area: float
    perimeter: tuple
    sources: tuple[int, int]
    left: np.ndarray
    right: np.ndarray
    left_ids: list
    right_ids: list
    shape: str
    caps: tuple
    cap_angles: tuple
    moves: dict
    total_displacement: float
    narrow_band: bool
    band_checks: tuple
    band_projection: tuple = ()
    defer_for_band: bool = False


def welded_caps(layout, axis, point):
    """Locate cap endpoints after welding, including exact near-axis seed coordinates."""
    endpoints = []
    for cap, k in zip(layout.caps, (0, -1)):
        ends = []
        for p, lip, ids in zip(cap, (layout.left, layout.right), (layout.left_ids, layout.right_ids)):
            ends.append(tuple(point(ids[k])) if np.array_equal(p, lip[k]) else tuple(p))
        endpoints.append(tuple(ends))
    angles = tuple(degrees(atan2(abs(b[axis]-a[axis]), abs(b[1-axis]-a[1-axis]))) for a, b in endpoints)
    return tuple(endpoints), angles


def exceeds_cap_angle(angles):
    return max(angles) > MAX_CAP_ANGLE + 16*np.spacing(MAX_CAP_ANGLE)


def _endpoint_choices(run, station, tol, end):
    values = run.points[:, run.axis]
    if station <= values[0] + tol:
        return [0]
    if station >= values[-1] - tol:
        return [len(values) - 1]
    i = int(np.searchsorted(values, station))
    exact = next((j for j in (i - 1, i) if abs(values[j] - station) <= tol), None)
    if exact is None:
        return [i - 1, i]
    # An existing aligned station can be very close to the true corner.
    # Its immediate neighbour is also a legitimate oblique endpoint.
    outside = exact + end
    return [i for i in (exact, outside, exact - end) if 0 <= i < len(values)]


def _cap_positions(values, intervals, max_offset):
    """Minimum cumulative movement with a bound on remaining endpoint offset."""
    p, q = values
    if abs(p - q) <= max_offset:
        return p, q
    sign = 1 if q > p else -1
    residual = sign * max_offset
    left, right = intervals
    # q' = p' + residual. Every position between the original endpoints
    # in this common interval consumes the same total travel.
    lo = max(left[0], right[0] - residual, min(p, q - residual))
    hi = min(left[1], right[1] - residual, max(p, q - residual))
    margin = 16 * np.finfo(float).eps * max(abs(p), abs(q), abs(max_offset))
    if lo > hi + margin:
        return None
    target = float(np.clip(p + .5 * (q - residual - p), lo, max(lo, hi)))
    return np.clip(target, *left), np.clip(target + residual, *right)


def _short_residual(run, index, station, end, growth, tol):
    # Only the strip on the exposed side of a cap can survive in the next
    # interface. Compare against the adjacent tangent pitch *away* from the
    # corner so the very short residual cannot define its own reference.
    corner = 0 if end == -1 else len(run.nodes) - 1
    if index == corner:
        return None
    remaining = abs(run.points[corner, run.axis] - station)
    inside = index - end
    if not 0 <= inside < len(run.nodes):
        return None
    pitch = abs(run.points[index, run.axis] - run.points[inside, run.axis])
    if growth is not None:
        pitch = min(pitch, growth)
    return (tuple(run.points[corner]), run.nodes[corner], pitch) if tol < remaining < pitch-tol else None


def _layout(first, second, indices, coordinates, extent, owners, shape, growth, tol):
    axis = first.axis
    lips, ids, moves = [], [], {}
    displacement = 0.
    band_checks = []
    for side, run in enumerate((first, second)):
        start, stop = indices[0][side], indices[1][side]
        if start >= stop:
            return None
        lip = run.points[start:stop + 1].copy()
        for k, (index, end, row) in enumerate(((start, -1, 0), (stop, 1, -1))):
            station = coordinates[k][side]
            if station != lip[row, axis]:
                displacement += abs(station - lip[row, axis])
                lip[row, axis] = station
                moves[run.nodes[index]] = tuple(lip[row])
            if extent is None:
                residual = _short_residual(run, index, station, end, growth, tol)
                if residual is not None:
                    band_checks.append((side, k, *residual))
        if np.any(np.diff(lip[:, axis]) <= tol):
            return None
        lips.append(lip)
        ids.append(run.nodes[start:stop + 1])
    low, high = [], []
    for lip in lips:
        a, b = lip[0].copy(), lip[-1].copy()
        if extent is not None:
            a[axis], b[axis] = extent
        low.append(a)
        high.append(b)
    caps = tuple(tuple(map(tuple, values)) for values in (low, high))
    outline = [low[0], *lips[0], high[0], high[1], *lips[1][::-1], low[1]]
    polygon = [tuple(p) for i, p in enumerate(outline) if not np.array_equal(p, outline[i - 1])]
    gap = float(second.points[0, 1-axis] - first.points[0, 1-axis])
    angles = tuple(degrees(atan2(abs(a[axis] - b[axis]), gap)) for a, b in caps)
    lengths = [high[i][axis] - low[i][axis] for i in (0, 1)]
    return JoinLayout(gap, .5 * gap * sum(lengths), tuple(polygon), owners, *lips, *ids,
                      shape, caps, angles, moves, displacement, bool(band_checks), tuple(band_checks))


def _intervals(run, index, movement):
    p = run.points[index, run.axis]
    if movement is None or index in (0, len(run.nodes) - 1):
        return ((p, p), (p, p))
    interval = movement.interval(run, index)
    if interval[0] == interval[1]:
        return interval, interval
    return interval, movement.quality_interval(run, index)


def _sealed_layouts(first, second, indices, intervals, owners, growth, tol, rejected, gaps):
    axis, runs = first.axis, (first, second)
    remaining_offsets = [max(0., a[0] - b[1], b[0] - a[1]) for a, b in intervals]
    smallest_slope = max(v / g for v, g in zip(remaining_offsets, gaps))
    angle_limit = tan(radians(MAX_CAP_ANGLE))
    # Weld coordinates and a slightly sloping original support can change
    # the physical cap length by a modelling tolerance. Final screening uses
    # both actual endpoint positions, before any patch construction.
    if smallest_slope > angle_limit + max(32*np.spacing(angle_limit), tol/min(gaps)):
        if rejected is not None:
            rejected.append(dict(code='cap_angle_exceeded', source_groups=owners,
                                 node_ids=[[run.nodes[i] for run, i in zip(runs, pair)] for pair in indices],
                                 min_max_angle=degrees(atan2(smallest_slope, 1.)), limit=MAX_CAP_ANGLE))
        return
    original = [[run.points[i, axis] for run, i in zip(runs, pair)] for pair in indices]
    largest_slope = max(abs(p-q)/g for (p, q), g in zip(original, gaps))
    # An adjacent band can veto a move. Include the original seal, when
    # feasible, as well as the minimax and smallest-travel 30-degree seals.
    for slope in sorted({smallest_slope, min(largest_slope, angle_limit), largest_slope}):
        if slope > angle_limit + max(32*np.spacing(angle_limit), tol/min(gaps)):
            continue
        coordinates = [_cap_positions(values, limits, slope*gap)
                       for values, limits, gap in zip(original, intervals, gaps)]
        if any(coords is None for coords in coordinates):
            continue
        shape = 'oblique' if slope > 0 else 'rectangle'
        layout = _layout(first, second, indices, coordinates, None, owners, shape, growth, tol)
        if layout is not None:
            if shape == 'rectangle' and layout.moves:
                layout.shape = 'slid_rectangle'
            yield layout


def lip_layouts(first, second, lo, hi, owners, tol, movement, growth, rejected=None):
    """Plan endpoint pairs without allocating elements or moving caller nodes."""
    axis, runs = first.axis, (first, second)
    if hi > lo + tol:
        choices = [list(product(*(_endpoint_choices(run, station, tol, end) for run in runs)))
                   for station, end in ((lo, -1), (hi, 1))]
        endpoints = {(k, i) for ends in choices for pair in ends for k, i in enumerate(pair)}
        options = {(k, i): _intervals(runs[k], i, movement) for k, i in endpoints}
        for indices in product(*choices):
            if any(indices[0][i] >= indices[1][i] for i in (0, 1)):
                continue
            bounds = [tuple(tuple(options[k, i][kind] for k, i in enumerate(pair)) for pair in indices)
                      for kind in (0, 1)]
            normal = 1-axis
            physical = getattr(movement, "mesh", None)
            if physical is None:
                gaps = (second.points[0, normal] - first.points[0, normal],) * 2
            else:
                gaps = [physical.nodes[second.nodes[j], normal] - physical.nodes[first.nodes[i], normal]
                        for i, j in indices]
            if min(gaps) <= tol:
                continue
            for intervals in dict.fromkeys(bounds):
                yield from _sealed_layouts(first, second, indices, intervals, owners, growth, tol, rejected, gaps)

    # Extend at one or both ends to the actual corners of the two runs.
    # Prolongations outside a shorter run become free patch edges.
    extents = [sorted({run.points[0, axis] for run in runs}),
               sorted({run.points[-1, axis] for run in runs})]
    for lower, upper in product(*extents):
        if upper - lower <= tol:
            continue
        limits = []
        for run in runs:
            values = run.points[:, axis]
            i = int(np.searchsorted(values, lower - tol))
            j = int(np.searchsorted(values, upper + tol)) - 1
            if i >= j:
                break
            if ((i and abs(values[i] - lower) > tol)
                    or (j < len(values) - 1 and abs(values[j] - upper) > tol)):
                break
            limits.append((i, j))
        if len(limits) != 2:
            continue
        indices = list(zip(*limits))
        coords = [[run.points[i, axis] for run, i in zip(runs, limit)] for limit in indices]
        if all(p == q for p, q in coords):
            continue
        yield _layout(first, second, indices, coords, (lower, upper), owners,
                      'corner_extension', growth, tol)


def layout_order(layout):
    if layout.shape == 'rectangle':
        rank = 0
    elif layout.shape == 'slid_rectangle':
        rank = 1
    elif layout.shape == 'oblique':
        rank = 2
    else:
        rank = 3
    if layout.defer_for_band:
        rank = 2.5 + rank * .1
    return (rank, max(layout.cap_angles), layout.total_displacement, layout.area,
            layout.distance, layout.perimeter)


def prefer_unconfined_seal(layouts):
    """Apply the narrow-band exception only among alternatives for the same opening."""
    if (any(q.narrow_band and q.shape in ('rectangle', 'slid_rectangle') for q in layouts)
            and any(q.shape == 'oblique' and not q.narrow_band for q in layouts)):
        for layout in layouts:
            layout.defer_for_band = layout.narrow_band
    return layouts



class CapCoordinates:
    """Map a pair of linear caps to a rectangle, preserving crossing guides."""

    def __init__(self, layout, axis, guides, tol):
        self.axis = axis
        self.normal = 1 - axis
        self.left = layout.left[0, self.normal]
        self.width = layout.right[0, self.normal] - self.left
        cap_stations = np.asarray(layout.caps)[:, :, axis]
        lower, upper = cap_stations
        # Every true normal guide has a constant tangent ordinate. Keep it
        # as an interpolation station across the whole rectangle, even when
        # only a finite part of that guide lies inside this patch.
        corners = np.asarray([layout.caps[0][0], layout.caps[0][1],
                              layout.caps[1][1], layout.caps[1][0]])
        pinned = set()
        self.guides = []
        for guide in guides:
            pattern = AxisPattern.from_points(guide)
            for lo, hi in occupied_intervals(pattern, corners[None], tol):
                self.guides.append(np.stack((pattern.point(lo), pattern.point(hi))))
        for line in self.guides:
            if abs(line[0, axis] - line[1, axis]) > tol:
                continue
            t = line[0, axis]
            if max(lower) + tol < t < min(upper) - tol:
                pinned.add(t)
            elif (min(lower) + tol < t < max(upper) - tol
                  and (np.ptp(lower) > tol and t <= max(lower) + tol
                       or np.ptp(upper) > tol and t >= min(upper) - tol)):
                raise QuadLayerError("a fixed guide crosses a sloped cap outside the common lip interval",
                                     code="fixed_boundary_conflict", line=line.tolist())
        mid = np.asarray(sorted(pinned))
        self.proxy = np.r_[lower[0] + .5 * (lower[1]-lower[0]), mid,
                           upper[0] + .5 * (upper[1]-upper[0])]
        self.stations = np.stack((np.r_[lower[0], mid, upper[0]], np.r_[lower[1], mid, upper[1]]))

    def map(self, points, *, to_proxy):
        result = np.asarray(points, dtype=float).copy()
        flat = result.reshape(-1, result.shape[-1])
        s = (flat[:, self.normal] - self.left) / self.width
        values = flat[:, self.axis]
        # Interior levels are the exact fixed guide ordinates in both
        # frames. Only the linear lower and upper caps vary across the gap.
        indices = np.searchsorted(self.proxy[1:-1], values)
        bottom = self.stations[0, indices] + s * (self.stations[1, indices] - self.stations[0, indices])
        top = self.stations[0, indices+1] + s * (self.stations[1, indices+1] - self.stations[0, indices+1])
        lo, hi = self.proxy[indices], self.proxy[indices+1]
        source_lo, source_hi, dest_lo, dest_hi = ((bottom, top, lo, hi) if to_proxy else (lo, hi, bottom, top))
        interpolated = dest_lo + ((values - source_lo) / (source_hi - source_lo)) * (dest_hi - dest_lo)
        flat[:, self.axis] = np.where(values == source_hi, dest_hi, interpolated)
        return result
