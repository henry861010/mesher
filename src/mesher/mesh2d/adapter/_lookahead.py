"""Forecast free layer growth and reserve opposed-front endpoints before sampling."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ._contact import Side, _advance, _merge_sides, sweep_roundoff
from ._full_geometry import complement_domains, full_expand_size
from ._growth_space import GrowthSpace
from ._quality import above_preferred_aspect, quad_shape
from .layer._geometry import BoxIndex
from .layer._types import QuadLayerError


def front_sides(points, owners):
    """Material is on the right and free space on the left of an active side."""
    for p, q, owner in zip(points, np.roll(points, -1, axis=0), owners):
        if owner is not None and (p[0] == q[0]) != (p[1] == q[1]):
            yield Side(tuple(p), tuple(q), owner)


def _contact_sides(sides, size, patterns, ratio, floor, tol):
    owners = {s.owner for s in sides}
    if len(owners) < 2:
        return []
    # A skipped guide can restart the search window. In that mode only
    # the actual visibility planner provides an upper bound on reach.
    if not (floor and len(patterns)):
        bounds = np.asarray([[s.start, s.end] for s in sides], dtype=float)
        lower, upper = bounds.min(axis=1), bounds.max(axis=1)
        reach = full_expand_size(size) * ratio
        for i, s in enumerate(sides):
            normal = 1 - s.axis
            if s.normal > 0:
                upper[i, normal] += reach
            else:
                lower[i, normal] -= reach
        nearby = BoxIndex(lower, upper, tol)
        opposed = [s for i, s in enumerate(sides)
                   if any(sides[j].owner != s.owner and sides[j].axis == s.axis
                          and sides[j].normal != s.normal for j in nearby.query(lower[i], upper[i]))]
        if not opposed:
            return []
        # A guide seen at a convex corner can change an opposed side's reach.
        # Keep its owner's adjacent sides until the advances have been resolved.
        if len(patterns):
            owners = {side.owner for side in opposed}
            sides = [side for side in sides if side.owner in owners]
        else:
            sides = opposed
    return sides


def _overlap_anchors(sides, sweeps, size, space, tol):
    """Return only overlap endpoints interior to a side that needs a new sample."""
    strips = [s for s in sweeps if len(s.expanding_axes) == 1]
    if not strips:
        return {}
    boxes = np.array([s.bounds for s in strips])
    roundoff = sweep_roundoff(boxes, size)
    index = BoxIndex(boxes[:, :2], boxes[:, 2:], tol)
    ranges = defaultdict(list)
    for i, first in enumerate(strips):
        a = first.side
        axis, normal = a.axis, 1 - a.axis
        for j in index.query(boxes[i, :2], boxes[i, 2:]):
            b = strips[j].side
            if j <= i or (a.owner == b.owner or axis != b.axis or a.normal == b.normal):
                continue
            gap = (b.start[normal] - a.start[normal]) * a.normal
            separation = max(boxes[i, normal], boxes[j, normal]) - min(boxes[i, normal+2], boxes[j, normal+2])
            if separation > max(roundoff[i, normal], roundoff[j, normal]):
                continue
            lo = max(boxes[i, axis], boxes[j, axis])
            hi = min(boxes[i, axis+2], boxes[j, axis+2])
            if gap <= tol or hi - lo <= tol:
                continue
            # A third region can hide just one end of the overlap. Test the
            # clearance on each constant-visibility interval, merging adjacent
            # visible intervals before reserving their two ends.
            start, end = np.array(a.start, dtype=float), np.array(a.end, dtype=float)
            start[axis], end[axis] = lo, hi
            spans = space.intervals(start, end, a.normal, (), reach=gap)
            supports = tuple(sorted(((a.owner, a.start[normal]), (b.owner, b.start[normal]))))
            for span in spans:
                if span.clearance + tol >= gap:
                    ranges[axis, supports].append((span.lo, span.hi))
    endpoints = defaultdict(set)
    for (axis, supports), intervals in ranges.items():
        visible = []
        for lo, hi in sorted(intervals):
            if visible and lo <= visible[-1][1] + tol:
                visible[-1] = visible[-1][0], max(hi, visible[-1][1])
            else:
                visible.append((lo, hi))
        for owner, support in supports:
            for lo, hi in visible:
                for station in (lo, hi):
                    endpoints[owner].add((station, support) if axis == 0 else (support, station))
    # A sweep may split a straight source at an unrelated guide. Retain
    # only stations internal to the maximal material edge, not its corners.
    result = defaultdict(set)
    for s in sides:
        axis = s.axis
        lo, hi = sorted((s.start[axis], s.end[axis]))
        for p in endpoints.get(s.owner, ()):
            if p[1-axis] == s.start[1-axis] and lo + tol < p[axis] < hi - tol:
                result[s.owner].add(p)
    return {owner: sorted(points) for owner, points in result.items()}


def _free_depths(sweeps, crossing, space, tol):
    """Exclude competing footprints where repair or contact may change ownership."""
    if not sweeps:
        return {}
    boxes = np.asarray([s.bounds for s in sweeps])
    index = BoxIndex(boxes[:, :2], boxes[:, 2:], tol)
    result = defaultdict(list)
    for i, sweep in enumerate(sweeps):
        side = sweep.side
        axis, normal = side.axis, 1 - side.axis
        support = side.start[normal]
        if len(sweep.expanding_axes) != 1 or (side.owner, axis, support, side.normal) not in crossing:
            continue
        low, high = boxes[i, :2], boxes[i, 2:]
        depth = high[normal] - low[normal]
        blocked = []
        for j in index.query(low, high):
            if j == i:
                continue
            start, end = boxes[j, :2], boxes[j, 2:]
            far = end[normal] if side.normal > 0 else start[normal]
            if side.normal * (far - support) > tol and end[axis] - start[axis] > tol:
                blocked.append((start[axis], end[axis]))
        blocked.sort()
        for span in space.intervals(side.start, side.end, side.normal, (), reach=depth):
            usable = min(span.clearance, depth)
            if usable <= tol:
                continue
            lo = span.lo
            for start, end in blocked:
                if start >= span.hi:
                    break
                if start > lo + tol:
                    result[side.owner].append((axis, support, lo, start, usable))
                lo = max(lo, end)
            if span.hi > lo + tol:
                result[side.owner].append((axis, support, lo, span.hi, usable))
    return result


def forecast_fronts(domain, sides, size, patterns, ratio, floor, policy, *, reserve=True, coarsen=True):
    """Forecast reservations and reliable normal depths on the current world front."""
    sides = _merge_sides(sides)
    tol = policy.absolute
    opposed = _contact_sides(sides, size, patterns, ratio, floor, tol) if reserve else []
    crossing = set()
    if coarsen and len(patterns):
        for side in sides:
            hits = patterns.query(np.minimum(side.start, side.end), np.maximum(side.start, side.end), tol)
            if np.any(patterns.axes[hits] != side.axis):
                crossing.add((side.owner, side.axis, side.start[1 - side.axis], side.normal))
    if not (opposed or crossing):
        return {}, {}
    space = GrowthSpace.from_loops(domain, policy)
    anchors, sweeps = {}, []
    if opposed:
        sweeps, _ = _advance(opposed, size, patterns, ratio, floor or 0., policy, space, None)
        anchors = _overlap_anchors(opposed, sweeps, size, space, tol)
    # Mid-span clearance is uniform only for orthogonal barriers. An optional
    # coarsening prediction must not turn an uncertain next layer into a failure.
    if not crossing or len(space.oblique):
        return anchors, {}
    if len(opposed) != len(sides):
        try:
            sweeps, _ = _advance(sides, size, patterns, ratio, floor or 0., policy, space, None)
        except QuadLayerError:
            return anchors, {}
    return anchors, _free_depths(sweeps, crossing, space, tol)


def contact_anchors(domain, sides, size, patterns, ratio, floor, policy):
    return forecast_fronts(domain, sides, size, patterns, ratio, floor, policy, coarsen=False)[0]


def reserve_ordinary_fronts(prepared, topology, size, patterns, ratio, floor):
    for source in prepared:
        source.pop("line_coarsen_depths", None)
    if len(prepared) < 2 and not len(patterns):
        return
    fronts = [data["front"] * data["scale"] + data["origin"] for data in prepared]
    for domain in complement_domains(topology, fronts):
        owners = list(domain.hole_boundary_indices)
        if domain.boundary_index is not None:
            owners.append(domain.boundary_index)
        sides = [s for i in owners for s in front_sides(fronts[i], [i] * len(fronts[i]))]
        anchors, depths = forecast_fronts(domain, sides, size, patterns, ratio, floor, topology.tolerance)
        for i, spans in depths.items():
            prepared[i]["line_coarsen_depths"] = spans
        for i, points in anchors.items():
            prepared[i]["join_anchors"] = points


def validate_reserved_samples(points, xy, quads, outline, policy):
    """Keep each prediction only if its sampled one-ring passes local quality."""
    ids = np.asarray(outline, dtype=int)
    outline_xy = xy[ids]
    offending = []
    stations = []
    for point in points:
        index = np.argmin(np.linalg.norm(outline_xy - point, axis=1))
        if np.linalg.norm(outline_xy[index] - point) > policy.absolute:
            offending.append(point)
        else:
            stations.append((point, int(ids[index])))
    if stations:
        touched = quads[np.isin(quads, [i for _, i in stations]).any(axis=1)]
        aspect, jacobian = quad_shape(xy[touched], min_edge=policy.absolute)
        bad = set(touched[above_preferred_aspect(aspect) | (jacobian <= 0)].ravel())
        offending.extend(p for p, i in stations if i in bad)
    if offending:
        raise QuadLayerError("the reserved join stations cannot be sampled within local quality limits",
                             code="join_reservation_conflict", rejected=[list(p) for p in offending])


def sample_with_reservations(build, points):
    """Try all forecasts, then the compatible subset, then normal sampling."""
    try:
        return build(points), points, []
    except QuadLayerError as error:
        if not points or error.code in {"element_limit_exceeded", "numeric_range_exceeded"}:
            raise
        refused = {tuple(p) for p in error.context.get("rejected", points)}
    kept = [p for p in points if tuple(p) not in refused]
    try:
        return build(kept), kept, sorted(refused)
    except QuadLayerError as retry:
        if not kept or retry.code in {"element_limit_exceeded", "numeric_range_exceeded"}:
            raise
    return build([]), [], sorted(set(map(tuple, points)))
