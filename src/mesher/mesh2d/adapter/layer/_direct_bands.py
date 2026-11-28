"""Select straight, one-row strips between a sampled chain and a physical constraint."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ...generators._canonical import canonical_geometry
from .._contact_bridge import ContactBridge, _compatible_constraints, _qualified_runs
from ._pattern_index import PatternIndex
from ._geometry import BoxIndex


def _runs(values):
    """Return half-open runs of consecutive marked edges."""
    changes = np.diff(np.r_[False, values, False].astype(np.int8))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def _chain(axis, stations, support):
    result = np.empty((len(stations), 2))
    result[:, axis] = stations
    result[:, 1 - axis] = support
    return result


def _record(edge, axis, span, start, end, kind, reason=None):
    record = dict(source_edge=int(edge), target_kind=kind,
                  source_segment=_chain(axis, span, start).tolist(),
                  target_segment=_chain(axis, span, end).tolist())
    if reason:
        record["reason"] = reason
    return record


def _constraint_masks(lines, axis, stations, start, end, tol, *, paired_target=False):
    """Mark only cells touched by an incompatible line, and split at hard rungs."""
    lo, hi = sorted((start, end))
    left, right = stations[:-1], stations[1:]
    blocked = np.zeros(len(left), dtype=bool)
    cuts = set()
    for a, b in lines:
        normal = 1 - axis
        if abs(a[normal] - b[normal]) <= tol:
            support = a[normal]
            if support < lo - tol or support > hi + tol:
                continue
            first, last = sorted((a[axis], b[axis]))
            if lo + tol < support < hi - tol:
                # Include tips hitting a cap. Their node would split the cap.
                blocked |= (left <= last + tol) & (right >= first - tol)
            elif not paired_target or support != end:
                # A hard endpoint inside a lip edge cannot be erased.
                for point in (first, last):
                    blocked |= (left + tol < point) & (point < right - tol)
            continue
        point = a[axis]
        bottom, top = sorted((a[normal], b[normal]))
        if top < lo - tol or bottom > hi + tol:
            continue
        affected = (left - tol <= point) & (point <= right + tol)
        if not np.any(affected):
            continue
        if abs(b[axis] - point) > tol:
            # An oblique required seam has no orthogonal direct-row template.
            low_x, high_x = sorted((a[axis], b[axis]))
            blocked |= (left <= high_x + tol) & (right >= low_x - tol)
        elif lo + tol < bottom < hi - tol or lo + tol < top < hi - tol:
            blocked |= affected
        else:
            blocked |= (left + tol < point) & (point < right - tol)
            cuts.update(np.flatnonzero(np.abs(stations - point) <= tol).tolist())
    return blocked, cuts


def _endpoint_reservations(events, outer, stations, threshold, tol):
    """Leave staggered finite tips their shared seam instead of pinning a cap there."""
    reserved = defaultdict(list)
    supports = sorted(support for support in events if support != outer)
    for low, high in zip(supports, supports[1:]):
        if high - low + tol >= threshold:
            continue
        for first in events[low]:
            for second in events[high]:
                if min(first[1], second[1]) <= max(first[0], second[0]):
                    continue
                ends = [(a, b) for a, b in zip(first, second)
                        if tol < abs(a-b) < high-low
                        and stations[0] <= min(a, b) and max(a, b) <= stations[-1]]
                if len(ends) == 2:
                    # Both seams bound the same face. Keep that face together so
                    # its opposite caps and parity are chosen in a shared frame.
                    intervals = [(min(first[0], second[0]), max(first[1], second[1]))]
                else:
                    # Leave the neighboring whole cell on each side free to
                    # terminate a slanted connection at the actual finite tip.
                    intervals = []
                    for a, b in ends:
                        i = max(0, np.searchsorted(stations, min(a, b), side="left") - 1)
                        j = min(len(stations)-1, np.searchsorted(stations, max(a, b), side="right"))
                        intervals.append((stations[i], stations[j]))
                reserved[low].extend(intervals)
                reserved[high].extend(intervals)
    return reserved


def _fixed_bridges(axis, stations, start, end, fixed_stations, lines, eligible, tol):
    """Pair frozen lips by their actual ordered edges between common end stations."""
    target = _chain(axis, np.unique(fixed_stations), end)
    for begin, stop in _runs(eligible):
        source = _chain(axis, stations[begin:stop+1], start)
        for pair in _qualified_runs(axis, source, target):
            lips = pair if start < end else tuple(reversed(pair))
            yield from _compatible_constraints(ContactBridge(axis, lips, (), 0), lines, tol)


def direct_side_candidates(edge, source, target, anchors, patterns, obstacles,
                           threshold, tol, *, fixed_target=False):
    """Sweep full source edges to consecutive narrow, visible physical supports.

    World-space supports and stations must share coordinate identities. Target
    endpoints bound its finite extent; anchors are mandatory target stations.
    Obstacles can restrict the sweep but never become new destination lines.
    """
    bridges, records, declined = [], [], []
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if not threshold or len(source) < 2:
        return bridges, records, declined
    axis = int(np.argmax(np.abs(source[-1] - source[0])))
    normal = 1 - axis
    support, outer = source[0, normal], target[0, normal]
    if (np.any(source[:, normal] != support) or target[1, normal] != outer
            or abs(outer - support) <= tol):
        return bridges, records, declined
    sign = np.sign(outer - support)
    stations = source[:, axis]
    if stations[-1] < stations[0]:
        stations = stations[::-1]
    if np.any(np.diff(stations) <= tol):
        return bridges, records, declined
    left, right = stations[:-1], stations[1:]
    if isinstance(patterns, PatternIndex):
        low = np.minimum(source.min(axis=0), target.min(axis=0))
        high = np.maximum(source.max(axis=0), target.max(axis=0))
        patterns = patterns.lines[patterns.query(low, high, tol)]
    patterns = np.asarray(patterns, dtype=float).reshape(-1, 2, 2)
    boundaries = np.asarray(obstacles, dtype=float).reshape(-1, 2, 2)
    lines = np.concatenate((patterns, boundaries))
    low = np.minimum(source.min(axis=0), target.min(axis=0)) - tol
    high = np.maximum(source.max(axis=0), target.max(axis=0)) + tol
    lines = lines[np.all((lines.max(axis=1) >= low) & (lines.min(axis=1) <= high), axis=1)]
    events = defaultdict(list)
    for a, b in patterns:
        distance = (a[normal] - support) * sign
        if (a[normal] == b[normal] and tol < distance < abs(outer - support) - tol
                and max(a[axis], b[axis]) >= left[0] and min(a[axis], b[axis]) <= right[-1]):
            events[a[normal]].append(sorted((a[axis], b[axis])))
    events[outer] = [sorted(target[:, axis])]
    reserved = _endpoint_reservations(events, outer, stations, threshold, tol)
    anchors = np.asarray(anchors, dtype=float).reshape(-1, 2)
    anchor_stations = anchors[np.abs(anchors[:, normal] - outer) <= tol, axis]
    # A following narrow gap inherits only stations reached by the previous row.
    previous = np.full(len(left), support)
    for end, intervals in sorted(events.items(), key=lambda item: sign * item[0]):
        kind = "outline" if end == outer else "pattern"
        covered = np.zeros(len(left), dtype=bool)
        touched = np.zeros(len(left), dtype=bool)
        for first, last in intervals:
            covered |= (left >= first - tol) & (right <= last + tol)
            touched |= (left < last - tol) & (right > first + tol)
        for start in np.unique(previous[touched & np.isfinite(previous)]):
            active = (previous == start) & touched
            width = abs(end - start)
            previous[active] = np.nan
            if width + tol >= threshold:
                continue
            paired = fixed_target and end == outer
            blocked, cuts = _constraint_masks(lines, axis, stations, start, end, tol,
                                               paired_target=paired)
            reasons = np.full(len(left), "", dtype=object)
            reasons[~covered] = "partial_source_edge"
            reasons[blocked] = "hard_constraint"
            for first, last in reserved[end]:
                reasons[(left < last - tol) & (right > first + tol)] = "shared_endpoint_seam"
            if paired:
                eligible = active & (reasons == "")
                reasons[eligible] = "incompatible_fixed_target"
                for bridge in _fixed_bridges(axis, stations, start, end, anchor_stations, lines,
                                             eligible, tol):
                    span = bridge.lips[0][[0, -1], axis]
                    passed = (left >= span[0]) & (right <= span[1])
                    reasons[passed] = ""
                    bridges.append(bridge)
                    records.append(_record(edge, axis, span, start, end, kind))
            elif end == outer:
                indices = np.clip(np.searchsorted(stations, anchor_stations) - 1, 0, len(left)-1)
                inside = ((anchor_stations > left[indices]+tol) &
                          (anchor_stations < right[indices]-tol))
                reasons[indices[inside]] = "target_anchor"
            for reason in sorted(set(reasons[active]) - {""}):
                for begin, stop in _runs(active & (reasons == reason)):
                    declined.append(_record(edge, axis, stations[[begin, stop]], start, end, kind, reason))
            if paired:
                continue
            eligible = active & (reasons == "")
            previous[eligible] = end
            for begin, stop in _runs(eligible):
                splits = [begin, *sorted(k for k in cuts if begin < k < stop), stop]
                for a, b in zip(splits, splits[1:]):
                    section = stations[a:b+1]
                    lips = tuple(_chain(axis, section, value) for value in sorted((start, end)))
                    bridges.append(ContactBridge(axis, lips, (), 0))
                    records.append(_record(edge, axis, section[[0, -1]], start, end, kind))
    return bridges, records, declined


def direct_band_candidates(plan, data):
    """Find direct rows for one constrained layer, excluding competing corner strips."""
    bridges, records, declined = [], [], []
    ratio = data["min_expand_ratio"]
    if not ratio:
        return bridges, records, declined
    mesh = data["_source_mesh"]
    ids = np.concatenate([chain[:-1] for chain in data["ids"]])
    target = plan.front_anchors * data["scale"] + data["origin"]
    input_points = {tuple(data["xy"][node]): mesh.nodes[node, :2]
                    for node in data.get("outline_anchor_ids", ())}
    for index, point in enumerate(plan.front_anchors):
        if tuple(point) in input_points:
            target[index] = input_points[tuple(point)]
    seams = [seam.points[[0, -1]] * data["scale"] + data["origin"] for seam in plan.seams]
    seed = mesh.nodes[ids, :2]

    def snap(physical):
        bounds, (source,), lines = canonical_geometry(target, [seed], [*physical, *seams],
                                                       data["tolerance"])
        return bounds, source, lines, len(physical)

    target, source, lines, count = data["pattern_records"].index.canonical_region(
        np.vstack((target, seed, *seams)), data["tolerance"].absolute, 0., snap)
    target_indices = {tuple(p): i for i, p in enumerate(plan.front_anchors)}
    corners = [target_indices[tuple(p)] for p in plan.front]
    source_starts = np.cumsum([0, *(len(c) - 1 for c in data["ids"])])
    # Other source/target sides also bound the available space in concavities.
    # Include source corners only; subdivided lips are already represented by stations.
    boundaries = [source[source_starts[:-1]], target[corners]]
    obstacles = np.concatenate([*(np.stack((p, np.roll(p, -1, axis=0)), axis=1)
                                  for p in boundaries), lines[count:]])
    threshold, tol = data["world_h"] * ratio, data["tolerance"].absolute
    physical, _ = PatternIndex.region_snapshot(lines[:count], np.vstack((source, target)), tol)
    for i, head in enumerate(corners):
        tail = corners[(i+1) % len(corners)]
        chain = source[np.arange(source_starts[i], source_starts[i+1]+1) % len(source)]
        if tail <= head:
            tail += len(target)
        anchors = target[np.arange(head, tail + 1) % len(target)]
        new, mapped, skipped = direct_side_candidates(
            i, chain, anchors[[0, -1]], anchors, physical, obstacles, threshold, tol,
            fixed_target=data["fixed_outer_boundary"])
        bridges.extend(new)
        records.extend(mapped)
        declined.extend(skipped)
    if len(bridges) > 1:
        lower, upper = np.asarray([bridge.bounds for bridge in bridges]).transpose(1, 0, 2)
        index = BoxIndex(lower, upper)
        keep = []
        for i, record in enumerate(records):
            neighbours = index.query(lower[i], upper[i])
            overlap = np.minimum(upper[i], upper[neighbours]) - np.maximum(lower[i], lower[neighbours])
            if np.any((neighbours != i) & np.all(overlap > tol, axis=1)):
                declined.append(dict(record, reason="overlapping_direct_runs"))
            else:
                keep.append(i)
        bridges = [bridges[i] for i in keep]
        records = [records[i] for i in keep]
    # If joint certification needs a subset, first preserve sides that can
    # be mapped as a whole before committing to any partial junction.
    affected = {record["source_edge"] for record in declined}
    order = sorted(range(len(bridges)), key=lambda i: records[i]["source_edge"] in affected)
    return [bridges[i] for i in order], [records[i] for i in order], declined
