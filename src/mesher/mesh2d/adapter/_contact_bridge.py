"""One-row quadrilateral bridges between sampled, mutually facing fronts."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import chain

import numpy as np

from .layer._pattern_index import PatternIndex

from .layer._geometry import BoxIndex


@dataclass
class ContactBridge:
    axis: int  # tangent
    lips: tuple  # low then high normal support, both in increasing tangent order
    owners: tuple
    layer: int
    run: dict | None = None

    @property
    def bounds(self):
        points = np.vstack(self.lips)
        return points.min(axis=0), points.max(axis=0)

    @property
    def caps(self):
        a, b = self.lips
        return [(a[0], b[0]), (a[-1], b[-1])]


def _samples(support, axis, lo, hi, segments, tol):
    """Read a consecutive run of actual edges; a coincident isolated node is insufficient."""
    links = segments.get((axis, support), ())
    start = bisect_left(links, (lo - tol,))
    stop = bisect_left(links, (hi + tol,))
    spans = [(a, b) for a, b in links[start:stop] if b <= hi+tol]
    if not spans or any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
        return None
    stations = [spans[0][0], *(b for _, b in spans)]
    xy = np.column_stack((stations, np.full(len(stations), support)))
    return xy if axis == 0 else xy[:, ::-1]


def edge_stations(edges):
    result = {}
    for a, b in edges:
        tangent = int(a[0] == b[0])
        if a[1-tangent] != b[1-tangent]:
            continue
        support = a[1-tangent]
        result.setdefault((tangent, support), set()).add(tuple(sorted((a[tangent], b[tangent]))))
    return {key: sorted(spans) for key, spans in result.items()}


def _mesh_stations(mesh):
    quads = mesh.elements
    pairs = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2)
    keys = np.unique(np.sort(pairs, axis=1), axis=0)
    return edge_stations(mesh.nodes[keys, :2])


def _guide_inside(line, low, high, tol):
    p, q = line
    tangent = int(p[0] == q[0])
    n = 1 - tangent
    return (low[n] + tol < p[n] < high[n] - tol
            and min(max(p[tangent], q[tangent]), high[tangent])
            > max(min(p[tangent], q[tangent]), low[tangent]) + tol)


def _qualified_runs(axis, first, second):
    """Keep whole compatible cells and use common stations for straight end caps."""
    width = abs(second[0, 1 - axis] - first[0, 1 - axis])
    _, left, right = np.intersect1d(first[:, axis], second[:, axis], return_indices=True)
    good = []
    # Common end stations define straight caps. Unequal intermediate spacing
    # is allowed if the ordered frozen edges still admit a one-to-one match.
    roundoff = 8 * max(np.spacing(np.abs(first).max()), np.spacing(np.abs(second).max()))
    for a, b, c, d in zip(left, left[1:], right, right[1:]):
        compatible = (b - a == d - c and
                      width <= min(np.diff(first[a:b+1, axis]).min(),
                                   np.diff(second[c:d+1, axis]).min()) + roundoff)
        good.append(compatible)
    bounds = np.flatnonzero(np.diff(np.r_[False, good, False].astype(bool))).reshape(-1, 2)
    for begin, end in bounds:
        yield first[left[begin]:left[end]+1], second[right[begin]:right[end]+1]


def _belongs_to_pair(bridge, growth):
    low, high = bridge.bounds
    ticks = growth.axes
    window = tuple(slice(np.searchsorted(a, lo, side="right")-1, np.searchsorted(a, hi))
                   for a, lo, hi in zip(ticks, low, high))
    labels = growth.assignments[window]
    valid = bridge.layer * growth.stride + np.asarray(bridge.owners)
    return labels.size and np.all(np.isin(labels, valid))


def _compatible_constraints(bridge, lines, tol, *, growth=None, reports=None):
    """Retain complete pairs between shared cap stations outside local conflicts."""
    first, second = bridge.lips
    axis = bridge.axis
    normal = 1 - axis
    low, high = bridge.bounds
    # _qualified_runs pairs the same number of edges between common stations.
    # A perpendicular cap can end only at one of these shared positions.
    indices = np.flatnonzero(first[:, axis] == second[:, axis])
    stations = first[indices, axis]
    reasons = np.full(len(stations) - 1, "", dtype=object)
    cuts = {0, len(stations) - 1}

    def section(begin, stop):
        a, b = indices[[begin, stop]]
        return ContactBridge(axis, (first[a:b+1], second[a:b+1]), bridge.owners, bridge.layer)

    if isinstance(lines, PatternIndex):
        lines = lines.lines[lines.query(low, high, tol)]
    for p, q in lines:
        tangent = int(p[0] == q[0])
        n = 1 - tangent
        if not low[n] - tol <= p[n] <= high[n] + tol:
            continue
        left, right = sorted((p[tangent], q[tangent]))
        if right < low[tangent] - tol or left > high[tangent] + tol:
            continue
        finite_crossing = False
        if tangent == axis:
            if not low[normal] + tol < p[normal] < high[normal] - tol:
                continue
        else:
            station = p[axis]
            middle_tip = any(low[normal] + tol < v < high[normal] - tol for v in (left, right))
            cap = np.searchsorted(stations, station - tol)
            if not middle_tip and cap < len(stations) and abs(stations[cap] - station) <= tol:
                cuts.add(cap)
                continue
            left = right = station
            finite_crossing = middle_tip
        # A finite interior endpoint on a cap needs an additional node.
        # Reserve both adjacent pairs when that cap is a shared station.
        begin = np.searchsorted(stations[1:], left - tol)
        stop = np.searchsorted(stations[:-1], right + tol, side="right")
        if finite_crossing:
            # The crossing needs additional nodes across the gap. Leave the
            # adjacent pair available to transition back to the one-edge cap.
            for i in (begin - 1, stop):
                if 0 <= i < len(reasons) and not reasons[i]:
                    reasons[i] = "transition_at_cap"
        reasons[begin:stop] = "hard_constraint"

    if growth is not None and not _belongs_to_pair(bridge, growth):
        for i in range(len(reasons)):
            if not _belongs_to_pair(section(i, i + 1), growth):
                reasons[i] = "shared_contact_region"
    cuts.update((np.flatnonzero(reasons[1:] != reasons[:-1]) + 1).tolist())
    cuts = sorted(cuts)
    viable = []
    for a, b in zip(cuts, cuts[1:]):
        if not reasons[a]:
            viable.append(section(a, b))
        elif reports is not None:
            _report_seed_interval(bridge, stations[a], stations[b], reasons[a], reports)
    return viable


def _report_seed_interval(bridge, lo, hi, reason, reports):
    for i, owner in enumerate(bridge.owners):
        source, target = bridge.lips[i][[0, -1]].copy(), bridge.lips[1-i][[0, -1]].copy()
        target[:, bridge.axis] = source[:, bridge.axis] = (lo, hi)
        reports.append((bridge.layer, owner, dict(source_segment=source.tolist(), target_segment=target.tolist(),
                        method="constrained", target_kind="seed", spacing_exception=False, reason=reason)))


def contact_bridges(growth, layer, samples, patterns, tol, threshold, reports):
    """Pair visible strips whose measured advances meet across their shared interval."""
    sides = []
    for owner, records in growth.widths[layer].items():
        for record in records:
            a, b = record["source_segment"]
            tangent = int(a[0] == b[0])
            n = 1-tangent
            normal = (1 if b[tangent] > a[tangent] else -1) * (1 if tangent == 0 else -1)
            for row in record["widths"]:
                lo, hi = row["interval"]
                end = a[n] + normal * row["actual_width"]
                sides.append((tangent, normal, a[n], lo, hi, end, owner))
    # The comparison is local in both coordinates, even with many disconnected seeds.
    bounds = []
    for axis, _, support, lo, hi, end, _ in sides:
        low = (lo, min(support, end))
        high = (hi, max(support, end))
        bounds.append((low, high) if axis == 0 else (low[::-1], high[::-1]))
    if not bounds:
        return []
    lower, upper = np.asarray(bounds).transpose(1, 0, 2)
    index = BoxIndex(lower, upper, tol)
    bridges = []
    for i, (axis, sign, support, lo, hi, end, owner) in enumerate(sides):
        if sign < 0:
            continue
        for j in index.query(lower[i]-tol, upper[i]+tol):
            axis2, sign2, far, low, high, meet, other = sides[j]
            if axis2 != axis or sign2 != -1 or far <= support + tol or abs(meet-end) > tol:
                continue
            begin, finish = max(lo, low), min(hi, high)
            if finish - begin <= tol:
                continue
            first = _samples(support, axis, begin, finish, samples, tol)
            second = _samples(far, axis, begin, finish, samples, tol)
            if first is None or second is None:
                continue
            compatible = []
            for lips in _qualified_runs(axis, first, second):
                bridge = ContactBridge(axis, lips, (owner, other), layer)
                lo_pair, hi_pair = lips[0][[0, -1], axis]
                compatible.append((lo_pair, hi_pair))
                bridges.extend(_compatible_constraints(bridge, patterns, tol, growth=growth,
                                                       reports=reports if threshold else None))
            if threshold and far-support + tol < threshold:
                # Only report the unmatched portions of a partially compatible contact.
                chain = ContactBridge(axis, (first, second), (owner, other), layer)
                for left, right in [*compatible, (finish, finish)]:
                    if left-begin > tol:
                        _report_seed_interval(chain, begin, left, "incompatible_seed_edges_or_gap", reports)
                    begin = right
    # A three-way corner or perpendicular contact may claim the same rectangle.
    # Keep ordinary jointly constrained construction at that junction.
    if len(bridges) > 1:
        lower, upper = np.asarray([b.bounds for b in bridges]).transpose(1, 0, 2)
        index = BoxIndex(lower, upper)
        independent = []
        for i, b in enumerate(bridges):
            if any(j != i and np.all(np.minimum(upper[i], upper[j]) - np.maximum(lower[i], lower[j]) > tol)
                   for j in index.query(lower[i], upper[i])):
                if threshold:
                    _report_seed_interval(b, lower[i, b.axis], upper[i, b.axis], "overlapping_direct_runs", reports)
            else:
                independent.append(b)
        bridges = independent
    return sorted(bridges, key=lambda b: (*b.lips[0][0], *b.lips[1][-1]))


def bridge_guides(growth, bridges, removable, tol):
    """Leave room outside each cap for the transition to the ordinary bisector."""
    result = []
    for line in growth.constraints:
        if tuple(map(tuple, line)) not in removable:
            result.append(line)
            continue
        start, end = line
        tangent = int(start[0] == end[0])
        cuts = []
        for bridge in bridges:
            if len(bridge.owners) == 1:
                continue
            low, high = bridge.bounds
            if bridge.axis == tangent and _guide_inside(line, low, high, tol):
                pitch = np.diff(bridge.lips[0][:, tangent])
                cuts.append((low[tangent]-pitch[0], high[tangent]+pitch[-1]))
        if not cuts:
            result.append(line)
            continue
        begin, stop = sorted((start[tangent], end[tangent]))
        def retain(left, right):
            if right - left > tol:
                a, b = list(start), list(end)
                a[tangent], b[tangent] = left, right
                result.append((tuple(a), tuple(b)))
        for lo, hi in sorted(cuts):
            retain(begin, min(stop, lo))
            begin = max(begin, hi)
        retain(begin, stop)
    return result


def _covers(lines, axis, support, lower, upper, tol):
    on_line = np.all(np.abs(lines[:, :, 1-axis] - support) <= tol, axis=1)
    reached = lower
    for start, end in sorted(map(tuple, np.sort(lines[on_line, :, axis], axis=1))):
        if start > reached + tol:
            break
        reached = max(reached, end)
        if reached >= upper - tol:
            return True
    return False


def _projected_bridges(domain, growth, layer, samples, target_index, wall_count, threshold, tol):
    """Project onto finite physical guides or the wall reached by this owner's sweep."""
    from .layer._direct_bands import direct_side_candidates

    wall = np.asarray(domain.outer_outline) if domain.boundary_index is None else np.empty((0, 2))
    obstacles = np.concatenate((growth.space.edges, np.asarray(growth.constraints).reshape(-1, 2, 2)))
    targets = target_index.lines
    obstacle_index = BoxIndex(obstacles.min(axis=1), obstacles.max(axis=1), tol)
    wall_anchors = BoxIndex(wall, wall, tol)
    accepted, reports = [], []
    for owner, records in growth.widths[layer].items():
        for edge, record in enumerate(records):
            a, b = np.asarray(record["source_segment"])
            axis = int(a[0] == b[0])
            n = 1 - axis
            sign = np.sign(b[axis] - a[axis]) * (1 if axis == 0 else -1)
            for row in record["widths"]:
                width = row["actual_width"]
                if width <= tol:
                    continue
                lo, hi = row["interval"]
                # The free advance may end on an artificial bisector. Only actual
                # walls and physical lines within this sweep can own projected lips.
                support = a[n] + sign * width
                lower, upper = a.copy(), b.copy()
                lower[axis], upper[axis] = lo, hi
                lower[n], upper[n] = sorted((a[n], support))
                ids = target_index.query(lower, upper, tol)
                if not len(ids):
                    continue
                candidates = targets[ids]
                distances = sign * (candidates[:, 0, n] - a[n])
                nearby = ((np.abs(candidates[:, 1, n] - candidates[:, 0, n]) <= tol)
                          & (distances > tol) & (distances + tol < threshold)
                          & (distances <= width + tol) & (candidates[:, :, axis].min(axis=1) < hi)
                          & (candidates[:, :, axis].max(axis=1) > lo))
                if not np.any(nearby):
                    continue
                source = _samples(a[n], axis, lo, hi, samples, tol)
                if source is None:
                    continue
                target = source[[0, -1]].copy()
                target[:, n] = support
                walls, lines = candidates[ids < wall_count], candidates[ids >= wall_count]
                anchors = wall[wall_anchors.query(target.min(axis=0), target.max(axis=0))]
                blockers = obstacles[obstacle_index.query(lower, upper)]
                bridges, mapped, declined = direct_side_candidates(
                    edge, source, target, anchors, lines, blockers, threshold, tol, fixed_target=False)
                for bridge, report in chain(zip(bridges, mapped), ((None, r) for r in declined)):
                    report = dict(report)
                    if report["target_kind"] == "outline":
                        segment = np.asarray(report["target_segment"])
                        lower, upper = np.sort(segment[:, axis])
                        if not _covers(walls, axis, support, lower, upper, tol):
                            if not _covers(lines, axis, support, lower, upper, tol):
                                continue
                            report["target_kind"] = "pattern"
                    report["method"] = "constrained"
                    report["spacing_exception"] = False
                    reports.append((layer, owner, report))
                    if bridge is not None:
                        bridge.layer, bridge.owners, bridge.run = layer, (owner,), report
                        if _belongs_to_pair(bridge, growth):
                            accepted.append(bridge)
                        else:
                            report["reason"] = "shared_contact_region"
    return accepted, reports


def build_contact_patch(domain, frozen, growth, sizes, patterns, floor, cap, policy, limit,
                        *, patch_domain=None, fixed_chains=None, row_guides=()):
    """Sample shared fronts once per bridge decision, then assemble one domain mesh."""
    from ._constrained import build_constrained_region
    from .layer._types import QuadLayerError

    tol = policy.absolute
    fixed = ([np.vstack((p, p[:1])) for p in frozen] if fixed_chains is None else fixed_chains)
    target = patch_domain if patch_domain is not None else domain
    samples = edge_stations((a, b) for loop in fixed for a, b in zip(loop, loop[1:]))
    seams = {tuple(map(tuple, (s.start, s.end))) for step in growth.seams_history for s in step}
    active = {tuple(map(tuple, (s.start, s.end))) for step in growth.history for s in step}
    removable = seams - active
    region = np.asarray(target.outer_outline)
    physical = PatternIndex.of(patterns)
    local = physical.regional_lines(region, tol)
    if len(row_guides):
        local = [*local, *row_guides]
    required = [*local, *(g for g in growth.constraints if tuple(map(tuple, g)) not in removable)]
    required_index, _ = PatternIndex.region_snapshot(np.asarray(required).reshape(-1, 2, 2), region, tol)
    if floor:
        from ._contact import logical_loop
        wall = domain.outer_outline if domain.boundary_index is None else np.empty((0, 2))
        corners = logical_loop(wall)
        walls = np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)
        targets = np.asarray([*walls, *local]).reshape(-1, 2, 2)
        target_index, target_ids = PatternIndex.region_snapshot(targets, region, tol)
        wall_count = int(np.searchsorted(target_ids, len(walls)))

    def build(selected):
        guides = bridge_guides(growth, selected, removable, tol) if selected else growth.constraints
        caps = [end for bridge in selected for end in bridge.caps]
        def construct(lines):
            return build_constrained_region(
                target.outer_outline, target.holes, fixed_chains=fixed,
                pattern_lines=[*lines, *row_guides, *guides, *caps], physical_pattern_count=len(lines),
                sizing_patterns=[*lines, *row_guides] if len(row_guides) else lines,
                element_size=sizes[-1], min_expand_ratio=floor, bridges=selected,
                size_at=lambda x, y: growth.size_at(x, y, sizes[-1]), max_transition_count=cap,
                tolerance=policy, max_added_elements=limit)

        points = np.vstack((region, *target.holes, *fixed, *row_guides, *guides, *caps))
        return physical.canonical_region(points, tol, max(sizes) * floor, construct)

    def try_bridges(selected):
        try:
            return build(selected)
        except QuadLayerError as error:
            if error.code not in {"unsupported_boundary_parity", "fixed_boundary_conflict",
                                  "line_constraints_infeasible", "feature_below_resolution",
                                  "unmeshable_section_layout", "invalid_section_boundary"}:
                raise
            return None

    selected, reports = [], []
    patch = None
    samples_dirty = False
    for layer in range(len(sizes)):
        if not growth.widths[layer]:
            break
        if layer and samples_dirty:
            # Read the actual subdivisions of the preceding front, including
            # any parity cuts. Later bridges preserve those subdivisions.
            samples = _mesh_stations(patch.mesh)
            samples_dirty = False
        threshold = sizes[layer] * floor if floor else 0.
        candidates = contact_bridges(growth, layer, samples, required_index, tol, threshold, reports)
        if floor:
            projected, decisions = _projected_bridges(
                domain, growth, layer, samples, target_index, wall_count, threshold, tol)
            reports.extend(decisions)
            all_candidates = [*candidates, *projected]
            if projected:
                low, high = np.asarray([b.bounds for b in all_candidates]).transpose(1, 0, 2)
                index = BoxIndex(low, high)
                for i in range(len(candidates), len(all_candidates)):
                    neighbors = index.query(low[i], high[i])
                    overlaps = np.minimum(high[neighbors], high[i]) - np.maximum(low[neighbors], low[i])
                    if np.any((neighbors != i) & np.all(overlaps > tol, axis=1)):
                        all_candidates[i].run["reason"] = "overlapping_direct_runs"
                    else:
                        candidates.append(all_candidates[i])
        if candidates:
            trial = try_bridges([*selected, *candidates])
            if trial is not None:
                patch = trial
                selected.extend(candidates)
                samples_dirty = True
            elif len(candidates) > 1:
                # Preserve viable bridges when just one cap needs an extra
                # node for the neighbouring faces' parity.
                for candidate in candidates:
                    trial = try_bridges([*selected, candidate])
                    if trial is not None:
                        patch = trial
                        selected.append(candidate)
                        samples_dirty = True
            if floor:
                applied = {id(b) for b in selected}
                for b in candidates:
                    if len(b.owners) == 2 and id(b) not in applied:
                        low, high = b.bounds
                        _report_seed_interval(b, low[b.axis], high[b.axis], "incompatible_patch_boundary", reports)
        if patch is None:
            patch = build([])
            samples_dirty = True
    patch = build([]) if patch is None else patch
    selected_ids = {id(b.run) for b in selected if b.run is not None}
    for _, _, record in reports:
        if id(record) in selected_ids:
            record.update(method="direct", reason="source_spacing_inherited")
        else:
            record.setdefault("reason", "incompatible_patch_boundary")
    return patch, selected, reports
