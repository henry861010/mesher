"""Local Quad4 joins between two sampled material boundaries."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._constrained import build_constrained_region
from ._contact import _advance, Side
from ._contact_bridge import ContactBridge, _qualified_runs, _compatible_constraints
from ._free_faces import attach, pairs, key
from ._quality import quad_shape
from .layer._geometry import BoxIndex, area, point_location, segment_contacts
from .layer._types import QuadLayerError


@dataclass
class Run:
    nodes: list
    points: np.ndarray
    axis: int
    normal: int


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


def runs(loop):
    """Maximal straight material runs, split also at a wall or an open endpoint."""
    xy = loop.xy
    delta = np.roll(xy, -1, axis=0) - xy
    axes = np.argmax(abs(delta), axis=1)
    direction = np.sign(delta[np.arange(len(xy)), axes]).astype(int)
    active = np.array([o is not None for o in loop.owners])
    starts = np.flatnonzero(active & ((axes != np.roll(axes, 1)) | (direction != np.roll(direction, 1))
                                      | ~np.roll(active, 1)))
    result = []
    for start in starts:
        i = start
        ids = [int(i)]
        while True:
            i = (i + 1) % len(xy)
            ids.append(int(i))
            if not active[i] or axes[i] != axes[start] or direction[i] != direction[start]:
                break
        axis = int(axes[start])
        normal = int(direction[start] if axis == 0 else -direction[start])
        result.append(Run([loop.ids[i] for i in ids], xy[ids], axis, normal))
    return result


def witnesses(loops, space, size, patterns, ratio, floor, policy):
    """Intersect the locally visible strips and corner sweeps on one common snapshot."""
    sides = [Side(tuple(r.points[0]), tuple(r.points[-1]), i)
             for i, loop in enumerate(loops) for r in runs(loop)]
    sweeps, _ = _advance(sides, size, patterns, ratio, floor, policy, space, None)
    if not sweeps:
        return {}
    bounds = np.asarray([s.bounds for s in sweeps])
    index = BoxIndex(bounds[:, :2], bounds[:, 2:], policy.absolute)
    events = {}
    for i, s in enumerate(sweeps):
        for j in index.query(bounds[i, :2], bounds[i, 2:]):
            if j <= i or sweeps[j].side.owner == s.side.owner:
                continue
            owners = key(s.side.owner, sweeps[j].side.owner)
            lo = np.maximum(bounds[i, :2], bounds[j, :2])
            hi = np.minimum(bounds[i, 2:], bounds[j, 2:])
            events.setdefault(owners, []).append((lo + (hi-lo)*.5, s.side, sweeps[j].side))
    return events


def _lip(run, lo, hi, margin):
    pts, ids = run.points, run.nodes
    if pts[0, run.axis] > pts[-1, run.axis]:
        pts, ids = pts[::-1], ids[::-1]
    values = pts[:, run.axis]
    start = np.clip(np.searchsorted(values, lo, side="right")-1, 0, len(values)-2)
    stop = np.clip(np.searchsorted(values, hi), start+1, len(values)-1)
    start, stop = max(0, start - margin), min(len(pts) - 1, stop + margin)
    return pts[start:stop+1], ids[start:stop+1]


def _footprint(left, right, axis):
    # The two cap steps may need different supports to give a corner-only
    # encounter a positive-width connection between its frozen edges.
    low, high = left[0, 1-axis], right[0, 1-axis]

    def cap(p, q, fraction):
        if p[axis] == q[axis]:
            return []
        support = low + (high-low)*fraction
        a, b = p.copy(), q.copy()
        a[1-axis] = b[1-axis] = support
        return [a, b]
    up, down = .5, .5
    if right[0, axis] >= left[-1, axis]:
        up, down = 1/3, 2/3
    elif left[0, axis] >= right[-1, axis]:
        up, down = 2/3, 1/3
    return np.array([*left, *cap(left[-1], right[-1], up), *right[::-1],
                     *cap(right[0], left[0], down)])


def _in_free_space(polygon, face, lips, tol):
    """Only the two declared welds may touch existing material or the wall."""
    fixed = {key(tuple(a), tuple(b)) for lip in lips for a, b in zip(lip, lip[1:])}
    tips = {tuple(p) for lip in lips for p in lip}
    lo, hi = polygon.min(axis=0)-tol, polygon.max(axis=0)+tol
    corners = list(map(tuple, polygon))
    for loop in face.loops:
        if np.any(loop.xy.max(0) < lo) or np.any(loop.xy.min(0) > hi):
            continue
        for owner, (a, b) in zip(loop.owners, pairs(list(map(tuple, loop.xy)))):
            p, q = np.asarray(a), np.asarray(b)
            if key(a, b) in fixed or np.any(np.maximum(p, q) < lo) or np.any(np.minimum(p, q) > hi):
                continue
            if owner is None:
                # A cap can run along the wall. No part of a wall segment
                # may pass through the interior, including a short reentrant notch.
                if any(point_location(v, face.outer.xy, tol) < 0 for v in polygon):
                    return False
                stations = [p, q]
                for start, end in pairs(list(polygon)):
                    stations.extend(segment_contacts(p, q, start, end, tol))
                stations.sort(key=lambda v: np.dot(v - p, q - p))
                if any(point_location((u + v) * .5, polygon, tol) == 1 for u, v in zip(stations, stations[1:])):
                    return False
                continue
            if point_location((p+q)*.5, polygon, tol) >= 0:
                return False
            for start, end in pairs(corners):
                for hit in segment_contacts(p, q, np.asarray(start), np.asarray(end), tol):
                    if not any(np.linalg.norm(hit-np.array(v)) <= tol for v in (a, b) if v in tips):
                        return False
    return True


def candidates(face, loops, events, tol, *, margin=0):
    """Only consider opposed supports contributing to the same collision."""
    layouts = []
    sides = {i: runs(loops[i]) for pair in events for i in pair}
    for (a, b), witnesses_ in events.items():
        for r in sides[a]:
            for s in sides[b]:
                if r.axis != s.axis or r.normal == s.normal:
                    continue
                axis, normal = r.axis, 1-r.axis
                first, second = (r, s) if r.normal > 0 else (s, r)
                gap = second.points[0, normal] - first.points[0, normal]
                if gap <= tol:
                    continue
                ranges = [sorted(run.points[[0, -1], axis]) for run in (first, second)]
                lo, hi = max(v[0] for v in ranges), min(v[1] for v in ranges)
                # A side may meet a miter represented by its adjacent side.

                def incident(run, side):
                    ends = {tuple(run.points[0]), tuple(run.points[-1])}
                    return (side.start in ends or side.end in ends or
                            (side.axis == axis and side.start[normal] == run.points[0, normal]
                             and point_location_on_run(run, side)))
                if not any(incident(r, x if x.owner == a else y) and incident(s, y if y.owner == b else x)
                           and first.points[0, normal]-tol <= p[normal] <= second.points[0, normal]+tol
                           and min(lo, hi)-tol <= p[axis] <= max(lo, hi)+tol
                           for p, x, y in witnesses_):
                    continue
                left, li = _lip(first, lo, hi, margin)
                right, ri = _lip(second, lo, hi, margin)
                polygon = _footprint(left, right, axis)
                if _in_free_space(polygon, face, (left, right), tol):
                    layouts.append(JoinLayout(gap + max(0., lo-hi), abs(area(polygon-polygon[0])),
                                    tuple(map(tuple, polygon)), ((a, b) if first is r else (b, a)), left, right, li, ri))
    return sorted(layouts, key=lambda item: (item.distance, item.area, item.perimeter))


def point_location_on_run(run, side):
    low, high = sorted(run.points[[0, -1], run.axis])
    return low <= side.start[run.axis] <= high and low <= side.end[run.axis] <= high


def build_join(mesh, layout, patterns, previous, size, policy, cap):
    owners, left, right = layout.sources, layout.left, layout.right
    li, ri = layout.left_ids, layout.right_ids
    polygon = np.asarray(layout.perimeter)
    pitch = min(size, *(np.median(np.linalg.norm(np.diff(lip, axis=0), axis=1)) for lip in (left, right)))
    target = float(previous if previous is not None else pitch)
    lines = patterns.regional_lines(polygon, policy.absolute)
    anchors = {tuple(p): i for lip, ids in ((left, li), (right, ri)) for p, i in zip(lip, ids)}
    axis = int(np.argmax(np.ptp(left, axis=0)))
    bridges, reports = [], []
    if left[0, axis] == right[0, axis] and left[-1, axis] == right[-1, axis]:
        for lips in _qualified_runs(axis, left, right):
            bridge = ContactBridge(axis, lips, owners, 0)
            bridges.extend(_compatible_constraints(bridge, lines, policy.absolute, reports=reports))
    guides = [*lines, *(end for bridge in bridges for end in bridge.caps)]
    best, errors = None, []
    # Comparing the strip decomposition with the ordinary four-sided units is
    # important even when only one segment is shed across the entire interface.
    for strips in (False, True):
        if strips and len(left) == len(right):
            continue
        try:
            patch = build_constrained_region(polygon, fixed_chains=[left, right], pattern_lines=guides,
                                             sizing_patterns=lines, bridges=bridges,
                                             element_size=target, tolerance=policy, max_added_elements=1_000_000,
                                             max_transition_count=cap, prefer_strips=strips)
            xy = patch.mesh.nodes[:, :2].copy()
            for node in patch.outer_outline:
                old = anchors.get(tuple(xy[node]))
                if old is not None:
                    xy[node] = mesh.nodes[old, :2]
            aspect, jac = quad_shape(xy[patch.mesh.elements], min_edge=policy.absolute)
            score = max(aspect.max(), 1 / max(jac.min(), np.finfo(float).tiny))
            if jac.min() <= 0 or not np.isfinite(score):
                continue
            value = (float(score), patch.mesh.element_count)
            if best is None or value < best[0]:
                best = (value, patch, float(aspect.max()), float(jac.min()))
        except QuadLayerError as err:
            if err.code in {"numeric_range_exceeded", "element_limit_exceeded"}:
                raise
            errors.append((err.code, str(err)))
    if best is None:
        raise QuadLayerError("no valid fixed-edge quadrangulation of the contact gap",
                             code="unmeshable_section_layout", reasons=errors)
    _, patch, aspect, jac = best
    combined, mapping = attach(mesh, patch.mesh, anchors)
    lip_edges = {key(i, j) for chain in (li, ri) for i, j in zip(chain, chain[1:])}
    boundary = list(map(int, mapping[patch.outer_outline]))
    perimeter_edges = [key(i, j) for i, j in pairs(boundary)]
    free = [e for e in perimeter_edges if e not in lip_edges]
    if not lip_edges.issubset(perimeter_edges) or len(free) + len(lip_edges) != len(boundary):
        raise QuadLayerError("a contact patch split a frozen edge", code="fixed_boundary_conflict")
    bridge_details = []
    for bridge in bridges:
        lo, hi = bridge.bounds
        bridge_details.append(dict(bounds=[lo.tolist(), hi.tolist()], added_elements=len(bridge.lips[0])-1))
        for i, lip in enumerate(bridge.lips):
            target_lip = bridge.lips[1-i]
            lengths = np.diff(target_lip[:, axis])
            reports.append((0, owners[i], dict(target_kind="seed", reason="paired_source_edges", method="direct",
                                               source_segment=lip[[0, -1]].tolist(), target_segment=target_lip[[0, -1]].tolist(),
                                               spacing_exception=False, edge_length_range=[float(lengths.min()), float(lengths.max())])))
    return combined, free, dict(bridges=bridge_details, runs=reports, repair_size=target, footprint=polygon.tolist(), element_start=mesh.element_count,
                                element_end=combined.element_count, added_elements=patch.mesh.element_count,
                                max_aspect_ratio=aspect, min_scaled_jacobian=jac)
