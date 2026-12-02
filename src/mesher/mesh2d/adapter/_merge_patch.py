"""Local Quad4 joins between two sampled material boundaries."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._constrained import build_constrained_region
from ._contact_bridge import ContactBridge, _qualified_runs, _compatible_constraints
from ._free_faces import plan_attachment, pairs, key
from ._join_guide_rows import finite_guide_strip
from ._join_shapes import CapCoordinates, MAX_CAP_ANGLE, exceeds_cap_angle, lip_layouts, layout_order, prefer_unconfined_seal, welded_caps
from ._join_search import visible_spans
from ._quality import quad_shape, quality_summary
from .layer._geometry import area, intervals_cover, point_location, segment_contacts
from .layer._patterns import AxisPattern, covered_intervals
from .layer._types import QuadLayerError


@dataclass
class Run:
    nodes: list
    points: np.ndarray
    axis: int
    normal: int


def runs(loop, *, straight_only=False):
    """Maximal straight material runs, split also at a wall or an open endpoint."""
    xy = loop.xy
    delta = np.roll(xy, -1, axis=0) - xy
    axes = np.argmax(abs(delta), axis=1)
    direction = np.sign(delta[np.arange(len(xy)), axes]).astype(int)
    active = np.array([o is not None for o in loop.owners])
    if straight_only:
        active &= np.any(delta == 0, axis=1)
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


def _in_free_space(polygon, face, lips, tol, moves):
    """Only the two declared welds may touch existing material or the wall."""
    fixed = {key(tuple(a), tuple(b)) for lip in lips for a, b in zip(lip, lip[1:])}
    tips = {tuple(p) for lip in lips for p in lip}
    lo, hi = polygon.min(axis=0)-tol, polygon.max(axis=0)+tol
    corners = list(map(tuple, polygon))
    for loop in face.loops:
        if np.any(loop.xy.max(0) < lo) or np.any(loop.xy.min(0) > hi):
            continue
        points = [moves.get(i, tuple(p)) for i, p in zip(loop.ids, loop.xy)] if moves else list(map(tuple, loop.xy))
        for owner, (a, b) in zip(loop.owners, pairs(points)):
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


def _ascending(run):
    if run.points[0, run.axis] < run.points[-1, run.axis]:
        return run
    return Run(run.nodes[::-1], run.points[::-1], run.axis, run.normal)


def candidates(face, loops, events, tol, *, margin=0, movement=None, growth_size=None, rejected=None, bands=None):
    """Enumerate visible cap shapes in policy order, without building any cells."""
    if margin:
        return []
    layouts = {}
    sides = {i: runs(loops[i], straight_only=True) for i in {i for pair in events for i in pair}}
    for (a, b), witnesses_ in events.items():
        for r in sides[a]:
            for s in sides[b]:
                if r.axis != s.axis or r.normal == s.normal:
                    continue
                axis, normal = r.axis, 1-r.axis
                low_side, high_side = (r, s) if r.normal > 0 else (s, r)
                first, second = _ascending(low_side), _ascending(high_side)
                gap = second.points[0, normal] - first.points[0, normal]
                if gap <= tol:
                    continue
                lo = max(first.points[0, axis], second.points[0, axis])
                hi = min(first.points[-1, axis], second.points[-1, axis])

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
                owners = (a, b) if low_side is r else (b, a)
                visible = visible_spans(face, first, second, lo, hi, tol)
                for start, stop in visible:
                    found, unblocked = False, []
                    for layout in lip_layouts(first, second, start, stop, owners, tol, movement, growth_size, rejected):
                        found = True
                        if movement is not None:
                            def target(node):
                                return movement.target_xy(node, layout.moves.get(node))
                            _, layout.cap_angles = welded_caps(layout, axis, target)
                            layout.total_displacement = sum(float(np.linalg.norm(target(i) - movement.mesh.nodes[i, :2]))
                                                            for i in layout.moves)
                        if exceeds_cap_angle(layout.cap_angles):
                            if rejected is not None:
                                rejected.append(dict(code='cap_angle_exceeded', source_groups=owners,
                                                     angles=layout.cap_angles, limit=MAX_CAP_ANGLE))
                            continue
                        bounds = np.asarray(layout.caps)[:, :, axis]
                        if (start > lo + tol and np.min(bounds) < start - tol
                                or stop < hi - tol and np.max(bounds) > stop + tol):
                            continue
                        # At a partly occluded end a flat cap on the blocker
                        # would create a separate wall contact in its interior.
                        # Only the two material lips are welded by this join.
                        if (start > lo + tol and np.max(np.abs(bounds[0] - start)) <= tol
                                or stop < hi - tol and np.max(np.abs(bounds[1] - stop)) <= tol):
                            continue
                        if _in_free_space(np.asarray(layout.perimeter), face,
                                          (layout.left, layout.right), tol, layout.moves):
                            if layout.band_checks and bands is not None:
                                bands.trace(layout, [sides[i] for i in layout.sources])
                            unblocked.append(layout)
                        elif rejected is not None:
                            rejected.append(dict(code='blocked_join', shape=layout.shape,
                                                 footprint=layout.perimeter, source_groups=owners))
                    for layout in prefer_unconfined_seal(unblocked):
                        current = layouts.get(layout.perimeter)
                        if current is None or layout_order(layout) < layout_order(current):
                            layouts[layout.perimeter] = layout
                    if not found and rejected is not None:
                        rejected.append(dict(code='no_feasible_endpoints', source_groups=owners,
                                             interval=[float(start), float(stop)], gap=float(gap),
                                             message='Endpoint order, remaining travel, cap angle or corner extent is infeasible.'))
                if not visible and rejected is not None:
                    rejected.append(dict(code='occluded_interval', source_groups=owners,
                                         interval=[float(lo), float(hi)]))
    return sorted(layouts.values(), key=layout_order)


def point_location_on_run(run, side):
    low, high = sorted(run.points[[0, -1], run.axis])
    return low <= side.start[run.axis] <= high and low <= side.end[run.axis] <= high


def _assess_patch(patch, mesh, anchors, tol, errors):
    """Score the actual welded coordinates, including near-axis input lips."""
    xy = patch.mesh.nodes[:, :2].copy()
    for node in patch.outer_outline:
        old = anchors.get(tuple(xy[node]))
        if old is not None:
            xy[node] = mesh.nodes[old, :2]
    quality = quality_summary(*quad_shape(xy[patch.mesh.elements], min_edge=tol, with_edge_length=True))
    worst, least = quality['max_aspect_ratio'], quality['min_scaled_jacobian']
    if not np.isfinite(worst) or not least > 0:
        errors.append(dict(code="contact_quality", max_aspect_ratio=worst, min_scaled_jacobian=least))
        return None
    return (max(worst, 1/least), patch.mesh.element_count), patch, quality


def build_join(mesh, layout, patterns, previous, size, policy, cap, preflight=None):
    owners, left, right = layout.sources, layout.left, layout.right
    li, ri = layout.left_ids, layout.right_ids
    polygon = np.asarray(layout.perimeter)
    pitch = min(size, *(np.median(np.linalg.norm(np.diff(lip, axis=0), axis=1)) for lip in (left, right)))
    target = float(previous if previous is not None else pitch)
    lines = patterns.regional_lines(polygon, policy.absolute)
    anchors = {tuple(p): i for lip, ids in ((left, li), (right, ri)) for p, i in zip(lip, ids)}
    axis = int(np.argmax(np.ptp(left, axis=0)))
    actual_caps, actual_angles = welded_caps(layout, axis, lambda i: mesh.nodes[i, :2])
    if exceeds_cap_angle(actual_angles):
        raise QuadLayerError("welded cap exceeds the maximum join angle", code="cap_angle_exceeded",
                             angles=actual_angles, limit=MAX_CAP_ANGLE)
    bridges, reports = [], []
    if left[0, axis] == right[0, axis] and left[-1, axis] == right[-1, axis]:
        for lips in _qualified_runs(axis, left, right):
            bridge = ContactBridge(axis, lips, owners, 0)
            bridges.extend(_compatible_constraints(bridge, lines, policy.absolute, reports=reports))
    guides = [*lines, *(end for bridge in bridges for end in bridge.caps)]
    coordinates = None
    mapped_lips, mapped_polygon, mapped_guides = (left, right), polygon, guides
    inverse_anchors = {}
    if layout.shape == 'oblique':
        coordinates = CapCoordinates(layout, axis, lines, policy.absolute)
        mapped_lips = tuple(coordinates.map(lip, to_proxy=True) for lip in (left, right))
        mapped_polygon = np.vstack((mapped_lips[0], mapped_lips[1][::-1]))
        mapped_guides = [coordinates.map(guide, to_proxy=True) for guide in coordinates.guides]
        for proxy, actual in zip(mapped_guides, coordinates.guides):
            inverse_anchors.update(zip(map(tuple, proxy), actual))
        for proxy, actual in zip(mapped_lips, (left, right)):
            inverse_anchors.update(zip(map(tuple, proxy), actual))
    assessed, errors = [], []
    # Compare the welded quality of each available fill for these fixed lips.
    for strips in (False, True):
        try:
            patch = build_constrained_region(mapped_polygon, fixed_chains=mapped_lips, pattern_lines=mapped_guides,
                                             sizing_patterns=mapped_guides[:len(lines)], bridges=bridges,
                                             physical_pattern_count=len(mapped_guides) if coordinates else len(lines),
                                             element_size=target, tolerance=policy, max_added_elements=1_000_000,
                                             max_transition_count=cap, prefer_strips=strips)
            if coordinates is not None:
                old = patch.mesh.nodes[:, :2]
                actual = coordinates.map(old, to_proxy=False)
                for node, point in enumerate(old):
                    anchor = inverse_anchors.get(tuple(point))
                    if anchor is not None:
                        actual[node] = anchor
                patch.mesh.nodes[:, :2] = actual
                if coordinates.guides:
                    cells = actual[patch.mesh.elements]
                    edges = np.stack((cells, np.roll(cells, -1, axis=1)), axis=2).reshape(-1, 2, 2)
                    for line in coordinates.guides:
                        guide = AxisPattern.from_points(line)
                        if not intervals_cover([(guide.lo, guide.hi)], covered_intervals(guide, edges, policy.absolute),
                                               policy.absolute):
                            raise QuadLayerError("oblique patch did not retain the fixed guide",
                                                 code="fixed_boundary_conflict", line=line.tolist())
            assessment = _assess_patch(patch, mesh, anchors, policy.absolute, errors)
            if assessment is not None:
                assessed.append(assessment)
        except QuadLayerError as err:
            if err.code in {"numeric_range_exceeded", "element_limit_exceeded"}:
                raise
            errors.append((err.code, str(err)))
    if len(lines):
        # A finite guide can force the rectangular decomposition to carry a
        # short hard edge into a cell with a much longer frozen lip edge.
        patch = finite_guide_strip(layout, lines, axis, policy.absolute, cap, 1_000_000)
        if patch is not None:
            assessment = _assess_patch(patch, mesh, anchors, policy.absolute, errors)
            if assessment is not None:
                assessed.append(assessment)
    lip_edges = {key(i, j) for chain in (li, ri) for i, j in zip(chain, chain[1:])}
    for _, patch, quality in sorted(assessed, key=lambda row: row[0]):
        try:
            attachment = plan_attachment(mesh, patch.mesh, anchors)
            boundary = list(map(int, attachment.mapping[patch.outer_outline]))
            perimeter_edges = [key(i, j) for i, j in pairs(boundary)]
            free = [e for e in perimeter_edges if e not in lip_edges]
            if not lip_edges.issubset(perimeter_edges) or len(free) + len(lip_edges) != len(boundary):
                raise QuadLayerError("a contact patch split a frozen edge", code="fixed_boundary_conflict")
            if preflight is not None:
                preflight(attachment, boundary, lip_edges, free)
        except QuadLayerError as err:
            if err.code in {"numeric_range_exceeded", "element_limit_exceeded"}:
                raise
            errors.append((err.code, str(err)))
            continue
        break
    else:
        raise QuadLayerError("no valid fixed-edge quadrangulation of the contact gap",
                             code="unmeshable_section_layout", reasons=errors)
    combined = attachment.commit()
    footprint = combined.nodes[boundary, :2]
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
    return combined, free, dict(
        shape=layout.shape, caps=actual_caps, cap_angles=actual_angles,
        max_angle=max(actual_angles), displacement=layout.total_displacement,
        repair_area=abs(area(footprint)), narrow_band=layout.narrow_band, band_projection=layout.band_projection,
        bridges=bridge_details, runs=reports,
        repair_size=target, footprint=footprint.tolist(), element_start=mesh.element_count,
        element_end=combined.element_count, added_elements=patch.mesh.element_count,
        max_aspect_ratio=quality['max_aspect_ratio'], min_scaled_jacobian=quality['min_scaled_jacobian'],
        patch_quality=quality)
