"""Corner-first semantic sections for a single orthogonal expansion layer.

This module creates geometry only. Optional dense source runs and finite pattern
chords split LINE sections before unit construction. Finite patterns are limited
to boundary portions and complete source-to-front transverse interfaces.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from .._fixed_boundary import check_fixed_parity
from .._geometry import (BoxIndex, area, area_epsilon, cross, first_loop_crossing, on_segment, point_location,
                         segment_contacts, segment_relations)
from .._pattern_index import record_work
from .._patterns import covered_intervals, pattern_contacts
from .._types import QuadLayerError, QuadSectionPlan, Seam, Section
from .dense import DenseLinePartition
from .fixed_corners import fixed_corner_layouts
from .mapping import canonical_target, corner_distances, target_node_id
from .short_edges import coupled_reservations


def _fail(message, *, patterns=False, **context):
    context.setdefault("stage", "pattern_partition" if patterns else "section_partition")
    raise QuadLayerError(message, code=("unsupported_pattern_layout" if patterns
                                       else "unmeshable_section_layout"), **context)


def _same(a, b, tol):
    return bool(np.linalg.norm(np.asarray(a) - np.asarray(b)) <= tol)


def _clean(points, tol):
    result = []
    for point in points:
        if not result or not _same(point, result[-1], tol):
            result.append(np.asarray(point, dtype=float).copy())
    return np.asarray(result).reshape((-1, 2))


def _readonly(points):
    result = np.asarray(points, dtype=float).copy()
    result.setflags(write=False)
    return result


def _segments(points):
    return zip(points[:-1], points[1:])


def _loop_segments(points):
    return zip(points, np.roll(points, -1, axis=0))


def _band_location(point, data, *, numerical=False):
    outer, inner = data["outer"], data["inner"]
    tol = data["numeric_tol"] if numerical else data["tol"]
    outside, inside = point_location(point, outer, tol), point_location(point, inner, tol)
    if outside < 0 or inside > 0:
        return -1
    return 0 if outside == 0 or inside == 0 else 1


def _pattern_ids(points, patterns, tol):
    if len(points) < 2 or not patterns:
        return ()
    edges = np.stack((points[:-1], points[1:]), axis=1)
    found = set()
    for pattern in patterns.nearby(points):
        record_work("section_edge_tests", len(edges))
        if any(hi - lo > tol for lo, hi in covered_intervals(pattern, edges, tol)):
            found.update(pattern.ids)
    return tuple(sorted(found))


def _with_anchors(points, anchors, tol):
    points = _clean(points, tol)
    if len(points) < 2 or not len(anchors):
        return points
    result = [points[0]]
    pad = tol + 16 * np.finfo(float).eps * max(1., np.abs(points).max())
    for a, b in _segments(points):
        delta = b - a
        length = float(np.linalg.norm(delta))
        local = anchors[np.all((anchors >= np.minimum(a, b) - pad)
                               & (anchors <= np.maximum(a, b) + pad), axis=1)]
        record_work("anchor_tests", len(local))
        interior = [point for point in local if on_segment(point, a, b, tol)
                    and not _same(point, a, tol) and not _same(point, b, tol)]
        interior.sort(key=lambda point: float((point - a) @ delta) / length)
        result.extend(interior)
        result.append(b)
    return _clean(result, tol)


@dataclass
class _Chord:
    edge: int
    index: int
    points: np.ndarray
    pattern_ids: tuple[int, ...]


def _admit_patterns(data):
    """Return complete local transverse chords and mandatory pattern anchors."""
    tol, patterns = data["tol"], data["pattern_records"]
    if not patterns:
        return [], np.empty((0, 2))
    source, front, ids, chains = data["source"], data["front"], data["ids"], data["chains"]
    boundaries = list(_loop_segments(source)) + list(_loop_segments(front))
    boundary_points = np.asarray(boundaries)
    boundary_index = BoxIndex(boundary_points.min(axis=1), boundary_points.max(axis=1), tol)
    region = np.vstack((source, front))
    chords, anchors = [], list(patterns.anchors(region))
    for pattern in patterns.merged_near(region):
        pattern_ids = pattern.ids
        events = [(pattern.lo, pattern.point(pattern.lo), 0),
                  (pattern.hi, pattern.point(pattern.hi), 0)]
        for j in boundary_index.query(*pattern.bounds()):
            record_work("section_contact_tests")
            for contact in pattern_contacts(pattern, *boundaries[j], tol):
                # Keep exact boundary coordinates, preferring frozen source
                # contacts when a finite endpoint represents the same point.
                priority = 2 if j < len(source) else 1
                events.append((float(contact[pattern.axis]), contact, priority))
                anchors.append(contact)
        ordered = []
        for event in sorted(events, key=lambda event: event[0]):
            if not ordered or event[0] - ordered[-1][0] > tol:
                ordered.append(event)
            elif event[2] > ordered[-1][2]:
                ordered[-1] = event
        for first, last in zip(ordered, ordered[1:]):
            low, high = first[0], last[0]
            if (high - low <= tol
                    or _band_location(pattern.point(low + (high - low) * .5), data) != 1):
                continue
            endpoints = np.asarray((first[1], last[1])).copy()
            source_ends = [point_location(point, source, tol) == 0 for point in endpoints]
            front_ends = [point_location(point, front, tol) == 0 for point in endpoints]
            if source_ends == [False, True] and front_ends == [True, False]:
                endpoints = endpoints[::-1].copy()
            elif source_ends != [True, False] or front_ends != [False, True]:
                _fail("finite patterns must form complete source-to-front chords; interior endpoints and loops are unsupported",
                      patterns=True, pattern_ids=pattern_ids)
            candidates = []
            for edge, chain in enumerate(chains):
                matches = np.flatnonzero(np.linalg.norm(chain - endpoints[0], axis=1) <= tol)
                for node_index in matches:
                    normal = data["normals"][edge]
                    chord_delta = endpoints[1] - endpoints[0]
                    if (abs(float(cross(normal, chord_delta))) <= tol
                            and float(chord_delta @ normal) > tol
                            and on_segment(endpoints[1], front[edge], front[(edge + 1) % len(front)], tol)):
                        candidates.append((edge, int(node_index)))
            if not candidates:
                _fail("a pattern must meet an existing source node and that edge's own front segment",
                      patterns=True, pattern_ids=pattern_ids)
            edge, node_index = min(candidates)
            # Use the exact frozen coordinate, rather than a recomputed intersection.
            endpoints[0] = chains[edge][node_index]
            duplicate = next((chord for chord in chords if _same(chord.points[0], endpoints[0], tol)
                              and _same(chord.points[1], endpoints[1], tol)), None)
            if duplicate is not None:
                duplicate.pattern_ids = tuple(sorted(set(duplicate.pattern_ids) | set(pattern_ids)))
            else:
                chords.append(_Chord(edge, node_index, endpoints, pattern_ids))
    for index, first in enumerate(chords):
        for second in chords[index + 1:]:
            contacts = segment_contacts(*first.points, *second.points, tol)
            if any(_band_location(point, data) == 1 for point in contacts):
                _fail("interior pattern intersections and T junctions are unsupported", patterns=True,
                      pattern_ids=tuple(sorted(set(first.pattern_ids) | set(second.pattern_ids))))
    return chords, np.asarray(anchors).reshape((-1, 2))


@dataclass
class _Corner:
    kind: str
    source_chains: tuple[tuple[int, ...], ...]
    outer: np.ndarray
    left: int
    right: int
    incoming_index: int
    outgoing_index: int


class _Seams:
    def __init__(self, data, anchors):
        self.data, self.anchors, self.items = data, anchors, []

    def add(self, points):
        if not self.data.get("fixed_outer_boundary", False):
            points = [canonical_target(point, self.data) for point in points]
        points = _with_anchors(points, self.anchors, self.data["tol"])
        if len(points) < 2:
            _fail("a section interface has zero length")
        for seam in self.items:
            if (len(points) == len(seam.points)
                    and _same(points[0], seam.points[0], self.data["tol"])
                    and _same(points[-1], seam.points[-1], self.data["tol"])
                    and all(_same(a, b, self.data["tol"])
                            for a, b in zip(points[1:-1], seam.points[1:-1]))):
                return seam.id
        seam_id = len(self.items)
        self.items.append(Seam(seam_id, _readonly(points), (),
                               _pattern_ids(points, self.data["pattern_records"], self.data["tol"])))
        return seam_id


def _nearest_anchor(chain, corner_at_end, target, data):
    indices = list(range(len(chain) - 1)) if corner_at_end else list(range(1, len(chain)))
    distances, tie_tol = corner_distances(chain[indices], target, data)
    minimum = float(np.min(distances))
    tied = [index for index, distance in zip(indices, distances) if distance <= minimum + tie_tol]
    return max(tied) if corner_at_end else min(tied)


def _make_corners(data, chords, seams, reservations=None):
    chains, ids, front, normals = data["chains"], data["ids"], data["front"], data["normals"]
    tol, count = data["tol"], len(chains)
    corners = []
    for index in range(count):
        previous = (index - 1) % count
        source_corner = chains[index][0]
        target = front[index]
        turn = float(cross(data["directions"][previous], data["directions"][index]))
        if turn < 0:
            incoming = source_corner + normals[previous] * float((target - source_corner) @ normals[previous])
            outgoing = source_corner + normals[index] * float((target - source_corner) @ normals[index])
            corners.append(_Corner("OUTER", ((int(ids[index][0]),),),
                                   _clean((incoming, target, outgoing), tol),
                                   seams.add((source_corner, incoming)), seams.add((source_corner, outgoing)),
                                   len(ids[previous]) - 1, 0))
            continue
        left_index = _nearest_anchor(chains[previous], True, target, data)
        right_index = _nearest_anchor(chains[index], False, target, data)
        if reservations:
            left_index = reservations.get((previous, True), left_index)
            right_index = reservations.get((index, False), right_index)
        left_patterns = [chord for chord in chords if chord.edge == previous
                         and left_index <= chord.index < len(ids[previous]) - 1]
        right_patterns = [chord for chord in chords if chord.edge == index
                          and 0 < chord.index <= right_index]
        left_pattern = max(left_patterns, key=lambda chord: chord.index, default=None)
        right_pattern = min(right_patterns, key=lambda chord: chord.index, default=None)
        left_outer, right_outer = target.copy(), target.copy()
        if left_pattern is not None:
            left_index, left_outer = left_pattern.index, left_pattern.points[1].copy()
        if right_pattern is not None:
            right_index, right_outer = right_pattern.index, right_pattern.points[1].copy()
        # Front arms must follow source traversal and stay on their actual fronts.
        if (float((target - left_outer) @ data["directions"][previous]) < -tol
                or float((right_outer - target) @ data["directions"][index]) < -tol):
            _fail("a forced corner interface reverses the outer boundary", patterns=True, corner=index)
        left_arm, right_arm = not _same(left_outer, target, tol), not _same(right_outer, target, tol)
        kind = "INNER_BOTH" if left_arm and right_arm else "INNER_LEFT" if left_arm else "INNER_RIGHT" if right_arm else "INNER"
        left = seams.add((chains[previous][left_index], left_outer))
        right = seams.add((chains[index][right_index], right_outer))
        corners.append(_Corner(kind, (tuple(map(int, ids[previous][left_index:])),
                                       tuple(map(int, ids[index][:right_index + 1]))),
                               _clean((left_outer, target, right_outer), tol), left, right, left_index, right_index))
    return corners


def _share_repaired_endpoint_seams(data, corners, seams, *, repaired=True, prefer_inner=()):
    """Join an INNER and OUTER that consume the same source endpoint.

    Repairs keep the OUTER projection clipped to the actual front. A short
    arm can instead use the INNER contact so that the projection does not
    split a tiny interval off the front. Both keep all frozen source nodes.
    """
    tol = data["tol"]
    for edge, first in enumerate(corners):
        if not repaired and edge not in prefer_inner:
            continue
        following = corners[(edge + 1) % len(corners)]
        if (first.outgoing_index != following.incoming_index
                or first.right == following.left
                or (first.kind == "OUTER") == (following.kind == "OUTER")):
            continue
        before, after = seams.items[first.right], seams.items[following.left]
        outer, inner = (before, after) if first.kind == "OUTER" else (after, before)
        contact = inner if edge in prefer_inner else outer
        a, b = data["front"][[edge, (edge + 1) % len(corners)]]
        vector = b - a
        fraction = float((contact.points[-1] - a) @ vector / (vector @ vector))
        target = a if fraction <= 0. else b if fraction >= 1. else contact.points[-1]
        for seam in (before, after):
            if seam.pattern_ids and not _same(seam.points[-1], target, tol):
                _fail("a repaired endpoint reservation would move a pattern interface",
                      patterns=True, source_edge=edge, pattern_ids=seam.pattern_ids)
        source = data["chains"][edge][first.outgoing_index]
        shared = seams.add((source, target))
        first.right = following.left = shared
        for index, corner, left, right in (
                (edge, first, first.outer[0], target),
                ((edge + 1) % len(corners), following, target, following.outer[-1])):
            front = data["front"][index]
            corner.outer = _clean((left, front, right), tol)
            if corner.kind != "OUTER":
                left_arm, right_arm = not _same(left, front, tol), not _same(right, front, tol)
                corner.kind = ("INNER_BOTH" if left_arm and right_arm else
                               "INNER_LEFT" if left_arm else "INNER_RIGHT" if right_arm else "INNER")
    used = {seam for corner in corners for seam in (corner.left, corner.right)}
    remap = {old: new for new, old in enumerate(sorted(used))}
    seams.items = [replace(seams.items[old], id=new) for old, new in remap.items()]
    for corner in corners:
        corner.left, corner.right = remap[corner.left], remap[corner.right]


def _source_points(section, data):
    node_ids = []
    for chain in section.source_chains:
        node_ids.extend(chain[1:] if node_ids and node_ids[-1] == chain[0] else chain)
    return data["xy"][node_ids]


def section_polygon(section, seams, xy, tol=0.):
    """Return the section's directed polygon, retaining frozen source nodes."""
    node_ids = []
    for chain in section.source_chains:
        node_ids.extend(chain[1:] if node_ids and node_ids[-1] == chain[0] else chain)
    source = np.asarray(xy)[node_ids]
    points = _clean([*source, *seams[section.right_seam].points[1:],
                     *section.outer_boundary[::-1][1:], *seams[section.left_seam].points[::-1][1:]], tol)
    if len(points) > 1 and _same(points[0], points[-1], tol):
        points = points[:-1]
    return points


def _validate_sections(sections, seams, data):
    tol = data["tol"]
    expected_source = Counter(tuple(map(int, pair)) for chain in data["ids"] for pair in zip(chain[:-1], chain[1:]))
    represented = Counter(pair for section in sections for chain in section.source_chains for pair in zip(chain[:-1], chain[1:]))
    if represented != expected_source:
        _fail("sections must cover each frozen source segment exactly once")
    for index, section in enumerate(sections):
        if section.right_seam != sections[(index + 1) % len(sections)].left_seam:
            _fail("section interfaces do not form a closed cyclic ring", section=index)
    # All interfaces lie strictly in the open layer except at their endpoints.
    boundary_segments = np.asarray([*_loop_segments(data["source"]), *_loop_segments(data["front"])])
    # Match the roundoff allowance of segment_contacts before testing only
    # the boundary edges within reach of each interface.
    pad = tol + 8 * np.finfo(float).eps * max(np.abs(boundary_segments).max(),
                                             max(np.abs(seam.points).max() for seam in seams))
    boundary_index = BoxIndex(boundary_segments.min(axis=1), boundary_segments.max(axis=1), pad)
    for seam in seams:
        a, b = seam.points[0], seam.points[-1]
        if _band_location((a + b) / 2., data, numerical=True) != 1:
            _fail("a section interface leaves the open layer", seam=seam.id)
        nearby = boundary_index.query(np.minimum(a, b), np.maximum(a, b))
        contact, first, last = segment_relations(a, b, boundary_segments[nearby], tol)
        first, last = first[contact], last[contact]
        overlap = np.linalg.norm(last - first, axis=1) > tol
        points = np.vstack((first[overlap], last[overlap], (first[~overlap] + last[~overlap]) * .5))
        if np.any((np.linalg.norm(points - a, axis=1) > tol) & (np.linalg.norm(points - b, axis=1) > tol)):
            _fail("a section interface crosses a source or front boundary", seam=seam.id)
    for index, first in enumerate(seams):
        for second in seams[index + 1:]:
            contacts = segment_contacts(first.points[0], first.points[-1], second.points[0], second.points[-1], tol)
            for point in contacts:
                if (not any(_same(point, p, tol) for p in (first.points[0], first.points[-1]))
                        or not any(_same(point, p, tol) for p in (second.points[0], second.points[-1]))):
                    _fail("section interfaces cross or partially overlap", seams=(first.id, second.id))
    total = 0.
    for section in sections:
        polygon = section_polygon(section, seams, data["xy"], tol)
        if len(polygon) < 3:
            _fail("a section has fewer than three distinct boundary points", section=section.id)
        signed = area(polygon)
        # A physical distance is not an area-degeneracy threshold: tol * P
        # rejects even a square of side 4*tol. Shape validity uses only the
        # numerical error budget in this normalized frame.
        if signed <= area_epsilon(polygon, data["numeric_tol"]):
            _fail("a section has zero or reversed area", section=section.id)
        if first_loop_crossing(polygon, tol) is not None:
            _fail("a section boundary intersects itself", section=section.id)
        total += signed
    expected = area(data["source"]) - area(data["front"])
    perimeter = sum(float(np.linalg.norm(b - a)) for a, b in boundary_segments)
    if abs(total - expected) > max(64 * tol * perimeter, abs(expected) * 1e-10):
        _fail("sections do not cover the requested expansion layer", expected_area=expected, section_area=total)


def _section_inputs(data):
    chords, anchors = _admit_patterns(data)
    fixed = data.get("fixed_outer_boundary", False)
    if fixed:
        for point in anchors:
            if (any(on_segment(point, a, b, data["tol"]) for a, b in _loop_segments(data["front"]))
                    and target_node_id(point, data) is None):
                _fail("a pattern contact is missing from the fixed outline_o", patterns=True,
                      parameter="outline_o", point=(point * data["scale"] + data["origin"]).tolist())
    if "outline_anchors" in data:
        anchors = np.vstack((data["outline_anchors"], anchors))
    if "join_anchors" in data:
        anchors = np.vstack((anchors, data["join_anchors"]))
    registry = _Seams(data, anchors)
    corners = _make_corners(data, chords, registry)
    return chords, anchors, registry, corners


def partition_sections(data, *, repaired_source=False) -> QuadSectionPlan:
    """Partition normalized prepared geometry without creating or moving nodes."""
    chords, anchors, registry, corners = _section_inputs(data)
    if repaired_source:
        _share_repaired_endpoint_seams(data, corners, registry)
    return _partition_layout(data, chords, anchors, registry, corners)


def partition_section_candidates(data, *, repaired_source=False):
    """Yield ordinary geometry followed by local alternatives on the same front."""
    data.pop("_short_edge_trial_succeeded", None)
    data.pop("_open_u_edges", None)
    chords, anchors, registry, corners = _section_inputs(data)
    data["_section_anchors"] = np.vstack((data["front"], anchors))
    affected, floors, trials = coupled_reservations(data, corners, registry, chords)
    if floors:
        data["_open_u_edges"] = floors
    if affected and data.get("fixed_outer_boundary"):
        check_fixed_parity(data)
    first_error = None
    yielded = False
    try:
        if repaired_source:
            _share_repaired_endpoint_seams(data, corners, registry)
        plan = _partition_layout(data, chords, anchors, registry, corners)
    except QuadLayerError as error:
        if not affected or error.code not in {"unmeshable_section_layout", "unsupported_pattern_layout"}:
            raise
        first_error = error
    else:
        yielded = True
        yield plan, affected
    for choices, shares, joint in trials:
        trial = _Seams(data, anchors)
        try:
            varied = _make_corners(data, chords, trial, choices)
            _share_repaired_endpoint_seams(data, varied, trial, repaired=repaired_source, prefer_inner=shares)
            plan = _partition_layout(data, chords, anchors, trial, varied, joint=joint)
        except QuadLayerError as error:
            if error.code not in {"unmeshable_section_layout", "unsupported_pattern_layout"}:
                raise
            continue
        yielded = True
        plan.diagnostics["shared_short_edges"] = sorted(shares)
        plan.diagnostics["slot_source_stations"] = [
            {"source_edge": edge, "source_node": int(data["ids"][edge][i]), "at_end": at_end}
            for (edge, at_end), i in sorted(choices.items()) if edge in floors]
        yield plan, affected
    if not yielded:
        raise first_error


def _partition_layout(data, chords, anchors, registry, corners, *, joint=()):
    if joint:
        # Drop the two obsolete floor-facing seams before creating sections
        # or diagnostics. The U section uses only its two arm interfaces.
        for edge in joint:
            corners[edge].right = corners[(edge + 1) % len(corners)].left = -1
        used = sorted({s for c in corners for s in (c.left, c.right) if s >= 0})
        remap = {old: new for new, old in enumerate(used)}
        registry.items = [replace(registry.items[i], id=remap[i]) for i in used]
        for corner in corners:
            corner.left, corner.right = remap.get(corner.left, -1), remap.get(corner.right, -1)
    if not data.get("fixed_outer_boundary", False):
        return _partition_sections(data, chords, anchors, registry, corners, joint=joint)
    last_error = None
    for attempt, (items, mapped, diagnostics) in enumerate(
            fixed_corner_layouts(data, chords, registry, corners, joint=joint), 1):
        trial = _Seams(data, anchors)
        trial.items = items
        for corner in mapped:
            corner.outer = _clean(corner.outer, data["tol"])
        try:
            plan = _partition_sections(data, chords, anchors, trial, mapped, joint=joint)
        except QuadLayerError as error:
            if error.code not in {"unmeshable_section_layout", "unsupported_pattern_layout"}:
                raise
            last_error = error
            continue
        return replace(plan, diagnostics={**plan.diagnostics, "corner_mappings": diagnostics,
                                         "corner_mapping_attempts": attempt,
                                         "corner_search": dict(data["_corner_search_stats"])})
    if last_error is not None:
        raise last_error
    _fail("no existing outer nodes form compatible corner interfaces",
          parameter="outline_o", stage="fixed_boundary_plan",
          reason="fixed_corner_interfaces_unavailable",
          corner_search=dict(data["_corner_search_stats"]))


def _slot_faces(chains, outer, left, right, chords, data, registry):
    """Cut a joint U section along its mandatory source-to-front guide seams."""
    source = (*chains[0], *(node for chain in chains[1:] for node in chain[1:]))
    stations = {node: index for index, node in enumerate(source[1:-1], 1)}
    local = []
    for chord in chords:
        node = data["ids"][chord.edge][chord.index]
        if node in stations:
            local.append((stations[node], chord))
    local.sort(key=lambda pair: pair[0])
    if not local:
        yield chains, outer, left, right
        return
    tol = data["tol"]
    outer = _with_anchors(outer, np.asarray([c.points[-1] for _, c in local]), tol)
    begin = front_begin = 0
    for end, chord in local:
        matches = np.flatnonzero(np.linalg.norm(outer - chord.points[-1], axis=1) <= tol)
        if len(matches) != 1 or end <= begin or not front_begin < matches[0] < len(outer) - 1:
            _fail("a guide cannot split the joint slot into ordered source-to-front faces",
                  patterns=True, source_edge=chord.edge, pattern_ids=chord.pattern_ids)
        front_end = int(matches[0])
        shared = registry.add(chord.points)
        yield (source[begin:end + 1],), outer[front_begin:front_end + 1], left, shared
        begin, front_begin, left = end, front_end, shared
    yield (source[begin:],), outer[front_begin:], left, right


def _partition_sections(data, chords, anchors, registry, corners, *, joint=()):
    """Build LINE/dense sections for one complete corner assignment."""
    sections = []
    dense = DenseLinePartition(data, [chord.points[[0, -1]] for chord in chords])

    def append(kind, source_chains, outer, left, right, *, source_edge=None, corner=None):
        outer = [canonical_target(point, data) for point in outer]
        outer = _with_anchors(outer, anchors, data["tol"])
        section = Section(len(sections), kind, source_chains, _readonly(outer), left, right,
                          source_edge, corner)
        pattern_ids = set(registry.items[left].pattern_ids) | set(registry.items[right].pattern_ids)
        pattern_ids.update(_pattern_ids(outer, data["pattern_records"], data["tol"]))
        pattern_ids.update(_pattern_ids(_source_points(section, data), data["pattern_records"], data["tol"]))
        sections.append(replace(section, pattern_ids=tuple(sorted(pattern_ids))))

    for edge, corner in enumerate(corners):
        following = corners[(edge + 1) % len(corners)]
        if edge in joint:
            source = (corner.source_chains[0], tuple(map(int, data["ids"][edge])),
                      following.source_chains[-1])
            outer = (registry.items[corner.left].points[-1], data["front"][edge],
                     data["front"][(edge + 1) % len(corners)], registry.items[following.right].points[-1])
            for chains, boundary, left, right in _slot_faces(
                    source, outer, corner.left, following.right, chords, data, registry):
                append("U_SLOT", chains, boundary, left, right, corner=edge)
            continue
        if (edge - 1) % len(corners) not in joint:
            append(corner.kind, corner.source_chains, corner.outer, corner.left, corner.right, corner=edge)
        begin, end = corner.outgoing_index, following.incoming_index
        left, right = corner.right, following.left
        if begin > end:
            _fail("neighboring corner reservations overlap", source_edge=edge, begin=begin, end=end,
                  reason="corner_reservations_meet")
        if begin == end:
            if left != right:
                _fail("touching source reservations leave a wedge between different interfaces",
                      source_edge=edge, reason="corner_reservations_meet")
            continue
        source = data["ids"][edge]
        local = sorted((chord for chord in chords if chord.edge == edge and begin < chord.index < end),
                       key=lambda chord: chord.index)
        boundaries = [(begin, left)] + [(chord.index, registry.add(chord.points)) for chord in local] + [(end, right)]
        for (start, left_seam), (stop, right_seam) in zip(boundaries, boundaries[1:]):
            if start == stop:
                if left_seam != right_seam:
                    _fail("two patterns require different interfaces at one source node", patterns=True, source_edge=edge)
                continue
            outer = (registry.items[left_seam].points[-1], registry.items[right_seam].points[-1])
            if float((outer[1] - outer[0]) @ data["directions"][edge]) < -data["tol"]:
                _fail("a LINE section reverses its outer boundary", source_edge=edge)
            cuts, runs = dense.cuts(edge, start, stop, left_seam, right_seam, registry,
                                     _with_anchors(outer, anchors, data["tol"]))
            for (a, first), (b, second) in zip(cuts, cuts[1:]):
                segment_outer = (registry.items[first].points[-1], registry.items[second].points[-1])
                append("LINE", (tuple(map(int, source[a:b + 1])),), segment_outer,
                       first, second, source_edge=edge)
                dense.record(sections[-1], a, b, runs)
    owners = [[] for _ in registry.items]
    for section in sections:
        owners[section.left_seam].append(section.id)
        owners[section.right_seam].append(section.id)
    seams = tuple(replace(seam, owners=tuple(owners[seam.id])) for seam in registry.items)
    if any(len(seam.owners) != 2 or len(set(seam.owners)) != 2 for seam in seams):
        _fail("each section interface must have exactly two different owners")
    for chord in chords:
        if not any(_same(chord.points[0], seam.points[0], data["tol"])
                   and _same(chord.points[-1], seam.points[-1], data["tol"]) for seam in seams):
            _fail("a finite pattern crosses a reserved corner section", patterns=True,
                  pattern_ids=chord.pattern_ids, source_edge=chord.edge)
    try:
        _validate_sections(sections, seams, data)
    except QuadLayerError as error:
        if dense.seams:
            error.context.setdefault("dense_seams", dense.seams)
        raise
    return QuadSectionPlan(tuple(sections), seams, _readonly(data["front"]),
                           tuple(map(float, data["expansion"])),
                           {"path": "corner_first", "sections": dict(Counter(section.kind for section in sections)),
                            "section_count": len(sections), "seam_count": len(seams),
                            "pattern_chord_count": len(chords),
                            "fixed_outer_boundary": data.get("fixed_outer_boundary", False),
                            "corner_mappings": [], **dense.diagnostics(),
                            **({"joint_slot_fallback": True} if joint else {})},
                           tolerance=data["tolerance"])
