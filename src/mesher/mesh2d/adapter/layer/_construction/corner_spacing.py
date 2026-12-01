"""Slide free OUTER seam contacts along an already sampled, conforming front."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

from ..._quality import SHAPE_EPS, quad_shape
from ....editor.editor import _quad_jacobian_ratios
from .._geometry import BoxIndex
from .._types import QuadLayerError
from .coarsening import MIN_COARSEN_GAUSS_RATIO
from .sampling import validate_spacing


@dataclass
class _Contact:
    corner: int
    side: str
    seam: int
    line: int
    nodes: list[int]


def _free_contacts(plan, registry, data):
    # Section planning collects front corners, finite-guide tips, junctions,
    # guide/front intersections, and caller-supplied or reserved front anchors.
    anchors = data.get("_section_anchors")
    if anchors is None:
        from .._planning.sections import _admit_patterns
        _, guide_anchors = _admit_patterns(data)
        anchors = np.vstack([plan.front, guide_anchors,
                             *(data[key] for key in ("join_anchors", "outline_anchors") if key in data)])
    index = BoxIndex(anchors, anchors, data["tol"])
    original_count = data["_source_mesh"].node_count
    dense = {r["seam_id"] for r in plan.diagnostics.get("dense_seams", ())}
    seam_use = Counter(node for seam in registry["seam_states"] for node in seam["node_ids"][1:])
    contacts = {}
    for section in plan.sections:
        if section.kind != "OUTER":
            continue
        for side, sid in (("incoming", section.left_seam), ("outgoing", section.right_seam)):
            seam = plan.seams[sid]
            if sid in dense or seam.pattern_ids or len(seam.points) != 2:
                continue
            line = next((i for i in seam.owners if plan.sections[i].kind == "LINE"), None)
            if line is None:
                continue  # Shared corner, repair, or slot reservation.
            ids = registry["seam_states"][sid]["node_ids"]
            if any(i < original_count or seam_use[i] > 1 for i in ids[1:]):
                continue
            point = seam.points[-1]
            near = index.query(point, point)
            if len(near) and np.any(np.hypot.reduce(anchors[near] - point, axis=1) <= data["tol"]):
                continue
            contacts[ids[-1]] = _Contact(section.corner, side, sid, line, ids)
    return contacts


def _front_runs(outline, contacts):
    """Maximal adjacent movable contacts, bracketed by stationary outline nodes."""
    for chain in outline:
        start = 1
        while start < len(chain) - 1:
            if chain[start] not in contacts:
                start += 1
                continue
            stop = start + 1
            while stop < len(chain) - 1 and chain[stop] in contacts:
                stop += 1
            yield chain[start - 1:stop + 1]
            start = stop


def _targets(chain, xy, tol):
    """Compute identical represented coordinates for opposite traversals of one support."""
    axis = int(np.argmax(np.abs(xy[chain[-1]] - xy[chain[0]])))
    a, b = xy[[chain[0], chain[-1]], axis]
    stations = np.arange(1, len(chain) - 1)
    if a > b:
        stations = stations[::-1]
    equal = min(a, b) + abs(b - a) * (stations / (len(chain) - 1))
    return {node: (axis, target) for node, target in zip(chain[1:-1], equal)
            if abs(xy[node, axis] - target) > tol}


def _proposal(group, neighbors, xy, tol):
    # Recompute from the current fixed neighbors when a coupled trial is split.
    chosen, targets, intervals = set(group), {}, []
    for node in group:
        left, right = neighbors[node]
        if left in chosen:
            continue
        chain = [left, node]
        while right in chosen:
            chain.append(right)
            right = neighbors[right][1]
        chain.append(right)
        proposed = _targets(chain, xy, tol)
        if proposed:
            targets.update(proposed)
            axis = next(iter(proposed.values()))[0]
            span = xy[right, axis] - xy[left, axis]
            intervals.append((chain, axis, span, np.ptp(np.diff(xy[chain, axis]) / span)))
    return targets, intervals


def _better_spacing(xy, intervals, tol):
    for chain, axis, span, spread in intervals:
        gaps = np.diff(xy[chain, axis]) / span
        if gaps.min() <= tol / abs(span) or np.ptp(gaps) >= spread:
            return False
    return True


def _exact_aspect(cell):
    """Squared edge ratio of represented floats, for indistinguishable ring extrema."""
    parts = [value.as_integer_ratio() for value in cell.flat]
    scale = max(d for _, d in parts)
    values = [n * (scale // d) for n, d in parts]  # Every denominator is a power of two.
    points = list(zip(values[::2], values[1::2]))
    lengths = [(x - a)**2 + (y - b)**2 for (x, y), (a, b) in zip(points, points[1:] + points[:1])]
    return Fraction(max(lengths), min(lengths))


def _steps(distance, tol):
    step = 1.
    while distance * step > tol:
        yield step
        step *= .5


def _layout(contacts, runs):
    """Couple consecutive front stations and the two contacts of the same corner."""
    adjacent = defaultdict(set)
    corners = defaultdict(list)
    for node, contact in contacts.items():
        corners[contact.corner].append(node)
    for group in [*corners.values(), *(r[1:-1] for r in runs)]:
        for a, b in zip(group, group[1:]):
            adjacent[a].add(b)
            adjacent[b].add(a)
    seen = set()
    for start in contacts:
        if start in seen:
            continue
        stack, group = [start], []
        seen.add(start)
        while stack:
            node = stack.pop()
            group.append(node)
            for other in adjacent[node]:
                if other not in seen:
                    stack.append(other)
                    seen.add(other)
        yield sorted(group)


def balance_outer_contacts(world_nodes, quads, result_outline, registry, plan, data):
    """Return the represented seam plan and old world XY of every displaced node."""
    if data["fixed_outer_boundary"] or plan.front_anchors is not None:
        return plan, {}
    contacts = _free_contacts(plan, registry, data)
    if not contacts:
        return plan, {}
    xy = world_nodes[:, :2]
    tol = data["tolerance"].absolute
    runs = [r for r in _front_runs(result_outline, contacts) if _targets(r, xy, tol)]
    neighbors = {node: (run[i - 1], run[i + 1]) for run in runs
                 for i, node in enumerate(run[1:-1], 1)}
    contacts = {node: contact for node, contact in contacts.items() if node in neighbors}
    if not contacts:
        return plan, {}

    station_nodes = [i for c in contacts.values() for i in c.nodes[1:]]
    # Index only cells incident on a potentially moved node, once for the layer.
    rings = defaultdict(list)
    rows, cols = np.nonzero(np.isin(quads, station_nodes))
    for row, col in zip(rows.tolist(), cols.tolist()):
        rings[int(quads[row, col])].append(row)
    rows = np.unique(rows)
    initial = xy[quads[rows]]
    shape, _ = quad_shape(initial)
    gauss_floor = np.minimum(_quad_jacobian_ratios(initial, "gauss"), MIN_COARSEN_GAUSS_RATIO)
    baseline = {node: shape[np.searchsorted(rows, ring)].max() for node, ring in rings.items()}
    exact_baseline = {}
    originals = {}
    moved = set()

    def holds_aspect(cells, local, aspect):
        for node, indices in local.items():
            worst = aspect[indices].max()
            if worst > baseline[node] * (1 + SHAPE_EPS):
                return False
            if worst >= baseline[node] * (1 - SHAPE_EPS):
                if node not in exact_baseline:
                    origin = initial[np.searchsorted(rows, rings[node])]
                    exact_baseline[node] = max(map(_exact_aspect, origin))
                if max(map(_exact_aspect, cells[indices])) > exact_baseline[node]:
                    return False
        return True

    def attempt(group):
        targets, intervals = _proposal(group, neighbors, xy, tol)
        if not targets:
            return False
        destinations = {}
        for node, (axis, target) in targets.items():
            ids = contacts[node].nodes
            # Unconstrained seam states contain the two ends and optionally
            # their midpoint. Move that midpoint with the seam in both owners.
            endpoint = xy[node].copy()
            endpoint[axis] = target
            destinations[node] = endpoint
            if len(ids) == 3:
                midpoint = xy[ids[1]].copy()
                midpoint[axis] = .5 * xy[ids[0], axis] + .5 * target
                destinations[ids[1]] = midpoint
        ids = list(destinations)
        before = xy[ids].copy()
        after = np.array(list(destinations.values()))
        direction = after - before
        affected = np.unique([row for node in ids for row in rings[node]])
        affected_nodes = set(quads[affected].ravel().tolist())
        checked = set(ids) | (affected_nodes & originals.keys())
        check_rows = np.unique([row for node in checked for row in rings[node]])
        local = {node: np.searchsorted(check_rows, rings[node]) for node in checked}
        floors = gauss_floor[np.searchsorted(rows, check_rows)]
        lines = {contacts[n].line for n in targets}
        section_rows = ([registry["section_details"][line] for line in lines]
                        if data["min_size_ratio"] is not None or data["max_size_ratio"] is not None else [])
        for step in _steps(np.max(np.abs(direction)), tol):
            xy[ids] = after if step == 1 else before + step * direction
            if not _better_spacing(xy, intervals, tol):
                continue
            cells = xy[quads[check_rows]]
            aspect, jacobian = quad_shape(cells, min_edge=tol)
            if (not np.all(jacobian > 0) or not holds_aspect(cells, local, aspect)
                    or np.any(_quad_jacobian_ratios(cells, "gauss") < floors - SHAPE_EPS)):
                continue
            try:
                for record in section_rows:
                    if not record["size_band_active"]:
                        continue
                    forced = [{"start": xy[a], "end": xy[b]} for a, b in record.get("_forced_interval_ids", ())]
                    validate_spacing(xy[record["outer_ids"]], data["h"] * data["scale"],
                                     data["min_size_ratio"], forced, data["max_size_ratio"])
            except QuadLayerError:
                continue
            for node, point in zip(ids, before):
                originals.setdefault(node, point)
            moved.update(targets)
            return True
        xy[ids] = before
        return False

    for group in _layout(contacts, runs):
        if attempt(group):
            continue
        by_corner = defaultdict(list)
        for node in group:
            by_corner[contacts[node].corner].append(node)
        for pair in by_corner.values():
            if len(pair) < len(group) and attempt(pair):
                continue
            if len(pair) > 1:
                for node in pair:
                    attempt([node])

    if not moved:
        return plan, {}
    seams = list(plan.seams)
    sections = list(plan.sections)
    records = []
    for node in sorted(moved, key=lambda n: contacts[n].seam):
        contact = contacts[node]
        seam = seams[contact.seam]
        target = (xy[node] - data["origin"]) / data["scale"]
        points = seam.points.copy()
        points[-1] = target
        points.setflags(write=False)
        seams[seam.id] = replace(seam, points=points)
        for owner in seam.owners:
            section = sections[owner]
            outer = section.outer_boundary.copy()
            outer[0 if section.left_seam == seam.id else -1] = target
            outer.setflags(write=False)
            sections[owner] = replace(section, outer_boundary=outer)
        records.append({"corner": contact.corner, "side": contact.side, "seam_id": seam.id})
    return replace(plan, sections=tuple(sections), seams=tuple(seams),
                   diagnostics={**plan.diagnostics, "balanced_outer_contacts": records}), originals
