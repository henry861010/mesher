"""Plan the front and attach a finite-guide face partition to a frozen mesh."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ....tolerance import GeometryToleranceError
from ...generators._canonical import canonical_geometry
from ._construction.sampling import LineSampling
from ._geometry import area, on_segment
from ._limits import ElementLimitExceeded, check_element_limit
from ._patterns import pattern_contacts
from ._planning.dense import DenseLinePartition
from ._planning.sections import _Seams, _readonly
from ._registry import _NodePool, _PointIndex
from ._types import QuadLayerError, QuadSectionPlan


def plan_constrained_layer(data, *, specified_target=False):
    """Keep the front contacts needed by both preview and fixed-interface builds."""
    tol = data["tol"]
    front = data["front"]
    specified = [*data.get("outline_anchors", ()), *data.get("join_anchors", ())]
    anchors = []
    # Hard orthogonal faces admit the normal projection of a dense endpoint.
    # Use the shared run detection, contact validation and fixed-target replay.
    dense_data = dict(data, dense_mapping_angle=0.)
    dense = DenseLinePartition(dense_data)
    registry = _Seams(dense_data, np.empty((0, 2)))
    runs_by_edge = []
    for edge, (a, b) in enumerate(zip(front, np.roll(front, -1, axis=0))):
        candidates = [point for point in specified if on_segment(point, a, b, tol)]
        for pattern in data["pattern_records"].nearby([a, b]):
            for point in pattern_contacts(pattern, a, b, tol):
                if np.linalg.norm(point - a) <= tol or np.linalg.norm(point - b) <= tol:
                    continue
                if any(np.linalg.norm(point - other) <= tol for other in candidates):
                    continue
                if data["fixed_outer_boundary"]:
                    raise QuadLayerError("a guide would split an edge of the fixed target",
                                         code="fixed_boundary_conflict", parameter="outline_o",
                                         pattern_ids=pattern.ids)
                candidates.append(point)
        direction = b - a
        candidates.sort(key=lambda point: (point - a) @ direction)
        side = [a, *(point for point in candidates if np.linalg.norm(point - a) > tol
                     and np.linalg.norm(point - b) > tol), b]
        start = len(registry.items)
        _, runs = dense.cuts(edge, 0, len(data["ids"][edge]) - 1, None, None,
                             registry, side)
        runs_by_edge.extend({"source_edge": edge, "start_node": int(data["ids"][edge][lo]),
                             "end_node": int(data["ids"][edge][hi])} for lo, hi in runs)
        candidates.extend(seam.points[-1] for seam in registry.items[start:])
        candidates.sort(key=lambda point: (point - a) @ direction)
        anchors.append(a)
        for point in candidates:
            if np.linalg.norm(point - anchors[-1]) > tol and np.linalg.norm(point - b) > tol:
                anchors.append(point)
    widths = []
    guides_by_edge = (data["edge_guide_offsets"] if specified_target
                      else data["narrow_bands"])
    for distance, guides in zip(data["expansion"], guides_by_edge):
        # An explicit front may stop before a guide or coincide with it.
        inside = [gap for gap in guides if gap <= distance + tol]
        available = float(max(0., distance - (inside[-1] if inside else 0.)) * data["scale"])
        target_width = data["world_h"] * data["min_expand_ratio"]
        widths.append({
            "guide_offsets": [float(gap * data["scale"]) for gap in inside],
            "available_width": available,
            "target_width": target_width,
            "limited_by_target": (specified_target and
                                  available + data["tolerance"].absolute < target_width),
        })
    return QuadSectionPlan((), tuple(registry.items), _readonly(front), tuple(data["expansion"]),
                           {**dense.diagnostics(), "dense_mapping_angle": data["dense_mapping_angle"],
                            "dense_runs": runs_by_edge, "narrow_bands": widths,
                            "section_count": 0, "partition": "constrained_region"},
                           front_anchors=_readonly(anchors))


def _front_pieces(plan, data, selected):
    """Split a side at inherited intervals, keeping ordinary spans available to LINE."""
    tol = data["tol"]
    lips = [[] for _ in plan.front]
    meets = np.zeros((len(lips), 2), dtype=bool)
    for bridge, record in selected:
        if record["target_kind"] != "outline":
            continue
        edge = record["source_edge"]
        normal = 1 - bridge.axis
        support = record["target_segment"][0][normal]
        chain = min(bridge.lips, key=lambda p: abs(p[0, normal] - support))
        local = (chain - data["origin"]) / data["scale"]
        lips[edge].append(local)
        for end, corner in enumerate(data["chains"][edge][[0, -1]]):
            meets[edge, end] |= np.min(abs(local[[0, -1], bridge.axis] - corner[bridge.axis])) <= tol

    for i, (first, last) in enumerate(zip(plan.front, np.roll(plan.front, -1, axis=0))):
        tangent = (last - first) / np.linalg.norm(last - first)
        anchors = np.asarray([p for p in plan.front_anchors if on_segment(p, first, last, tol)])
        if not lips[i]:
            yield i, anchors[np.argsort((anchors - first) @ tangent)], False
            continue
        # A mandatory anchor takes precedence over its numerically equivalent projection.
        original = np.sort((anchors - first) @ tangent)
        points = list(anchors)
        spans = []
        for lip in lips[i]:
            stations = (lip - first) @ tangent
            spans.append((stations.min(), stations.max()))
            indices = np.searchsorted(original, stations)
            gaps = np.minimum(abs(original[np.maximum(0, indices - 1)] - stations),
                              abs(original[np.minimum(indices, len(original)-1)] - stations))
            points.extend(lip[gaps > tol])
        points = np.asarray(points)
        order = np.argsort((points - first) @ tangent)
        points = points[order]
        stations = (points - first) @ tangent
        keep = np.r_[True, np.diff(stations) > tol]
        points, stations = points[keep], stations[keep]
        if meets[i, 0] and meets[i-1, 1]:
            spans.append((0., min(lo for lo, _ in spans)))
        if meets[i, 1] and meets[(i+1) % len(lips), 0]:
            spans.append((max(hi for _, hi in spans), stations[-1]))
        locked = np.zeros(len(points)-1, dtype=bool)
        for lo, hi in spans:
            locked |= (stations[:-1] >= lo-tol) & (stations[1:] <= hi+tol)
        breaks = np.r_[0, 1 + np.flatnonzero(locked[1:] != locked[:-1]), len(locked)]
        for start, stop in zip(breaks, breaks[1:]):
            yield i, points[start:stop+1], bool(locked[start])


def _sample_front(plan, data, selected, bounded):
    """Reserve direct strips first and enforce boundary parity on the remaining LINEs."""
    if data["fixed_outer_boundary"] or (
            not bounded and not any(r["target_kind"] == "outline" for _, r in selected)):
        return plan.front_anchors, []
    pieces, counts, samples = [], [], {}
    locked_edges = []
    for edge, side, inherited in _front_pieces(plan, data, selected):
        index = len(pieces)
        pieces.append(side)
        if inherited or not bounded:
            counts.append(len(side)-1)
            if inherited:
                locked_edges.append(index)
            continue
        # For a partial run the transition limit applies to the corresponding source span.
        source = data["chains"][edge]
        tangent = (side[-1] - side[0]) / np.linalg.norm(side[-1] - side[0])
        pos = (source - side[0]) @ tangent
        length = np.linalg.norm(side[-1] - side[0])
        lo = min(len(pos)-2, max(0, np.searchsorted(pos, 0., side="right")-1))
        hi = max(lo+1, min(len(pos)-1, np.searchsorted(pos, length)))
        source = source[lo:hi+1]
        local_h = data["h"]
        band = plan.diagnostics["narrow_bands"][edge]
        if band["limited_by_target"]:
            ends = [0., *(d / data["scale"] for d in band["guide_offsets"])]
            distance = data["expansion"][edge]
            usable = distance - max(d for d in ends if d < distance - data["tol"])
            local_h = min(local_h, usable / data["min_expand_ratio"])
        sample = LineSampling(
            np.column_stack((source, np.zeros(len(source)))),
            np.column_stack((side, np.zeros(len(side)))), local_h, data["tol"],
            data["max_transition_count"], data["min_size_ratio"], data["max_size_ratio"])
        samples[index] = sample
        counts.append(min(sample.upper_count, max(sample.lower_count, round(sample.demand))))
    if bounded and (sum(counts) - len(data["frozen"])) % 2:
        choices = [(abs(n - sample.demand) - abs(counts[i] - sample.demand), i, n)
                   for i, sample in samples.items() for n in (counts[i]-1, counts[i]+1)
                   if sample.lower_count <= n <= sample.upper_count]
        if not choices:
            raise QuadLayerError("bounded front spacing cannot match the source parity",
                                 code="line_constraints_infeasible")
        _, edge, count = min(choices)
        counts[edge] = count
    check_element_limit((sum(counts) + len(data["frozen"])) // 2, data["max_added_elements"],
                        stage="constrained_sampling", count_kind="lower_bound")
    for i, sample in samples.items():
        pieces[i] = sample.sample(counts[i])[0][:, :2]
    offsets = np.r_[0, np.cumsum(counts)]
    return (np.concatenate([side[:-1] for side in pieces]),
            [(offsets[i], offsets[i+1]) for i in locked_edges])


def _build_region(plan, data, selected):
    from .._constrained import build_constrained_region

    working = data["_source_mesh"]
    source_ids = np.concatenate([ids[:-1] for ids in data["ids"]])
    source = working.nodes[source_ids, :2]
    bounded = not data["fixed_outer_boundary"] and (
        data["min_size_ratio"] is not None or data["max_size_ratio"] is not None)
    front_anchors, locked = _sample_front(plan, data, selected, bounded)
    target = front_anchors * data["scale"] + data["origin"]
    anchor_ids = data.get("outline_anchor_ids", np.empty(0, dtype=int))
    ids_by_point = {tuple(data["xy"][node]): node for node in anchor_ids}
    pinned = {i: ids_by_point[tuple(point)] for i, point in enumerate(front_anchors)
              if tuple(point) in ids_by_point}
    for index, node in pinned.items():
        target[index] = working.nodes[node, :2]
    exterior = area(data["source"]) < 0
    outer, hole = (target, source) if exterior else (source, target)
    seams = [seam.points[[0, -1]] * data["scale"] + data["origin"] for seam in plan.seams]
    bridges = [bridge for bridge, _ in selected]
    caps = [cap for bridge in bridges for cap in bridge.caps]
    # Lip stations participate in the same snap but do not become construction guides.
    lip_edges = [(a, b) for bridge in bridges for lip in bridge.lips for a, b in zip(lip[:-1], lip[1:])]
    row_guides = data.get("join_row_guides", ())
    additions = [*row_guides, *seams, *caps, *lip_edges]
    physical_index = data["pattern_records"].index
    points = np.vstack((outer, hole, *additions))

    def construct(physical):
        physical_count = len(physical)
        guides = physical_count + len(row_guides) + len(seams)
        construction_count = guides + len(caps)
        patterns = [*physical, *additions]
        boundary, (interior,), patterns = canonical_geometry(outer, [hole], patterns, data["tolerance"])
        cursor = construction_count
        snapped = []
        for bridge in bridges:
            lips = []
            for lip in bridge.lips:
                end = cursor + len(lip) - 1
                lips.append(np.vstack((patterns[cursor:end, 0], patterns[end-1, 1])))
                cursor = end
            snapped.append(replace(bridge, lips=tuple(lips)))
        exact_source, exact_target = (interior, boundary) if exterior else (boundary, interior)
        fixed = [np.vstack((exact_source, exact_source[0]))]
        closed = np.vstack((exact_target, exact_target[0]))
        fixed_target = bounded or data["fixed_outer_boundary"]
        if fixed_target:
            fixed.append(closed)
        else:
            fixed.extend(closed[start:stop+1] for start, stop in locked)
        region = build_constrained_region(
            boundary, [interior], fixed_chains=fixed, pattern_lines=patterns[:construction_count],
            sizing_patterns=patterns[:guides], bridges=snapped,
            seam_front=None if fixed_target else (0 if exterior else 1),
            physical_pattern_count=physical_count,
            element_size=data["world_h"], min_expand_ratio=data["min_expand_ratio"],
            tolerance=data["tolerance"], max_added_elements=data["max_added_elements"],
            max_transition_count=None if data["fixed_outer_boundary"] else data["max_transition_count"])
        return region, exact_source, exact_target

    region, exact_source, exact_target = physical_index.canonical_region(
        points, data["tolerance"].absolute, data["world_h"] * data["min_expand_ratio"], construct)
    return region, (data, exterior, source_ids, exact_source, exact_target, pinned, anchor_ids)


def _run_reports(records, world, quads, data):
    """Measure actual output edges on the target segment, including inherited spacing exceptions."""
    if not records:
        return []
    from ._old_mesh import counted_edge_keys
    from ._geometry import BoxIndex
    keys, _ = counted_edge_keys(quads)
    edges = world[keys, :2]
    tolerance = data["tolerance"].absolute
    index = BoxIndex(edges.min(axis=1), edges.max(axis=1), tolerance)
    reports = []
    for record in records:
        segment = np.asarray(record["target_segment"])
        lo, hi = segment.min(axis=0), segment.max(axis=0)
        nearby = edges[index.query(lo, hi)]
        contained = np.all((nearby >= lo-tolerance) & (nearby <= hi+tolerance), axis=(1, 2))
        vectors = nearby[:, 1] - nearby[:, 0]
        axis = int(np.argmax(hi - lo))
        along = np.abs(vectors[:, axis]) > np.abs(vectors[:, 1-axis])
        lengths = np.linalg.norm(vectors[contained & along], axis=1)
        limits = [float(lengths.min()), float(lengths.max())] if len(lengths) else None
        exception = False
        if (limits and not data["fixed_outer_boundary"] and record["method"] == "direct"
                and record["target_kind"] == "outline"):
            low, high = data["min_size_ratio"], data["max_size_ratio"]
            h = data["world_h"]
            margin = 32 * np.finfo(float).eps * max(h, *abs(segment).ravel())
            exception = ((low is not None and limits[0] < h*low-margin) or
                         (high is not None and limits[1] > h*high+margin))
        reports.append(dict(record, edge_length_range=limits, spacing_exception=bool(exception)))
    return reports


def _reserve_end_cells(candidates, declined, tol):
    """Give a mismatched interval its adjoining source cell for parity/transition."""
    adjusted, reserved = [], []
    for bridge, record in candidates:
        stations = bridge.lips[0][:, bridge.axis]
        left, right = 0, len(stations)-1
        for skip in declined:
            if skip["source_edge"] != record["source_edge"]:
                continue
            span = np.asarray(skip["source_segment"])
            if abs(span[0, 1-bridge.axis] - record["source_segment"][0][1-bridge.axis]) > tol:
                continue
            lo, hi = sorted(span[:, bridge.axis])
            if abs(hi - stations[0]) <= tol:
                left = 1
            if abs(lo - stations[-1]) <= tol:
                right = len(stations)-2
        if left == 0 and right == len(stations)-1:
            adjusted.append((bridge, record))
            continue
        # A paired frozen lip can have offset interior stations. Keep end caps
        # perpendicular by ending the shortened strip at common stations.
        common = np.flatnonzero(bridge.lips[0][:, bridge.axis] == bridge.lips[1][:, bridge.axis])
        left = common[np.searchsorted(common, left)]
        right = common[np.searchsorted(common, right, side="right") - 1]

        def slice_record(start, stop):
            endpoints = {}
            for key in ("source_segment", "target_segment"):
                segment = np.array(record[key], dtype=float)
                segment[:, bridge.axis] = stations[[start, stop]]
                endpoints[key] = segment.tolist()
            return dict(record, **endpoints)

        if left < right:
            lips = tuple(lip[left:right+1] for lip in bridge.lips)
            adjusted.append((replace(bridge, lips=lips), slice_record(left, right)))
            removed = [(0, left), (right, len(stations)-1)]
        else:
            removed = [(0, len(stations)-1)]
        for start, stop in removed:
            if stop > start:
                reserved.append(dict(slice_record(start, stop), reason="transition_at_cap"))
    return adjusted, reserved


def build_constrained_layer(plan, data, certify):
    """Select the most local viable fallback, certifying each trial before accepting it."""
    from ._direct_bands import direct_band_candidates
    bridges, records, declined = direct_band_candidates(plan, data)
    candidates = list(zip(bridges, records))

    def build(selected, skipped):
        region, args = _build_region(plan, data, selected)
        while True:
            try:
                staged = _attach_region(region, *args)
                nodes, world, quads, outline, diagnostics = staged
                registry = {"constrained_region": diagnostics, "units": [], "section_details": []}
                all_quads = certify(nodes, world, quads, outline, registry)
            except (QuadLayerError, GeometryToleranceError):
                if region.fallback is None:
                    raise
                region = region.fallback
            else:
                reports = [dict(r, method="constrained") for r in skipped]
                for _, record in selected:
                    paired = data["fixed_outer_boundary"] and record["target_kind"] == "outline"
                    reports.append(dict(record, method="direct",
                                        reason="paired_fixed_edges" if paired else "source_spacing_inherited"))
                registry["narrow_band_runs"] = _run_reports(reports, world, quads, data)
                return nodes, world, quads, outline, registry, all_quads

    def try_build(selected, skipped):
        try:
            return build(selected, skipped)
        except ElementLimitExceeded:
            raise
        except (QuadLayerError, GeometryToleranceError):
            # The ordinary build below surfaces the actual error if no trial fits.
            return None

    if candidates:
        result = try_build(candidates, declined)
        if result is not None:
            return result
        adjusted, reserved = _reserve_end_cells(candidates, declined, data["tolerance"].absolute)
        if reserved and adjusted:
            result = try_build(adjusted, [*declined, *reserved])
            if result is not None:
                return result
        # A cap conflict can be local to one strip. Check the other complete runs
        # together, keeping the largest compatible set encountered in this pass.
        if len(candidates) > 1:
            selected = []
            best = None
            for candidate in candidates:
                trial = [*selected, candidate]
                used = {id(bridge) for bridge, _ in trial}
                skipped = [dict(r, reason="incompatible_patch") for b, r in candidates
                           if id(b) not in used]
                result = try_build(trial, [*declined, *skipped])
                if result is not None:
                    selected, best = trial, result
            if best is not None:
                return best
    skipped = [dict(r, reason="incompatible_patch") for _, r in candidates]
    return build([], [*declined, *skipped])


def _attach_region(result, data, exterior, source_ids, exact_source, exact_target, pinned, anchor_ids):
    working = data["_source_mesh"]
    source_loop, front_loop = ((result.hole_outlines[0], result.outer_outline) if exterior
                               else (result.outer_outline, result.hole_outlines[0]))
    pool = _NodePool(working.nodes, np.concatenate((source_ids, anchor_ids)),
                     data["tolerance"].absolute)
    mapping = np.full(result.mesh.node_count, -1, dtype=np.int64)
    fixed_by_point = {tuple(point): int(node) for point, node in zip(exact_source, source_ids)}
    fixed_by_point.update((tuple(exact_target[i]), node) for i, node in pinned.items())
    boundary_ids = np.concatenate((source_loop, front_loop))
    for node in boundary_ids:
        point = result.mesh.nodes[node, :2]
        attached = fixed_by_point.get(tuple(point))
        mapping[node] = pool.boundary_node(point) if attached is None else attached
    if set(mapping[source_loop]) != set(source_ids):
        raise QuadLayerError("a constrained face changed a frozen source edge",
                             code="fixed_boundary_conflict", parameter="outline_i")
    remaining = np.flatnonzero(mapping < 0)
    mapping[remaining] = pool.interior_nodes(result.mesh.nodes[remaining])
    index = _PointIndex(pool, mapping[front_loop].tolist())
    corners = data["front"] * data["scale"] + data["origin"]
    outline = [index.on_segment(a, b) for a, b in zip(corners, np.roll(corners, -1, axis=0))]
    world = pool.array()
    data["tolerance"].check_resolution(world[working.node_count:, :2],
                                       stage="world_coordinates", source="constrained_layer")
    nodes = world.copy()
    nodes[:, :2] = (world[:, :2] - data["origin"]) / data["scale"]
    nodes[:working.node_count, :2] = data["xy"]
    return nodes, world, mapping[result.mesh.elements], outline, result.diagnostics
