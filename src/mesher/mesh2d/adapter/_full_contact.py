"""Attach simultaneous contact patches to frozen focus boundaries."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..generators._canonical import canonical_geometry
from ..model import Mesh2D
from ._contact import FrontChain, RegionGrowth
from ._full_geometry import _interface_ids, complement_domains
from ._quality import quad_shape
from .layer._geometry import BoxIndex
from .layer._limits import check_element_limit
from .layer._old_mesh import counted_edge_keys
from .layer._pattern_index import PatternIndex
from .layer._patterns import AxisPattern, covered_intervals
from .layer._types import QuadLayerError


def _patch_patterns(mesh, patterns, tol):
    """Yield (input index, segment) for guides still needed by the patch.

    An interior edge ending on the seed boundary already satisfies the guide
    up to that node. Passing its endpoint to the patch would project a cut
    into the surrounding mesh even if the guide stops there.
    """
    if not len(patterns):
        return
    keys, counts = counted_edge_keys(mesh.elements)
    edges = mesh.nodes[keys[counts == 2], :2]
    edge_index = BoxIndex(edges.min(axis=1), edges.max(axis=1), tol)
    for pattern_id, line in enumerate(patterns):
        pattern = AxisPattern.from_points(line)
        nearby = edge_index.query(*pattern.bounds())
        covered = covered_intervals(pattern, edges[nearby], tol)
        if not covered:
            yield pattern_id, line
            continue
        start = pattern.lo
        for lo, hi in sorted(covered):
            if lo - start > tol:
                yield pattern_id, (pattern.point(start), pattern.point(lo))
            start = max(start, hi)
        if pattern.hi - start > tol:
            yield pattern_id, (pattern.point(start), pattern.point(pattern.hi))


def _chain_edges(sides, mesh, mapping, tolerance, runs=()):
    """Recover the actual sampled edges of a front, including face/parity cuts."""
    from bisect import bisect_left, bisect_right
    pairs = np.stack((mesh.elements, np.roll(mesh.elements, -1, axis=1)), axis=-1)
    keys = np.unique(np.sort(pairs.reshape(-1, 2), axis=1), axis=0)
    xy = mesh.nodes[:, :2]
    supports = [defaultdict(list), defaultdict(list)]
    for a, b in keys:
        p, q = xy[[a, b]]
        axis = int(np.argmax(np.abs(q - p)))
        if abs(p[1-axis] - q[1-axis]) > tolerance:
            continue
        if p[axis] > q[axis]:
            a, b = b, a
            p, q = q, p
        supports[axis][p[1-axis]].append((p[axis], q[axis], int(mapping[a]), int(mapping[b])))
    ordinates = [sorted(group) for group in supports]
    for group in supports:
        for spans in group.values():
            spans.sort()

    def edges_on(axis, start, end):
        support = start[1-axis]
        lo, hi = sorted((start[axis], end[axis]))
        levels = ordinates[axis]
        nearby = levels[bisect_left(levels, support-tolerance):bisect_right(levels, support+tolerance)]
        edges = []
        for level in nearby:
            spans = supports[axis][level]
            begin, stop = bisect_left(spans, (lo-tolerance,)), bisect_left(spans, (hi+tolerance,))
            edges.extend(e for e in spans[begin:stop] if e[1] <= hi+tolerance)
        return sorted(edges)

    for _, _, run in runs:
        a, b = run["target_segment"]
        lengths = [hi-lo for lo, hi, _, _ in edges_on(int(a[0] == b[0]), a, b)]
        run["edge_length_range"] = [float(min(lengths)), float(max(lengths))] if lengths else None

    def extract(side):
        axis = side.axis
        lo, hi = sorted((side.start[axis], side.end[axis]))
        edges = edges_on(axis, side.start, side.end)
        if (not edges or abs(edges[0][0]-lo) > tolerance or abs(edges[-1][1]-hi) > tolerance
                or any(a[3] != b[2] for a, b in zip(edges, edges[1:]))):
            raise QuadLayerError("a planned active front is missing mesh edges",
                                 code="invalid_section_boundary", boundary_index=side.owner,
                                 front_segment=(side.start, side.end))
        nodes = [edges[0][2], *[e[3] for e in edges]]
        return nodes if side.start[axis] < side.end[axis] else nodes[::-1]

    def chains(segments):
        graph, incoming = defaultdict(list), defaultdict(list)
        for side in segments:
            graph[side.start].append(side)
            incoming[side.end].append(side)
        seen = set()
        result = []
        # An active chain may end on the wall or on another focus' seam.
        for first in sorted(segments, key=lambda s: (len(incoming[s.start]) == 1, s.start, s.end)):
            if first in seen:
                continue
            nodes, side = [], first
            while side not in seen:
                seen.add(side)
                ids = extract(side)
                nodes.extend(ids if not nodes else ids[1:])
                following = graph[side.end]
                if len(following) != 1:
                    break
                side = following[0]
            closed = nodes[0] == nodes[-1]
            result.append(FrontChain(nodes[:-1] if closed else nodes, closed))
        return result

    result = []
    for layer in sides:
        owners = defaultdict(list)
        for side in layer:
            owners[side.owner].append(side)
        result.append({owner: chains(segments) for owner, segments in owners.items()})
    return result


def mesh_contact_regions(working, outlines, topology, sizes, pattern_index, ratio, floor, cap, repairs, first_layer,
                         *, dense_size=None, dense_count=0):
    """Mesh shared transition patches and their complement with identical edge IDs."""
    from ._contact_bridge import build_contact_patch
    # The overlay and shared guides need exact orthogonal supports. Frozen
    # seed coordinates are restored by ID at assembly before mesh validation.
    _, loops, patterns = canonical_geometry(topology.outer_outline,
        [working.nodes[o, :2] for o in outlines], pattern_index.lines, topology.tolerance,
        fixed_constraints=True)
    patch_patterns, input_ids = [], []
    for pattern_id, segment in _patch_patterns(working, patterns, topology.tolerance.absolute):
        patch_patterns.append(segment)
        input_ids.append(pattern_id)
    clipped = PatternIndex(patch_patterns)
    chains = [[[] for _ in outlines] for _ in sizes]
    layers = [[{"element_size": size, "min_expand_ratio": floor} for _ in outlines] for size in sizes]
    for record, repair in zip(layers[0], repairs):
        record.update(repair)
    nodes, elements = [working.nodes], [working.elements]
    offset, outer_ids = working.node_count, None
    regions = []
    for domain in complement_domains(topology, loops):
        owners = list(domain.hole_boundary_indices)
        if domain.boundary_index is not None:
            owners.insert(0, domain.boundary_index)
        frozen = [loops[i] for i in owners]
        index = 0
        try:
            growth = RegionGrowth(domain, frozen, owners, pattern_index, ratio, floor, topology.tolerance,
                                  dense_size=dense_size, dense_count=dense_count)
            for index, size in enumerate(sizes):
                try:
                    growth.advance(size)
                except QuadLayerError as error:
                    error.context.setdefault("layer_index", first_layer + index)
                    raise
            patch, bridges, narrow_runs = build_contact_patch(
                domain, frozen, growth, sizes, clipped, floor, cap, topology.tolerance,
                1_000_000 * (1 + len(owners) * len(sizes)))
            for layer, owner, run in narrow_runs:
                layers[layer][owner].setdefault("narrow_band_runs", []).append(run)
            mapping = np.full(patch.mesh.node_count, -1, dtype=np.int64)
            represented_xy = patch.mesh.nodes[:, :2].copy()
            local_loops = list(patch.hole_outlines)
            if domain.boundary_index is not None:
                local_loops.insert(0, patch.outer_outline)
            for owner, local in zip(owners, local_loops):
                mapping[local] = _interface_ids(working, outlines[owner], patch.mesh, local, interface_xy=loops[owner])
                represented_xy[local] = working.nodes[mapping[local], :2]
            new = np.flatnonzero(mapping < 0)
            mapping[new] = np.arange(offset, offset + len(new), dtype=np.int64)
            offset += len(new)
            nodes.append(patch.mesh.nodes[new])
            elements.append(mapping[patch.mesh.elements])
            if domain.boundary_index is None:
                outer_ids = mapping[patch.outer_outline]
            # Charge cells to their actual owner and growth step. The global
            # complement is separate from each layer's construction budget.
            xy = patch.mesh.nodes[patch.mesh.elements, :2]
            centers = xy[:, 0] + (xy - xy[:, :1]).mean(axis=1)
            where = tuple(np.clip(np.searchsorted(axis, centers[:, k], side="right") - 1,
                                  0, len(axis) - 2) for k, axis in enumerate(growth.axes))
            assigned = growth.assignments[where]
            for bridge in bridges:
                low, high = bridge.bounds
                across = np.all((centers > low) & (centers < high), axis=1)
                if len(bridge.owners) == 1:
                    continue
                # A cross-gap quad has two sources. Charge it once to the lip
                # with lower geometric support, independent of IDs and rounding.
                assigned[across] = bridge.layer * growth.stride + bridge.owners[0]
                for owner in set(bridge.owners):
                    layers[bridge.layer][owner].setdefault("contact_bridges", []).append(
                        dict(bounds=[low.tolist(), high.tolist()], owners=list(bridge.owners),
                             added_elements=int(np.count_nonzero(across)), charged_to=bridge.owners[0]))
                    i = bridge.owners.index(owner)
                    source, target = bridge.lips[i], bridge.lips[1-i]
                    lengths = np.diff(target[:, bridge.axis])
                    layers[bridge.layer][owner].setdefault("narrow_band_runs", []).append(dict(
                        target_kind="seed", source_segment=source[[0, -1]].tolist(),
                        target_segment=target[[0, -1]].tolist(), method="direct", reason="paired_source_edges",
                        edge_length_range=[float(lengths.min()), float(lengths.max())], spacing_exception=False))
            check_element_limit(np.count_nonzero(assigned < 0), 1_000_000, stage="global_meshing")
            chain_history = _chain_edges(growth.history, patch.mesh, mapping, topology.tolerance.absolute,
                                         narrow_runs)
            for index, recovered in enumerate(chain_history):
                for owner in owners:
                    segments = recovered.get(owner, [])
                    chains[index][owner] = segments
                    selected = assigned == (index * growth.stride + owner)
                    record = layers[index][owner]
                    count = int(np.count_nonzero(selected)) + record.get("repair_added_elements", 0)
                    check_element_limit(count, 1_000_000, stage="contact_assembly",
                                        layer_index=first_layer + index, boundary_index=owner)
                    if selected.any():
                        aspect, jacobian = quad_shape(represented_xy[patch.mesh.elements[selected]])
                        record["quality"] = dict(max_aspect_ratio=float(aspect.max()),
                                                 min_scaled_jacobian=float(jacobian.min()))
                    record.update(clipped=not (len(segments) == 1 and segments[0].closed),
                                  line_policy_active=False, active_chain_count=len(segments), added_elements=count,
                                  edge_widths=growth.widths[index].get(owner, []))
            regions.append(dict(boundary_index=domain.boundary_index,
                                hole_boundary_indices=domain.hole_boundary_indices,
                                diagnostics=patch.diagnostics))
        except QuadLayerError as error:
            if error.context.get("stage") == "constrained_region" and "pattern_ids" in error.context:
                # The partition numbers physical segments first, then generated guides.
                error.context["pattern_ids"] = tuple(sorted({
                    input_ids[i] if i < len(input_ids) else len(patterns) + (i - len(input_ids))
                    for i in error.context["pattern_ids"]
                }))
            error.context.setdefault("boundary_indices", owners)
            error.context.setdefault("layer_index", first_layer)
            if len(sizes) > 1:
                error.context.setdefault("planned_layer_indices", (first_layer, first_layer + len(sizes) - 1))
            error.context.setdefault("stage", "contact_meshing")
            raise
    return Mesh2D(np.vstack(nodes), np.vstack(elements)), outer_ids, chains, layers, regions
