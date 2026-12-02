"""Independent geometric and topological checks before a layer is committed."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from ....tolerance import within_distance

from ._geometry import area, cross, resolved_quad_turns, segment_relations
from ._old_mesh import FramedBoxes, edge_membership, old_edge_keys
from ._packed_boxes import PackedBoxes
from ._pattern_index import PatternFrame
from ._patterns import cells_covered
from ._types import QuadLayerError, UnmeshableDirectQuadLayout


def _failure(message, **context):
    raise UnmeshableDirectQuadLayout(message, **context)


def _ccw_cells(points):
    first, second, third, fourth = np.moveaxis(points, 1, 0)
    diagonal = third - first
    clockwise = cross(second - first, diagonal) + cross(diagonal, fourth - first) < 0
    if not np.any(clockwise):
        return points
    result = points.copy()
    result[clockwise] = result[clockwise, ::-1]
    return result


def _cell_overlap(first, others, tol):
    """Vectorized strict separating-axis test against convex CCW cells."""
    return _overlapping_pairs(first[None, :, :], others, tol)


def _overlapping_pairs(first, second, tol):
    """Separating-axis test on corresponding rows, including broadcast rows."""
    def separated(a, b):
        edges = np.roll(a, -1, axis=1) - a
        sides = cross(edges[:, :, None, :], b[:, None, :, :] - a[:, :, None, :])
        return np.any(sides.max(axis=2) <= tol * np.linalg.norm(edges, axis=2), axis=1)
    return ~(separated(first, second) | separated(second, first))


def _candidate_pairs(geometry, padding, index, same):
    lower, upper = geometry.min(axis=1) - padding, geometry.max(axis=1) + padding
    for rows, cols in index.batches(lower, upper):
        if same:
            keep = rows < cols
            rows, cols = rows[keep], cols[keep]
        for start in range(0, len(rows), 8192):
            yield rows[start:start + 8192], cols[start:start + 8192]


def _cells_disjoint(cells, other, index, tol, *, same):
    return all(not np.any(_overlapping_pairs(cells[i], other[j], tol))
               for i, j in _candidate_pairs(cells, tol, index, same))


def _check_overlaps(new_cells, old_cells, new_index, old_index, tol):
    if isinstance(new_index, PackedBoxes) and (not len(old_cells) or isinstance(old_index, PackedBoxes)):
        if (_cells_disjoint(new_cells, new_cells, new_index, tol, same=True)
                and (not len(old_cells) or _cells_disjoint(new_cells, old_cells, old_index, tol, same=False))):
            return
        # Replay a conflict in row order to report the same first pair.
    for i, cell in enumerate(new_cells):
        lower, upper = cell.min(axis=0) - tol, cell.max(axis=0) + tol
        candidates = new_index.query(lower, upper)
        candidates = candidates[candidates > i]
        if len(candidates):
            overlaps = candidates[_cell_overlap(cell, new_cells[candidates], tol)]
            if len(overlaps):
                _failure("new Quad4 cells overlap", cells=(i, int(overlaps[0])))
        candidates = old_index.query(lower, upper)
        if len(candidates):
            overlaps = candidates[_cell_overlap(cell, old_cells[candidates], tol)]
            if len(overlaps):
                raise QuadLayerError(
                    "the layer overlaps an existing element", code="topology_change",
                    new_cell=i, old_cell=int(overlaps[0]),
                )


def _axis_continuations(first, second):
    """Two axis-aligned segments with disjoint interiors and a common endpoint."""
    result = np.zeros(len(second), dtype=bool)
    for axis in (0, 1):
        normal = 1 - axis
        on_axis = ((first[:, 0, normal] == first[:, 1, normal])
                   & (second[:, 0, normal] == second[:, 1, normal])
                   & (first[:, 0, normal] == second[:, 0, normal]))
        a, b = first[:, 0, axis], first[:, 1, axis]
        c, d = second[:, 0, axis], second[:, 1, axis]
        touches = (np.maximum(a, b) == np.minimum(c, d)) | (np.maximum(c, d) == np.minimum(a, b))
        result |= on_axis & touches & (a != b) & (c != d)
    return result


def _edge_candidates(left, first, right, second, axis_continuations, represented):
    """Discard identical edges and pairs whose only contact is their shared node."""
    shared = ((left[:, 0] == right[:, 0]) | (left[:, 0] == right[:, 1])
              | (left[:, 1] == right[:, 0]) | (left[:, 1] == right[:, 1]))
    u, v = first[:, 1] - first[:, 0], second[:, 1] - second[:, 0]
    products = abs(u[:, 0] * v[:, 1]) + abs(u[:, 1] * v[:, 0])
    parallel = abs(cross(u, v)) <= 8 * np.finfo(float).eps * products
    check = np.any(left != right, axis=1) & (~shared | parallel)
    if axis_continuations:
        joined = shared & _axis_continuations(first, second)
        if represented is not None and np.any(joined):
            # Normalization can round an inclined edge onto an axis. Require
            # the same exact end-to-end geometry in the represented mesh.
            world = represented[0]
            joined &= _axis_continuations(world[left, :2], world[right, :2])
        check &= ~joined
    return shared, check


def _segment_conflicts(key, edge, other_keys, others, shared, tol, represented):
    exact = None
    if represented is not None:
        world, origin, scale, physical_tol = represented
        exact = (world[key, :2], world[other_keys, :2], origin, scale, physical_tol)
    contact, first, last = segment_relations(*edge, others, tol, represented=exact)
    return contact & (~shared | (np.linalg.norm(last - first, axis=1) > tol))


def _edge_conflicts(edge_ids, edge, other_ids, others, tol, represented=None, *,
                    allow_axis_continuations=False):
    """Crossings, overlaps and coordinate-only contacts lack shared topology."""
    conflicts = np.zeros(len(others), dtype=bool)
    if len(others):
        if represented is None and (np.linalg.norm(edge[1] - edge[0]) <= tol
                                    or np.any(np.linalg.norm(others[:, 1] - others[:, 0], axis=1) <= tol)):
            _failure("mesh contains a zero-length geometric edge")
        shared, check = _edge_candidates(edge_ids[None], edge[None], other_ids, others,
                                         allow_axis_continuations, represented)
        if np.any(check):
            conflicts[check] = _segment_conflicts(edge_ids, edge, other_ids[check], others[check],
                                                  shared[check], tol, represented)
    return conflicts


def _edges_disjoint(keys, edges, other_keys, other_edges, index, tol, padding, represented, *, same,
                    allow_axis_continuations=False):
    if represented is None:
        for lines in ((edges,) if same else (edges, other_edges)):
            if np.any(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) <= tol):
                return False
    for rows, cols in _candidate_pairs(edges, padding, index, same):
        shared, check = _edge_candidates(keys[rows], edges[rows], other_keys[cols], other_edges[cols],
                                         allow_axis_continuations, represented)
        rows, cols, shared = rows[check], cols[check], shared[check]
        for row, start, count in zip(*np.unique(rows, return_index=True, return_counts=True)):
            ids = cols[start:start + count]
            if np.any(_segment_conflicts(keys[row], edges[row], other_keys[ids], other_edges[ids],
                                         shared[start:start + count], tol, represented)):
                return False
    return True


def _check_edge_geometry(new_keys, new_edges, old_keys, old_edges, new_index, old_index, tol,
                         represented=None, *, allow_axis_continuations=False):
    padding = tol
    if represented is not None:
        # Broad-phase rounding must not discard pairs whose represented world
        # distance needs the exact threshold predicate below.
        magnitude = max(float(np.max(np.abs(new_edges), initial=0.)),
                        float(np.max(np.abs(old_edges), initial=0.)), tol)
        padding += 64 * np.finfo(float).eps * magnitude
    if isinstance(new_index, PackedBoxes) and (not len(old_edges) or isinstance(old_index, PackedBoxes)):
        if (_edges_disjoint(new_keys, new_edges, new_keys, new_edges, new_index, tol, padding, represented,
                            same=True, allow_axis_continuations=allow_axis_continuations)
                and (not len(old_edges) or _edges_disjoint(new_keys, new_edges, old_keys, old_edges, old_index,
                                                          tol, padding, represented, same=False,
                                                          allow_axis_continuations=allow_axis_continuations))):
            return
        # Preserve the scalar check's priority between short edges, self
        # intersections, and contacts with an existing element.
    for i, edge in enumerate(new_edges):
        lower, upper = edge.min(axis=0) - padding, edge.max(axis=0) + padding
        candidates = new_index.query(lower, upper)
        candidates = candidates[candidates > i]
        if len(candidates):
            bad = candidates[_edge_conflicts(new_keys[i], edge, new_keys[candidates],
                                             new_edges[candidates], tol, represented,
                                             allow_axis_continuations=allow_axis_continuations)]
            if len(bad):
                _failure("new mesh edges cross, overlap, or form a hanging node",
                         edges=(new_keys[i].tolist(), new_keys[int(bad[0])].tolist()))
        candidates = old_index.query(lower, upper)
        if len(candidates):
            bad = candidates[_edge_conflicts(new_keys[i], edge, old_keys[candidates],
                                             old_edges[candidates], tol, represented,
                                             allow_axis_continuations=allow_axis_continuations)]
            if len(bad):
                raise QuadLayerError(
                    "a new edge crosses or touches existing mesh without a shared node",
                    code="topology_change", new_edge=new_keys[i].tolist(),
                    old_edge=old_keys[int(bad[0])].tolist(),
                )


def _check_patterns(patterns, new_cells, old_cells, new_cell_index, old_cell_index,
                    new_edges, old_edges, new_edge_index, old_edge_index, tol, *, old_checked=False):
    if not len(patterns):
        return
    if isinstance(patterns, PatternFrame):
        bounds = [new_cells.min(axis=(0, 1)), new_cells.max(axis=(0, 1))]
        if not old_checked and len(old_cells):
            bounds.extend((old_cells.min(axis=(0, 1)), old_cells.max(axis=(0, 1))))
        candidates = [(p.ids[0], p) for p in patterns.nearby(bounds, extra=tol)]
    else:
        candidates = list(enumerate(patterns))
    if not candidates:
        return
    lower, upper = np.asarray([p.bounds(tol) for _, p in candidates]).transpose(1, 0, 2)

    def hits(index):
        if isinstance(index, PackedBoxes):
            return index.query_many(lower, upper)
        return (index.query(lo, hi) for lo, hi in zip(lower, upper))

    old_cell_hits, old_edge_hits = hits(old_cell_index), hits(old_edge_index)
    for (i, pattern), cells_at, edges_at in zip(candidates, hits(new_cell_index), hits(new_edge_index)):
        cells = new_cells[cells_at]
        edges = new_edges[edges_at]
        if len(old_cells):
            cells = np.concatenate((cells, old_cells[next(old_cell_hits)]))
            edges = np.concatenate((edges, old_edges[next(old_edge_hits)]))
        if not cells_covered(pattern, cells, edges, tol):
            _failure("a finite pattern cuts through a mesh element", pattern_index=i)


def _check_attachment_fans(old_cells, new_cells, source_ids, target_ids):
    """The incident cells at each joined node must form one open or closed fan."""
    attachments = np.asarray(sorted(source_ids | target_ids), dtype=np.int64)
    corners = defaultdict(list)
    for cells in (old_cells, new_cells):
        rows, cols = np.nonzero(np.isin(cells, attachments))
        # Each CCW corner connects its two adjacent edges in the link of
        # this vertex. Following those links visits a single chain or cycle.
        for node, previous, following in zip(cells[rows, cols].tolist(),
                                             cells[rows, (cols - 1) % 4].tolist(),
                                             cells[rows, (cols + 1) % 4].tolist()):
            corners[node].append((previous, following))
    for node, links in corners.items():
        successors = dict(links)
        starts = set(successors)
        ends = set(successors.values())
        degree = len(starts ^ ends)
        if len(starts) == len(ends) == len(links) and degree in (0, 2):
            start = next(iter(starts - ends)) if degree else links[0][0]
            while start in successors:
                start = successors.pop(start)
            if not successors:
                continue
        owners = Counter(neighbor for link in links for neighbor in link)
        raise QuadLayerError("the layer would create a nonmanifold vertex",
                             code="topology_change",
                             parameter="outline_i" if node in source_ids else "outline_o",
                             node_id=node, boundary_degree=sum(count == 1 for count in owners.values()))


def validate_patch(mesh, nodes, quads, outline, data):
    """Certify a staged patch without mutating any input mesh or array."""
    tol = data["tol"]
    original_count = len(mesh.nodes)
    if (nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) < original_count
            or not np.all(np.isfinite(nodes))):
        _failure("the staged node array is invalid")
    if not np.array_equal(nodes[:original_count, :2], data["xy"]):
        _failure("the staged layer modified original node coordinates")
    if (quads.ndim != 2 or quads.shape[1] != 4 or not len(quads)
            or not np.issubdtype(quads.dtype, np.integer)
            or np.any(quads < 0) or np.any(quads >= len(nodes))
            or np.any(np.diff(np.sort(quads, axis=1), axis=1) == 0)):
        _failure("every added element must be a Quad4 with four distinct valid node IDs")
    new_cells = nodes[quads, :2]
    world = data.get("_represented_world_nodes")
    if not resolved_quad_turns(new_cells, None if world is None else world[quads, :2],
                               data.get("scale", 1.)):
        _failure("added Quad4 cells must be nondegenerate, strictly convex, and CCW")
    new_used = np.unique(quads[quads >= original_count])
    if not np.array_equal(new_used, np.arange(original_count, len(nodes))):
        _failure("the layer contains unused newly generated nodes")

    incidence = defaultdict(list)
    for i, cell in enumerate(quads):
        for a, b in zip(cell, np.roll(cell, -1)):
            incidence[tuple(sorted((int(a), int(b))))].append((i, int(a), int(b)))
    expected = {tuple(sorted((int(a), int(b)))): (int(a), int(b))
                for a, b in data["frozen"]}
    if len(outline) != len(data["front"]):
        _failure("the new logical outline has the wrong edge count")
    for edge_index, chain in enumerate(outline):
        ids = np.asarray(chain)
        if (ids.ndim != 1 or len(ids) < 2 or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 0) or np.any(ids >= len(nodes))):
            _failure("the new outline has an invalid node chain", edge=edge_index)
        if chain[-1] != outline[(edge_index + 1) % len(outline)][0]:
            _failure("the new outline is not closed", edge=edge_index)
        start = data["front"][edge_index]
        end = data["front"][(edge_index + 1) % len(outline)]
        delta = end - start
        length = float(np.linalg.norm(delta))
        relative = nodes[ids, :2] - start
        projections = relative @ delta / (length * length)
        if (np.linalg.norm(relative[0]) > tol or np.linalg.norm(nodes[ids[-1], :2] - end) > tol
                or np.any(np.abs(cross(delta, relative)) > tol * length)
                or np.any(np.diff(projections) <= 0)):
            _failure("new outline nodes do not follow the planned front", edge=edge_index)
        for a, b in zip(chain, chain[1:]):
            key = tuple(sorted((int(a), int(b))))
            if key in expected:
                _failure("source and front boundary segments overlap")
            expected[key] = (int(b), int(a))
    target_ids = set(map(int, data.get("outline_anchor_ids", ())))
    front_ids = set(np.concatenate(outline).tolist())
    if not target_ids.issubset(front_ids):
        _failure("the new outline omitted a specified node ID",
                 parameter="outline_o", node_id=min(target_ids - front_ids))
    for key, owners in incidence.items():
        if key in expected:
            if len(owners) != 1 or owners[0][1:] != expected[key]:
                _failure("source/front boundary has incorrect directed incidence", edge=key)
        elif len(owners) != 2 or owners[0][1:] != owners[1][1:][::-1]:
            _failure("internal edge must have two oppositely oriented owners", edge=key)
    if not set(expected).issubset(incidence):
        _failure("the layer omitted a source or front boundary segment")

    new_keys = np.asarray(sorted(incidence), dtype=np.int64).reshape(-1, 2)
    represented = None
    if world is not None:
        represented = (world, data["origin"], data["scale"], data["tolerance"].absolute)
        edges_world = world[new_keys, :2]
        short = within_distance(edges_world[:, 0], edges_world[:, 1], data["tolerance"])
        if np.any(short):
            raise QuadLayerError("a represented mesh edge is below geometric resolution",
                                 code="feature_below_resolution", edge=new_keys[np.flatnonzero(short)[0]].tolist(),
                                 tolerance=data["tolerance"].absolute)
    frame = data["pattern_records"]
    snapshot = frame.index.old_snapshot
    shared_snapshot = (snapshot is not None and snapshot.nodes is mesh.nodes
                       and snapshot.elements is mesh.elements)
    if shared_snapshot:
        data["old_edge_keys"] = snapshot.keys
        data["old_boundary_edge_keys"] = snapshot.boundary
    old_keys = old_edge_keys(mesh.elements, data)
    shared_keys = {tuple(map(int, key)) for key in new_keys[edge_membership(new_keys, old_keys)]}
    source_keys = {tuple(sorted(map(int, edge))) for edge in data["frozen"]}
    front_keys = set(expected).difference(source_keys)
    shared_front = front_keys.intersection(shared_keys)
    boundary_keys = old_edge_keys(mesh.elements, data, boundary_only=True)
    attachments = np.asarray(sorted(source_keys))
    missing = np.flatnonzero(~edge_membership(attachments, boundary_keys))
    if len(missing):
        raise QuadLayerError("each source edge must belong to exactly one existing element",
                             code="topology_change", parameter="outline_i",
                             edge=attachments[missing[0]].tolist())
    shared_target = np.asarray(sorted(shared_front), dtype=np.int64).reshape(-1, 2)
    for key, is_boundary in zip(shared_target, edge_membership(shared_target, boundary_keys)):
        if not is_boundary or not set(key).issubset(target_ids):
            raise QuadLayerError("the target would create a nonconforming shared edge",
                                 code="topology_change", parameter="outline_o", edge=key.tolist())
    unexpected_old_edges = shared_keys.difference(source_keys | shared_front)
    if unexpected_old_edges:
        raise QuadLayerError("the layer meets old mesh away from its source boundary",
                             code="topology_change", edge=min(unexpected_old_edges))
    source_ids = set(np.asarray(data["frozen"]).ravel().tolist())
    _check_attachment_fans(mesh.elements, quads, source_ids, target_ids)
    old_nodes_used = set(quads[quads < original_count].tolist())
    if not old_nodes_used.issubset(source_ids | target_ids):
        _failure("new elements reference old nodes outside the source and target boundaries")

    shifted = new_cells - new_cells[:, :1]
    actual_area = float(np.sum(cross(shifted, np.roll(shifted, -1, axis=1))) * .5)
    expected_area = abs(area(data["outer"])) - abs(area(data["inner"]))
    perimeter = sum(float(np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1).sum())
                    for loop in (data["outer"], data["inner"]))
    area_tolerance = max(8.0 * tol * perimeter, 1e-10 * expected_area)
    if expected_area <= 0 or abs(actual_area - expected_area) > area_tolerance:
        _failure("new Quad4 cells do not cover the complete planned band",
                 actual_area=actual_area, expected_area=expected_area)

    new_edges = nodes[new_keys, :2]
    old_edges = data["xy"][old_keys]
    new_edge_index = PackedBoxes.from_vertices(new_edges, tol)
    old_edge_index = (FramedBoxes(snapshot.edges, frame) if shared_snapshot else
                      PackedBoxes.from_vertices(old_edges, tol))
    _check_edge_geometry(new_keys, new_edges, old_keys, old_edges,
                         new_edge_index, old_edge_index, tol, represented, allow_axis_continuations=True)

    new_cell_index = PackedBoxes.from_vertices(new_cells, tol)
    old_cells = _ccw_cells(data["xy"][mesh.elements])
    old_cell_index = (FramedBoxes(snapshot.cells, frame) if shared_snapshot else
                      PackedBoxes.from_vertices(old_cells, tol))
    _check_overlaps(new_cells, old_cells, new_cell_index, old_cell_index, data["numeric_tol"])
    _check_patterns(data["pattern_records"], new_cells, old_cells, new_cell_index, old_cell_index,
                    new_edges, old_edges, new_edge_index, old_edge_index, tol,
                    old_checked=data.get("_old_patterns_checked", False))


__all__ = ["validate_patch"]
