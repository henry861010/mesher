"""Conforming Quad4 partition of an orthogonal region with finite hard guides."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import ceil

import numpy as np

from ...tolerance import GeometryToleranceError, resolve_tolerance, within_distance
from ..generators import generate_rectilinear_mesh_optimal
from ..generators._canonical import canonical_geometry
from ..model import Mesh2D
from ._constrained_faces import quadrangulate_face
from ._endpoint_seams import shared_endpoint_partition
from .layer._pattern_index import PatternIndex
from .layer._geometry import cross
from .layer._limits import ElementLimitExceeded, check_element_limit
from .layer._types import QuadLayerError


@dataclass
class ConstrainedRegion:
    mesh: Mesh2D
    outer_outline: np.ndarray
    hole_outlines: list[np.ndarray]
    diagnostics: dict
    fallback: ConstrainedRegion | None = None


def _fail(message, code="unmeshable_section_layout", **context):
    raise QuadLayerError(message, code=code, stage="constrained_region", **context)


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _edges(loop):
    return zip(loop, (*loop[1:], loop[0]))


def _face_loop(edges):
    outgoing = dict(edges)
    if len(outgoing) != len(edges):
        _fail("coalescing constrained faces forms a nonmanifold boundary")
    ids = [min(outgoing)]
    while ids[-1] in outgoing:
        ids.append(outgoing.pop(ids[-1]))
    if ids.pop() != ids[0] or outgoing:
        _fail("coalescing constrained faces would enclose another fixed region")
    return ids


def _boundary_anchors(raw, input_loops):
    """Insert collinear input anchors only on their own boundary.

    Seeding visibility cuts from every 5-unit source edge would project those
    coordinates through a 1000-unit transition and defeat its coarsening.
    """
    points = list(raw.mesh.nodes[:, :2].copy())
    ids = {tuple(p): i for i, p in enumerate(points)}
    inserts, loops = {}, []
    for base, anchors in zip((raw.outer_outline, *raw.hole_outlines), input_loops):
        result = []
        for a, b in _edges(base.tolist()):
            p, q = points[a], points[b]
            axis = int(np.argmax(np.abs(q - p)))
            lo, hi = sorted((p[axis], q[axis]))
            on = anchors[(anchors[:, 1 - axis] == p[1 - axis]) &
                         (anchors[:, axis] > lo) & (anchors[:, axis] < hi)]
            middle = []
            for value in sorted(set(map(tuple, on)), reverse=p[axis] > q[axis]):
                if value not in ids:
                    ids[value] = len(points)
                    points.append(np.asarray(value))
                middle.append(ids[value])
            result.extend((a, *middle))
            if middle:
                inserts[_edge(a, b)] = middle if a < b else middle[::-1]
        loops.append(result)
    return np.asarray(points), loops, inserts


def _fixed_boundaries(xy, loops, fixed, tol):
    """Find generated boundary nodes that would split a supplied fixed segment."""
    fixed_edges = set()
    keep = set()
    remove = set()
    lookup = {tuple(point): i for i, point in enumerate(xy)}
    for chain in fixed:
        for a, b in zip(chain, chain[1:]):
            if tuple(a) not in lookup or tuple(b) not in lookup:
                _fail("a frozen boundary coordinate was moved by canonicalization",
                      "fixed_boundary_conflict", edge=[a.tolist(), b.tolist()])
            ia, ib = lookup[tuple(a)], lookup[tuple(b)]
            fixed_edges.add(_edge(ia, ib))
            keep.update((ia, ib))
            axis = int(np.argmax(np.abs(b - a)))
            if abs(b[1 - axis] - a[1 - axis]) > tol:
                _fail("a constrained region requires orthogonal fixed chains", "fixed_boundary_conflict")
            lo, hi = sorted((a[axis], b[axis]))
            for loop in loops:
                ps = xy[loop]
                matches = ((np.abs(ps[:, 1 - axis] - a[1 - axis]) <= tol)
                           & (ps[:, axis] > lo) & (ps[:, axis] < hi))
                remove.update(np.asarray(loop)[matches].tolist())
    if remove & keep:
        _fail("two fixed segments specify incompatible boundary subdivisions", "fixed_boundary_conflict")
    # Collinear finite guides can already be covered by a longer frozen edge.
    # Partitioning below rejects removing a cut if a guide actually enters
    # the fill region from one of these surplus points.
    return fixed_edges, remove


def _guide_ids(p, q, patterns, tol):
    """Identify input guides that prevent removing this temporary cut."""
    axis = int(np.argmax(np.abs(p - q)))
    transverse = 1 - axis
    if abs(p[transverse] - q[transverse]) > tol or not len(patterns):
        return ()
    ids = patterns.query(np.minimum(p, q), np.maximum(p, q), tol)
    nearby = patterns.lines[ids]
    collinear = np.all(np.abs(nearby[:, :, transverse] - p[transverse]) <= tol, axis=1)
    lo, hi = sorted((p[axis], q[axis]))
    intervals = nearby[collinear, :, axis]
    overlap = np.minimum(hi, intervals.max(axis=1)) - np.maximum(lo, intervals.min(axis=1))
    return tuple(map(int, ids[collinear][overlap > tol]))


def _bridge_edges(raw, xy, bridges, tol, inserts, remove, fixed):
    """Impose complete bridge borders on both faces incident to each cap/lip.

    The rectilinear partition can project a distant corner across a cap. Drop
    such cuts on both sides, retaining each bridge as one structured face.
    """
    cells = raw.mesh.elements
    pairs = np.stack((cells, np.roll(cells, -1, axis=1)), axis=-1).reshape(-1, 2)
    edge_ids = np.unique(np.sort(pairs, axis=1), axis=0)
    ends = xy[edge_ids]
    midpoint = ends[:, 0] + (ends[:, 1] - ends[:, 0]) * .5
    points = list(xy)
    lookup = {tuple(p): i for i, p in enumerate(points)}
    borders, interiors, expected = set(), set(), set()
    protected = {node for edge in fixed for node in edge}
    for bridge in bridges:
        low, high = bridge.bounds
        inside = np.all((midpoint > low + tol) & (midpoint < high - tol), axis=1)
        interiors.update(map(tuple, edge_ids[inside]))
        first, second = bridge.lips
        vertices = set()
        for chain in (first, second, *bridge.caps):
            chain = np.asarray(chain)
            axis = int(chain[0, 0] == chain[-1, 0])
            normal = 1 - axis
            support = chain[0, normal]
            left, right = sorted((chain[0, axis], chain[-1, axis]))
            on_side = (np.all(np.abs(ends[:, :, normal] - support) <= tol, axis=1)
                       & (midpoint[:, axis] > left) & (midpoint[:, axis] < right))
            # Do not absorb crossing edges whose midpoint happens to lie on a side.
            matching = edge_ids[on_side]
            chain_ids = []
            for point in chain:
                key = tuple(point)
                if key not in lookup:
                    lookup[key] = len(points)
                    points.append(point)
                chain_ids.append(lookup[key])
            vertices.update(chain_ids)
            fixed.update(_edge(a, b) for a, b in zip(chain_ids, chain_ids[1:]))
            surplus = set(matching.ravel()) - set(chain_ids)
            if surplus & protected:
                _fail("a bridge would consume a fixed boundary node", "fixed_boundary_conflict")
            remove.update(surplus)
            for a, b in matching:
                borders.add((a, b))
                lo, hi = sorted((xy[a, axis], xy[b, axis]))
                middle = [k for k in chain_ids if lo < points[k][axis] < hi]
                inserts[a, b] = sorted(middle, key=lambda k: points[k][axis],
                                       reverse=xy[a, axis] > xy[b, axis])
        protected.update(vertices)
        expected.add(frozenset(vertices))
    return np.asarray(points), borders, interiors, expected


def _partition(raw, remove, patterns, tol, inserts, borders=(), interiors=()):
    cells = []
    for quad in raw.mesh.elements.tolist():
        # Keep independent collars of the two frozen sides separate at a
        # convex corner. Otherwise removing cuts around all four sides of a
        # rectangle can merge the whole perimeter into a face with a hole.
        for i, a in enumerate(quad):
            b, c, d = quad[(i + 1) % 4], quad[(i + 2) % 4], quad[i - 1]
            if a not in remove and c not in remove and b in remove and d in remove:
                cells.extend(([a, b, c], [a, c, d]))
                break
        else:
            cells.append(quad)
    xy = raw.mesh.nodes[:, :2]
    owners = defaultdict(list)
    roots = list(range(len(cells)))
    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i
    for i, cell in enumerate(cells):
        for a, b in _edges(cell):
            owners[_edge(a, b)].append(i)
    for (a, b), pair in owners.items():
        if (len(pair) != 2 or (a, b) in borders
                or ((a, b) not in interiors and a not in remove and b not in remove)):
            continue
        p, q = xy[[a, b]]
        guides = _guide_ids(p, q, patterns, tol)
        if guides:
            _fail("a required guide would split a frozen boundary edge", "fixed_boundary_conflict",
                  point=(p if a in remove else q).tolist(), pattern_ids=guides)
        roots[root(pair[1])] = root(pair[0])
    grouped = defaultdict(list)
    for i, cell in enumerate(cells):
        grouped[root(i)].append(cell)
    faces = []
    for group in grouped.values():
        boundary = {}
        interior = []
        for cell in group:
            for a, b in _edges(cell):
                key = _edge(a, b)
                if key in boundary:
                    del boundary[key]
                    interior.append(key)
                else:
                    boundary[key] = (a, b)
        for a, b in interior:
            if a in remove or b in remove:
                continue
            p, q = xy[[a, b]]
            guides = _guide_ids(p, q, patterns, tol)
            if guides:
                _fail("a frozen corner would consume an interior constraint", "fixed_boundary_conflict",
                      pattern_ids=guides, edge=[p.tolist(), q.tolist()])
        loop = _face_loop(list(boundary.values()))
        expanded = []
        for a, b in _edges(loop):
            middle = inserts.get(_edge(a, b), ())
            expanded.extend((a, *(middle if a < b else middle[::-1])))
        faces.append([i for i in expanded if i not in remove])
    return faces


def _opposite_sides(faces, xy):
    pairs = []
    rectangles = []
    for face in faces:
        p = xy[face]
        directions = np.roll(p, -1, axis=0) - p
        corners = np.flatnonzero(cross(np.roll(directions, 1, axis=0), directions))
        if len(corners) != 4 or np.any(np.min(np.abs(directions), axis=1) != 0):
            continue
        sides = []
        for start, stop in zip(corners, np.roll(corners, -1)):
            n = (int(stop) - int(start)) % len(face)
            sides.append([_edge(face[i % len(face)], face[(i + 1) % len(face)])
                          for i in range(int(start), int(start) + n)])
        pairs.extend(((sides[0], sides[2]), (sides[1], sides[3])))
        rectangles.append(sides)
    return pairs, rectangles


def _protect_resolved_rows(rectangles, xy, counts, fixed, tol):
    """Fit one row across short gaps that cannot accommodate interior nodes."""
    rows = []
    locked = set(fixed)
    for sides in rectangles:
        lengths = [sum(np.linalg.norm(xy[a] - xy[b]) for a, b in side) for side in sides[:2]]
        normal = int(np.argmin(lengths))
        if lengths[normal] > 4 * tol:
            continue
        tangent = 1 - normal
        for edge in (*sides[normal], *sides[normal + 2]):
            counts[edge] = 1
            locked.add(edge)
        rows.append((sides[tangent], sides[tangent + 2]))
    # Matching tangent counts give the strip two one-segment ends and a
    # conforming single row. Propagate shared counts through adjacent rows
    # before locking them for the remaining faces' parity repair.
    for _ in range(len(rows) + 1):
        changed = False
        for first, second in rows:
            n, m = sum(counts[e] for e in first), sum(counts[e] for e in second)
            if n == m:
                continue
            smaller = first if n < m else second
            free = [e for e in smaller if e not in locked]
            if not free:
                _fail("a resolved single row cannot connect unequal fixed side counts",
                      "feature_below_resolution", tolerance=tol)
            if len(free) == 1:
                counts[free[0]] += abs(n - m)
            else:
                for _ in range(abs(n - m)):
                    edge = max(free, key=lambda e: np.linalg.norm(xy[e[0]] - xy[e[1]]) / counts[e])
                    counts[edge] += 1
            changed = True
        if not changed:
            return locked.union(edge for pair in rows for side in pair for edge in side)
    _fail("adjacent narrow rows cannot share a resolved sampling", "feature_below_resolution",
          tolerance=tol)


def _transition_counts(pairs, xy, counts, fixed, cap, limit):
    """Bound reductions between the two sides of a rectangular strip."""
    if cap is None:
        return
    # A change of two preserves every neighbouring face's parity. Single-step
    # transitions use the exact imbalance and are rechecked by the parity pass.
    for _ in range(2 * len(pairs) + 1):
        changed = False
        for first, second in pairs:
            for src, dst in ((first, second), (second, first)):
                deficit = (sum(counts[e] for e in src) + cap - 1) // cap - sum(counts[e] for e in dst)
                if deficit <= 0:
                    continue
                free = [e for e in dst if e not in fixed]
                if not free:
                    # Crossing from fixed coarse to fine is a refinement. The
                    # cap governs coarsening *away* from fixed source edges.
                    continue
                while deficit > 0:
                    e = max(free, key=lambda edge: np.linalg.norm(xy[edge[1]] - xy[edge[0]]) / counts[edge])
                    increment = 1 if cap == 1 else 2
                    if len(free) == 1:
                        increment = ((deficit + increment - 1) // increment) * increment
                    counts[e] += increment
                    deficit -= increment
                    check_element_limit(counts[e] // 2, limit, stage="constrained_sampling",
                                        count_kind="lower_bound")
                changed = True
        if not changed:
            return
    _fail("opposing constrained faces have incompatible transition counts", "line_constraints_infeasible")


def _physical_strips(geometry, sizing_patterns):
    """Finite tangent projections and normal supports of material constraints."""
    segments = np.concatenate((
        *(np.stack((loop, np.roll(loop, -1, axis=0)), axis=1) for loop in geometry),
        sizing_patterns,
    ))
    tangents = np.argmax(np.abs(segments[:, 1] - segments[:, 0]), axis=1)
    return [(axis, PatternIndex(segments[tangents == axis])) for axis in (0, 1)]


def _physical_gap(strips, tangent, normal, tol, limit):
    """Thickness between neighbouring physical guides at this tangent coordinate."""
    axis, index = strips
    # A gap wider than limit cannot change this face's nominal spacing.
    # Searching the entire wafer column would visit unrelated parallel lines.
    lower, upper = np.empty(2), np.empty(2)
    lower[axis] = upper[axis] = tangent
    lower[1-axis], upper[1-axis] = normal - limit, normal + limit
    pad = tol + 8 * np.finfo(float).eps * max(abs(tangent), abs(normal), limit)
    ids = index.query(lower, upper, pad)
    lines = index.lines[ids]
    intervals = lines[:, :, axis]
    visible = lines[(intervals.min(axis=1) - tol <= tangent)
                    & (tangent <= intervals.max(axis=1) + tol), :, 1-axis].mean(axis=1)
    below = visible[visible < normal]
    above = visible[visible > normal]
    return above.min() - below.max() if len(above) and len(below) else np.inf


def _sample_counts(faces, xy, fixed, size, ratio, size_at, cap, tol, limit, strips, prescribed, parity_loops=()):
    owners = defaultdict(list)
    counts = {}
    for i, face in enumerate(faces):
        p = xy[face]
        span = np.ptp(p, axis=0)
        center = p.min(axis=0) + span / 2
        local = size if size_at is None else float(size_at(*center))
        if not np.isfinite(local) or local <= tol:
            _fail("the requested local sampling length is below resolution", "feature_below_resolution")
        for a, b in _edges(face):
            key = _edge(a, b)
            owners[key].append(i)
            vec = xy[b] - xy[a]
            axis = int(np.argmax(np.abs(vec)))
            nominal = local
            if ratio and span[1 - axis] < local * ratio:
                midpoint = xy[a, axis] + .5 * vec[axis]
                gap = _physical_gap(strips[axis], midpoint, center[1 - axis], tol, local * ratio)
                nominal = min(local, gap / ratio)
            # Subtracting world coordinates can put an exact pitch multiple
            # several ulps above an integer after translation or a unit change.
            magnitude = max(abs(xy[a, axis]), abs(xy[b, axis]))
            slack = min(tol, 2 * abs(np.spacing(magnitude)))
            n = 1 if key in fixed else max(1, ceil((abs(vec[axis]) - slack) / nominal - 1e-12))
            check_element_limit(n // 2, limit, stage="constrained_sampling", count_kind="lower_bound")
            counts[key] = max(counts.get(key, 1), n)
    inherited = {edge: prescribed[edge] for edge in counts if edge in prescribed}
    counts.update(inherited)
    fixed = fixed.union(inherited)
    pairs, rectangles = _opposite_sides(faces, xy)
    _transition_counts(pairs, xy, counts, fixed, cap, limit)
    protected = _protect_resolved_rows(rectangles, xy, counts, fixed, tol)
    if any(counts[e] != n for e, n in inherited.items()):
        _fail("the endpoint seam would resample an adjacent face")
    # Flip shared edge parities using a spanning tree with the exterior as a
    # free reservoir. Fixed edges are excluded even on open wall segments.
    outside = len(faces)
    odd = [sum(counts[_edge(a, b)] for a, b in _edges(face)) % 2 for face in faces] + [0]
    boundary_nodes = {}
    for loop, parity in parity_loops:
        if parity is not None:
            edges = [_edge(a, b) for a, b in _edges(loop)]
            boundary_nodes.update(dict.fromkeys(edges, len(odd)))
            odd.append((sum(counts[e] for e in edges) - parity) % 2)
    graph = defaultdict(list)
    for edge, pair in owners.items():
        a, b = edge
        can_split = np.linalg.norm(xy[b] - xy[a]) > tol * (counts[edge] + 1)
        if edge not in protected and can_split:
            a = pair[0]
            b = pair[1] if len(pair) == 2 else boundary_nodes.get(edge, outside)
            graph[a].append((b, edge))
            graph[b].append((a, edge))
    parent = {}
    for start in [outside, *range(len(odd))]:
        if start in parent:
            continue
        parent[start] = None
        order = [start]
        for a in order:
            for b, edge in graph[a]:
                if b not in parent:
                    parent[b] = (a, edge)
                    order.append(b)
        for a in reversed(order[1:]):
            if odd[a]:
                b, edge = parent[a]
                counts[edge] += 1
                odd[b] ^= 1
        if start != outside and odd[start]:
            _fail("the fixed region admits no even boundary sampling", "unsupported_boundary_parity")
    _transition_counts(pairs, xy, counts, protected, cap, limit)
    lower_bound = sum(
        sum(counts[_edge(a, b)] for a, b in _edges(face)) // 2 - 1 for face in faces
    )
    check_element_limit(lower_bound, limit, stage="constrained_sampling", count_kind="lower_bound")
    return counts


def build_constrained_region(outer, holes=(), *, fixed_chains=(), pattern_lines=(), element_size,
                             min_expand_ratio=None, tolerance=None, max_added_elements=None,
                             size_at=None, max_transition_count=20, sizing_patterns=None, bridges=(),
                             seam_front=None, physical_pattern_count=0, prefer_strips=False, boundary_parities=()):
    """Mesh a region. Fixed chains contain exact consecutive XY segments.

    An explicitly repeated first point closes a fixed chain. Returned node IDs
    are local to this mesh. Hole chains follow input order. All pattern lines
    are imprinted. Only physical sizing patterns and the region boundaries
    determine narrow-band tangential spacing.
    """
    policy = resolve_tolerance(tolerance)
    tol = policy.absolute
    outer = np.asarray(outer, dtype=float)[:, :2]
    holes = [np.asarray(hole, dtype=float)[:, :2] for hole in holes]
    fixed = [np.asarray(chain, dtype=float)[:, :2] for chain in fixed_chains]
    patterns = np.asarray(list(pattern_lines), dtype=float).reshape((-1, 2, 2))
    supplied_patterns = patterns
    size = float(element_size)
    originals = [loop[:-1] if np.array_equal(loop[0], loop[-1]) else loop
                 for loop in (outer, *holes)]
    outer, holes, patterns = canonical_geometry(outer, holes, patterns, policy,
                                               fixed_pattern_count=physical_pattern_count)
    if sizing_patterns is None:
        sizing = patterns
    else:
        canonical_pattern = {tuple(line.ravel()): canonical for line, canonical in
                             zip(supplied_patterns, patterns)}
        sizing = np.asarray([canonical_pattern.get(tuple(np.ravel(line)), line)
                             for line in sizing_patterns], dtype=float).reshape((-1, 2, 2))
    canonical_points = {tuple(point): snapped for loop, snapped_loop in zip(originals, (outer, *holes))
                        for point, snapped in zip(loop, snapped_loop)}
    restore = {}
    canonical_fixed = []
    for chain in fixed:
        exact = []
        for point in chain:
            snapped = canonical_points.get(tuple(point), point)
            key = tuple(snapped)
            if key in restore and not np.array_equal(restore[key], point):
                _fail("distinct frozen coordinates coincide on a canonical support",
                      "fixed_boundary_conflict")
            restore[key] = point
            exact.append(snapped)
        canonical_fixed.append(np.asarray(exact))
    fixed = canonical_fixed
    geometry = []
    for loop in (outer, *holes):
        if np.array_equal(loop[0], loop[-1]):
            loop = loop[:-1]
        sides = np.roll(loop, -1, axis=0) - loop
        turns = cross(np.roll(sides, 1, axis=0), sides)
        geometry.append(loop[turns != 0])
    # This temporary partition does not represent committed elements. In
    # particular, extra projected boundary cuts can disappear when faces merge.
    # Size the *faces* after the physical guides and frozen anchors have been
    # identified. Applying the final global size to this sweep would also
    # refine earlier layers that explicitly requested a different size.
    constraint_index, input_ids = PatternIndex.region_snapshot(patterns, geometry[0], tol)
    partition_size = float(np.ptp(geometry[0], axis=0).max())
    try:
        raw = generate_rectilinear_mesh_optimal(partition_size, geometry[0],
                                                holes=geometry[1:],
                                                pattern_lines=constraint_index.lines,
                                                tolerance=policy)
    except ValueError as error:
        if isinstance(error, QuadLayerError):
            raise
        _fail(str(error), getattr(error, "code", "unsupported_pattern_layout"))
    xy, loops, inserts = _boundary_anchors(raw, (outer, *holes))
    fixed_edges, remove = _fixed_boundaries(xy, loops, fixed, tol)
    # A projected subdivision can land just beside an actual boundary sample.
    # Drop only the surplus cut on that same straight side. _partition checks
    # its incident guides before removing it from either neighboring face.
    if inserts:
        required = {tuple(p) for boundary in (outer, *holes) for p in boundary}
        for (a, b), middle in inserts.items():
            for candidate, anchor in ((a, middle[0]), (b, middle[-1])):
                if tuple(xy[candidate]) not in required and np.max(abs(xy[candidate]-xy[anchor])) <= tol:
                    remove.add(candidate)
    borders, interiors, expected = (), (), set()
    if bridges:
        xy, borders, interiors, expected = _bridge_edges(raw, xy, bridges, tol, inserts, remove, fixed_edges)
    try:
        faces = _partition(raw, remove, constraint_index, tol, inserts, borders, interiors)
    except QuadLayerError as error:
        if "pattern_ids" in error.context:
            error.context["pattern_ids"] = tuple(int(input_ids[i]) for i in error.context["pattern_ids"])
        raise
    if expected and expected.difference(map(frozenset, faces)):
        _fail("a bridge mouth cannot share its fixed end edges with adjacent faces",
              "line_constraints_infeasible")
    if bridges:
        # A projected lip may add stations to a freely sampled physical wall.
        # Rebuild its outline from the same insertions used by both incident faces.
        loops = []
        for loop in (raw.outer_outline, *raw.hole_outlines):
            expanded = []
            for a, b in _edges(loop.tolist()):
                middle = inserts.get(_edge(a, b), ())
                expanded.extend((a, *(middle if a < b else middle[::-1])))
            loops.append(expanded)
    loops = [[int(i) for i in loop if i not in remove] for loop in loops]
    trial = None
    if seam_front is not None and physical_pattern_count:
        lips = [chain for bridge in bridges for chain in bridge.lips]
        trial = shared_endpoint_partition(faces, xy, loops, seam_front, geometry,
                                          (outer, *holes, *lips), constraint_index,
                                          int(np.searchsorted(input_ids, physical_pattern_count)), tol)
    strips = _physical_strips(geometry, sizing)

    def fill(partition, boundaries, *, patch=None, reuse=None):
        return _fill_partition(partition, boundaries, xy, fixed_edges, size, min_expand_ratio,
                               size_at, max_transition_count, policy, max_added_elements, strips,
                               restore, len(remove), patch, reuse, measure=trial is not None, prefer_strips=prefer_strips,
                               boundary_parities=boundary_parities)

    baseline, original = fill(faces, loops)
    if trial is None:
        return baseline
    trial_faces, trial_loops, patch = trial
    try:
        candidate, repaired = fill(trial_faces, trial_loops, patch=patch, reuse=original)
    except (QuadLayerError, GeometryToleranceError):
        return baseline
    if repaired.scores[patch].max() < original.scores[patch].max():
        candidate.fallback = baseline
        candidate.diagnostics["shared_endpoint_seams"] = True
        return candidate
    return baseline


@dataclass
class _FaceSamples:
    points: list
    counts: dict
    quads: np.ndarray
    offsets: list
    scores: np.ndarray


def _fill_partition(faces, loops, xy, fixed_edges, size, min_expand_ratio, size_at, cap,
                    policy, max_added_elements, strips, restore, removed_count, patch, reuse, *, measure,
                    prefer_strips=False, boundary_parities=()):
    tol = policy.absolute
    active = [i for i, face in enumerate(faces) if len(face) >= 3]
    rebuild = active if patch is None else [i for i in patch if len(faces[i]) >= 3]
    unchanged = set(active).difference(rebuild)
    # Lock the boundary of the patch to the original samples. Reuse the
    # actual quads outside it so parity repairs cannot propagate across it.
    prescribed = {_edge(a, b): reuse.counts[_edge(a, b)] for i in unchanged for a, b in _edges(faces[i])}
    counts = _sample_counts([faces[i] for i in rebuild], xy, fixed_edges, size, min_expand_ratio,
                            size_at, cap, tol, max_added_elements, strips, prescribed, zip(loops, boundary_parities))
    counts.update(prescribed)
    points = [p.copy() for p in xy] if reuse is None else list(reuse.points)
    lookup = {tuple(p): i for i, p in enumerate(points)}
    def node(p):
        key = tuple(p)
        if key not in lookup:
            lookup[key] = len(points)
            points.append(np.asarray(p, dtype=float))
        return lookup[key]
    chains = {}
    for (a, b), n in counts.items():
        chains[a, b] = [a, *[node(xy[a] + (xy[b] - xy[a]) * (j / n)) for j in range(1, n)], b]
    def sampled(loop):
        result = []
        for a, b in _edges(loop):
            chain = chains.get(_edge(a, b))
            if chain is None:
                _fail("a constrained partition omitted a boundary edge", "invalid_section_boundary")
            result.extend((chain if a < b else chain[::-1])[:-1])
        return result
    quads, unit_cache = [], {}
    starts = []
    for i, face in enumerate(faces):
        if measure:
            starts.append(len(quads))
        if len(face) < 3:
            continue
        if i in unchanged:
            quads.extend(reuse.quads[reuse.offsets[i]:reuse.offsets[i + 1]])
            check_element_limit(len(quads), max_added_elements, stage="constrained_faces")
            continue
        ids = sampled(face)
        check_element_limit(len(quads) + len(ids) // 2 - 1, max_added_elements,
                            stage="constrained_faces", count_kind="lower_bound")
        remaining = None if max_added_elements is None else max_added_elements - len(quads)
        try:
            quads.extend(quadrangulate_face(ids, points, node, tol, remaining, unit_cache,
                                          prefer_strips=prefer_strips))
        except ElementLimitExceeded as error:
            error.context["required_elements"] += len(quads)
            error.context["limit"] = max_added_elements
            raise
        check_element_limit(len(quads), max_added_elements, stage="constrained_faces")
    q = np.asarray(quads, dtype=np.int64)
    used, inverse = np.unique(q, return_inverse=True)
    for key, point in restore.items():
        if key not in lookup:
            _fail("a frozen coordinate is missing from the filled region", "fixed_boundary_conflict")
        points[lookup[key]] = point
    mesh = Mesh2D(np.asarray(points)[used], inverse.reshape(q.shape))
    cells = mesh.nodes[mesh.elements, :2]
    following = np.roll(cells, -1, axis=1)
    edges = following - cells
    short = within_distance(cells, following, policy)
    if np.any(short):
        cell, edge = np.argwhere(short)[0]
        _fail("a constrained Quad4 edge is below geometric resolution", "feature_below_resolution",
              edge=mesh.elements[cell, [edge, (edge + 1) % 4]].tolist(), tolerance=tol,
              measured_distance=float(np.linalg.norm(edges[cell, edge])))
    if np.any(cross(edges, np.roll(edges, -1, axis=1)) <= 0):
        _fail("constrained faces contain a nonconvex quadrilateral")
    if reuse is not None and any(_edge(a, b) not in counts for loop in loops for a, b in _edges(loop)):
        _fail("the endpoint seam would omit an outline segment")
    result_loops = [np.searchsorted(used, sampled(loop)) for loop in loops]
    result = ConstrainedRegion(mesh, result_loops[0], result_loops[1:],
                               {"face_count": len(active), "element_count": len(q),
                                "fixed_boundary_cuts_removed": removed_count})
    samples = None
    if measure:
        lengths = np.linalg.norm(edges, axis=2)
        aspect = lengths.max(axis=1) / lengths.min(axis=1)
        scores = np.zeros(len(faces))
        scores[active] = np.maximum.reduceat(aspect, np.asarray(starts)[active])
        samples = _FaceSamples(points, counts, q, [*starts, len(q)], scores)
    return result, samples
