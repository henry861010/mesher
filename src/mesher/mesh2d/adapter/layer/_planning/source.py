"""Validate source mesh and patterns, then normalize their coordinate frame."""
from __future__ import annotations

from itertools import chain

import numpy as np
from .....tolerance import GeometryToleranceError, resolve_tolerance, within_distance

from ....model import Mesh2D, _validate_zero_z
from .._geometry import BoxIndex, area, cross, intervals_cover, scaled_cell_edges, segment_contacts
from .._old_mesh import old_pattern_geometry
from .._pattern_index import PatternFrame, PatternIndex, record_work
from .._patterns import (PATTERN_RANGE_LIMIT, AxisPattern, covered_intervals,
                         occupied_intervals, pattern_contacts)
from .._types import QuadLayerError, UnmeshableDirectQuadLayout


def _fail(message, code="invalid_input", **context):
    raise QuadLayerError(message, code=code, **context)


def _input_scalar(value, parameter):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating, np.ndarray)):
        _fail(f"{parameter} must be a finite real scalar",
              stage="input_validation", parameter=parameter)
    try:
        return float(value)
    except QuadLayerError:
        raise
    except (TypeError, ValueError, OverflowError) as error:
        raise QuadLayerError(f"{parameter} must be a finite scalar",
                             code="invalid_input", stage="input_validation",
                             parameter=parameter) from error


def _simple_loop(polygon, tol, name):
    following = np.roll(polygon, -1, axis=0)
    lower, upper = np.minimum(polygon, following), np.maximum(polygon, following)
    index = BoxIndex(lower, upper, tol)
    for i, (a, b) in enumerate(zip(polygon, following)):
        for j in index.query(lower[i] - tol, upper[i] + tol):
            if j <= i or j == i + 1 or (i == 0 and j == len(polygon) - 1):
                continue
            if segment_contacts(a, b, polygon[j], following[j], tol):
                _fail(f"{name} intersects or touches itself", "topology_change", edges=(i, int(j)))


def _normalize_patterns(pattern_lines, origin, scale, tol, source):
    def range_failure(reason, index=None):
        raise QuadLayerError("patterns exceed the source-relative numeric range",
                             code="numeric_range_exceeded", stage="input_validation",
                             pattern_index=index, limit=PATTERN_RANGE_LIMIT, reason=reason)

    try:
        raw = np.asarray(pattern_lines)
        if raw.shape in ((0,), (0, 2, 2)):
            empty = np.empty((0, 2, 2))
            return empty, empty
        if (raw.shape[1:] != (2, 2) or raw.ndim != 3 or np.iscomplexobj(raw)
                or (raw.dtype.kind == "O" and any(np.iscomplexobj(v) for v in raw.flat))):
            _fail("patterns must be real XY segments with shape (n, 2, 2)", parameter="pattern_lines")
        world_patterns = np.asarray(raw, dtype=float)
    except QuadLayerError:
        raise
    except OverflowError:
        range_failure("coordinate_conversion")
    except (ValueError, TypeError) as exc:
        raise QuadLayerError("patterns must have shape (n, 2, 2)") from exc
    if not np.all(np.isfinite(world_patterns)):
        _fail("patterns must be finite XY segments with shape (n, 2, 2)")
    with np.errstate(over="ignore", invalid="ignore"):
        patterns = (world_patterns - origin) / scale
    # Source coordinates are within one unit of the chosen source-node origin.
    # Bound endpoints before subtraction, lengths, or spatial-index queries.
    lower, upper = source.min(axis=0), source.max(axis=0)
    result = []
    for i, segment in enumerate(patterns):
        if (not np.all(np.isfinite(segment))
                or np.any(np.abs(segment) > PATTERN_RANGE_LIMIT + 1.0)):
            range_failure("endpoint_distance", i)
        distance = np.maximum(lower - segment, segment - upper)
        if np.any(distance > PATTERN_RANGE_LIMIT):
            range_failure("endpoint_distance", i)
        delta = segment[1] - segment[0]
        axis = int(np.argmax(np.abs(delta)))
        if abs(delta[axis]) > PATTERN_RANGE_LIMIT:
            range_failure("length", i)
        if abs(delta[axis]) <= tol or abs(delta[1 - axis]) > tol:
            _fail("patterns must be nonzero horizontal or vertical segments", pattern_index=i)
        segment[:, 1 - axis] = segment[:, 1 - axis].mean()
        if delta[axis] < 0:
            segment = segment[::-1]
        result.append(segment)
    # Geometric classification merges duplicates later, retaining original IDs.
    return np.asarray(result), world_patterns


def _input_loop(outline, node_count, *, parameter="outline_i"):
    """Read a complete public loop without accepting grouped legacy input."""
    context = dict(stage="input_validation", parameter=parameter)
    try:
        raw = np.asarray(outline)
    except QuadLayerError:
        raise
    except (TypeError, ValueError, OverflowError) as error:
        raise QuadLayerError(f"{parameter} must be a one-dimensional integer node-ID loop",
                             code="invalid_input", **context) from error
    if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
        _fail(f"{parameter} must be a one-dimensional integer node-ID loop", **context)
    if np.any(raw < 0) or np.any(raw >= node_count):
        _fail(f"{parameter} contains out-of-range node IDs", **context)
    if len(raw) > 1 and raw[-1] == raw[0]:
        raw = raw[:-1]
    if len(raw) < 4:
        _fail(f"{parameter} needs at least four boundary nodes", **context)
    if len(np.unique(raw)) != len(raw):
        _fail(f"{parameter} repeats a node other than its closing point", **context)
    # A stable initial frame makes normalization independent of input start
    # and winding, including when the lowest node is in the middle of an edge.
    return np.roll(raw.astype(np.int64, copy=True), -int(np.argmin(raw)))


def _pattern_contact_origin(mesh, data, *, fixed_frame):
    """Choose one frame that preserves threshold contacts on straight, parallel supports."""
    if not data["pattern_records"]:
        return None
    near = [{}, {}]
    scale, tol = data["scale"], data["tol"]
    for ids, tangent in zip(data["ids"], data["directions"]):
        along = int(np.argmax(np.abs(tangent)))
        axis = 1 - along
        points = mesh.nodes[ids, :2]
        support = float(points[0, axis])
        if np.any(points[:, axis] != support):
            continue
        local_support = data["xy"][ids[0], axis]
        for pattern in data["pattern_records"].nearby(data["xy"][ids]):
            j, = pattern.ids
            if pattern.axis != along:
                continue
            # Any alternate origin lies inside the source box (unit span).
            # Only pairs this close to T can change classification on rounding.
            gap = abs(pattern.support - local_support)
            error = 16 * np.finfo(float).eps * max(1., abs(pattern.support), tol)
            if abs(gap - tol) > error:
                continue
            guide = data["world_patterns"][j]
            if (guide[0, axis] != guide[1, axis]
                    or guide[:, along].max() < points[:, along].min()
                    or guide[:, along].min() > points[:, along].max()):
                continue
            ordinate = float(guide[0, axis])
            near[axis][support, ordinate] = (within_distance(support, ordinate, data["tolerance"]), j)

    def agrees(origin, pair, contact):
        support, guide = ((value - float(origin)) / scale for value in pair)
        # Both the fast axis comparison and the exact distance predicate are
        # used downstream. They must give the same answer in this frame.
        return (np.isfinite(support) and np.isfinite(guide)
                and (abs(guide - support) <= tol) == contact
                and within_distance(guide, support, tol) == contact)

    origin = data["origin"].copy()
    for axis, pairs in enumerate(near):
        conflicts = [pair for pair, (contact, _) in pairs.items()
                     if not agrees(origin[axis], pair, contact)]
        if not conflicts:
            continue
        if not fixed_frame:
            for candidate in dict.fromkeys(support for support, _ in chain(conflicts, pairs)):
                if all(agrees(candidate, pair, contact) for pair, (contact, _) in pairs.items()):
                    origin[axis] = candidate
                    break
            else:
                candidate = None
            if candidate is not None:
                continue
        pair = conflicts[0]
        _fail("the common source frame cannot resolve a parallel pattern contact",
              code="numeric_resolution_exceeded", stage="pattern_normalization",
              parameter="pattern_lines", pattern_index=pairs[pair][1], axis=axis,
              source_support=pair[0], pattern_support=pair[1], tolerance=data["tolerance"].absolute)
    return None if np.array_equal(origin, data["origin"]) else origin


def _source_chains(flat, xy, tol, *, geometric_order=False):
    """Group a caller-oriented frozen boundary into cyclic cardinal runs."""
    context = dict(stage="input_validation", parameter="outline_i")
    vectors = xy[np.roll(flat, -1)] - xy[flat]
    if np.any(np.linalg.norm(vectors, axis=1) <= tol):
        _fail("outline_i segments must have nonzero XY length", **context)
    axes = np.argmax(np.abs(vectors), axis=1)
    directions = np.zeros_like(vectors)
    rows = np.arange(len(flat))
    directions[rows, axes] = np.sign(vectors[rows, axes])
    corners = np.flatnonzero(np.any(directions != np.roll(directions, 1, axis=0), axis=1))
    if len(corners) < 4:
        _fail("outline_i needs at least four logical edges", **context)
    if geometric_order:
        points = xy[flat[corners]]
        first = np.lexsort((points[:, 1], points[:, 0]))[0]
    else:
        first = np.lexsort((flat[(corners + 1) % len(flat)], flat[corners]))[0]
    corners = np.roll(corners, -first)
    return [flat[np.arange(start, (end if end > start else end + len(flat)) + 1)
                 % len(flat)].copy()
            for start, end in zip(corners, np.roll(corners, -1))]


def _prepare(mesh, outline_i, element_size, pattern_lines, expand_ratio, tolerance,
             *, expand_size=None, _semantic_directions=None, _frame=None, _joined_oblique=False, _geometric_order=False):
    if not isinstance(mesh, Mesh2D):
        _fail("mesh must be a Mesh2D")
    try:
        _validate_zero_z(mesh.nodes)
    except ValueError as exc:
        raise QuadLayerError(str(exc)) from exc
    if not len(mesh.elements):
        _fail("layer extension requires at least one existing Quad4 element", "empty_mesh")
    h = _input_scalar(element_size, "element_size")
    ratio = _input_scalar(expand_ratio, "expand_ratio")
    try:
        policy = resolve_tolerance(tolerance)
    except (TypeError, ValueError, OverflowError) as error:
        raise QuadLayerError("tolerance must be finite and positive", code="invalid_input",
                             stage="input_validation", parameter="tolerance") from error
    if not np.isfinite(h) or h <= 0:
        _fail("element_size must be finite and positive",
              stage="input_validation", parameter="element_size")
    expand_h = h if expand_size is None else _input_scalar(expand_size, "expand_size")
    if not np.isfinite(expand_h) or expand_h <= 0:
        _fail("expand_size must be finite and positive",
              stage="input_validation", parameter="expand_size")
    if h <= policy.absolute or expand_h <= policy.absolute:
        _fail("element and expansion sizes must exceed the geometric tolerance",
              code="feature_below_resolution", stage="input_validation",
              source="layer", parameter="element_size" if h <= policy.absolute else "expand_size",
              measured_distance=min(h, expand_h),
              element_size=h, expand_size=expand_h, tolerance=policy.absolute)
    if not np.isfinite(ratio) or ratio < 1:
        _fail("expand_ratio must be finite and at least 1",
              stage="input_validation", parameter="expand_ratio")
    if not np.all(np.isfinite(mesh.nodes)):
        _fail("all mesh nodes must be finite")
    if len(mesh.elements) and (np.any(mesh.elements < 0) or np.any(mesh.elements >= len(mesh.nodes))):
        _fail("mesh contains out-of-range node IDs")
    if len(mesh.elements) and np.any(np.diff(np.sort(mesh.elements, axis=1), axis=1) == 0):
        _fail("input elements must be Quad4 with four distinct node IDs", "quad_only_input")
    input_directions = _semantic_directions
    if _semantic_directions is None:
        flat = _input_loop(outline_i, len(mesh.nodes))
        if _geometric_order:
            # Original node IDs depend on seed order. A combined source must
            # choose the same normalization frame for equivalent geometry.
            points = mesh.nodes[flat, :2]
            first = int(np.lexsort((points[:, 1], points[:, 0]))[0])
            flat = np.roll(flat, -first)
        ids = None
    else:
        # Staged repairs carry directions for possibly oblique segments. They
        # must retain their semantic grouping and original numeric frame.
        ids = []
        for chain in outline_i:
            raw = np.asarray(chain)
            if (raw.ndim != 1 or len(raw) < 2
                    or not np.issubdtype(raw.dtype, np.integer)
                    or np.any(raw < 0) or np.any(raw >= len(mesh.nodes))):
                _fail("prepared source has an invalid node chain", stage="repair_outline")
            ids.append(raw.astype(np.int64, copy=True))
        if len(ids) < 4 or any(a[-1] != b[0] for a, b in zip(ids, ids[1:] + ids[:1])):
            _fail("prepared source chains must form a closed loop", stage="repair_outline")
        flat = np.concatenate([chain[:-1] for chain in ids])
        if len(np.unique(flat)) != len(flat):
            _fail("prepared source repeats a node", stage="repair_outline")
    original = mesh.nodes[flat, :2]
    try:
        policy.check_resolution(mesh.nodes[:, :2], stage="input_validation", source="mesh")
    except GeometryToleranceError as error:
        raise QuadLayerError(str(error), code=error.code, **error.context) from error
    origin = original[0].copy() if _frame is None else _frame["origin"].copy()
    scale = float(np.max(np.ptp(original, axis=0))) if _frame is None else _frame["scale"]
    if not np.isfinite(scale) or scale <= 0:
        _fail("source boundary has zero or unrepresentable extent")
    xy = (mesh.nodes[:, :2] - origin) / scale
    h /= scale
    world_expand_h = expand_h
    expand_h /= scale
    if not np.isfinite(h) or h <= 0 or not np.all(np.isfinite(xy)):
        _fail("geometry and target size have incompatible numeric scales")
    if not np.isfinite(expand_h) or expand_h <= 0:
        _fail("geometry and expand_size have incompatible numeric scales",
              stage="input_validation", parameter="expand_size")
    numeric_tol = max(128 * np.finfo(float).eps,
                      4 * abs(float(np.spacing(np.max(np.abs(original)))) / scale))
    tol = policy.normalized(scale)
    if _frame is not None:
        tol = max(tol, _frame["tol"])
        numeric_tol = max(numeric_tol, _frame["numeric_tol"])
    if h <= 32 * numeric_tol:
        raise UnmeshableDirectQuadLayout("element_size is below geometric resolution")
    if expand_h <= 32 * numeric_tol:
        raise UnmeshableDirectQuadLayout("expand_size is below geometric resolution",
                                        stage="input_validation", parameter="expand_size")
    if ids is None:
        ids = _source_chains(flat, xy, tol, geometric_order=_geometric_order)
        flat = np.concatenate([chain[:-1] for chain in ids])
    source = xy[flat]
    chains = [xy[chain].copy() for chain in ids]
    if _joined_oblique:
        # Only accepted, angle-limited region joins enter here. Their real
        # coordinates form the inner weld; the next front has cardinal sides.
        vectors = np.asarray([chain[-1] - chain[0] for chain in chains])
        dominant = np.argmax(np.abs(vectors), axis=1)
        _semantic_directions = np.zeros_like(vectors)
        rows = np.arange(len(chains))
        _semantic_directions[rows, dominant] = np.sign(vectors[rows, dominant])
    if _semantic_directions is not None:
        semantic = np.asarray(_semantic_directions, dtype=float)
        if (semantic.shape != (len(chains), 2)
                or not np.all(np.isin(semantic, (-1., 0., 1.)))
                or not np.all(np.sum(np.abs(semantic), axis=1) == 1)):
            _fail("prepared source directions must be cardinal unit vectors",
                  code="unsupported_slot_repair", stage="repair_outline")
    directions = []
    for i, chain in enumerate(chains):
        delta = chain[-1] - chain[0]
        axis = int(np.argmax(np.abs(delta if _semantic_directions is None else semantic[i])))
        length = abs(delta[axis])
        direction = np.zeros(2)
        direction[axis] = 1 if delta[axis] >= 0 else -1
        if _semantic_directions is not None:
            direction = semantic[i].copy()
        if length <= tol or (_semantic_directions is None
                             and np.ptp(chain[:, 1 - axis]) > tol):
            _fail("outline_i edges must be near a global X or Y axis",
                  parameter="outline_i", edge_index=i)
        if np.any(np.diff(chain @ direction) <= tol):
            _fail("nodes on each logical edge must be strictly ordered",
                  parameter="outline_i", edge_index=i)
        directions.append(direction)
    directions = np.asarray(directions)
    if np.any(np.sum(directions * np.roll(directions, -1, axis=0), axis=1) != 0):
        _fail("adjacent logical edges must be perpendicular; combine collinear chains")
    _simple_loop(source, tol, "source")
    if abs(area(source)) <= numeric_tol:
        _fail("source boundary has zero area")
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))
    frozen = np.vstack([np.column_stack((edge[:-1], edge[1:])) for edge in ids])
    if len(mesh.elements):
        edges = scaled_cell_edges(mesh.nodes[mesh.elements, :2], scale)
        following = np.roll(edges, -1, axis=1)
        turns = cross(edges, following)
        threshold = numeric_tol * np.maximum(np.linalg.norm(edges, axis=2),
                                             np.linalg.norm(following, axis=2))
        # A large, nearly collinear remote cell can lose the sign of a turn
        # even when the minimum altitude based on the source span is small.
        products = abs(edges[..., 0] * following[..., 1]) + abs(edges[..., 1] * following[..., 0])
        threshold = np.maximum(threshold, 8 * np.finfo(float).eps * products)
        invalid = ~(np.all(turns > threshold, axis=1) | np.all(turns < -threshold, axis=1))
        if invalid.any():
            _fail("existing Quad4 elements must be nondegenerate and strictly convex",
                  element_index=int(np.flatnonzero(invalid)[0]))
    if isinstance(pattern_lines, PatternIndex):
        index = pattern_lines
        normalized = None
        if not index.frame_safe(origin, scale, tol):
            normalized, _ = _normalize_patterns(index.lines, origin, scale, tol, source)
    else:
        normalized, world = _normalize_patterns(pattern_lines, origin, scale, tol, source)
        index = PatternIndex(world)
        record_work("physical_versions")
        if index.frame_safe(origin, scale, tol):
            normalized = None
    pattern_records = PatternFrame(index, origin, scale, tol, normalized)
    world_source_supports = [float(np.max(mesh.nodes[chain, :2] @ normal))
                             for chain, normal in zip(ids, normals)]
    data = dict(xy=xy, ids=ids, source=source, chains=chains, normals=normals,
                directions=directions, frozen=frozen,
                pattern_records=pattern_records,
                world_patterns=index.lines, world_source_supports=world_source_supports,
                h=h, world_h=float(element_size), expand_h=expand_h, world_expand_h=world_expand_h,
                ratio=ratio, tol=tol, numeric_tol=numeric_tol,
                tolerance=policy, origin=origin, scale=scale)
    contact_origin = _pattern_contact_origin(mesh, data, fixed_frame=_frame is not None)
    if contact_origin is None:
        return data
    frame = dict(origin=contact_origin, scale=scale, tol=tol, numeric_tol=numeric_tol)
    return _prepare(mesh, outline_i, element_size, index, expand_ratio, policy,
                    expand_size=expand_size, _semantic_directions=input_directions, _frame=frame,
                    _joined_oblique=_joined_oblique, _geometric_order=_geometric_order)


def _validate_old_patterns(mesh, data):
    patterns, xy, tol = data["pattern_records"], data["xy"], data["tol"]
    if not len(patterns):
        return
    frozen_points = xy[data["frozen"]]
    index = BoxIndex(frozen_points.min(axis=1), frozen_points.max(axis=1), tol)
    for pattern in patterns.nearby(frozen_points, extra=tol):
        i, = pattern.ids
        for j in index.query(*pattern.bounds(tol)):
            c, d = frozen_points[j]
            if covered_intervals(pattern, frozen_points[j:j + 1], tol):
                continue
            for point in pattern_contacts(pattern, c, d, tol):
                if min(np.linalg.norm(point - c), np.linalg.norm(point - d)) > tol:
                    _fail("pattern would split a frozen source segment", "fixed_boundary_conflict", pattern_index=i)
    if not len(mesh.elements):
        return
    snapshot = old_pattern_geometry(mesh, patterns, data["tolerance"].absolute)
    data["old_edge_keys"] = snapshot.keys
    data["old_boundary_edge_keys"] = snapshot.boundary
    frame_key = (*data["origin"], data["scale"], tol)
    data["_old_patterns_checked"] = True
    if frame_key in snapshot.certified:
        return

    def in_bounds(points, lower, upper):
        return points[np.all((points.max(axis=1) + tol >= lower)
                             & (points.min(axis=1) - tol <= upper), axis=1)]

    for i, (rows, edges) in snapshot.candidate_pairs(patterns.index).items():
        pattern = patterns[i]
        lo, hi = pattern.bounds(tol)
        cells = in_bounds(xy[mesh.elements[rows]], lo, hi)
        if not len(cells):
            continue
        record_work("old_coverage_checks")
        required = occupied_intervals(pattern, cells, tol)
        if not required:
            continue
        lines = in_bounds(xy[snapshot.keys[edges]], lo, hi)
        covering = covered_intervals(pattern, lines, tol)
        if not intervals_cover(required, covering, tol):
            _fail("pattern cuts through an existing element", "fixed_boundary_conflict", pattern_index=i)
    snapshot.certified.add(frame_key)
