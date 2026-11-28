"""Plan and validate automatic expansion or a caller-specified target front."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .._geometry import BoxIndex, area, area_epsilon, point_location, segment_contacts
from .._types import QuadLayerError, UnmeshableDirectQuadLayout
from .source import _fail, _input_loop, _simple_loop


def validate_min_expand_ratio(value):
    """Return the dimensionless guide-skip threshold (zero disables skipping)."""
    if value is None:
        return 0.
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        _fail("min_expand_ratio must be a finite nonnegative number or None",
              stage="input_validation", parameter="min_expand_ratio")
    try:
        value = float(value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value) or value < 0:
        _fail("min_expand_ratio must be finite and nonnegative",
              stage="input_validation", parameter="min_expand_ratio")
    return value


def _guide_in_range(ordinates, origin, sign, size, ratio, *, inclusive):
    """Compare world midline separation with a physical reach or skip threshold."""
    first, last = (sign * (float(a) - float(b)) for a, b in zip(ordinates, origin))
    gap = .5 * first + .5 * last
    limit = size * ratio
    if math.isfinite(gap) and math.isfinite(limit):
        error = 8 * math.ulp(max(abs(first), abs(last), limit))
        if abs(gap - limit) > error:
            return gap < limit
    # Resolve equality and products outside float range from the original inputs.
    delta = sum((Fraction(float(a)) - Fraction(float(b))
                 for a, b in zip(ordinates, origin)), Fraction())
    distance = sign * delta
    cutoff = 2 * Fraction(size) * Fraction(ratio)
    return distance <= cutoff if inclusive else distance < cutoff


def _world_side(data, edge):
    normal = data["normals"][edge]
    axis = int(np.argmax(np.abs(normal)))
    sign = int(normal[axis])
    ends = data["chains"][edge][[0, -1]] * data["scale"] + data["origin"]
    # A near-axis chain can have its extreme support at an interior node.
    ends[:, axis] = sign * data["world_source_supports"][edge]
    return ends, sign


def _search_window(data):
    return dict(reach=max(data.get("target_reach", 0.), data["world_expand_h"] * data["ratio"]),
                skip=data["world_h"] * data.get("min_expand_ratio", 0.))


def _expansion_distances(data):
    """Plan supports and pattern distances before any front can collapse."""
    chains, normals = data["chains"], data["normals"]
    tol, expand_h = data["tol"], data["expand_h"]
    supports, distances, snapped, bands, guide_offsets = [], [], [], [], []
    floor_ratio = data.get("min_expand_ratio", 0.)
    floor = floor_ratio * data["h"]
    world_h = data["world_h"]
    if not math.isfinite(floor) or not math.isfinite(world_h * floor_ratio):
        _fail("minimum expansion width exceeds the coordinate range", "numeric_range_exceeded",
              parameter="min_expand_ratio", stage="expansion")
    for edge, (chain, normal, tangent) in enumerate(zip(chains, normals, data["directions"])):
        support = float(np.max(chain @ normal))
        lo, hi = min(chain @ tangent), max(chain @ tangent)
        normal_axis = int(np.argmax(np.abs(normal)))
        sign = int(normal[normal_axis])
        candidates = []
        local_ids = data.get("visible_pattern_ids")
        if local_ids is not None:
            pattern_ids = local_ids[edge]
        elif data.get("growth_space") is not None and data["pattern_records"]:
            ends, sign = _world_side(data, edge)
            pattern_ids = sorted(data["growth_space"].visible_pattern_ids(
                *ends, sign, data["pattern_records"].index, **_search_window(data)))
        elif data["pattern_records"]:
            ends, sign = _world_side(data, edge)
            pattern_ids = data["pattern_records"].index.outward(
                *ends, sign, **_search_window(data), tol=data["tolerance"].absolute)
        else:
            pattern_ids = ()
        for j in pattern_ids:
            pattern = data["pattern_records"][j]
            if normal[pattern.axis] != 0:
                continue
            interval = sorted((pattern.lo * tangent[pattern.axis],
                               pattern.hi * tangent[pattern.axis]))
            if local_ids is None and (interval[1] < lo - tol or interval[0] > hi + tol):
                continue
            axis = 1 - pattern.axis
            distance = float(pattern.support * normal[axis]) - support
            if distance > tol:
                candidates.append((distance, j))
        candidates.sort()
        offsets = []
        for offset, _ in candidates:
            if not offsets or offset - offsets[-1] > tol:
                offsets.append(offset)
        guide_offsets.append(offsets)

        source = sign * data["world_source_supports"][edge]
        origin = (source, source)
        band = []
        pattern_id = None
        distance = expand_h
        for offset, j in candidates:
            if band and offset - band[-1] <= tol:
                continue
            guide = data["world_patterns"][j, :, normal_axis]
            if not _guide_in_range(guide, origin, sign, data["world_expand_h"],
                                   data["ratio"], inclusive=True):
                # Normalized offsets can tie across the exact world-space limit.
                continue
            if floor_ratio and _guide_in_range(guide, origin, sign, world_h,
                                               floor_ratio, inclusive=False):
                band.append(offset)
                origin = guide
                distance = offset + expand_h
                continue
            distance = offset
            pattern_id = j
            break
        bands.append(band)
        supports.append(support + distance)
        distances.append(distance)
        snapped.append(pattern_id)
    data.update(expansion=distances, snapped=snapped, supports=supports, narrow_bands=bands,
                edge_guide_offsets=guide_offsets)
    return supports


def _requests_contact(data, space):
    """Check the actual local advance against visible material and model walls."""

    if space.annulus_blocker(data):
        return True
    if not data["pattern_records"]:
        return False
    for edge in range(len(data["chains"])):
        ends, sign = _world_side(data, edge)
        reach = data["expansion"][edge]
        spans = space.intervals(*ends, sign, data["pattern_records"].index, **_search_window(data))
        masks = {s.pattern_ids for s in spans}
        if len(masks) > 1:
            # The ordinary planner moves a logical side as one straight
            # support. Use local sweeps only if masking actually changes
            # this step, including the origin used to divide a contact.
            one = dict(data)
            for key in ("chains", "directions", "normals", "world_source_supports"):
                one[key] = data[key][edge:edge + 1]
            for mask in masks:
                one["visible_pattern_ids"] = [mask]
                _expansion_distances(one)
                if (one["expansion"][0] != reach or
                        one["narrow_bands"][0] != data["narrow_bands"][edge]):
                    return True
    return False


def _front(data):
    chains, normals = data["chains"], data["normals"]
    supports = _expansion_distances(data)
    front = np.asarray([np.linalg.solve(np.asarray((normals[i - 1], normals[i])),
                                       np.asarray((supports[i - 1], supports[i])))
                        for i in range(len(chains))])
    _validate_front(data, front)
    with np.errstate(over="ignore", invalid="ignore"):
        world_front = front * data["scale"] + data["origin"]
    if not np.all(np.isfinite(world_front)):
        raise UnmeshableDirectQuadLayout("expanded front exceeds the world coordinate range",
                                         stage="world_coordinates")
    data["tolerance"].check_resolution(world_front, stage="world_coordinates", source="layer_front")


def _validate_front(data, front):
    """Certify either an automatically expanded or explicitly supplied front."""
    tol = data["tol"]
    if (not np.all(np.isfinite(front))
            or np.max(np.abs(front)) > np.sqrt(np.finfo(float).max) / 16):
        raise UnmeshableDirectQuadLayout("expanded front exceeds the numeric coordinate range")
    vectors = np.roll(front, -1, axis=0) - front
    if np.any(np.sum(vectors * data["directions"], axis=1) <= tol):
        _fail("expansion closes a slot, edge, or hole", "topology_change")
    _simple_loop(front, tol, "front")
    source = data["source"]
    if area(source) * area(front) <= 0 or area(source) - area(front) <= data["numeric_tol"]:
        _fail("expansion collapses or reverses the boundary", "topology_change")
    a, b = source, np.roll(source, -1, axis=0)
    index = BoxIndex(np.minimum(a, b), np.maximum(a, b), tol)
    for c, d in zip(front, np.roll(front, -1, axis=0)):
        for j in index.query(np.minimum(c, d) - tol, np.maximum(c, d) + tol):
            if segment_contacts(a[j], b[j], c, d, tol):
                _fail("front touches or crosses the source boundary", "topology_change")
    outer, inner = (front, source) if area(source) < 0 else (source, front)
    if point_location(inner[0], outer, tol) != 1:
        _fail("source and front do not bound a single annular layer", "topology_change")
    data.update(front=front, outer=outer, inner=inner)


def _normalize_outline_o(outline_o, data):
    """Resolve a target ID loop while retaining its exact node identities."""
    context = dict(parameter="outline_o", stage="input_validation")
    ids = _input_loop(outline_o, len(data["xy"]), parameter="outline_o")
    points = data["xy"][ids].copy()
    if (not np.all(np.isfinite(points))
            or np.max(np.abs(points)) > np.sqrt(np.finfo(float).max) / 16):
        _fail("outline_o exceeds the numeric coordinate range",
              "numeric_range_exceeded", **context)
    tol = data["tol"]
    directions = _outline_o_directions(points, tol)
    turns = np.sum(directions * np.roll(directions, 1, axis=0), axis=1)
    if np.any(turns < 0):
        _fail("outline_o cannot reverse along an adjacent edge", **context)
    corners = np.flatnonzero(turns == 0)
    for first, last in zip(corners, np.roll(corners, -1)):
        # A long oblique edge can pass a per-segment check after subdivision.
        # Apply the same total transverse-span limit as a reusable source edge.
        stop = last if last > first else last + len(points)
        indices = np.arange(first, stop + 1) % len(points)
        transverse = 1 - int(np.argmax(np.abs(directions[first])))
        if np.ptp(points[indices, transverse]) > tol:
            _fail("outline_o logical edges must be near a global X or Y axis",
                  edge_index=int(first), **context)
    try:
        _simple_loop(points, tol, "outline_o")
    except QuadLayerError as error:
        error.context.update(context)
        raise
    if abs(area(points)) <= area_epsilon(points, data["numeric_tol"]):
        _fail("outline_o has zero area", **context)
    return ids, points


def _outline_o_directions(points, tol):
    vectors = np.roll(points, -1, axis=0) - points
    axes = np.argmax(np.abs(vectors), axis=1)
    rows = np.arange(len(points))
    along = vectors[rows, axes]
    invalid = (np.abs(along) <= tol) | (np.abs(vectors[rows, 1 - axes]) > tol)
    if np.any(invalid):
        _fail("outline_o edges must be nonzero horizontal or vertical segments",
              parameter="outline_o", stage="input_validation",
              edge_index=int(np.flatnonzero(invalid)[0]))
    directions = np.zeros_like(vectors)
    directions[rows, axes] = np.sign(along)
    return directions


def _specified_front(data, target):
    """Match an explicit target to the final, possibly repaired source loop."""
    ids, points = target
    tol = data["tol"]
    context = dict(parameter="outline_o", stage="expansion")
    if np.sign(area(points)) != np.sign(area(data["source"])):
        ids, points = ids[::-1], points[::-1]
    directions = _outline_o_directions(points, tol)
    corners = np.flatnonzero(np.any(directions != np.roll(directions, 1, axis=0), axis=1))
    front = points[corners]
    matches = []
    if len(corners) == len(data["chains"]):
        matches = [i for i in range(len(corners))
                   if np.array_equal(np.roll(directions[corners], -i, axis=0),
                                     data["directions"])]
    if len(matches) != 1:
        _fail("outline_o must have the same cyclic turns as the prepared source",
              "unsupported_new_outline", source_edge_count=len(data["chains"]),
              target_edge_count=len(corners), **context)
    shift = matches[0]
    front = np.roll(front, -shift, axis=0).copy()
    anchors = np.roll(points, -int(corners[shift]), axis=0).copy()
    anchor_ids = np.roll(ids, -int(corners[shift])).copy()
    supports = np.sum(front * data["normals"], axis=1)
    expansion = [float(support - np.max(chain @ normal))
                 for support, chain, normal in zip(supports, data["chains"], data["normals"])]
    if any(distance <= tol for distance in expansion):
        _fail("outline_o edges must lie strictly on the expansion side of the prepared source",
              "topology_change", **context)
    try:
        _validate_front(data, front)
    except QuadLayerError as error:
        error.context.update(context)
        raise
    data.update(supports=supports.tolist(), expansion=expansion,
                snapped=[None] * len(front), outline_anchors=anchors,
                outline_anchor_ids=anchor_ids)
