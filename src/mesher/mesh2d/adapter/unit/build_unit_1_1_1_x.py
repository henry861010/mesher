"""Fill a convex four-sided patch with the 1-1-1-odd Quad4 template."""

from __future__ import annotations

import numpy as np
from ....tolerance import GeometryToleranceError, resolve_tolerance, within_distance

from ...model import Mesh2D, _validate_zero_z
from .._quality import SHAPE_EPS, improves_ring, quad_shape


# Keep an end at exactly one quarter of the mean on the arc-length path after rotation.
_SHORT_END_RATIO = 0.25 * (1 - SHAPE_EPS)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _polygon_area_twice(points: np.ndarray) -> float:
    # Moving the origin near the polygon avoids cancellation for translated meshes.
    xy = points[:, :2] - points[0, :2]
    return float(np.sum(_cross(xy, np.roll(xy, -1, axis=0))))


def _segments_intersect(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    length_tolerance: float,
    area_tolerance: float,
) -> bool:
    """Include crossings, endpoint touches, and collinear overlaps."""

    def orientation(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float(_cross(q - p, r - p))

    def on_segment(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return bool(
            np.all(r >= np.minimum(p, q) - length_tolerance)
            and np.all(r <= np.maximum(p, q) + length_tolerance)
        )

    if np.any(
        np.maximum(np.minimum(a, b), np.minimum(c, d))
        > np.minimum(np.maximum(a, b), np.maximum(c, d)) + length_tolerance
    ):
        return False

    o1 = orientation(a, b, c)
    o2 = orientation(a, b, d)
    o3 = orientation(c, d, a)
    o4 = orientation(c, d, b)
    if o1 * o2 < -area_tolerance**2 and o3 * o4 < -area_tolerance**2:
        return True
    return bool(
        (abs(o1) <= area_tolerance and on_segment(a, b, c))
        or (abs(o2) <= area_tolerance and on_segment(a, b, d))
        or (abs(o3) <= area_tolerance and on_segment(c, d, a))
        or (abs(o4) <= area_tolerance and on_segment(c, d, b))
    )


def _edge_box_pairs(lower, upper, tolerance):
    """Yield overlapping edge boxes in traversal order with bounded scratch space."""
    count = len(lower)
    if count < 2:
        return
    block = max(1, 65_536 // count)
    for start in range(0, count - 1, block):
        stop = min(start + block, count - 1)
        # Pairs in earlier columns have already been checked.
        overlap = np.maximum(lower[start:stop, None, 0], lower[None, start + 1:, 0]) <= (
            np.minimum(upper[start:stop, None, 0], upper[None, start + 1:, 0]) + tolerance)
        overlap &= np.maximum(lower[start:stop, None, 1], lower[None, start + 1:, 1]) <= (
            np.minimum(upper[start:stop, None, 1], upper[None, start + 1:, 1]) + tolerance)
        first, second = np.nonzero(np.triu(overlap))
        yield first + start, second + start + 1


def _boundary_indices(mesh, edges):
    if isinstance(mesh, Mesh2D):
        _validate_zero_z(mesh.nodes)
    nodes = mesh.nodes if isinstance(mesh, Mesh2D) else mesh
    for number, edge in enumerate(edges, start=1):
        if not isinstance(edge, np.ndarray) or edge.ndim != 1:
            raise ValueError(f"edge{number} must be a one-dimensional NumPy array")
        if not np.issubdtype(edge.dtype, np.integer):
            raise ValueError(f"edge{number} must contain integer node indices")
        if edge.size < 2:
            raise ValueError(f"edge{number} must contain at least two nodes")
        if np.any(edge < 0) or np.any(edge >= len(nodes)):
            raise ValueError(f"edge{number} contains an out-of-range node index")

    for number in range(4):
        if edges[number][-1] != edges[(number + 1) % 4][0]:
            raise ValueError("the four edges must join cyclically")

    boundary = np.concatenate([edge[:-1] for edge in edges])
    if np.unique(boundary).size != boundary.size:
        raise ValueError("boundary node indices must be distinct except at edge joins")

    return boundary


def _validate_cyclic_boundary(
    mesh: Mesh2D | np.ndarray, edges: tuple[np.ndarray, ...], *, require_convex: bool
) -> np.ndarray:
    boundary = _boundary_indices(mesh, edges)
    nodes = mesh.nodes if isinstance(mesh, Mesh2D) else mesh
    points = nodes[boundary]
    if not np.all(np.isfinite(points)):
        raise ValueError("boundary node coordinates must be finite")
    xy = points[:, :2]
    scale = float(np.max(np.ptp(xy, axis=0)))
    if scale == 0.0:
        raise ValueError("boundary has zero XY extent")
    length_tolerance = 64.0 * np.finfo(float).eps * scale
    area_tolerance = 64.0 * np.finfo(float).eps * scale * scale
    vectors = np.roll(xy, -1, axis=0) - xy
    if np.any(np.linalg.norm(vectors, axis=1) <= length_tolerance):
        raise ValueError("boundary contains a zero-length segment")

    area_twice = _polygon_area_twice(points)
    if not np.isfinite(area_twice) or abs(area_twice) <= area_tolerance * len(boundary):
        raise ValueError("boundary has zero XY area")
    if require_convex:
        turns = _cross(vectors, np.roll(vectors, -1, axis=0))
        if np.any(np.sign(area_twice) * turns < -area_tolerance):
            raise ValueError("boundary must be convex")

    ends = np.roll(xy, -1, axis=0)
    lower, upper = np.minimum(xy, ends), np.maximum(xy, ends)
    for first, second in _edge_box_pairs(lower, upper, length_tolerance):
        apart = (second != first + 1) & ((first != 0) | (second != len(boundary) - 1))
        for i, j in zip(first[apart], second[apart]):
            if _segments_intersect(xy[i], ends[i], xy[j], ends[j], length_tolerance, area_tolerance):
                raise ValueError("boundary must not self-intersect")

    return boundary


def _validate_boundary(
    mesh: Mesh2D | np.ndarray, edges: tuple[np.ndarray, ...], *, require_convex: bool = True
) -> int:
    _validate_cyclic_boundary(mesh, edges, require_convex=require_convex)
    lengths = [len(edge) for edge in edges]
    long_edges = [index for index, length in enumerate(lengths) if length > 2]
    if len(long_edges) > 1 or any(length % 2 for length in lengths):
        raise ValueError("three edges must have two nodes and the fourth an even number")
    return long_edges[0] if long_edges else 0


def _validate_quads(nodes: np.ndarray, quads: np.ndarray) -> None:
    points = nodes[quads]
    if not np.all(np.isfinite(points)):
        raise ValueError("generated node coordinates must be finite")
    xy = points[:, :, :2]
    edges = np.roll(xy, -1, axis=1) - xy
    corners = _cross(edges, np.roll(edges, -1, axis=1))
    scale = float(np.max(np.ptp(xy.reshape(-1, 2), axis=0)))
    area_tolerance = 64.0 * np.finfo(float).eps * scale * scale
    if not np.all(np.isfinite(corners)) or np.any(corners <= area_tolerance):
        raise ValueError("generated quadrilaterals are degenerate or inverted")


def _ring_improves(current, trial, min_edge, span):
    aspect, jacobian = quad_shape(np.concatenate((current, trial)), min_edge=min_edge, span=span)
    count = len(current)
    return improves_ring(aspect[:count].max(), jacobian[:count].min(),
                         aspect[count:].max(), jacobian[count:].min())


def _represented_ring_check(boundary, policy, to_world, to_local):
    """Validate a move after rounding generated points and restoring fixed points exactly."""
    def check(ring, current, trial, span):
        with np.errstate(over="ignore", invalid="ignore"):
            world = to_world(np.stack((current, trial)))
        fixed = ring < len(boundary)
        world[:, fixed] = boundary[ring[fixed], :2]
        if not np.all(np.isfinite(world)):
            return False
        if np.any(within_distance(world[1], np.roll(world[1], -1, axis=1), policy)):
            return False
        before, after = to_local(world)
        if np.array_equal(after, trial) and np.array_equal(before, current):
            return True  # The local shape check used these exact coordinates.
        return _ring_improves(before, after, 0., span)

    return check


def _adjust_short_ends(nodes, quads, candidates, *, min_edge, span, check_move):
    for node, first_quad, candidate in candidates:
        # Only this peel and the next peel (or closing quad) touch the node.
        nearby = quads[first_quad:first_quad + 6]
        ring = nearby[np.any(nearby == node, axis=1)]
        current = nodes[ring, :2]
        trial = current.copy()
        trial[ring == node] = candidate
        if (_ring_improves(current, trial, min_edge, span)
                and (check_move is None or check_move(ring, current, trial, span))):
            nodes[node, :2] = candidate


def _stage_unit_1_1_1_x(
    nodes: np.ndarray, edges: tuple[np.ndarray, ...], long_index: int, *, boundary, min_edge, check_move
) -> tuple[np.ndarray, np.ndarray]:
    """Return all staged nodes and the new quads on a validated CCW boundary."""
    edges = edges[long_index:] + edges[:long_index]
    lower = edges[0].tolist()
    top_right = int(edges[1][-1])
    top_left = int(edges[3][0])
    original_node_count = len(nodes)
    added_nodes: list[np.ndarray] = []
    added_quads: list[list[int]] = []
    candidates: list[tuple[int, int, np.ndarray]] = []

    def coordinate(index: int) -> np.ndarray:
        return nodes[index, :2] if index < original_node_count else added_nodes[index - original_node_count]

    while len(lower) > 2:
        lower_points = np.asarray([coordinate(index) for index in lower])
        lengths = np.linalg.norm(np.diff(lower_points[:, :2], axis=0), axis=1)
        total_length = float(np.sum(lengths))
        fraction_left = float(lengths[0] / total_length)
        fraction_right = float(1.0 - lengths[-1] / total_length)
        upper_left, upper_right = coordinate(top_left), coordinate(top_right)
        new_left = 0.5 * (
            lower_points[1]
            + (1.0 - fraction_left) * upper_left
            + fraction_left * upper_right
        )
        new_right = 0.5 * (
            lower_points[-2]
            + (1.0 - fraction_right) * upper_left
            + fraction_right * upper_right
        )
        left_index = original_node_count + len(added_nodes)
        right_index = left_index + 1
        short_limit = _SHORT_END_RATIO * total_length / len(lengths)
        if lengths[0] < short_limit:
            target = upper_left + (upper_right - upper_left) / len(lengths)
            candidates.append((left_index, len(added_quads), 0.5 * (lower_points[1] + target)))
        if lengths[-1] < short_limit:
            target = upper_right + (upper_left - upper_right) / len(lengths)
            candidates.append((right_index, len(added_quads), 0.5 * (lower_points[-2] + target)))
        added_nodes.extend((new_left, new_right))
        added_quads.extend(
            (
                [lower[0], lower[1], left_index, top_left],
                [top_left, left_index, right_index, top_right],
                [lower[-2], lower[-1], top_right, right_index],
            )
        )
        lower = lower[1:-1]
        top_left, top_right = left_index, right_index

    added_quads.append([lower[0], lower[1], top_right, top_left])
    new_xy = np.asarray(added_nodes, dtype=np.float64).reshape(-1, 2)
    new_nodes = np.column_stack((new_xy, np.zeros(len(new_xy))))
    combined_nodes = np.concatenate((nodes, new_nodes), axis=0)
    new_quads = np.asarray(added_quads, dtype=np.int64)
    if candidates:
        span = np.ptp(nodes[boundary, :2], axis=0).max()
        _adjust_short_ends(combined_nodes, new_quads, candidates, min_edge=min_edge,
                           span=span, check_move=check_move)
    return combined_nodes, new_quads


def _physical_boundary(nodes, boundary, tolerance, *, represented=False):
    policy = resolve_tolerance(tolerance)
    points = nodes[boundary, :2]
    policy.check_resolution(points, stage="unit_boundary", source="fixed_boundary")
    with np.errstate(over="ignore", invalid="ignore"):
        lengths = np.hypot.reduce(np.roll(points, -1, axis=0) - points, axis=1)
    short = (within_distance(points, np.roll(points, -1, axis=0), policy)
             if represented else lengths <= policy.absolute)
    if np.any(short):
        raise GeometryToleranceError("a fixed unit boundary edge is below geometric resolution",
                                     code="feature_below_resolution", stage="unit_boundary",
                                     source="fixed_boundary", measured_distance=float(lengths.min()),
                                     minimum_length=float(lengths.min()), tolerance=policy.absolute)
    return policy


def _physical_quads(nodes, quads, tolerance, *, represented=False):
    policy = resolve_tolerance(tolerance)
    points = nodes[quads, :2]
    with np.errstate(over="ignore", invalid="ignore"):
        lengths = np.hypot.reduce(np.roll(points, -1, axis=1) - points, axis=2)
    short = (within_distance(points, np.roll(points, -1, axis=1), policy)
             if represented else lengths <= policy.absolute)
    if np.any(short):
        raise GeometryToleranceError("generated unit edges are below geometric resolution",
                                     code="feature_below_resolution", stage="unit_construction",
                                     source="generated_edges", measured_distance=float(lengths.min()),
                                     minimum_length=float(lengths.min()), tolerance=policy.absolute)


def _build_unit_1_1_1_x(
    mesh: Mesh2D,
    edge1: np.ndarray,
    edge2: np.ndarray,
    edge3: np.ndarray,
    edge4: np.ndarray,
    *, tolerance=None, _check_move=None,
) -> Mesh2D:
    """Append an all-Quad4 patch bounded by three one-segment edges.

    The fourth edge has an odd number of segments. Each layer consumes one
    segment from either end of that edge and adds three quads. Coordinates of
    new nodes are halfway from the next boundary node to its arc-length-aligned
    point on the opposite edge. For an end segment shorter than one quarter of
    the mean, an evenly spaced opposite-edge point is tried if it improves the
    incident quads. A final quad closes the patch.

    All inputs are validated before the mesh is changed. The patch interior is
    assumed to be empty; existing nodes and elements are preserved.
    ``tolerance`` is a policy or positive absolute distance (default 1e-3).
    Fixed and generated edges must exceed it; numerical shape checks remain
    independent of this physical resolution.
    """
    if not isinstance(mesh, Mesh2D):
        raise TypeError("mesh must be a Mesh2D instance")

    edges = (edge1, edge2, edge3, edge4)
    long_index = _validate_boundary(mesh, edges)
    boundary = np.concatenate([edge[:-1] for edge in edges])
    policy = _physical_boundary(mesh.nodes, boundary, tolerance)
    if _polygon_area_twice(mesh.nodes[boundary]) < 0.0:
        edges = tuple(edge[::-1] for edge in edges[::-1])
        long_index = 3 - long_index

    combined_nodes, new_quads = _stage_unit_1_1_1_x(
        mesh.nodes, edges, long_index, boundary=boundary, min_edge=policy.absolute, check_move=_check_move)
    _validate_quads(combined_nodes, new_quads)
    _physical_quads(combined_nodes, new_quads, policy)
    combined_elements = np.concatenate((mesh.elements, new_quads), axis=0)
    mesh.replace_data(nodes=combined_nodes, elements=combined_elements)
    return mesh


def _public_unit(mesh, edges, builder, tolerance, **kwargs):
    """Stage just the boundary in a safe frame, then restore original IDs."""
    if not isinstance(mesh, Mesh2D):
        raise TypeError("mesh must be a Mesh2D instance")
    boundary = _boundary_indices(mesh, edges)
    points = mesh.nodes[boundary]
    policy = resolve_tolerance(tolerance)
    policy.check_resolution(points, stage="unit_boundary", source="fixed_boundary")
    # Scale before subtracting: opposite large finite coordinates may have
    # an unrepresentable difference in the caller's frame.
    exponent = int(np.frexp(np.max(np.abs(points[:, :2])))[1])
    scaled = np.ldexp(points[:, :2], -exponent)
    origin = scaled[0].copy()
    span = float(np.ptp(scaled, axis=0).max())
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        local_tol = float(np.ldexp(policy.absolute, -exponent) / span) if span else np.inf
    if not np.isfinite(local_tol) or local_tol <= 0 or not span:
        raise GeometryToleranceError("unit frame cannot resolve the requested tolerance",
                                     code="numeric_resolution_exceeded", stage="unit_boundary")
    local = np.column_stack(((scaled - origin) / span, np.zeros(len(boundary))))
    offsets = np.cumsum([0, *(len(edge) - 1 for edge in edges)])
    local_edges = tuple(np.r_[np.arange(offsets[i], offsets[i + 1]),
                             offsets[(i + 1) % 4]].astype(np.int64) for i in range(4))
    staged = Mesh2D(local, np.empty((0, 4), dtype=np.int64))
    diagnostics = kwargs.get("_diagnostics")
    if diagnostics is not None:
        kwargs["_diagnostics"] = {}

    def to_world(xy):
        return np.ldexp(xy * span + origin, exponent)

    def to_local(xy):
        return (np.ldexp(xy, -exponent) - origin) / span

    builder(staged, *local_edges, tolerance=local_tol,
            _check_move=_represented_ring_check(points, policy, to_world, to_local), **kwargs)
    with np.errstate(over="ignore", invalid="ignore"):
        added = np.column_stack((to_world(staged.nodes[len(boundary):, :2]),
                                 np.zeros(len(staged.nodes) - len(boundary))))
    if not np.all(np.isfinite(added)):
        raise GeometryToleranceError("unit coordinates cannot be represented",
                                     code="numeric_resolution_exceeded", stage="unit_construction")
    restored = np.vstack((points, added))
    # Validate the actually represented result in the same safe frame.
    represented = np.column_stack((to_local(restored[:, :2]), np.zeros(len(restored))))
    try:
        _validate_quads(represented, staged.elements)
    except ValueError as error:
        raise GeometryToleranceError("restored unit shape cannot be represented",
                                     code="numeric_resolution_exceeded", stage="unit_construction") from error
    _physical_boundary(restored, np.arange(len(boundary)), policy, represented=True)
    _physical_quads(restored, staged.elements, policy, represented=True)
    mapping = np.r_[boundary, np.arange(len(mesh.nodes), len(mesh.nodes) + len(added))]
    mesh.replace_data(nodes=np.vstack((mesh.nodes, added)),
                      elements=np.vstack((mesh.elements, mapping[staged.elements])))
    if diagnostics is not None:
        diagnostics.update(kwargs["_diagnostics"])
    return mesh


def build_unit_1_1_1_x(
    mesh: Mesh2D,
    edge1: np.ndarray,
    edge2: np.ndarray,
    edge3: np.ndarray,
    edge4: np.ndarray,
    *,
    tolerance=None,
) -> Mesh2D:
    return _public_unit(mesh, (edge1, edge2, edge3, edge4), _build_unit_1_1_1_x, tolerance)


build_unit_1_1_1_x.__doc__ = _build_unit_1_1_1_x.__doc__


__all__ = ["build_unit_1_1_1_x"]
