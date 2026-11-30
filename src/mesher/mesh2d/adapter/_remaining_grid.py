"""Straighten adjacent grid lines before freezing the last adaptive interface."""
from dataclasses import replace
import math

import numpy as np

from ..._compat import zip_strict
from ..generators._adjust_grid import indexed_edges
from ..generators._holed_grid import _fits_size
from ..model import Mesh2D
from ._quality import quad_shape


_EPS = 64 * np.finfo(float).eps


def _step(half_edges, count):
    """Rotate directed edge indices around their own CCW Quad4."""
    return 4 * (half_edges // 4) + (half_edges + count) % 4


def _twins(cells, node_count):
    starts = cells.ravel()
    ends = np.roll(cells, -1, axis=1).ravel()
    keys = np.minimum(starts, ends).astype(np.int64) * node_count + np.maximum(starts, ends)
    order = np.argsort(keys, kind="stable")
    adjacent = keys[order[:-1]] == keys[order[1:]]
    a, b = order[:-1][adjacent], order[1:][adjacent]
    twin = np.full(len(keys), -1, dtype=np.intp)
    twin[a], twin[b] = b, a
    return twin


def _constraints(xy, rings, contours, patterns, frozen, tol):
    """Contour anchors may change track; pattern nodes and frozen chains may not move."""
    required = np.zeros(len(xy), dtype=bool)
    for ring, contour in zip_strict(rings, contours):
        order = ring[np.argsort(xy[ring, 0])]
        xs = xy[order, 0]
        for x, y in contour:
            near = order[xs.searchsorted(x - tol):xs.searchsorted(x + tol, side="right")]
            required[near[np.abs(xy[near, 1] - y) <= tol]] = True
    locked = np.zeros(len(xy), dtype=bool)
    if frozen:
        points = {tuple(p) for chain in frozen for p in chain}
        for ring in rings:
            locked[ring] = [tuple(p) in points for p in xy[ring]]
    lines = np.asarray(patterns).reshape(-1, 2, 2)
    for axis in (0, 1):
        order = np.argsort(xy[:, axis])
        levels = xy[order, axis]
        for a, b in lines[np.abs(lines[:, 0, axis] - lines[:, 1, axis]) <= tol]:
            low, high = sorted((a[axis], b[axis]))
            nodes = order[levels.searchsorted(low - tol):levels.searchsorted(high + tol, side="right")]
            lo, hi = sorted((a[1-axis], b[1-axis]))
            values = xy[nodes, 1-axis]
            locked[nodes[(lo - tol <= values) & (values <= hi + tol)]] = True
    return required, locked


def _windows(xy, nodes, twin):
    """Only inspect two or three contiguous boundary edges incident to a slanted rail."""
    boundary = np.flatnonzero(twin < 0)
    starts, ends = nodes[boundary], nodes[_step(boundary, 1)]
    outgoing = np.full(len(xy), -1, dtype=np.intp)
    incoming = outgoing.copy()
    outgoing[starts], incoming[ends] = boundary, boundary
    inward = xy[nodes[_step(boundary, -1)]] - xy[starts]
    seeds = boundary[np.all(inward != 0, axis=1)]
    windows = set()
    for half in seeds:
        left = incoming[nodes[half]]
        right = outgoing[nodes[_step(half, 1)]]
        if left < 0:
            continue
        windows.add((left, half))
        if right >= 0:
            windows.add((left, half, right))
        previous = incoming[nodes[left]]
        if previous >= 0:
            windows.add((previous, left, half))
    return sorted(windows)


def _corridor(window, xy, nodes, twin, degree, stop_node):
    """Walk opposite edges in lockstep. Move only rails with a complete regular cell fan."""
    edge = np.asarray(window)
    first = np.r_[nodes[edge], nodes[_step(edge[-1], 1)]]
    extent = np.ptp(xy[first], axis=0)
    axis = int(np.argmax(extent))
    if extent[1-axis] != 0 or np.any(degree[first[1:-1]] != 2):
        return
    rows, strips = [first], []
    direction = 0
    while True:
        left, right = nodes[_step(edge, -1)], nodes[_step(edge, 2)]
        if not np.array_equal(right[:-1], left[1:]):
            return
        row = np.r_[left, right[-1]]
        advance = xy[row, 1-axis] - xy[rows[-1], 1-axis]
        if not direction:
            direction = np.sign(advance[0])
        if np.any(advance * direction <= 0):
            return
        rows.append(row)
        strips.append(edge // 4)
        edge = twin[_step(edge, 2)]
        if np.any(edge < 0) or np.any(stop_node[row[1:-1]]):
            return axis, np.asarray(rows), np.asarray(strips)
        if np.any(degree[row[1:-1]] != 4):
            return


def _metrics(coords, edges):
    directions = np.abs(coords[edges[:, 1]] - coords[edges[:, 0]])
    lengths = np.hypot(directions[:, 0], directions[:, 1])
    angles = np.arctan2(directions.min(axis=1), directions.max(axis=1))
    return float(angles.max()), math.sqrt(np.average(angles ** 2, weights=lengths))


def _straighter(trial, baseline):
    for a, b in zip(trial, baseline):
        if not math.isclose(a, b, rel_tol=_EPS, abs_tol=_EPS):
            return a < b
    return False


def _options(top, bottom):
    """Keep or project each rail, including a transfer of one mandatory landing to its neighbour."""
    yield top  # Straighten a bent rail between its existing endpoints.
    yield bottom
    if len(top) == 2:
        yield (top[0], bottom[1])
        yield (bottom[0], top[1])
        yield (top[1], bottom[1])
        yield (bottom[0], top[0])


def _best_move(axis, rows, strips, xy, cells, twin, required, locked, size, tol):
    rails = rows[:, 1:-1]
    top, bottom = xy[rails[[0, -1]], axis]
    fixed = top[required[rails[0]]]
    normal = xy[rails, 1-axis]
    fraction = (normal[:-1] - normal[-1]) / (normal[0] - normal[-1])
    moving = rails[:-1]
    affected = strips.ravel()
    # Score the same physical neighbourhood on each trial, including adjacent cells.
    neighbours = twin.reshape(-1, 4)[affected].ravel()
    footprint = np.union1d(affected, neighbours[neighbours >= 0] // 4)
    local_ids, inverse = np.unique(cells[footprint], return_inverse=True)
    local_cells = inverse.reshape(-1, 4)
    coords = xy[local_ids].copy()
    actual = coords[local_cells]
    original_aspect = quad_shape(actual)[0]
    edges, _, _ = indexed_edges(local_cells)
    initial = best = _metrics(coords, edges)
    local_moving = np.searchsorted(local_ids, moving)
    stations = xy[moving, axis]
    best_stations = None
    for landing in _options(top, bottom):
        if not np.all(np.isin(fixed, landing)):
            continue
        coords_at = bottom + fraction * (np.asarray(landing) - bottom)
        coords_at[0] = landing
        if np.array_equal(coords_at, stations) or np.any((coords_at != stations) & locked[moving]):
            continue
        coords[local_moving, axis] = coords_at
        trial = coords[local_cells]
        aspect, jac, short = quad_shape(trial, min_edge=tol, with_edge_length=True)
        changed = np.any(trial != actual, axis=(1, 2))
        if (np.any(~(jac > 0)) or aspect[changed].max() > original_aspect[changed].max() * (1 + _EPS)
                or not _fits_size(float(np.max(aspect * short)), size)):
            continue
        score = _metrics(coords, edges)
        if _straighter(score, best):
            best, best_stations = score, coords_at
    if best_stations is not None:
        gain = tuple(a - b for a, b in zip(initial, best))
        return gain, footprint, moving, axis, best_stations


def align_remaining_grid(grid, contours, patterns, size, tol, *, frozen=()):
    """Compare disjoint rail reallocations, keeping the supplied grid as the retry candidate."""
    cells = grid.mesh.elements
    xy = grid.mesh.nodes[:, :2]
    if not len(cells) or np.any(cells[:, 2] == cells[:, 3]):
        return grid
    # Axis-aligned grids cannot improve. Avoid building topology for that common case.
    if not any(np.any(np.all(xy[cells[:, k]] != xy[cells[:, (k + 1) % 4]], axis=1)) for k in range(4)):
        return grid
    nodes = cells.ravel()
    twin = _twins(cells, len(xy))
    windows = _windows(xy, nodes, twin)
    if not windows:
        return grid
    rings = (grid.outer_outline, *grid.hole_outlines)
    required, locked = _constraints(xy, rings, contours, patterns, frozen, tol)
    degree = np.bincount(nodes, minlength=len(xy))
    stop_node = locked.copy()
    stop_node[nodes[twin < 0]] = True
    candidates = []
    for window in windows:
        corridor = _corridor(window, xy, nodes, twin, degree, stop_node)
        if corridor is not None:
            move = _best_move(*corridor, xy, cells, twin, required, locked, size, tol)
            if move is not None:
                candidates.append(move)
    if not candidates:
        return grid
    used = np.zeros(len(cells), dtype=bool)
    adjusted = xy.copy()
    count = 0
    for _, footprint, moving, axis, stations in sorted(candidates, key=lambda m: m[0], reverse=True):
        if not np.any(used[footprint]):
            used[footprint] = True
            adjusted[moving, axis] = stations
            count += 1
    mesh = Mesh2D(adjusted, cells)
    diagnostics = dict(grid.diagnostics, aligned_corridors=count)
    if "quality" in diagnostics:
        aspect, jac, short = quad_shape(mesh.nodes[cells, :2], with_edge_length=True)
        diagnostics["quality"] = dict(diagnostics["quality"], minimum_edge_length=float(short.min()),
                                      maximum_edge_length=float(np.max(short * aspect)),
                                      minimum_scaled_jacobian=float(jac.min()),
                                      maximum_aspect_ratio=float(aspect.max()))
    return replace(grid, mesh=mesh, diagnostics=diagnostics)
