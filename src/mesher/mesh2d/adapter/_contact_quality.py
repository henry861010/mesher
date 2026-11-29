"""Improve the interior of a new constrained contact patch before assembly."""

import numpy as np

from ._quality import SHAPE_EPS, quad_shape
from .layer._old_mesh import counted_edge_keys


def _corner_ratio(cells):
    # For a convex bilinear quad, this orders shapes exactly as the Gauss
    # determinant ratio does. Normalize locally before taking cross products.
    sides = np.roll(cells, -1, axis=-2) - cells
    sides /= np.abs(sides).max(axis=(-2, -1), keepdims=True)
    following = np.roll(sides, -1, axis=-2)
    turns = sides[..., 0] * following[..., 1] - sides[..., 1] * following[..., 0]
    return turns.min(axis=-1) / turns.max(axis=-1)


def relax_interior(mesh, guides, tol):
    """Improve low determinant ratios with all perimeter and guide vertices fixed."""
    cells, xy = mesh.elements, mesh.nodes[:, :2]
    quality = _corner_ratio(xy[cells])
    poor = np.flatnonzero(quality < .25)
    if not len(poor):
        return
    edges, counts = counted_edge_keys(cells)
    candidates = np.setdiff1d(cells[poor], edges[counts == 1])
    for a, b in guides:
        axis = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
        points = xy[candidates]
        on = ((abs(points[:, 1-axis] - a[1-axis]) <= tol)
              & (points[:, axis] >= min(a[axis], b[axis]) - tol)
              & (points[:, axis] <= max(a[axis], b[axis]) + tol))
        candidates = candidates[~on]
    if not len(candidates):
        return
    rings = {int(node): [] for node in candidates}
    for row, corner in np.argwhere(np.isin(cells, candidates)):
        rings[cells[row, corner]].append((row, corner))
    compass = np.asarray([(1, 0), (1, 1), (0, 1), (-1, 1),
                          (-1, 0), (-1, -1), (0, -1), (1, -1)])
    for fraction in (.25, .125, .0625):
        for node, ring in rings.items():
            rows, corners = np.asarray(ring).T
            if quality[rows].min() >= .25:
                continue
            points = xy[cells[rows]]
            aspect, jac = quad_shape(points)
            sides = points[np.arange(len(rows)), (corners + 1) % 4] - xy[node]
            radius = np.linalg.norm(sides, axis=1).min() * fraction
            targets = xy[node] + np.vstack((compass * radius, sides.mean(axis=0) * fraction))
            trials = np.repeat(points[None], len(targets), axis=0)
            trials[:, np.arange(len(rows)), corners] = targets[:, None]
            ratios = _corner_ratio(trials)
            ar, sj = quad_shape(trials.reshape(-1, 4, 2), min_edge=tol)
            valid = ((ar.reshape(ratios.shape).max(1) <= aspect.max() * (1 + SHAPE_EPS))
                     & (sj.reshape(ratios.shape).min(1) >= max(SHAPE_EPS, jac.min() - SHAPE_EPS)))
            scores = np.where(valid, ratios.min(1), -np.inf)
            best = np.argmax(scores)
            if scores[best] > quality[rows].min() + SHAPE_EPS:
                xy[node] = targets[best]
                quality[rows] = ratios[best]
