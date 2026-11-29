"""Tangential movement of sampled front nodes during one full mesh transaction."""
from __future__ import annotations

from contextlib import contextmanager
from operator import index

import numpy as np

from ._quality import MAX_JOIN_ASPECT, SHAPE_EPS, exceeds_join_aspect, quad_shape
from .layer._geometry import cross, on_segment
from .layer._pattern_index import PatternIndex
from .layer._types import QuadLayerError


def fixed_ids(values, count):
    if values is None:
        return set()
    result = set()
    try:
        for value in values:
            if isinstance(value, (bool, np.bool_)):
                raise TypeError
            node = index(value)
            if not 0 <= node < count:
                raise ValueError(f"fixed_node_ids contains out-of-range node {node}")
            result.add(node)
    except TypeError as error:
        raise ValueError("fixed_node_ids must contain input node indices") from error
    return result


class JoinMovement:
    def __init__(self, locked, wall, patterns, tolerance):
        self.locked = set(locked)
        self.wall = PatternIndex(np.stack((wall, np.roll(wall, -1, axis=0)), axis=1))
        self.patterns = patterns
        self.tol = tolerance.absolute
        self.allowance = {}
        self.spent = {}
        self.positions = {}
        self.supports = {}
        self.mesh = None
        self._incidence = None
        self._quality_bounds = {}

    def bind(self, mesh):
        if self.mesh is not mesh:
            self.mesh = mesh
            self._incidence = None
            self._quality_bounds.clear()

    def _constrained(self, p, axis):
        if any(on_segment(p, *self.wall.lines[i], self.tol)
               for i in self.wall.query(p, p, self.tol)):
            return True
        for i in self.patterns.query(p, p, self.tol):
            line = self.patterns.lines[i]
            if (np.any(np.linalg.norm(line - p, axis=1) <= self.tol)
                    or (self.patterns.axes[i] != axis and on_segment(p, *line, self.tol))):
                return True
        return False

    def interval(self, run, i):
        """Closed feasible interval in the straight run's tangent coordinate."""
        node, axis = int(run.nodes[i]), run.axis
        value = float(run.points[i, axis])
        if i == 0 or i == len(run.nodes) - 1 or node in self.locked:
            return value, value
        p = self.mesh.nodes[node, :2]
        a, b = self.mesh.nodes[[run.nodes[i-1], run.nodes[i+1]], :2]
        before, after = p - a, b - p
        lengths = np.linalg.norm([before, after], axis=1)
        if (min(lengths) == 0 or before[axis] * after[axis] <= 0
                or abs(cross(before / lengths[0], after / lengths[1])) > SHAPE_EPS
                or self._constrained(p, axis)):
            return value, value
        # Keep a near-axis straight source on its original physical support.
        tangent = (b - a) / (b[axis] - a[axis])
        budget = self.allowance.setdefault(node, 0.1 * min(lengths))
        self.supports[node] = axis, tangent
        remaining = max(0., budget - self.spent.get(node, 0.)) / np.linalg.norm(tangent)
        value = float(p[axis])
        lo, hi = value - remaining, value + remaining
        # Respect the path budget even when a translated coordinate rounds outward.
        if value - lo > remaining + SHAPE_EPS * budget:
            lo = np.nextafter(lo, value)
        if hi - value > remaining + SHAPE_EPS * budget:
            hi = np.nextafter(hi, value)
        return float(lo), float(hi)

    def _adjacent(self, ids):
        if self._incidence is None:
            flat = self.mesh.elements.ravel()
            order = np.argsort(flat, kind="stable")
            self._incidence = flat[order], order
        nodes, order = self._incidence
        return np.unique(np.concatenate([order[np.searchsorted(nodes, node):
                                               np.searchsorted(nodes, node, side="right")] // 4
                                         for node in ids]))

    def quality_interval(self, run, i):
        """Intersect travel with the one-node convexity and edge-ratio constraints.

        For motion along one line, squared edge lengths are quadratics in
        displacement and oriented turns are linear. Intersect their valid
        intervals containing the current position without trial meshing.
        """
        lo, hi = self.interval(run, i)
        if lo == hi:
            return lo, hi
        node, axis = int(run.nodes[i]), run.axis
        if node in self._quality_bounds:
            return self._quality_bounds[node]
        pos = self.mesh.nodes[node, axis]
        travel = max(pos-lo, hi-pos)
        cells = self.mesh.elements[self._adjacent([node])]
        xy = self.mesh.nodes[cells, :2]
        delta = np.roll(xy, -1, axis=1) - xy
        span = np.abs(delta).max(axis=(1, 2))
        v = delta / span[:, None, None]
        weights = ((np.roll(cells, -1, axis=1) == node).astype(float)
                   - (cells == node)) * (travel / span[:, None])
        w = weights[:, :, None] * self.supports[node][1]
        length2 = np.sum(v*v, axis=2)
        rate = 2 * np.sum(v*w, axis=2)
        accel = np.sum(w*w, axis=2)
        limit2 = np.maximum(MAX_JOIN_ASPECT**2, length2.max(axis=1) / length2.min(axis=1))
        # For every pair of edges enforce limit² * length_j² - length_i² >= 0.
        def differences(values):
            return (limit2[:, None, None]*values[:, None, :] - values[:, :, None]).ravel()
        next_v, next_w = np.roll(v, -1, axis=1), np.roll(w, -1, axis=1)
        turn = cross(v, next_v)
        turn_rate = cross(w, next_v) + cross(v, next_w)
        a = np.r_[differences(accel), accel.ravel(), np.zeros(turn.size)]
        b = np.r_[differences(rate), rate.ravel(), turn_rate.ravel()]
        c = np.maximum(0., np.r_[differences(length2),
                                 (length2 - (self.tol/span[:, None])**2).ravel(),
                                 (turn - SHAPE_EPS).ravel()])
        def reach(b):
            # First root with negative derivative is where a constraint stops holding.
            discriminant = b*b - 4*a*c
            denominator = np.sqrt(np.maximum(0., discriminant)) - b
            use = (discriminant > 0) & (denominator > 0)
            boundary = np.min(2*c[use]/denominator[use], initial=1.)
            at_limit = (c == 0) & (a < 0) & (b >= 0)
            return max(0., min(boundary, np.min(-b[at_limit]/a[at_limit], initial=1.)))
        result = max(lo, pos - travel*reach(-b)), min(hi, pos + travel*reach(b))
        self._quality_bounds[node] = result
        return result

    def target_xy(self, node, move):
        """Restore a planned tangent position onto its physical source support."""
        original = self.mesh.nodes[node, :2]
        if move is None:
            return original
        axis, tangent = self.supports[node]
        target = original + (move[axis] - original[axis]) * tangent
        target[axis] = move[axis]
        return target

    @contextmanager
    def trial(self, moves):
        """Stage only the affected coordinates on the private working mesh."""
        if not moves:
            yield {}
            return
        ids = list(moves)
        original = self.mesh.nodes[ids, :2].copy()
        target = original.copy()
        costs = {}
        for row, i in enumerate(ids):
            if i not in self.supports or i in self.locked:
                raise QuadLayerError("join would move a fixed node", code="fixed_boundary_conflict", node=i)
            axis, _ = self.supports[i]
            xy = np.asarray(moves[i])
            target[row] = self.target_xy(i, xy)
            costs[i] = float(np.linalg.norm(target[row]-original[row]))
            if (abs(xy[1-axis] - target[row, 1-axis]) > self.tol or not np.all(np.isfinite(xy))
                    or costs[i] + self.spent.get(i, 0.) > self.allowance[i] * (1 + SHAPE_EPS)):
                raise QuadLayerError("join exceeds the tangential movement budget",
                                     code="fixed_boundary_conflict", node=i)
        cells = self.mesh.elements[self._adjacent(ids)]
        old_ar, _ = quad_shape(self.mesh.nodes[cells, :2])
        try:
            self.mesh.nodes[ids, :2] = target
            ar, jac = quad_shape(self.mesh.nodes[cells, :2], min_edge=self.tol)
            if (not np.all(jac > 0) or not np.all(np.isfinite(ar))
                    or np.any(exceeds_join_aspect(ar) & (ar > old_ar * (1 + SHAPE_EPS)))):
                raise QuadLayerError("movement would invalidate adjacent Quad4 quality",
                                     code="join_quality", nodes=ids, max_aspect_ratio=float(ar.max()))
            yield costs
        finally:
            self.mesh.nodes[ids, :2] = original

    def commit(self, moves, costs):
        for node, xy in moves.items():
            self.spent[node] = self.spent.get(node, 0.) + float(costs[node])
            self.positions[node] = tuple(xy)
