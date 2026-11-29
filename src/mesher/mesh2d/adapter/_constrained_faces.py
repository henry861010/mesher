"""Quadrangulate simply connected partition faces without changing their perimeter."""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from .layer._geometry import cross
from .layer._limits import ElementLimitExceeded, check_element_limit
from .layer._types import QuadLayerError


def _failure(message):
    raise QuadLayerError(message, code="unmeshable_section_layout", stage="constrained_faces")


def _ear_triangles(ids, points):
    """Ear clipping retains every collinear perimeter vertex as an exact node."""
    polygon = list(ids)
    result = []
    while len(polygon) > 3:
        xy = np.asarray([points[i] for i in polygon])
        prev, nxt = np.roll(xy, 1, axis=0), np.roll(xy, -1, axis=0)
        turns = cross(xy - prev, nxt - xy)
        spacing = max(np.abs(np.spacing(xy)).max(), np.finfo(float).eps * np.ptp(xy, axis=0).max())
        lengths = np.linalg.norm(xy - prev, axis=1)
        candidates = np.flatnonzero(turns > 8 * spacing * np.maximum(lengths, np.roll(lengths, -1)))
        qualities = turns[candidates] / (np.sum((xy - prev)**2 + (nxt - xy)**2, axis=1)[candidates])
        for k in candidates[np.argsort(-qualities, kind="stable")]:
            a, b, c = prev[k], xy[k], nxt[k]
            others = np.ones(len(xy), dtype=bool)
            others[[(k - 1) % len(xy), k, (k + 1) % len(xy)]] = False
            p = xy[others]
            if np.any((cross(b - a, p - a) >= -8 * spacing * np.linalg.norm(b - a))
                      & (cross(c - b, p - b) >= -8 * spacing * np.linalg.norm(c - b))
                      & (cross(a - c, p - c) >= -8 * spacing * np.linalg.norm(a - c))):
                continue
            result.append((polygon[k - 1], polygon[k], polygon[(k + 1) % len(polygon)]))
            polygon.pop(int(k))
            break
        else:
            _failure("a constrained face cannot be triangulated without splitting its perimeter")
    result.append(tuple(polygon))
    return result


def _key(a, b):
    return (a, b) if a < b else (b, a)


def _quad_triangle(ids, split, points, node):
    """Split a triangle with an odd number of bisected sides into convex quads."""
    polygon = []
    for i, a in enumerate(ids):
        b = ids[(i + 1) % 3]
        polygon.append(a)
        middle = split.get(_key(a, b))
        if middle is not None:
            polygon.append(middle)
    xyz = np.asarray([points[i] for i in ids])
    center = xyz[0] + (xyz - xyz[0]).mean(axis=0)
    if len(polygon) == 6:
        c = node(center)
        return [[polygon[2 * j], polygon[2 * j + 1], c, polygon[2 * j - 1]] for j in range(3)]
    if len(polygon) != 4:
        _failure("could not resolve the constrained face parity")
    # The split vertex is on a straight side.  Move its *interior copy* toward
    # that side to make the inner quad strictly convex while keeping the four
    # supplied boundary edges exact.
    inner = [node(center + (.68 if v not in ids else .45) * (points[v] - center))
             for v in polygon]
    return [[polygon[i], polygon[(i + 1) % 4], inner[(i + 1) % 4], inner[i]]
            for i in range(4)] + [inner]


def _strip_faces(sides, points, node, remaining):
    """Split a long rectangle at paired existing nodes before building units."""
    minimum = min(len(sides[0]), len(sides[2]))
    other = min(len(sides[1]), len(sides[3]))
    if other > minimum:
        sides = sides[1:] + sides[:1]
    bottom, right, top, left = sides
    top, left = top[::-1], left[::-1]
    nb, nt = len(bottom) - 1, len(top) - 1
    strips = min(nb, nt)
    if strips < 2:
        return
    # The connectors cannot cross: both source sequences are traversed
    # monotonically. Giving each cut the parity of its adjoining subface
    # preserves the supplied segment counts at the two ends of the strip.
    pitch = max(np.linalg.norm(points[bottom[-1]] - points[bottom[0]]) / strips,
                np.linalg.norm(points[top[-1]] - points[top[0]]) / strips)
    i = j = 0
    for k in range(1, strips + 1):
        ni, nj = round(k * nb / strips), round(k * nt / strips)
        if k == strips:
            end = right
        else:
            a, b = points[bottom[ni]], points[top[nj]]
            desired = max(1., np.linalg.norm(b - a) / pitch)
            parity = (ni - i + nj - j + len(left) - 1) % 2
            lower = max(2 - parity, int(desired))
            lower -= (lower - parity) % 2
            count = min((lower, lower + 2), key=lambda n: abs(n - desired))
            check_element_limit(count // 2, remaining, stage="constrained_strip",
                                count_kind="lower_bound")
            end = [bottom[ni], *[node(a + (b - a) * (t / count)) for t in range(1, count)], top[nj]]
        yield bottom[i:ni] + end[:-1] + top[j:nj + 1][::-1][:-1] + left[::-1][:-1]
        i, j, left = ni, nj, end


def quadrangulate_face(ids, points, node, tol, remaining, cache, *, split_strips=True, prefer_strips=False):
    """Return CCW Quad4s for one even, explicitly sampled face.

    In the general case ears describe a polygon partition for placing Steiner
    points. Only Quad4s become elements, including in temporary Mesh2D objects.
    """
    xy = np.asarray([points[i] for i in ids])
    if len(ids) % 2:
        _failure("a constrained face has odd boundary parity")
    edges = np.roll(xy, -1, axis=0) - xy
    turns = cross(np.roll(edges, 1, axis=0), edges)
    resolution = max(np.abs(np.spacing(xy)).max(), np.finfo(float).eps * np.ptp(xy, axis=0).max())
    lengths = np.linalg.norm(edges, axis=1)
    corners = np.flatnonzero(abs(turns) > 8 * resolution * np.maximum(lengths, np.roll(lengths, 1)))
    if len(corners) == 4 and np.all(turns[corners] > 0):
        sides = []
        for a, b in zip(corners, np.roll(corners, -1)):
            sides.append([ids[i % len(ids)] for i in range(a, b + (len(ids) if b <= a else 0) + 1)])
        bottom, right, top, left = sides
        if len(bottom) == len(top) and len(left) == len(right):
            check_element_limit((len(bottom) - 1) * (len(left) - 1), remaining,
                                stage="constrained_structured_face")
            # Interpolate each row between the matching side samples. This also
            # accounts for unequal tangential spacing on opposite edges.
            grid = [bottom]
            top = top[::-1]
            left = left[::-1]
            for j in range(1, len(left) - 1):
                t = j / (len(left) - 1)
                row = [left[j]]
                for i in range(1, len(bottom) - 1):
                    s = i / (len(bottom) - 1)
                    a, b, c, d = (points[k] for k in (bottom[0], bottom[-1], top[-1], top[0]))
                    # Evaluate deviations from the straight sides in the
                    # local frame so a large world origin cannot amplify them.
                    lower = points[bottom[i]]
                    upper = points[top[i]]
                    left_delta = points[left[j]] - a - t * (d - a)
                    right_delta = points[right[j]] - b - t * (c - b)
                    row.append(node(lower + t * (upper - lower) +
                                    (1 - s) * left_delta + s * right_delta))
                grid.append([*row, right[j]])
            grid.append(top)
            return [[u[i], u[i + 1], v[i + 1], v[i]]
                    for u, v in zip(grid, grid[1:]) for i in range(len(u) - 1)]
        if split_strips and (prefer_strips or len(ids) > 24) and max(min(len(sides[i]), len(sides[i + 2]))
                                                  for i in (0, 1)) > 2:
            quads = []
            for subface in _strip_faces(sides, points, node, remaining):
                available = None if remaining is None else remaining - len(quads)
                try:
                    quads.extend(quadrangulate_face(subface, points, node, tol, available, cache,
                                                   split_strips=False))
                except ElementLimitExceeded as error:
                    error.context["required_elements"] += len(quads)
                    error.context["limit"] = remaining
                    raise
            return quads
        from .layer._construction.patch import _four_sided_units
        chains = tuple(np.asarray([[*points[k], 0.] for k in side]) for side in sides)
        if len(ids) <= 32:
            try:
                units = _four_sided_units(chains, tol, remaining, _cache=cache)
            except ValueError:
                pass
            else:
                result = []
                for unit in units:
                    mapped = [node(p[:2]) for p in unit.nodes]
                    result.extend([[mapped[k] for k in q] for q in unit.quads])
                return result
    triangles = _ear_triangles(ids, points)
    owners = defaultdict(list)
    for i, tri in enumerate(triangles):
        for a, b in zip(tri, (*tri[1:], tri[0])):
            owners[_key(a, b)].append(i)
    neighbours = defaultdict(list)
    split = {}
    odd = [True] * len(triangles)
    # A face triangulation has a tree as its triangle dual. Choose interior
    # edge midpoints by leaf elimination, keeping every perimeter edge intact.
    for edge, pair in owners.items():
        if len(pair) == 2:
            a, b = pair
            neighbours[a].append((b, edge))
            neighbours[b].append((a, edge))
    order = [0]
    parent = {0: None}
    for i in order:
        for j, edge in neighbours[i]:
            if j not in parent:
                order.append(j)
                parent[j] = (i, edge)
    for i in reversed(order[1:]):
        j, edge = parent[i]
        if odd[i]:
            a, b = edge
            split[edge] = node(points[a] + .5 * (points[b] - points[a]))
            odd[j] = not odd[j]
    if odd[0]:
        _failure("a constrained face cannot retain all its fixed boundary edges")
    required = sum(3 if all(_key(a, b) in split for a, b in zip(t, (*t[1:], t[0]))) else 5
                   for t in triangles)
    check_element_limit(required, remaining, stage="constrained_general_face")
    return [q for tri in triangles for q in _quad_triangle(tri, split, points, node)]
