"""Directed boundaries of unmeshed faces, including faces open onto the wall."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..editor import EditorMesh2D
from ..generators._canonical import canonical_geometry
from ..model import Mesh2D
from ._contact import logical_loop
from .layer._geometry import area, point_location
from .layer._types import QuadLayerError


def pairs(points):
    return zip(points, (*points[1:], points[0]))


def key(a, b):
    return (a, b) if a < b else (b, a)


@dataclass
class Loop:
    xy: np.ndarray
    ids: list
    # Each directed edge has an original material owner, or None for a wall.
    owners: list

    @property
    def closed_front(self):
        return all(i is not None for i in self.owners)


@dataclass
class Face:
    outer: Loop
    holes: list

    @property
    def loops(self):
        return [self.outer, *self.holes]


def cycles(edges):
    """Trace oriented edges. A single-point weld cannot represent a free front."""
    following = {}
    for a, b in edges:
        if a in following:
            raise QuadLayerError("free fronts meet at a nonmanifold point",
                                 code="topology_change", point=a)
        following[a] = b
    while following:
        start = next(iter(following))
        p, loop = start, []
        while p in following:
            loop.append(p)
            p = following.pop(p)
        if p != start:
            raise QuadLayerError("free-space boundary is open", code="invalid_section_boundary", point=p)
        yield loop


def group_loops(loops):
    faces, holes = [], []
    for loop in loops:
        if area(loop.xy - loop.xy[0]) > 0:
            faces.append(Face(loop, []))
        else:
            holes.append(loop)
    bounds = [(f.outer.xy.min(0), f.outer.xy.max(0)) for f in faces]
    for hole in holes:
        p = hole.xy[0]
        containers = [face for face, (lo, hi) in zip(faces, bounds)
                      if np.all(lo <= p) and np.all(p <= hi) and point_location(p, face.outer.xy, 0.) == 1]
        if not containers:
            raise QuadLayerError("a free-space hole has no exterior", code="topology_change", point=p.tolist())
        min(containers, key=lambda f: abs(area(f.outer.xy - p))).holes.append(hole)
    return faces


def free_faces(mesh, outer, labels, patterns, policy, oblique=()):
    """Cancel only material edges coincident with the physical perimeter."""
    outlines = EditorMesh2D.outlines(mesh)
    loops = [mesh.nodes[o, :2] for o in outlines]
    regular = [i for i, ids in enumerate(outlines) if not oblique or frozenset(ids) not in oblique]
    wall, canonical, _ = canonical_geometry(outer, [loops[i] for i in regular],
                                            patterns, policy, fixed_constraints=True)
    for i, loop in zip(regular, canonical):
        loops[i] = loop
    if area(wall - wall[0]) < 0:
        wall = wall[::-1]
    unknown = object()
    nodes, edges = {}, {}
    for ids, xy in zip(outlines, loops):
        for i, p in zip(ids, xy):
            if nodes.setdefault(tuple(p), int(i)) != i:
                raise QuadLayerError("distinct exposed nodes coincide",
                                     code="topology_change", point=p.tolist())
        for (a, b), (i, j) in zip(pairs(list(map(tuple, xy))), pairs(list(map(int, ids)))):
            edges[a, b] = labels.get(key(i, j), unknown)
    points = np.array(list(nodes))
    for a, b in pairs(list(map(tuple, wall))):
        axis = int(a[0] == b[0])
        fixed = 1 - axis
        lo, hi = sorted((a[axis], b[axis]))
        on = points[(points[:, fixed] == a[fixed]) & (points[:, axis] > lo) & (points[:, axis] < hi)]
        pts = [a, *sorted(map(tuple, on), key=lambda p: p[axis], reverse=b[axis] < a[axis]), b]
        for p, q in zip(pts, pts[1:]):
            if (q, p) in edges:
                del edges[q, p]
            else:
                edges[p, q] = None
    for edge, owner in edges.items():
        if owner is unknown:
            raise QuadLayerError("an exposed material edge lost its owner", code="invalid_section_boundary", edge=edge)
    return group_loops([Loop(np.asarray(loop), [nodes.get(p) for p in loop], [edges[e] for e in pairs(loop)])
                        for loop in cycles(edges)])


def grid_faces(axes, mask):
    """Free-left perimeter of an orthogonal cell selection; interior grid cuts disappear."""
    x, y = axes
    padded = np.pad(mask, 1)
    edges = []
    for other, start, end in (
        (padded[1:-1, :-2], (0, 0), (1, 0)), (padded[2:, 1:-1], (1, 0), (1, 1)),
        (padded[1:-1, 2:], (1, 1), (0, 1)), (padded[:-2, 1:-1], (0, 1), (0, 0)),
    ):
        i, j = np.nonzero(mask & ~other)
        edges.extend(zip(zip(x[i+start[0]], y[j+start[1]]), zip(x[i+end[0]], y[j+end[1]])))
    return group_loops([Loop(logical_loop(np.asarray(loop)), [], []) for loop in cycles(edges)])


def anchored_loop(points, anchors):
    """Insert ordered frozen vertices on each boundary segment before sampling."""
    result = []
    for a, b in pairs(list(points)):
        axis = int(a[0] == b[0])
        lo, hi = sorted((a[axis], b[axis]))
        on = anchors[(anchors[:, 1-axis] == a[1-axis]) & (anchors[:, axis] > lo) & (anchors[:, axis] < hi)]
        result.append(a)
        if len(on):
            mid = on[np.argsort(on[:, axis])]
            result.extend(mid if a[axis] < b[axis] else mid[::-1])
    return np.asarray(result)


def attach(mesh, patch_mesh, anchors, *, elements=None):
    """Weld explicitly named patch vertices, retaining every preceding ID."""
    cells = patch_mesh.elements if elements is None else elements
    used = np.unique(cells)
    mapping = np.full(patch_mesh.node_count, -1, dtype=np.int64)
    added = []
    for i in used:
        p = patch_mesh.nodes[i]
        old = anchors.get(tuple(p[:2]))
        if old is None:
            mapping[i] = mesh.node_count + len(added)
            added.append(p)
        else:
            mapping[i] = old
    nodes = np.vstack((mesh.nodes, np.asarray(added).reshape(-1, 3)))
    return Mesh2D(nodes, np.vstack((mesh.elements, mapping[cells]))), mapping
