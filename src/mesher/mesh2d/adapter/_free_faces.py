"""Directed boundaries of unmeshed faces, including faces open onto the wall."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..editor import EditorMesh2D
from ..generators._canonical import canonical_geometry
from ..model import Mesh2D
from ._contact import logical_loop
from .layer._geometry import BoxIndex, area, point_location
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


def cycles(edges, point_turns=None):
    """Trace each material sector separately at a registered point contact."""
    following = {}
    branched = set()
    for a, b in edges:
        if a in following:
            if not point_turns or a not in point_turns:
                raise QuadLayerError("free fronts meet at a nonmanifold point",
                                     code="topology_change", point=a)
            branched.add(a)
        following[a] = b
    if branched:
        remaining = set(edges)
        while remaining:
            first = edge = next(iter(remaining))
            loop = []
            while edge in remaining:
                remaining.remove(edge)
                a, b = edge
                loop.append(a)
                c = point_turns[b][a] if b in branched else following[b]
                edge = b, c
            if edge != first:
                raise QuadLayerError("open point-contact sector", code="topology_change", point=edge[0])
            yield loop
        return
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


def free_faces(mesh, outer, labels, patterns, policy, oblique=(), point_contacts=(), *, outlines=None):
    if outlines is None:
        outlines = EditorMesh2D.outlines(mesh)
    loops = [mesh.nodes[o, :2] for o in outlines]
    return faces_from_outlines(outlines, loops, outer, labels, patterns, policy, oblique, point_contacts)


def faces_from_outlines(outlines, loops, outer, labels, patterns, policy, oblique, point_contacts):
    """Cancel only material edges coincident with the physical perimeter."""
    regular = [i for i, ids in enumerate(outlines) if not oblique or frozenset(ids) not in oblique]
    wall, canonical, _ = canonical_geometry(outer, [loops[i] for i in regular],
                                            patterns, policy, fixed_constraints=True)
    for i, loop in zip(regular, canonical):
        loops[i] = loop
    if area(wall - wall[0]) < 0:
        wall = wall[::-1]
    unknown = object()
    nodes, edges, turns = {}, {}, defaultdict(dict)
    junctions = set(point_contacts.values()) if point_contacts else set()
    for ids, xy in zip(outlines, loops):
        for i, p in zip(ids, xy):
            if nodes.setdefault(tuple(p), int(i)) != i:
                raise QuadLayerError("distinct exposed nodes coincide",
                                     code="topology_change", point=p.tolist())
        for (a, b), (i, j) in zip(pairs(list(map(tuple, xy))), pairs(list(map(int, ids)))):
            edges[a, b] = labels.get(key(i, j), unknown)
        if point_contacts:
            for index, p in enumerate(map(tuple, xy)):
                if ids[index] in junctions:
                    turns[p][tuple(xy[index-1])] = tuple(xy[(index+1) % len(xy)])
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
                        for loop in cycles(edges, turns)])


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


def subtract_footprints(boundaries, footprints, contacts):
    """Trace the remaining directed edges before any swept area is meshed.

    The input traces are already oriented with remaining space on the left.
    A long wall edge can coincide with several shorter footprint edges. Split
    at their common stations so only the covered intervals cancel.
    """
    supports = defaultdict(list)
    for loop in (*boundaries, *footprints):
        for (a, b), owner in zip(pairs(list(map(tuple, loop.xy))), loop.owners):
            axis = int(a[0] == b[0])
            supports[axis, a[1-axis]].append((a[axis], b[axis], owner))
    edges = {}
    for (axis, support), spans in supports.items():
        stations = sorted({s for a, b, _ in spans for s in (a, b)})
        indices = {s: i for i, s in enumerate(stations)}
        points = [(support, s) if axis else (s, support) for s in stations]
        for a, b, owner in spans:
            start, end = indices[a], indices[b]
            step = 1 if end > start else -1
            for i in range(start, end, step):
                p, q = points[i], points[i+step]
                if (q, p) in edges:
                    del edges[q, p]
                elif (p, q) in edges:
                    raise QuadLayerError("planned transition regions overlap", code="topology_change")
                else:
                    edges[p, q] = owner
    loops = []
    for ring in cycles(edges):
        points, owners = [], []
        for a, b in pairs(ring):
            section = _edge_stations(a, b, contacts)
            points.extend(section)
            owners.extend([edges[a, b]] * len(section))
        loops.append(Loop(np.asarray(points), [], owners))
    return loops


def anchored_loop(points, anchors):
    """Insert ordered frozen vertices on each boundary segment before sampling."""
    return np.asarray([p for a, b in pairs(list(points)) for p in _edge_stations(a, b, anchors)])


def _edge_stations(a, b, anchors):
    axis = int(a[0] == b[0])
    lo, hi = sorted((a[axis], b[axis]))
    on = anchors[(anchors[:, 1-axis] == a[1-axis]) & (anchors[:, axis] > lo) & (anchors[:, axis] < hi)]
    mid = on[np.argsort(on[:, axis])]
    return [a, *(mid if a[axis] < b[axis] else mid[::-1])]


@dataclass
class PatchAttachment:
    """Local mapping and appends, before allocating the combined mesh."""
    source: Mesh2D
    mapping: np.ndarray
    new_nodes: np.ndarray
    new_cells: np.ndarray

    def xy(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        original = ids < self.source.node_count
        result = np.empty((*ids.shape, 2), dtype=float)
        result[original] = self.source.nodes[ids[original], :2]
        result[~original] = self.new_nodes[ids[~original] - self.source.node_count, :2]
        return result

    def commit(self):
        return Mesh2D(np.vstack((self.source.nodes, self.new_nodes)),
                      np.vstack((self.source.elements, self.new_cells)))


def plan_attachment(mesh, patch_mesh, anchors, *, elements=None, rounding_scale=None):
    cells = patch_mesh.elements if elements is None else elements
    used = np.unique(cells)
    mapping = np.full(patch_mesh.node_count, -1, dtype=np.int64)
    added = []
    # A privately constructed adjacent face may restore coordinates from a
    # different local origin. Match only explicit anchors within roundoff.
    near = {}
    if rounding_scale is not None and anchors:
        points = np.asarray(list(anchors))
        index = BoxIndex(points, points)
        for i in used:
            p = patch_mesh.nodes[i, :2]
            if tuple(p) not in anchors:
                padding = 4 * np.spacing(np.maximum(abs(p), rounding_scale))
                candidates = index.query(p-padding, p+padding)
                if len(candidates) == 1:
                    near[i] = anchors[tuple(points[candidates[0]])]
    for i in used:
        p = patch_mesh.nodes[i]
        old = anchors.get(tuple(p[:2]), near.get(i))
        if old is None:
            mapping[i] = mesh.node_count + len(added)
            added.append(p)
        else:
            mapping[i] = old
    return PatchAttachment(mesh, mapping, np.asarray(added).reshape(-1, 3), mapping[cells])


def attach(mesh, patch_mesh, anchors, *, elements=None, rounding_scale=None):
    """Weld explicitly named patch vertices, retaining every preceding ID."""
    patch = plan_attachment(mesh, patch_mesh, anchors, elements=elements, rounding_scale=rounding_scale)
    return patch.commit(), patch.mapping
