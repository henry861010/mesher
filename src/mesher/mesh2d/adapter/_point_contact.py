"""Geometry of zero-area corner contacts and the following two free sectors."""
from itertools import product

import numpy as np

from ..generators._holed_geometry import OrthogonalDomain
from ._free_faces import anchored_loop, grid_faces, key, pairs
from .layer._types import QuadLayerError


def sector_boxes(rays, point):
    if len(rays) != 2:
        raise QuadLayerError('point contact lost its two incident fronts', code='unmeshable_contact', point=point)
    p = np.asarray(point)
    boxes = []
    for a, b in product(*rays):
        if np.dot(a-p, b-p) == 0:
            boxes.append((np.minimum(np.minimum(a, b), p), np.maximum(np.maximum(a, b), p)))
    if len(boxes) != 2:
        raise QuadLayerError('point contact requires opposite orthogonal corner sectors', code='unmeshable_contact', point=point)
    return boxes


def split_swept_sectors(growth, boxes):
    """Partition the real next-layer sweep. Corner cells cannot advance a second time."""
    axes = [np.unique(np.r_[axis, [p[k] for box in boxes for p in box]]) for k, axis in enumerate(growth.axes)]
    centers = [axis[:-1] + .5*np.diff(axis) for axis in axes]
    cells = [np.searchsorted(axis, ticks, side='right')-1 for axis, ticks in zip(growth.axes, centers)]
    mask = growth.assignments[np.ix_(*cells)] >= 0
    sectors = []
    for low, high in boxes:
        inside = ((centers[0][:, None] > low[0]) & (centers[0][:, None] < high[0]) &
                  (centers[1] > low[1]) & (centers[1] < high[1]))
        sectors.extend(grid_faces(axes, mask & inside))
        mask &= ~inside
    return sectors, component_faces(axes, mask)


def component_faces(axes, mask):
    # When a corner box ends exactly on the genuine next front, two pieces
    # of the rest of the band can touch only at its far corner.
    mask = mask.copy()
    pieces = []
    while mask.any():
        start = tuple(np.argwhere(mask)[0])
        component = np.zeros_like(mask)
        stack = [start]
        mask[start] = False
        while stack:
            i, j = stack.pop()
            component[i, j] = True
            for x, y in ((i+1, j), (i-1, j), (i, j+1), (i, j-1)):
                if 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1] and mask[x, y]:
                    mask[x, y] = False
                    stack.append((x, y))
        pieces.extend(grid_faces(axes, component))
    return pieces


def include_previous_sweeps(growth, earlier, owner, size):
    """A new join changes the void; retain the prior corner's actual advance only in that void."""
    sweeps = [item for item in [growth, *earlier] if item.assignments is not None]
    axes = [np.unique(np.concatenate([item.axes[k] for item in sweeps])) for k in (0, 1)]
    centers = [axis[:-1] + .5*np.diff(axis) for axis in axes]
    claimed = np.zeros(tuple(map(len, centers)), dtype=bool)
    for item in sweeps:
        indices = [np.searchsorted(axis, ticks, side='right') - 1 for axis, ticks in zip(item.axes, centers)]
        inside = [np.flatnonzero((ids >= 0) & (ids < len(axis)-1)) for ids, axis in zip(indices, item.axes)]
        x, y = (ids[use] for ids, use in zip(indices, inside))
        claimed[np.ix_(*inside)] |= item.assignments[np.ix_(x, y)] >= 0
    for i, (_, spans) in enumerate(growth.space.region.iter_sections_after(1, axes[0][:-1])):
        free = np.zeros(len(centers[1]), dtype=bool)
        for span in spans:
            free |= (centers[1] > span.start) & (centers[1] < span.end)
        claimed[i] &= free
    growth.axes = axes
    growth.assignments = np.where(claimed, owner, -1)
    growth.sizes = np.where(claimed, size, 0.)


def final_sectors(domain, boxes, points, policy):
    """Intersect only the adjacent corner boxes with the physical free space."""
    region = OrthogonalDomain(domain.outer_outline, domain.holes, policy, _point_contacts=set(points))
    edges = np.concatenate([np.stack((loop, np.roll(loop, -1, axis=0)), axis=1) for loop in region.loops])
    lower, upper = edges.min(axis=1), edges.max(axis=1)
    previous = []
    for low, high in boxes:
        nearby = edges[np.all(upper >= low, axis=1) & np.all(lower <= high, axis=1)]
        occupied = [(a, b) for a, b in previous if np.all(b > low) and np.all(a < high)]
        previous.append((low, high))
        cuts = [p[0] for box in occupied for p in box]
        x = np.unique(np.clip(np.r_[low[0], high[0], nearby[..., 0].ravel(), cuts], low[0], high[0]))
        sections, stations = [], {low[1], high[1]}
        stations.update(np.clip(p[1], low[1], high[1]) for box in occupied for p in box)
        for _, spans in region.iter_sections_after(1, x[:-1]):
            inside = [(max(low[1], span.start), min(high[1], span.end)) for span in spans
                      if span.start < high[1] and span.end > low[1]]
            stations.update(tick for span in inside for tick in span)
            sections.append(inside)
        y = np.asarray(sorted(stations))
        mask = np.zeros((len(x)-1, len(y)-1), dtype=bool)
        for i, spans in enumerate(sections):
            for a, b in spans:
                mask[i, np.searchsorted(y, a):np.searchsorted(y, b)] = True
        for a, b in occupied:
            mask[np.ix_((x[:-1] >= a[0]) & (x[1:] <= b[0]), (y[:-1] >= a[1]) & (y[1:] <= b[1]))] = False
        yield from component_faces((x, y), mask)


def frozen_region(face, source_loops):
    """Bring existing surface stations back onto the logical sweep boundaries."""
    ids, edges = {}, set()
    for loop in source_loops:
        for n, p in zip(loop.ids, loop.xy):
            if n is not None:
                ids[tuple(p)] = n
        for i, (a, b) in enumerate(pairs(list(map(tuple, loop.xy)))):
            if loop.ids[i] is not None and loop.ids[(i+1) % len(loop.ids)] is not None and loop.owners[i] is not None:
                edges.add(key(a, b))
    stations = np.asarray(list(ids)).reshape(-1, 2)
    contours = [anchored_loop(loop.xy, stations) for loop in face.loops]
    fixed = [np.array([a, b]) for contour in contours for a, b in pairs(list(map(tuple, contour))) if key(a,b) in edges]
    return contours, fixed, ids


def point_front_records(fronts, junctions, xy):
    """Walk a group's directed material edges, crossing to the other sector at P."""
    participating = {}
    for i, loop in enumerate(fronts):
        touched = {node for (a, b), owner in zip(pairs(loop.ids), loop.owners) if owner is not None
                   for node in (a, b) if node in junctions}
        if touched:
            participating[i] = touched
    grouped, used = [], set(participating)
    while participating:
        first, points = participating.popitem()
        indices = [first]
        while True:
            adjacent = [i for i, other in participating.items() if points & other]
            if not adjacent:
                break
            for i in adjacent:
                indices.append(i)
                points.update(participating.pop(i))
        owners, edges, successors = set(), set(), {}
        arrivals = {p: [] for p in points}
        for i in indices:
            loop = fronts[i]
            for j, (edge, owner) in enumerate(zip(pairs(loop.ids), loop.owners)):
                if owner is None:
                    continue
                owners.add(owner)
                edges.add(edge)
                if edge[1] in arrivals:
                    arrivals[edge[1]].append(edge)
                after = (j+1) % len(loop.ids)
                if loop.owners[after] is not None:
                    successors[edge] = edge[1], loop.ids[(after+1) % len(loop.ids)]
        for incoming in arrivals.values():
            if len(incoming) == 2:
                a, b = incoming
                first_out, second_out = successors.pop(a, None), successors.pop(b, None)
                if second_out is not None:
                    successors[a] = second_out
                if first_out is not None:
                    successors[b] = first_out
        # Start open chains at their real ends. Closed walks have a stable
        # geometric origin even if the caller renumbers the mesh.
        heads = edges.difference(successors.values())
        paths, closed = [], []
        while edges:
            first = min(heads or edges, key=lambda e: (tuple(xy[e[0]]), tuple(xy[e[1]])))
            heads.discard(first)
            nodes = [first[0]]
            edge = first
            while edge in edges:
                edges.remove(edge)
                nodes.append(edge[1])
                edge = successors.get(edge)
            cycle = edge == first
            paths.append(nodes[:-1] if cycle else nodes)
            closed.append(cycle)
        record = dict(boundary_indices=sorted(owners), closed=len(paths) == 1 and closed[0], chains=paths)
        if record['closed']:
            record['nodes'] = paths[0]
        grouped.append(record)
    return used, grouped
