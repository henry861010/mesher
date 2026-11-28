"""Join neighboring artificial projection cuts without changing the input guides."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


def _remap_loop(loop, replacements):
    mapped = [replacements.get(i, i) for i in loop]
    return [a for a, b in zip(mapped, mapped[1:] + mapped[:1]) if a != b]


def _columns(face, xy, front_edges):
    """Two parallel cuts spanning one rectangular face next to the front."""
    if len(face) != 4:
        return
    for i, a in enumerate(face):
        b, c, d = (face[(i + offset) % 4] for offset in (1, 2, 3))
        if (a, b) not in front_edges and (b, a) not in front_edges:
            continue
        tangent = int(xy[a, 1] != xy[b, 1])
        normal = 1 - tangent
        if (xy[a, normal] == xy[b, normal] and xy[c, normal] == xy[d, normal]
                and xy[a, tangent] == xy[d, tangent] and xy[b, tangent] == xy[c, tangent]
                and abs(xy[a, tangent] - xy[b, tangent]) < abs(xy[a, normal] - xy[d, normal])):
            yield (a, d), (b, c), tangent


def _pair_columns(xy, first, second, axis, endpoints, corners, protected, neighbors, lookup,
                  index, tol):
    (keep_front, upper), (drop_front, surplus) = first, second
    normal = 1 - axis
    marked = endpoints.get(tuple(xy[upper]), ())
    if len(marked) != 1 or marked[0][1] != axis:
        return None
    guide, _, direction = marked[0]
    inward = xy[upper, normal] - xy[keep_front, normal]
    # The next actual face edge on the surplus column must end at the
    # other guide (or source corner). No search through intervening faces.
    next_nodes = [i for i in neighbors[surplus]
                  if xy[i, axis] == xy[surplus, axis]
                  and (xy[i, normal] - xy[surplus, normal]) * inward > 0]
    if len(next_nodes) != 1:
        return None
    lower = next_nodes[0]
    partner = endpoints.get(tuple(xy[lower]), ())
    allowed = {guide}
    if len(partner) == 1 and partner[0][1:] == (axis, direction):
        allowed.add(partner[0][0])
    elif partner or tuple(xy[lower]) not in corners:
        return None
    # Both the diagonal and the continuation must belong to a clear
    # corridor. A crossing, coincident guide or planner seam vetoes it.
    bounds = xy[[keep_front, drop_front, lower]]
    hits = index.query(bounds.min(axis=0), bounds.max(axis=0), tol)
    if set(hits) != allowed:
        return None
    merge = {drop_front: keep_front, surplus: upper}
    foot = xy[lower].copy()
    foot[axis] = xy[upper, axis]
    other = lookup.get(tuple(foot))
    if other is not None:
        if other not in neighbors[lower]:
            return None
        merge[other] = lower
    if any(tuple(xy[i]) in protected for i in merge):
        return None
    return merge, set(merge) | set(merge.values()) | {lower}, (normal, -np.sign(inward))


def shared_endpoint_partition(faces, xy, loops, front_index, geometry, outlines,
                              index, physical_count, tol):
    """Return a trial partition for unambiguous pairs on the same visible strip."""
    patterns = index.lines
    front = loops[front_index]
    front_edges = set(zip(front, front[1:] + front[:1]))
    protected = {tuple(p) for outline in outlines for p in outline}
    boundary = xy[loops[0]]
    nearby = index.query(boundary.min(axis=0), boundary.max(axis=0), tol)
    protected.update(map(tuple, patterns[nearby].reshape(-1, 2)))
    corners = set(map(tuple, geometry[1 - front_index]))
    endpoints = defaultdict(list)
    for guide in nearby[nearby < physical_count]:
        segment = patterns[guide]
        axis = int(segment[0, 1] != segment[1, 1])
        for point, other in ((segment[0], segment[1]), (segment[1], segment[0])):
            endpoints[tuple(point)].append((guide, axis, np.sign(other[axis] - point[axis])))

    columns = [(first, second, axis) for face in faces
               for left, right, axis in _columns(face, xy, front_edges)
               for first, second in ((left, right), (right, left)) if tuple(xy[first[1]]) in endpoints]
    if not columns:
        return None
    neighbors = defaultdict(set)
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            neighbors[a].add(b)
            neighbors[b].add(a)
    lookup = {tuple(xy[i]): i for i in neighbors}
    proposals = []
    for first, second, axis in columns:
        pair = _pair_columns(xy, first, second, axis, endpoints, corners, protected,
                             neighbors, lookup, index, tol)
        if pair is not None:
            proposals.append(pair)

    # Overlapping alternatives at a junction have no unique local solution.
    usage = Counter(i for _, touched, _ in proposals for i in touched)
    accepted = [(merge, frame) for merge, touched, frame in proposals
                if all(usage[i] == 1 for i in touched)]
    if not accepted:
        return None
    replacements = {i: j for merge, _ in accepted for i, j in merge.items()}
    normal_axis, normal_sign = accepted[0][1]
    trial_faces = [_remap_loop(face, replacements) for face in faces]
    trial_loops = [_remap_loop(loop, replacements) for loop in loops]
    if any(len(set(loop)) != len(loop) for loop in (*trial_faces, *trial_loops)):
        return None
    # Give parity repair and four-sided templates a repeatable traversal in
    # the front's tangent/normal frame, including when the input is rotated.
    tangent_sign = normal_sign if normal_axis == 1 else -normal_sign
    keys = list(zip(tangent_sign * xy[:, 1 - normal_axis], normal_sign * xy[:, normal_axis]))
    touched = set(replacements) | set(replacements.values())
    affected = [i for i, face in enumerate(faces) if touched.intersection(face)]
    for i in affected:
        face = trial_faces[i]
        if face:
            start = min(range(len(face)), key=lambda j: keys[face[j]])
            trial_faces[i] = face[start:] + face[:start]
    order = sorted(affected, key=lambda i: [keys[j] for j in trial_faces[i]])
    return trial_faces, trial_loops, order
