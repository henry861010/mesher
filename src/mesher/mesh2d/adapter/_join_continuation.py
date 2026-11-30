"""Represent a short sloping cap in the following, cardinally scheduled layer."""
from __future__ import annotations

import numpy as np

from ._free_faces import Face, Loop, key, pairs
from ._full_geometry import ComplementDomain
from ._growth_space import GrowthSpace
from ._quality import exceeds_join_aspect, quad_shape
from .layer._types import QuadLayerError


def is_joined_loop(loop, oblique, tolerance):
    if not oblique:
        return False
    changed = []
    for i, (p, q) in enumerate(pairs(list(loop.xy))):
        if np.all(q != p):
            ids = {loop.ids[i], loop.ids[(i + 1) % len(loop.ids)]}
            if any(ids <= outline for outline in oblique):
                drift = min(np.abs(q - p))
                if drift > tolerance:
                    return True
                changed.append(drift)
    # A long cap can have enough intermediate samples to put each individual
    # transverse step below resolution while their combined drift exceeds it.
    return sum(changed) > tolerance


def projection(loop, *, envelope=False):
    """Orthogonal sweep supports paired one-to-one with the real material IDs.

    Keep a physical wall's support or the longest straight material span on
    each logical side. A side consisting entirely of the cap is centered.
    """
    xy = loop.xy
    delta = np.roll(xy, -1, axis=0) - xy
    axes = np.argmax(np.abs(delta), axis=1)
    directions = np.sign(delta[np.arange(len(xy)), axes])
    corners = np.flatnonzero((axes != np.roll(axes, 1)) | (directions != np.roll(directions, 1)))
    proxy = xy.copy()
    for begin, finish in pairs(list(corners)):
        axis = axes[begin]
        indices = np.arange(begin, finish if finish > begin else finish + len(xy)) % len(xy)
        off = 1-axis
        fixed = [i for i in indices if delta[i, off] == 0]
        walls = [i for i in fixed if loop.owners[i] is None]
        if envelope and not walls:
            # Growth offsets the outermost actual support of a logical side.
            # This envelope is used only to collect potential witnesses.
            sign = directions[begin] * (1 if axis == 0 else -1)
            support = sign*np.max(sign*xy[[*indices, finish], off])
        elif fixed:
            best = min(walls or fixed, key=lambda i: (-abs(delta[i, axis]), xy[i, off]))
            support = xy[best, off]
        else:
            support = xy[begin, off] + (xy[finish, off] - xy[begin, off]) / 2
        proxy[[*indices, finish], off] = support
    spans = (np.roll(proxy, -1, axis=0) - proxy)[np.arange(len(xy)), axes] * directions
    if not np.all(spans > 0):
        raise QuadLayerError("projected join would collapse a neighbouring front interval",
                             code="unmeshable_contact", stage="join_continuation")
    return Loop(proxy, loop.ids, loop.owners)


def project_face(face, oblique, tolerance, *, envelope=False):
    if not oblique:
        return face
    loops = [projection(loop, envelope=envelope) if is_joined_loop(loop, oblique, tolerance) else loop for loop in face.loops]
    return face if all(a is b for a, b in zip(loops, face.loops)) else Face(loops[0], loops[1:])


def cap_row_guides(source, trials, size):
    """Place a local row at the lip pitch when a full-depth quad is too long."""
    if not trials:
        return []
    edges = {edge for _, _, free, _ in trials for edge in free}
    xy = source.xy
    delta = np.roll(xy, -1, axis=0) - xy
    groups = []
    for i, (a, b) in enumerate(pairs(source.ids)):
        if a is None or b is None or key(a, b) not in edges or np.all(delta[i] != 0):
            groups.append(None)
        else:
            tangent = int(delta[i,0] == 0)
            groups.append((tangent, np.sign(delta[i,tangent])))
    guides = []
    for i, group in enumerate(groups):
        if group is None or group == groups[i-1]:
            continue
        axis, direction = group
        j = (i + 1) % len(xy)
        indexes = [i]
        while groups[j] == group:
            indexes.append(j)
            j = (j + 1) % len(xy)
        lengths = np.abs(delta[indexes, axis])
        pitch = np.median(lengths)
        if not exceeds_join_aspect(np.hypot(size, pitch) / lengths.min()):
            continue
        guide = xy[[i,j]].copy()
        guide[:,1-axis] += (1 if axis == 0 else -1) * direction * min(pitch, size / 2.)
        guides.append(guide)
    return guides


def validate_join_continuation(local, faces, outline_sets, sloping):
    """Certify a local trapezoidal transition off each actual sloping cap."""
    tol = local.policy.absolute
    for face in faces:
        domain = ComplementDomain(None, face.outer.xy, (), [h.xy for h in face.holes])
        space = GrowthSpace.from_loops(domain, local.policy)
        for loop in face.loops:
            if not is_joined_loop(loop, outline_sets, tol):
                continue
            proxy = projection(loop)
            for i, (first, second) in enumerate(pairs(loop.ids)):
                if frozenset((first, second)) not in sloping:
                    continue
                j = (i+1) % len(loop.xy)
                source = loop.xy[[i, j]]
                guide = proxy.xy[[i, j]].copy()
                tang = int(np.argmax(np.abs(guide[1] - guide[0])))
                normal = 1-tang
                sign = np.sign(guide[1,tang] - guide[0,tang]) * (1 if tang == 0 else -1)
                extreme = max(sign * source[:,normal]) * sign
                guide[:,normal] = extreme
                spans = space.intervals(*guide, sign, local.patterns, reach=local.expand_size*local.ratio)
                clearance = min((s.clearance for s in spans), default=0.)
                # The adjoining strip has room for a row at its local tangential
                # pitch. Long sweeps may have several such rows.
                pitch = abs(guide[1,tang] - guide[0,tang])
                depth = min(local.expand_size, clearance, pitch)
                if depth <= tol:
                    raise QuadLayerError("oblique join has no room for its next row",
                                         code="unmeshable_contact", stage="join_continuation")
                guide[:,normal] += sign * depth
                cell = np.asarray([[*source, *guide[::-1]]])
                aspect, jacobian = quad_shape(cell, min_edge=tol)
                if jacobian[0] <= 0 or exceeds_join_aspect(aspect[0]):
                    raise QuadLayerError("oblique join cannot form a convex adjacent row within aspect ratio 10",
                                         code="unmeshable_contact", stage="join_continuation",
                                         aspect_ratio=float(aspect[0]), point=source[0].tolist())
