"""Check a cardinal sweep intersection against the real, partly oblique material."""
from __future__ import annotations

import numpy as np

from ._contact import Side, _advance
from ._full_geometry import full_expand_size
from .layer._geometry import BoxIndex, point_location, segment_contacts


def _ray_sources(side, real, proxy):
    """Associate a projected sweep with its original directed material edges."""
    axis, normal = side.axis, 1 - side.axis
    lo, hi = sorted((side.start[axis], side.end[axis]))
    forward = np.sign(side.end[axis] - side.start[axis])
    p, q = proxy.xy, np.roll(proxy.xy, -1, axis=0)
    active = np.array([owner is not None for owner in proxy.owners])
    selected = (active & (p[:, normal] == side.start[normal]) & (q[:, normal] == p[:, normal])
                & ((q[:, axis] - p[:, axis])*forward > 0)
                & (np.maximum(p[:, axis], q[:, axis]) > lo) & (np.minimum(p[:, axis], q[:, axis]) < hi))
    return [(real.xy[i], real.xy[(i+1) % len(real.xy)]) for i in np.flatnonzero(selected)]


def _limit(side, foot, sweep, axis, sign, settings):
    """Restore reach at the true support, including any visible guide-driven restart."""
    size, patterns, ratio, floor, policy, space, cache = settings
    source = side.start[axis]
    if foot[axis] == source:
        return sweep.bounds[axis + (2 if sign > 0 else 0)]
    if not len(patterns):
        return foot[axis] + sign*full_expand_size(size)
    key = side, foot[axis]
    if key not in cache:
        a, b = np.array(side.start, dtype=float), np.array(side.end, dtype=float)
        a[axis] = b[axis] = foot[axis]
        shifted = Side(tuple(a), tuple(b), side.owner)
        cache[key], _ = _advance([shifted], size, patterns, ratio, floor, policy, space, None)
    strips = cache[key]
    tangent = 1-axis
    candidates = [s.bounds[axis + (2 if sign > 0 else 0)] for s in strips
                  if s.bounds[tangent] - policy.absolute <= foot[tangent] <= s.bounds[tangent+2] + policy.absolute]
    return sign*max((sign*v for v in candidates), default=sign*foot[axis])


def _physical_side(point, sweep, pieces, corner, edges, index, tol, slack, settings):
    side = sweep.side
    axis, normal = side.axis, 1-side.axis
    at_tip = corner is not None
    if corner is not None:
        # The miter has a finite advance in *both* cardinal directions,
        # measured from the same actual corner of the material.
        foot, next_side, convex = corner
        if not convex:
            return None
        size, patterns, ratio, floor, policy, space, cache = settings
        if len(patterns) and not np.array_equal(foot, side.end):
            # Restore the two incident supports together. Rechecking either
            # side alone loses guides visible only from the real corner.
            key = side, next_side, tuple(foot)
            if key not in cache:
                start, end = np.array(side.start, dtype=float), np.array(next_side.end, dtype=float)
                start[normal], end[axis] = foot[normal], foot[axis]
                incident = [Side(tuple(start), tuple(foot), side.owner),
                            Side(tuple(foot), tuple(end), side.owner)]
                rebuilt = []
                if all(s.start != s.end for s in incident):
                    rebuilt, _ = _advance(incident, size, patterns, ratio, floor, policy, space, None)
                cache[key] = next((s for s in rebuilt if len(s.expanding_axes) == 2), None)
            sweep = cache[key]
            if sweep is None:
                return None
        for dimension, sign in zip(sweep.expanding_axes, sweep.signs):
            bound = sweep.bounds[dimension + (2 if sign > 0 else 0)]
            if not len(patterns) and foot[dimension] != side.end[dimension]:
                bound = foot[dimension] + sign * full_expand_size(size)
            before = sign*(point[dimension] - foot[dimension]) < -slack[dimension]
            beyond = sign*(point[dimension] - bound) > slack[dimension]
            if before or beyond:
                return None
            at_tip &= abs(point[dimension] - bound) <= slack[dimension]
        pieces = [(a, b) for a, b in pieces if np.all(b == foot)]
    for a, b in pieces:
        if corner is None:
            low, high = sorted((a[axis], b[axis]))
            if point[axis] < low-slack[axis] or point[axis] > high+slack[axis]:
                continue
            fraction = np.clip((point[axis]-a[axis]) / (b[axis]-a[axis]), 0., 1.)
            foot = a + fraction*(b-a)
            if side.normal*(point[normal] - foot[normal]) < -slack[normal]:
                continue
            bound = _limit(side, foot, sweep, normal, side.normal, settings)
            if side.normal*(point[normal] - bound) > slack[normal]:
                continue
        nearby = index.query(np.minimum(foot, point), np.maximum(foot, point))
        if all(np.linalg.norm(hit-foot) <= tol for j in nearby
               for hit in segment_contacts(foot, point, *edges[j], tol)):
            return Side(tuple(a), tuple(b), side.owner), at_tip
    return None


def _miter(sweep, real, proxy):
    if len(sweep.expanding_axes) != 2:
        return None
    corner = sweep.side.end
    i, = np.flatnonzero(np.all(proxy.xy == corner, axis=1))
    j = (i+1) % len(proxy.xy)
    direction = np.sign(proxy.xy[j] - proxy.xy[i])
    while proxy.owners[j] is not None and np.all(np.sign(proxy.xy[(j+1) % len(proxy.xy)] - proxy.xy[j]) == direction):
        j = (j+1) % len(proxy.xy)
    incoming = real.xy[i] - real.xy[i-1]
    outgoing = real.xy[(i+1) % len(real.xy)] - real.xy[i]
    convex = incoming[0]*outgoing[1] < incoming[1]*outgoing[0]
    return real.xy[i], Side(corner, tuple(proxy.xy[j]), sweep.side.owner), convex


def _samples(low, high, edges, tol, stations):
    """Visit the midpoint first, then the free sectors of a split sweep window."""
    mid = low + (high-low)*.5
    yield mid
    levels = []
    for axis in (0, 1):
        v = edges[:, :, axis].ravel()
        v = np.r_[v, stations[axis]]
        levels.append(np.unique(np.r_[low[axis], v[(v > low[axis]) & (v < high[axis])], high[axis]]))
    p, q = edges[:, 0], edges[:, 1]
    for y in (low[1], high[1]):
        crosses = (p[:, 1] < y) != (q[:, 1] < y)
        a, b = p[crosses], q[crosses]
        x = a[:, 0] + (y-a[:, 1])/(b[:, 1]-a[:, 1])*(b[:, 0]-a[:, 0])
        levels[0] = np.union1d(levels[0], x[(x > low[0]) & (x < high[0])])
    xs = np.unique(np.r_[levels[0], levels[0][:-1] + .5*np.diff(levels[0])])
    for x in xs:
        cuts = levels[1]
        p, q = edges[:, 0], edges[:, 1]
        crosses = (p[:, 0] < x) != (q[:, 0] < x)
        if np.any(crosses):
            a, b = p[crosses], q[crosses]
            y = a[:, 1] + (x-a[:, 0])/(b[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1])
            cuts = np.union1d(cuts, y[(y > low[1]) & (y < high[1])])
        for y in np.unique(np.r_[cuts, cuts[:-1] + .5*np.diff(cuts)]):
            if abs(x-mid[0]) > tol or abs(y-mid[1]) > tol:
                yield np.array([x, y])


def _guide_stations(side, pieces, size, patterns, ratio, floor, tol):
    """A guide becomes eligible where its distance to the sloping support crosses a threshold."""
    axis, normal = side.axis, 1-side.axis
    reach = full_expand_size(size) * ratio
    stations = []
    for a, b in pieces:
        delta = b-a
        if delta[normal] == 0:
            continue
        lower, upper = np.minimum(a,b), np.maximum(a,b)
        if side.normal > 0:
            upper[normal] += reach
        else:
            lower[normal] -= reach
        for i in patterns.query(lower, upper, tol):
            if patterns.axes[i] != axis:
                continue
            line = patterns.lines[i]
            stations.extend(line[:, axis])
            support = .5*line[0, normal] + .5*line[1, normal]
            for distance in (0., reach, size*floor):
                t = (support - side.normal*distance - a[normal])/delta[normal]
                if 0 < t < 1:
                    stations.append(a[axis] + t*delta[axis])
    return stations


def physical_witnesses(events, real, proxies, face, size, patterns, ratio, floor, policy, space):
    """Validate actual rays through the free face; keep point and strip contacts distinct."""
    if not events:
        return {}, {}
    tol = policy.absolute
    settings = size, patterns, ratio, floor, policy, space, {}
    edges = np.concatenate([np.stack((loop.xy, np.roll(loop.xy, -1, axis=0)), axis=1) for loop in face.loops])
    index = BoxIndex(edges.min(axis=1), edges.max(axis=1), tol)
    reached, points, sources = {}, {}, {}
    for pair, hits in events.items():
        visible, point_only, shared_tip = [], True, False
        padding = np.zeros(2)
        for lo, hi, s, t, slack in hits:
            clearance = np.any(hi < lo - slack)
            reach_slack = slack
            if clearance:
                # An unrelated sloping cap can put two ordinary fronts in
                # this scheduler. Only actual cardinal sweeps certify a gap.
                if any(not np.array_equal(real[i].xy, proxies[i].xy) for i in pair):
                    continue
                axis = int(np.argmax(lo-hi))
                gap = lo[axis] - hi[axis]
                lo, hi = lo.copy(), hi.copy()
                lo[axis] = hi[axis] = hi[axis] + .5*gap
                reach_slack = slack.copy()
                reach_slack[axis] += .5*gap
            corners_at = []
            for sweep in (s, t):
                side = sweep.side
                corners_at.append(_miter(sweep, real[side.owner], proxies[side.owner]))
                if side not in sources:
                    sources[side] = _ray_sources(side, real[side.owner], proxies[side.owner])
            if not sources[s.side] or not sources[t.side]:
                continue
            corners = np.vstack((lo, hi, s.side.start, s.side.end, t.side.start, t.side.end))
            local = edges[index.query(corners.min(axis=0), corners.max(axis=0))]
            samples = [local]
            stations = [[], []]
            for sweep in (s, t):
                side = sweep.side
                shift = np.zeros(2)
                shift[1-side.axis] = side.normal*full_expand_size(size)
                samples.append(np.asarray(sources[side]) + shift)
                if len(patterns):
                    stations[side.axis].extend(_guide_stations(side, sources[side], size, patterns,
                                                               ratio, floor, tol))
            # In a narrow angled overlap two physical target edges can cross
            # between every input station of either contour.
            if np.any(lo != hi) and any(np.any(np.all(v[:, 0] != v[:, 1], axis=1)) for v in samples[1:]):
                crossing_index = BoxIndex(samples[2].min(axis=1), samples[2].max(axis=1), float(slack.max()))
                for a, b in samples[1]:
                    lower, upper = np.maximum(lo, np.minimum(a,b)), np.minimum(hi, np.maximum(a,b))
                    if np.any(upper < lower):
                        continue
                    for j in crossing_index.query(lower, upper):
                        c, d = samples[2][j]
                        for hit in segment_contacts(a, b, c, d, float(slack.max())):
                            stations[0].append(hit[0])
                            stations[1].append(hit[1])
            if len(patterns):
                guides = patterns.regional_lines(np.vstack((lo, hi)), tol)
                if len(guides):
                    samples.append(guides)
            first = None
            for p in _samples(lo, np.maximum(lo, hi), np.concatenate(samples), float(slack.max()), stations):
                if (point_location(p, face.outer.xy, tol) < 0
                        or any(point_location(p, h.xy, tol) == 1 for h in face.holes)):
                    continue
                a = _physical_side(p, s, sources[s.side], corners_at[0], edges, index, tol, reach_slack, settings)
                b = _physical_side(p, t, sources[t.side], corners_at[1], edges, index, tol, reach_slack, settings)
                if a is not None and b is not None:
                    shared_tip |= not clearance and a[1] and b[1]
                    if first is None:
                        if not clearance:
                            visible.append((p, a[0], b[0]))
                        first = p
                        padding = np.maximum(padding, slack)
                    elif np.any(np.abs(p-first) > slack):
                        if clearance:
                            visible.append((p, a[0], b[0]))
                        point_only = False
                        break
        if visible:
            reached[pair] = visible
            positions = np.array([p for p, _, _ in visible])
            if shared_tip and point_only and np.all(np.ptp(positions, axis=0) <= padding):
                points[pair] = tuple(positions.min(axis=0))
    return reached, points
