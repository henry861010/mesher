"""Local sweep geometry reused while contacts on a layer are committed."""
from dataclasses import replace

import numpy as np

from ...tolerance import within_distance
from ._contact import Side, SweepPlan, _advance, sweep_roundoff
from ._full_geometry import full_expand_size
from .layer._geometry import BoxIndex, point_location


def active_edges(loop):
    """A face can contain several disjoint material chains along one wall."""
    return frozenset((a, b) for a, b, owner in zip(loop.ids, loop.ids[1:] + loop.ids[:1], loop.owners)
                     if owner is not None)


def growth_sides(loop, owner, nodes, tolerance):
    """Pair the face's straight runs with their actual outward supports."""
    from ._merge_patch import runs
    sides = []
    for run in runs(loop):
        support = None
        if nodes is not None and None not in run.nodes:
            normal_axis = 1 - run.axis
            ordinates = nodes[run.nodes, normal_axis]
            canonical = run.points[0, normal_axis]
            # Larger deviations belong to deliberate projections of oblique
            # joins. Those have their own physical visibility and clipping.
            if np.any(ordinates != canonical) and np.all(np.abs(ordinates - canonical) <= tolerance):
                support = float(ordinates.max() if run.normal > 0 else ordinates.min())
        sides.append(Side(tuple(run.points[0]), tuple(run.points[-1]), owner, support))
    return sides


class ContactSearch:
    def __init__(self, stats):
        self.stats = stats
        self.layer = None
        self.plans = {}
        self.footprints = {}
        self.windows = {}
        self.witness_faces = set()
        self.witness_pairs = {}
        self.pair_contacts = {}
        self.pair_layouts = {}
        self.points = {}

    def begin(self, layer):
        if layer != self.layer:
            self.layer = layer
            self.plans.clear()
            self.footprints.clear()
            self.windows.clear()
            self.witness_faces.clear()
            self.witness_pairs.clear()
            self.pair_contacts.clear()
            self.pair_layouts.clear()

    def invalidate(self, polygon, tol):
        lo = np.min(polygon, axis=0) - tol
        hi = np.max(polygon, axis=0) + tol
        affected = set()
        for key, (low, high) in list(self.windows.items()):
            if np.all(high >= lo) and np.all(low <= hi):
                affected.add(key)
                self.windows.pop(key)
                self.plans.pop(key, None)
                self.footprints.pop(key, None)
        if affected:
            self.witness_faces = {face - affected for face in self.witness_faces}
            self.witness_faces.discard(frozenset())
        for cache in (self.witness_pairs, self.pair_contacts, self.pair_layouts):
            for pair in list(cache):
                if affected.intersection(pair):
                    del cache[pair]

    def layouts(self, face, loops, events, movement, size, tolerance, *, bands=None):
        from ._merge_patch import candidates
        from ._join_shapes import layout_order
        layouts, failures = [], []
        for pair, hits in events.items():
            sources = [loops[i] for i in pair]
            key = tuple(active_edges(loop) for loop in sources)
            cached_order = pair
            if key[::-1] in self.pair_layouts:
                key, cached_order = key[::-1], pair[::-1]
            if key not in self.pair_layouts:
                # Keep cached sources local to this pair. Adding another hole can
                # renumber all face-loop indices without changing its geometry.
                local_hits = [(p, replace(s, owner=pair.index(s.owner)),
                               replace(t, owner=pair.index(t.owner))) for p, s, t in hits]
                rejected = []
                fresh = candidates(face, sources, {(0, 1): local_hits}, tolerance, movement=movement,
                                   growth_size=size, rejected=rejected, bands=bands)
                if not fresh and not rejected:
                    rejected.append(dict(code='no_facing_runs', source_groups=(0, 1),
                                         message='No visible opposed straight runs bound this contact.'))
                self.pair_layouts[key] = fresh, rejected
                self.stats['candidate_pairs'] += 1
                self.stats['candidate_layouts'] += len(fresh)
            fresh, rejected = self.pair_layouts[key]
            layouts.extend(replace(layout, sources=tuple(cached_order[i] for i in layout.sources)) for layout in fresh)
            owners = [sorted({o for o in loops[i].owners if o is not None}) for i in cached_order]
            failures.extend(dict(row, source_groups=[owners[i] for i in row['source_groups']]) for row in rejected)
        return sorted(layouts, key=layout_order), failures

    def witnesses(self, loops, space, size, patterns, ratio, floor, policy, nodes=None):
        keys = [active_edges(loop) for loop in loops]
        for loop, key in zip(loops, keys):
            if key not in self.plans:
                sides = growth_sides(loop, 0, nodes, policy.absolute)
                plan = _advance(sides, size, patterns, ratio, floor, policy, space, None)
                self.plans[key] = plan
                margin = full_expand_size(size) * ratio
                if plan.sweeps:
                    bounds = np.asarray([s.bounds for s in plan.sweeps])
                    self.windows[key] = bounds[:, :2].min(axis=0)-margin, bounds[:, 2:].max(axis=0)+margin
                self.stats["recomputed_fronts"] += 1
        # A face already checked certifies all pairs inside its intersection
        # with this face, including noncontacts. A split can reuse this same
        # certificate for each child. Store only overlapping sweep pairs.
        face = frozenset(keys)
        known = max((face & old for old in self.witness_faces), key=len, default=frozenset())
        if face != known:
            changed = {i for i, key in enumerate(keys) if key not in known}
            self._find_witnesses(keys, changed, size, policy.absolute)
            self.witness_faces = {old for old in self.witness_faces if not old <= face}
            self.witness_faces.add(face)
        return self._face_witnesses(keys)

    def _find_witnesses(self, keys, changed, size, tolerance):
        groups = [self.plans[key].sweeps for key in keys]
        sweeps = [s for group in groups for s in group]
        if not sweeps or len(keys) < 2:
            return
        lengths = [len(group) for group in groups]
        owners = np.repeat(np.arange(len(groups)), lengths)
        offsets = np.cumsum([0, *lengths])
        bounds = np.asarray([s.bounds for s in sweeps])
        # Two independently restored targets can differ by one or two ulps.
        # Keep this distinct from the much wider modelling tolerance.
        roundoff = sweep_roundoff(bounds, size)
        tree = BoxIndex(bounds[:, :2], bounds[:, 2:], tolerance)
        found = {}
        for i, owner in enumerate(owners):
            if owner not in changed:
                continue
            for j in tree.query(bounds[i, :2], bounds[i, 2:]):
                if owner == owners[j] or (j < i and owners[j] in changed):
                    continue
                lo = np.maximum(bounds[i, :2], bounds[j, :2])
                hi = np.minimum(bounds[i, 2:], bounds[j, 2:])
                padding = np.maximum(roundoff[i], roundoff[j])
                if np.any(hi < lo - padding):
                    # A positive-width strip can close a sub-tolerance normal gap.
                    # Keep tangential and point comparisons at floating precision.
                    axis = int(np.argmax(lo - hi))
                    if (hi[1-axis] - lo[1-axis] <= padding[1-axis] or
                            not within_distance(lo[axis], hi[axis], tolerance)):
                        continue
                    forward = 1 if bounds[i, axis+2] < bounds[j, axis] else -1
                    if any((axis, sign) not in zip(s.expanding_axes, s.signs)
                           for s, sign in ((sweeps[i], forward), (sweeps[j], -forward))):
                        continue
                left, right = sorted((i, j))
                a, b = owners[left], owners[right]
                found.setdefault((keys[a], keys[b]), []).append(
                    (left - offsets[a], right - offsets[b], lo, hi, padding))
        for pair, hits in found.items():
            self.witness_pairs.pop(pair[::-1], None)
            self.witness_pairs[pair] = hits

    def _face_witnesses(self, keys):
        # Face-local owner numbers may change when a different hole merges.
        # Rebind only fronts that have a stored overlap in this particular face.
        owners = {key: i for i, key in enumerate(keys)}
        bound = {}
        events = {}
        for (left, right), hits in self.witness_pairs.items():
            if left not in owners or right not in owners:
                continue
            a, b = owners[left], owners[right]
            for owner in (a, b):
                if owner not in bound:
                    bound[owner] = self.plan_for_owner(keys[owner], owner).sweeps
            if a > b:
                a, b = b, a
                hits = [(j, i, lo, hi, padding) for i, j, lo, hi, padding in hits]
            events[a, b] = [(lo, hi, bound[a][i], bound[b][j], padding)
                            for i, j, lo, hi, padding in sorted(hits, key=lambda h: (h[0], h[1]))]
        return events

    def plan_for_owner(self, key, owner):
        plan = self.plans[key]
        sweeps = [replace(s, side=replace(s.side, owner=owner)) for s in plan.sweeps]
        return SweepPlan(sweeps, plan.guide_offsets)

    def footprint(self, domain, loop, owner, advance):
        key = active_edges(loop)
        if key not in self.footprints:
            growth = advance(domain, loop, owner, planned=self.plan_for_owner(key, owner), exact_reach=True)
            footprint = None
            if growth.assignments is not None:
                x, y = growth.axes
                i, j = np.nonzero(growth.assignments >= 0)
                if len(i):
                    lower = np.column_stack((x[i], y[j]))
                    upper = np.column_stack((x[i+1], y[j+1]))
                    footprint = lower, upper, BoxIndex(lower, upper)
            self.footprints[key] = footprint
        return self.footprints[key]

    def reachable(self, domain, loops, events, advance, *, space):
        """Intersect free slabs only for new or invalidated pairs on this layer."""
        reached = {}
        self.points = {}
        for pair, hits in events.items():
            a, b = pair
            key = active_edges(loops[a]), active_edges(loops[b])
            cached_order = pair
            if key[::-1] in self.pair_contacts:
                key, cached_order = key[::-1], pair[::-1]
            if key not in self.pair_contacts:
                first = self.footprint(domain, loops[a], a, advance)
                second = self.footprint(domain, loops[b], b, advance)
                visible, point = intersect_sweeps(first, second, hits, space=space)
                self.pair_contacts[key] = pair, visible, point
            owners, visible, point = self.pair_contacts[key]
            if not visible:
                continue
            if owners != cached_order:
                remap = dict(zip(owners, cached_order))
                visible = [(p, replace(s, owner=remap[s.owner]), replace(t, owner=remap[t.owner]))
                           for p, s, t in visible]
            if cached_order != pair:
                visible = [(p, t, s) for p, s, t in visible]
            reached[pair] = visible
            if point is not None:
                self.points[pair] = point
        return reached


def clearance_points(first, second, lower, upper, axis, left_end, padding, space):
    """Certify open strips between two actual slab ends, including wall clipping."""
    tangent = 1 - axis
    low, high, first_index = first
    other_low, other_high, second_index = second
    # The bounds intersect tangentially but are reversed across the clearance.
    begin, end = np.minimum(lower, upper), np.maximum(lower, upper)
    # Each footprint must reach its own target, even if other sweeps of
    # the same owner occupy some of the space between these two targets.
    left_lo, left_hi = begin.copy(), end.copy()
    left_lo[axis] = left_hi[axis] = left_end
    right_end = lower[axis] if left_end == upper[axis] else upper[axis]
    for i in first_index.query(left_lo-padding, left_hi+padding):
        left = np.maximum(begin, low[i])
        right = np.minimum(end, high[i])
        left[axis] = right[axis] = right_end
        for j in second_index.query(left-padding, right+padding):
            lo = max(left[tangent], other_low[j, tangent])
            hi = min(right[tangent], other_high[j, tangent])
            if hi - lo <= padding[tangent]:
                continue
            station = lo + (hi-lo)*.5
            if any(span.start < begin[axis] and end[axis] < span.end
                   for span in space.region.section_after(axis, station)):
                point = begin + (end-begin)*.5
                point[tangent] = station
                yield point


def intersect_sweeps(first, second, hits, *, space):
    if first is None or second is None:
        return [], None
    low, high, left_index = first
    other_low, other_high, right_index = second
    visible = []
    all_points = True
    shared_tip = False
    extent = np.zeros(2)
    for lower, upper, first_sweep, second_sweep, padding in hits:
        if np.any(upper < lower - padding):
            axis = int(np.argmax(lower - upper))
            sign = first_sweep.signs[first_sweep.expanding_axes.index(axis)]
            left_end = upper[axis] if sign > 0 else lower[axis]
            for point in clearance_points(first, second, lower, upper, axis, left_end, padding, space):
                visible.append((point, first_sweep.side, second_sweep.side))
                all_points = False
            continue
        for i in left_index.query(lower-padding, upper+padding):
            left, right = np.maximum(lower, low[i]), np.minimum(upper, high[i])
            for j in right_index.query(left-padding, right+padding):
                lo, hi = np.maximum(left, other_low[j]), np.minimum(right, other_high[j])
                if np.any(hi < lo - padding):
                    continue
                all_points &= bool(np.all(hi - lo <= padding))
                extent = np.maximum(extent, padding)
                point = lo + (hi-lo)*.5
                if all(len(sweep.expanding_axes) == 2 for sweep in (first_sweep, second_sweep)):
                    shared_tip |= all(abs(point[axis] - sweep.bounds[axis + (2 if sign > 0 else 0)]) <= padding[axis]
                                      for sweep in (first_sweep, second_sweep)
                                      for axis, sign in zip(sweep.expanding_axes, sweep.signs))
                visible.append((point, first_sweep.side, second_sweep.side))
    if visible and all_points and shared_tip:
        coordinates = np.asarray([p for p, _, _ in visible])
        if np.all(np.ptp(coordinates, axis=0) <= extent):
            return visible, tuple(coordinates.min(axis=0))
    return visible, None


def visible_spans(face, first, second, lo, hi, tol):
    """Unobstructed positive-width portions of the normal gap between parallel runs."""
    if hi <= lo:
        return [(lo, hi)]
    axis, normal = first.axis, 1-first.axis
    bottom, top = sorted((first.points[0, normal], second.points[0, normal]))
    stations = {lo, hi}
    edges = []
    for loop in face.loops:
        for a, b in zip(loop.xy, np.roll(loop.xy, -1, axis=0)):
            low, high = np.minimum(a, b), np.maximum(a, b)
            if high[axis] <= lo or low[axis] >= hi or high[normal] <= bottom or low[normal] >= top:
                continue
            edges.append((a, b))
            stations.update(np.clip([a[axis], b[axis]], lo, hi))
            # A previously accepted slanted cap may enter a support between its endpoints.
            if a[normal] != b[normal]:
                for level in (bottom, top):
                    t = (level - a[normal]) / (b[normal] - a[normal])
                    if 0 < t < 1:
                        stations.add(float(np.clip(a[axis] + t*(b[axis]-a[axis]), lo, hi)))
    if not edges:
        return [(lo, hi)]
    spans = []
    levels = sorted(stations)
    for start, end in zip(levels, levels[1:]):
        pos = start + (end-start)*.5
        blocked = False
        for a, b in edges:
            if min(a[axis], b[axis]) < pos < max(a[axis], b[axis]):
                t = (pos - a[axis]) / (b[axis] - a[axis])
                if bottom < a[normal] + t*(b[normal]-a[normal]) < top:
                    blocked = True
                    break
        if blocked:
            continue
        p = np.empty(2)
        p[axis], p[normal] = pos, bottom + (top-bottom)*.5
        if point_location(p, face.outer.xy, 0.) < 0 or any(point_location(p, h.xy, 0.) == 1 for h in face.holes):
            continue
        if spans and spans[-1][1] == start:
            spans[-1] = spans[-1][0], end
        else:
            spans.append((start, end))
    return [(start, end) for start, end in spans if end-start > tol]
