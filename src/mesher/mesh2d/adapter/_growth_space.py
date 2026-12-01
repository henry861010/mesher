"""Geometric queries against the free component used to plan a layer.

The original pattern list is retained by the mesher. Only its influence on an
outward sweep is filtered here, using the connected open interval in front of
the source, including material assigned in earlier contact layers.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import groupby

import numpy as np

from .layer._pattern_index import PatternIndex, record_work

from ..generators._holed_geometry import OrthogonalDomain
from .layer._geometry import BoxIndex, on_segment, point_location, segment_contacts
from .layer._old_mesh import edge_membership, old_edge_keys


def annulus_blocker_edge(data, edges, node_pairs=None, target_ids=()):
    """Find a foreign edge swallowed or touched by the validated layer footprint.

    Edges use the source's normalized coordinate frame. A standalone fixed
    target may weld to the named existing nodes/edges of a foreign component.
    """
    outer, inner, front = data["outer"], data["inner"], data["front"]
    tol = data["tol"]
    low, high = outer.min(axis=0) - tol, outer.max(axis=0) + tol
    nearby = (edges.max(axis=1) >= low).all(axis=1) & (edges.min(axis=1) <= high).all(axis=1)
    targets = set(map(int, target_ids))
    for i in np.flatnonzero(nearby):
        p, q = edges[i]
        if any(point_location(v, outer, tol) == 1 and point_location(v, inner, tol) == -1
               for v in (p, q, p + .5 * (q - p))):
            return int(i)
        welds = () if node_pairs is None else tuple(v for n, v in zip(node_pairs[i], (p, q)) if n in targets)
        for a, b in zip(front, np.roll(front, -1, axis=0)):
            if len(welds) == 2 and all(on_segment(v, a, b, tol) for v in welds):
                continue
            if any(all(np.linalg.norm(hit - v) > tol for v in welds)
                   for hit in segment_contacts(a, b, p, q, tol)):
                return int(i)
    return None


@dataclass(frozen=True)
class VisibleSpan:
    lo: float
    hi: float
    clearance: float
    pattern_ids: tuple[int, ...]


class GrowthSpace:
    def __init__(self, domain, policy, *, point_contacts=frozenset()):
        self.region = OrthogonalDomain(domain.outer_outline, domain.holes, policy, _point_contacts=point_contacts)
        self.owners = (domain.boundary_index, *domain.hole_boundary_indices)

        self.tol = self.region.tolerance
        self.corners = []
        for loop in self.region.loops:
            direction = np.sign(np.roll(loop, -1, axis=0) - loop)
            self.corners.append(loop[np.any(direction != np.roll(direction, 1, axis=0), axis=1)])
        self.edges = np.concatenate([np.stack((loop, np.roll(loop, -1, axis=0)), axis=1)
                                     for loop in self.corners])
        corners = np.vstack(self.corners)
        self.events = [np.unique(corners[:, axis]) for axis in (0, 1)]

    @classmethod
    def from_loops(cls, domain, policy):
        """Query actual supports when a staged repair creates an oblique mouth."""
        return _SegmentGrowthSpace(domain, policy)

    @classmethod
    def from_mesh(cls, mesh, source_ids, target_ids, policy):
        """Use actual exposed mesh edges for a standalone, potentially unbounded layer."""
        return _MeshGrowthSpace(mesh, source_ids, target_ids, policy)

    def _clearance(self, axis, sign, support, station, occupied):
        """Distance to the first boundary or previously filled overlay cell."""
        probe = support + sign * self.tol
        spans = self.region.section_after(axis, station)
        if sign > 0:
            span = next((s for s in spans if s.start <= probe < s.end), None)
        else:
            span = next((s for s in spans if s.start < probe <= s.end), None)
        if span is None:
            return 0.
        limit = span.end if sign > 0 else span.start
        if occupied is not None:
            axes, sizes = occupied
            slab = np.searchsorted(axes[1-axis], station, side="right") - 1
            if 0 <= slab < sizes.shape[1-axis]:
                filled = (sizes[:, slab] if axis == 0 else sizes[slab]) > 0
                ticks = axes[axis]
                if sign > 0:
                    hits = np.flatnonzero(filled & (ticks[1:] > support + self.tol))
                    if hits.size:
                        limit = min(limit, ticks[hits[0]])
                else:
                    hits = np.flatnonzero(filled & (ticks[:-1] < support - self.tol))
                    if hits.size:
                        limit = max(limit, ticks[hits[-1] + 1])
        return max(0., sign * (limit - support))

    def _endpoint_visible(self, tangent, station, support, sign, offset, occupied):
        """A legacy guide touching just a logical endpoint still needs a free ray."""
        source = np.zeros(2)
        source[tangent], source[1-tangent] = station, support
        tip = source.copy()
        tip[1-tangent] += sign * offset
        low, high = np.minimum(source, tip) - self.tol, np.maximum(source, tip) + self.tol
        nearby = (self.edges.max(axis=1) >= low).all(axis=1) & (self.edges.min(axis=1) <= high).all(axis=1)
        local_tip = (tip - source) / offset
        tol = self.tol / offset
        for p, q in (self.edges[nearby] - source) / offset:
            if any(np.linalg.norm(hit) > tol for hit in segment_contacts(np.zeros(2), local_tip, p, q, tol)):
                return False
        if occupied is not None:
            axes, sizes = occupied
            # A previous-layer cell ending at the source may share its starting
            # point; only outward cells obstruct the endpoint projection.
            if sign > 0:
                low[1-tangent] = support + self.tol
            else:
                high[1-tangent] = support - self.tol
            window = tuple(slice(max(0, np.searchsorted(ticks, low[k], side="right") - 1),
                                 np.searchsorted(ticks, high[k]))
                           for k, ticks in enumerate(axes))
            if np.any(sizes[window] > 0):
                return False
        return True

    def intervals(self, start, end, normal, patterns, occupied=None, *, reach=np.inf, skip=0., preserve_partitions=False):
        """Slice on changes of obstruction, retaining whole-side guide semantics in open space."""
        start, end = np.asarray(start), np.asarray(end)
        tangent = int(np.argmax(np.abs(end - start)))
        axis = 1 - tangent
        lo, hi = sorted((start[tangent], end[tangent]))
        support = max(normal * start[axis], normal * end[axis]) * normal
        candidates = []
        guides = PatternIndex.of(patterns)
        selected = guides.outward(start, end, normal, reach, skip, self.tol)
        record_work("visibility_tests", len(selected))
        for index in selected:
            index = int(index)
            p = guides.lines[index]
            if np.argmax(np.abs(p[1] - p[0])) != tangent:
                continue
            begin, finish = sorted(p[:, tangent])
            offset = normal * (.5 * (p[0, axis] - support) + .5 * (p[1, axis] - support))
            if offset <= self.tol:
                continue
            if min(hi, finish) <= max(lo, begin):
                # Preserve an endpoint snap at the logical side's two ends.
                # A tangent-only touch at an internal shadow boundary has no
                # positive interval from which that guide can drive growth.
                station = lo if finish <= lo else hi
                gap = max(lo - finish, begin - hi, 0.)
                if gap > self.tol or not self._endpoint_visible(tangent, station, support, normal, offset, occupied):
                    continue
                begin = finish = station
            candidates.append((index, begin, finish, offset))

        levels = {offset for _, _, _, offset in candidates}
        events = self._stations(tangent, support, normal, levels)
        if occupied is not None:
            events = np.union1d(events, occupied[0][tangent])
        ticks = [lo, *events[(events > lo + self.tol) & (events < hi - self.tol)], hi]
        slabs = []
        for a, b in zip(ticks, ticks[1:]):
            clearance = self._clearance(axis, normal, support, a + .5 * (b - a), occupied)
            if slabs and slabs[-1][2] == clearance:
                slabs[-1] = (slabs[-1][0], b, clearance)
            else:
                slabs.append((a, b, clearance))

        # Contact sweep endpoints are also created by a *change* in the visible
        # mask, even for a guide beyond the current snap distance. Preserve
        # those partitions where the free-space clearance actually varies.
        if preserve_partitions and len(slabs) > 1:
            furthest = max(clearance for _, _, clearance in slabs)
            if furthest > reach:
                return self.intervals(start, end, normal, guides, occupied,
                                      reach=furthest, skip=0.)

        # Each guide affects only the connected tangential runs from which it
        # is visible. An unrelated blocked guide cannot split another guide's
        # influence on the same logical side.
        masks = [[] for _ in slabs]
        for index, begin, finish, offset in candidates:
            for clear, group in groupby(range(len(slabs)), key=lambda i: offset < slabs[i][2] - self.tol):
                if not clear:
                    continue
                run = list(group)
                left, right = slabs[run[0]][0], slabs[run[-1]][1]
                if min(finish, right) > max(begin, left) or (begin == finish and left <= begin <= right):
                    for i in run:
                        masks[i].append(index)
        return [VisibleSpan(*slab, tuple(mask)) for slab, mask in zip(slabs, masks)]

    def _stations(self, tangent, support, normal, levels):
        return self.events[tangent]

    def visible_pattern_ids(self, start, end, normal, patterns, **window):
        return {i for span in self.intervals(start, end, normal, patterns, **window) for i in span.pattern_ids}

    @cached_property
    def _corner_blockers(self):
        return BoxIndex(self.edges.min(axis=1), self.edges.max(axis=1))

    def corner_reach(self, corner, tangent, along, outward, depth, near, far, occupied):
        """First tangential advance that exposes a finite guide from a convex corner.

        Project intervening material onto the guide's support. An obstacle may
        hide only the near tip. The remaining visible interval can still snap.
        """
        normal = 1 - tangent
        tip = corner.copy()
        tip[tangent] += along * max(near, far)
        tip[normal] += outward * depth
        low, high = np.minimum(corner, tip), np.maximum(corner, tip)
        ids = self._corner_blockers.query(low - self.tol, high + self.tol)
        shadows = []
        for edge in self.edges[ids] - corner:
            (s, z), (t, w) = edge[:, [tangent, normal]] * [along, outward]
            if z > w:
                s, z, t, w = t, w, s, z
            if w <= self.tol or z > depth + self.tol:
                continue
            # Clip the segment to the depths between the corner and guide.
            if z < 0.:
                s += (t-s) * (-z / (w-z))
                z = 0.
            if w > depth and w > z:
                t = s + (t-s) * (max(0., depth-z) / (w-z))
                w = depth
            last = (t / w) * depth
            first = ((s / z) * depth if z > 0. else
                     last if abs(s) <= self.tol else np.copysign(np.inf, s))
            shadows.append((min(first, last), max(first, last)))

        if occupied is not None:
            axes, sizes = occupied
            begin = [max(0, np.searchsorted(axis, low[k]-self.tol) - 1)
                     for k, axis in enumerate(axes)]
            window = tuple(slice(begin[k], np.searchsorted(axis, high[k]+self.tol))
                           for k, axis in enumerate(axes))
            for cell in np.argwhere(sizes[window] > 0) + begin:
                s, t = sorted(along * (axes[tangent][cell[tangent]:cell[tangent]+2] - corner[tangent]))
                z, w = sorted(outward * (axes[normal][cell[normal]:cell[normal]+2] - corner[normal]))
                if w <= self.tol or z > depth + self.tol or t <= 0.:
                    continue
                first = (max(0., s) / min(w, depth)) * depth
                last = (t / z) * depth if z > 0. else np.inf
                shadows.append((first, last))

        required = near - self.tol
        for start, stop in sorted(shadows):
            if stop + self.tol < required:
                continue
            if start - self.tol > max(near, required):
                break
            required = np.nextafter(stop + self.tol, np.inf)
            if required > max(near, far):
                return None
        return required

    def annulus_blocker(self, data):
        """Test the mitered footprint against foreign material and physical walls.

        The candidate front has already been verified against its own source.
        Test the mitered region so a concave lip cannot collide with its own
        adjacent repair mouth outside the layer, even when a normal ray does.
        """
        scale, origin = data["scale"], data["origin"]
        low = data["outer"].min(axis=0) * scale + origin - self.tol
        high = data["outer"].max(axis=0) * scale + origin + self.tol
        for owner, world_loop in zip(self.owners, self.corners):
            if owner == data["source_owner"]:
                continue
            if np.any(world_loop.max(axis=0) < low) or np.any(world_loop.min(axis=0) > high):
                continue
            loop = (world_loop - origin) / scale
            edges = np.stack((loop, np.roll(loop, -1, axis=0)), axis=1)
            if annulus_blocker_edge(data, edges) is not None:
                return True
        return False

    def repair_blocker(self, polygon, mouth, owner):
        """Return the foreign wall or seed intersected or enclosed by a repair."""
        polygon, mouth = np.asarray(polygon), np.asarray(mouth)
        origin = polygon[0]
        scale = float(np.max(np.ptp(polygon, axis=0)))
        tol = self.tol / scale
        footprint = (polygon - origin) / scale
        free_edges = (mouth - origin) / scale
        low, high = polygon.min(axis=0) - self.tol, polygon.max(axis=0) + self.tol
        for index, (boundary, loop) in enumerate(zip(self.owners, self.corners)):
            if boundary == owner:
                continue
            if index and (np.any(loop.max(axis=0) < low) or np.any(loop.min(axis=0) > high)):
                continue
            outline = (loop - origin) / scale
            blocker = {"kind": "wall" if boundary is None else "seed", "boundary_index": boundary}
            expected = 1 if index == 0 else -1
            if any(point_location(p, outline, tol) != expected for p in footprint):
                return blocker
            if any(point_location(p, footprint, tol) >= 0 for p in outline):
                return blocker
            # A concave wall can cross the replacement mouth even when all
            # corners on both polygons lie strictly outside the opposite one.
            for p, q in zip(free_edges, free_edges[1:]):
                if any(segment_contacts(p, q, a, b, tol) for a, b in
                       zip(outline, np.roll(outline, -1, axis=0))):
                    return blocker
        return None


class _SegmentGrowthSpace(GrowthSpace):
    """Use actual exposed segments when some boundaries are oblique."""

    def __init__(self, domain, policy):
        self.tol = policy.absolute
        self.owners = (domain.boundary_index, *domain.hole_boundary_indices)
        self.corners = [np.asarray(loop, dtype=float) for loop in (domain.outer_outline, *domain.holes)]
        self.edges = np.concatenate([np.stack((loop, np.roll(loop, -1, axis=0)), axis=1)
                                     for loop in self.corners])
        self._index_segments()

    def _index_segments(self):
        self.oblique = self.edges[np.all(self.edges[:, 0] != self.edges[:, 1], axis=1)]
        # Along a chain of collinear edges the same support blocks every ray.
        # At a turn a perpendicular or oblique edge provides the event station.
        self.events = []
        for axis in (0, 1):
            fixed = self.edges[:, 0, axis] == self.edges[:, 1, axis]
            self.events.append(np.union1d(self.edges[fixed, 0, axis], self.oblique[:, :, axis]))

    def _stations(self, tangent, support, normal, levels):
        """On a sloping obstacle guide visibility can change between its vertices."""
        events = self.events[tangent]
        if not len(self.oblique) or not levels:
            return events
        axis = 1 - tangent
        p, q = self.oblique[:, 0], self.oblique[:, 1]
        lengths = q[:, axis] - p[:, axis]
        extra = []
        for offset in levels | {0.}:
            level = support + normal * (offset + self.tol)
            crosses = (p[:, axis] > level) != (q[:, axis] > level)
            fraction = (level - p[crosses, axis]) / lengths[crosses]
            extra.extend(p[crosses, tangent] + fraction * (q[crosses, tangent] - p[crosses, tangent]))
        return np.union1d(events, extra)

    def _clearance(self, axis, sign, support, station, occupied):
        del occupied
        tangent = 1 - axis
        first, last = self.edges[:, 0], self.edges[:, 1]
        crosses = (first[:, tangent] > station) != (last[:, tangent] > station)
        p, q = first[crosses], last[crosses]
        t = (station - p[:, tangent]) / (q[:, tangent] - p[:, tangent])
        offsets = sign * ((p[:, axis] - support) + t * (q[:, axis] - p[:, axis]))
        return offsets[offsets > self.tol].min(initial=np.inf)


class _MeshGrowthSpace(_SegmentGrowthSpace):
    """Standalone layers may have an open exterior and arbitrary foreign components."""

    def __init__(self, mesh, source_ids, target_ids, policy):
        self.tol = policy.absolute
        source_ids = np.asarray(source_ids, dtype=np.int64)
        original = old_edge_keys(mesh.elements, {}, boundary_only=True)
        source = np.sort(np.stack((source_ids, np.roll(source_ids, -1)), axis=1), axis=1)
        order = np.lexsort((source[:, 1], source[:, 0]))
        self.foreign = ~edge_membership(original, source[order])
        self.edge_ids = original
        if target_ids is not None:
            ids = np.asarray(target_ids)
            walls = np.stack((ids, np.roll(ids, -1)), axis=1)
            self.edge_ids = np.concatenate((original, walls))
        self.edges = mesh.nodes[self.edge_ids, :2]
        self._index_segments()

    def repair_blocker(self, polygon, mouth, owner):
        del owner
        polygon, mouth = np.asarray(polygon), np.asarray(mouth)
        origin = polygon[0]
        scale = float(np.max(np.ptp(polygon, axis=0)))
        footprint = (polygon - origin) / scale
        path = (mouth - origin) / scale
        tol = self.tol / scale
        low, high = polygon.min(axis=0) - self.tol, polygon.max(axis=0) + self.tol
        overlaps = (self.edges.max(axis=1) >= low).all(axis=1) & (self.edges.min(axis=1) <= high).all(axis=1)
        foreign_count = len(self.foreign)
        relevant = np.concatenate((self.foreign, np.ones(len(self.edges) - foreign_count, dtype=bool)))
        for i in np.flatnonzero(overlaps & relevant):
            a, b = (self.edges[i] - origin) / scale
            if (point_location(a, footprint, tol) >= 0 or point_location(b, footprint, tol) >= 0
                    or any(segment_contacts(p, q, a, b, tol) for p, q in zip(path, path[1:]))):
                return {"kind": "seed" if i < foreign_count else "wall", "boundary_index": None,
                        "edge": list(map(int, self.edge_ids[i]))}
        return None
