"""Follow a short exposed step's two neighbouring supports into the next interface."""
from __future__ import annotations

import numpy as np

from ._contact import Side, _advance
from ._full_geometry import full_expand_size


class BandProjection:
    def __init__(self, space, patterns, size, ratio, floor, policy):
        self.space, self.patterns = space, patterns
        self.size, self.ratio, self.floor, self.policy = size, ratio, floor, policy
        self.cache = {}

    def _front(self, axis, sign, support, limits, tip, inward):
        """Advance this logical side at the slab immediately inside its endpoint."""
        values = limits if sign == (1 if axis == 0 else -1) else limits[::-1]
        points = np.full((2, 2), support)
        points[:, axis] = values
        side = Side(tuple(points[0]), tuple(points[1]), 0)
        if side not in self.cache:
            sweeps, _ = _advance([side], self.size, self.patterns, self.ratio, self.floor,
                                 self.policy, self.space, None)
            spans = self.space.intervals(*points, sign, self.patterns, reach=full_expand_size(self.size)*self.ratio,
                                         skip=self.size*self.floor, preserve_partitions=True)
            self.cache[side] = sweeps, spans
        sweeps, spans = self.cache[side]
        # At a station shared by two visibility slabs use the one continuing
        # *along* the chosen face; a wall notch can block the other slab.
        toward = np.nextafter(tip, np.inf if inward > 0 else -np.inf)
        span = next((r for r in spans if r.lo <= toward <= r.hi), None)
        if span is None:
            return support
        station = span.lo + (span.hi-span.lo)*.5
        for sweep in sweeps:
            if sweep.bounds[axis] <= station <= sweep.bounds[axis+2]:
                normal = 1-axis
                planned = sweep.bounds[normal+2] if sign > 0 else sweep.bounds[normal]
                return support + sign*min(abs(planned-support), span.clearance)
        return support

    def trace(self, layout, sources):
        """Record the separation of both actual growth supports at their next front."""
        records = []
        for side, k, corner, corner_id, pitch in layout.band_checks:
            ends = np.array(layout.caps[k])
            across = int(np.argmax(np.abs(ends[1]-ends[0])))
            tangent, sign = 1-across, (-1 if k == 0 else 1)
            opposite = next((r for r in sources[side] if r.axis == across and corner_id in
                             (r.nodes[0], r.nodes[-1])), None)
            cap_points = [*ends]
            # The cap and any adjoining outward-facing span form one logical
            # side, including when a finite guide reaches only the continuation.
            at = 0 if k == 0 else -1
            for j, ids in enumerate((layout.left_ids, layout.right_ids)):
                for r in sources[j]:
                    if r.axis == across and r.normal == sign and ids[at] in (r.nodes[0], r.nodes[-1]):
                        cap_points.extend(r.points[[0, -1]])
            cap_points = np.asarray(cap_points)
            support = sign*np.max(sign*cap_points[:, tangent])
            limits = (cap_points[:, across].min(), cap_points[:, across].max())
            tip = ends[side, across]
            cap_front = self._front(across, sign, support, limits, tip, ends[1-side, across]-tip)
            other_tip = corner[across]
            if opposite is None:
                # A clipped material run can end directly on a fixed wall.
                corner_front = corner[tangent]
            else:
                bounds = sorted(opposite.points[[0,-1], across])
                other_end = opposite.points[-1] if opposite.nodes[0] == corner_id else opposite.points[0]
                inward = other_end[across] - other_tip
                corner_front = self._front(across, opposite.normal, corner[tangent], bounds, other_tip, inward)
            source_gap = sign*(corner[tangent]-ends[side, tangent])
            separation = sign*(corner_front-cap_front)
            tol = self.policy.absolute
            records.append(dict(corner=tuple(corner), cap=tuple(ends[side]), local_pitch=float(pitch),
                                source_separation=float(source_gap), front_separation=float(separation),
                                corner_front=float(corner_front), cap_front=float(cap_front),
                                persists=bool(tol < separation < pitch - tol)))
        layout.band_projection = tuple(records)
        layout.narrow_band = any(r['persists'] for r in records)
