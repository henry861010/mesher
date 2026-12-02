"""Local 1-to-3 transitions around a finite hard guide in a paired strip."""
from __future__ import annotations

import numpy as np

from ..model import Mesh2D
from ._constrained import ConstrainedRegion
from ._quality import PREFERRED_JOIN_ASPECT
from .layer._limits import check_element_limit


def _transition(base, ceiling, axis, node):
    """Fill a four-sided slab with one base edge and three prescribed upper edges.

    Each long frozen lip receives one quad. An inner hexagon lets the two
    extra ceiling vertices terminate inside this slab without splitting any
    supplied edge. Its two quads share the chord between the side vertices.
    """
    normal = 1 - axis
    positions = ceiling[:, normal]
    span = positions[-1] - positions[0]
    stations = (positions - positions[0]) / span
    inner_columns = np.array([.15, .85, .85, .1+.8*stations[2], .1+.8*stations[1], .15])
    # The two upper inner vertices lie higher than the side vertices so
    # their straight boundary counterparts have strictly convex neighbours.
    depth = np.array([.4, .4, .68, .82, .82, .68])
    inner = np.empty((6, 2))
    inner[:, normal] = positions[0] + span*inner_columns
    top = np.interp(inner_columns, stations, ceiling[:, axis] - base[0, axis])
    inner[:, axis] = base[0, axis] + depth*top
    outer = [node(p) for p in (*base, *ceiling[::-1])]
    ring = [node(p) for p in inner]
    quads = [[outer[i-1], outer[i], ring[i], ring[i-1]] for i in range(6)]
    quads.extend(([ring[i] for i in (0, 1, 2, 5)], [ring[i] for i in (5, 2, 3, 4)]))
    return quads


def finite_guide_strip(layout, lines, axis, tol, cap, limit):
    """Keep paired rows outside isolated guides, without projecting their tips outward."""
    left, right = layout.left, layout.right
    if (layout.shape not in ('rectangle', 'slid_rectangle') or cap < 3
            or len(left) != len(right) or not np.array_equal(left[:, axis], right[:, axis])):
        return
    stations, normal = left[:, axis], 1 - axis
    lower, upper = left[0, normal], right[0, normal]
    regions = {}
    for line in lines:
        # The ordinary constrained planner handles guides that enter a lip or
        # a free cap. This template consumes only wholly interior segments.
        if (line[:, normal].max() < lower - tol or line[:, normal].min() > upper + tol
                or line[:, axis].max() < stations[0] - tol or line[:, axis].min() > stations[-1] + tol):
            continue
        if (line[:, normal].min() <= lower+tol or line[:, normal].max() >= upper-tol):
            return
        begin, end = sorted(line[:, axis])
        i, j = np.searchsorted(stations, (begin-tol, end-tol))
        if i <= 0 or j >= len(stations)-1 or stations[i] != begin or stations[j] != end:
            return
        lower_cut, upper_cut = sorted(line[:, normal])
        displacement = np.zeros(2)
        if lower_cut == upper_cut:
            # A straight guide needs one companion column for even perimeter
            # parity. Stagger it tangentially to keep the normal connections
            # long enough beside an immutable lip segment.
            split_left = lower_cut - lower <= upper - upper_cut
            interior = .5 * (lower_cut - lower if split_left else upper - upper_cut)
            slot = 0 if split_left else 1
            if split_left:
                lower_cut -= interior
            else:
                upper_cut += interior
            pitch = max(np.diff(stations[i:j+1]))
            # Leave room for rounding the new world coordinate back onto
            # a translated support at the preferred aspect ratio.
            resolution = max(np.abs(np.spacing(stations[i:j+1])).max(), abs(np.spacing(lower)), abs(np.spacing(upper)))
            minimum = pitch / PREFERRED_JOIN_ASPECT + 4*resolution
            displacement[slot] = np.sqrt(max(0., (minimum-interior)*(minimum+interior)))
        elif i != j:
            return
        if min(lower_cut-lower, upper_cut-lower_cut, upper-upper_cut) <= tol:
            return
        if i-1 in regions:
            return
        regions[i-1] = j+1, lower_cut, upper_cut, displacement
    intervals = sorted((start, values[0]) for start, values in regions.items())
    if not intervals or any(b[0] < a[1] for a, b in zip(intervals, intervals[1:])):
        return

    # Every participating row is charged before allocating the local mesh.
    count = len(stations)-1 + sum(14+2*(end-start-2) for start, (end, *_) in regions.items())
    check_element_limit(count, limit, stage='finite_guide_strip')
    points, lookup, cells = [], {}, []

    def node(p):
        key = tuple(p)
        if key not in lookup:
            lookup[key] = len(points)
            points.append(p)
        return lookup[key]

    i = 0
    while i < len(stations)-1:
        if i not in regions:
            cells.append([node(left[i]), node(right[i]), node(right[i+1]), node(left[i+1])])
            i += 1
            continue
        end, a, b, displacement = regions[i]
        rows = []
        for k in range(i+1, end):
            row = np.repeat(left[k:k+1], 4, axis=0)
            row[-1] = right[k]
            row[1:3, normal] = a, b
            row[1:3, axis] += displacement
            rows.append(row)
        cells.extend(_transition(np.stack((left[i], right[i])), rows[0], axis, node))
        for first, second in zip(rows, rows[1:]):
            cells.extend([node(first[j]), node(first[j+1]), node(second[j+1]), node(second[j])]
                         for j in range(3))
        descending = _transition(np.stack((left[end], right[end])), rows[-1], axis, node)
        cells.extend(q[::-1] for q in descending)
        i = end
    cells = np.array(cells) if axis == 1 else np.asarray(cells)[:, ::-1]
    xy = np.asarray(points)[cells]
    d1, d2 = xy[:, 2] - xy[:, 0], xy[:, 3] - xy[:, 1]
    if np.any(d1[:, 0]*d2[:, 1] <= d1[:, 1]*d2[:, 0]):
        # Mesh2D normalizes winding; a cap folded by a staggered station
        # must be rejected here, before that normalization could hide it.
        return
    outline = np.array([node(p) for p in (*left, *right[::-1])])
    return ConstrainedRegion(Mesh2D(points, cells), outline, [], {})
