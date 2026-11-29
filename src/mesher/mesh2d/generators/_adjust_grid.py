"""Conforming opposite-edge subdivisions of a mapped rectangular partition."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from ...tolerance import subdivision_count
from ..model import Mesh2D
from ._adjust_boundary import BoundaryConflict
from ._adjust_tracks import AdjustmentConflict
from ._holed_grid import _fits_size, _segment_count
from .holed_rectilinear import _initial_rectangles


class Components:
    def __init__(self, size):
        self.parent = list(range(size))

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a == b:
            return False
        self.parent[b] = a
        return True


def _sorted_mesh(xy, quads):
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    nodes = xy[order]
    duplicate = np.flatnonzero(np.all(nodes[1:] == nodes[:-1], axis=1))
    if len(duplicate):
        point = nodes[duplicate[0]]
        raise AdjustmentConflict("distinct grid vertices mapped to identical coordinates", point, point)
    return Mesh2D(nodes, np.argsort(order)[quads])


def indexed_edges(quads):
    pairs = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1)
    edges, ids, count = np.unique(np.sort(pairs.reshape(-1, 2), axis=1), axis=0,
                                  return_inverse=True, return_counts=True)
    return edges, ids.reshape(-1, 4), count


def _boundary_owner(domain, a, b):
    axis = int(a[0] == b[0])
    if a[1-axis] != b[1-axis]:
        raise ValueError("grid boundary left the orthogonal outline")
    c = a[1-axis]
    lo, hi = sorted((a[axis], b[axis]))
    owner = domain.boundary_edge_owner(axis, c, lo, hi)
    if owner is None:
        raise ValueError("grid boundary does not follow the input geometry")
    return owner


def _check_connectors(layout, logical, fixed, xy, edges):
    """Verify each requested segment is an actual chain in the coarse mesh.

    Opposite-edge subdivision only splits these edges by linear interpolation.
    The same physical chain therefore survives all sizing and parity repairs.
    """
    # Logical vertex IDs are lexicographic. Each edge advances positively
    # along exactly one axis, and each vertex has at most one such successor.
    a, b = edges.T
    axis = (logical[a, 0] == logical[b, 0]).astype(np.intp)
    forward = np.full((len(logical), 2), -1, dtype=np.intp)
    forward[a, axis] = b
    anchors = {}
    for i, point in enumerate(logical):
        anchor = fixed.get(tuple(point))
        if anchor is not None:
            anchors[anchor] = i
    missing = []
    for join in layout.joins:
        axis = join.axis
        left, right = join.first, join.second
        start = (left.end, left.level)
        end = (right.start, right.level)
        i = anchors.get(start if axis == 0 else start[::-1], -1)
        stop = anchors.get(end if axis == 0 else end[::-1], -1)
        delta = right.level - left.level
        error = 8 * math.ulp(max(abs(left.level), abs(right.level), abs(delta)))
        while 0 <= i < stop:
            following = int(forward[i, axis])
            if following < 0:
                break
            p = xy[following]
            if not xy[i, axis] < p[axis] <= right.start:
                break
            t = (p[axis] - left.end) / (right.start - left.end)
            if abs(p[1-axis] - (left.level + t*delta)) > error:
                break
            i = following
        if stop < 0 or i != stop:
            missing.append(join.bounds)
    if missing:
        raise BoundaryConflict("mapped edges do not cover the selected connector", regions=missing)


class InvalidCells(ValueError):
    def __init__(self, message, cells):
        super().__init__(message)
        self.cells = cells


class ParityUnavailable(ValueError):
    def __init__(self, owners):
        super().__init__(f"no representable parity repair for boundary component {sorted(owners)}")
        self.owners = owners


class Grid:
    """Logical connectivity, physical corners and the final interval assignment."""

    def __init__(self, domain, layout, anchors, target, budget, *, physical_domain=None):
        self.rects = np.asarray(sorted(_initial_rectangles(domain, layout.cuts, budget)))
        corners = self.rects[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 2)
        logical, ids = np.unique(corners, axis=0, return_inverse=True)
        self.quads = ids.reshape(-1, 4)
        fixed = layout.fixed_nodes(anchors)
        self.xy = np.array([fixed[x, y] if (x, y) in fixed else layout.map(x, y)
                            for x, y in logical])
        if physical_domain is not None:
            # Catch folds before Mesh2D normalizes element winding. Attribute
            # failures on an extended row to the joins that moved that row.
            corners_xy = self.xy[self.quads]
            vectors = np.roll(corners_xy, -1, axis=1) - corners_xy
            following = np.roll(vectors, -1, axis=1)
            turns = vectors[..., 0] * following[..., 1] - vectors[..., 1] * following[..., 0]
            folded = ~(turns > 0).all(axis=1)
            if np.any(folded):
                regions = layout.conflict_regions(logical[self.quads[folded]])
                raise BoundaryConflict("projected coarse cells cross or collapse", regions=regions)
        self.edges, self.edge_ids, incidence = indexed_edges(self.quads)
        if physical_domain is not None:
            _check_connectors(layout, logical, fixed, self.xy, self.edges)
        bands = Components(len(self.edges))
        for a, b, c, d in self.edge_ids:
            bands.join(a, c)
            bands.join(b, d)
        _, self.band = np.unique([bands.root(i) for i in range(len(self.edges))], return_inverse=True)
        self.band = self.band.ravel()
        self.cell_bands = self.band[self.edge_ids[:, :2]]
        vectors = self.xy[self.edges[:, 1]] - self.xy[self.edges[:, 0]]
        lengths = np.hypot(vectors[:, 0], vectors[:, 1])
        band_count = int(self.band.max()) + 1
        longest = np.zeros(band_count)
        shortest = np.full(band_count, np.inf)
        np.maximum.at(longest, self.band, lengths)
        np.minimum.at(shortest, self.band, lengths)
        self.divisions = np.array([_segment_count(length, target, budget, "strip_sizing")
                                   for length in longest], dtype=np.int64)
        ends = defaultdict(list)
        for edge in np.flatnonzero(incidence == 1):
            a, b = logical[self.edges[edge]]
            owner = _boundary_owner(domain, a, b)
            if physical_domain is not None:
                p, q = self.xy[self.edges[edge]]
                try:
                    physical_owner = _boundary_owner(physical_domain, p, q)
                except ValueError:
                    physical_owner = None
                if physical_owner != owner:
                    regions = layout.conflict_regions((a, b))
                    raise BoundaryConflict("mapped boundary changed owner", regions=regions)
            ends[self.band[edge]].append(owner)
        self.ends = ends
        self.before, self.after, self.repairs = self.parity(
            self.divisions, shortest/(self.divisions + 1), domain)
        self.counts = self.divisions[self.cell_bands]
        # Python integer products cannot wrap before the allocation guard.
        self.total = sum(int(n) * int(m) for n, m in self.counts)

    def sized_aspects(self):
        """Exact worst fine-cell edge ratio per bilinear patch, in coarse space.

        Horizontal edge vectors vary only with row, vertical ones only with
        column. Cross-family extrema can thus occur in the same cell. For
        edges of the same family only consecutive rows/columns are adjacent.
        """
        p = self.xy[self.quads]
        horizontal, vertical = self.counts.T

        def family(first, last, divisions, steps):
            first = first / divisions[:, None]
            last = last / divisions[:, None]
            first_length = np.hypot(first[:, 0], first[:, 1])
            last_length = np.hypot(last[:, 0], last[:, 1])
            shortest = np.minimum(first_length, last_length)
            longest = np.maximum(first_length, last_length)
            adjacent = np.ones(len(first))
            curved = np.flatnonzero(np.any(first != last, axis=1))
            for i in curved:
                # In subdivision units the squared norm is proportional
                # to (k-center)^2 + radius^2. Evaluate neighboring integers
                # at its minimum and at the two extrema of L(k+1)/L(k).
                start = first[i]
                step = (last[i] - start) / steps[i]
                scale = max(abs(step))
                if scale == 0:
                    continue
                direction = step / scale
                origin = start / scale
                denominator = float(direction @ direction)
                center = -float(origin @ direction) / denominator
                radius = abs(origin[0]*direction[1] - origin[1]*direction[0]) / denominator
                offset = math.hypot(0.5, radius)
                count = int(steps[i])
                positions = {0, count-1}
                for at in (center, center-0.5-offset, center-0.5+offset):
                    k = math.floor(max(0, min(count-1, at)))
                    positions.update((k, min(count-1, k+1)))
                for k in positions:
                    a, b = (float(np.hypot(*(start + t*step))) for t in (k, k+1))
                    shortest[i] = min(shortest[i], a, b)
                    adjacent[i] = max(adjacent[i], max(a, b)/min(a, b))
            return shortest, longest, adjacent

        hs, hl, ha = family(p[:, 1]-p[:, 0], p[:, 2]-p[:, 3], horizontal, vertical)
        vs, vl, va = family(p[:, 3]-p[:, 0], p[:, 2]-p[:, 1], vertical, horizontal)
        return np.maximum.reduce((hl/vs, vl/hs, ha, va))

    def parity(self, divisions, next_pitch, domain):
        """Use a spanning forest of representable boundary-to-boundary strips."""
        pairs = self.cell_bands
        counts = [0] * len(domain.loops)
        graph = [[] for _ in counts]
        owners = Components(len(counts))
        cost = np.zeros(len(divisions), dtype=np.float64)
        for axis in range(2):
            np.add.at(cost, pairs[:, axis], divisions[pairs[:, 1-axis]])
        options = []
        for band, (a, b) in self.ends.items():
            counts[a] += int(divisions[band])
            counts[b] += int(divisions[band])
            if a != b and next_pitch[band] > domain.tolerance:
                options.append((cost[band], -next_pitch[band], band, a, b))
        before = counts.copy()
        repairs = []
        if any(n % 2 for n in before):
            # At equal cost connect two odd rings directly where possible.
            ordered = sorted(options, key=lambda item: (
                item[0], -(counts[item[3]] % 2 + counts[item[4]] % 2), *item[1:]))
            for _, _, band, a, b in ordered:
                if owners.join(a, b):
                    graph[a].append((b, band))
                    graph[b].append((a, band))
            seen = set()
            for root in range(len(counts)):
                if root in seen:
                    continue
                seen.add(root)
                tree = [(root, None, None)]
                for a, _, _ in tree:
                    for b, band in graph[a]:
                        if b not in seen:
                            tree.append((b, a, band))
                            seen.add(b)
                for a, parent, band in reversed(tree):
                    if counts[a] % 2:
                        if parent is None:
                            raise ParityUnavailable({owner for owner, _, _ in tree})
                        divisions[band] += 1
                        counts[a] += 1
                        counts[parent] += 1
                        repairs.append(dict(strip=int(band), boundaries=[a, parent]))
        return before, counts, repairs

    def materialize(self, budget):
        budget.check(self.total, "adjusted_subdivision")
        if np.all(self.counts == 1):
            return _sorted_mesh(self.xy, self.quads)
        edge_n = self.divisions[self.band]
        edge_starts = len(self.xy) + np.r_[0, np.cumsum(edge_n[:-1]-1)]
        interior = (self.counts[:, 0]-1) * (self.counts[:, 1]-1)
        next_node = len(self.xy) + int(np.sum(edge_n-1))
        node_count = next_node + int(interior.sum())
        if node_count > np.iinfo(np.int32).max:
            raise ValueError("requested mesh exceeds the int32 node-index capacity")
        xy = np.empty((node_count, 2))
        xy[:len(self.xy)] = self.xy
        for edge in np.flatnonzero(edge_n > 1):
            a, b = self.edges[edge]
            n = edge_n[edge]
            start = edge_starts[edge]
            t = np.arange(1, n)[:, None] / n
            xy[start:start+n-1] = self.xy[a] + t * (self.xy[b]-self.xy[a])
        elements = np.empty((self.total, 4), dtype=np.int32)
        starts = np.r_[0, np.cumsum(np.prod(self.counts, axis=1))]
        simple = np.all(self.counts == 1, axis=1)
        elements[starts[:-1][simple]] = self.quads[simple]
        for cell in np.flatnonzero(~simple):
            n, m = self.counts[cell]
            ids = np.empty((m+1, n+1), dtype=np.int32)
            for side, line in enumerate((ids[0], ids[:, -1], ids[-1, ::-1], ids[::-1, 0])):
                edge = self.edge_ids[cell, side]
                a, b = self.quads[cell, [side, (side+1) % 4]]
                line[0], line[-1] = a, b
                start = edge_starts[edge]
                middle = np.arange(start, start+len(line)-2, dtype=np.int32)
                line[1:-1] = middle if a < b else middle[::-1]
            size = interior[cell]
            if size:
                ids[1:-1, 1:-1] = np.arange(next_node, next_node+size).reshape(m-1, n-1)
                bot, top = xy[ids[0, 1:-1]], xy[ids[-1, 1:-1]]
                weights = (np.arange(1, m)/m)[:, None, None]
                xy[next_node:next_node+size] = (bot + weights*(top-bot)).reshape(-1, 2)
                next_node += size
            elements[starts[cell]:starts[cell+1]] = np.stack(
                (ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(-1, 4)
        # The coverage index and public boundary ordering use lexicographic XY.
        return _sorted_mesh(xy, elements)

    def straight_reference(self, layout, target, domain):
        """Size the unmerged strips symbolically, without expanding their product."""
        stats = {}
        affected = defaultdict(list)
        propagated = set()
        for cell, (x0, y0, x1, y1) in enumerate(self.rects):
            xm, ym = x0 + (x1-x0)/2, y0 + (y1-y0)/2
            neighbors = (layout.at(1, x0, ym), layout.at(0, y0, xm),
                         layout.at(1, x1, ym), layout.at(0, y1, xm))
            for track in neighbors:
                if track and len(track.levels) > 1:
                    affected[track].append(cell)
            for axis, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
                band = self.cell_bands[cell, axis]
                if band in stats:
                    continue
                if self.divisions[band] != subdivision_count(hi-lo, target):
                    propagated.add(band)
                track = neighbors[axis]
                levels = track.levels if track else (lo,)
                widths = np.diff((*levels, hi))
                subdivisions = np.array([subdivision_count(w, target) for w in widths])
                pitches = widths / subdivisions
                stats[band] = (int(subdivisions.sum()), pitches, widths, subdivisions)
        # A new subdivision on an opposite-edge strip can affect cells far
        # beyond the two rows incident to the connector. Charge those cells
        # to the same candidate when evaluating the final count and shape.
        if propagated:
            band_cells = defaultdict(list)
            for cell, bands in enumerate(self.cell_bands):
                for band in bands:
                    if band in propagated:
                        band_cells[band].append(cell)
            for track, cells in affected.items():
                bands = set(self.cell_bands[cells].ravel()).intersection(propagated)
                if bands:
                    extended = set(cells)
                    for band in bands:
                        extended.update(band_cells[band])
                    affected[track] = sorted(extended)
        divisions = np.array([stats[i][0] for i in range(len(stats))], dtype=np.int64)
        original = divisions.copy()
        # A baseline parity cut can choose any one of the original intervals.
        widest = np.empty(len(stats))
        for i, (_, _, widths, n) in stats.items():
            widest[i] = np.max(widths/(n+1))
        self.parity(divisions, widest, domain)
        extrema = np.empty((len(stats), 2))
        for i, (_, pitches, widths, n) in stats.items():
            if original[i] != divisions[i]:
                best = np.argmax(widths/(n+1))
                pitches = pitches.copy()
                pitches[best] = widths[best]/(n[best]+1)
            extrema[i] = pitches.min(), pitches.max()
        horizontal, vertical = self.cell_bands.T
        aspect = np.maximum(extrema[horizontal, 1]/extrema[vertical, 0],
                            extrema[vertical, 1]/extrema[horizontal, 0])
        counts = divisions[horizontal] * divisions[vertical]
        return counts, aspect, affected


def quality(mesh, domain, target):
    aspects = np.empty(mesh.element_count)
    minimum, maximum, jacobian = math.inf, 0., math.inf
    areas = []
    for start in range(0, mesh.element_count, 16384):
        xy = mesh.nodes[mesh.elements[start:start+16384], :2]
        edges = np.roll(xy, -1, axis=1) - xy
        lengths = np.hypot(edges[:, :, 0], edges[:, :, 1])
        short, long = lengths.min(axis=1), lengths.max(axis=1)
        invalid = (short <= domain.tolerance) | ~np.isfinite(long)
        if np.any(invalid):
            raise InvalidCells("adjusted edge is below geometric resolution or nonfinite",
                               start + np.flatnonzero(invalid))
        ratios = long/short
        aspects[start:start+len(xy)] = ratios
        unit = edges / lengths[:, :, None]
        following = np.roll(unit, -1, axis=1)
        turns = unit[..., 0]*following[..., 1] - unit[..., 1]*following[..., 0]
        invalid = (np.min(turns, axis=1) <= 0) | ~np.isfinite(ratios)
        if np.any(invalid):
            raise InvalidCells("nonconvex, inverted or unrepresentable adjusted Quad4",
                               start + np.flatnonzero(invalid))
        if not _fits_size(float(long.max()), target):
            raise InvalidCells("adjusted mesh exceeds target_edge_size",
                               start + np.flatnonzero(long > target))
        jacobian = min(jacobian, float(turns.min()))
        minimum, maximum = min(minimum, float(short.min())), max(maximum, float(long.max()))
        d1, d2 = xy[:, 2]-xy[:, 0], xy[:, 3]-xy[:, 1]
        areas.append(float(np.sum((d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0])/2)))
    if not math.isclose(math.fsum(areas), domain.area, rel_tol=1e-11):
        raise ValueError("adjusted mesh does not cover the domain area")
    return aspects, dict(minimum_edge_length=minimum, maximum_edge_length=maximum,
                         maximum_aspect_ratio=float(aspects.max()), minimum_scaled_jacobian=jacobian)
