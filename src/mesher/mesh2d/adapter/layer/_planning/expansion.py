"""Select finite guides for advancing sides and their shared convex corners."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from .._geometry import cross
from .._pattern_index import record_work
from .source import _fail


def _guide_in_range(ordinates, origin, sign, size, ratio, *, inclusive):
    """Compare world midline separation with a physical reach or skip threshold."""
    first, last = (sign * (float(a) - float(b)) for a, b in zip(ordinates, origin))
    gap = .5 * first + .5 * last
    limit = size * ratio
    if math.isfinite(gap) and math.isfinite(limit):
        error = 8 * math.ulp(max(abs(first), abs(last), limit))
        if abs(gap - limit) > error:
            return gap < limit
    # Resolve equality and products outside float range from the original inputs.
    delta = sum((Fraction(float(a)) - Fraction(float(b))
                 for a, b in zip(ordinates, origin)), Fraction())
    distance = sign * delta
    cutoff = 2 * Fraction(size) * Fraction(ratio)
    return distance <= cutoff if inclusive else distance < cutoff


def _world_side(data, edge):
    normal = data["normals"][edge]
    axis = int(np.argmax(np.abs(normal)))
    sign = int(normal[axis])
    ends = data["chains"][edge][[0, -1]] * data["scale"] + data["origin"]
    # A near-axis chain can have its extreme support at an interior node.
    ends[:, axis] = sign * data["world_source_supports"][edge]
    return ends, sign


class Advance(NamedTuple):
    distance: float
    snapped: int | None
    bands: list[float]


class _EdgeSearch:
    """Direct candidates are unconditional. Corner candidates need a transverse reach."""

    def __init__(self, data, edge):
        self.data = data
        self.edge = edge
        self.ends, self.sign = _world_side(data, edge)
        normal = data["normals"][edge]
        self.axis = int(np.argmax(np.abs(normal)))
        self.support = float(np.max(data["chains"][edge] @ normal))
        self.world_support = self.sign * data["world_source_supports"][edge]
        self.direct = set()
        self.witnesses = {}
        self.geometry = {}

    def guide(self, index):
        if index not in self.geometry:
            pattern = self.data["pattern_records"][index]
            self.geometry[index] = (self.sign * pattern.support - self.support,
                                    pattern.lo, pattern.hi, int(index))
        return self.geometry[index]

    def collect_direct(self, reach, initial):
        data = self.data
        index = data["pattern_records"].index
        if not len(index):
            return
        if initial and data.get("visible_pattern_ids") is not None:
            ids = data["visible_pattern_ids"][self.edge]
        else:
            skip = data["world_h"] * data.get("min_expand_ratio", 0.)
            space = data.get("growth_space")
            if space is None:
                ids = index.outward(*self.ends, self.sign, reach, skip, data["tolerance"].absolute)
            else:
                ids = space.visible_pattern_ids(*self.ends, self.sign, index, reach=reach,
                                                skip=skip, occupied=data.get("occupied"))
        tangent = 1 - self.axis
        lo, hi = sorted(self.data["chains"][self.edge][[0, -1], tangent])
        for j in ids:
            offset, begin, end, j = self.guide(j)
            tol = data["tol"]
            if offset > tol and (data.get("visible_pattern_ids") is not None or
                                (end >= lo - tol and begin <= hi + tol)):
                self.direct.add(j)

    def eligible(self, distances, extra=0.):
        return self.direct.union(j for j, contacts in self.witnesses.items()
                                 if any(distances[i] >= minimum + extra for i, minimum in contacts.items()))

    def select(self, ids, *, optional=False, boundary_tips=()):
        """Apply the same exact world-space reach and skip tests to every support."""
        data = self.data
        origin = (self.world_support, self.world_support)
        floor = data.get("min_expand_ratio", 0.)
        baseline = data["expand_h"]
        distance = baseline
        bands = []
        for offset, _, _, j in sorted(self.guide(j) for j in ids):
            if j in boundary_tips or (bands and offset - bands[-1] <= data["tol"]):
                continue
            guide = data["world_patterns"][j, :, self.axis]
            if not _guide_in_range(guide, origin, self.sign, data["world_expand_h"],
                                   data["ratio"], inclusive=True):
                continue
            if floor and _guide_in_range(guide, origin, self.sign, data["world_h"], floor,
                                         inclusive=False):
                bands.append(offset)
                origin = guide
                distance = offset + baseline
            else:
                # A mutually incompatible attraction beyond the nominal step
                # may be declined if no fully snapped configuration exists.
                if optional and j not in self.direct and offset > distance:
                    continue
                return Advance(offset, j, bands)
        return Advance(distance, None, bands)

    def choices(self, distances, allow_fallback):
        ids = self.eligible(distances)
        selected = self.select(ids)
        yield selected
        if allow_fallback:
            # In a conflicting layout the transverse side can own a guide's
            # tip if the entire finite segment lies beyond that side.
            tips = ids - self.eligible(distances, 2 * self.data["tol"])
            fallback = self.select(ids, optional=True, boundary_tips=tips)
            if fallback.distance != selected.distance:
                yield fallback

    def possible_distances(self):
        # A side ends on a guide, or one baseline past its last skip (or source).
        # Enumerating these supports avoids taking the product of the finite
        # endpoints seen at opposite corners of a long side.
        if not self.witnesses:
            return [self.select(self.direct).distance]
        offsets = sorted({self.guide(j)[0] for j in self.direct.union(self.witnesses)})
        baseline = self.data["expand_h"]
        fallbacks = [baseline]
        if self.data.get("min_expand_ratio"):
            fallbacks.extend(d + baseline for d in offsets)
        return list(dict.fromkeys([*offsets, *fallbacks]))


def _corner_candidates(data, searches, a, b, horizons):
    """Query the shared outward quadrant, keeping a finite tangential witness."""
    frame = data["pattern_records"]
    corner = np.empty(2)
    far = np.empty(2)
    for i in (a, b):
        edge = searches[i]
        corner[edge.axis] = edge.world_support
        far[edge.axis] = edge.world_support + edge.sign * horizons[i]
    space = data.get("growth_space")
    tol = data["tolerance"].absolute
    for j in frame.index.query(np.minimum(corner, far), np.maximum(corner, far), frame.padding):
        pattern = frame[j]
        i, other = (a, b) if pattern.axis == searches[b].axis else (b, a)
        edge, neighbor = searches[i], searches[other]
        offset, lo, hi, j = edge.guide(j)
        if j in edge.direct or other in edge.witnesses.get(j, {}) or offset <= data["tol"]:
            continue
        near, end = sorted((neighbor.sign * lo - neighbor.support,
                            neighbor.sign * hi - neighbor.support))
        # An occluded straight projection can still have a visible overhang.
        near = max(0., near)
        if end <= data["tol"] or near * data["scale"] > horizons[other] + tol:
            continue
        minimum = max(0., near - data["tol"])
        if space is not None:
            record_work("corner_visibility_tests")
            minimum_world = space.corner_reach(
                corner, pattern.axis, neighbor.sign, edge.sign, offset * data["scale"],
                near * data["scale"], min(end * data["scale"], horizons[other]),
                data.get("occupied"))
            if minimum_world is None:
                continue
            minimum = minimum_world / data["scale"]
        edge.witnesses.setdefault(j, {})[other] = minimum


def _coupled_components(searches, optimistic):
    """Walk each group of sides whose finite corner guides depend on one another."""
    neighbors = [set() for _ in searches]
    for i, edge in enumerate(searches):
        for contacts in edge.witnesses.values():
            for j in contacts:
                neighbors[i].add(j)
                neighbors[j].add(i)

    def priority(i):
        edge = searches[i]
        return (optimistic[i].distance, edge.axis, edge.world_support, *edge.ends.min(axis=0))

    remaining = {i for i, others in enumerate(neighbors) if others}
    for first in sorted(remaining, key=priority):
        if first not in remaining:
            continue
        walk = [first]
        remaining.remove(first)
        for i in walk:
            new = neighbors[i] & remaining
            walk.extend(sorted(new, key=priority))
            remaining.difference_update(new)
        yield walk


def _compatible_advances(searches, walk, allow_fallback):
    """Try only witnessed side supports and prune as soon as their neighbors are known."""
    # At this depth the side and all of its witnesses have assigned supports.
    ready = [[] for _ in walk]
    positions = {i: depth for depth, i in enumerate(walk)}
    domains = {}
    for i in walk:
        last = max((positions[j] for contacts in searches[i].witnesses.values() for j in contacts),
                   default=-1)
        ready[max(last, positions[i])].append(i)
        if last > positions[i]:
            domains[i] = searches[i].possible_distances()

    distances, chosen = {}, {}
    def candidates(i):
        if i in domains:
            return iter(domains[i])
        return (a.distance for a in searches[i].choices(distances, allow_fallback))

    stack = [candidates(walk[0])]
    while stack:
        depth = len(stack) - 1
        distance = next(stack[-1], None)
        if distance is None:
            stack.pop()
            continue
        distances[walk[depth]] = distance
        for i in ready[depth]:
            match = next((a for a in searches[i].choices(distances, allow_fallback)
                          if a.distance == distances[i]), None)
            if match is None:
                break
            chosen[i] = match
        else:
            if len(stack) == len(walk):
                return chosen
            stack.append(candidates(walk[depth + 1]))
    return None


def _resolve(searches, optimistic):
    """An L can support both sides at once. Separate segments must each meet the final front."""
    distances = [a.distance for a in optimistic]
    actual = [edge.select(edge.eligible(distances)) for edge in searches]
    incompatible = {i for i, a in enumerate(actual) if a.distance != distances[i]}
    if incompatible:
        for walk in _coupled_components(searches, optimistic):
            if incompatible.isdisjoint(walk):
                continue
            chosen = _compatible_advances(searches, walk, allow_fallback=False)
            if chosen is None:
                chosen = _compatible_advances(searches, walk, allow_fallback=True)
            if chosen is None:
                _fail("no mutually reachable finite corner guides define a front",
                      "unsupported_pattern_layout", stage="expansion", source_edges=walk,
                      pattern_ids=sorted({j for i in walk for j in searches[i].witnesses}))
            for i, advance in chosen.items():
                actual[i] = advance
    return actual


def _expansion_distances(data, corner_pairs=None):
    """Plan each support using its straight projection and adjacent convex corners."""
    floor = data.get("min_expand_ratio", 0.)
    if not math.isfinite(floor * data["h"]) or not math.isfinite(floor * data["world_h"]):
        _fail("minimum expansion width exceeds the coordinate range", "numeric_range_exceeded",
              parameter="min_expand_ratio", stage="expansion")
    searches = [_EdgeSearch(data, i) for i in range(len(data["chains"]))]
    reach = max(data.get("target_reach", 0.), data["world_expand_h"] * data["ratio"])
    horizons = [reach] * len(searches)
    if corner_pairs is None:
        directions = data["directions"]
        corner_pairs = [((i - 1) % len(searches), i) for i in range(len(searches))
                        if cross(directions[i - 1], directions[i]) < 0]
    old_horizons = None
    while True:
        for i, edge in enumerate(searches):
            if old_horizons is None or horizons[i] > old_horizons[i]:
                edge.collect_direct(horizons[i], old_horizons is None)
        if data["pattern_records"]:
            for a, b in corner_pairs:
                if old_horizons is None or any(horizons[i] > old_horizons[i] for i in (a, b)):
                    _corner_candidates(data, searches, a, b, horizons)
        optimistic = [s.select(s.direct.union(s.witnesses)) for s in searches]
        old_horizons = horizons
        horizons = [max(old, bands[-1] * data["scale"] + reach) if bands else old
                    for old, (_, _, bands) in zip(old_horizons, optimistic)]
        if horizons == old_horizons:
            break
    choices = _resolve(searches, optimistic) if any(s.witnesses for s in searches) else optimistic
    distances = [a.distance for a in choices]
    offsets = []
    corner_ids = []
    for edge, advance in zip(searches, choices):
        ids = edge.eligible(distances)
        # Retain the actual corner decisions for contact-mask replay. Feeding
        # every provisional guide back in would reinstate a rejected attraction.
        band_offsets = set(advance.bands)
        corner_ids.append({j for j in ids - edge.direct
                           if j == advance.snapped or edge.guide(j)[0] in band_offsets})
        unique = []
        for d in sorted(edge.guide(j)[0] for j in ids):
            if not unique or d - unique[-1] > data["tol"]:
                unique.append(d)
        offsets.append(unique)
    supports = [s.support + d for s, d in zip(searches, distances)]
    data.update(expansion=distances, snapped=[j for _, j, _ in choices], supports=supports,
                narrow_bands=[bands for _, _, bands in choices], edge_guide_offsets=offsets,
                corner_pattern_ids=corner_ids, expansion_search_widths=horizons)
    return supports
