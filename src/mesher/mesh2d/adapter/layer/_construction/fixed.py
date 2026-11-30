"""Local, order-preserving correspondences between two prescribed node chains."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import inf

import numpy as np

from ..._quality import SHAPE_EPS, quad_shape
from .._limits import ElementLimitExceeded, section_element_lower_bound
from .strip import _frame, build_strip


def rematch_allowance(quad_count):
    """Allow one pair of opposite 1:3 transitions even in a very small strip."""
    return max(4, 15 * quad_count // 100)


def _interior_pairs(patch):
    """All actual full-height edges, including those inside a transition unit."""
    inner = np.full(len(patch.nodes), -1, dtype=int)
    outer = inner.copy()
    inner[patch.source_ids] = np.arange(len(patch.source_ids))
    outer[patch.outer_ids] = np.arange(len(patch.outer_ids))
    a = patch.quads.ravel()
    b = np.roll(patch.quads, -1, axis=1).ravel()
    # Interior edges occur in both directions in the conforming CCW mesh.
    i, j = inner[a], outer[b]
    valid = ((i >= 0) & (j >= 0) & ((i != 0) | (j != 0))
             & ((i != len(patch.source_ids) - 1) | (j != len(patch.outer_ids) - 1)))
    return i[valid], j[valid]


def _offsets(source, outer, i, j, tol):
    return np.abs(source[i, 0] - outer[j, 0]) / np.maximum(np.abs(source[i, 1] - outer[j, 1]), tol)


def _projection_nodes(a, b, parity):
    """Closest admissible stations on either side of a normal projection."""
    stations = np.arange(1, len(a) - 1)
    index = np.searchsorted(b, a[stations])
    upper = index + ((parity - index - stations) % 2)
    result = []
    for step in (-4, -2, 0, 2):
        opposite = upper + step
        valid = (opposite > 0) & (opposite < len(b) - 1)
        result.extend(zip(stations[valid].tolist(), opposite[valid].tolist()))
    return result


def _candidate_graph(s, o, baseline, left, tol):
    """Search a sparse DAG of projections from both rows and the incumbent cuts.

    Each interior cut has fixed prefix parity. A unit can advance one or two
    intervals on either side and an arbitrary distance on the other side.
    """
    parity = len(left) % 2
    sx, ox = s[:, 0], o[:, 0]
    nodes = set(_projection_nodes(sx, ox, parity))
    nodes.update((i, j) for j, i in _projection_nodes(ox, sx, parity))
    nodes.update(baseline)
    nodes = sorted(nodes)
    index = {pair: k for k, pair in enumerate(nodes)}
    by_i, by_j = defaultdict(list), defaultdict(list)
    for i, j in nodes:
        by_i[i].append(j)
        by_j[j].append(i)
    def forward(axis, opposite, groups, *, reverse):
        # A row near a large pitch change can contain many inverse projections.
        # Keep bounded neighborhoods at both the projection and the 1:1 step.
        projected = np.searchsorted(opposite, axis)
        for k, pair in enumerate(nodes[:-1]):
            i, j = pair[::-1] if reverse else pair
            for ni in range(i + 1, min(len(axis), i + 3)):
                targets = groups.get(ni, ())
                if len(targets) > 8:
                    p = bisect_left(targets, projected[ni])
                    q = bisect_left(targets, j + ni - i)
                    targets = targets[max(0, p - 2):p + 2] + targets[max(0, q - 2):q + 2]
                for nj in targets:
                    if nj > j:
                        end = (nj, ni) if reverse else (ni, nj)
                        yield k, index[end]

    edges = set(forward(sx, ox, by_i, reverse=False))
    edges.update(forward(ox, sx, by_j, reverse=True))
    edges.update((index[a], index[b]) for a, b in zip(baseline, baseline[1:]))
    pairs = np.asarray(nodes)
    shear = _offsets(s, o, *pairs.T, tol)
    shear[[0, -1]] = 0.
    incoming = [[] for _ in nodes]
    for a, b in sorted(edges):
        i, j = nodes[a]
        ni, nj = nodes[b]
        di, dj = ni - i, nj - j
        # A 2:2 produces two direct cells with a real middle connector.
        # Represent that connector explicitly in the score.
        mid = 0.
        if di == dj == 2:
            mid = abs(sx[i + 1] - ox[j + 1]) / max(abs(s[i + 1, 1] - o[j + 1, 1]), tol)
        peak = max(shear[b], mid)
        error = (di + dj) * (shear[a] ** 2 + shear[b] ** 2 + 2 * mid ** 2) / 4
        # For the 1:k template each two unmatched intervals add two interior
        # nodes. Other templates and split ends are estimated, then built.
        excess = abs(di - dj) + int(min(di, dj) == 2 and di != dj)
        incoming[b].append((a, peak, error, excess))

    peaks = [inf] * len(nodes)
    peaks[0] = 0.
    for b, options in enumerate(incoming[1:], 1):
        peaks[b] = min((max(peaks[a], peak) for a, peak, _, _ in options), default=inf)
    return nodes, incoming, peaks[-1]


def _cheapest_path(nodes, incoming, bound):
    """Minimize estimated interior nodes, then integrated shear at a fixed peak."""
    costs = [(inf, inf, 0)] * len(nodes)
    costs[0] = (0, 0., 0)
    previous = [-1] * len(nodes)
    for b, options in enumerate(incoming[1:], 1):
        for a, peak, error, excess in options:
            if peak > bound:
                continue
            count, total, cuts = costs[a]
            if count == inf:
                continue
            candidate = (count + excess, total + error, cuts - 1)
            if candidate < costs[b]:
                costs[b], previous[b] = candidate, a
    path = []
    b = len(nodes) - 1
    while b >= 0:
        path.append(nodes[b])
        b = previous[b]
    return costs[-1][0], path[::-1]


def rematch_needed(patch, tol):
    """Skip layouts whose bridge endpoints already use locally nearest legal stations."""
    if min(len(patch.source_ids), len(patch.outer_ids)) <= 2:
        return False
    s, o = _frame(patch.nodes[patch.source_ids], patch.nodes[patch.outer_ids])
    if np.array_equal(s[:, 0], o[:, 0]):
        return False
    i, j = _interior_pairs(patch)
    if not len(i):
        # An isolated transition with two multi-segment rows may still admit
        # a full-height correspondence.
        return True
    delta = np.abs(s[i, 0] - o[j, 0])
    for k, chain, other in ((i, s, o[j, 0]), (j, o, s[i, 0])):
        for step in (-2, 2):
            candidate = k + step
            valid = (candidate > 0) & (candidate < len(chain) - 1)
            if np.any(np.abs(chain[candidate[valid], 0] - other[valid]) + tol < delta[valid]):
                return True
    return False


def patch_min_scaled_jacobian(patch):
    """Least corner scaled Jacobian over every constructed Quad4."""
    return float(quad_shape(patch.nodes[patch.quads, :2])[1].min())


def _bridge_score(patch, s, o, tol):
    i, j = _interior_pairs(patch)
    if not len(i):
        return (inf, inf, patch.quality, len(patch.quads))
    offsets = _offsets(s, o, i, j, tol)
    peak, mean = float(offsets.max()), float(np.mean(offsets ** 2))
    patch.diagnostics.update(fixed_bridge_angle=float(np.degrees(np.arctan(peak))),
                             fixed_bridge_mean_squared_shear=mean)
    return peak, mean, patch.quality, len(patch.quads)


def local_fixed_patch(source, outer, left, right, old, size_error, tol, cache, stats, budget,
                      *, max_peak=inf):
    """Build a bounded alternative, preserving input vertices and unit feasibility."""
    s, o = _frame(source, outer)
    nodes, incoming, peak = _candidate_graph(s, o, old, left, tol)
    stats["fixed_pair_states"] = stats.get("fixed_pair_states", 0) + len(nodes)
    if peak > max_peak:
        return None
    # Euler's boundary term for a quadrangulated disk is constant here.
    boundary_cost = section_element_lower_bound(len(s) - 1, len(o) - 1, len(left), len(right))
    allowance = inf if budget is None else budget - boundary_cost
    for _ in range(2):
        cost, path = _cheapest_path(nodes, incoming, peak)
        if cost > allowance:
            lo, hi = peak, max_peak
            cost, path = _cheapest_path(nodes, incoming, hi)
            if cost > allowance:
                break
            # A recovery without an incumbent only needs an affordable path.
            if hi < inf:
                for _ in range(6):
                    trial = (lo + hi) / 2
                    estimate, candidate = _cheapest_path(nodes, incoming, trial)
                    if estimate <= allowance:
                        hi, cost, path = trial, estimate, candidate
                    else:
                        lo = trial
        if path == old or len(path) < 2:
            break
        try:
            stats["outer_count_attempts"] += 1
            return build_strip(source, outer, left, right, path, size_error, tol,
                               cache=cache, stats=stats, max_added_elements=budget)
        except ElementLimitExceeded as error:
            # A split end or a repair can cost more than its estimate.
            # Retry with the measured overrun deducted from the allowance.
            allowance = min(cost - 1, allowance - (error.context["required_elements"] - budget))
        except ValueError:
            # An optional unit may be unrepresentable in this coordinate frame.
            break
    return None


def rematch_fixed(patch, tol, cache, stats, budget):
    """Compare constructible local paths against the incumbent with the same seams."""
    source, outer, left, right = (patch.nodes[ids] for ids in
                                  (patch.source_ids, patch.outer_ids, patch.left_ids, patch.right_ids))
    s, o = _frame(source, outer)
    incumbent = _bridge_score(patch, s, o, tol)
    old = [(0, 0), *map(tuple, patch.diagnostics["internal_cuts"]), (len(s) - 1, len(o) - 1)]
    proposal = local_fixed_patch(source, outer, left, right, old, patch.size_error, tol,
                                 cache, stats, budget, max_peak=incumbent[0])
    if (proposal is not None and _bridge_score(proposal, s, o, tol) < incumbent
            and patch_min_scaled_jacobian(proposal) >= patch_min_scaled_jacobian(patch) - SHAPE_EPS):
        proposal.diagnostics["size_band_active"] = False
        return proposal
    return patch
