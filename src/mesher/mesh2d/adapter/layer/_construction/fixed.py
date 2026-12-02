"""Search constructible unit paths on a pair of ordered LINE node chains."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import inf

import numpy as np

from .bridges import band_edges
from .._limits import section_element_lower_bound
from ..._quality import quad_shape
from .strip import _frame, strip_unit_builder


def rematch_allowance(quad_count):
    """Allow one pair of opposite 1:3 transitions even in a very small strip."""
    return max(4, 15 * quad_count // 100)


def _offsets(source, outer, i, j, tol):
    return np.abs(source[i, 0] - outer[j, 0]) / np.maximum(np.abs(source[i, 1] - outer[j, 1]), tol)


def _projection_nodes(a, b, parity, radius):
    """Closest admissible stations on either side of a normal projection."""
    stations = np.arange(1, len(a) - 1)
    index = np.searchsorted(b, a[stations])
    upper = index + ((parity - index - stations) % 2)
    result = []
    for step in range(-2 * radius, 2 * radius, 2):
        opposite = upper + step
        valid = (opposite > 0) & (opposite < len(b) - 1)
        result.extend(zip(stations[valid].tolist(), opposite[valid].tolist()))
    return result


def _candidate_graph(s, o, baseline, left, tol, cap, cut_stations, radius):
    """Search a sparse DAG of projections from both rows and the incumbent cuts.

    Each interior cut has fixed prefix parity. A unit can advance one or two
    intervals on either side and an arbitrary distance on the other side.
    """
    parity = len(left) % 2
    sx, ox = s[:, 0], o[:, 0]
    nodes = set(_projection_nodes(sx, ox, parity, radius))
    nodes.update((i, j) for j, i in _projection_nodes(ox, sx, parity, radius))
    if cut_stations is not None:
        nodes = {(i, j) for i, j in nodes if abs(cut_stations[i] - ox[j]) <= tol}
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
    shear = np.round(_offsets(s, o, *pairs.T, tol), 12)
    shear[[0, -1]] = 0.
    incoming = [[] for _ in nodes]
    for a, b in sorted(edges):
        i, j = nodes[a]
        ni, nj = nodes[b]
        di, dj = ni - i, nj - j
        if cap is not None and di > dj * cap:
            continue
        # An unsplit internal cut necessarily becomes an edge. Internal template
        # edges, failures and the true cell count are discovered on demand.
        peak = max(shear[a], shear[b])
        error = (di + dj) * (shear[a] ** 2 + shear[b] ** 2) / 2
        incoming[b].append((a, peak, error, 0))
    return nodes, incoming


def _min_peak(incoming):
    peaks = [inf] * len(incoming)
    peaks[0] = 0.
    for b, options in enumerate(incoming[1:], 1):
        peaks[b] = min((max(peaks[a], peak) for a, peak, _, _ in options), default=inf)
    return peaks[-1]


def _cheapest_path(nodes, incoming, bound, prefer_error=False):
    """Minimize estimated interior nodes, then integrated shear at a fixed peak."""
    costs = [(inf, inf, 0)] * len(nodes)
    costs[0] = (0, 0., 0)
    previous = [-1] * len(nodes)
    for b, options in enumerate(incoming[1:], 1):
        for a, peak, error, excess in options:
            if peak == inf or peak > bound:
                continue
            count, total, cuts = costs[a]
            if count == inf:
                continue
            candidate = (count + (error if prefer_error else excess),
                         total + (excess if prefer_error else error), cuts - 1)
            if candidate < costs[b]:
                costs[b], previous[b] = candidate, a
    path = []
    b = len(nodes) - 1
    while b >= 0:
        path.append(nodes[b])
        b = previous[b]
    return costs[-1][int(prefer_error)], path[::-1]


def _transition_estimate(nodes, incoming, s, o, tol):
    """Propose a low-cell path using the ordinary 1:k template as a guide.

    Estimates only order proposals. Geometry and budgets are checked on real
    cells, and the optimistic graph remains available for other templates.
    """
    guessed = [[] for _ in nodes]
    for b, row in enumerate(incoming):
        ni, nj = nodes[b]
        for a, peak, error, _ in row:
            i, j = nodes[a]
            di, dj = ni - i, nj - j
            mid = 0.
            if di == dj == 2:
                mid = abs(s[i + 1, 0] - o[j + 1, 0]) / max(abs(s[i + 1, 1] - o[j + 1, 1]), tol)
                peak = max(peak, mid)
            error = (error + (di + dj) * mid ** 2) * .5
            excess = abs(di - dj) + int(min(di, dj) == 2 and di != dj)
            guessed[b].append((a, peak, error, excess))
    return guessed


def _cost_alternatives(nodes, graph):
    """Sample the count/angle frontier at geometrically increasing cell savings."""
    peak = _min_peak(graph)
    cost, path = _cheapest_path(nodes, graph, peak)
    if cost == inf:
        return
    yield path
    if cost == 0:
        return
    cheapest, _ = _cheapest_path(nodes, graph, inf)
    levels = sorted({p for row in graph for _, p, _, _ in row if peak < p < inf})
    saved, lower = 1, 0
    while cheapest < cost and lower < len(levels):
        wanted = max(cheapest, cost - saved)
        lo, hi = lower, len(levels) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if _cheapest_path(nodes, graph, levels[mid])[0] <= wanted:
                hi = mid
            else:
                lo = mid + 1
        used, path = _cheapest_path(nodes, graph, levels[lo])
        yield path
        if used <= cheapest:
            return
        saved = max(saved * 2, cost - used + 1)
        lower = lo + 1


def _bounded_path(nodes, incoming, strategy, allowance):
    """Find an affordable path, relaxing its bottleneck only as far as needed."""
    bound = _min_peak(incoming)
    if bound == inf:
        return bound, []
    if strategy == "economy":
        bound = inf
    cost, path = _cheapest_path(nodes, incoming, bound, strategy == "alignment")
    if cost <= allowance:
        return bound, path
    levels = sorted({v for row in incoming for _, v, _, _ in row if bound <= v < inf})
    low, high = 0, len(levels)
    while low < high:
        k = (low + high) // 2
        if _cheapest_path(nodes, incoming, levels[k])[0] <= allowance:
            high = k
        else:
            low = k + 1
    if low == len(levels):
        return inf, []
    bound = levels[low]
    return bound, _cheapest_path(nodes, incoming, bound)[1]


def _measure_arc(build, a, b, end, peak, error):
    try:
        unit = build(a, b)
    except ValueError:
        return inf, inf, inf
    ns, no = b[0] - a[0], b[1] - a[1]
    # A single quad joins its source and outer edge only at the strip ends.
    extra = () if len(unit.quads) == 1 else band_edges(
        unit.nodes, unit.quads, unit.sides[0], unit.sides[2][::-1])[1]
    if len(extra):
        peak = max(peak, float(extra.max()))
        error += (ns + no) * float(np.mean(extra ** 2))
    elif a == (0, 0) and b == end:
        jac = quad_shape(unit.nodes[unit.quads, :2])[1].min()
        peak = np.sqrt(max(0., jac ** -2 - 1.))
        error = (ns + no) * peak ** 2
    excess = len(unit.quads) - section_element_lower_bound(ns, no, len(unit.sides[3]), len(unit.sides[1]))
    return round(float(peak), 12), round(float(error), 12), excess


def unit_paths(source, outer, left, right, old, size_error, tol, cache, stats, budget,
               *, assemble, cap=None, cut_stations=None, old_built=False):
    """Yield verified partitions. Validate only arcs selected by the sparse DAG.

    Each relaxation starts with a lower bound on peak and interior-node cost.
    A failed or more expensive realized arc updates the DAG for all future paths.
    """
    s, o = _frame(source, outer)
    n, m = len(s) - 1, len(o) - 1
    build = strip_unit_builder(source, outer, left, right,
                               s[:, 0] if cut_stations is None else cut_stations, o, tol,
                               cache=cache, stats=stats, cap=cap)
    base = section_element_lower_bound(n, m, len(left), len(right))
    allowance = inf if budget is None else budget - base
    if allowance < 0 or min(n, m) <= 1:
        return
    observed = {}
    # The caller already has this exact front and partition when its seed
    # succeeded, including any local cut repairs made during construction.
    emitted = {tuple(old)} if old_built else set()
    def construct(path):
        key = tuple(path)
        if key in emitted:
            return None
        emitted.add(key)
        stats["outer_count_attempts"] += 1
        try:
            return assemble(source, outer, left, right, path, size_error, tol, cache=cache,
                            stats=stats, max_added_elements=budget, cap=cap,
                            cut_stations=cut_stations, allow_repair=False)
        except ValueError:
            return None

    previous_graph = None
    for radius in (2, 4):
        nodes, incoming = _candidate_graph(s, o, old, left, tol, cap, cut_stations, radius)
        stats["fixed_pair_states"] = stats.get("fixed_pair_states", 0) + len(nodes)
        graph = (nodes, [tuple(arc[0] for arc in row) for row in incoming])
        if graph == previous_graph:
            return
        previous_graph = graph
        index = {pair: k for k, pair in enumerate(nodes)}
        positions = [{a: k for k, (a, *_) in enumerate(row)} for row in incoming]

        def update(a, b, values):
            ai, bi = index[a], index[b]
            incoming[bi][positions[bi][ai]] = (ai, *values)

        for (a, b), values in observed.items():
            if a in index and b in index and index[a] in positions[index[b]]:
                update(a, b, values)

        estimated = _transition_estimate(nodes, incoming, s, o, tol)
        for candidate in _cost_alternatives(nodes, estimated):
            patch = construct(candidate)
            if patch is not None:
                yield patch
        for strategy in ("minimax", "alignment", "economy"):
            while True:
                bound, path = _bounded_path(nodes, incoming, strategy, allowance)
                if len(path) < 2:
                    break
                changed = False
                for a, b in zip(path, path[1:]):
                    if (a, b) in observed:
                        continue
                    ai, bi = index[a], index[b]
                    _, peak, error, _ = incoming[bi][positions[bi][ai]]
                    values = _measure_arc(build, a, b, (n, m), peak, error)
                    observed[a, b] = values
                    update(a, b, values)
                    changed = True
                if changed:
                    actual = [observed[a, b] for a, b in zip(path, path[1:])]
                    peak = max(v[0] for v in actual)
                    if peak == inf or peak > bound or sum(v[2] for v in actual) > allowance:
                        continue
                patch = construct(path)
                if patch is not None:
                    yield patch
                break
        if _min_peak(incoming) == 0.:
            return
