"""Select actual section geometries with one hard budget on the closed ring."""
from __future__ import annotations

from math import inf

from ..._quality import quad_shape
from .._limits import check_element_limit
from .bridges import score_patch
from .fixed import rematch_allowance


def _corner_score(patch):
    jac = quad_shape(patch.nodes[patch.quads, :2])[1].min()
    return 0., 0., -round(float(jac), 10), len(patch.quads)


def _options(sections, candidates):
    result = []
    for section, pairs in zip(sections, candidates):
        row = []
        for (left, right), patches in sorted(pairs.items()):
            unique = set()
            for patch in patches:
                score = score_patch(patch) if section.kind == "LINE" else _corner_score(patch)
                split = "parity_split_index" in patch.diagnostics
                key = (score, split)
                if key not in unique:
                    row.append((left, right, *score, split, patch))
                    unique.add(key)
        result.append(row)
    return result


def _required(options, starts, peak, normal_only):
    """Minimum achievable cell count at a bottleneck, including seam closure."""
    required = inf
    for start in starts:
        costs = {start: 0}
        for row in options:
            next_costs = {}
            for left, right, angle, _, _, count, split, _ in row:
                if left in costs and angle <= peak and not (normal_only and split):
                    next_costs[right] = min(next_costs.get(right, inf), costs[left] + count)
            costs = next_costs
        required = min(required, costs.get(start, inf))
    return required


def _dominates(a, b):
    # A later section can mask the current worst corner Jacobian.
    return a[2] <= b[2] and (a[0] < b[0] or (a[0] == b[0] and a[1] <= b[1]))


def _best_at_peak(options, starts, peak, budget, normal_only):
    best = None
    for start in starts:
        labels = {start: [(0., -1., 0, ())]}
        for row in options:
            next_labels = {}
            for left, right, angle, error, quality, count, split, patch in row:
                if angle > peak or (normal_only and split):
                    continue
                group = next_labels.setdefault(right, [])
                for total, worst, used, path in labels.get(left, ()):
                    score = (total + error, max(worst, quality), used + count)
                    if score[2] > budget:
                        continue
                    if any(_dominates(item, score) for item in group):
                        continue
                    group[:] = [item for item in group if not _dominates(score, item)]
                    group.append((*score, (*path, ((left, right), patch))))
            labels = next_labels
        for item in labels.get(start, ()):
            if best is None or item[:3] < best[:3]:
                best = item
    return best


def select_patches(sections, candidates, seed_count, limit):
    options = _options(sections, candidates)
    starts = sorted({left for left, _ in candidates[0]})
    hard = inf if limit is None else limit
    normal_count = _required(options, starts, inf, True)
    normal_only = normal_count < inf and normal_count <= hard
    levels = sorted({angle for row in options for _, _, angle, _, _, _, split, _ in row
                     if not normal_only or not split})
    minimum = _required(options, starts, inf, normal_only)
    check_element_limit(minimum, limit, stage="selected_layer")
    # The first allocation is shared by the whole ring. Expand if another
    # combination can improve the bottleneck or its secondary objectives.
    soft = min(hard, seed_count + rematch_allowance(seed_count))

    def bottleneck(budget, hi):
        lo = 0
        while lo < hi:
            k = (lo + hi) // 2
            count = _required(options, starts, levels[k], normal_only)
            if count < inf and count <= budget:
                hi = k
            else:
                lo = k + 1
        return lo
    initial = bottleneck(soft, len(levels))
    index = bottleneck(hard, initial) if hard > soft else initial
    best = _best_at_peak(options, starts, levels[index], hard, normal_only)
    return best[3]
