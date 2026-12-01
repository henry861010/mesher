"""Remove optional front cuts in two ordinary LINEs sharing a finite guide."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from ....editor.editor import _quad_jacobian_ratios
from .bridges import score_patch


MIN_PROJECTED_ASPECT = 20.0
MIN_ASPECT_IMPROVEMENT = 2.0
MIN_COARSEN_GAUSS_RATIO = 0.4


@dataclass(frozen=True)
class _Opportunity:
    indices: tuple[int, int]
    seam_id: int
    trigger_seam_id: int
    front_xy: tuple[float, float]
    states: tuple[tuple[int, int], tuple[int, int]]
    depth: float
    before: float
    after: float


def _sweep_depth(depths, axis, support, lo, hi, tol):
    """Require uninterrupted next-layer growth over both outgoing intervals."""
    spans = sorted((start, stop, depth) for tangent, level, start, stop, depth in depths
                   if tangent == axis and abs(level - support) <= tol
                   and min(hi, stop) - max(lo, start) > tol)
    covered, depth = lo, np.inf
    for start, stop, advance in spans:
        if start > covered + tol:
            return 0.0
        covered = max(covered, stop)
        depth = min(depth, advance)
    return depth if covered >= hi - tol else 0.0


def _guide_depth(seam, axis, patterns, tol):
    """Distance for which the same physical guide continues beyond the new front."""
    start, end = seam.points[0], seam.points[-1]
    normal = 1 - axis
    if abs(end[axis] - start[axis]) > tol or abs(end[normal] - start[normal]) <= tol:
        return 0.0
    for guide in patterns.merged_near(seam.points):
        if (guide.axis == normal and abs(guide.support - end[axis]) <= tol
                and guide.lo - tol <= end[normal] <= guide.hi + tol
                and not set(seam.pattern_ids).isdisjoint(guide.ids)):
            return guide.hi - end[normal] if end[normal] > start[normal] else end[normal] - guide.lo
    return 0.0


def _opportunity(plan, chosen, candidates, data, depths, i, j):
    left, right = plan.sections[i], plan.sections[j]
    if (left.source_edge != right.source_edge or left.source_edge is None
            or left.right_seam != right.left_seam):
        return None
    seam = plan.seams[left.right_seam]
    if not seam.pattern_ids or len(seam.points) != 2:
        return None
    # Mandatory front anchors (including lookahead reservations) and dense
    # seam subdivisions have already been incorporated into the section plan.
    if any(len(s.outer_boundary) != 2 or len(s.source_chains[0]) != 3 for s in (left, right)):
        return None
    (left_state, first), (right_state, second) = chosen[i], chosen[j]
    states = ((left_state[0], 3), (3, right_state[1]))
    if states[0] not in candidates[i] or states[1] not in candidates[j]:
        return None
    sides = (first.nodes[first.outer_ids, :2], second.nodes[second.outer_ids, :2])
    axis = int(np.argmax(abs(sides[0][-1] - sides[0][0])))
    lo, hi = sorted((sides[0][0, axis], sides[1][-1, axis]))
    support = seam.points[-1, 1 - axis]
    tol = data['tol']
    if any(np.max(abs(side[:, 1 - axis] - support)) > tol for side in sides):
        return None
    # Only a first/last optional front node directly next to a physical seam
    # can cause an avoidable pattern strip. A free/free or anchor/anchor gap
    # elsewhere in the pair carries no evidence for this rule.
    pitches = []
    for section, side in zip((left, right), sides):
        if len(side) > 2:
            for seam_id, end, neighbor in ((section.left_seam, 0, 1), (section.right_seam, -1, -2)):
                if plan.seams[seam_id].pattern_ids:
                    pitches.append((seam_id, abs(side[neighbor, axis] - side[end, axis])))
    if not pitches:
        return None
    short = min(gap for _, gap in pitches)
    width = min(abs(side[-1, axis] - side[0, axis]) for side in sides)
    if short <= tol or width < MIN_ASPECT_IMPROVEMENT * short - data['numeric_tol']:
        return None
    depth = _sweep_depth(depths, axis, support, lo, hi, tol)
    if depth + data['numeric_tol'] < MIN_PROJECTED_ASPECT * short:
        return None
    guide_ids = {sid for sid, _ in pitches}
    guide_ids.add(seam.id)
    guide_depths = {sid: _guide_depth(plan.seams[sid], axis, data['pattern_records'], tol)
                    for sid in guide_ids}
    depth = min(depth, guide_depths[seam.id])
    if depth <= tol:
        return None
    # A second hard seam may end before the common one. Credit the existing
    # pitch only for the distance over which its own guide is present.
    before, trigger = max((min(depth, guide_depths[sid]) / gap, sid) for sid, gap in pitches)
    after = depth / width
    eps = data['numeric_tol'] / short
    if before + eps < max(MIN_PROJECTED_ASPECT, MIN_ASPECT_IMPROVEMENT * after):
        return None
    return _Opportunity((i, j), seam.id, trigger, tuple(seam.points[-1]), states,
                        float(depth), float(before), float(after))


def _single_span(row, state):
    for patch in row[state]:
        if len(patch.outer_ids) != 2 or 'parity_split_index' in patch.diagnostics:
            continue
        if _quad_jacobian_ratios(patch.nodes[patch.quads, :2], 'gauss').min() >= MIN_COARSEN_GAUSS_RATIO:
            yield patch


def _best_pair(first, second, budget):
    best, best_score = None, None
    for a, b in product(first, second):
        count = len(a.quads) + len(b.quads)
        if count > budget:
            continue
        x, y = score_patch(a), score_patch(b)
        score = (max(x[0], y[0]), x[1] + y[1], max(x[2], y[2]), count)
        if best_score is None or score < best_score:
            best, best_score = (a, b), score
    return best


def select_coarsenings(plan, candidates, chosen, data, limit):
    """Consider disjoint paired 2:1 replacements in an already closed ring."""
    depths = data.get('line_coarsen_depths', ())
    if not len(depths) or data.get('fixed_outer_boundary'):
        return chosen, []
    blocked = set(data.get('_frozen_seam_pairs', ()))
    blocked.update(record['section_id'] for record in plan.diagnostics['dense_sections'])
    mixed = {rec['source_node'] for rec in plan.diagnostics.get('dense_mappings', ())
             if rec['status'] == 'skipped'}
    blocked.update(i for i, section in enumerate(plan.sections)
                   if section.kind != 'LINE' or not mixed.isdisjoint(section.source_chains[0][1:-1]))
    options = []
    for i in range(len(plan.sections)):
        j = (i + 1) % len(plan.sections)
        if i == j or i in blocked or j in blocked:
            continue
        option = _opportunity(plan, chosen, candidates, data, depths, i, j)
        if option is not None:
            options.append(option)
    if not options:
        return chosen, []

    selected = list(chosen)
    budget = np.inf if limit is None else limit - sum(len(p.quads) for _, p in chosen)
    details = []
    for option in sorted(options, key=lambda x: (x.after - x.before, x.front_xy)):
        i, j = option.indices
        if i in blocked or j in blocked:
            continue
        available = budget + len(chosen[i][1].quads) + len(chosen[j][1].quads)
        a, b = option.states
        winners = _best_pair(_single_span(candidates[i], a), _single_span(candidates[j], b), available)
        if winners is None:
            continue
        selected[i], selected[j] = (a, winners[0]), (b, winners[1])
        budget = available - sum(len(p.quads) for p in winners)
        blocked.update((i, j))
        details.append(dict(section_ids=[plan.sections[i].id, plan.sections[j].id], seam_id=option.seam_id,
                            trigger_seam_id=option.trigger_seam_id,
                            next_depth=option.depth * data['scale'], before_ratio=option.before,
                            after_ratio=option.after))
    return (selected if details else chosen), details
