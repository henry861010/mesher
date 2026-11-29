"""Compare sized, parity-corrected layouts on their changed physical cells."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np

from ._adjust_boundary import BoundaryConflict
from ._adjust_grid import Components
from ._holed_geometry import _AABBIndex
from ._holed_grid import ElementBudgetExceeded
from .holed_rectilinear import RectilinearHolesResult


QUALITY_RTOL = 1e-12


@dataclass
class Evaluated:
    result: RectilinearHolesResult | None
    corners: np.ndarray
    counts: np.ndarray
    aspects: np.ndarray

    @classmethod
    def from_grid(cls, result, grid, aspects):
        starts = np.r_[0, np.cumsum(np.prod(grid.counts[:-1], axis=1))]
        return cls(result, grid.xy[grid.quads], grid.counts,
                   np.maximum.reduceat(aspects, starts))

    @cached_property
    def signatures(self):
        # Physical corners and opposite-edge counts determine every finer
        # cell. A remote sizing or parity change therefore changes this key.
        records = np.column_stack((self.corners.reshape(-1, 8), self.counts))
        records[records == 0.] = 0.  # Canonicalize signed zero before byte comparison.
        return records.view(np.dtype((np.void, records.strides[0]))).ravel()

    @cached_property
    def size(self):
        if self.result is not None:
            return self.result.mesh.element_count
        return sum(int(n) * int(m) for n, m in self.counts)

def _changed(before, after):
    _, previous, current = np.intersect1d(before.signatures, after.signatures,
                                           assume_unique=True, return_indices=True)
    masks = []
    for layout, common in ((before, previous), (after, current)):
        mask = np.ones(len(layout.aspects), dtype=bool)
        mask[common] = False
        masks.append(mask)
    return masks


def compared_aspects(before, after):
    """Include changed cells on both sides, even if a strip ends far away."""
    old, new = _changed(before, after)
    return before.aspects[old].max(initial=0.), after.aspects[new].max(initial=0.)


def _improves(before_size, after_size, before_ar, after_ar):
    if after_size > before_size:
        return False
    if math.isclose(after_ar, before_ar, rel_tol=QUALITY_RTOL):
        return after_size < before_size
    return after_ar < before_ar


def _region_metrics(before, after, previous, current):
    """Group changed old and new cells that share physical coarse corners."""
    old_cells, new_cells = before.corners[previous], after.corners[current]
    points, indices = np.unique(np.concatenate((old_cells, new_cells)).reshape(-1, 2),
                                axis=0, return_inverse=True)
    corners = indices.reshape(-1, 4)
    components = Components(len(points))
    for a, b, c, d in corners.tolist():
        components.join(a, b)
        components.join(a, c)
        components.join(a, d)
    labels = np.asarray([components.root(i) for i in range(len(points))])
    groups = labels[corners[:, 0]]
    n = len(old_cells)
    peak = np.zeros((2, len(points)))
    cost = np.zeros((2, len(points)), dtype=np.int64)
    for side, (layout, changed, group) in enumerate(((before, previous, groups[:n]),
                                                     (after, current, groups[n:]))):
        np.maximum.at(peak[side], group, layout.aspects[changed])
        np.add.at(cost[side], group, np.prod(layout.counts[changed], axis=1))
    owner = dict(zip(map(tuple, points), labels))
    return owner, cost, peak


def _endpoint(port):
    run, direction = port
    along = run.end if direction == 1 else run.start
    return (along, run.level) if run.axis == 0 else (run.level, along)


def rejected_joins(before, after, joins):
    """Check each independent region and include unattributed changes in the total."""
    previous, current = _changed(before, after)
    old_ar = before.aspects[previous].max(initial=0.)
    new_ar = after.aspects[current].max(initial=0.)
    overall = _improves(before.size, after.size, old_ar, new_ar)
    if len(joins) == 1 or not np.any(previous) or not np.any(current):
        return set() if overall else set(joins)
    owner, cost, peak = _region_metrics(before, after, previous, current)
    bad = set()
    for join in joins:
        group = owner.get(_endpoint(join.ports[0]))
        if group is not None and not _improves(*cost[:, group], *peak[:, group]):
            bad.add(join)
    return bad or (set() if overall else set(joins))


def preferred(first, second, first_key, second_key):
    """Compare competing legal solutions on a common physical footprint."""
    a, b = compared_aspects(first, second)
    if not math.isclose(a, b, rel_tol=QUALITY_RTOL):
        return b < a
    return (second.size, second_key) < (first.size, first_key)


def _join_key(joins):
    return (max((j.gradient for j in joins), default=0.),
            tuple(sorted((j.axis, j.gap_bounds) for j in joins)))


def _losing_replacements(best, trial, removed, batch):
    """Rank independent contests at their own disputed physical endpoints."""
    old_ports = {port: j for j in removed for port in j.ports}
    disputed = {j for j in batch if any(p in old_ports for p in j.ports)}
    if best.result is not None and trial.result is None:
        return disputed
    if best.result is None and trial.result is not None:
        return set()
    if best.result is None and trial.size != best.size:
        # Among equally infeasible partial solutions, preserve progress
        # towards the capacity needed to construct a real mesh.
        return disputed if trial.size > best.size else set()
    if len(disputed) == 1 and len(batch) == 1:
        return (set() if preferred(best, trial, _join_key(removed), _join_key(batch))
                else disputed)
    previous, current = _changed(best, trial)
    if not np.any(previous) or not np.any(current):
        return disputed
    owner, cost, peak = _region_metrics(best, trial, previous, current)
    contests = {}
    bad = set()
    attributed = set()
    for join in batch:
        conflicts = [p for p in join.ports if p in old_ports]
        groups = {owner.get(_endpoint(p)) for p in conflicts or join.ports}
        if not conflicts:
            attributed.update(groups - {None})
            continue
        if len(groups) != 1 or None in groups:
            bad.add(join)
            continue
        region, = groups
        attributed.add(region)
        old, new = contests.setdefault(region, (set(), set()))
        old.update(old_ports[p] for p in conflicts)
        new.add(join)
    for region, (old, new) in contests.items():
        before_ar, after_ar = peak[:, region]
        if math.isclose(after_ar, before_ar, rel_tol=QUALITY_RTOL):
            win = (cost[1, region], _join_key(new)) < (cost[0, region], _join_key(old))
        else:
            win = after_ar < before_ar
        if not win:
            bad.update(new)
    if not bad and set(owner.values()) - attributed:
        # A distant parity or strip change could not be assigned to one
        # contest. Keep it in the comparison before replacing the incumbent.
        if not preferred(best, trial, _join_key(removed), _join_key(batch)):
            return disputed
    return bad


def _alternatives(joins):
    """Color competing endpoints into deterministic, simultaneous trials."""
    remaining = list(joins)
    while remaining:
        ports, batch, deferred = set(), [], []
        for join in remaining:
            if ports.isdisjoint(join.ports):
                batch.append(join)
                ports.update(join.ports)
            else:
                deferred.append(join)
        yield batch
        remaining = deferred


def _near_regions(joins, regions):
    index = _AABBIndex([j.bounds for j in joins])
    return {joins[i] for region in regions for i in index.query(region)}


def choose_boundary_joins(candidates, baseline, evaluate):
    """Try nearby levels first. Independent endpoints share one sparse sweep.

    A competitor is compared with the incumbent after checking it against
    the layout with the disputed ports released. This allows a better-shaped
    solution to use more cells than its competitor within the straight cost.
    """
    # Without a representable baseline the local quality gate cannot run.
    if baseline is None:
        return None, []
    # A coarse-only incumbent can accumulate independent savings across
    # different displacement tiers before a fine mesh fits in the budget.
    best = baseline
    selected = []

    def without(keep):
        if not keep:
            return baseline
        if len(keep) == len(selected):
            return best
        return evaluate(keep)

    def try_batch(batch):
        nonlocal best, selected
        while batch:
            ports = {p for j in batch for p in j.ports}
            keep = [j for j in selected if ports.isdisjoint(j.ports)]
            removed = [j for j in selected if not ports.isdisjoint(j.ports)]
            try:
                trial = evaluate(keep + batch)
                if trial is None:
                    return
                reference = without(keep)
            except ElementBudgetExceeded:
                # Even the bounded coarse representation is too large. No
                # comparison is available for this proposal or its reference.
                return
            except BoundaryConflict as exc:
                bad = _near_regions(batch, exc.regions) if exc.regions else set()
                if bad:
                    batch = [j for j in batch if j not in bad]
                    continue
                # Split an unattributed geometry conflict spatially so
                # unaffected proposals can survive.
                if len(batch) > 1:
                    ordered = sorted(batch, key=lambda j: j.gap_bounds)
                    mid = len(ordered) // 2
                    try_batch(ordered[:mid])
                    try_batch(ordered[mid:])
                return
            if reference is None:
                return
            bad = rejected_joins(reference, trial, batch)
            if bad:
                batch = [j for j in batch if j not in bad]
                continue
            if trial.size > baseline.size:
                return
            if removed:
                bad = _losing_replacements(best, trial, removed, batch)
                if bad:
                    batch = [join for join in batch if join not in bad]
                    continue
            selected, best = keep + batch, trial
            return

    # Adjacent occupied octaves belong to one batch: two narrow offsets can
    # need each other to eliminate a row pinned on both sides of a hole.
    tiers = {}
    for join in candidates:
        exponent = math.frexp(abs(join.first.level - join.second.level))[1]
        tiers.setdefault(exponent, []).append(join)
    groups = []
    previous = None
    for exponent, tier in sorted(tiers.items()):
        if previous is None or exponent > previous + 1:
            groups.append([])
        groups[-1].extend(tier)
        previous = exponent
    for group in groups:
        for batch in _alternatives(group):
            try_batch(batch)
    return best, selected
