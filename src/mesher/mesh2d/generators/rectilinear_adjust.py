"""Locally shared grid lines for orthogonal material domains and fixed patterns."""
from __future__ import annotations

from collections.abc import Iterable
import math

import numpy as np
from numpy.typing import ArrayLike

from ...tolerance import GeometryTolerance, GeometryToleranceError, resolve_tolerance
from ..editor import EditorMesh2D
from ..utils.segment_coverage import missing_constraint
from ._adjust_boundary import BoundaryConflict, boundary_proposals, project_boundary_layout
from ._adjust_grid import Grid, InvalidCells, ParityUnavailable, _boundary_owner, indexed_edges, quality
from ._adjust_selection import Evaluated, QUALITY_RTOL, choose_boundary_joins, preferred
from ._adjust_tracks import (AdjustmentConflict, Layout, Supports, competing_groups,
                             guard_crossings, plan_groups)
from ._canonical import canonical_geometry
from ._holed_geometry import OrthogonalDomain, normalize_patterns
from ._holed_grid import ElementBudgetExceeded, _ElementBudget
from .holed_rectilinear import RectilinearHolesResult


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _outlines(mesh, domain, counts):
    loops = [None] * len(counts)
    for ring in EditorMesh2D.outlines(mesh):
        points = mesh.nodes[ring, :2]
        owner = _boundary_owner(domain, points[-1], points[0])
        for a, b in zip(points, points[1:]):
            if _boundary_owner(domain, a, b) != owner:
                raise ValueError("adjusted boundary changed owner")
        if loops[owner] is not None or len(ring) != counts[owner] or len(ring) % 2:
            raise ValueError("adjusted boundary count or parity does not match the strip plan")
        if not set(map(tuple, domain.loops[owner])).issubset(map(tuple, points)):
            raise ValueError("adjusted outline omitted a fixed boundary node")
        loops[owner] = ring
    if any(loop is None for loop in loops):
        raise ValueError("adjusted mesh is missing a boundary")
    return loops


def _validated_result(mesh, domain, grid, supports, metrics):
    loops = _outlines(mesh, domain, grid.after)
    edges, _, incidence = indexed_edges(mesh.elements)
    if np.any(incidence > 2):
        raise ValueError("adjusted mesh has a nonmanifold interior edge")
    problem = missing_constraint(mesh, edges, supports.segments)
    if problem is not None:
        segment, message = problem
        lo = (segment.start, segment.coordinate)
        hi = (segment.end, segment.coordinate)
        if segment.axis == 1:
            lo, hi = lo[::-1], hi[::-1]
        raise AdjustmentConflict(f"{message} at {segment.source}[{segment.index}]", lo, hi)
    diagnostics = dict(strategy="adjusted", node_count=mesh.node_count, element_count=mesh.element_count,
                       quality=metrics, boundary_node_counts_before=grid.before,
                       boundary_node_counts_after=grid.after, parity_repairs=grid.repairs)
    return RectilinearHolesResult(mesh, loops[0], loops[1:], diagnostics)


def _vetoed_pattern_tracks(counts, reference_ar, affected, actual, local_ar):
    rejected = set()
    for track, cells in affected.items():
        new_ar, old_ar = local_ar[cells].max(), reference_ar[cells].max()
        tied = math.isclose(new_ar, old_ar, rel_tol=QUALITY_RTOL)
        if (new_ar > old_ar and not tied) or (tied and actual[cells].sum() == counts[cells].sum()):
            rejected.add(track)
    return rejected


def _evaluate(domain, supports, tracks, target, budget, stats):
    layout = Layout(tracks)
    try:
        stats["layout_evaluations"] += 1
        grid = Grid(domain, layout, supports.anchors, target, budget)
    except ParityUnavailable as exc:
        rejected = {t for t in tracks if len(t.levels) > 1 and
                    (t.interval.start_owner in exc.owners or t.interval.end_owner in exc.owners)}
        if rejected:
            return None, rejected
        raise
    except AdjustmentConflict as exc:
        rejected = layout.touching(exc.lower, exc.upper)
        if rejected:
            return None, rejected
        raise
    sharing = any(len(t.levels) > 1 for t in tracks)
    if grid.total > 2 * int(np.iinfo(np.int32).max):
        budget.check(grid.total, "adjusted_subdivision")
    actual = np.prod(grid.counts, axis=1)
    starts = np.r_[0, np.cumsum(actual[:-1])]
    if sharing:
        counts, reference_ar, affected = grid.straight_reference(layout, target, domain)
        rejected = {t for t, cells in affected.items() if
                    actual[cells].sum() > counts[cells].sum()}
        if rejected:
            return None, rejected
    try:
        mesh = grid.materialize(budget)
        aspects, metrics = quality(mesh, domain, target)
    except AdjustmentConflict as exc:
        rejected = layout.touching(exc.lower, exc.upper)
        if rejected:
            return None, rejected
        raise
    except InvalidCells as exc:
        if sharing:
            bad = set(np.searchsorted(starts, exc.cells, side="right")-1)
            rejected = {t for t, cells in affected.items() if not bad.isdisjoint(cells)}
            if rejected:
                return None, rejected
        raise
    if sharing:
        local_ar = np.maximum.reduceat(aspects, starts)
        rejected = _vetoed_pattern_tracks(counts, reference_ar, affected, actual, local_ar)
        if rejected:
            return None, rejected
    try:
        result = _validated_result(mesh, domain, grid, supports, metrics)
    except AdjustmentConflict as exc:
        rejected = layout.touching(exc.lower, exc.upper)
        if rejected:
            return None, rejected
        raise
    return Evaluated.from_grid(result, grid, aspects), set()


def _tie_break(pair):
    slope = max((abs(b[2]-a[2])/(b[0]-a[1]) for t in pair
                 for a, b in zip(t.runs, t.runs[1:]) if a[2] != b[2]), default=0.)
    return slope, tuple(t.levels for t in pair)


def _pattern_layout(domain, supports, target, budget, distance, slope, stats):
    buckets = supports.groups()
    originals = {(t.axis, t.interval, t.coordinate): t for group in buckets for t in group}
    tracks = plan_groups(buckets, distance, slope, stats)
    vetoed = set()
    budget_failure = None
    while True:
        try:
            result, rejected = _evaluate(domain, supports, tracks, target, budget, stats)
        except ElementBudgetExceeded as exc:
            # Another allocation of a disputed support can fit the budget.
            # Retain only the exception data, not the failed grid's traceback.
            budget_failure = ElementBudgetExceeded(budget.limit, exc.required, exc.stage)
            result = None
            break
        if not rejected:
            break
        vetoed.update((t.axis, t.interval, t.levels) for t in rejected)
        tracks = [part for t in tracks for part in (t.children if t in rejected else (t,))]

    # Some neighboring groups can share the intervening support in either
    # direction. Compare the actual sized/parity-corrected alternatives.
    buckets_for = {line: index for index, group in enumerate(buckets) for line in group}
    arranged = [[] for _ in buckets]
    for line in tracks:
        source = originals[line.axis, line.interval, line.coordinate]
        arranged[buckets_for[source]].append(line)
    for group in arranged:
        group.sort(key=lambda t: t.coordinate)
        j = 0
        while j+1 < len(group):
            left, right = group[j:j+2]
            best_pair = (left, right)
            others = None
            for pair in competing_groups(left, right, originals, distance, slope, vetoed, stats):
                if others is None:
                    others = [t for t in tracks if t is not left and t is not right]
                stats["competing_layouts"] += 1
                proposal = others + list(pair)
                try:
                    trial, veto = _evaluate(domain, supports, proposal, target, budget, stats)
                except ElementBudgetExceeded as exc:
                    if (result is None and exc.stage == "adjusted_subdivision" and
                            (budget_failure.stage != exc.stage or exc.required < budget_failure.required)):
                        tracks, best_pair = proposal, pair
                        budget_failure = ElementBudgetExceeded(budget.limit, exc.required, exc.stage)
                    continue
                except InvalidCells:
                    continue
                if veto:
                    continue
                if result is None or preferred(result, trial, _tie_break(best_pair), _tie_break(pair)):
                    result, tracks, best_pair = trial, proposal, pair
            group[j:j+2] = best_pair
            j += 1
    if result is not None:
        result.result.diagnostics["shared_grid_lines"] = sum(len(t.levels)-1 for t in tracks)
    return result, tracks, budget_failure, vetoed


def _coarse_profile(grid):
    # Region comparisons accumulate disjoint fine-cell counts in int64.
    if grid.total > np.iinfo(np.int64).max:
        return None
    try:
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            aspects = grid.sized_aspects()
    except (FloatingPointError, ZeroDivisionError, OverflowError, ValueError):
        return None
    if not np.all(np.isfinite(aspects)) or np.any(aspects < 1.):
        return None
    return Evaluated(None, grid.xy[grid.quads], grid.counts, aspects)


def _reference_over_budget(domain, supports, tracks, target, budget, coarse_budget, stats, vetoed):
    originals = None
    while True:
        try:
            layout = Layout(tracks)
            stats["layout_evaluations"] += 1
            grid = Grid(domain, layout, supports.anchors, target, coarse_budget)
            reference = _coarse_profile(grid)
            if reference is None:
                return None, tracks
            rejected = set()
            if any(len(t.levels) > 1 for t in tracks):
                counts, aspects, affected = grid.straight_reference(layout, target, domain)
                actual = np.prod(grid.counts, axis=1)
                rejected = {t for t, cells in affected.items() if actual[cells].sum() > counts[cells].sum()}
                rejected.update(_vetoed_pattern_tracks(counts, aspects, affected, actual, reference.aspects))
            if not rejected and grid.total <= budget.limit:
                reference, rejected = _evaluate(domain, supports, tracks, target, budget, stats)
        except (ElementBudgetExceeded, AdjustmentConflict, ParityUnavailable, InvalidCells):
            return None, tracks
        if not rejected:
            if reference.result is not None:
                reference.result.diagnostics["shared_grid_lines"] = sum(len(t.levels)-1 for t in tracks)
            return reference, tracks
        # A tight budget can stop the initial pattern sweep before its AR
        # gate. Roll back those merges before using them as the reference.
        expanded = []
        for t in tracks:
            if t not in rejected:
                expanded.append(t)
                continue
            vetoed.add((t.axis, t.interval, t.levels))
            if t.children:
                expanded.extend(t.children)
            else:
                if originals is None:
                    originals = {(u.axis, u.interval, u.coordinate): u
                                 for group in supports.groups() for u in group}
                expanded.extend(originals[t.axis, t.interval, level] for level in t.levels)
        tracks = expanded


def _boundary_trial(domain, supports, joins, tracks, target, budget, coarse_budget,
                    distance, slope, stats):
    stats["boundary_projection_trials"] += 1
    try:
        logical, layout = project_boundary_layout(domain, supports, joins, distance, slope, stats,
                                                  base_tracks=tracks)
        stats["boundary_layout_evaluations"] += 1
        stats["layout_evaluations"] += 1
        grid = Grid(logical, layout, supports.anchors, target, coarse_budget, physical_domain=domain)
        if grid.total > budget.limit:
            return _coarse_profile(grid)
        mesh = grid.materialize(budget)
        aspects, metrics = quality(mesh, domain, target)
        result = _validated_result(mesh, domain, grid, supports, metrics)
    except (BoundaryConflict, ElementBudgetExceeded):
        raise
    except AdjustmentConflict as exc:
        raise BoundaryConflict(str(exc), (*exc.lower, *exc.upper)) from exc
    except InvalidCells as exc:
        bad = mesh.nodes[mesh.elements[exc.cells], :2]
        bounds = (*bad.min(axis=(0, 1)), *bad.max(axis=(0, 1)))
        raise BoundaryConflict(str(exc), bounds) from exc
    except ValueError as exc:
        # Geometry, parity and sizing of a projected trial may fail even
        # though all original user constraints were validated successfully.
        raise BoundaryConflict(str(exc)) from exc
    result.diagnostics["shared_grid_lines"] = layout.shared_grid_lines
    return Evaluated.from_grid(result, grid, aspects)


def generate_rectilinear_mesh_adjust(
    target_edge_size: float,
    outer_outline: ArrayLike,
    *,
    holes: Iterable[ArrayLike] = (),
    pattern_lines: Iterable[ArrayLike] = (),
    max_adjust_distance: float | None = None,
    max_adjust_angle: float = math.degrees(math.atan(0.5)),
    tolerance: GeometryTolerance | float | None = None,
    max_elements: int = 1_000_000,
) -> RectilinearHolesResult:
    """Generate a conforming Quad4 mesh with short transverse grid adjustments.

    Geometry uses the same orthogonal XY loops, finite segments and absolute
    tolerance as generate_rectilinear_mesh_optimal. Finite hole sides and
    clipped patterns stay fixed. A shared grid line connects their endpoints
    across a visible material gap, including gaps in a concave hole.
    Its total transverse span must be strictly below the smaller of the target
    and max_adjust_distance (default: target). Each connector's angle to its
    axis is at most max_adjust_angle in degrees, in [0, 45). Zero disables
    oblique sharing. The Euclidean length of every mesh edge is bounded by
    target_edge_size. All returned boundary rings have independently even size.
    """
    target = _number(target_edge_size, "target_edge_size")
    distance = target if max_adjust_distance is None else _number(max_adjust_distance, "max_adjust_distance")
    angle = _number(max_adjust_angle, "max_adjust_angle")
    if target <= 0 or distance < 0 or not 0 <= angle < 45:
        raise ValueError("target must be positive, distance nonnegative and angle in [0, 45)")
    policy = resolve_tolerance(tolerance)
    if target <= policy.absolute:
        raise GeometryToleranceError("target size must exceed the geometric tolerance",
                                    code="feature_below_resolution", stage="grid_sampling",
                                    target_size=target, tolerance=policy.absolute)
    budget = _ElementBudget(max_elements)
    outer, voids, raw = canonical_geometry(outer_outline, holes, pattern_lines, policy)
    domain = OrthogonalDomain(outer, voids, policy)
    supports = Supports(domain, normalize_patterns(raw, policy))
    stats = dict(candidate_comparisons=0, competing_layouts=0, boundary_candidate_comparisons=0,
                 boundary_intersection_checks=0, boundary_projection_trials=0,
                 boundary_layout_evaluations=0, layout_evaluations=0, boundary_joins=0, discarded_merges=0)
    try:
        guard_crossings(supports.interior, budget)
    except ElementBudgetExceeded as exc:
        exc.diagnostics = stats.copy()
        raise
    distance = min(target, distance)
    slope = math.tan(math.radians(angle))
    result, tracks, failure, vetoed = _pattern_layout(domain, supports, target, budget, distance, slope, stats)
    candidates = boundary_proposals(domain, supports, distance, slope, stats)
    if candidates:
        # Coarse comparisons may exceed the requested fine output budget.
        # Bound their working set by the output and resident sparse supports.
        coarse_budget = _ElementBudget(budget.limit + 4 * len(supports.raw))
        def evaluate(joins):
            return _boundary_trial(domain, supports, joins, tracks, target, budget, coarse_budget,
                                   distance, slope, stats)
        reference = result
        if reference is None:
            reference, tracks = _reference_over_budget(domain, supports, tracks, target, budget,
                                                      coarse_budget, stats, vetoed)
        result, joins = choose_boundary_joins(candidates, reference, evaluate)
        stats["boundary_joins"] = len(joins)
        if result is not None and result.result is None:
            if joins:
                failure = ElementBudgetExceeded(budget.limit, result.size, "adjusted_subdivision")
            result = None
    stats["discarded_merges"] = len(vetoed)
    if result is None:
        failure.diagnostics = stats.copy()
        raise failure
    result.result.diagnostics.update(stats)
    return result.result
