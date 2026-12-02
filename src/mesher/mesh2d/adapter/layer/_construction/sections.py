"""Shared seam states, concrete section candidates, and cyclic assembly."""
from __future__ import annotations

from collections import Counter, OrderedDict
from copy import deepcopy
from math import isclose, sqrt

import numpy as np

from .....tolerance import GeometryToleranceError
from .corners import plan_corner
from .coarsening import MIN_PROJECTED_ASPECT, select_coarsenings
from .ring import select_patches
from .line import plan_line
from .sampling import validate_spacing
from ..._quality import quad_shape
from .strip import alignment_metrics
from .._geometry import resolved_quad_turns
from .._planning.mapping import dense_angle
from .._limits import ElementLimitExceeded, check_element_limit, preflight_element_limit
from .._registry import _NodePool, _PointIndex
from .._types import QuadLayerError
from .._line_policy import DEFAULT_MAX_TRANSITION_COUNT


_SCORE_EPS = 64 * np.finfo(float).eps


class LineOptionCache:
    """Reuse identical local LINE problems across boundaries of one full mesh."""

    MAX_NODES = 131_072

    def __init__(self):
        self.entries = OrderedDict()
        self.node_count = 0
        self.unit_templates = OrderedDict()

    def get(self, key):
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key][0]

    def store(self, key, options, stats):
        # Bound both small entries and the combined size of alternative patches.
        count = sum(len(patch.nodes) for patches in options.values() for patch in patches)
        if count > self.MAX_NODES:
            return
        while self.entries and (len(self.entries) >= 1024 or self.node_count + count > self.MAX_NODES):
            _, (_, evicted_count) = self.entries.popitem(last=False)
            self.node_count -= evicted_count
        self.entries[key] = ((options, stats), count)
        self.node_count += count


def _prefer_ring_cost(candidate, incumbent):
    """Compare split count, accumulated errors, and worst cell quality in order."""
    if candidate[0] != incumbent[0]:
        return candidate[0] < incumbent[0]
    for i in (1, 2, 3):
        a, b = candidate[i], incumbent[i]
        # Alignment and spacing accumulate squared dimensionless residuals.
        # Compare in residual units so roundoff near a perfect fit is a tie.
        if i < 3:
            a, b = sqrt(a), sqrt(b)
        if not isclose(a, b, rel_tol=_SCORE_EPS, abs_tol=_SCORE_EPS):
            return a < b
    return False


def _xyz(points):
    return np.column_stack((np.asarray(points), np.zeros(len(points))))


def seam_states(seam, tol, *, dense_section_id=None, numeric_tol=0.):
    """Prescribe a midpoint for dense sublayers; otherwise offer both seam states."""
    points = _xyz(seam.points)
    lengths = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    if not len(lengths) or np.any(lengths <= tol):
        raise QuadLayerError("a section seam has no usable length",
                             code="unmeshable_section_layout", seam_id=seam.id)
    if dense_section_id is not None:
        midpoint = (points[0] + points[-1]) / 2
        if len(points) == 2 and lengths[0] / 2 > tol:
            return {3: np.vstack((points[0], midpoint, points[-1]))}
        if len(points) == 3 and np.linalg.norm(points[1] - midpoint) <= numeric_tol:
            return {3: points}
        raise QuadLayerError("dense sublayers require exactly one usable midpoint on each seam",
                             code="unmeshable_section_layout", section_id=dense_section_id,
                             seam_id=seam.id, pattern_ids=list(seam.pattern_ids))
    longest = int(np.argmax(lengths))
    midpoint = np.r_[(points[longest, :2] + points[longest + 1, :2]) / 2, 0.0]
    return {len(points): points,
            len(points) + 1: np.insert(points, longest + 1, midpoint, axis=0)}


def solve_section_ring(sections, states, candidates):
    """Minimize parity splits, then the worst LINE cut angle and additive errors."""
    for section, following in zip(sections, sections[1:] + sections[:1]):
        if section.right_seam != following.left_seam:
            raise QuadLayerError("sections do not form a shared-seam ring",
                                 code="unmeshable_section_layout", section_id=section.id)
    first_states = sorted(states[sections[0].left_seam])
    # A later, larger angle can mask an earlier peak. Determine the feasible
    # bottleneck first, then optimize the additive costs under that limit.
    unreachable = (float("inf"), float("inf"))
    optimum = unreachable
    for initial in first_states:
        peaks = {initial: (0, 0.0)}
        for options in candidates:
            following = {}
            for (left, right), patch in options.items():
                if left in peaks:
                    info = patch.diagnostics
                    splits, peak = peaks[left]
                    score = (splits + ("parity_split_index" in info),
                             max(peak, info.get("fixed_bridge_angle", info.get("max_alignment_angle", 0.0))))
                    following[right] = min(following.get(right, unreachable), score)
            peaks = following
        optimum = min(optimum, peaks.get(initial, unreachable))
    _, peak_limit = optimum
    if not np.isfinite(peak_limit):
        raise QuadLayerError("no compatible seam states close the section ring",
                             code="unmeshable_seam_assignment", stage="seam_solver",
                             section_ids=[section.id for section in sections])

    best_cost, best_path = None, None
    for initial in first_states:
        current = {initial: (0, 0.0, 0.0, 0.0)}
        parents = []
        for options in candidates:
            following, previous = {}, {}
            for (left, right), patch in sorted(options.items()):
                info = patch.diagnostics
                angle = info.get("fixed_bridge_angle", info.get("max_alignment_angle", 0.0))
                if left not in current or (angle > peak_limit and not isclose(
                        angle, peak_limit, rel_tol=_SCORE_EPS, abs_tol=np.degrees(_SCORE_EPS))):
                    continue
                splits, alignment, error, quality = current[left]
                shear = info.get("fixed_bridge_mean_squared_shear", getattr(patch, "alignment_error", 0.0))
                score = (splits + ("parity_split_index" in info),
                         alignment + shear,
                         error + patch.size_error, max(quality, patch.quality))
                if right not in following or _prefer_ring_cost(score, following[right]):
                    following[right], previous[right] = score, left
            current = following
            parents.append(previous)
        if initial in current and (best_cost is None or _prefer_ring_cost(current[initial], best_cost)):
            path = []
            right = initial
            for previous in reversed(parents):
                left = previous[right]
                path.append((left, right))
                right = left
            best_cost, best_path = current[initial], tuple(reversed(path))
    return best_path


def _source_ids(section):
    return np.asarray([*section.source_chains[0],
                       *(node for chain in section.source_chains[1:] for node in chain[1:])],
                      dtype=np.int64)


def _quality_summary(nodes, quads):
    aspect, scaled = quad_shape(nodes[quads, :2])
    return {"max_aspect_ratio": float(aspect.max()),
            "min_scaled_jacobian": float(scaled.min()),
            "worst_score": float(max(aspect.max(), 1.0 / scaled.min()))}


def _corner_validator(data):
    """Check each proposed unit in the frame and fixed coordinates used at commit."""
    fixed_ids = np.union1d(data["frozen"], data.get("outline_anchor_ids", np.empty(0, dtype=int)))
    fixed = {tuple(data["xy"][i]): data["_source_mesh"].nodes[i, :2] for i in fixed_ids}

    def validate(nodes, quads):
        local = nodes[:, :2]
        world = local * data["scale"] + data["origin"]
        for i, point in enumerate(local):
            anchor = fixed.get(tuple(point))
            if anchor is not None:
                world[i] = anchor
        if not resolved_quad_turns(local[quads], world[quads], data["scale"]):
            raise ValueError("corner unit has an unresolved turn in model coordinates")
    return validate


def _aligned_ring(nodes, plan, data):
    """Recognize an all-rectangular ring before exploring alternate seam states."""
    if (plan.diagnostics["dense_sections"] or data.get("_frozen_seam_pairs")
            or any(len(seam.points) != 2 for seam in plan.seams)):
        return False
    tol = data["numeric_tol"]
    fixed = data.get("fixed_outer_boundary", False)
    for section in plan.sections:
        outer = np.asarray(section.outer_boundary)
        if section.kind == "OUTER":
            if len(outer) != 3:
                return False
            continue
        if section.kind != "LINE":
            return False
        source = nodes[np.asarray(section.source_chains[0]), :2]
        axis = int(np.argmax(np.abs(outer[-1] - outer[0])))
        stations = source[:, axis]
        if np.ptp(source[:, 1-axis]) > tol or np.ptp(outer[:, 1-axis]) > tol:
            return False
        if fixed:
            if len(source) != len(outer) or np.max(abs(stations - outer[:, axis])) > tol:
                return False
        elif (len(outer) != 2 or np.max(abs(stations[[0, -1]] - outer[:, axis])) > tol
              or np.max(abs(abs(np.diff(stations)) - data["h"])) > tol):
            return False
    return True


def fill_sections(nodes, plan, data, *, element_offset=0):
    """Stage a layer; no caller-owned mesh data is changed during candidate search."""
    if _aligned_ring(nodes, plan, data):
        try:
            result = _fill_sections(nodes, plan, dict(data, _skip_fixed_rematch=True),
                                    element_offset=element_offset, base_seams_only=True)
        except QuadLayerError:
            pass
        else:
            staged, quads, _, _ = result
            # Unit construction and exact cell counts certify the fast path.
            # A coarser sampling or a subdivided corner can still need search.
            expected = sum(len(s.source_chains[0]) - 1 if s.kind == "LINE" else 1 for s in plan.sections)
            if len(quads) == expected and quad_shape(staged[quads, :2])[1].min() >= 1. - _SCORE_EPS:
                if any(span[-1] >= MIN_PROJECTED_ASPECT * data["h"]
                       for span in data.get("line_coarsen_depths", ())):
                    # A perfectly rectangular current ring can still leave narrow
                    # pitches on the next front. Keep the fast result if no pair improves it.
                    try:
                        trial = _fill_sections(nodes, plan, data.copy(), element_offset=element_offset)
                    except (GeometryToleranceError, QuadLayerError):
                        return result
                    if trial[3].get("line_coarsenings"):
                        data["_selected_line_coarsening"] = True
                        return trial
                return result
    return _fill_sections(nodes, plan, data, element_offset=element_offset)


def _fill_sections(nodes, plan, data, *, element_offset, base_seams_only=False):
    tol, h = data["tol"], data["h"]
    limit = data.get("max_added_elements")
    fixed_outer_boundary = data.get("fixed_outer_boundary", False)
    seed_only = data.get("_skip_fixed_rematch", False)
    frozen_pairs = data.get("_frozen_seam_pairs", {})
    validate_corner = _corner_validator(data)
    dense_section_ids = {record["section_id"] for record in plan.diagnostics["dense_sections"]}
    expanded_seams = {r["seam_id"] for r in plan.diagnostics["dense_mappings"]
                      if r["reason"] == "expanded_contact"}
    preflight_element_limit(plan, data, dense_section_ids)
    dense_seams = {} if fixed_outer_boundary else {
        record[key]: record["section_id"] for record in plan.diagnostics["dense_sections"]
        for key in ("left_seam", "right_seam")}
    states = {seam.id: seam_states(seam, tol, dense_section_id=dense_seams.get(seam.id),
                                  numeric_tol=data["numeric_tol"])
              for seam in plan.seams}
    if base_seams_only:
        states = {k: {2: values[2]} for k, values in states.items()}
    candidates = []
    line_stats = {}
    limit_errors = []
    # One selection can try several reservations on the same frozen layer.
    # Keep the unchanged sections' seam-state options for the cyclic solver.
    option_cache = None if base_seams_only else data.get("_section_option_cache")
    for index, section in enumerate(plan.sections):
        source_chains = tuple(nodes[np.asarray(chain, dtype=int)] for chain in section.source_chains)
        outer = _xyz(section.outer_boundary)
        options = {}
        rejected = []
        section_limit_errors = []
        constraint_errors = []
        sampling_cache = {}
        left_states, right_states = states[section.left_seam], states[section.right_seam]
        line_cache = None
        if section.kind == "LINE":
            line_cache = data.get("_line_option_cache")
            widened = (section.id in dense_section_ids and
                       (section.left_seam in expanded_seams or section.right_seam in expanded_seams))
            line_stats[section.id] = {"line_planner": "projection", "unit_trial_count": 0,
                                      "local_repair_count": 0, "outer_count_attempts": 0,
                                      "direct_quad_count": 0}
            line_parameters = dict(
                best_only=seed_only, _seed_only=seed_only, max_added_elements=limit,
                fixed_outer_boundary=fixed_outer_boundary,
                max_transition_count=data.get("max_transition_count", DEFAULT_MAX_TRANSITION_COUNT),
                min_size_ratio=data.get("min_size_ratio"), max_size_ratio=data.get("max_size_ratio"),
                size_band_active=section.id not in dense_section_ids,
                dense_sublayers=not fixed_outer_boundary and section.id in dense_section_ids,
                proportional_cuts=widened, _numeric_tol=data["numeric_tol"],
                allow_parity_split=section.left_seam in dense_seams or section.right_seam in dense_seams)
        if line_cache is not None:
            sampling_cache["unit_geometry"] = {"shared_templates": line_cache.unit_templates}
            line_key = (source_chains[0].tobytes(), outer.tobytes(),
                        tuple(s.tobytes() for s in left_states.values()),
                        tuple(s.tobytes() for s in right_states.values()),
                        h, tol, tuple(line_parameters.items()))
            cached = line_cache.get(line_key)
            if cached is not None:
                options, line_stats[section.id] = cached
                candidates.append(options)
                continue
        if option_cache is not None:
            cache_key = (section.kind, section.corner, section.source_chains, outer.tobytes(),
                         tuple(s.tobytes() for s in left_states.values()),
                         tuple(s.tobytes() for s in right_states.values()),
                         section.id in dense_section_ids, section.kind == "LINE" and widened,
                         section.left_seam in dense_seams or section.right_seam in dense_seams)
            if cache_key in option_cache:
                options, stats = option_cache[cache_key]
                if stats is not None:
                    line_stats[section.id] = stats
                candidates.append(options)
                continue
        for left_count, left in states[section.left_seam].items():
            for right_count, right in states[section.right_seam].items():
                attempt_stats = {}
                try:
                    if section.kind == "LINE":
                        patches = plan_line(source_chains[0], outer, left, right, h, tol,
                                            _diagnostics=attempt_stats, _sampling_cache=sampling_cache,
                                            **line_parameters)
                    else:
                        corner = np.r_[plan.front[section.corner], 0.0]
                        patches = plan_corner(section.kind, source_chains, outer, left, right,
                                              corner, h, tol, max_added_elements=limit,
                                              fixed_outer_boundary=fixed_outer_boundary,
                                              validate_unit=validate_corner)
                        if patches:
                            # Corner front sampling retains its existing target-size policy.
                            patches = [min(patches, key=lambda p: (p.size_error, p.quality))]
                    if patches:
                        for candidate in patches:
                            check_element_limit(len(candidate.quads), limit,
                                                stage="section_builder", section_id=section.id)
                        options[left_count, right_count] = patches
                    else:
                        counts = "fixed outer count" if fixed_outer_boundary else "bounded projection candidates"
                        rejected.append(f"{left_count}/{right_count}: {counts} "
                                        "have no valid unit assembly")
                except ElementLimitExceeded as error:
                    error.context.setdefault("section_id", section.id)
                    section_limit_errors.append(error)
                except QuadLayerError as error:
                    if error.code != "line_constraints_infeasible":
                        raise
                    constraint_errors.append(error)
                    rejected.append(f"{left_count}/{right_count}: {error}")
                except ValueError as error:
                    rejected.append(f"{left_count}/{right_count}: {error}")
                finally:
                    if section.kind == "LINE":
                        stats = line_stats[section.id]
                        for key in ("unit_trial_count", "local_repair_count", "outer_count_attempts",
                                    "direct_quad_count", "fixed_pair_states"):
                            if key in attempt_stats:
                                stats[key] = stats.get(key, 0) + attempt_stats[key]
        if not options:
            if section_limit_errors:
                raise section_limit_errors[0]
            if len(constraint_errors) == len(states[section.left_seam]) * len(states[section.right_seam]):
                error = constraint_errors[0]
                error.context.update(section_id=section.id, causes=sorted(set(rejected)))
                raise error
            raise QuadLayerError("no seam pair can build this section with direct units",
                                 code="unmeshable_section_layout", stage="section_builder",
                                 section_id=section.id, kind=section.kind,
                                 source_edge=section.source_edge, corner=section.corner,
                                 pattern_ids=section.pattern_ids, causes=sorted(set(rejected)),
                                 **line_stats.get(section.id, {}))
        candidates.append(options)
        if option_cache is not None and not section_limit_errors:
            option_cache[cache_key] = options, line_stats.get(section.id)
        if line_cache is not None and not section_limit_errors:
            line_cache.store(line_key, options, line_stats[section.id])
        limit_errors.extend(section_limit_errors)
    try:
        eligible = candidates.copy()
        for i, pair in frozen_pairs.items():
            eligible[i] = {pair: candidates[i][pair]} if pair in candidates[i] else {}
        seeds = [{pair: patches[0] for pair, patches in row.items()} for row in eligible]
        selected = solve_section_ring(plan.sections, states, seeds)
    except QuadLayerError as error:
        if error.code == "unmeshable_seam_assignment" and limit_errors:
            raise limit_errors[0]
        raise
    baseline = [row[pair] for row, pair in zip(seeds, selected)]
    chosen = list(zip(selected, baseline)) if seed_only else select_patches(
        plan.sections, eligible, sum(len(p.quads) for p in baseline), limit)
    fixed_rematched = any(p is not seed for (_, p), seed in zip(chosen, baseline))
    data["_selected_fixed_rematch"] = fixed_rematched
    coarsenings = []
    if data.get("line_coarsen_depths") and not seed_only and not fixed_outer_boundary:
        chosen, coarsenings = select_coarsenings(plan, eligible, chosen, data, limit)
        data["_selected_line_coarsening"] = bool(coarsenings)
    selected = [pair for pair, _ in chosen]
    # Preserve all feasible seam pairs for diagnostics; assemble only winners.
    candidates = [{**{k: v[0] for k, v in row.items()}, pair: winner}
                  for row, (pair, winner) in zip(candidates, chosen)]
    added_elements = sum(len(options[pair].quads) for options, pair in zip(candidates, selected))
    check_element_limit(added_elements, limit, stage="selected_layer")
    source_ids = np.unique(data["frozen"])
    boundary_ids = source_ids
    if "outline_anchor_ids" in data:
        boundary_ids = np.union1d(source_ids, data["outline_anchor_ids"])
    pool = _NodePool(nodes, boundary_ids, tol)

    seam_ids, seam_details = {}, []
    for section, (left, right) in zip(plan.sections, selected):
        for seam_id, count in ((section.left_seam, left), (section.right_seam, right)):
            if seam_id in seam_ids:
                if len(seam_ids[seam_id]) != count:
                    raise AssertionError("cyclic solver selected inconsistent shared seams")
                continue
            points = states[seam_id][count]
            ids = np.asarray([pool.boundary_node(point[:2]) for point in points], dtype=np.int64)
            seam_ids[seam_id] = ids
            seam_details.append({"seam_id": seam_id, "node_count": count,
                                 "node_ids": ids.tolist(),
                                 "owners": list(plan.seams[seam_id].owners),
                                 "pattern_ids": list(plan.seams[seam_id].pattern_ids)})

    patches, details, units, front_ids = [], [], [], []
    offset = int(element_offset)
    for section, pair, options in zip(plan.sections, selected, candidates):
        patch = options[pair]
        boundary = set(np.concatenate((patch.source_ids, patch.outer_ids,
                                       patch.left_ids, patch.right_ids)).tolist())
        mapping = np.empty(len(patch.nodes), dtype=np.int64)
        for local, point in enumerate(patch.nodes):
            if local in boundary:
                mapping[local] = pool.boundary_node(point[:2])
            else:
                point = point.copy()
                point[2] = 0.0
                mapping[local] = pool.interior_nodes(point[None])[0]
        if (not np.array_equal(mapping[patch.left_ids], seam_ids[section.left_seam])
                or not np.array_equal(mapping[patch.right_ids], seam_ids[section.right_seam])
                or not np.array_equal(mapping[patch.source_ids], _source_ids(section))):
            raise QuadLayerError("a section changed a canonical boundary chain",
                                 code="invalid_section_boundary", section_id=section.id)
        quads = mapping[patch.quads]
        patches.append(quads)
        front_ids.extend(mapping[patch.outer_ids].tolist())
        sampling_details = {}
        if section.kind == "LINE":
            sampling_details = {key: value for key, value in patch.diagnostics.items()
                                if key not in line_stats[section.id] and key != "bridge_score"}
            if "midline_ids" in sampling_details:
                sampling_details["midline_ids"] = mapping[sampling_details["midline_ids"]].tolist()
            if "parity_split_index" in sampling_details:
                index = sampling_details.pop("parity_split_index")
                sampling_details["parity_split_node"] = int(mapping[patch.outer_ids[index]])
        if "line_sampling" in sampling_details:
            forced_ids = []
            forced = patch.diagnostics["forced_short_intervals"]
            if forced:
                endpoint_ids = {tuple(patch.nodes[i, :2]): int(mapping[i]) for i in patch.outer_ids}
                if len(endpoint_ids) != len(patch.outer_ids):
                    raise QuadLayerError("a mandatory LINE interval lost its endpoint",
                                         code="invalid_section_boundary", section_id=section.id)
                for interval in forced:
                    try:
                        forced_ids.append([endpoint_ids[tuple(interval[name])] for name in ("start", "end")])
                    except KeyError as error:
                        raise QuadLayerError("a mandatory LINE interval lost its endpoint",
                                             code="invalid_section_boundary", section_id=section.id) from error
            sampling_details["_forced_interval_ids"] = forced_ids
        details.append({"section_id": section.id, "kind": section.kind,
                        "source_edge": section.source_edge, "corner": section.corner,
                        "pattern_ids": list(section.pattern_ids),
                        "source_chains": [list(chain) for chain in section.source_chains],
                        "left_seam": section.left_seam, "right_seam": section.right_seam,
                        "left_num": pair[0], "right_num": pair[1],
                        "feasible_seam_pairs": [list(pair) for pair in sorted(options)],
                        "left_ids": mapping[patch.left_ids].tolist(),
                        "right_ids": mapping[patch.right_ids].tolist(),
                        "outer_ids": mapping[patch.outer_ids].tolist(),
                        "unit_ids": list(range(len(units), len(units) + len(patch.units))),
                        "element_start": offset, "element_end": offset + len(quads),
                        "_polygon_ids": mapping[np.concatenate((patch.source_ids, patch.right_ids[1:],
                                                patch.outer_ids[::-1][1:], patch.left_ids[::-1][1:]))].tolist(),
                        "size_error": patch.size_error,
                        "quality": patch.quality, **line_stats.get(section.id, {}),
                        **deepcopy(sampling_details)})
        for record in patch.units:
            units.append({**record, "boundary_counts": list(record["boundary_counts"]),
                          "unit_id": len(units), "section_id": section.id,
                          "element_start": offset + record["element_start"],
                          "element_end": offset + record["element_end"],
                          "_polygon_ids": mapping[record["_polygon_ids"]].tolist()})
            if "_fixed_interior" in record:
                units[-1]["_fixed_interior"] = mapping[record["_fixed_interior"]].tolist()
        offset += len(quads)
    index = _PointIndex(pool, front_ids)
    outline = [index.on_segment(a, b) for a, b in zip(plan.front, np.roll(plan.front, -1, axis=0))]
    result_nodes = pool.array()
    result_quads = np.vstack(patches)
    diagnostics = {"path": "sections", "sections": dict(Counter(s.kind for s in plan.sections)),
                   "section_count": len(plan.sections), "block_count": len(plan.sections),
                   "parity_solver": "section_cyclic_dp", "section_details": details,
                   "seam_states": sorted(seam_details, key=lambda s: s["seam_id"]),
                   "units": units, "unit_count": len(units),
                   "unit_builders": dict(Counter(unit["method"] for unit in units)),
                   "line_planner": "projection",
                   "line_unit_trial_count": sum(s["unit_trial_count"] for s in line_stats.values()),
                   "line_direct_quad_count": sum(s["direct_quad_count"] for s in line_stats.values()),
                   "line_local_repair_count": sum(s["local_repair_count"] for s in line_stats.values())}
    if fixed_outer_boundary:
        diagnostics.update(fixed_rematched=fixed_rematched,
                           line_fixed_pair_states=sum(s.get("fixed_pair_states", 0) for s in line_stats.values()))
    if coarsenings:
        diagnostics["line_coarsenings"] = coarsenings
    return result_nodes, result_quads, outline, diagnostics


def finalize_diagnostics(world_nodes, nodes, quads, diagnostics, plan, data, *, element_offset):
    """Validate final LINE spacing and report geometry by its committed IDs."""
    for seam in diagnostics["seam_states"]:
        seam["points"] = world_nodes[seam["node_ids"], :2].tolist()
    aspect, scaled = quad_shape(world_nodes[quads, :2])
    scores = np.maximum(aspect, 1 / scaled)
    for record in [*diagnostics["section_details"], *diagnostics["units"]]:
        record.pop("_fixed_interior", None)
        record["polygon"] = world_nodes[record.pop("_polygon_ids"), :2].tolist()
        record["quality"] = float(scores[record["element_start"] - element_offset:
                                         record["element_end"] - element_offset].max())
        if "internal_cuts" in record:
            source = nodes[record["source_chains"][0]]
            outer = nodes[record["outer_ids"]]
            mean, peak = alignment_metrics(source, outer, record["internal_cuts"], data["tol"])
            record.update(alignment_error=mean, max_connector_shear=peak,
                          max_alignment_angle=float(np.degrees(np.arctan(peak))))
        if "_forced_interval_ids" in record:
            record["forced_short_intervals"] = [
                {"start": world_nodes[a, :2].tolist(), "end": world_nodes[b, :2].tolist(),
                 "length": float(np.hypot.reduce(world_nodes[b, :2] - world_nodes[a, :2]))}
                for a, b in record.pop("_forced_interval_ids")]
        if record.get("kind") == "LINE":
            points = world_nodes[record["outer_ids"], :2]
            h = data["h"] * data["scale"]
            gaps = validate_spacing(points, h, data["min_size_ratio"],
                                    record.get("forced_short_intervals", ()), data["max_size_ratio"],
                                    size_band_active=record["size_band_active"])
            record.update(min_outer_spacing=float(gaps.min()), max_outer_spacing=float(gaps.max()),
                          size_error=float(np.mean((gaps / h - 1) ** 2)))
    details = diagnostics["section_details"]
    diagnostics["outer_size_error"] = sum(d["size_error"] for d in details)
    diagnostics["line_alignment_error"] = sum(d.get("alignment_error", 0.) for d in details)
    diagnostics["max_alignment_angle"] = max(d.get("max_alignment_angle", 0.) for d in details)
    seams = {record["seam_id"]: record for record in diagnostics["seam_states"]}
    mapped_dense = {}
    for record in plan.diagnostics.get("dense_seams", ()):
        ids = seams[record["seam_id"]]["node_ids"]
        first, last = ids[0], ids[-1]
        edge = record["source_edge"]
        limit = 0. if record["gap_limited"] else data["dense_mapping_angle"]
        valid, angle = dense_angle(nodes[first, :2], nodes[last, :2], data["directions"][edge],
                                   data["normals"][edge], record["endpoint"], limit)
        if not valid:
            raise QuadLayerError("represented dense seam exceeds its angular interval",
                                 code="unmeshable_section_layout", seam_id=record["seam_id"])
        record.update(target=world_nodes[last, :2].tolist(), angle=angle)
        mapped_dense[record["seam_id"]] = record
    for record in plan.diagnostics.get("dense_mappings", ()):
        if record.get("status") == "mapped":
            matched = mapped_dense[record["seam_id"]]
            record.update(target=matched["target"], angle=matched["angle"])
