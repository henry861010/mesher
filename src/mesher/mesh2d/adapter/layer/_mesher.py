"""Transactional growth of a conforming Quad4 layer around a frozen boundary."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np
from ....tolerance import GeometryTolerance, GeometryToleranceError, resolve_tolerance
from numpy.typing import ArrayLike

from ...model import Mesh2D
from ._constrained_layer import build_constrained_layer, plan_constrained_layer
from ._errors import geometric_errors, layer_error
from ._fixed_boundary import (fixed_boundary_nodes, prepare_fixed_boundary,
                              restore_fixed_boundary)
from ._geometry import area
from ._limits import check_element_limit
from ._old_mesh import edge_membership, old_edge_keys
from ._line_policy import (DEFAULT_DENSE_MIN_GAP_RATIO, DEFAULT_MAX_TRANSITION_COUNT,
                           validate_dense_parameters, validate_line_parameters)
from ._planning.front import (_expansion_distances, _front, _normalize_outline_o,
                              _specified_front, validate_min_expand_ratio)
from ._planning.source import _fail, _prepare, _validate_old_patterns
from ._planning.sections import partition_sections
from ._construction.sections import fill_sections, finalize_diagnostics, _quality_summary
from ._construction.smoothing import smooth_selected_units
from ._types import (PreparedLayerSource, QuadLayerError, QuadLayerResult,
                     QuadSectionPlan, UnmeshableDirectQuadLayout)


def _validate_patch(*args):
    # Isolated validator is also an injectable final transaction boundary.
    from ._validation import validate_patch
    return validate_patch(*args)


def _world_nodes(nodes, source_mesh, data):
    """Restore staged nodes while retaining every source coordinate exactly."""
    result = nodes.copy()
    count = len(source_mesh.nodes)
    result[count:, :2] = nodes[count:, :2] * data["scale"] + data["origin"]
    result[:count] = source_mesh.nodes
    restored = (result[count:, :2] - data["origin"]) / data["scale"]
    if (not np.all(np.isfinite(result))
            or np.any(np.abs(restored - nodes[count:, :2]) > data["numeric_tol"])):
        raise UnmeshableDirectQuadLayout("mapping new nodes back exceeds the geometric tolerance",
                                        stage="world_coordinates")
    data["tolerance"].check_resolution(result[count:, :2], stage="world_coordinates", source="layer")
    return result


def _world_repair_diagnostics(value, data, key=None):
    if key in {"polygon", "mouth_points"}:
        return (np.asarray(value)[..., :2] * data["scale"] + data["origin"]).tolist()
    if key in {"boundary_element_size", "max_element_size", "ring_target_sizes"}:
        return (np.asarray(value) * data["scale"]).tolist()
    if isinstance(value, dict):
        return {name: _world_repair_diagnostics(item, data, name) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_world_repair_diagnostics(item, data) for item in value]
    return value


def _normalized_mesh(mesh, data):
    return Mesh2D(np.column_stack((data["xy"], np.zeros(len(mesh.nodes)))), mesh.elements)


def _repair_proposals(mesh, outline, size, patterns, ratio, policy, floor, free_space, owner, *, geometric_order=False):
    """Find possible repair footprints on the common, unstaged full-layer geometry."""
    from ._repair.slots import repair_proposals
    data = _prepare(mesh, outline, size, patterns, ratio, policy, _geometric_order=geometric_order)
    if area(data["source"]) >= 0:
        return [], []
    data.update(min_expand_ratio=floor, growth_space=free_space, source_owner=owner)
    _expansion_distances(data)
    return repair_proposals(_normalized_mesh(mesh, data), data)


def _prepare_layer_source(mesh, outline_i, element_size, pattern_lines, expand_ratio, tolerance,
                          *, min_expand_ratio=None, expand_size=None, repair_slots=True,
                          max_added_elements=None, repair_max_element_size=None, outline_o=None,
                          free_space=None, source_owner=None, defer_blocked=False, reserved_repairs=(),
                          orthogonal_repairs_only=False, repair_features=None, joined_oblique=False, geometric_order=False):
    """Validate and repair the source before choosing or clipping its outer front."""
    min_expand_ratio = validate_min_expand_ratio(min_expand_ratio)
    try:
        tolerance = resolve_tolerance(tolerance)
    except (TypeError, ValueError, OverflowError) as error:
        raise QuadLayerError("tolerance must be finite and positive", code="invalid_input",
                             stage="input_validation", parameter="tolerance") from error
    if not isinstance(repair_slots, (bool, np.bool_)):
        _fail("repair_slots must be a boolean", stage="input_validation", parameter="repair_slots")
    if repair_max_element_size is not None:
        if (isinstance(repair_max_element_size, (bool, np.bool_))
                or not isinstance(repair_max_element_size, (int, float, np.integer, np.floating))):
            _fail("repair_max_element_size must be a finite positive scalar or None",
                  stage="input_validation", parameter="repair_max_element_size")
        try:
            repair_max_element_size = float(repair_max_element_size)
        except (ValueError, OverflowError) as error:
            raise QuadLayerError("repair_max_element_size must be a finite positive scalar",
                                 code="invalid_input", stage="input_validation",
                                 parameter="repair_max_element_size") from error
        if not np.isfinite(repair_max_element_size) or repair_max_element_size <= 0:
            _fail("repair_max_element_size must be finite and positive",
                  stage="input_validation", parameter="repair_max_element_size")
    try:
        data = _prepare(mesh, outline_i, element_size, pattern_lines, expand_ratio, tolerance,
                        expand_size=expand_size, _joined_oblique=joined_oblique, _geometric_order=geometric_order)
    except QuadLayerError as error:
        error.context.setdefault("stage", "input_validation")
        raise
    data["min_expand_ratio"] = min_expand_ratio
    target = None if outline_o is None else _normalize_outline_o(outline_o, data)
    def standalone_space(source_mesh, source):
        from .._growth_space import GrowthSpace
        return GrowthSpace.from_mesh(source_mesh, source["frozen"][:, 0],
                                     None if target is None else target[0], tolerance)

    standalone = free_space is None
    if standalone:
        source_owner = 0
        if len(data["pattern_records"]):
            free_space = standalone_space(mesh, data)
    data.update(growth_space=free_space, source_owner=source_owner,
                orthogonal_repairs_only=orthogonal_repairs_only)
    try:
        _validate_old_patterns(mesh, data)
    except QuadLayerError as error:
        error.context.setdefault("stage", "pattern_validation")
        raise
    working = mesh
    repair_diagnostics = {"slot_repairs": [], "corner_repairs": [], "repair_added_nodes": 0,
                          "repair_added_elements": 0}
    prepared_source = None
    if repair_slots and area(data["source"]) < 0:
        from ._repair.slots import _repair_features, repair_slots as stage_repairs
        _expansion_distances(data)
        normalized = _normalized_mesh(mesh, data)
        # Repair sampling uses element_size; coverage and the front use expand_h.
        repair_cap = (None if repair_max_element_size is None else
                      min(repair_max_element_size, float(element_size)) / data["scale"])
        blocked = [] if defer_blocked else None
        try:
            if repair_features is None:
                repair_features = _repair_features(data)
            repair = stage_repairs(normalized, data, max_added_elements=max_added_elements,
                                   repair_max_element_size=repair_cap,
                                   blocked_repairs=blocked, reserved_repairs=reserved_repairs,
                                   features=repair_features,
                                   standalone_space=(lambda: standalone_space(mesh, data))
                                   if free_space is None else None)
        except QuadLayerError as error:
            error.context.setdefault("stage", "slot_repair")
            raise
        if repair is not None:
            original_data = data
            working = Mesh2D(_world_nodes(repair.mesh.nodes, mesh, data), repair.mesh.elements)
            if (not np.array_equal(working.nodes[:len(mesh.nodes)], mesh.nodes)
                    or not np.array_equal(working.elements[:len(mesh.elements)], mesh.elements)):
                _fail("slot repair modified original mesh data", stage="slot_repair")
            repair_diagnostics = _world_repair_diagnostics(repair.diagnostics, data)
            repair_diagnostics.update(
                repair_added_nodes=len(working.nodes) - len(mesh.nodes),
                repair_added_elements=len(working.elements) - len(mesh.elements),
                prepared_outline=[int(node) for chain in repair.outline for node in chain[:-1]],
                edge_provenance=[list(map(int, edges)) for edges in repair.provenance])
            try:
                data = _prepare(working, repair.outline, element_size, original_data["pattern_records"].index,
                                expand_ratio, tolerance, expand_size=expand_size,
                                _semantic_directions=repair.directions, _frame=original_data)
            except QuadLayerError as error:
                error.context.setdefault("stage", "repair_outline")
                raise
            if standalone and len(data["pattern_records"]):
                free_space = standalone_space(working, data)
            data.update(min_expand_ratio=min_expand_ratio, growth_space=free_space,
                        source_owner=source_owner)
            data["_oblique_repair"] = repair.oblique_mouth
            data["_original_data"] = original_data
            prepared_source = PreparedLayerSource(
                working.nodes, working.elements, tuple(repair_diagnostics["prepared_outline"]),
                len(mesh.nodes), len(mesh.elements), tolerance=data["tolerance"])
            try:
                _validate_old_patterns(working, data)
            except QuadLayerError as error:
                error.context.setdefault("stage", "pattern_validation")
                raise
        if blocked:
            repair_diagnostics["blocked_repairs"] = blocked
    data["_source_mesh"] = working
    data["_repair_diagnostics"] = repair_diagnostics
    if defer_blocked:
        data["_repair_features"] = repair_features or []
    return data, target, prepared_source


def _check_standalone_contact(data, target):
    """A standalone plan cannot join a foreign component that lies in its annulus."""
    mesh = data["_source_mesh"]
    keys = old_edge_keys(mesh.elements, data, boundary_only=True)
    source = np.sort(data["frozen"], axis=1)
    source = source[np.lexsort((source[:, 1], source[:, 0]))]
    foreign = keys[~edge_membership(keys, source)]
    if not len(foreign):
        return
    from .._growth_space import annulus_blocker_edge

    blocked = annulus_blocker_edge(data, data["xy"][foreign], foreign,
                                  () if target is None else target[0])
    if blocked is not None:
        raise QuadLayerError("the layer meets existing material and needs joint contact meshing",
                             code="topology_change", stage="expansion", reason="blocked_front",
                             blocker={"kind": "seed", "edge": foreign[blocked].tolist()})


def _prepare_plan(mesh, outline_i, element_size, pattern_lines, expand_ratio, tolerance,
                  *, min_expand_ratio=None, expand_size=None, repair_slots=True, max_added_elements=None,
                  repair_max_element_size=None, outline_o=None, fixed_outer_boundary=False,
                  small_element_size=None, small_element_group_count=0, dense_mapping_angle=30.0,
                  dense_min_gap_ratio=DEFAULT_DENSE_MIN_GAP_RATIO, _dense_seam_targets=None,
                  _dense_gap_limited=(), _prepared_source=None):
    if not isinstance(fixed_outer_boundary, (bool, np.bool_)):
        _fail("fixed_outer_boundary must be a boolean", stage="input_validation",
              parameter="fixed_outer_boundary")
    if fixed_outer_boundary and outline_o is None:
        _fail("fixed_outer_boundary requires outline_o", stage="input_validation",
              parameter="outline_o")
    small_element_size, small_element_group_count, dense_mapping_angle, dense_min_gap_ratio = (
        validate_dense_parameters(small_element_size, small_element_group_count,
                                  dense_mapping_angle, dense_min_gap_ratio))
    if _prepared_source is None:
        data, target, prepared_source = _prepare_layer_source(
            mesh, outline_i, element_size, pattern_lines, expand_ratio, tolerance,
            min_expand_ratio=min_expand_ratio, expand_size=expand_size, repair_slots=repair_slots,
            max_added_elements=max_added_elements, repair_max_element_size=repair_max_element_size,
            outline_o=outline_o)
    else:
        # All accepted repairs are already present. Neighboring layers and the global
        # grid may have appended cells or fixed target IDs since this source was staged.
        prior = _prepared_source
        data = _prepare(mesh, prior["ids"], element_size, prior["pattern_records"].index, expand_ratio, tolerance,
                        expand_size=expand_size, _frame=prior, _semantic_directions=prior["directions"])
        data.update(min_expand_ratio=prior["min_expand_ratio"], growth_space=prior["growth_space"],
                    source_owner=prior["source_owner"], _source_mesh=mesh,
                    _repair_diagnostics=prior["_repair_diagnostics"])
        for key in ("expansion", "snapped", "supports", "narrow_bands", "edge_guide_offsets",
                    "front", "inner", "outer"):
            data[key] = prior[key].copy()
        if prior.get("join_anchors"):
            data["join_anchors"] = (np.asarray(prior["join_anchors"]) - data["origin"]) / data["scale"]
        if prior.get("join_row_guides"):
            data["join_row_guides"] = prior["join_row_guides"]
        target = None if outline_o is None else _normalize_outline_o(outline_o, data)
        prepared_source = None
    repair_diagnostics = data["_repair_diagnostics"]
    data.update(fixed_outer_boundary=bool(fixed_outer_boundary),
                small_element_size=small_element_size,
                small_element_group_count=small_element_group_count,
                dense_mapping_angle=dense_mapping_angle, dense_min_gap_ratio=dense_min_gap_ratio)
    if _dense_seam_targets is not None:
        data["_dense_gap_limited"] = _dense_gap_limited
        data["_dense_seam_targets"] = {
            key: (np.asarray(point) - data["origin"]) / data["scale"]
            for key, point in _dense_seam_targets.items()}
    if target is not None and data["min_expand_ratio"] and _prepared_source is None:
        # The supplied coordinates win. The automatic expansion identifies
        # retained bands whose hard guides will now be inside that target.
        data["target_reach"] = float(np.ptp(np.vstack((data["source"], target[1])), axis=0).max()
                                     * data["scale"])
        _expansion_distances(data)
    def partition():
        if data.get("join_row_guides"):
            return plan_constrained_layer(data)
        repaired_source = bool(repair_diagnostics["repair_added_elements"])
        if data["min_expand_ratio"]:
            manual_target = target is not None and _dense_seam_targets is None
            short_target = (manual_target and min(data["expansion"]) + data["numeric_tol"]
                            < data["h"] * data["min_expand_ratio"])
            if any(data["narrow_bands"]) or short_target:
                return plan_constrained_layer(data, specified_target=manual_target)
            if manual_target:
                # A prescribed target can enclose guides farther out than
                # the automatic snap. Keep the section path for simple chords.
                try:
                    return partition_sections(data, repaired_source=repaired_source)
                except QuadLayerError as error:
                    if error.code != "unsupported_pattern_layout":
                        raise
                return plan_constrained_layer(data, specified_target=True)
        return partition_sections(data, repaired_source=repaired_source)

    try:
        if target is not None:
            _specified_front(data, target)
            if _prepared_source is not None:
                # The global mesh supplies node IDs on the automatically chosen front.
                data["snapped"] = _prepared_source["snapped"].copy()
        elif _prepared_source is None:
            _front(data)
        if _prepared_source is None:
            _check_standalone_contact(data, target)
    except QuadLayerError as error:
        error.context.setdefault("stage", "expansion")
        raise
    try:
        result = partition()
    except QuadLayerError as error:
        reason = error.context.get("reason")
        if (_prepared_source is not None and area(data["source"]) > 0
                and (reason == "corner_reservations_meet"
                     or (reason == "fixed_corner_interfaces_unavailable" and _prepared_source.get("merged_front")))):
            # Short sides of an inward front can outgrow the corner templates.
            # Use the same frozen loops to mesh the remaining annulus directly.
            result = plan_constrained_layer(data)
        else:
            error.context.setdefault("stage", "section_partition")
            raise
    if fixed_outer_boundary:
        prepare_fixed_boundary(result, data)
    result = replace(result, prepared_source=prepared_source, tolerance=data["tolerance"],
                     diagnostics={**result.diagnostics, **repair_diagnostics,
                                  "geometry_tolerance": data["tolerance"].absolute,
                                  "min_expand_ratio": data["min_expand_ratio"],
                                  "numerical_error_budget": {
                                      "normalized_length": data["numeric_tol"],
                                      "world_length": data["numeric_tol"] * data["scale"],
                                      "normalization_scale": data["scale"]}})
    if "join_anchors" in data:
        result.diagnostics["join_reserved_points"] = list(map(list, _prepared_source["join_anchors"]))
    return data, result


@geometric_errors
def plan_quad_sections(mesh: Mesh2D, outline_i: ArrayLike, element_size: float, *, pattern_lines=(),
                       outline_o: ArrayLike | None = None,
                       fixed_outer_boundary: bool = False,
                       expand_size: float | None = None,
                       expand_ratio: float = 1.0,
                       min_expand_ratio: float | None = None,
                       tolerance: GeometryTolerance | float | None = None,
                       repair_slots: bool = True,
                       repair_max_element_size: float | None = None,
                       small_element_size: float | None = None,
                       small_element_group_count: int = 0,
                       dense_mapping_angle: float = 30.0,
                       dense_min_gap_ratio: float = DEFAULT_DENSE_MIN_GAP_RATIO) -> QuadSectionPlan:
    """Inspect repaired source and section geometry without modifying input.

    All returned coordinates and expansion distances use the caller's frame.
    ``expand_size`` has the construction API's world-length semantics: None
    uses ``element_size`` as the expansion baseline, including pattern snapping.
    With a positive ``min_expand_ratio``, the snap search restarts at each
    skipped guide as in the generation API. A region with interior guides exposes its mandatory
    outer points in ``front_anchors`` and the retained offsets in diagnostics.
    ``outline_i`` follows the construction API's flat node-ID loop contract,
    including caller-supplied orientation and automatic logical-edge grouping.
    Growth is to the left: exterior loops must be clockwise, holes counterclockwise.
    The caller guarantees that every source segment is an existing boundary edge.
    Original IDs are retained. With repairs, section source chains index the
    read-only ``prepared_source`` snapshot, which includes staged fill cells.
    Outer-layer construction remains a geometric preview: the subsequent
    seam/unit search may still find no solution. ``repair_slots=False`` keeps
    the original strict single-layer behavior.
    ``repair_max_element_size`` has the same interior target-size semantics as
    :func:`generate_layer_adaptive_mesh`, including automatic sizing when it is None.
    ``outline_o`` also follows that function's contract: an integer node-ID target
    loop matching the repaired source. ``front`` contains its logical corners;
    section outer boundaries retain the supplied collinear points as anchors.
    At least one existing Quad4 is required. Pattern lengths and endpoint
    L-infinity distances from the source bounding box cannot exceed one million
    times its largest XY span. This preview has no element budget and makes no
    guarantee that construction fits a later call's ``max_added_elements``.
    ``fixed_outer_boundary=True`` requires ``outline_o`` and previews the same
    existing-node corner/dense mapping as construction, including fixed-boundary
    parity and contact validation. It does not guarantee a feasible unit mesh.
    ``small_element_size`` is a world length. None disables dense partitioning.
    A run must have more than ``small_element_group_count`` consecutive short edges (default 0).
    ``dense_mapping_angle`` is in degrees, default 30, and must be in [0, 90).
    Facing endpoints of neighboring runs use normal projections when their proposed
    contacts would retain less than ``dense_min_gap_ratio`` of the intervening width.
    This fraction is in [0, 1], defaults to 0.5, and is disabled at 0.
    """
    data, plan = _prepare_plan(mesh, outline_i, element_size, pattern_lines, expand_ratio,
                              tolerance, expand_size=expand_size, min_expand_ratio=min_expand_ratio,
                              repair_slots=repair_slots,
                              repair_max_element_size=repair_max_element_size,
                              outline_o=outline_o, fixed_outer_boundary=fixed_outer_boundary,
                              small_element_size=small_element_size,
                              small_element_group_count=small_element_group_count,
                              dense_mapping_angle=dense_mapping_angle, dense_min_gap_ratio=dense_min_gap_ratio)

    return _world_section_plan(data, plan)


def _world_section_plan(data, plan):
    def world(points):
        result = points * data["scale"] + data["origin"]
        result.setflags(write=False)
        return result

    return replace(plan,
                   sections=tuple(replace(section, outer_boundary=world(section.outer_boundary))
                                  for section in plan.sections),
                   seams=tuple(replace(seam, points=world(seam.points)) for seam in plan.seams),
                   front=world(plan.front),
                   front_anchors=None if plan.front_anchors is None else world(plan.front_anchors),
                   edge_expansion=tuple(d * data["scale"] for d in plan.edge_expansion))


def generate_layer_adaptive_mesh(mesh: Mesh2D, outline_i: ArrayLike, element_size: float, *, pattern_lines=(),
                      outline_o: ArrayLike | None = None,
                      fixed_outer_boundary: bool = False,
                      expand_size: float | None = None,
                      expand_ratio: float = 1.0,
                      min_expand_ratio: float | None = None,
                      tolerance: GeometryTolerance | float | None = None,
                      max_added_elements: int = 1_000_000,
                      max_transition_count: int = DEFAULT_MAX_TRANSITION_COUNT,
                      min_size_ratio: float | None = None,
                      max_size_ratio: float | None = None,
                      repair_slots: bool = True,
                      repair_max_element_size: float | None = None,
                      small_element_size: float | None = None,
                      small_element_group_count: int = 0,
                      dense_mapping_angle: float = 30.0,
                      dense_min_gap_ratio: float = DEFAULT_DENSE_MIN_GAP_RATIO) -> QuadLayerResult:
    """Append one conforming Quad4 layer, committing only after validation.

    ``outline_i`` is a one-dimensional integer node-ID loop containing every
    source boundary node. The caller must supply clockwise exterior loops and
    counterclockwise hole loops, placing existing mesh to the right. The API
    preserves that direction and always grows to the left; it does not infer
    winding or reverse the source. Before committing, it checks that each
    consecutive pair is an edge of exactly one existing element.
    Any starting point is accepted; closure is implicit, with an optional
    repeated first ID at the end. The API groups consecutive segments by their
    signed dominant X/Y direction into near-axis logical edges. It never
    moves source coordinates or omits intermediate nodes. ``result.outline``
    is a flat list of node IDs, reusable as the next call's ``outline_i``.
    ``tolerance`` is a policy or positive absolute distance, defaulting to
    1e-3. Every near-axis chain's total transverse drift must fit that distance;
    the criterion does not grow with the chain length. Numerical area and
    Jacobian checks retain their separate roundoff thresholds.
    ``pattern_lines`` contains finite XY segments of shape ``(n, 2, 2)``. Growth
    is to the left of each directed edge. ``expand_size=None`` uses
    ``element_size`` as the expansion baseline. A finite positive ``expand_size``
    sets that baseline independently in world length units, while ``element_size``
    continues to control mesh sizing. A parallel pattern within
    ``baseline * expand_ratio`` determines that whole edge's expansion;
    otherwise the expansion is the baseline.

    ``min_expand_ratio=None`` or zero keeps nearest-guide snapping. With a
    finite positive value, the nearest reachable guide becomes an interior
    mesh edge if its distance is below ``element_size * min_expand_ratio``.
    Restart the same search at each skipped guide. Snap to the first guide
    meeting the threshold, or advance one baseline from the current origin
    when the search finds none. Adjacent bands share
    nodes at crossings and at finite guide endpoints. An explicit target
    keeps its position even when it limits the available transition width.
    The constrained-region diagnostics report the width of the transition
    and the retained guide offsets in world units for each logical edge.
    In a narrow band, complete source edges preferentially map one-to-one
    onto a visible parallel guide or target. These rows inherit their source
    spacing, including when it exceeds the requested LINE size range.
    ``narrow_band_runs`` records the resulting spans, target edge lengths,
    and any local transition needed for a corner, hard guide or fixed target.

    ``outline_o=None`` keeps that automatic expansion. Otherwise, supply an
    one-dimensional integer node-ID loop in ``mesh.nodes`` describing the complete
    target. Nodes may already belong to existing elements; consecutive IDs need
    not be existing edges. The last ID connects to the first; a repeated closing
    ID is optional. Either winding and any starting point are accepted. Target edges
    must be horizontal or vertical, with the same cyclic turns as the prepared
    source after repairs, and strictly on each source edge's expansion side.
    All supplied nodes, including collinear nodes, retain their original IDs
    and exact coordinates. Additional LINE points obey the size and transition
    limits below as well as Quad4 parity. Patterns still
    constrain mesh edges but never move or snap an explicitly supplied target.
    Existing elements are never split; an incompatible shared edge fails validation.

    ``fixed_outer_boundary=True`` requires ``outline_o`` and preserves its complete
    node-ID cycle and edges without adding, dropping, or moving boundary nodes.
    Interior nodes may still be created. LINE and corner outer resampling are
    disabled. LINE transition and spacing parameters are validated but inactive.
    The element budget remains active.
    Free OUTER corner contacts use the nearest usable nodes on the corresponding
    target edges, excluding that corner itself. Conflicting corner assignments
    try further candidates without an angle cap. Pattern contacts must already
    exist in the supplied target. Fixed source/target boundary counts must have
    matching parity, and unit feasibility is still checked before committing.

    Closing simple exterior slots and covered isolated stair corners are filled
    first, unless ``repair_slots=False``. A stair corner is covered when either
    incident wall's planned expansion reaches the complete opposite leg.
    Its two old legs are retained and joined by a two-segment free cap.
    Repaired chains retain cardinal logical
    directions even when individual segments are oblique. Patterns are applied
    again to that prepared outline. Both stages share one output budget and
    one atomic commit; original node and element IDs remain unchanged.
    Repair coverage uses the expansion baseline, ratio, and patterns, including
    when ``outline_o`` is supplied. Only the subsequent expansion uses that
    explicit target. An incompatible target fails atomically; it does not
    trigger another repair.

    Repair mouth and chord sampling target the median frozen segment length,
    capped at ``element_size``. Interior targets double inward up to
    ``min(element_size, 4 * boundary_target)`` by default. A finite positive
    ``repair_max_element_size`` overrides that interior target cap, must be at
    least each repair's boundary target, and is capped at ``element_size``.
    It is not a hard maximum on every mesh edge. Inward construction stops before
    a boundary collapse and fills the remaining core; it never restarts repair.

    At least one existing Quad4 is required. Each pattern's length and each
    endpoint's L-infinity distance from the source bounding box must be at most
    one million times that box's largest XY span, inclusive. Out-of-range
    patterns raise ``QuadLayerError`` with code ``numeric_range_exceeded``.

    ``max_added_elements`` is a positive Python or NumPy integer limiting only
    the new Quad4 cells in this call; bool, float and None are not accepted.
    The default is one million, and equality is allowed. A count-only preflight
    and actual candidate/layer checks raise ``element_limit_exceeded`` before
    committing an oversized result. Trials do not consume cumulative budget.
    The solver does not search for a smaller assignment if its selected layer
    exceeds the limit. This is not a memory or execution-time guarantee.

    ``max_transition_count`` is a positive Python or NumPy integer, default 20.
    Each output segment in a resampled strip may receive at most this many
    input segments. Reverse refinement is unrestricted. In ordinary and mixed
    LINE sections, ``element_size`` is the target outer spacing. Each size ratio
    defaults to None, leaving its corresponding bound open. A finite
    ``min_size_ratio`` in (0, 1] sets the minimum spacing and a finite
    ``max_size_ratio`` of at least 1 sets the maximum, as multiples of the target.
    Adjacent mandatory anchors closer than the requested minimum form a recorded short
    interval. A neighboring dense seam can require one parity correction on
    the free front: the longest sampled gap is bisected and both new gaps are
    checked with their local spacing exception. Fully dense resampled LINEs
    use ``element_size`` as a preference. Their seam midpoints define two
    equal-height sublayers. The first coarsens the source onto the midline.
    The second uses that midline as its input and applies the same cap again.
    These constraints do not change layer thickness, source edges, corner
    sections, or repair interiors. LINE units favor normal projections of their
    source nodes and share single full-height edges. The first and last units
    absorb the exact endpoint seam chains.

    The ordinary section planner reserves corners before straight LINEs.
    Its patterns follow boundaries or complete source-to-front interfaces.
    The constrained face planner also accepts interior endpoints, T contacts
    and crossings. Dense contacts in these faces use normal projections so
    orthogonal subfaces retain their finite guides and exact junctions.
    Source nodes, segments, and elements are immutable. Outside resampled LINE
    boundaries, size remains a target rather than a bound on every element edge.
    Unsupported sections or incompatible seam states raise :class:`QuadLayerError`;
    failures leave ``mesh`` untouched. There is no thin-collar retry.
    Every mesh element, including during staged repairs, is a Quad4.

    ``small_element_size=None`` disables dense-run partitioning. A finite positive
    value splits each LINE at the ends of maximal runs of source edges strictly
    shorter than this world length when the run has more than
    ``small_element_group_count`` edges. This nonnegative integer defaults to 0,
    so a single short edge qualifies by default. ``dense_mapping_angle`` is finite and in
    [0, 90) degrees, default 30. From the outward normal, each begin endpoint
    searches toward the preceding source direction in [-angle, 0]; each end
    searches forward in [0, angle]. Only the first geometrically usable outer
    contact, ordered by increasing absolute angle, is selected. Contacts stay
    inside their corner/pattern-delimited LINE. Each unmatched resampleable
    endpoint widens by its normal distance to the front times tan(angle).
    Neighboring runs use normal contacts on their facing ends if the proposed
    outer gap is below ``dense_min_gap_ratio`` times the source gap. This fraction
    is in [0, 1], defaults to 0.5, and is disabled at 0. A fixed front skips a
    protected endpoint when it lacks a usable node on the normal.
    A blocked expansion keeps its legal normal projection. When either end
    widens, retained source nodes keep their fractional positions on the
    midline and final front, subject to mandatory anchors. Fixed mode skips
    unmatched optional cuts.
    The removed ``dense_region_tolerance`` keyword has no compatibility alias.
    """
    return _generate_layer_adaptive_mesh(
        mesh, outline_i, element_size, pattern_lines=pattern_lines, outline_o=outline_o,
        fixed_outer_boundary=fixed_outer_boundary,
        expand_size=expand_size, expand_ratio=expand_ratio, min_expand_ratio=min_expand_ratio,
        tolerance=tolerance,
        max_added_elements=max_added_elements, repair_slots=repair_slots,
        repair_max_element_size=repair_max_element_size,
        max_transition_count=max_transition_count, min_size_ratio=min_size_ratio,
        max_size_ratio=max_size_ratio,
        small_element_size=small_element_size, small_element_group_count=small_element_group_count,
        dense_mapping_angle=dense_mapping_angle, dense_min_gap_ratio=dense_min_gap_ratio)


@geometric_errors
def _generate_layer_adaptive_mesh(mesh: Mesh2D, outline_i, element_size: float, *,
                                 pattern_lines=(), outline_o=None,
                                 expand_size: float | None = None,
                                 expand_ratio: float = 1.0,
                                 min_expand_ratio: float | None = None,
                                 tolerance: GeometryTolerance | float | None = None,
                                 max_added_elements: int = 1_000_000,
                                 max_transition_count: int = DEFAULT_MAX_TRANSITION_COUNT,
                                 min_size_ratio: float | None = None,
                                 max_size_ratio: float | None = None,
                                 repair_slots: bool = True,
                                 repair_max_element_size: float | None = None,
                                 fixed_outer_boundary: bool = False,
                                 small_element_size: float | None = None,
                                 small_element_group_count: int = 0,
                                 dense_mapping_angle: float = 30.0,
                                 dense_min_gap_ratio: float = DEFAULT_DENSE_MIN_GAP_RATIO,
                                 _dense_seam_targets=None, _dense_gap_limited=(),
                                 _prepared_source=None) -> QuadLayerResult:
    """Shared transaction for public layers and full-mesh final interfaces.

    Fixed targets include every section's front contact and are never sampled
    again. Their exact world coordinates survive the normalized construction.
    """
    start = perf_counter()
    max_transition_count, min_size_ratio, max_size_ratio = validate_line_parameters(
        max_transition_count, min_size_ratio, max_size_ratio)
    if not isinstance(fixed_outer_boundary, (bool, np.bool_)):
        _fail("fixed_outer_boundary must be a boolean", stage="input_validation",
              parameter="fixed_outer_boundary")
    if fixed_outer_boundary and outline_o is None:
        _fail("fixed_outer_boundary requires outline_o", stage="input_validation",
              parameter="outline_o")
    if (isinstance(max_added_elements, (bool, np.bool_))
            or not isinstance(max_added_elements, (int, np.integer))
            or max_added_elements <= 0):
        _fail("max_added_elements must be a positive integer", "invalid_input",
              stage="input_validation", parameter="max_added_elements")
    max_added_elements = int(max_added_elements)
    destination = mesh
    if isinstance(mesh, Mesh2D) and _prepared_source is None:
        try:
            mesh = Mesh2D(mesh.nodes, mesh.elements)
        except GeometryToleranceError as error:
            raise layer_error(error, stage="input_validation") from error
        except ValueError as error:
            raise QuadLayerError(str(error), stage="input_validation") from error
    data, plan = _prepare_plan(mesh, outline_i, element_size, pattern_lines, expand_ratio,
                              tolerance, expand_size=expand_size, min_expand_ratio=min_expand_ratio,
                              repair_slots=repair_slots,
                              max_added_elements=max_added_elements,
                              repair_max_element_size=repair_max_element_size,
                              outline_o=outline_o, fixed_outer_boundary=fixed_outer_boundary,
                              small_element_size=small_element_size,
                              small_element_group_count=small_element_group_count,
                              dense_mapping_angle=dense_mapping_angle,
                              dense_min_gap_ratio=dense_min_gap_ratio,
                              _dense_seam_targets=_dense_seam_targets, _dense_gap_limited=_dense_gap_limited,
                              _prepared_source=_prepared_source)
    data["max_transition_count"] = max_transition_count
    data["min_size_ratio"] = min_size_ratio
    data["max_size_ratio"] = max_size_ratio
    working = data["_source_mesh"]
    repair_count = len(working.elements) - len(mesh.elements)
    data["max_added_elements"] = max_added_elements - repair_count
    constrained = plan.front_anchors is not None
    try:
        if constrained:
            def certify(nodes, world_nodes, quads, outline, registry):
                return _certify_layer(mesh, plan, data, nodes, world_nodes, quads, outline, registry)

            nodes, world_nodes, quads, result_outline, registry_diagnostics, all_quads = (
                build_constrained_layer(plan, data, certify))
        else:
            local_nodes = working.nodes.copy()
            local_nodes[:, :2] = data["xy"]
            nodes, quads, result_outline, registry_diagnostics = fill_sections(
                local_nodes, plan, data, element_offset=len(working.elements))
            world_nodes = _world_nodes(nodes, working, data)
            all_quads = _certify_layer(mesh, plan, data, nodes, world_nodes, quads,
                                       result_outline, registry_diagnostics)
    except QuadLayerError as error:
        if error.code == "element_limit_exceeded":
            error.context["limit"] = max_added_elements
            error.context["required_elements"] += repair_count
        error.context.setdefault("stage", "section_assembly")
        raise
    check_element_limit(len(all_quads), max_added_elements, stage="precommit")
    if _prepared_source is not None and _prepared_source.get("join_anchors"):
        from .._lookahead import validate_reserved_samples
        validate_reserved_samples(_prepared_source["join_anchors"], world_nodes[:, :2], quads,
                                  [i for chain in result_outline for i in chain[:-1]], data["tolerance"])
    elements = np.vstack((mesh.elements, all_quads))
    diagnostics = {**plan.diagnostics, **registry_diagnostics,
                   "added_nodes": len(nodes) - len(mesh.nodes), "added_elements": len(all_quads),
                   "expand_added_nodes": len(nodes) - len(working.nodes),
                   "expand_added_elements": len(quads),
                   "quality": _quality_summary(world_nodes, all_quads),
                   "max_added_elements": max_added_elements,
                   "max_transition_count": max_transition_count,
                   "min_size_ratio": min_size_ratio,
                   "max_size_ratio": max_size_ratio,
                   "fixed_outer_boundary": bool(fixed_outer_boundary),
                   "line_policy_active": not fixed_outer_boundary,
                   "edge_expansion": [d * data["scale"] for d in data["expansion"]],
                   "snapped_patterns": data["snapped"], "elapsed_seconds": perf_counter() - start}
    # This is the only mutation of the caller's mesh.
    mesh = destination
    mesh.replace_data(nodes=world_nodes, elements=elements)
    return QuadLayerResult(
        mesh=mesh, outline=[int(node) for chain in result_outline for node in chain[:-1]],
        diagnostics=diagnostics, tolerance=data["tolerance"])


def _certify_layer(mesh, plan, data, nodes, world_nodes, quads, result_outline, registry_diagnostics):
    working = data["_source_mesh"]
    repair_count = len(working.elements) - len(mesh.elements)
    fixed_outer_boundary = data["fixed_outer_boundary"]
    all_quads = np.vstack((working.elements[len(mesh.elements):], quads)) if repair_count else quads
    if fixed_outer_boundary:
        restore_fixed_boundary(world_nodes, nodes, result_outline, data)
    moved = smooth_selected_units(world_nodes, quads, registry_diagnostics["units"],
                                  element_offset=len(working.elements), original_count=len(working.nodes),
                                  tol=data["tolerance"].absolute)
    # Certify the coordinates that will actually be committed. Source nodes
    # already have the correct normalized representation; reproject only the
    # added suffix, replacing the former pre-restoration validation pass.
    nodes[len(working.nodes):, :2] = ((world_nodes[len(working.nodes):, :2] - data["origin"])
                                    / data["scale"])
    data["_represented_world_nodes"] = world_nodes

    def validate_geometry():
        _validate_patch(working, nodes, quads, result_outline, data)
        if repair_count:
            original_data = dict(data["_original_data"])
            original_data.update(front=data["front"], outer=data["front"],
                                 inner=original_data["source"], tol=data["tol"],
                                 _represented_world_nodes=world_nodes)
            if "outline_anchor_ids" in data:
                original_data.update(outline_anchor_ids=data["outline_anchor_ids"])
            _validate_patch(mesh, nodes, all_quads, result_outline, original_data)

    try:
        if fixed_outer_boundary:
            fixed_boundary_nodes(nodes, result_outline, data)
        try:
            validate_geometry()
        except QuadLayerError:
            if not moved:
                raise
            # A locally valid move can still enter the geometric tolerance
            # band of a nonincident edge. Retry the original selected geometry.
            ids = list(moved)
            world_nodes[ids, :2] = list(moved.values())
            nodes[ids, :2] = (world_nodes[ids, :2] - data["origin"]) / data["scale"]
            validate_geometry()
        if plan.front_anchors is None:
            finalize_diagnostics(world_nodes, nodes, quads, registry_diagnostics, plan, data,
                                 element_offset=len(working.elements))
    except QuadLayerError as error:
        error.context.setdefault("stage", "final_validation")
        raise
    return all_quads
