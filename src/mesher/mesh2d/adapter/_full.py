"""Transactional multi-boundary adaptive meshing and rectilinear completion."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from functools import partial
from time import perf_counter
from typing import Any

import numpy as np
from ...tolerance import GeometryTolerance, GeometryToleranceError, resolve_tolerance, within_distance
from numpy.typing import NDArray

from ..generators import generate_rectilinear_mesh_adjust
from ..generators._canonical import canonical_geometry
from ..model import Mesh2D
from ._remaining_grid import align_remaining_grid
from ._contact import FrontChain
from ._local_layers import LocalLayers
from ._lookahead import reserve_ordinary_fronts, sample_with_reservations
from ..editor import EditorMesh2D
from ._full_sources import plan_layer_sources
from .layer._planning.front import validate_min_expand_ratio
from ._full_geometry import (_edges, _interface_ids, complement_domains, discover_boundaries,
                             retryable_corner_front_error, section_contact_indices, section_outline_points, validate_fronts)
from ._quality import quad_shape
from ._join_movement import JoinMovement, fixed_ids
from ._join_transaction import build_joined_layer
from .layer._construction.sections import LineOptionCache
from .layer import QuadLayerError
from .layer._errors import layer_error
from .layer._geometry import BoxIndex, area, cross
from .layer._line_policy import (DEFAULT_DENSE_MIN_GAP_RATIO, DEFAULT_MAX_TRANSITION_COUNT,
                                 validate_dense_parameters, validate_line_parameters)
from .layer._mesher import _generate_layer_adaptive_mesh, _prepare_plan, _world_section_plan
from .layer._limits import check_element_limit
from .layer._packed_boxes import PackedBoxes
from .layer._pattern_index import PatternIndex, record_work
from .layer._patterns import AxisPattern, cells_covered
from .layer._types import UnmeshableDirectQuadLayout
from .layer._validation import _check_attachment_fans, _check_edge_geometry, _check_overlaps


@dataclass(frozen=True)
class FullAdaptiveMeshResult:
    """The committed mesh and its boundaries, indexed using final mesh node IDs.

    ``outer_outline`` is a clockwise loop with implicit closure.
    ``layer_outlines[layer][boundary]`` is an ordered node-ID chain;
    an open or exhausted front has an empty entry. ``front_chains[layer][boundary]``
    contains all remaining chains and their closure flags. The
    boundary order follows the original ``EditorMesh2D.outlines``.
    Diagnostics record that order's containment tree and each construction call.
    A point-contact group's closed active front visits its shared node twice.
    Layer and boundary indices are zero based.
    """

    mesh: Mesh2D
    outer_outline: NDArray[np.int64]
    layer_outlines: list[list[list[int]]]
    diagnostics: dict[str, Any]
    tolerance: GeometryTolerance = field(default_factory=resolve_tolerance)
    front_chains: list[list[list[FrontChain]]] = field(default_factory=list)


def _call(operation, *, stage, **context):
    """Attach orchestration context without replacing a typed builder failure."""
    try:
        return operation()
    except QuadLayerError as error:
        error.context.setdefault("stage", stage)
        for key, value in context.items():
            error.context.setdefault(key, value)
        raise
    except GeometryToleranceError as error:
        raise layer_error(error, stage=stage, **context) from error
    except (ValueError, TypeError, OverflowError) as error:
        code = ("invalid_input" if stage == "input_validation" else
                "global_meshing_failed" if stage == "global_meshing" else
                "invalid_full_mesh")
        raise QuadLayerError(str(error), code=code, stage=stage, **context) from error


def _inputs(element_sizes, expand_ratio, pattern_lines):
    try:
        sizes = list(element_sizes)
    except TypeError as error:
        raise ValueError("element_sizes must be a nonempty sequence of positive numbers") from error
    if not sizes:
        raise ValueError("element_sizes must not be empty")
    for index, value in enumerate(sizes):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))):
            raise QuadLayerError("each element size must be finite and positive",
                                 code="invalid_input", parameter="element_sizes",
                                 layer_index=index)
        try:
            sizes[index] = float(value)
        except (ValueError, OverflowError) as error:
            raise QuadLayerError("each element size must be finite and positive",
                                 code="invalid_input", parameter="element_sizes",
                                 layer_index=index) from error
        if not math.isfinite(sizes[index]) or sizes[index] <= 0:
            raise QuadLayerError("each element size must be finite and positive",
                                 code="invalid_input", parameter="element_sizes",
                                 layer_index=index)
    if (isinstance(expand_ratio, (bool, np.bool_))
            or not isinstance(expand_ratio, (int, float, np.integer, np.floating))
            or not math.isfinite(float(expand_ratio)) or expand_ratio < 1):
        raise ValueError("expand_ratio must be finite and at least 1")
    patterns = np.array(list(pattern_lines), dtype=float)
    if patterns.shape == (0,):
        patterns = patterns.reshape(0, 2, 2)
    if patterns.ndim != 3 or patterns.shape[1:] != (2, 2):
        raise ValueError("pattern_lines must have shape (n, 2, 2)")
    if not np.all(np.isfinite(patterns)):
        raise ValueError("pattern_lines must contain finite XY coordinates")
    return sizes, float(expand_ratio), patterns


def _build_global_grid(size, outer, holes, patterns, policy, layer_index, region_index):
    return _call(lambda: generate_rectilinear_mesh_adjust(
        size, outer, holes=holes, pattern_lines=patterns, tolerance=policy),
        stage="global_meshing", layer_index=layer_index, global_region_index=region_index)


def _assemble(working, final_outlines, regions):
    """Append global cells without equivalencing or renumbering existing nodes."""
    nodes, elements = [working.nodes], [working.elements]
    node_count = working.node_count
    outer_ids = None
    for region_index, (domain, result) in enumerate(regions):
        mapping = np.full(result.mesh.node_count, -1, dtype=np.int64)
        interfaces = list(zip(domain.hole_boundary_indices, result.hole_outlines))
        if domain.boundary_index is not None:
            interfaces.append((domain.boundary_index, result.outer_outline))
        for boundary_index, global_ids in interfaces:
            mapping[global_ids] = _call(
                lambda: _interface_ids(working, final_outlines[boundary_index],
                                       result.mesh, global_ids),
                stage="interface_assembly", boundary_index=boundary_index,
                global_region_index=region_index)
        interior = np.flatnonzero(mapping < 0)
        next_count = node_count + len(interior)
        if next_count - 1 > np.iinfo(np.int32).max:
            raise QuadLayerError("combined node IDs exceed the int32 range",
                                 code="numeric_range_exceeded", stage="global_assembly",
                                 global_region_index=region_index)
        mapping[interior] = np.arange(node_count, next_count, dtype=np.int64)
        nodes.append(result.mesh.nodes[interior])
        elements.append(mapping[result.mesh.elements])
        if domain.boundary_index is None:
            outer_ids = mapping[result.outer_outline].copy()
        node_count = next_count
    if outer_ids is None:
        raise ValueError("global completion is missing its exterior region")
    return Mesh2D(np.vstack(nodes), np.vstack(elements)), outer_ids


def _validate_pattern_edges(mesh, keys, patterns, origin, scale, cell_index, edge_index):
    """Use the existing spatial indexes, but compare supports in physical coordinates."""
    lines = np.asarray(patterns)
    bounds = (lines - origin) / scale
    lower, upper = bounds.min(axis=1), bounds.max(axis=1)
    xy = mesh.nodes[:, :2]
    for i, (line, cells, edges) in enumerate(zip(lines, cell_index.query_many(lower, upper),
                                                 edge_index.query_many(lower, upper))):
        if not len(cells):
            continue
        # Measuring after global normalization can lose a small displacement
        # when a distant wall makes the scale or translation very large.
        local_cells = xy[mesh.elements[cells]] - line[0]
        local_edges = xy[keys[edges]] - line[0]
        pattern = AxisPattern.from_points(line - line[0])
        normal = 1 - pattern.axis
        # Restoring a generated support near zero can cancel two cell-scale
        # numbers. Bound that roundoff per axis using only incident cells.
        magnitude = np.maximum(np.max(abs(line), axis=0), np.max(abs(local_cells), axis=(0, 1)))
        precision = 4 * np.spacing(magnitude)
        if not cells_covered(pattern, local_cells, local_edges, precision[pattern.axis],
                             support_tol=precision[normal]):
            raise UnmeshableDirectQuadLayout("a finite pattern cuts through a mesh element", pattern_index=i)


def _validate_complete(mesh, source_nodes, source_elements, outer, outer_ids, *, patterns=(), tolerance=None,
                       moved_nodes=None):
    """Validate the assembled topology and geometry before the sole caller commit."""
    expected = source_nodes
    if moved_nodes:
        expected = source_nodes.copy()
        for node, xy in moved_nodes.items():
            if node < len(expected):
                expected[node, :2] = xy
    if (not np.array_equal(mesh.nodes[:len(source_nodes)], expected)
            or not np.array_equal(mesh.elements[:len(source_elements)], source_elements)):
        raise ValueError("full meshing changed original nodes or elements")
    referenced_new = np.unique(mesh.elements[mesh.elements >= len(source_nodes)])
    if not np.array_equal(referenced_new, np.arange(len(source_nodes), mesh.node_count)):
        raise ValueError("full meshing generated unused nodes")
    scale = float(np.max(np.ptp(outer, axis=0)))
    xy = (mesh.nodes[:, :2] - outer[0]) / scale
    polygon = (outer - outer[0]) / scale
    if not np.all(np.isfinite(xy)):
        raise ValueError("combined coordinates exceed the numerical range")
    cells = xy[mesh.elements]
    vectors = np.roll(cells, -1, axis=1) - cells
    if np.any(cross(vectors, np.roll(vectors, -1, axis=1)) <= 0):
        raise ValueError("the complete mesh must contain strictly convex CCW Quad4s")
    shifted = cells - cells[:, :1]
    cell_areas = .5 * np.sum(cross(shifted, np.roll(shifted, -1, axis=1)), axis=1)
    actual = math.fsum(map(float, cell_areas))
    expected = abs(area(polygon))
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=0.):
        raise ValueError("the complete mesh does not cover the requested outer area")

    directed = np.stack((mesh.elements, np.roll(mesh.elements, -1, axis=1)), axis=2).reshape(-1, 2)
    keys, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                      return_inverse=True, return_counts=True)
    signs = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    balance = np.bincount(inverse, weights=signs, minlength=len(keys))
    if np.any(counts > 2) or np.any(balance[counts == 2] != 0):
        raise ValueError("mesh edges must have at most two oppositely directed owners")
    if set(map(tuple, keys[counts == 1])) != _edges(outer_ids):
        raise ValueError("the complete mesh has a hole, a gap, or an unmatched interface")

    # Use the same normalized predicates as individual layers. This also checks
    # contacts across independently constructed global regions and interfaces.
    tol = max(128 * np.finfo(float).eps,
              4 * abs(float(np.spacing(np.max(np.abs(mesh.nodes[:, :2]))))) / scale)
    edge_points = xy[keys]
    edge_index = PackedBoxes(edge_points.min(axis=1), edge_points.max(axis=1), tol)
    if tolerance is not None:
        tolerance.check_resolution(mesh.nodes[len(source_nodes):, :2], stage="full_mesh_validation",
                                   source="adaptive_completion")
        added = mesh.elements[len(source_elements):]
        for begin in range(0, len(added), 65_536):
            block = added[begin:begin + 65_536]
            corners = mesh.nodes[block, :2]
            short = within_distance(corners, np.roll(corners, -1, axis=1), tolerance)
            if np.any(short):
                row, column = np.argwhere(short)[0]
                raise QuadLayerError("a completed Quad4 edge is below geometric resolution",
                                     code="feature_below_resolution", stage="full_mesh_validation",
                                     edge=block[row, [column, (column + 1) % 4]].tolist(),
                                     tolerance=tolerance.absolute)
    cell_index = PackedBoxes(cells.min(axis=1), cells.max(axis=1), tol)
    empty_index = BoxIndex(np.empty((0, 2)), np.empty((0, 2)), tol)
    _check_edge_geometry(keys, edge_points, np.empty((0, 2), dtype=np.int64),
                         np.empty((0, 2, 2)), edge_index, empty_index, tol,
                         allow_axis_continuations=True)
    _check_overlaps(cells, np.empty((0, 4, 2)), cell_index, empty_index, tol)
    if len(patterns):
        _validate_pattern_edges(mesh, keys, patterns, outer[0], scale, cell_index, edge_index)


def _build_prepared_layer(working, outline, source, size, *, line_cache=None, **options):
    """Repair and transition share one source budget and diagnostic total."""
    source = dict(source, _line_option_cache=line_cache)
    repair = source["_repair_diagnostics"]
    previous_count = repair["repair_added_elements"]
    check_element_limit(previous_count + 1, 1_000_000, stage="layer_construction",
                        count_kind="lower_bound")
    def build(points):
        plan = source if points is reserved else dict(source, join_anchors=points)
        kwargs = dict(options, max_added_elements=1_000_000 - previous_count)
        try:
            return _generate_layer_adaptive_mesh(working, outline, size, _prepared_source=plan, **kwargs)
        except QuadLayerError as error:
            if not plan.get("balanced_outer_targets") or not retryable_corner_front_error(error):
                raise
            # The global grid may impose a different parity or element count.
            # A failed layer is atomic, so try the nearest legal fixed contacts.
            fallback = dict(plan, balanced_outer_targets={})
            return _generate_layer_adaptive_mesh(working, outline, size, _prepared_source=fallback, **kwargs)

    reserved = source.get("join_anchors", ())
    try:
        result, _, rejected = sample_with_reservations(build, reserved)
        if rejected:
            result.diagnostics["join_rejected_points"] = list(map(list, rejected))
    except QuadLayerError as error:
        if error.code == "element_limit_exceeded" and "required_elements" in error.context:
            error.context["limit"] = 1_000_000
            error.context["required_elements"] += previous_count
        raise
    result.diagnostics["added_nodes"] += repair["repair_added_nodes"]
    result.diagnostics["added_elements"] += previous_count
    result.diagnostics["max_added_elements"] = 1_000_000
    return result


def _include_repair_quality(mesh, layers):
    """Report quality over the same repair and growth cells charged to an owner."""
    for layer in layers:
        for record in layer:
            if not record.get("repair_added_elements"):
                continue
            quality = record.setdefault("quality", {})
            worst_aspect = quality.get("max_aspect_ratio", 1.)
            worst_jacobian = quality.get("min_scaled_jacobian", 1.)
            for patch in (*record["slot_repairs"], *record["corner_repairs"]):
                quads = mesh.elements[patch["element_start"]:patch["element_end"]]
                aspect, jacobian = quad_shape(mesh.nodes[quads, :2])
                worst_aspect = max(worst_aspect, float(aspect.max()))
                worst_jacobian = min(worst_jacobian, float(jacobian.min()))
            quality.update(max_aspect_ratio=worst_aspect, min_scaled_jacobian=worst_jacobian,
                           worst_score=max(worst_aspect, 1. / worst_jacobian))


def generate_full_adaptive_mesh(
    mesh: Mesh2D,
    element_sizes: list[float],
    *,
    outer_outline,
    expand_ratio: float = 1.5,
    min_expand_ratio: float | None = None,
    pattern_lines=(),
    max_transition_count: int = DEFAULT_MAX_TRANSITION_COUNT,
    min_size_ratio: float | None = None,
    max_size_ratio: float | None = None,
    tolerance: GeometryTolerance | float | None = None,
    small_element_size: float | None = None,
    small_element_group_count: int = 0,
    dense_mapping_angle: float = 30.0,
    dense_min_gap_ratio: float = DEFAULT_DENSE_MIN_GAP_RATIO,
    fixed_node_ids=None,
) -> FullAdaptiveMeshResult:
    """Fill an orthogonal domain around existing focus meshes with Quad4s.

    Each original exterior grows outward and each hole grows inward once per
    size, in the supplied order (equal and decreasing sizes are allowed). The
    expansion baseline for each layer is ``0.5 * element_size``. The
    final size also controls adjusted rectilinear completion of every remaining
    void. After gap repairs, all final footprints are planned, including clipped
    wall contacts. The adjusted grids supply the fixed interfaces for ordinary
    final transitions. At a point contact the incident sectors supply their
    boundary samples to the remaining fill. Free wall segments can be subdivided
    to satisfy Quad4 parity. Nested focus islands are supported.

    Sources must have convex CCW Quad4s, Z=0, and even boundary segment counts.
    Source boundaries follow the single-layer near-axis contract. The global
    outer outline is a simple axis-aligned XY loop, with optional closure.
    Fronts touching only at a corner share one node with zero repair area.
    Other colliding fronts join across the gap at the preceding size, then retry the
    current size as one front. At first contact on layer zero, the smaller
    of the requested size and the two median lip pitches supplies the repair
    size. Wall contact clips only the affected growth. Invalid input
    boundaries and infeasible fixed interfaces fail before the caller is updated.

    Patterns retain the existing layer constraints and become horizontal or
    vertical through shared coordinate canonicalization. Each underlying call retains
    its one-million-element budget; this API does not impose a cumulative limit.
    ``tolerance`` is a GeometryTolerance policy or positive absolute distance,
    defaulting to 1e-3. All generated fronts and global constraints share one
    canonical support identity within this distance. Opposed visible sweeps with
    positive tangential overlap may close a normal clearance up to this tolerance.
    A point-only contact preserves its physical corner and shares one node.
    Accepted pattern supports are retained through final assembly. Ambiguous merges and
    collapsed required edges fail. A free straight source subdivision may slide
    for a join by a cumulative distance of at most 10% of its shorter adjacent
    interval at first evaluation. Supply original mesh indices in
    ``fixed_node_ids`` to anchor additional nodes. Junctions and physical
    corners are anchored automatically. Source IDs and connectivity are stable.

    ``max_transition_count``, ``min_size_ratio`` and ``max_size_ratio`` have the
    single-layer LINE defaults of 20, None and None. In intermediate layers
    the transition cap applies to every resampled LINE. Each supplied size ratio
    bounds the corresponding side of the outer spacing in ordinary and mixed
    LINE sections. The final transition preserves the global
    generator's complete fixed interface, without imposing these constraints.
    The arguments are validated even when there is only one, fixed layer.

    As in the single-layer API, ``small_element_size`` sets the short-edge
    threshold in world units (default None). Only runs with more than
    ``small_element_group_count`` consecutive short edges qualify (default 0).
    ``dense_mapping_angle`` is in [0, 90) degrees and defaults to 30.
    ``dense_min_gap_ratio`` is the minimum retained fraction of the gap between
    dense runs, in [0, 1] and defaulting to 0.5. Zero disables the gap check. Dense seams
    are planned before global meshing and retained in the final fixed interface, even if global
    meshing adds a closer node. ``dense_region_tolerance`` has been removed.

    With a positive ``min_expand_ratio``, near parallel guides remain meshed
    inside the layer. Each skipped guide restarts the search with reach
    ``0.5 * element_size * expand_ratio``. If no guide is in reach, advance
    half the layer's element size from the current origin. Growth stops at a
    physical wall. Subsequent layers advance only from free chains.

    All work is staged privately. Success updates and returns the original mesh;
    any failure leaves both original arrays unchanged. QuadLayerError context
    includes zero-based layer/boundary/global-region indices when applicable.
    """
    started = perf_counter()
    floor = validate_min_expand_ratio(min_expand_ratio)

    max_transition_count, min_size_ratio, max_size_ratio = validate_line_parameters(
        max_transition_count, min_size_ratio, max_size_ratio)
    small_element_size, small_element_group_count, dense_mapping_angle, dense_min_gap_ratio = (
        validate_dense_parameters(small_element_size, small_element_group_count,
                                  dense_mapping_angle, dense_min_gap_ratio))
    sizes, ratio, patterns = _call(lambda: _inputs(element_sizes, expand_ratio, pattern_lines),
                                    stage="input_validation")
    policy = _call(lambda: resolve_tolerance(tolerance), stage="input_validation")
    outer_outline, _, patterns = _call(lambda: canonical_geometry(
        outer_outline, pattern_lines=patterns, tolerance=policy), stage="input_validation")
    if not isinstance(mesh, Mesh2D):
        raise QuadLayerError("mesh must be a Mesh2D", stage="input_validation")
    working = _call(lambda: Mesh2D(mesh.nodes, mesh.elements), stage="input_validation")
    locked = _call(lambda: fixed_ids(fixed_node_ids, mesh.node_count), stage="input_validation")
    source_nodes, source_elements = mesh.nodes, working.elements
    topology = _call(lambda: discover_boundaries(
        working, outer_outline, tolerance=policy),
        stage="input_validation")
    outlines = topology.outlines
    layer_outlines, layer_diagnostics = [], []

    events, active = [], []

    def validate(completed, outer_ids, contact_events):
        point_nodes = {e["node_id"] for e in contact_events if e["kind"] == "point_contact"}
        if point_nodes:
            _call(lambda: _check_attachment_fans(completed.elements, completed.elements[:0], point_nodes, set()),
                  stage="full_mesh_validation")
        _call(lambda: _validate_complete(completed, source_nodes, source_elements, topology.outer_outline, outer_ids,
                                         patterns=patterns, tolerance=policy, moved_nodes=movement.positions),
              stage="full_mesh_validation")

    def validate_local(local):
        final_loops = _call(lambda: EditorMesh2D.outlines(local.mesh), stage="full_mesh_validation")
        if len(final_loops) != 1:
            raise QuadLayerError("the completed mesh has unmatched interfaces", code="invalid_full_mesh",
                                 stage="full_mesh_validation")
        validate(local.mesh, final_loops[0], local.events)
        return final_loops[0]

    def finish(completed, outer_ids, front_chains, global_diagnostics):
        _include_repair_quality(completed, layer_diagnostics)
        diagnostics = {
            "geometry_tolerance": policy.absolute, "element_sizes": sizes,
            "max_transition_count": max_transition_count, "min_size_ratio": min_size_ratio,
            "max_size_ratio": max_size_ratio, "small_element_size": small_element_size,
            "small_element_group_count": small_element_group_count,
            "dense_mapping_angle": dense_mapping_angle, "dense_min_gap_ratio": dense_min_gap_ratio,
            "line_policy_active": any(record.get("line_policy_active", False)
                                      for layer in layer_diagnostics[:-1] for record in layer),
            "boundaries": [{"boundary_index": i, "parent_index": parent,
                            "kind": "exterior" if sign < 0 else "hole"}
                           for i, (parent, sign) in enumerate(zip(topology.parents, topology.signs))],
            "layers": layer_diagnostics, "global_regions": global_diagnostics,
            "contact_events": events, "active_fronts": active,
            "join_planning": join_stats,
            "join_node_travel": dict(movement.spent),
            "added_nodes": completed.node_count - mesh.node_count,
            "added_elements": completed.element_count - mesh.element_count,
            "elapsed_seconds": perf_counter() - started}
        if floor:
            diagnostics["min_expand_ratio"] = floor
        mesh.replace_data(nodes=completed.nodes, elements=completed.elements)
        return FullAdaptiveMeshResult(mesh, outer_ids, layer_outlines, diagnostics, policy, front_chains)

    build_layer = partial(_build_prepared_layer, line_cache=LineOptionCache())
    pattern_index = PatternIndex(patterns)
    movement = JoinMovement(locked, topology.outer_outline, pattern_index, policy)
    join_stats = dict(candidate_pairs=0, candidate_layouts=0, patch_trials=0, recomputed_fronts=0)
    record_work("physical_versions")
    front_chains = []
    local = None
    for layer_index, size in enumerate(sizes):
        if local is None:
            sources = _call(lambda: plan_layer_sources(working, outlines, topology, size, pattern_index, ratio, floor),
                            stage="contact_planning", layer_index=layer_index)
            if sources.contact:
                options = dict(tolerance=policy, expand_ratio=ratio, min_expand_ratio=floor,
                               max_transition_count=max_transition_count, pattern_lines=patterns,
                               min_size_ratio=min_size_ratio, max_size_ratio=max_size_ratio,
                               small_element_size=small_element_size, small_element_group_count=small_element_group_count,
                               dense_mapping_angle=dense_mapping_angle, dense_min_gap_ratio=dense_min_gap_ratio)
                local = LocalLayers(sources.mesh, sources.outlines, topology.outer_outline, pattern_index,
                                    options, build_layer, _build_global_grid,
                                    movement=movement, join_stats=join_stats)
                local.initial_repairs = sources.repairs
        if local is not None:
            final = layer_index == len(sizes) - 1
            previous = sizes[layer_index - 1] if layer_index else None
            next_size = sizes[layer_index + 1] if not final else None
            chains, details, outer_ids = _call(
                lambda: build_joined_layer(local, size, previous, layer_index, final,
                                           next_size=next_size, validate_final=validate_local),
                stage="local_layers", layer_index=layer_index)
            front_chains.append(chains)
            layer_outlines.append([c[0].nodes if len(c) == 1 and c[0].closed else [] for c in chains])
            layer_diagnostics.append(details)
            if not final:
                continue
            events.extend(local.events)
            active.extend(local.active)
            return finish(local.mesh, outer_ids, front_chains, local.regions)
        working, outlines = sources.mesh, sources.outlines
        if layer_index == len(sizes) - 1:
            break
        reserve_ordinary_fronts(sources.prepared, topology, sizes[layer_index+1], pattern_index, ratio, floor)
        current, diagnostics = [], []
        for boundary_index, outline in enumerate(outlines):
            result = _call(
                lambda: build_layer(working, outline, sources.prepared[boundary_index], size,
                            tolerance=policy, min_expand_ratio=floor,
                            expand_ratio=ratio, pattern_lines=patterns,
                            max_transition_count=max_transition_count,
                            min_size_ratio=min_size_ratio, max_size_ratio=max_size_ratio,
                            small_element_size=small_element_size,
                            small_element_group_count=small_element_group_count,
                            dense_mapping_angle=dense_mapping_angle, dense_min_gap_ratio=dense_min_gap_ratio),
                stage="layer_construction", layer_index=layer_index, boundary_index=boundary_index)
            current.append(result.outline)
            diagnostics.append(result.diagnostics)
        validate_fronts(topology, [working.nodes[o, :2] for o in current],
                        layer_index=layer_index)
        outlines = current
        layer_outlines.append(current)
        active.append([dict(boundary_indices=[i], closed=True, nodes=o) for i, o in enumerate(current)])
        front_chains.append([[FrontChain(o, True)] for o in current])
        layer_diagnostics.append(diagnostics)

    final_index, final_size = len(sizes) - 1, sizes[-1]

    def plan_fronts():
        fronts, contact_indices, gap_limited = [], [], []
        for boundary_index, outline in enumerate(outlines):
            plan = _call(lambda: _world_section_plan(*_prepare_plan(
                             working, outline, final_size, patterns, ratio, policy, min_expand_ratio=floor,
                             _prepared_source=sources.prepared[boundary_index],
                             max_transition_count=max_transition_count, min_size_ratio=min_size_ratio,
                             max_size_ratio=max_size_ratio,
                             small_element_size=small_element_size,
                             small_element_group_count=small_element_group_count,
                             dense_mapping_angle=dense_mapping_angle, dense_min_gap_ratio=dense_min_gap_ratio)),
                         stage="final_layer_planning", layer_index=final_index,
                         boundary_index=boundary_index)
            fronts.append(_call(lambda: section_outline_points(plan), stage="final_layer_planning",
                                layer_index=final_index, boundary_index=boundary_index))
            # Chain positions survive repair-node renumbering when another boundary
            # is built first. Use the exact canonical contacts sent to the global grid.
            contact_indices.append(section_contact_indices(plan, fronts[-1]))
            gap_limited.append({(r["source_edge"], r["source_index"])
                                for r in plan.diagnostics["dense_mappings"] if r["gap_limited"]})
        return fronts, contact_indices, gap_limited

    def sample_regions(fronts):
        # Independent normalized frames can restore the same physical support as
        # adjacent floats. Give every generated front and seam anchor one identity
        # before any visibility cut adds points to a different boundary.
        _, fronts, _ = _call(lambda: canonical_geometry(
            topology.outer_outline, fronts, patterns, policy, fixed_constraints=True),
            stage="front_canonicalization", layer_index=final_index)
        validate_fronts(topology, fronts, stage="final_front_validation", layer_index=final_index)

        baseline, regions = [], []
        for region_index, domain in enumerate(complement_domains(topology, fronts)):
            lines = pattern_index.regional_lines(domain.outer_outline, policy.absolute)
            grid = _build_global_grid(final_size, domain.outer_outline, domain.holes, lines,
                                      policy, final_index, region_index)
            baseline.append((domain, grid))
            regions.append((domain, align_remaining_grid(grid, [domain.outer_outline, *domain.holes],
                                                         lines, final_size, policy.absolute)))
        return fronts, baseline, regions

    def complete(final_mesh):
        targets = [None] * len(outlines)
        global_diagnostics = []
        for region_index, (domain, result) in enumerate(regions):
            if domain.boundary_index is not None:
                targets[domain.boundary_index] = result.mesh.nodes[result.outer_outline, :2].copy()
            for boundary_index, hole_ids in zip(domain.hole_boundary_indices, result.hole_outlines):
                targets[boundary_index] = result.mesh.nodes[hole_ids, :2].copy()
            global_diagnostics.append({"region_index": region_index,
                                       "outer_boundary_index": domain.boundary_index,
                                       "hole_boundary_indices": list(domain.hole_boundary_indices),
                                       "diagnostics": result.diagnostics})

        current, diagnostics = [], []
        for boundary_index, (outline, target) in enumerate(zip(outlines, targets)):
            if target is None:
                raise QuadLayerError("a boundary has no global interface", stage="final_layer_construction",
                                     boundary_index=boundary_index, layer_index=final_index)
            # Stage interface nodes on the private copy; the caller is committed only
            # after both adaptive and global elements have passed final validation.
            target_ids = np.arange(final_mesh.node_count, final_mesh.node_count + len(target), dtype=np.int64)
            final_mesh.nodes = np.vstack((final_mesh.nodes, np.column_stack((target, np.zeros(len(target))))))
            dense, corners = contact_indices[boundary_index]
            front = fronts[boundary_index]
            prepared = sources.prepared[boundary_index]
            if corners:
                prepared = dict(prepared, balanced_outer_targets={k: front[i] for k, i in corners.items()})
            result = _call(lambda: build_layer(
                                final_mesh, outline, prepared, final_size, expand_ratio=ratio,
                                tolerance=policy, min_expand_ratio=floor,
                                pattern_lines=patterns, outline_o=target_ids, fixed_outer_boundary=True,
                                small_element_size=small_element_size,
                                small_element_group_count=small_element_group_count,
                                dense_mapping_angle=dense_mapping_angle, dense_min_gap_ratio=dense_min_gap_ratio,
                                _dense_seam_targets={k: front[i] for k, i in dense.items()},
                                _dense_gap_limited=gap_limited[boundary_index]),
                           stage="final_layer_construction", layer_index=final_index,
                           boundary_index=boundary_index)
            current.append(result.outline)
            diagnostics.append(result.diagnostics)
        completed, outer_ids = _call(lambda: _assemble(final_mesh, current, regions), stage="global_assembly")
        validate(completed, outer_ids, events)
        return completed, outer_ids, current, diagnostics, global_diagnostics

    def build_fixed_layers():
        while True:
            aligned = [i for i, (_, grid) in enumerate(regions) if grid is not baseline[i][1]]
            try:
                trial = Mesh2D(working.nodes, working.elements) if aligned or moved_contacts else working
                return complete(trial)
            except QuadLayerError as error:
                if not aligned:
                    raise
                boundary = error.context.get("boundary_index")
                failed = [i for i in aligned if boundary is not None and
                          boundary in (regions[i][0].boundary_index, *regions[i][0].hole_boundary_indices)]
                for i in failed or aligned:
                    regions[i] = baseline[i]

    for skip_balance in (False, True):
        fronts, contact_indices, gap_limited = plan_fronts()
        moved_contacts = any(corners for _, corners in contact_indices)
        try:
            fronts, baseline, regions = sample_regions(fronts)
            result = build_fixed_layers()
            break
        except (QuadLayerError, GeometryToleranceError) as error:
            if skip_balance or not moved_contacts or not retryable_corner_front_error(error):
                raise
            # Rebuild the remainder and every fixed interface from the original
            # final-layer state when an optional contact made them infeasible.
    completed, outer_ids, current, diagnostics, global_diagnostics = result
    layer_outlines.append(current)
    active.append([dict(boundary_indices=[i], closed=True, nodes=o) for i, o in enumerate(current)])
    layer_diagnostics.append(diagnostics)
    front_chains.append([[FrontChain(o, True)] for o in current])
    return finish(completed, outer_ids, front_chains, global_diagnostics)


__all__ = ["generate_full_adaptive_mesh", "FullAdaptiveMeshResult", "FrontChain"]
