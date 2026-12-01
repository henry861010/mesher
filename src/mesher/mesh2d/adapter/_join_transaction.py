"""Retry a contact when its actual adjacent band or fixed final interface fails."""
from __future__ import annotations

import numpy as np

from ._full_geometry import retryable_corner_front_error
from ._quality import exceeds_join_aspect, quad_shape, quality_summary
from .layer._types import QuadLayerError


def check_continuations(local):
    """Measure the actual cells built against each exposed edge of a join."""
    if not local.layer_trials:
        return
    mesh = local.mesh
    first = min(stop for _, _, _, stop in local.layer_trials)
    stride = mesh.node_count
    owners = {}
    adjacent = {}
    for footprint, _, edges, stop in local.layer_trials:
        adjacent[stop] = set()
        for i, j in edges:
            owners.setdefault(min(i, j)*stride + max(i, j), set()).add(stop)
    keys = np.fromiter(owners, np.int64)
    for start in range(first, mesh.element_count, 65536):
        cells = mesh.elements[start:start+65536].astype(np.int64)
        other = np.roll(cells, -1, axis=1)
        edges = np.minimum(cells, other)*stride + np.maximum(cells, other)
        rows, cols = np.nonzero(np.isin(edges, keys))
        for row, edge in zip(rows + start, edges[rows, cols]):
            for stop in owners[edge]:
                if row >= stop:
                    adjacent[stop].add(row)

    # An adjacent quad can share several cap edges, and one cap can occur in
    # several trial projections. Measure each actual element once per patch.
    events = {e["element_end"]: e for e in local.events if e["kind"] == "region_merge"}
    for footprint, _, _, stop in local.layer_trials:
        rows = np.fromiter(adjacent[stop], np.intp)
        aspect, jac, shortest = quad_shape(mesh.nodes[mesh.elements[rows], :2],
                                           min_edge=local.policy.absolute, with_edge_length=True)
        quality = quality_summary(aspect, jac, shortest)
        if np.any(exceeds_join_aspect(aspect) | ~(jac > 0)):
            raise QuadLayerError("the adjacent contact band exceeds the Quad4 quality limit",
                                 code="join_quality", stage="join_continuation",
                                 footprint=footprint, **quality)
        events[stop]["adjacent_band_quality"] = quality


def build_joined_layer(local, size, previous, layer, final, *, next_size, validate_final):
    # Mesh edits append privately owned arrays. Retain the original backing
    # arrays so rollback allocates a mesh only when a continuation actually fails.
    original_mesh = local.mesh
    nodes, cells = original_mesh.nodes, original_mesh.elements
    labels, groups, oblique = local.labels.copy(), local.group_ids.copy(), local.oblique.copy()
    point_nodes = local.point_nodes.copy()
    point_owners = local.point_owners.copy()
    initial_repairs = local.initial_repairs
    movement = local.movement
    locked, positions, spent = movement.locked.copy(), movement.positions.copy(), movement.spent.copy()
    allowances, supports = movement.allowance.copy(), movement.supports.copy()
    lengths = [len(local.events), len(local.regions), len(local.active)]
    local.rejected_continuations = {}
    local.baseline_regions = set()
    local.skip_final_balance = False
    while True:
        local.aligned_regions = {}
        local.layer_trials = []
        local.used_balanced_front = False
        try:
            chains, records = local.layer(size, previous, layer, final, next_size=next_size)
            check_continuations(local)
            outer_ids = validate_final(local) if final else None
            return chains, records, outer_ids
        except ValueError as error:
            retry_front = (final and local.used_balanced_front and not local.skip_final_balance
                           and retryable_corner_front_error(error))
            if not isinstance(error, QuadLayerError) and not (local.aligned_regions or retry_front):
                raise
            affected = set(getattr(error, "context", {}).get("boundary_indices", ()))
            if local.aligned_regions:
                # Undo an optional interface change before rejecting a contact
                # or propagating a fixed-boundary construction failure.
                failed = {i for i, owners in local.aligned_regions.items() if affected & owners}
                local.baseline_regions.update(failed or local.aligned_regions)
            elif retry_front:
                # Rebuild the remaining grid and fixed layouts from the saved
                # layer state before discarding an otherwise feasible join.
                local.skip_final_balance = True
                local.baseline_regions.clear()
            else:
                if error.code in {"numeric_range_exceeded", "element_limit_exceeded"}:
                    raise
                exact = error.context.get("footprint")
                exact = None if exact is None else tuple(map(tuple, exact))
                rejected = next((i for i in reversed(range(len(local.layer_trials)))
                                 if (exact is None or local.layer_trials[i][0] == exact)
                                 and (not affected or affected.intersection(local.layer_trials[i][1]))), None)
                if rejected is None:
                    raise
                # Its continuation can become feasible if a preceding neighbour's
                # join changes. Exclude it only on the branch actually tested.
                branch = tuple(trial[0] for trial in local.layer_trials[:rejected+1])
                local.rejected_continuations[branch] = dict(code=error.code, message=str(error),
                                                            footprint=branch[-1], context=error.context)
                # A different join can give the re-planned regions new indices.
                local.baseline_regions.clear()
        local.mesh = original_mesh
        if original_mesh.nodes is not nodes or original_mesh.elements is not cells:
            local.mesh.replace_data(nodes=nodes, elements=cells)
        local.labels, local.group_ids, local.oblique = labels.copy(), groups.copy(), oblique.copy()
        local.point_nodes, local.point_owners = point_nodes.copy(), point_owners.copy()
        local.initial_repairs = initial_repairs
        movement.locked, movement.positions, movement.spent = locked.copy(), positions.copy(), spent.copy()
        movement.allowance, movement.supports = allowances.copy(), supports.copy()
        movement.bind(None)
        del local.events[lengths[0]:], local.regions[lengths[1]:], local.active[lengths[2]:]
        local.search.begin(None)
