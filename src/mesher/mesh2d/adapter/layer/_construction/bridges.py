"""Physical transverse edges in a constructed LINE, in its own tangent frame."""
from __future__ import annotations

import numpy as np

from ..._quality import quad_shape


def band_edges(nodes, quads, source, outer):
    """Return unique (inner, outer) edges, shear and covered cell indices.

    Section-end seams belong to both neighboring sections and may be prescribed.
    Only the interior connections are choices of the LINE planner.
    """
    source, outer = np.asarray(source), np.asarray(outer)
    # Unit and section patches use local node IDs. Classify each node once,
    # including a node that belongs to both rows. Committed sections can use
    # sparse IDs from a much larger mesh, so keep that lookup section-sized.
    if len(nodes) <= 4 * (quads.size + len(source) + len(outer)):
        rows = np.zeros(len(nodes), dtype=np.uint8)
        rows[source] = 1
        rows[outer] |= 2
        membership = rows[quads]
        in_source, in_outer = (membership & 1) != 0, (membership & 2) != 0
    else:
        in_source, in_outer = np.isin(quads, source), np.isin(quads, outer)
    following = [1, 2, 3, 0]
    forward = (in_source & in_outer[:, following]).ravel()
    reverse = (in_outer & in_source[:, following]).ravel()
    a, b = quads.ravel(), quads[:, following].ravel()
    selected = np.flatnonzero(forward | reverse)
    i = np.where(forward[selected], a[selected], b[selected])
    j = np.where(forward[selected], b[selected], a[selected])
    keep = ~(((i == source[0]) & (j == outer[0])) |
             ((i == source[-1]) & (j == outer[-1])))
    if not np.any(keep):
        return np.empty((0, 2), dtype=quads.dtype), np.empty(0), np.empty(0, dtype=np.intp)
    # Node IDs are nonnegative int32 indices. Packed integer sorting gives
    # the same lexicographic order as sorting pairs, without a structured dtype.
    keys = np.unique((i[keep].astype(np.int64) << 32) | j[keep])
    edges = np.column_stack((keys >> 32, keys & 0xffffffff)).astype(quads.dtype, copy=False)
    tangent = nodes[outer[-1], :2] - nodes[outer[0], :2]
    tangent = tangent / np.linalg.norm(tangent)
    delta = nodes[edges[:, 1], :2] - nodes[edges[:, 0], :2]
    along = np.abs(delta @ tangent)
    across = np.abs(delta @ np.array([-tangent[1], tangent[0]]))
    shear = np.divide(along, across, out=np.full_like(along, np.inf), where=across > 0)
    return edges, shear, np.unique(selected[keep] // 4)


def _bands(nodes, quads, source, outer, middle=()):
    rows = (source, middle, outer) if len(middle) else (source, outer)
    return [band_edges(nodes, quads, first, second) for first, second in zip(rows, rows[1:])]


def _combine(bands):
    return tuple(np.concatenate(items) for items in zip(*bands))


def score_patch(patch):
    info = patch.diagnostics
    if 'bridge_score' not in info:
        _, shear, _ = _combine(_bands(patch.nodes, patch.quads, patch.source_ids,
                                            patch.outer_ids, info.get('midline_ids', ())))
        jacobian = float(quad_shape(patch.nodes[patch.quads, :2])[1].min())
        if len(shear):
            peak = float(np.degrees(np.arctan(shear.max())))
            error = float(np.mean(shear ** 2))
        else:
            # Rank an isolated cap by its worst corner deviation. Its reported
            # physical bridge angle stays absent, even for a rectangular cap.
            peak = float(np.degrees(np.arccos(np.clip(jacobian, 0., 1.))))
            error = max(0., 1. / jacobian ** 2 - 1.)
        info['bridge_score'] = (round(peak, 8), round(error, 10), -round(jacobian, 10), len(patch.quads))
    return info['bridge_score']


def summary(nodes, edges, shear):
    angles = np.degrees(np.arctan(shear))
    worst = int(np.argmax(angles)) if len(angles) else None
    return dict(edge_count=len(edges), above_45=int(np.count_nonzero(angles > 45. + 1.e-10)),
                max_deg=float(angles[worst]) if worst is not None else None,
                p95_deg=float(np.percentile(angles, 95)) if len(edges) else None,
                worst_edge=edges[worst].tolist() if worst is not None else None,
                worst_edge_xy=nodes[edges[worst], :2].tolist() if worst is not None else None)


def report_committed(nodes, quads, diagnostics, element_offset, *, fixed_outer_boundary):
    """Recompute angles on the smoothed, restored, world-coordinate mesh."""
    all_edges, all_shear, weakest = [], [], []
    worst_section = None
    peak = -1.
    unit_count = covered_units = 0
    for section in diagnostics["section_details"]:
        if section["kind"] != "LINE":
            continue
        start = section["element_start"]
        cells = quads[start - element_offset:section["element_end"] - element_offset]
        bands = _bands(nodes, cells, section["source_chains"][0], section["outer_ids"],
                       section.get("midline_ids", ()))
        edges, shear, covered = _combine(bands)
        jac = quad_shape(nodes[cells, :2])[1]
        local = summary(nodes, edges, shear)
        if fixed_outer_boundary and len(shear):
            section["fixed_bridge_angle"] = local["max_deg"]
            section["fixed_bridge_mean_squared_shear"] = float(np.mean(shear ** 2))
        local["min_scaled_jacobian"] = float(jac.min())
        if len(bands) > 1:
            local["sublayers"] = [summary(nodes, pairs, values) for pairs, values, _ in bands]
        uncovered = []
        for unit_id in section["unit_ids"]:
            unit = diagnostics["units"][unit_id]
            lo, hi = unit["element_start"] - start, unit["element_end"] - start
            if not np.any((covered >= lo) & (covered < hi)):
                worst = float(jac[lo:hi].min())
                uncovered.append(dict(unit_id=unit_id, min_scaled_jacobian=worst,
                                      max_corner_deviation_deg=float(np.degrees(np.arccos(np.clip(worst, 0, 1))))))
        local["units_without_interior_bridge"] = uncovered
        local["unit_count"] = len(section["unit_ids"])
        local["covered_units"] = local["unit_count"] - len(uncovered)
        unit_count += local["unit_count"]
        covered_units += local["covered_units"]
        if local["max_deg"] is not None and local["max_deg"] > peak:
            peak, worst_section = local["max_deg"], section["section_id"]
        section["line_bridges"] = local
        all_edges.append(edges)
        all_shear.append(shear)
        weakest.append(local["min_scaled_jacobian"])
    edges = np.concatenate(all_edges) if all_edges else np.empty((0, 2), dtype=int)
    values = np.concatenate(all_shear) if all_shear else np.empty(0)
    metrics = summary(nodes, edges, values)
    metrics.update(min_scaled_jacobian=min(weakest, default=None), worst_section_id=worst_section,
                   unit_count=unit_count, covered_units=covered_units)
    diagnostics["line_bridges"] = metrics
