"""Physical guides and sampled narrow-band diagnostics on contact patches."""

from ._contact_bridge import _mesh_stations, _samples
from .layer._geometry import BoxIndex
from .layer._old_mesh import counted_edge_keys
from .layer._patterns import AxisPattern, covered_intervals


def _patch_patterns(mesh, patterns, tol):
    """Yield (input index, segment) for guides still needed by the patch.

    An interior edge ending on the seed boundary already satisfies the guide
    up to that node. Passing its endpoint to the patch would project a cut
    into the surrounding mesh even if the guide stops there.
    """
    if not len(patterns):
        return
    keys, counts = counted_edge_keys(mesh.elements)
    edges = mesh.nodes[keys[counts == 2], :2]
    edge_index = BoxIndex(edges.min(axis=1), edges.max(axis=1), tol)
    for pattern_id, line in enumerate(patterns):
        pattern = AxisPattern.from_points(line)
        nearby = edge_index.query(*pattern.bounds())
        covered = covered_intervals(pattern, edges[nearby], tol)
        if not covered:
            yield pattern_id, line
            continue
        start = pattern.lo
        for lo, hi in sorted(covered):
            if lo - start > tol:
                yield pattern_id, (pattern.point(start), pattern.point(lo))
            start = max(start, hi)
        if pattern.hi - start > tol:
            yield pattern_id, (pattern.point(start), pattern.point(pattern.hi))


def measure_runs(mesh, reports, tol):
    """Measure actual sampled target edges, including cuts required by parity."""
    stations = _mesh_stations(mesh)
    for _, _, run in reports:
        a, b = run["target_segment"]
        axis = int(a[0] == b[0])
        lo, hi = sorted((a[axis], b[axis]))
        points = _samples(a[1-axis], axis, lo, hi, stations, tol)
        lengths = [] if points is None else points[1:, axis] - points[:-1, axis]
        run["edge_length_range"] = [float(min(lengths)), float(max(lengths))] if len(lengths) else None
