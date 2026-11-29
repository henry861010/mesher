"""Build a package mesh with 5-unit die-corner seeds and 50, 250, 1000 adapter layers.

Run from the repository root with the process-flow dependencies installed.
Omit --no-show to inspect elements with a low Gauss Jacobian ratio in PyVista.

    PYTHONPATH=src venv/bin/python examples/mm2_optimize_v2.py --no-show
"""

import argparse
from functools import reduce
from itertools import combinations
from math import inf

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import generate_full_adaptive_mesh
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh
from mesher.utils import get_mm2_control_area

if __package__:
    from . import mm2_optimize_v1 as v1
else:
    import mm2_optimize_v1 as v1


# ADAPTER_ELEMENT_SIZES = (50, 250, v1.GLOBAL_ELEMENT_SIZE)
ADAPTER_ELEMENT_SIZES = (25, 125, 500, v1.GLOBAL_ELEMENT_SIZE)
FILLET_GAP_FRACTION = 0.8
JACOBIAN_THRESHOLD = 0.4


def _minimum_fillet_gap(lines):
    """Measure the closest parallel fillet sides with positive overlap along their length."""
    gap = inf
    for axis in (0, 1):
        normal = 1 - axis
        spans = [
            (a[normal], min(a[axis], b[axis]), max(a[axis], b[axis]))
            for a, b in lines if a[normal] == b[normal]
        ]
        for (p, lo, hi), (q, other_lo, other_hi) in combinations(spans, 2):
            if p != q and max(lo, other_lo) < min(hi, other_hi):
                gap = min(gap, abs(q - p))
    if gap == inf:
        raise ValueError("Fillet geometry needs overlapping parallel sides to measure a gap")
    return gap


def _rectangle(x1, y1, x2, y2, *, margin=0):
    return [(x1 - margin, y1 - margin), (x2 + margin, y1 - margin),
            (x2 + margin, y2 + margin), (x1 - margin, y2 + margin)]


def _edges(corners):
    return zip(corners, corners[1:] + corners[:1])


def _corner_seeds(die_boxes):
    areas = get_mm2_control_area(die_boxes, corner_extent=25, max_gap=v1.UF_GAP)
    patches = (
        generate_rectilinear_mesh(v1.FOCUS_ELEMENT_SIZE, [x1, x2], [y1, y2])
        for x1, y1, x2, y2 in areas
    )
    # Adjacent control rectangles must share node IDs before the adapter grows their outlines.
    return EditorMesh2D.equivalence(reduce(EditorMesh2D.merge, patches))


def build_package_mesh() -> Mesh2D:
    """Grow the die-corner meshes to the SBT perimeter, preserving every material interface."""
    die_boxes = v1._get_die_boxes()
    fillet_lines = v1._get_fillet_pattern_lines(die_boxes)
    min_gap = _minimum_fillet_gap(fillet_lines)
    # The full adapter uses one ratio for all layers. The largest target sets the widest threshold.
    min_expand_ratio = FILLET_GAP_FRACTION * min_gap / max(ADAPTER_ELEMENT_SIZES)

    pattern_lines = [edge for bounds in die_boxes for edge in _edges(_rectangle(*bounds))]
    # pattern_lines.extend(fillet_lines)
    lower, _, upper, _ = v1._get_cow_outline()
    cow_bounds = (*lower, *upper)
    stiffener_outer = v1.COW_TO_STIFFENER + v1.STIFFENER_WIDTH
    for margin in (0, v1.COW_TO_STIFFENER, stiffener_outer):
        pattern_lines.extend(_edges(_rectangle(*cow_bounds, margin=margin)))
    sbt = _rectangle(*cow_bounds, margin=stiffener_outer + v1.STIFFENER_TO_SBT)

    seed = _corner_seeds(die_boxes)
    print(f"Minimum fillet gap {min_gap:g}, min_expand_ratio {min_expand_ratio:g}", flush=True)
    return generate_full_adaptive_mesh(
        seed, list(ADAPTER_ELEMENT_SIZES), outer_outline=sbt,
        pattern_lines=pattern_lines, min_expand_ratio=min_expand_ratio,
    ).mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-show", action="store_true", help="Skip the interactive mesh viewer.")
    args = parser.parse_args()

    mesh = build_package_mesh()
    ratios = EditorMesh2D.jacobian_ratios(mesh, sampling="gauss")
    below_threshold = np.flatnonzero(ratios < JACOBIAN_THRESHOLD)
    print(f"{mesh.node_count:,} nodes, {mesh.element_count:,} Quad4 elements")
    print(f"Minimum Gauss Jacobian ratio {ratios.min():.6f}, "
          f"{len(below_threshold)} elements below {JACOBIAN_THRESHOLD:g}")
    if not args.no_show:
        from mesher.mesh2d.visualization import view_mesh

        view_mesh(mesh, element_indices=below_threshold, die_boxes=v1._get_die_boxes())


if __name__ == "__main__":
    main()
