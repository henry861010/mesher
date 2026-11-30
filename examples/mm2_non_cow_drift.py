"""Reproduce progressive skew at the fixed non-COW interface of mm2_optimize_v1.

Both cases use the example COW and its original cutout. The refined case adds
three runs of 12 edges at pitch 370 on each of the top, left and right sides.
Angles are measured from the side normal on edges spanning the second layer.

Run both cases headlessly from the repository root, using the v1 dependencies.
    PYTHONPATH=src venv/bin/python examples/mm2_non_cow_drift.py --plot build/mm2-non-cow-drift.png

To compare two revisions, save the refined mesh with --save-refined before
changing the planner, then pass that file to --compare-refined with --plot.
"""

import argparse
from functools import reduce
from pathlib import Path

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh
from mesher.mesh2d.quality import MeshQualityChecker

if __package__:
    from . import mm2_optimize_v1 as v1
else:
    import mm2_optimize_v1 as v1


PITCH = 370
RUN_OFFSETS = PITCH * np.arange(-6, 7)


def _dense_stations(axis, centers):
    """Replace six coarse intervals by a 12-edge run and two flanking edges."""
    refined = axis
    runs = []
    for center in centers:
        i = np.argmin(np.abs(axis - center))
        run = axis[i] + RUN_OFFSETS
        refined = np.r_[refined[refined <= axis[i - 3]], run, refined[refined >= axis[i + 3]]]
        runs.append(run)
    return refined, runs


def _refined_ring(grid, bounds):
    """Extend cuts outward from the top, left and right sides of the existing hole."""
    x, y = (np.unique(grid.nodes[:, k]) for k in (0, 1))
    (xmin, ymin), (xmax, ymax) = bounds
    top_x, top_runs = _dense_stations(x[(x >= xmin) & (x <= xmax)], [-15000, 0, 15000])
    side_y, side_runs = _dense_stations(y[(y >= ymin) & (y <= ymax)], [-22000, 0, 22000])
    # The side strips sit between the top and bottom strips. All four share
    # the original grid stations along their joins and around the stiffener.
    strips = [
        (np.r_[x[x < xmin], top_x, x[x > xmax]], y[y >= ymax]),
        (x, y[y <= ymin]),
        (x[x <= xmin], side_y),
        (x[x >= xmax], side_y),
    ]
    patches = (generate_rectilinear_mesh(v1.GLOBAL_ELEMENT_SIZE, xs, ys) for xs, ys in strips)
    ring = EditorMesh2D.equivalence(reduce(EditorMesh2D.merge, patches))
    hole, _ = sorted(EditorMesh2D.outlines(ring), key=lambda ids: np.ptp(ring.nodes[ids, 0]))
    xy = ring.nodes[hole, :2]
    for normal, level, runs in ((1, ymax, top_runs), (0, xmin, side_runs), (0, xmax, side_runs)):
        stations = xy[xy[:, normal] == level, 1 - normal]
        for run in runs:
            in_run = stations[(stations >= run[0]) & (stations <= run[-1])]
            np.testing.assert_array_equal(np.sort(in_run), run)
    np.testing.assert_array_equal(np.sort(xy[xy[:, 1] == ymin, 0]), x[(x >= xmin) & (x <= xmax)])
    return ring, (top_runs[-1][0], top_runs[-1][-1])


def _cross_edges(mesh, adapter_start, cow_bounds, hole_bounds):
    """Find actual full-height second-layer edges on the four straight sides."""
    quads = mesh.elements[adapter_start:]
    edges = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    links = mesh.nodes[np.vstack((edges, edges[:, ::-1])), :2]
    expansion = v1.FIRST_LAYER_EXPAND_RATIO * v1.GLOBAL_ELEMENT_SIZE
    by_side = {}
    for side, normal, end in (("top", 1, 1), ("left", 0, 0), ("right", 0, 1), ("bottom", 1, 0)):
        tangent = 1 - normal
        inner = cow_bounds[end, normal] + (expansion if end else -expansion)
        outer = hole_bounds[end, normal]
        # Limit both ends to the span of the original COW side to omit corners.
        along = links[:, :, tangent]
        keep = (np.isclose(links[:, 0, normal], inner, atol=1e-6, rtol=0)
                & np.isclose(links[:, 1, normal], outer, atol=1e-6, rtol=0)
                & (along >= cow_bounds[0, tangent]).all(axis=1)
                & (along <= cow_bounds[1, tangent]).all(axis=1))
        side_links = links[keep]
        by_side[side] = side_links[np.argsort(side_links[:, 1, tangent])]
    return by_side


def _fixed_start(mesh, adapter_start, cow_bounds):
    """Locate the second-layer elements outside the first rectangular front."""
    expansion = v1.FIRST_LAYER_EXPAND_RATIO * v1.GLOBAL_ELEMENT_SIZE
    centers = mesh.nodes[mesh.elements[adapter_start:], :2].mean(axis=1)
    outside = np.any((centers < cow_bounds[0] - expansion) | (centers > cow_bounds[1] + expansion), axis=1)
    first = np.flatnonzero(outside)[0]
    if not outside[first:].all():
        raise ValueError("Expected v1 to append the entire fixed layer last")
    return adapter_start + first


def _report(label, mesh, fixed_start, sides):
    fixed = mesh.elements[fixed_start:]
    quality = MeshQualityChecker.from_arrays(mesh.nodes, fixed).calculate_scaled_jacobian()
    print(f"{label}   {len(fixed)} fixed-layer Quad4   min scaled Jacobian {quality.values.min():.4f}")
    for side, links in sides.items():
        if not len(links):
            print(f"  {side:6s}  no direct full-height edges")
            continue
        tangent = 0 if side in ("top", "bottom") else 1
        delta = np.abs(links[:, 0] - links[:, 1])
        angles = np.degrees(np.arctan2(delta[:, tangent], delta[:, 1 - tangent]))
        print(f"  {side:6s}  max offset {delta[:, tangent].max():7.1f}  "
              f"P95 angle {np.percentile(angles, 95):5.1f} deg  max angle {angles.max():5.1f} deg  "
              f"above 45 deg {sum(angles > 45)}/{len(angles)}")


def save_plot(path, cases, window, top_y, labels=("Baseline", "Refined")):
    """Compare actual top-side mesh edges in a common, equal-scale viewport."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.figure import Figure

    lo, hi = window
    selected = []
    for _, sides in cases:
        links = sides["top"]
        outer_x = links[:, 1, 0]
        keep = (outer_x >= lo - 1e-6) & (outer_x <= hi + 1e-6)
        selected.append(links[keep])
    points = np.vstack([[[lo, top_y], [hi, top_y]], *(links.reshape(-1, 2) for links in selected)])
    xmin = min(lo, points[:, 0].min())
    xmax = max(hi, points[:, 0].max())
    pad = 0.06 * (xmax - xmin)
    xlim = (xmin - pad, xmax + pad)
    ylim = (min(points[:, 1].min(), top_y) - pad, max(points[:, 1].max(), top_y) + pad)

    fig = Figure(figsize=(10, 7.6), layout="constrained")
    FigureCanvasAgg(fig)
    baseline, dense, drift = fig.subplots(3, height_ratios=(1, 1, 0.9))
    for axis, (mesh, _), links, label, color in zip(
        (baseline, dense), cases, selected, labels, ("#37678a", "#ac451e")
    ):
        cells = mesh.nodes[mesh.elements, :2]
        visible = ((cells.max(axis=1) >= (xlim[0], ylim[0])) &
                   (cells.min(axis=1) <= (xlim[1], ylim[1]))).all(axis=1)
        axis.add_collection(PolyCollection(cells[visible], facecolors="none",
                                           edgecolors="#88949f", linewidths=0.6))
        axis.add_collection(LineCollection(links, colors=color, linewidths=1.6))
        axis.scatter(*links[:, 1].T, color=color, s=13, zorder=3)
        axis.set(xlim=xlim, ylim=ylim, aspect="equal", ylabel="y")
        axis.set_title(f"{label} mesh", loc="left", weight="bold")
        drift.plot(links[:, 1, 0], links[:, 0, 0] - links[:, 1, 0], ".-",
                   color=color, label=label)
    dense.plot([lo, hi], [top_y, top_y], color="#ac451e", linewidth=2.2)
    dense.set_title(f"{labels[1]} mesh   ·   12 × 370 along the outer boundary",
                    loc="left", weight="bold")
    drift.axhline(0, color="#77818b", linewidth=0.7, zorder=0)
    drift.set(xlabel="Outer node x", ylabel="Inner x − outer x")
    drift.set_title("Horizontal offset of highlighted edges", loc="left", weight="bold")
    drift.legend(frameon=False)
    drift.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=165, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Save a top-side comparison image.")
    parser.add_argument("--save-refined", type=Path, help="Save the refined mesh as a NumPy archive.")
    parser.add_argument("--compare-refined", type=Path, help="Compare a previous refined mesh with this run.")
    args = parser.parse_args()

    cow = v1.get_cow_mesh()
    cow_bounds = np.stack((cow.nodes[:, :2].min(axis=0), cow.nodes[:, :2].max(axis=0)))
    grid = v1.get_no_cow_mesh()
    baseline = v1.merge_by_adapter(cow, grid)
    # v1 deletes the cutout cells in place. Reuse the realized hole so the
    # band width is identical even where the cutout falls between grid lines.
    hole, _ = sorted(EditorMesh2D.outlines(grid), key=lambda ids: np.ptp(grid.nodes[ids, 0]))
    xy = grid.nodes[hole, :2]
    bounds = np.stack((xy.min(axis=0), xy.max(axis=0)))
    ring, window = _refined_ring(grid, bounds)
    dense = v1.merge_by_adapter(cow, ring)
    cases = []
    inputs = [("Baseline", baseline, cow.element_count + grid.element_count),
              ("Refined", dense, cow.element_count + ring.element_count)]
    if args.compare_refined:
        with np.load(args.compare_refined, allow_pickle=False) as ref:
            previous = Mesh2D(ref["nodes"], ref["elements"])
            previous_start = int(ref["adapter_start"])
        old_first = _fixed_start(previous, previous_start, cow_bounds)
        new_first = _fixed_start(dense, inputs[1][2], cow_bounds)
        prefix = previous.elements[:old_first]
        if not np.array_equal(prefix, dense.elements[:new_first]):
            raise ValueError("Comparison requires identical COW, non-COW and first-layer elements")
        ids = np.unique(prefix)
        if not np.array_equal(previous.nodes[ids], dense.nodes[ids]):
            raise ValueError("Comparison requires identical input node coordinates")
        inputs = [("Previous", previous, previous_start), ("Current", dense, inputs[1][2])]
    if args.save_refined:
        args.save_refined.parent.mkdir(parents=True, exist_ok=True)
        with args.save_refined.open("wb") as file:
            np.savez_compressed(file, nodes=dense.nodes, elements=dense.elements, adapter_start=inputs[1][2])
    for label, mesh, adapter_start in inputs:
        fixed_start = _fixed_start(mesh, adapter_start, cow_bounds)
        links = _cross_edges(mesh, fixed_start, cow_bounds, bounds)
        _report(label, mesh, fixed_start, links)
        cases.append((mesh, links))

    labels = tuple(case[0] for case in inputs)
    for label, (_, sides) in zip(labels, cases):
        top = sides["top"]
        in_run = top[(top[:, 1, 0] >= window[0]) & (top[:, 1, 0] <= window[1])]
        print(f"{label} in top-right window, ordered by increasing outer x")
        print("  outer x          ", np.round(in_run[:, 1, 0]).astype(int).tolist())
        print("  inner x - outer x", np.round(in_run[:, 0, 0] - in_run[:, 1, 0]).astype(int).tolist())
    if args.plot:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        save_plot(args.plot, cases, window, bounds[1, 1], labels)


if __name__ == "__main__":
    main()
