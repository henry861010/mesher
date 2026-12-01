"""Reproduce progressive skew at the fixed non-COW interface of mm2_optimize_v1.

Both cases use the example COW and its original cutout. The refined case adds
three runs of 12 edges at pitch 370 on each of the top, left and right sides.
Angles are measured from the side normal on edges spanning the second layer.

Run both cases headlessly from the repository root, using the v1 dependencies.
    PYTHONPATH=src venv/bin/python examples/mm2_non_cow_drift.py --window left-lower --plot build/mm2-non-cow-left.png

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
    return ring, {"top-right": top_runs[-1], "left-lower": side_runs[0]}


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


def save_plot(path, cases, run, boundary, side):
    """Display both meshes in a common frame with the non-COW boundary at zero."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.figure import Figure

    def local(points):
        if side == "left":
            return [run[-1], boundary] - points[..., [1, 0]]
        return points - [run[0], boundary]

    length = run[-1] - run[0]
    points = np.vstack([[[0, 0], [length, 0]],
                        *(local(links).reshape(-1, 2) for _, _, links in cases)])
    pad = 0.06 * np.ptp(points[:, 0])
    xlim = (points[:, 0].min() - pad, points[:, 0].max() + pad)
    ylim = (points[:, 1].min() - pad, points[:, 1].max() + pad)

    fig = Figure(figsize=(12, 5.8), layout="constrained")
    FigureCanvasAgg(fig)
    panels = fig.add_gridspec(2, 2)
    baseline, dense = fig.add_subplot(panels[0, 0]), fig.add_subplot(panels[0, 1])
    drift = fig.add_subplot(panels[1, :])
    direction = "down the left side" if side == "left" else "right along the top side"
    for axis, (label, mesh, edges), color in zip((baseline, dense), cases, ("#37678a", "#ac451e")):
        cells = local(mesh.nodes[:, :2])[mesh.elements]
        links = local(edges)
        visible = ((cells.max(axis=1) >= (xlim[0], ylim[0])) &
                   (cells.min(axis=1) <= (xlim[1], ylim[1]))).all(axis=1)
        axis.add_collection(PolyCollection(cells[visible], facecolors="none",
                                           edgecolors="#88949f", linewidths=0.6))
        axis.add_collection(LineCollection(links, colors=color, linewidths=1.6))
        axis.scatter(*links[:, 1].T, color=color, s=13, zorder=3)
        axis.set(xlim=xlim, ylim=ylim, aspect="equal", ylabel="Normal distance",
                 xlabel=f"Distance {direction}")
        axis.set_title(f"{label} mesh", loc="left", weight="bold")
        drift.plot(links[:, 1, 0], links[:, 0, 0] - links[:, 1, 0], ".-",
                   color=color, label=label)
    dense.plot([0, length], [0, 0], color="#ac451e", linewidth=2.2)
    dense.set_title(f"{cases[1][0]} mesh   ·   12 × 370 on the outer boundary",
                    loc="left", weight="bold")
    drift.axhline(0, color="#77818b", linewidth=0.7, zorder=0)
    drift.set(xlabel=f"Distance {direction} from the start of the run",
              ylabel="Inner − outer tangential offset")
    drift.set_title("Tangential offset of highlighted edges", loc="left", weight="bold")
    drift.legend(frameon=False)
    drift.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=165, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=("top-right", "left-lower"), default="top-right",
                        help="Select a dense run for the offset list and plot.")
    parser.add_argument("--plot", type=Path, help="Save a comparison image of the selected run.")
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
    ring, windows = _refined_ring(grid, bounds)
    run = windows[args.window]
    if args.window == "left-lower":
        side, tangent, boundary = "left", 1, bounds[0, 0]
    else:
        side, tangent, boundary = "top", 0, bounds[1, 1]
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
        sides = _cross_edges(mesh, fixed_start, cow_bounds, bounds)
        _report(label, mesh, fixed_start, sides)
        links = sides[side]
        along = links[:, 1, tangent]
        in_run = links[(along >= run[0] - 1e-6) & (along <= run[-1] + 1e-6)]
        if side == "left":
            in_run = in_run[::-1]  # Walk down the left side.
        cases.append((label, mesh, in_run))
        coord = "xy"[tangent]
        print(f"{label} in {args.window} window")
        print(f"  outer {coord}", np.rint(in_run[:, 1, tangent]).astype(int).tolist())
        offsets = in_run[:, 0, tangent] - in_run[:, 1, tangent]
        print(f"  inner {coord} - outer {coord}", np.rint(offsets).astype(int).tolist())
        widths = np.abs(in_run[:, 0, 1 - tangent] - in_run[:, 1, 1 - tangent])
        angles = np.degrees(np.arctan2(np.abs(offsets), widths))
        print("  angle from normal (deg)", angles.round(1).tolist())
    if args.plot:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        save_plot(args.plot, cases, run, boundary, side)


if __name__ == "__main__":
    main()
