"""Compare straight grid projection and adjusted Quad4 meshes for two finite-pattern cases."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from holed_rectilinear_mesh import build_global_projection_reference
from mesher.mesh2d.generators import generate_rectilinear_mesh_adjust


def cases():
    yield ("Offset patterns", 3., np.array([[0, 0], [8, 0], [8, 4], [0, 4]]), [],
           np.array([[[1, 2.1], [3, 2.1]], [[5, 1.9], [7, 1.9]]]))
    yield ("Patterns beside a hole", 6., np.array([[0, 0], [12, 0], [12, 8], [0, 8]]),
           [np.array([[4, 2], [8, 2], [8, 6], [4, 6]])],
           np.array([[[1, 4], [3, 4]], [[9, 3.75], [11, 3.75]]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.plot or not args.no_show:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for row, (name, target, outer, holes, patterns) in enumerate(cases()):
        result = generate_rectilinear_mesh_adjust(target, outer, holes=holes, pattern_lines=patterns)
        reference = build_global_projection_reference(target, outer, holes, patterns)
        for col, (strategy, mesh) in enumerate((("Straight projection", reference), ("Adjusted", result.mesh))):
            coords = mesh.nodes[mesh.elements, :2]
            edges = np.roll(coords, -1, axis=1) - coords
            lengths = np.hypot(edges[:, :, 0], edges[:, :, 1])
            aspect = np.max(lengths.max(axis=1) / lengths.min(axis=1))
            label = f"{mesh.element_count} quads, max aspect {aspect:.2f}"
            print(f"{name} · {strategy} · {label}")
            if args.plot or not args.no_show:
                ax = axes[row, col]
                ax.add_collection(LineCollection(coords[:, [0, 1, 2, 3, 0]], colors="#536977", linewidths=1))
                for hole in holes:
                    ax.fill(*hole.T, facecolor="#eaeef0", hatch="//", edgecolor="#56616a")
                ax.add_collection(LineCollection(patterns, colors="#0a5796", linewidths=3))
                ax.scatter(*patterns.reshape(-1, 2).T, color="#0a5796", s=16, zorder=3)
                ax.set_title(f"{strategy}\n{label}", fontsize=11)
                ax.set_aspect("equal")
                ax.autoscale()
                ax.axis("off")
        if holes:
            print("Hole boundary nodes:", [len(ids) for ids in result.hole_outlines])
    if args.plot or not args.no_show:
        fig.suptitle("Fixed pattern segments in blue", fontsize=13)
        if args.plot:
            fig.savefig(args.plot, dpi=160)
        if not args.no_show:
            plt.show()


if __name__ == "__main__":
    main()
