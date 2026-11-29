"""Measure AM-009. Run each invocation in a fresh Python process for independent peak RSS."""

import argparse
import json
import resource
import statistics
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import QuadLayerError, generate_full_adaptive_mesh
from mesher.mesh2d.adapter._contact import RegionGrowth
from mesher.mesh2d.adapter._full_geometry import ComplementDomain
from mesher.mesh2d.generators import generate_rectilinear_mesh
from mesher.tolerance import resolve_tolerance


def peak_mib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def layout(side, staggered, contact, *, chains=False):
    origins = []
    for row in range(side):
        for col in range(side):
            x, y = 16 * col, 16 * row
            if chains:
                x = 6 * col
            elif row == 0 and col < 2:
                if contact and col == 1:
                    x = 6
            elif staggered:
                x += (row + 1) / (side + 1)
                y += (col + 1) / (side + 1)
            origins.append((x, y))
    end = 16 * (side - 1) + 13
    outer = np.array([[-8, -8], [end, -8], [end, end], [-8, end]], dtype=float)
    return origins, outer


def measure(side, staggered, contact, layers, mode, *, chains=False):
    origins, outer = layout(side, staggered, contact, chains=chains)
    sizes = [2.0] * layers
    records = []
    advance = RegionGrowth.advance

    def observed(growth, size, **options):
        start = perf_counter()
        before = peak_mib()
        advance(growth, size, **options)
        records.append(dict(shape=growth.sizes.shape, seconds=perf_counter() - start,
                            peak_before_mib=before, peak_after_mib=peak_mib()))

    if mode == "full":
        unit = generate_rectilinear_mesh(2, [0, 4], [0, 4])
        nodes = np.vstack([unit.nodes + [x, y, 0] for x, y in origins])
        elements = np.vstack([unit.elements + i * unit.node_count for i in range(len(origins))])
        mesh = Mesh2D(nodes, elements)
    else:
        # Clockwise hole loops place the outward-growing seed front in the free domain.
        corners = np.array([[0, 0], [0, 4], [4, 4], [4, 0]])
        holes = [corners + origin for origin in origins]
        owners = tuple(range(len(holes)))
        domain = ComplementDomain(None, outer, owners, holes)

    arrangement = "chains" if chains else ("single_pair" if contact else "separated")
    result = dict(mode=mode, seeds=len(origins), staggered=staggered, contact=bool(contact or chains),
                  arrangement=arrangement,
                  layers=layers, overlay=records, baseline_mib=peak_mib())
    start = perf_counter()
    if mode == "full":
        try:
            with patch.object(RegionGrowth, "advance", observed):
                output = generate_full_adaptive_mesh(mesh, sizes, outer_outline=outer,
                                                     min_expand_ratio=.5, tolerance=.001)
            result["added"] = output.diagnostics["added_elements"]
            result["join_planning"] = output.diagnostics.get("join_planning")
            result["events"] = [{k: e[k] for k in ("kind", "layer_index", "boundary_indices", "added_elements")}
                                for e in output.diagnostics["contact_events"]]
        except QuadLayerError as error:
            result["error"] = dict(code=error.code, stage=error.context.get("stage"), message=str(error))
    else:
        growth = RegionGrowth(domain, holes, owners, np.empty((0, 2, 2)), 1.5, .5,
                              resolve_tolerance(.001))
        for size in sizes:
            observed(growth, size)
    result.update(seconds=perf_counter() - start, peak_mib=peak_mib())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", type=int, help="seeds per side of the square layout (at least 2)")
    parser.add_argument("--staggered", action="store_true")
    layout_args = parser.add_mutually_exclusive_group()
    layout_args.add_argument("--contact", action="store_true", help="move the second seed next to the first")
    layout_args.add_argument("--chains", action="store_true", help="arrange each row as a chain of contacts")
    parser.add_argument("--repeat", type=int, default=1, help="number of isolated processes to measure")
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--mode", choices=("full", "growth"), default="full")
    args = parser.parse_args()
    if args.layers < 1 or args.repeat < 1:
        parser.error("layers and repeat must be positive")
    if args.side < 2 or (args.mode == "growth" and not (args.contact or args.chains)):
        parser.error("use side >= 2 and specify --contact for the isolated growth benchmark")
    if args.repeat == 1:
        result = measure(args.side, args.staggered, args.contact, args.layers, args.mode, chains=args.chains)
    else:
        command = [sys.executable, __file__, str(args.side), "--layers", str(args.layers), "--mode", args.mode]
        for flag in ("staggered", "contact", "chains"):
            if getattr(args, flag):
                command.append("--" + flag)
        runs = [json.loads(subprocess.check_output(command)) for _ in range(args.repeat)]
        result = dict(runs=args.repeat, seeds=runs[0]["seeds"], arrangement=runs[0]["arrangement"],
                      seconds_median=statistics.median(r["seconds"] for r in runs),
                      peak_mib=max(r["peak_mib"] for r in runs),
                      join_planning=runs[0].get("join_planning"),
                      errors=[r["error"] for r in runs if "error" in r])
        if any(r.get("join_planning") != result["join_planning"] for r in runs):
            result["join_planning_per_run"] = [r.get("join_planning") for r in runs]
    print(json.dumps(result))
