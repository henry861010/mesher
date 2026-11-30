"""Measure the public adjusted generator in fresh processes, including validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from mesher.mesh2d.generators import generate_rectilinear_mesh_adjust


def rectangle(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def fixture(case, count):
    if case == "dense":
        k = count // 2
        side = k + 1
        lines = [[(0, i), (side, i)] for i in range(1, k+1)]
        lines += [[(i, 0), (i, side)] for i in range(1, k+1)]
        return rectangle(0, 0, side, side), [], lines, side, 100_000
    if case == "sparse":
        rows = count // 50
        top = 2*rows + 2
        lines = [[(4*i+1+.004*j, 2*j+2+.004*i), (4*i+3+.004*j, 2*j+2+.004*i)]
                 for j in range(rows) for i in range(50)]
        return rectangle(0, 0, 200, top), [], lines, 3, 100_000

    if count not in (400, 800):
        raise ValueError("mixed fixture requires 400 or 800 holes")
    columns = count // 20
    offsets = (1., 2., 8.5, 9.5, 10.5, 11.5) if count == 400 else (1., 8.5, 10.5)
    holes, lines = [], []
    for j in range(20):
        for i in range(columns):
            x, y = 12*i, 12*j
            shift = .1 * (i % 2)
            holes.append(rectangle(x+3, y+3+shift, x+7, y+7+shift))
            for v in offsets:
                lines.extend(([(x+1, y+v), (x+11, y+v)], [(x+v, y+1), (x+v, y+11)]))
            if (i+j) % (count // 200) == 0:
                lines.append([(x+8, y+7.05), (x+10, y+7.05)])
    assert len(lines) == 5000
    return rectangle(0, 0, 12*columns, 240), holes, lines, 4, 1_000_000


def sample(case, count, *, remaining_alignment=False):
    outer, holes, lines, target, budget = fixture(case, count)
    start = perf_counter()
    try:
        result = generate_rectilinear_mesh_adjust(target, outer, holes=holes, pattern_lines=lines,
                                                  max_elements=budget)
    except ValueError as exc:
        if case != "dense" or "stage=mandatory_crossings" not in str(exc):
            raise
        data = {"rejection": str(exc)}
        d = getattr(exc, "diagnostics", {})
    else:
        if case == "dense":
            raise AssertionError("dense input should exceed the element budget")
        if remaining_alignment:
            from mesher.mesh2d.adapter._remaining_grid import align_remaining_grid
            from mesher.tolerance import resolve_tolerance

            result = align_remaining_grid(result, [outer, *holes], lines, target, resolve_tolerance().absolute)
        d = result.diagnostics
        data = {key: d[key] for key in ("candidate_comparisons", "shared_grid_lines",
                                        "competing_layouts", "node_count", "element_count", "quality")}
    for key in ("boundary_candidate_comparisons", "boundary_intersection_checks",
                "boundary_projection_trials", "boundary_layout_evaluations",
                "layout_evaluations", "boundary_joins"):
        if key in d:
            data[key] = d[key]
    data["seconds"] = perf_counter() - start
    data["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024)
    if case != "dense":
        mesh = result.mesh
        digest = hashlib.sha256(mesh.nodes.tobytes())
        digest.update(mesh.elements.tobytes())
        data["mesh_sha256"] = digest.hexdigest()
        if len(result.hole_outlines) != len(holes):
            raise AssertionError("wrong number of hole outlines")
        for ring, corners in zip([result.outer_outline, *result.hole_outlines], [outer, *holes]):
            if len(ring) % 2 or not set(corners).issubset(map(tuple, mesh.nodes[ring, :2])):
                raise AssertionError("boundary has an odd node count or lost a prescribed corner")
        count_high_aspect = 0
        for start_cell in range(0, mesh.element_count, 16384):
            xy = mesh.nodes[mesh.elements[start_cell:start_cell+16384], :2]
            edge = np.roll(xy, -1, axis=1) - xy
            lengths = np.hypot(edge[:, :, 0], edge[:, :, 1])
            count_high_aspect += int(np.count_nonzero(lengths.max(axis=1) / lengths.min(axis=1) >= 10.))
        data["aspect_ratio_ge_10"] = count_high_aspect
    return data


def summarize(case, count, repeats, source=None, *, remaining_alignment=False):
    cmd = [sys.executable, __file__, "--case", case, "--worker", str(count)]
    if remaining_alignment:
        cmd.append("--remaining-alignment")
    env = os.environ.copy()
    if source:
        env["PYTHONPATH"] = os.pathsep.join((str(source.resolve()), env.get("PYTHONPATH", "")))
    runs = [json.loads(subprocess.check_output(cmd, text=True, env=env, timeout=180))
            for _ in range(repeats)]
    if len({run.get("mesh_sha256") for run in runs}) != 1:
        raise AssertionError("non-deterministic output across fresh processes")
    return dict(runs=runs, median_seconds=median(r["seconds"] for r in runs),
                maximum_peak_rss_mib=max(r["peak_rss_mib"] for r in runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("sparse", "dense", "mixed", "all"), default="all")
    parser.add_argument("--baseline-src", type=Path,
                        help="also run against a baseline source directory containing mesher/")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--remaining-alignment", action="store_true",
                        help="compare the same grid before and after final adaptive-interface alignment")
    parser.add_argument("--dense", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        # Accept the original worker form, which used an optional --dense flag.
        case = ("dense" if args.dense else "sparse") if args.case == "all" else args.case
        print(json.dumps(sample(case, args.worker, remaining_alignment=args.remaining_alignment)))
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.baseline_src and not (args.baseline_src / "mesher" / "mesh2d" / "generators"
                                  / "rectilinear_adjust.py").is_file():
        parser.error("--baseline-src must contain the baseline adjusted generator")
    report = dict(platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                  numpy=np.__version__, samples=[])
    for case, counts in (("sparse", (500, 1000, 2500, 5000)), ("dense", (5000,)),
                         ("mixed", (400, 800))):
        if args.case not in ("all", case):
            continue
        for count in counts:
            entry = dict(case=case, patterns=5000 if case == "mixed" else count,
                         holes=count if case == "mixed" else 0,
                         max_elements=1_000_000 if case == "mixed" else 100_000)
            if args.baseline_src:
                entry["baseline"] = summarize(case, count, args.repeats, args.baseline_src)
            if args.remaining_alignment:
                entry["before_alignment"] = summarize(case, count, args.repeats)
            entry.update(summarize(case, count, args.repeats, remaining_alignment=args.remaining_alignment))
            report["samples"].append(entry)
    representation = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(representation)
    else:
        print(representation, end="")


if __name__ == "__main__":
    main()
