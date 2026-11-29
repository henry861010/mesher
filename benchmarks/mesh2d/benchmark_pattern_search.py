"""Measure adapter pattern queries and whole-mesh growth in fresh worker processes.

From the repository root, using the interpreter with process-flow extras::

    PYTHONPATH=src venv/bin/python benchmarks/mesh2d/benchmark_pattern_search.py query
    PYTHONPATH=src venv/bin/python benchmarks/mesh2d/benchmark_pattern_search.py stress
    PYTHONPATH=src venv/bin/python benchmarks/mesh2d/benchmark_pattern_search.py die
    PYTHONPATH=src venv/bin/python benchmarks/mesh2d/benchmark_pattern_search.py mm2

One warmup and five serial runs per size. Timings include optional work counters.
Stage timings are inclusive; RSS is the cumulative process high-water mark.
"""
import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from mesher import Mesh2D
from mesher.mesh2d.adapter import _contact, _full, generate_full_adaptive_mesh
from mesher.mesh2d.adapter.layer import _mesher
from mesher.mesh2d.adapter.layer._planning import front, sections
from mesher.mesh2d.adapter.layer._pattern_index import PatternFrame, PatternIndex, measure_pattern_work
from mesher.mesh2d.editor import EditorMesh2D
from mesher.mesh2d.generators import generate_rectilinear_mesh


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def mm2_inputs():
    # Capture the example's actual seed and physical constraints; match any
    # future changes to that fixture without duplicating its pattern builder.
    import mm2_optimize_v2 as example
    with patch.object(example, "generate_full_adaptive_mesh") as build, redirect_stdout(io.StringIO()):
        example.build_package_mesh()
        args, options = build.call_args
    mesh = args[0]
    loops = [mesh.nodes[loop, :2] for loop in EditorMesh2D.outlines(mesh)]
    return np.asarray(options["pattern_lines"]), loops


def side_queries(index, loops, kind):
    """Measure candidates for the original seeds, independently of tiled work."""
    tol, reach = .001, 50.
    # Warm the endpoint / per-axis trees before measuring individual lookups.
    start = perf_counter()
    if kind == "endpoint":
        index.query(index.lower-1., index.lower-1., endpoints=True)
    else:
        for end in ([1., 0.], [0., 1.]):
            index.parallel([0., 0.], end, 1, 0., tol)
    build_seconds = perf_counter() - start
    times, checksum, tested, accepted = [], hashlib.sha256(), 0, 0
    with measure_pattern_work() as work:
        for loop in loops:
            for side in _contact._sides(_contact.logical_loop(loop), 0):
                a, b = np.array(side.start), np.array(side.end)
                start = perf_counter()
                if kind == "endpoint":
                    ids = index.query(np.minimum(a, b), np.maximum(a, b), tol, endpoints=True)
                else:
                    ids = index.parallel(a, b, side.normal, reach, tol)
                times.append((perf_counter()-start)*1e6)
                checksum.update(np.asarray([len(ids)], dtype="<i8").tobytes())
                checksum.update(ids.astype("<i8", copy=False).tobytes())
                tested += len(ids)
                if kind == "endpoint":
                    tips = index.lines.reshape(-1, 2)[ids]
                    accepted += sum(sections.on_segment(p, a, b, tol) for p in tips)
                else:
                    normal = 1 - side.axis
                    offset = side.normal * (index.lines[ids, 0, normal] - a[normal])
                    accepted += np.count_nonzero((offset > tol) & (offset <= reach))
    return dict(build_seconds=build_seconds, queries=len(times), tests=tested, hits=int(accepted),
                ids_sha256=checksum.hexdigest(), median_us=median(times), p95_us=np.percentile(times, 95),
                work=dict(work))


def queries(case, side):
    base, loops = mm2_inputs()
    copies = side ** 2
    offsets = np.array([(i * 80000., j * 110000.) for i in range(side) for j in range(side)])
    lines = (base + offsets[:, None, None, :]).reshape(-1, 2, 2)
    boxes = np.array([[p.min(axis=0) - 50, p.max(axis=0) + 50] for p in loops])
    if case == "stress":
        # Grow the true local hit count; all lines cross the first window.
        lo, hi = boxes[0]
        ys = np.linspace(lo[1], hi[1], copies * 16)
        crossings = np.stack([np.column_stack((np.full(len(ys), x), ys))
                              for x in (-50000., 50000.)], axis=1)
        lines = np.vstack((lines, crossings))
    reference = [np.flatnonzero(np.all((base.max(axis=1) >= lo-.001) &
                                       (base.min(axis=1) <= hi+.001), axis=1)) for lo, hi in boxes]
    with measure_pattern_work() as work:
        start = perf_counter()
        index = PatternIndex(lines)
        # Build outside query timing, including the lazy spatial tree.
        index.query(index.lower - 1., index.lower - 1.)
        build_seconds = perf_counter() - start
        times, hits = [], []
        for tile, offset in enumerate(offsets):
            for query_id, (lo, hi) in enumerate(boxes + offset):
                start = perf_counter()
                ids = index.query(lo, hi, .001)
                times.append((perf_counter()-start)*1e6)
                hits.append(len(ids))
                if case == "query":
                    np.testing.assert_array_equal(ids, reference[query_id] + tile * len(base))
                elif tile == 0 and query_id == 0:
                    assert len(ids) == len(reference[0]) + copies * 16
    with measure_pattern_work() as predicates:
        frame = PatternFrame(index, np.zeros(2), 1., .001)
        for loop in loops:
            closed = np.vstack((loop, loop[:1]))
            sections._pattern_ids(closed, frame, .001)
    side_work = {kind: side_queries(index, loops, kind) for kind in ("endpoint", "parallel")}
    return dict(local_predicates=dict(predicates), side_work=side_work,
                patterns=len(lines), queries=len(times), mean_hits=np.mean(hits), max_hits=max(hits),
                query_median_us=median(times), query_p95_us=np.percentile(times, 95),
                build_seconds=build_seconds, peak_mib=rss(), work=dict(work))


def die_inputs(side, staggered):
    unit = generate_rectilinear_mesh(1, [0, 4], [0, 4])
    nodes, elements, lines = [], [], []
    end = 16*(side-1) + 12
    for row in range(side):
        for col in range(side):
            x, y = 16*col, 16*row
            if staggered:
                x += row / (side + 1)
            elements.append(unit.elements + len(nodes)*unit.node_count)
            nodes.append(unit.nodes + [x, y, 0])
            lines.append([[x-2, y+6], [x+6, y+6]])
        lines.append([[-8, 16*row+2], [end, 16*row+2]])
    return (Mesh2D(np.vstack(nodes), np.vstack(elements)), [2, 4],
            dict(pattern_lines=lines, outer_outline=[[-8,-8], [end,-8], [end,end], [-8,end]],
                 min_expand_ratio=.004))


def mesh_run(case, side, *, phase_memory=False):
    times, peaks, allocations = Counter(), {}, {}
    with ExitStack() as stack, measure_pattern_work() as work:
        def observe(owner, name, phase):
            original = getattr(owner, name)

            def timed(*args, **kwargs):
                trace = phase_memory and phase in {"fillet_gap", "contact_overlay"}
                if trace:
                    import tracemalloc
                    tracemalloc.start()
                start = perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    times[phase] += perf_counter() - start
                    peaks[phase] = rss()
                    if trace:
                        _, peak = tracemalloc.get_traced_memory()
                        tracemalloc.stop()
                        allocations[phase] = max(allocations.get(phase, 0), peak)
                    if phase == "contact_overlay" and args[0].sizes is not None:
                        nx, ny = args[0].sizes.shape
                        if nx * ny > allocations.get("overlay_cells", 0):
                            allocations.update(overlay_nx=nx, overlay_ny=ny, overlay_cells=nx*ny)
            stack.enter_context(patch.object(owner, name, timed))

        observe(_full, "plan_layer_sources", "sources")
        observe(_mesher, "_validate_old_patterns", "old_pattern_validation")
        observe(_mesher, "partition_sections", "section")
        for owner in (_mesher, front, _contact):
            observe(owner, "_expansion_distances", "expansion")
        observe(_full, "_build_prepared_layer", "layer")
        observe(_full.LocalLayers, "layer", "contact")
        observe(_contact.RegionGrowth, "advance", "contact_overlay")
        observe(_full, "_validate_complete", "final_validation")
        observe(_full, "_check_edge_geometry", "final_edge_geometry")
        if case == "mm2":
            import mm2_optimize_v2 as example
            observe(example, "_minimum_fillet_gap", "fillet_gap")
            start = perf_counter()
            mesh = example.build_package_mesh()
        else:
            seed, sizes, options = die_inputs(side, case == "staggered")
            start = perf_counter()
            mesh = generate_full_adaptive_mesh(seed, sizes, **options).mesh
        seconds = perf_counter() - start
    ratios = EditorMesh2D.jacobian_ratios(mesh, sampling="gauss")
    return dict(seconds=seconds, phase_seconds=dict(times), phase_peak_mib=peaks,
                allocations=allocations, peak_mib=rss(),
                nodes=mesh.node_count, elements=mesh.element_count, below_threshold=int((ratios < .4).sum()),
                min_jacobian=ratios.min(), work=dict(work),
                nodes_sha256=hashlib.sha256(mesh.nodes.tobytes()).hexdigest(),
                elements_sha256=hashlib.sha256(mesh.elements.tobytes()).hexdigest())


def aggregate(values):
    first = values[0]
    if isinstance(first, dict):
        return {key: aggregate([v[key] for v in values]) for key in first}
    if isinstance(first, str):
        assert len(set(values)) == 1
        return first
    return median(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("query", "stress", "die", "staggered", "mm2"))
    parser.add_argument("--side", type=int)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--phase-memory", action="store_true",
                        help="also trace peak bytes allocated inside fillet and contact overlay phases")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1 or (args.side is not None and args.side < 1):
        parser.error("side and runs must be positive")
    if args.worker:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
        result = (queries(args.case, args.side) if args.case in ("query", "stress")
                  else mesh_run(args.case, args.side, phase_memory=args.phase_memory))
        print(json.dumps(result))
        return
    sides = (1, 4, 10, 20) if args.case in ("query", "stress") else (1, 2, 4)
    if args.case == "mm2":
        sides = (1,)
    original_work = None
    for side in [args.side] if args.side else sides:
        command = [sys.executable, __file__, args.case, "--worker", "--side", str(side)]
        if args.phase_memory:
            command.append("--phase-memory")
        results = []
        for _ in range(args.runs + 1):
            log = subprocess.check_output(command, text=True)
            results.append(json.loads(log.splitlines()[-1]))
        summary = aggregate(results[1:])
        if args.case == "query":
            observed = tuple(summary["local_predicates"][key]
                             for key in ("segment_hits", "section_edge_tests"))
            observed += tuple((rows["ids_sha256"], rows["tests"], rows["hits"])
                              for rows in summary["side_work"].values())
            if original_work is None:
                original_work = observed
            assert original_work == observed, (original_work, observed)
        if args.case == "mm2":
            assert (summary["nodes"], summary["elements"], summary["below_threshold"]) == (66533, 66143, 8)
            assert summary["nodes_sha256"] == "ad1e2fb664e2c006ed6549306872f2d1b79a41968cc49e9c96729bc6943f0b56"
            assert summary["elements_sha256"] == "8732d23056999a94030f8668a4010ea22b79980927defbed4d2c08c1adc7fd53"
        print(json.dumps(dict(case=args.case, side=side, runs=args.runs, **summary)), flush=True)


if __name__ == "__main__":
    main()
