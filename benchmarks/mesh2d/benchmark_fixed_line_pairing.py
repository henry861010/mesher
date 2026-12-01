"""Compare fixed boundary pairing on synthetic full layers, including commit and validation.

Run each checkout serially on one machine. Fixture construction, copying and
quality measurements are outside the timer. Each case has one warmup. The
development, held-out and scaling groups use independent interface profiles.

    venv/bin/python benchmarks/mesh2d/benchmark_fixed_line_pairing.py --repo /tmp/baseline > /tmp/old.jsonl
    venv/bin/python benchmarks/mesh2d/benchmark_fixed_line_pairing.py --compare-to /tmp/old.jsonl --report-only > /tmp/new.jsonl

Use --transform mirror or --transform quarter-turn to repeat a suite with the
same geometric cases in different orientations. Use --case to run one profile
per process for independent peak resident memory. A paired run checks the
original 25% time and 15% Quad4 allowances. Use --report-only to measure an
expanded search budget and still emit all comparisons.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np


def stations(widths, length):
    values = np.r_[0., np.cumsum(widths, dtype=float)]
    return length * (values / values[-1])


def cases():
    n = 48
    uniform = np.arange(n + 1, dtype=float)
    yield "control", "aligned", uniform, uniform, 1.
    yield "control", "coarsening", uniform, uniform[::3], 1.
    yield "control", "refinement", uniform[::3], uniform, 1.
    shifted = uniform.copy()
    shifted[1:-1] += .45
    yield "development", "phase_narrow", uniform, shifted, .3

    # Separated bursts of local refinement; only one full side is affected.
    burst = np.ones(n)
    burst[7:13] = burst[25:31] = .3
    yield "development", "local_bursts", uniform, stations(burst, n), .8

    # These profiles are reserved for evaluation, including gradual grading,
    # different total segment counts, phase and refinement near a corner.
    u = (np.arange(51) + .5) / 51
    v = (np.arange(57) + .5) / 57
    yield ("held_out", "graded", stations(1. + .45 * np.cos(4 * np.pi * u), n),
           stations(1. + .7 * np.cos(4 * np.pi * v + .8), n), .6)
    a = np.ones(54)
    b = np.ones(52)
    a[31:40] = .4
    b[1:10] = .35
    yield "held_out", "near_seam", stations(a, n), stations(b, n), 1.1

    # Taken from an independent sweep of graded widths. These cases expose
    # improvements in bridge angles that can hurt angles inside the units.
    for seed in (416006, 416011):
        rng = np.random.default_rng(seed)
        count = int(rng.integers(19, 57))
        other = count + int(rng.choice([-8, -4, 0, 4, 8]))

        def graded(k):
            controls = rng.uniform(-.95, .95, 9)
            profile = np.interp(np.linspace(0., 1., k), np.linspace(0., 1., len(controls)), controls)
            return stations(np.exp(profile), count)

        src, dst = graded(count), graded(other)
        yield "quality_regression", f"graded_{seed}", src, dst, float(rng.choice([.3, .8, 1.4]))

    for count in (64, 128, 256):
        periods = count // 16
        a = np.tile([1.] * 8 + [.5] * 8, periods)
        b = np.roll(a, 6)
        yield "scaling", f"alternating_{count}", stations(a, count), stations(b, count), .8


def fixture(source_x, target_x, gap, transform):
    from mesher.mesh2d.editor import EditorMesh2D
    from mesher.mesh2d.generators import generate_rectilinear_mesh

    length = source_x[-1]
    if transform == "mirror":
        source_x, target_x = length - source_x[::-1], length - target_x[::-1]
    ys = np.arange(17, dtype=float)
    mesh = generate_rectilinear_mesh(length, source_x, ys)
    inner, = EditorMesh2D.outlines(mesh)

    # The bottom and both shorter sides serve as unchanged controls. Leave the
    # corner-arm nodes in place so their shared seam is determined by the API.
    top = np.column_stack((target_x, np.full(len(target_x), ys[-1] + gap)))
    bottom = np.column_stack((source_x[::-1], np.full(len(source_x), -gap)))
    left = np.column_stack((np.full(len(ys), -gap), ys))
    right = np.column_stack((np.full(len(ys), length + gap), ys[::-1]))
    corners = [(-gap, -gap), (-gap, ys[-1] + gap), (length + gap, ys[-1] + gap),
               (length + gap, -gap)]
    ring = np.vstack((corners[0], left, corners[1], top, corners[2], right, corners[3], bottom))
    target = np.arange(len(mesh.nodes), len(mesh.nodes) + len(ring))
    mesh.nodes = np.vstack((mesh.nodes, np.column_stack((ring, np.zeros(len(ring))))))
    if transform == "quarter-turn":
        mesh.nodes[:, :2] = mesh.nodes[:, [1, 0]] * [-1., 1.]
    return mesh, inner, target


def quality(mesh, diagnostics):
    """Measure direct edges from committed connectivity, including edges inside units."""
    angles, offsets = [], []
    worst_section = None
    for info in diagnostics["section_details"]:
        if info["kind"] != "LINE":
            continue
        src, dst = info["source_chains"][0], info["outer_ids"]
        quads = mesh.elements[info["element_start"]:info["element_end"]]
        ends = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2)
        ends = np.unique(np.sort(ends, axis=1), axis=0)
        first, last = ends.T
        forward = np.isin(first, src) & np.isin(last, dst)
        backward = np.isin(first, dst) & np.isin(last, src)
        pairs = np.vstack((ends[forward], ends[backward, ::-1]))
        if not len(pairs):
            continue
        t = int(np.argmax(np.ptp(mesh.nodes[dst, :2], axis=0)))
        order = np.argsort(mesh.nodes[pairs[:, 1], t])
        inner, outer = mesh.nodes[pairs[order], :2].transpose(1, 0, 2)
        drift = inner[:, t] - outer[:, t]
        angle = np.degrees(np.arctan2(np.abs(drift), np.abs(inner[:, 1 - t] - outer[:, 1 - t])))
        if worst_section is None or angle.max() > worst_section[0]:
            worst_section = (angle.max(), np.column_stack((outer[:, t], drift)).round(6).tolist())
        angles.extend(angle)
        offsets.extend(drift)
    return dict(
        edges=len(angles),
        peak_deg=float(max(angles)) if angles else None,
        p95_deg=float(np.percentile(angles, 95)) if angles else None,
        above45=int(np.count_nonzero(np.asarray(angles) > 45)),
        signed_offset_range=[float(min(offsets)), float(max(offsets))] if offsets else None,
        worst_side_offsets=worst_section[1] if worst_section else [],
        min_scaled_jacobian=diagnostics["quality"]["min_scaled_jacobian"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--compare-to", type=Path)
    parser.add_argument("--case", choices=[name for _, name, *_ in cases()])
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--transform", choices=("identity", "mirror", "quarter-turn"), default="identity")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    sys.path.insert(0, str(args.repo.resolve() / "src"))
    from mesher import Mesh2D
    from mesher.mesh2d.adapter import generate_layer_adaptive_mesh

    before = {}
    if args.compare_to:
        before = {row["case"]: row for row in map(json.loads, args.compare_to.read_text().splitlines())}
    overruns = []
    for group, name, inner_x, outer_x, gap in cases():
        if args.case and args.case != name:
            continue
        base, inner, outer = fixture(inner_x, outer_x, gap, args.transform)
        times = []
        for iteration in range(1 + args.repeats):
            mesh = Mesh2D(base.nodes.copy(), base.elements.copy())
            start = perf_counter()
            result = generate_layer_adaptive_mesh(mesh, inner, 1., outline_o=outer,
                                                  fixed_outer_boundary=True, repair_slots=False)
            elapsed = perf_counter() - start
            if iteration:
                times.append(elapsed)
            np.testing.assert_array_equal(mesh.nodes[:len(base.nodes)], base.nodes)
            np.testing.assert_array_equal(mesh.elements[:len(base.elements)], base.elements)
            assert set(result.outline) == set(outer)
        d = result.diagnostics
        row = dict(case=name, group=group, transform=args.transform, inner_segments=len(inner_x) - 1,
                   outer_segments=len(outer_x) - 1, gap=gap, seconds=times,
                   median_seconds=median(times), layer_quads=mesh.element_count - base.element_count,
                   unit_trials=d["line_unit_trial_count"],
                   pair_states=sum(s.get("fixed_pair_states", 0) for s in d["section_details"]),
                   **quality(mesh, d))
        # ru_maxrss is a process high-water mark, including imports and fixture.
        if sys.platform in ("darwin", "linux"):
            from resource import RUSAGE_SELF, getrusage
            row["process_peak_rss_bytes"] = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        if "line_bridges" in d:
            row["line_bridges"] = d["line_bridges"]
        if args.compare_to:
            old = before[name]
            if old.get("transform", "identity") != args.transform:
                parser.error("--compare-to requires the same transform")
            row.update(relative_time=row["median_seconds"] / old["median_seconds"],
                       relative_quads=row["layer_quads"] / old["layer_quads"])
            if not args.report_only and (row["relative_time"] > 1.25 or row["relative_quads"] > 1.15):
                overruns.append(name)
        print(json.dumps(row, allow_nan=False), flush=True)
    if overruns:
        raise SystemExit("Fixed layer budget exceeded in " + ", ".join(overruns))


if __name__ == "__main__":
    main()
