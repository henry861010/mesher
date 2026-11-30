"""Corner-specific unit assembly on fixed source and shared seam chains."""
from __future__ import annotations

import heapq

import numpy as np

from .._limits import ElementLimitExceeded, bounded_outer_counts, outer_segment_counts
from .units import SectionPatch, UnitPlan, assemble_section, quality_score
from .patch import _four_sided_units


def _join(*chains: np.ndarray) -> np.ndarray:
    return np.vstack([chains[0], *(chain[1:] for chain in chains[1:])])


def _outer_candidates(outer, source_segments, left_count, right_count, h, tol,
                      max_added_elements=None, limit_errors=None, *,
                      fixed_outer_boundary=False):
    """Two nearest parity-compatible perimeter counts, retaining every anchor."""
    lengths = np.linalg.norm(np.diff(outer[:, :2], axis=0), axis=1)
    if np.any(lengths <= tol):
        raise ValueError("corner outer boundary contains a zero-length interval")
    minimum = len(lengths)
    counts = outer_segment_counts(source_segments, left_count, right_count,
                                  float(lengths.sum()), h, minimum,
                                  fixed_outer_boundary=fixed_outer_boundary)
    counts, rejected = bounded_outer_counts(
        counts, source_segments, left_count, right_count, max_added_elements)
    if rejected is not None:
        if limit_errors is None:
            raise rejected
        limit_errors.append(rejected)
    if not len(lengths):
        if counts:
            yield outer.copy(), 0.0
        return
    if fixed_outer_boundary:
        if counts:
            yield outer.copy(), float(np.mean((lengths / h - 1) ** 2))
        return
    candidates = []
    for total in counts:
        parts = np.ones(len(lengths), dtype=int)

        def cost(index, count):
            return count * (lengths[index] / (count * h) - 1.0) ** 2

        # Only split an arm when its new segments can remain distinct.
        # An unusable higher-count candidate must not discard a coarser corner.
        heap = [(cost(i, 2) - cost(i, 1), i) for i in range(len(lengths))
                if lengths[i] / 2 > tol]
        heapq.heapify(heap)
        for _ in range(total - minimum):
            if not heap:
                break
            _, i = heapq.heappop(heap)
            parts[i] += 1
            n = int(parts[i])
            if lengths[i] / (n + 1) > tol:
                heapq.heappush(heap, (cost(i, n + 1) - cost(i, n), i))
        if sum(parts) != total:
            continue
        points = [outer[0]]
        for a, b, count in zip(outer, outer[1:], parts):
            points.extend(
                np.r_[a[:2] + (b[:2] - a[:2]) * (i / count), 0.0]
                for i in range(1, count)
            )
            points.append(b)
        error = sum(cost(i, int(count)) for i, count in enumerate(parts)) / total
        candidates.append((error, total, np.asarray(points)))
    for error, _, points in sorted(candidates, key=lambda item: item[:2]):
        yield points, float(error)


def _outer_sides(source, outer, left, right, split):
    if len(source) != 1:
        raise ValueError("an OUTER corner must have one source corner node")
    return (right, outer[split:][::-1], outer[:split + 1][::-1], left[::-1])


def _inner_sides(source_chains, outer, left, right, split, kind):
    incoming, outgoing = source_chains
    left_arm, right_arm = outer[:split + 1], outer[split:]
    expected = {"INNER": (False, False), "INNER_LEFT": (True, False),
                "INNER_RIGHT": (False, True), "INNER_BOTH": (True, True)}[kind]
    if (len(left_arm) > 1, len(right_arm) > 1) != expected:
        raise ValueError("corner outer arms disagree with its section kind")
    # Each patterned arm is retained on the corresponding unit boundary.
    # Together with its seam it forms a possibly bent logical side.
    return (incoming, outgoing, _join(right, right_arm[::-1]),
            _join(left_arm[::-1], left[::-1]))


def _slot_unit(source, sampled, left, right, tol, limit, validate_unit):
    """Quadrangulate only the two reserved inner corners and their common floor."""
    from ..._constrained_faces import quadrangulate_face
    chains = (source, right, sampled[::-1], left[::-1])
    boundary = np.vstack([chain[:-1, :2] for chain in chains])
    points = list(boundary)
    lookup = {tuple(point): i for i, point in enumerate(points)}

    def node(point):
        key = tuple(point)
        if key not in lookup:
            lookup[key] = len(points)
            points.append(point)
        return lookup[key]

    ids = list(range(len(points)))
    cells = np.asarray(quadrangulate_face(ids, points, node, tol, limit, {}), dtype=np.int64)
    nodes = np.column_stack((points, np.zeros(len(points))))
    offsets = np.cumsum([0, *(len(chain) - 1 for chain in chains)])
    sides = tuple(np.arange(a, b + 1) % len(boundary) for a, b in zip(offsets, offsets[1:]))
    if validate_unit:
        validate_unit(nodes, cells)
    return UnitPlan(nodes, cells, sides, "slot_face", quality_score(nodes, cells))


def plan_corner(kind: str, source_chains: tuple[np.ndarray, ...], outer: np.ndarray,
                left: np.ndarray, right: np.ndarray, corner_front: np.ndarray,
                h: float, tol: float, *,
                max_added_elements: int | None = None,
                fixed_outer_boundary: bool = False, validate_unit=None) -> list[SectionPatch]:
    """Produce feasible concrete patches for one fixed seam-state pair."""
    if kind not in {"OUTER", "INNER", "INNER_LEFT", "INNER_RIGHT", "INNER_BOTH", "U_SLOT"}:
        raise ValueError("unknown corner section kind")
    source = _join(*source_chains)
    count = len(source) - 1
    results = []
    limit_errors = []
    for sampled, error in _outer_candidates(outer, count, len(left), len(right), h, tol,
                                            max_added_elements, limit_errors,
                                            fixed_outer_boundary=fixed_outer_boundary):
        if kind != "U_SLOT":
            matches = np.flatnonzero(np.linalg.norm(sampled[:, :2] - corner_front[:2], axis=1) <= tol)
            if not len(matches):
                raise ValueError("corner front point must remain a mandatory anchor")
            if len(matches) > 1:
                continue
            split = int(matches[0])
        try:
            if kind == "U_SLOT":
                units = [_slot_unit(source, sampled, left, right, tol, max_added_elements, validate_unit)]
            else:
                sides = (_outer_sides(source, sampled, left, right, split) if kind == "OUTER"
                         else _inner_sides(source_chains, sampled, left, right, split, kind))
                units = _four_sided_units(sides, tol, max_added_elements, validate_unit=validate_unit)
            results.append(assemble_section(units, source, sampled, left, right, error, tol))
        except ElementLimitExceeded as error:
            limit_errors.append(error)
        except ValueError:
            continue
    if not results and limit_errors:
        raise limit_errors[0]
    return results
