"""Local alternatives for competing reservations on a step or open slot."""
from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np

from .mapping import target_node_id, valid_interface


def _adjacent_pitch(chain, index):
    """Shortest frozen interval incident to the proposed source station."""
    neighbours = chain[max(0, index - 1):index + 2]
    return float(np.linalg.norm(np.diff(neighbours, axis=0), axis=1).min())


def _floor_choices(data, edge, first, last, left_target, right_target, chords, *, extended):
    """Ordered pairs of existing floor stations, nearest to the original contacts first."""
    points = data["chains"][edge]
    forced = {c.index: c.points[-1] for c in chords if c.edge == edge}

    def stations(index, step, lower, upper):
        if index in forced:
            return [index]
        if not extended:
            return [i for i in (index, index + step, index - step) if lower <= i <= upper]
        along = data["directions"][edge]
        projected = points @ along
        return sorted(range(lower, upper + 1),
                      key=lambda i: (abs(projected[i] - projected[index]), -(i - index) * step))

    # Passing the first hard chord simply snaps the corner back onto it.
    # Keep at least one frozen segment on each arm of either INNER section.
    left = stations(first, -1, 1, min(forced, default=len(points) - 2))
    right = stations(last, 1, max(forced, default=1), len(points) - 2)
    if not extended:
        pairs = product(left, right)
    else:
        # Sweep rank shells so the first feasible pair can involve alternate
        # contacts on BOTH corners. Stream each shell instead of storing pairs.
        def shells():
            for k in range(max(len(left), len(right))):
                if k < len(left):
                    for j in range(min(k + 1, len(right))):
                        yield left[k], right[j]
                if k < len(right):
                    for i in range(min(k, len(left))):
                        yield left[i], right[k]
        pairs = shells()

    hard = [c.points[[0, -1]] for c in chords]
    visible = {}

    def admissible(index, target, side):
        key = (index, side)
        if key not in visible:
            visible[key] = valid_interface(points[index], target, data, hard)
        return visible[key]

    for i, j in pairs:
        if i > j:
            continue
        a, b = forced.get(i, left_target), forced.get(j, right_target)
        same_target = np.linalg.norm(a - b) <= data["tol"]
        if (i == j) != same_target:
            continue
        if extended and not (admissible(i, a, 0) and admissible(j, b, 1)):
            continue
        yield {(edge, False): i, (edge, True): j}


@dataclass
class _Choice:
    stations: dict
    shared: frozenset = frozenset()
    joint: frozenset = frozenset()


def _combinations(factories):
    """Depth-first product. Later domains can contain quadratically many *pairs*."""
    selected, stack = [], [iter(factories[0]())]
    while stack:
        for choice in stack[-1]:
            if len(stack) == len(factories):
                yield [*selected, choice]
            else:
                selected.append(choice)
                stack.append(iter(factories[len(stack)]()))
                break
        else:
            stack.pop()
            if selected:
                selected.pop()


def _trials(groups, data):
    """Score nearby edits, widening to other legal contacts only to recover feasibility."""
    if not groups:
        return
    default = _Choice({})
    primary = [options[0] if options else default for options, _, _ in groups]
    near = set()

    def merge(choices, *, remember=False):
        stations, shared, joint = {}, set(), set()
        for choice in choices:
            stations.update(choice.stations)
            shared.update(choice.shared)
            joint.update(choice.joint)
        key = tuple(sorted(stations.items())), frozenset(shared), frozenset(joint)
        if any(key) and key not in near:
            if remember:
                near.add(key)
            yield stations, key[1], key[2]

    for i, (options, _, _) in enumerate(groups):
        for choice in options:
            yield from merge([choice], remember=True)
            if len(groups) > 1:
                yield from merge([*primary[:i], choice, *primary[i + 1:]], remember=True)

    if data.get("_short_edge_trial_succeeded"):
        return

    def options_for(nearest, all_stations, fallback, *, extended, joint):
        if joint:
            yield from fallback
        yield default
        yield from all_stations() if extended and all_stations is not None else nearest

    # Joint edits can require two non-default choices to coexist. Fast-path
    # successful nearby plans; only a failed geometry or construction reaches
    # the full product. Use nearby combinations before distant contacts.
    for extended, joint in [(False, False), (True, False), (False, True), (True, True)]:
        if not extended and not joint and len(groups) == 1:
            continue
        if extended and all(all_stations is None for _, all_stations, _ in groups):
            continue
        if joint and not any(fallback for _, _, fallback in groups):
            continue
        domains = [partial(options_for, local, all_stations, fallback, extended=extended, joint=joint)
                   for local, all_stations, fallback in groups]
        for choices in _combinations(domains):
            if data.get("_short_edge_trial_succeeded"):
                return
            if joint and not any(c.joint for c in choices):
                continue
            yield from merge(choices)


def _slot_options(stations, arms, shares, default, *, extended):
    for option in stations(extended=extended):
        if shares or option != default:
            yield _Choice(arms | option, shares)


def coupled_reservations(data, corners, seams, chords):
    """Find narrow residual intervals using the actual source and target sampling."""
    empty = frozenset()
    outer_count = sum(c.kind == "OUTER" for c in corners)
    if not 0 < outer_count < len(corners):
        return empty, empty, ()
    count, tol = len(corners), data["tol"]
    required = {tuple(p) for p in data["_section_anchors"]}
    affected, narrow, floors = set(), set(), set()
    arm_choices = {}

    for edge, first in enumerate(corners):
        last = corners[(edge + 1) % count]
        on_floor = first.kind != "OUTER" and last.kind != "OUTER"
        if first.kind == last.kind == "OUTER" or (first.right == last.left and not on_floor):
            continue
        chain = data["chains"][edge]
        i, j = first.outgoing_index, last.incoming_index
        before, after = seams.items[first.right], seams.items[last.left]
        residual = float((after.points[-1] - before.points[-1]) @ data["directions"][edge])
        pitch = min(_adjacent_pitch(chain, i), _adjacent_pitch(chain, j))
        if first.right == last.left:
            # A mandatory chord can own both reservations on the floor.
            # A narrow open slot still has a coupled fallback if those
            # two individually valid corner polygons cannot build cells.
            direction = data["directions"][edge]
            opening = (data["front"][(edge + 1) % count] - data["front"][edge]) @ direction
            if not before.pattern_ids or opening >= pitch - tol:
                continue
        if i < j and residual >= pitch - tol:
            continue
        # A positive opening between two actual U corners may still need a
        # coupled floor partition. An already prescribed short LINE on an
        # otherwise ordered upright must retain both of its front nodes.
        if i < j and not on_floor:
            # A projected endpoint absent from a fixed target is still optional.
            # This occurs when the preceding free plan selected a shared seam.
            if all(seam.pattern_ids or tuple(seam.points[-1]) in required
                   or (data.get("fixed_outer_boundary") and target_node_id(seam.points[-1], data) is not None)
                   for seam in (before, after)):
                continue
        narrow.add(edge)
        if on_floor or before.pattern_ids or after.pattern_ids:
            continue
        inner_at_end = first.kind == "OUTER"
        station = 0 if inner_at_end else len(chain) - 1
        arm_choices[edge] = ((edge, inner_at_end), station)
        # Include the LINE adjoining the INNER and the convex lip's row.
        affected.update(((edge - 1) % count, edge, (edge + 1) % count))

    groups = []
    for edge, first in enumerate(corners):
        successor = (edge + 1) % count
        last = corners[successor]
        sides = {(edge - 1) % count, edge, successor}
        if (first.kind == "OUTER" or last.kind == "OUTER" or not sides & narrow
                or corners[(edge - 1) % count].kind != "OUTER"
                or corners[(edge + 2) % count].kind != "OUTER"):
            continue
        # Both opposing walls still terminate at distinct, ordered target
        # corners. Closed or inverted slots belong to the repair/contact path.
        opening = (data["front"][successor] - data["front"][edge]) @ data["directions"][edge]
        if opening <= tol:
            continue
        floors.add(edge)
        affected.update(sides)
        shares = frozenset(sides.intersection(arm_choices))
        arms = dict(arm_choices.pop(i) for i in shares)
        default = {(edge, False): first.outgoing_index, (edge, True): last.incoming_index}
        stations = partial(_floor_choices, data, edge, first.outgoing_index, last.incoming_index,
                           seams.items[first.right].points[-1], seams.items[last.left].points[-1], chords)
        options = partial(_slot_options, stations, arms, shares, default)
        ordinary = list(options(extended=False))
        fallback = [_Choice(arms, shares, frozenset((edge,)))]
        if shares:
            fallback.append(_Choice({}, joint=frozenset((edge,))))
        groups.append((sides, ordinary, partial(options, extended=True), fallback))

    for edge, (key, station) in arm_choices.items():
        groups.append(({edge}, [_Choice({key: station}, frozenset((edge,)))], None, []))

    def priority(group):
        # The near-element-size range orders trials; a real reservation
        # conflict outside it still gets the same geometric alternatives.
        return not any(.5 <= np.linalg.norm(data["chains"][i][-1] - data["chains"][i][0]) / data["h"] <= 1.2
                       for i in group[0])

    groups.sort(key=priority)
    return frozenset(affected), frozenset(floors), _trials([group[1:] for group in groups], data)
