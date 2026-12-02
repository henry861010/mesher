"""Schedule independent layers, gap repairs and clipped free fronts on the working mesh."""
from __future__ import annotations

from collections import ChainMap, defaultdict
from dataclasses import dataclass
from itertools import chain

import numpy as np

from ...tolerance import GeometryToleranceError, canonicalize_points
from ..editor import EditorMesh2D
from ..generators._canonical import canonical_geometry
from ._constrained import build_constrained_region
from ._contact import FrontChain, RegionGrowth
from ._contact_bridge import build_contact_patch
from ._contact_quality import relax_interior
from ._remaining_grid import align_remaining_grid
from ._free_faces import (Loop, Face, anchored_loop, attach, faces_from_outlines, free_faces, grid_faces, group_loops,
                          key, pairs, subtract_footprints)
from ._full_contact import _patch_patterns, measure_runs
from ._full_geometry import (ComplementDomain, _interface_ids, full_expand_size,
                             section_contact_indices, section_outline_points)
from ._full_sources import _repair_reservations, _stage_sources
from ._growth_space import GrowthSpace
from ._join_band import BandProjection
from ._join_boundary import JoinBoundary
from ._join_shapes import layout_order
from ._join_continuation import cap_row_guides, is_joined_loop, project_face, validate_join_continuation
from ._lookahead import (forecast_fronts, front_sides,
                         sample_with_reservations, validate_reserved_samples)
from ._merge_patch import build_join
from ._join_search import ContactSearch, growth_sides
from ._oblique_visibility import physical_witnesses
from ._quality import PREFERRED_JOIN_ASPECT, quad_shape
from ._point_contact import (component_faces, final_sectors, frozen_region, include_previous_sweeps,
                             point_front_records, sector_boxes, split_swept_sectors)
from .layer._errors import layer_error
from .layer._limits import check_element_limit
from .layer._mesher import _prepare_plan, _world_section_plan
from .layer._pattern_index import PatternIndex
from .layer._planning.front import _front, _requests_contact
from .layer._types import QuadLayerError


def members(loop):
    return sorted({i for i in loop.owners if i is not None})


def label_points(points, loops):
    """Attribute new exposed edges to the nearest contributing source feature."""
    owners = sorted({i for loop in loops for i in members(loop)})
    if len(owners) == 1:
        return [owners[0]] * len(points)
    segments = [(o, tuple(p), tuple(q)) for loop in loops
                for o, (p, q) in zip(loop.owners, pairs(list(loop.xy))) if o is not None]
    return nearest_owners(points, segments)


def nearest_owners(points, segments):
    # Geometry breaks equal-distance ties independently of caller node ordering.
    segments.sort(key=lambda s: (min(s[1:]), max(s[1:])))
    a, b = (np.asarray([entry[i] for entry in segments]) for i in (1, 2))
    delta = b-a
    length = (delta*delta).sum(1)
    labels = []
    for point in points:
        offset = point-a
        u = np.clip((offset*delta).sum(1)/length, 0., 1.)
        distance = np.square(offset-u[:, None]*delta).sum(1)
        labels.append(segments[int(np.argmin(distance))][0])
    return labels


def split_chains(loop):
    owners = loop.owners
    starts = [i for i, owner in enumerate(owners) if owner is not None and owner != owners[i-1]]
    if not starts:
        if owners[0] is not None:
            yield owners[0], FrontChain(loop.ids, True)
        return
    for start in starts:
        idx = (start+1) % len(owners)
        chain = [loop.ids[start], loop.ids[idx]]
        while owners[idx] == owners[start]:
            idx = (idx+1) % len(owners)
            chain.append(loop.ids[idx])
        yield owners[start], FrontChain(chain, False)


def front_parts(loop, group_ids):
    """A wall may bound a single void alongside several disconnected seeds."""
    groups = {group_ids[o] for o in members(loop)}
    if len(groups) <= 1:
        return [loop] if groups else []
    return [Loop(loop.xy, loop.ids, [o if o is not None and group_ids[o] == group else None
                                     for o in loop.owners]) for group in sorted(groups)]


def face_domain(face, group_ids):
    loops = [*face.holes]
    outer = None
    if members(face.outer):
        outer = len(loops)
        loops.extend(front_parts(face.outer, group_ids))
    domain = ComplementDomain(outer, face.outer.xy, tuple(range(len(face.holes))), [h.xy for h in face.holes])
    return domain, loops


def boundary_key(ids):
    return frozenset(key(i, j) for i, j in pairs(ids))


def fixed_segments(loop):
    return [np.array([a, b]) for owner, (a, b) in zip(loop.owners, pairs(list(loop.xy))) if owner is not None]


def name_edges(mesh, ids, sources, labels):
    edges = list(pairs(ids))
    xy = mesh.nodes[np.asarray(edges), :2].mean(axis=1)
    labels.update((key(*e), o) for e, o in zip(edges, label_points(xy, sources)))


@dataclass
class Ordinary:
    source: Loop
    prepared: dict
    target: np.ndarray | None = None
    dense: dict | None = None
    limited: set | None = None
    corners: dict | None = None


@dataclass
class Clipped:
    domain: ComplementDomain
    loops: list[Loop]
    index: int
    reason: str
    growth: RegionGrowth
    bands: list[Face]
    join_anchors: tuple = ()

    @property
    def source(self):
        return self.loops[self.index]


class FinalInterfaces:
    """Fixed edge samples and the working node IDs available for welding."""

    def __init__(self):
        self.points = set()
        self.edges = set()
        self.node_ids = {}

    def add(self, xy, node_ids=None):
        points = list(map(tuple, xy))
        self.points.update(points)
        self.edges.update(key(a, b) for a, b in pairs(points))
        if node_ids is not None:
            self.node_ids.update(zip(points, map(int, node_ids)))


class LocalLayers:
    def __init__(self, mesh, outlines, outer, patterns, options, build_layer, build_grid, *, movement, join_stats):
        self.mesh = mesh
        self.outer, self.patterns, self.options = outer, patterns, options
        self.policy = options['tolerance']
        self.cap = options['max_transition_count']
        self.floor, self.ratio = options['min_expand_ratio'], options['expand_ratio']
        self.build_layer = build_layer
        self.build_grid = build_grid
        self.labels = {key(i, j): owner for owner, ids in enumerate(outlines) for i, j in pairs(ids)}
        self.count = len(outlines)
        self.group_ids = list(range(self.count))
        self.events, self.active, self.regions = [], [], []
        self.initial_repairs = None
        self.movement = movement
        self.search = ContactSearch(join_stats)
        self.oblique = set()
        self.point_nodes = {}
        self.point_owners = {}
        self.skip_final_balance = False
        self.used_balanced_front = False

    def faces(self):
        self.material_outlines = EditorMesh2D.outlines(self.mesh)
        return free_faces(self.mesh, self.outer, self.labels, self.patterns.lines, self.policy, self.oblique,
                          self.point_nodes, outlines=self.material_outlines)

    def defer_point_contacts(self, loops, events):
        ordinary = {}
        for pair, hits in events.items():
            if pair in self.search.points:
                point = self.search.points[pair]
                self.pending_points[point] = tuple(sorted({o for i in pair for o in members(loops[i])}))
            else:
                ordinary[pair] = hits
        return ordinary

    def build_point_targets(self, jobs, special, domain, loops):
        if not self.pending_points:
            return jobs, special
        present = {o for loop in loops for o in members(loop)}
        points = {p: owners for p, owners in self.pending_points.items()
                  if set(owners) <= present}
        if not points:
            return jobs, special
        owners = {o for group in points.values() for o in group}
        interfaces = FinalInterfaces()
        quality = {p: [] for p in points}
        # Weld on named corners only. Other target samples on the first
        # sector must never project into the independently sampled second one.
        for i, loop in enumerate(loops):
            if not owners.intersection(members(loop)):
                continue
            growth = self.advance_front(domain, loop, i, exact_reach=True)
            # Choose the same represented support for both generated target
            # corners. Frozen source coordinates are never part of this snap.
            for p, group in points.items():
                if set(group).intersection(members(loop)):
                    for k, axis in enumerate(growth.axes):
                        padding = 4 * np.spacing(max(abs(p[k]), self.size))
                        axis[np.abs(axis - p[k]) <= padding] = p[k]
            job = Clipped(domain, loops, i, 'point_contact', growth, component_faces(growth.axes, growth.assignments >= 0))
            interfaces.points = set(self.point_nodes)
            interfaces.edges.clear()
            interfaces.node_ids = self.point_nodes.copy()
            start = self.mesh.element_count
            self.build_clipped(job, interfaces)
            cells = self.mesh.elements[start:]
            for p, group in points.items():
                if not set(group).intersection(members(loop)):
                    continue
                node = interfaces.node_ids.get(p)
                incident = cells[np.any(cells == node, axis=1)] if node is not None else []
                if not len(incident):
                    raise QuadLayerError('a target front omitted the point contact', code='unmeshable_contact',
                                         layer_index=self.index, point=p, boundary_indices=group)
                self.point_nodes[p] = node
                aspect, jac = quad_shape(self.mesh.nodes[incident, :2], min_edge=self.policy.absolute)
                if not np.all(np.isfinite(aspect)) or not np.all(jac > 0):
                    raise QuadLayerError('a cell incident to the point contact violates Quad4 quality',
                                         code='unmeshable_contact', layer_index=self.index, point=p,
                                         boundary_indices=group, max_aspect_ratio=float(aspect.max()))
                quality[p].append((float(aspect.max()), float(jac.min())))
        for p, group in points.items():
            if p not in self.point_nodes:
                raise QuadLayerError('a predicted point is missing from the two fronts',
                                     code='unmeshable_contact', point=p, boundary_indices=group)
            node = self.point_nodes[p]
            self.point_owners[p] = group
            self.movement.locked.add(int(node))
            self.events.append(dict(kind='point_contact', layer_index=self.index, boundary_indices=list(group),
                                    point=list(p), node_id=int(node), patch_area=0., added_elements=0,
                                    max_aspect_ratio=max(v[0] for v in quality[p]),
                                    min_scaled_jacobian=min(v[1] for v in quality[p])))
        return ([j for j in jobs if not owners.intersection(members(j.source))],
                [entry for entry in special if not owners.intersection(members(entry[1]))])

    def resolve_point_sectors(self, *, final_fill=False):
        """Fill each vacant corner from the real next band or the final remainder."""
        faces = self.faces()
        junctions = {node: self.point_owners[p] for p, node in self.point_nodes.items()}
        for face in faces:
            domain, loops = face_domain(face, self.group_ids)
            # The face uses canonical supports. Bind its sector coordinates to
            # the welded node IDs before tracing either of the incident rays.
            rays, point_nodes = defaultdict(list), {}
            for loop in loops:
                for i, node in enumerate(loop.ids):
                    if node in junctions:
                        point = tuple(loop.xy[i])
                        point_nodes[point] = node
                        rays[node].append(loop.xy[[(i-1) % len(loop.xy), (i+1) % len(loop.xy)]])
            groups = [(p, set(junctions[node])) for p, node in point_nodes.items() if len(rays[node]) == 2]
            while groups:
                p, owners = groups.pop()
                points = [p]
                while any(owners & more for _, more in groups):
                    same = [(q, more) for q, more in groups if owners & more]
                    for item in same:
                        groups.remove(item)
                        points.append(item[0])
                        owners.update(item[1])
                boxes = [box for q in points for box in sector_boxes(rays[point_nodes[q]], q)]
                sources = [loop for loop in loops if owners.intersection(members(loop))]
                if final_fill:
                    sectors = final_sectors(domain, boxes, point_nodes, self.policy)
                else:
                    indices = [i for i, loop in enumerate(loops) if owners.intersection(members(loop))]
                    growth = RegionGrowth(domain, [loops[i].xy for i in indices], indices, self.patterns,
                                          self.ratio, self.floor, self.policy, point_contacts=set(point_nodes))
                    # Sector boxes and continuation bands share the same logical
                    # face. Use that frame for both cuts and weld to the real IDs.
                    growth.sides = [side for i in indices for side in
                                    growth_sides(loops[i], i, None, self.policy.absolute)]
                    growth.initial_sides = tuple(growth.sides)
                    growth.advance(self.size, local=True)
                    sectors, bands = split_swept_sectors(growth, boxes)
                    self.point_bands[frozenset(owners)] = (growth, bands)
                for sector in sectors:
                    contours, fixed, anchors = frozen_region(sector, [*face.loops, *self.sector_fronts])
                    lines = self.patterns.regional_lines(sector.outer.xy, self.policy.absolute)
                    patch = build_constrained_region(contours[0], contours[1:], fixed_chains=fixed,
                                                     pattern_lines=lines, physical_pattern_count=len(lines),
                                                     element_size=self.size, tolerance=self.policy,
                                                     max_transition_count=self.cap,
                                                     max_added_elements=1_000_000)
                    aspect, jac = quad_shape(patch.mesh.nodes[patch.mesh.elements, :2],
                                             min_edge=self.policy.absolute)
                    if not np.all(np.isfinite(aspect)) or not np.all(jac > 0):
                        raise QuadLayerError('the free corner violates Quad4 quality', code='unmeshable_contact',
                                             boundary_indices=sorted(owners), point=p)
                    start = self.mesh.element_count
                    self.mesh, mapping = attach(self.mesh, patch.mesh, anchors)
                    ids = list(map(int, mapping[patch.outer_outline]))
                    name_edges(self.mesh, ids, sources, self.labels)
                    self.sector_fronts.append(Loop(patch.mesh.nodes[patch.outer_outline, :2], ids,
                                                   [self.labels[key(a, b)] for a, b in pairs(ids)]))
                    if not final_fill:
                        self.charge(sources, start, self.mesh.element_count)
                group = min(self.group_ids[o] for o in owners)
                for owner in owners:
                    self.group_ids[owner] = group
        self.point_nodes.clear()
        self.point_owners.clear()

    def local_error(self, error, loops):
        # Internally, indices refer to current free-face loops; translate once.
        ids = sorted({i for loop in loops for i in members(loop)})
        error.context.pop('boundary_index', None)
        error.context.update(boundary_indices=ids, layer_index=self.index, element_size=self.size)
        return error

    def try_join(self, face, previous):
        domain, loops = face_domain(face, self.group_ids)
        if len(loops) < 2:
            return None
        sweep_face = project_face(face, self.oblique, self.policy.absolute, envelope=True)
        _, sweep_loops = face_domain(sweep_face, self.group_ids)
        space = (GrowthSpace.from_loops(domain, self.policy) if sweep_face is not face
                 else GrowthSpace(domain, self.policy))
        self.search.begin(self.index)
        events = self.search.witnesses(sweep_loops, space, self.size, self.patterns, self.ratio, self.floor,
                                       self.policy, self.mesh.nodes)
        events = {pair: hits for pair, hits in events.items()
                  if self.group_ids[members(loops[pair[0]])[0]] != self.group_ids[members(loops[pair[1]])[0]]}
        if sweep_face is face:
            events = self.search.reachable(domain, loops, events, self.advance_front, space=space)
        else:
            events, self.search.points = physical_witnesses(events, loops, sweep_loops, face, self.size,
                                                            self.patterns, self.ratio, self.floor, self.policy, space)
        if events:
            events = self.defer_point_contacts(loops, events)
        if not events:
            return None
        self.movement.bind(self.mesh)
        bands = BandProjection(space, self.patterns, self.size, self.ratio, self.floor, self.policy)
        layouts, failures = self.search.layouts(face, loops, events, self.movement, self.size, self.policy.absolute,
                                               bands=bands)
        topology = JoinBoundary(self.material_outlines) if layouts else None
        prefix = tuple(trial[0] for trial in self.layer_trials)
        best = None
        selected_pair = None
        for layout in layouts:
            # Independent collisions retain their scheduling order. Compare all
            # feasible alternatives for the pair we are about to connect.
            pair = tuple(sorted(layout.sources))
            if selected_pair is not None and pair != selected_pair:
                continue
            geometry_rank = layout_order(layout)[:-1]
            # Layouts are already sorted by geometry. Once the quality target
            # is met, only equivalent geometries can improve this choice.
            if best is not None and best[0][0] == 0 and geometry_rank > best[0][1]:
                break
            branch = prefix + (layout.perimeter,)
            if branch in self.rejected_continuations:
                failures.append(self.rejected_continuations[branch])
                continue
            a, b = layout.sources
            sources = [loops[a], loops[b]]
            new_labels, angled = {}, set()
            outlines, faces = None, None

            def preflight(attachment, perimeter, lip_edges, free):
                nonlocal outlines, faces
                new_labels.clear()
                angled.clear()
                outlines = topology.splice(perimeter, lip_edges)
                coordinates = attachment.xy(free)
                new_labels.update(zip(free, label_points(coordinates.mean(axis=1), sources)))
                sloping = set()
                if layout.shape == "oblique":
                    sloping = {frozenset(edge) for edge, (p, q) in zip(free, coordinates) if np.all(p != q)}
                    angled.update(frozenset(ids) for ids in outlines
                                  if any(frozenset(e) in sloping for e in pairs(list(ids))))
                if self.oblique:
                    for ids in outlines:
                        xy = attachment.xy(ids)
                        # A later rectangular join changes the set of outline
                        # IDs while previously certified sloped edges can survive.
                        if is_joined_loop(Loop(xy, ids, ()), self.oblique, self.policy.absolute):
                            angled.add(frozenset(ids))
                faces = faces_from_outlines(outlines, [attachment.xy(ids) for ids in outlines], self.outer,
                                            ChainMap(new_labels, self.labels), self.patterns.lines, self.policy,
                                            self.oblique | angled, self.point_nodes)
                if sloping:
                    validate_join_continuation(self, faces, angled, sloping)

            try:
                with self.movement.trial(layout.moves) as costs:
                    self.search.stats['patch_trials'] += 1
                    joined, edges, info = build_join(self.mesh, layout, self.patterns, previous, self.size,
                                                     self.policy, self.cap, preflight)
            except (QuadLayerError, GeometryToleranceError) as err:
                if isinstance(err, GeometryToleranceError):
                    err = layer_error(err)
                if err.code in {'element_limit_exceeded', 'numeric_range_exceeded'}:
                    raise self.local_error(err, sources)
                failures.append(dict(code=err.code, message=str(err), source_groups=[members(s) for s in sources],
                                     footprint=layout.perimeter, context=err.context))
                continue
            score = max(info['max_aspect_ratio'], 1 / info['min_scaled_jacobian'])
            # Prefer the planned cap shape and limited node motion within the
            # quality target. Above it, minimize the worst distortion first.
            rank = (max(0., score - PREFERRED_JOIN_ASPECT), geometry_rank, score)
            if best is None or rank < best[0]:
                selected_pair = pair
                best = (rank, layout, joined, edges, info, outlines, faces, new_labels, angled, costs)
        if best is not None:
            _, layout, joined, edges, info, outlines, faces, new_labels, angled, costs = best
            sources = [loops[i] for i in layout.sources]
            self.mesh = joined
            self.material_outlines = outlines
            self.labels.update(new_labels)
            self.movement.commit({i: joined.nodes[i, :2] for i in layout.moves}, costs)
            self.movement.locked.update([*layout.left_ids, *layout.right_ids])
            self.oblique.update(angled)
            self.search.invalidate(layout.perimeter, self.policy.absolute)
            groups = [{self.group_ids[o] for o in members(loop)} for loop in sources]
            parents = [[o for o, group in enumerate(self.group_ids) if group in part] for part in groups]
            owners = sorted(parents[0] + parents[1])
            self.layer_trials.append((layout.perimeter, owners, edges, info['element_end']))
            for owner in owners:
                self.group_ids[owner] = owners[0]
            info.update(kind='region_merge', boundary_indices=owners, layer_index=self.index,
                        target_size=self.size, candidates_rejected=len(failures),
                        source_groups=parents, moved_node_distances=costs)
            bridges, reports = info.pop('bridges'), info.pop('runs')
            for bridge in bridges:
                lo, hi = np.array(bridge["bounds"])
                low_lip = (lo + hi) / 2
                axis = int(np.argmax(np.ptp(layout.left, axis=0)))
                low_lip[1-axis] = lo[1-axis]
                charged, = label_points([low_lip], [sources[0]])
                bridge.update(owners=owners, charged_to=charged)
                for owner in owners:
                    self.records[owner].setdefault('contact_bridges', []).append(bridge)
            for _, side, report in reports:
                for owner in members(loops[side]):
                    self.records[owner].setdefault('narrow_band_runs', []).append(report)
            self.events.append(info)
            self.charge(sources, info['element_start'], info['element_end'], bridges)
            return faces
        point, failed_pair = min((tuple(hit[0]), pair) for pair, hits in events.items() for hit in hits)
        raise self.local_error(QuadLayerError("no conforming gap-only join for the colliding fronts",
                               code="unmeshable_contact", stage="contact_repair", point=list(point),
                               candidates=failures), [loops[i] for i in failed_pair])

    def charge(self, loops, start, end, bridges=()):
        if end <= start:
            return
        cells = self.mesh.nodes[self.mesh.elements[start:end], :2]
        group = sorted({owner for loop in loops for owner in members(loop)})
        centers = cells[:, 0] + (cells - cells[:, :1]).mean(axis=1)
        charges = np.asarray(label_points(centers, loops)) if len(group) > 1 else np.full(len(cells), group[0])
        for bridge in bridges:
            low, high = bridge["bounds"]
            charges[np.all((centers > low) & (centers < high), axis=1)] = bridge["charged_to"]
        aspect, jac = quad_shape(cells)
        for owner in np.unique(charges):
            selected = charges == owner
            record = self.records[owner]
            record["added_elements"] += int(np.count_nonzero(selected))
            quality = record.setdefault("quality", {})
            quality["max_aspect_ratio"] = max(quality.get(
                "max_aspect_ratio", 1.), float(aspect[selected].max()))
            quality["min_scaled_jacobian"] = min(quality.get(
                "min_scaled_jacobian", 1.), float(jac[selected].min()))
            quality["worst_score"] = max(quality["max_aspect_ratio"], 1 / quality["min_scaled_jacobian"])

    def record_source_repairs(self, staged, closed, prepared, original_loops, completed):
        """Charge each accepted slot or corner once, even on a merged source."""
        allocated = set()
        for source_index, (loop, data) in enumerate(zip(closed, prepared)):
            if source_index in completed:
                continue
            diagnostics = data["_repair_diagnostics"]
            group = members(loop)
            for blocked in diagnostics.get("blocked_repairs", ()):
                causes = [cause["context"] for cause in blocked.get("causes", ())]
                for entry in [blocked, *causes]:
                    blocker = entry.get("blocker", {})
                    index = blocker.get("boundary_index")
                    if index is not None:
                        original = members(original_loops[index])
                        blocker = entry["blocker"] = dict(blocker)
                        if len(original) == 1:
                            blocker["boundary_index"] = original[0]
                        elif original:
                            blocker.update(boundary_index=None, boundary_indices=original)
                polygon = next((e["polygon"] for e in causes if "polygon" in e), None)
                affected = label_points([np.mean(polygon, axis=0)], [loop]) if polygon else group
                for owner in affected:
                    self.add_repairs(self.records[owner], {"blocked_repairs": [blocked]})
            for field in ("slot_repairs", "corner_repairs"):
                for item in diagnostics[field]:
                    start, end = item["element_start"], item["element_end"]
                    ids = np.unique(staged.elements[start:end])
                    new = set(ids[ids >= self.mesh.node_count]) - allocated
                    allocated.update(new)
                    owner, = label_points([np.mean(item["polygon"], axis=0)], [loop])
                    self.add_repairs(self.records[owner], {
                        field: [item], "repair_added_nodes": len(new), "repair_added_elements": end - start,
                    })

    def prepare(self, face):
        domain, original_loops = face_domain(face, self.group_ids)
        projected_face = project_face(face, self.oblique, self.policy.absolute)
        space = (GrowthSpace.from_loops if projected_face is not face else GrowthSpace)(domain, self.policy)
        closed = [loop for loop in original_loops if loop.closed_front]
        joined_owners = {i for i, loop in enumerate(closed) if len(members(loop)) > 1}
        joined_oblique = {i for i, loop in enumerate(closed)
                          if self.oblique and is_joined_loop(loop, self.oblique, self.policy.absolute)}
        outlines = [loop.ids for loop in closed]
        # A different boundary can trigger the switch to local scheduling.
        # Keep an already repaired contour for this layer unless a join has
        # actually changed its edges. A later layer gets a fresh snapshot.
        completed = {}
        if self.initial_repairs is not None:
            for i, loop in enumerate(closed):
                owners = members(loop)
                if len(owners) == 1:
                    repair = self.initial_repairs[owners[0]]
                    ids = repair.get("prepared_outline", ())
                    if ids and boundary_key(ids) == boundary_key(loop.ids):
                        completed[i] = repair
        spaces = dict.fromkeys(range(len(closed)), space)
        features, reservations = _repair_reservations(self.mesh, outlines, [loop.xy for loop in closed],
                                                      spaces, self.size, self.patterns, self.ratio, self.floor, self.policy,
                                                      joined_oblique=joined_oblique, joined_owners=joined_owners,
                                                      completed=completed)
        # Retry only a source whose own repair cannot be constructed. Trials
        # share the same snapshot so an abandoned mouth never leaks cells.
        skipped, orthogonal = set(), set()
        while True:
            try:
                staged, repaired, prepared = _stage_sources(
                    self.mesh, outlines, spaces, features, reservations, self.size, self.patterns,
                    self.ratio, self.floor, self.policy, orthogonal_owners=orthogonal,
                    skip_repairs=skipped | completed.keys(), joined_oblique=joined_oblique,
                    joined_owners=joined_owners)
            except QuadLayerError as err:
                owner = err.context.get("boundary_index")
                if owner is None or owner in skipped or err.code not in {
                    "unsupported_slot_repair", "unsupported_corner_repair",
                    "unmeshable_slot_repair", "unmeshable_corner_repair",
                }:
                    raise self.local_error(err, closed if owner is None else [closed[owner]])
                skipped.add(owner)
                continue

            replacements = {}
            for loop, ids in zip(closed, repaired):
                if ids != loop.ids:
                    xy = staged.nodes[ids, :2]
                    edge_keys = [key(a, b) for a, b in pairs(ids)]
                    new = [i for i, edge in enumerate(edge_keys) if edge not in self.labels]
                    midpoints = (xy + np.roll(xy, -1, axis=0)) / 2
                    mouth_labels = dict(zip((edge_keys[i] for i in new), label_points(midpoints[new], [loop])))
                    labels = [mouth_labels[edge] if edge in mouth_labels else self.labels[edge] for edge in edge_keys]
                    replacements[id(loop)] = Loop(xy, ids, labels)
            trial = Face(replacements.get(id(face.outer), face.outer),
                         [replacements.get(id(h), h) for h in face.holes])
            domain, loops = face_domain(trial, self.group_ids)
            angled = {i for i, data in enumerate(prepared) if data.get("_oblique_repair")}
            space = (GrowthSpace.from_loops if angled or projected_face is not face else GrowthSpace)(domain, self.policy)
            ordinary, special = [], []
            retry = set()
            closed_index = 0
            for i, loop in enumerate(loops):
                if not loop.closed_front:
                    special.append((i, loop, "wall"))
                    continue
                owner = closed_index
                data = prepared[owner]
                closed_index += 1
                if owner in completed:
                    data["_repair_diagnostics"] = completed[owner]
                data["source_owner"], data["growth_space"] = i, space
                data["merged_front"] = len(members(loop)) > 1
                repair = data["_repair_diagnostics"]
                try:
                    _front(data)
                    reason = ("blocked_repair" if repair.get("blocked_repairs") else
                              "blocked_front" if _requests_contact(data, space) else None)
                    if reason is None and (data["merged_front"] or len(self.patterns)):
                        _prepare_plan(staged, loop.ids, self.size, self.patterns.lines,
                                      self.ratio, self.policy, _prepared_source=data,
                                      **self.plan_options())
                except QuadLayerError as error:
                    if error.code not in {"topology_change", "unsupported_pattern_layout", "unmeshable_section_layout"}:
                        raise self.local_error(error, [loop])
                    reason = error.code
                if reason:
                    special.append((i, loop, reason))
                    if owner in angled:
                        retry.add(owner)
                else:
                    ordinary.append(Ordinary(loop, data))
            if retry - orthogonal:
                orthogonal.update(retry)
                continue
            self.record_source_repairs(staged, closed, prepared, original_loops, completed)
            self.mesh = staged
            for old in closed:
                if id(old) in replacements:
                    loop = replacements[id(old)]
                    for edge in boundary_key(old.ids) - boundary_key(loop.ids):
                        self.labels.pop(edge)
                    self.labels.update((key(a, b), o) for (a, b), o in zip(pairs(loop.ids), loop.owners))
            # For a clipped sweep, an unrelated oblique mouth is behind its
            # ordinary, disjoint target. Use that orthogonal front as a barrier.
            projected_trial = project_face(trial, self.oblique, self.policy.absolute)
            sweep_domain, sweep_loops = face_domain(projected_trial, self.group_ids)
            holes, outer = list(sweep_domain.holes), sweep_domain.outer_outline
            for job in ordinary:
                if job.prepared.get("_oblique_repair"):
                    self.oblique.add(frozenset(job.source.ids))
                    i = job.prepared["source_owner"]
                    front = job.prepared["front"] * job.prepared["scale"] + job.prepared["origin"]
                    if i == domain.boundary_index:
                        outer = front
                    else:
                        holes[i] = front
            sweep_domain = ComplementDomain(domain.boundary_index, outer, domain.hole_boundary_indices, holes)
            special = [(i, sweep_loops[i], reason) for i, _, reason in special]
            return projected_trial, ordinary, special, sweep_domain, sweep_loops

    def plan_options(self):
        keys = ("min_expand_ratio", "max_transition_count", "min_size_ratio", "max_size_ratio",
                "small_element_size", "small_element_group_count",
                "dense_mapping_angle", "dense_min_gap_ratio")
        return {k: self.options[k] for k in keys}

    def advance_front(self, domain, source, index, *, planned=None, exact_reach=False):
        growth = RegionGrowth(domain, [source.xy], [index], self.patterns, self.ratio, self.floor, self.policy,
                              dense_size=self.options['small_element_size'], dense_count=self.options['small_element_group_count'])
        owners = set(members(source))
        previous = [stored[0] for group, stored in self.point_bands.items() if group <= owners]
        active = source
        if previous:
            # Sector edges already charged to the previous point contact are
            # removed from this growth and have to be planned on the cut chain.
            planned = None
            sector_edges = {key(a, b) for loop in self.sector_fronts for a, b in pairs(loop.ids)}
            active = Loop(source.xy, source.ids, [None if a is not None and b is not None and key(a, b) in sector_edges else owner
                                                  for (a, b), owner in zip(pairs(source.ids), source.owners)])
        growth.sides = growth_sides(active, index, self.mesh.nodes, self.policy.absolute)
        growth.initial_sides = tuple(growth.sides)
        growth.advance(self.size, local=True, planned=planned, exact_reach=exact_reach)
        if previous:
            include_previous_sweeps(growth, previous, index, self.size)
        return growth

    def clipped_patch(self, job, band, physical, stations, frozen, reservations, row_guides=()):
        coordinates = np.asarray(list(stations | set(reservations))).reshape(-1, 2)
        loops = [anchored_loop(loop.xy, coordinates) for loop in band.loops]
        fixed = [np.array([a, b]) for points in loops for a, b in pairs(list(map(tuple, points)))
                 if key(a, b) in frozen]
        if job.reason == 'point_contact':
            # A single-vertex fixed chain restores the physical tip after patch
            # canonicalization without imposing any samples on its incident edges.
            tips = self.pending_points.keys() & {tuple(p) for loop in loops for p in loop}
            fixed.extend(np.asarray([tip]) for tip in sorted(tips))
        target = ComplementDomain(None, loops[0], (), loops[1:])
        try:
            patch, bridges, runs_ = build_contact_patch(
                job.domain, [], job.growth, [self.size], physical, self.floor, self.cap, self.policy,
                1_000_000, patch_domain=target, fixed_chains=fixed, row_guides=row_guides)
        except QuadLayerError as err:
            if err.code not in {'fixed_boundary_conflict', 'line_constraints_infeasible',
                                'unsupported_boundary_parity', 'unmeshable_section_layout'}:
                raise
            # A temporary interior bisector can end inside a frozen edge.
            lines = physical.regional_lines(target.outer_outline, self.policy.absolute)
            patch = build_constrained_region(
                target.outer_outline, target.holes, fixed_chains=fixed,
                pattern_lines=[*lines, *row_guides], physical_pattern_count=len(lines),
                element_size=self.size, tolerance=self.policy, max_transition_count=self.cap,
                max_added_elements=1_000_000)
            bridges, runs_ = [], []
        guides = [*physical.regional_lines(band.outer.xy, self.policy.absolute), *row_guides,
                  *(cap for bridge in bridges for cap in bridge.caps),
                  *(run["target_segment"] for _, _, run in runs_)]
        relax_interior(patch.mesh, guides, self.policy.absolute)
        if reservations:
            stations = set().union(*(set(map(tuple, loop)) for loop in loops))
            points = sorted(set(reservations) & stations)
            if points:
                ids = np.concatenate((patch.outer_outline, *patch.hole_outlines))
                validate_reserved_samples(points, patch.mesh.nodes[:, :2], patch.mesh.elements, ids, self.policy)
        return patch, runs_

    def build_clipped(self, job, interfaces=None):
        domain, loops, index, source = job.domain, job.loops, job.index, job.source
        growth = job.growth
        if job.reason.startswith("point_contact") and job.bands:
            bounds = np.vstack([band.outer.xy for band in job.bands])
        else:
            bounds = np.array([[axis[0] for axis in growth.axes], [axis[-1] for axis in growth.axes]])
        nearby = self.patterns.regional_lines(bounds, self.policy.absolute)
        physical = PatternIndex([line for _, line in _patch_patterns(self.mesh, nearby, self.policy.absolute)])
        row_guides = cap_row_guides(source, self.layer_trials, self.expand_size)
        source_nodes = {tuple(p): i for loop in loops for p, i in zip(loop.xy, loop.ids) if i is not None}
        source_edges = {key(tuple(p), tuple(q)) for loop in loops for p, q in fixed_segments(loop)}
        stations = source_nodes.keys() | set(map(tuple, self.outer))
        starts = self.mesh.element_count
        reports = []
        for band in job.bands:
            anchors = source_nodes if interfaces is None else {**source_nodes, **interfaces.node_ids}
            points = stations if interfaces is None else stations | interfaces.points
            frozen = source_edges if interfaces is None else source_edges | interfaces.edges
            def sample(reservations):
                try:
                    return self.clipped_patch(job, band, physical, points, frozen, reservations, row_guides)
                except QuadLayerError as error:
                    if not row_guides or error.code in {"element_limit_exceeded", "numeric_range_exceeded"}:
                        raise
                    return self.clipped_patch(job, band, physical, points, frozen, reservations)

            (patch, runs_), kept, _ = sample_with_reservations(sample, job.join_anchors)
            job.join_anchors = tuple(kept)
            if job.reason == 'point_contact':
                for p, owners in self.pending_points.items():
                    if set(owners).intersection(members(source)):
                        for axis, station in enumerate(p):
                            generated = patch.mesh.nodes[:, axis]
                            padding = 4 * np.spacing(max(abs(station), self.size))
                            generated[np.abs(generated-station) <= padding] = station
            self.mesh, mapping = attach(self.mesh, patch.mesh, anchors,
                                        rounding_scale=self.size if job.reason.startswith('point_contact') else None)
            for ids in (patch.outer_outline, *patch.hole_outlines):
                name_edges(self.mesh, list(map(int, mapping[ids])), [source], self.labels)
                if interfaces is not None:
                    interfaces.add(patch.mesh.nodes[ids, :2], mapping[ids])
            if runs_:
                measure_runs(patch.mesh, runs_, self.policy.absolute)
            reports.extend(r for _, _, r in runs_)
        self.charge([source], starts, self.mesh.element_count)
        widths = growth.widths[0].get(index, [])
        intervals = [span for side in widths for span in side["widths"]]
        for owner in members(source):
            record = self.records[owner]
            record["line_policy_active"] = False
            record.setdefault("edge_widths", []).extend(widths)
            record.setdefault("edge_expansion", []).extend(span["actual_width"] for span in intervals)
            record.setdefault("snapped_patterns", []).extend(span["snapped_pattern"] for span in intervals)
            if job.join_anchors:
                record['join_reserved_points'] = list(map(list, job.join_anchors))
            if reports:
                record.setdefault('narrow_band_runs', []).extend(reports)
        self.events.append(dict(kind='constrained_layer', reason=job.reason, layer_index=self.index, boundary_indices=members(source),
                                target_size=self.size, added_elements=self.mesh.element_count-starts))

    @staticmethod
    def add_repairs(record, repair):
        for field in ('slot_repairs', 'corner_repairs', 'blocked_repairs'):
            for item in repair.get(field, []):
                items = record.setdefault(field, [])
                if item not in items:
                    items.append(item)
        for field in ('repair_added_nodes', 'repair_added_elements'):
            record[field] += repair.get(field, 0)
        record['added_elements'] += repair.get('repair_added_elements', 0)

    def ordinary(self, job, target_ids=None):
        opts = dict(self.options)
        prepared = job.prepared
        if target_ids is not None:
            opts.update(outline_o=target_ids, fixed_outer_boundary=True,
                        _dense_seam_targets=job.dense, _dense_gap_limited=job.limited)
            if job.corners:
                prepared = dict(prepared, balanced_outer_targets=job.corners)
        start = self.mesh.element_count
        guides = cap_row_guides(job.source, self.layer_trials, self.expand_size)
        if guides and not is_joined_loop(job.source, self.oblique, self.policy.absolute):
            try:
                result = self.build_layer(self.mesh, job.source.ids, dict(prepared, join_row_guides=guides),
                                          self.size, **opts)
            except QuadLayerError as error:
                if error.code in {"element_limit_exceeded", "numeric_range_exceeded"}:
                    raise
                result = self.build_layer(self.mesh, job.source.ids, prepared, self.size, **opts)
        else:
            result = self.build_layer(self.mesh, job.source.ids, prepared, self.size, **opts)
        group = members(job.source)
        name_edges(self.mesh, result.outline, [job.source], self.labels)
        if len(group) > 1:
            # A section only inherits ancestry from the chains it actually
            # grew from. This matters on opposing sides of a concave front.
            xy = self.mesh.nodes[:, :2]
            for detail in result.diagnostics.get("section_details", ()):
                source_edges = [(a, b) for c in detail["source_chains"] for a, b in zip(c, c[1:])]
                features = [(self.labels[key(a,b)], tuple(xy[a]), tuple(xy[b])) for a,b in source_edges]
                target = detail["outer_ids"]
                edges = list(zip(target, target[1:]))
                if features and edges:
                    owners = nearest_owners(xy[np.asarray(edges)].mean(axis=1), features)
                    self.labels.update((key(*edge), owner) for edge, owner in zip(edges, owners))
        self.charge([job.source], start, self.mesh.element_count)
        for owner in group:
            record = self.records[owner]
            repairs = {k: v for k, v in record.items() if k in {'added_elements', 'repair_added_elements',
                                                                'repair_added_nodes', 'blocked_repairs', 'slot_repairs', 'corner_repairs', 'quality'}}
            old_runs = record.pop('narrow_band_runs', [])
            record.update(result.diagnostics, boundary_indices=group)
            record.update(repairs)
            if old_runs:
                record['narrow_band_runs'] = old_runs + record.get('narrow_band_runs', [])
        return result.outline

    def plan_target(self, job):
        plan = _world_section_plan(*_prepare_plan(self.mesh, job.source.ids, self.size, self.patterns.lines,
                                                  self.ratio, self.policy, _prepared_source=job.prepared,
                                                  **self.plan_options()))
        job.target = section_outline_points(plan)
        job.dense, job.corners = section_contact_indices(plan, job.target)
        if job.corners:
            self.used_balanced_front = True
        job.limited = {(r['source_edge'], r['source_index']) for r in plan.diagnostics['dense_mappings']
                       if r['gap_limited']}

    def plan_remainder(self, face, jobs, clipped, *, geometry_only=False):
        """Subtract all swept footprints from this free face using only outlines."""
        by_edges = {boundary_key(j.source.ids): j for j in jobs}
        matched = [by_edges.get(boundary_key(loop.ids)) if loop.closed_front else None
                   for loop in face.loops]
        for job in jobs:
            try:
                if geometry_only:
                    job.target = job.prepared["front"] * job.prepared["scale"] + job.prepared["origin"]
                else:
                    self.plan_target(job)
            except QuadLayerError as error:
                raise self.local_error(error, [job.source])

        fronts = [loop.xy if job is None else job.target for loop, job in zip(face.loops, matched)]
        footprints = []
        for job in clipped:
            for band in job.bands:
                for loop in band.loops:
                    footprints.append((job.source, loop))
                    fronts.append(loop.xy)
        _, fronts, _ = canonical_geometry(
            self.outer, fronts, self.patterns.lines, self.policy, fixed_constraints=True,
            fixed_holes=[job is None for job in matched] + [False] * len(footprints))

        ordinary, targets, boundaries, cuts = {}, [], [], []
        for previous, job, points in zip(face.loops, matched, fronts):
            if job is None:
                boundaries.append(Loop(points, previous.ids, previous.owners))
            else:
                if not geometry_only:
                    job.dense = {k: points[idx].copy() for k, idx in job.dense.items()}
                    job.corners = {k: points[idx].copy() for k, idx in job.corners.items()}
                loop = Loop(points, [], [])
                targets.append(loop)
                ordinary[id(loop)] = job
        for (source, loop), points in zip(footprints, fronts[len(matched):]):
            loop.xy = points
            reversed_points = points[::-1]
            owners = label_points((reversed_points + np.roll(reversed_points, -1, axis=0)) / 2, [source])
            cuts.append(Loop(reversed_points, [], owners))
        free = boundaries
        if cuts:
            # Carry seam ends onto the exposed contour. Buried contacts can
            # end inside frozen source edges and must not subdivide them.
            contacts = {tuple(p) for job in clipped for edge in job.growth.constraints for p in edge}
            points = np.asarray(list(contacts)).reshape(-1, 2)
            fixed = np.vstack((*fronts, self.outer, self.patterns.lines.reshape(-1, 2)))
            points = canonicalize_points(np.vstack((fixed, points)), self.policy,
                                         fixed=np.arange(len(fixed) + len(points)) < len(fixed),
                                         stage="final_layer_planning", source="sweep_contacts")[len(fixed):]
            free = subtract_footprints(boundaries, cuts, np.unique(points, axis=0))
        return [(region, [ordinary.get(id(loop)) for loop in region.loops])
                for region in group_loops([*free, *targets])]

    def reserve_fronts(self, face, jobs, clipped, next_size):
        groups = {self.group_ids[i] for j in [*jobs, *clipped] for i in members(j.source)}
        for job in jobs:
            job.prepared.pop("line_coarsen_depths", None)
        if len(groups) < 2 and (not jobs or not len(self.patterns) or clipped):
            return
        anchors = {}
        depths = defaultdict(list)
        try:
            regions = self.plan_remainder(face, jobs, clipped, geometry_only=True)
        except ValueError:
            if len(groups) < 2:
                return
            raise
        for region, matched in regions:
            sides = []
            for loop, job in zip(region.loops, matched):
                if job is None:
                    owners = [None if o is None else self.group_ids[o] for o in loop.owners]
                else:
                    owners = [self.group_ids[members(job.source)[0]]] * len(loop.xy)
                sides.extend(front_sides(loop.xy, owners))
            domain = ComplementDomain(None, region.outer.xy, (), [h.xy for h in region.holes])
            predictions, spans = forecast_fronts(
                domain, sides, next_size, self.patterns, self.ratio, self.floor, self.policy,
                reserve=len(groups) >= 2, coarsen=any(job is not None for job in matched))
            for owner, runs in spans.items():
                depths[owner].extend(runs)
            for owner, points in predictions.items():
                anchors.setdefault(owner, set()).update(points)
        for job in [*jobs, *clipped]:
            owner = self.group_ids[members(job.source)[0]]
            points = sorted(anchors.get(owner, ()))
            if isinstance(job, Ordinary):
                if len(groups) >= 2:
                    job.prepared["join_anchors"] = points
                if owner in depths:
                    job.prepared["line_coarsen_depths"] = depths[owner]
            else:
                job.join_anchors = tuple(points)

    def complete(self, plans, fixed_fronts=()):
        """Sample every remaining region before constructing any final band."""
        regions, clipped_jobs = [], []
        for face, jobs, clipped in plans:
            interfaces = FinalInterfaces()
            for region, matched in self.plan_remainder(face, jobs, clipped):
                regions.append((region, matched, interfaces, bool(clipped)))
            clipped_jobs.extend((job, interfaces) for job in clipped)
        grids, fixed_targets = [], []
        for region_index, (region, matched, interfaces, has_sweep) in enumerate(regions):
            lines = self.patterns.regional_lines(region.outer.xy, self.policy.absolute)
            if has_sweep:
                lines = [p for _, p in _patch_patterns(self.mesh, lines, self.policy.absolute)]
            contours, fixed, _ = frozen_region(region, fixed_fronts) if fixed_fronts else (None, (), None)
            if fixed:
                parities = [len(job.source.ids) % 2 if job is not None else None for job in matched]
                grid = build_constrained_region(contours[0], contours[1:], fixed_chains=fixed, pattern_lines=lines,
                                                physical_pattern_count=len(lines), element_size=self.size,
                                                tolerance=self.policy,
                                                max_transition_count=self.cap, max_added_elements=1_000_000,
                                                boundary_parities=parities)
            else:
                grid = self.build_grid(self.size, region.outer.xy, [h.xy for h in region.holes],
                                       lines, self.policy, self.index, region_index)
            owners = [members(loop if job is None else job.source) for loop, job in zip(region.loops, matched)]
            if region_index not in self.baseline_regions:
                boundaries = contours if fixed else [loop.xy for loop in region.loops]
                aligned = align_remaining_grid(grid, boundaries, lines, self.size, self.policy.absolute,
                                               frozen=fixed)
                if aligned is not grid:
                    self.aligned_regions[region_index] = set(chain.from_iterable(owners))
                    grid = aligned
            for job, ids in zip(matched, [grid.outer_outline, *grid.hole_outlines]):
                if job is None:
                    interfaces.add(grid.mesh.nodes[ids, :2])
                else:
                    fixed_targets.append((job, grid.mesh, ids, interfaces))
            outer = owners[0]
            owner = outer[0] if len(outer) == 1 else None
            self.regions.append(dict(region_index=region_index, diagnostics=grid.diagnostics,
                                     boundary_index=owner, outer_boundary_index=owner,
                                     outer_boundary_indices=outer,
                                     hole_boundary_indices=list(chain.from_iterable(owners[1:]))))
            grids.append((grid.mesh, interfaces))

        for job, interfaces in clipped_jobs:
            try:
                self.build_clipped(job, interfaces)
            except QuadLayerError as error:
                raise self.local_error(error, [job.source])
        for job, grid, ids, interfaces in fixed_targets:
            target = grid.nodes[ids]
            staged = np.arange(self.mesh.node_count, self.mesh.node_count+len(ids), dtype=np.int64)
            self.mesh.nodes = np.vstack((self.mesh.nodes, target))
            try:
                built = self.ordinary(job, staged)
            except QuadLayerError as error:
                raise self.local_error(error, [job.source])
            mapped = _interface_ids(self.mesh, built, grid, ids)
            interfaces.node_ids.update(zip(map(tuple, target[:, :2]), map(int, mapped)))
        return grids

    def layer(self, size, previous, index, final, *, next_size=None):
        self.index, self.size = index, size
        self.expand_size = full_expand_size(size)
        self.records = [dict(element_size=size, min_expand_ratio=self.floor, added_elements=0,
                             line_policy_active=False, slot_repairs=[],
                             corner_repairs=[], repair_added_nodes=0, repair_added_elements=0)
                        for _ in range(self.count)]
        if self.initial_repairs is not None:
            for record, repair in zip(self.records, self.initial_repairs):
                self.add_repairs(record, repair)
        self.pending_points, self.point_bands, self.sector_fronts = {}, {}, []
        if self.point_nodes:
            self.resolve_point_sectors()
        faces = self.faces()
        while True:
            self.pending_points.clear()
            for face in faces:
                updated = self.try_join(face, previous)
                if updated is not None:
                    faces = updated
                    break
            else:
                break
        ordinary, plans = [], []
        fixed_point_owners = set()
        for face in faces:
            prepared, jobs, special, domain, loops = self.prepare(face)
            jobs, special = self.build_point_targets(jobs, special, domain, loops)
            clipped = []
            for i, loop in enumerate(loops):
                owners = frozenset(members(loop))
                if any(owners.intersection(group) for group in self.pending_points.values()):
                    continue
                if any(group <= owners for group in self.point_bands):
                    if owners in self.point_bands:
                        growth, bands = self.point_bands[owners]
                    else:
                        growth = self.advance_front(domain, loop, i)
                        bands = component_faces(growth.axes, growth.assignments >= 0)
                    clipped.append(Clipped(domain, loops, i, 'point_contact_continuation', growth, bands))
                    jobs = [j for j in jobs if j.source is not loop]
                    special = [entry for entry in special if entry[0] != i]
            ordinary.extend(jobs)
            for i, loop, reason in special:
                try:
                    growth = self.advance_front(domain, loop, i)
                    if growth.assignments is None:
                        continue
                    job = Clipped(domain, loops, i, reason, growth, grid_faces(growth.axes, growth.assignments >= 0))
                    clipped.append(job)
                except QuadLayerError as err:
                    raise self.local_error(err, [loop])
            if final:
                # Different parts of the sweep can meet only at a corner.
                # Sample them against the committed sectors first so that
                # the global grid inherits a feasible parity on each part.
                for job in clipped:
                    if job.reason == 'point_contact_continuation':
                        self.build_clipped(job)
                        fixed_point_owners.update(members(job.source))
                clipped = [job for job in clipped if job.reason != 'point_contact_continuation']
                plans.append((prepared, jobs, clipped))
            else:
                if next_size is not None:
                    self.reserve_fronts(prepared, jobs, clipped, next_size)
                for job in clipped:
                    try:
                        self.build_clipped(job)
                    except QuadLayerError as err:
                        raise self.local_error(err, [job.source])
        grids = []
        point_fronts, point_owners = [], set()
        junctions = set(self.point_nodes.values())
        if final and (self.point_nodes or fixed_point_owners):
            if self.point_nodes:
                point_owners = set(chain.from_iterable(self.point_owners.values()))
                point_fronts = [part for face in self.faces() for loop in face.loops
                                for part in front_parts(loop, self.group_ids) if point_owners.intersection(members(part))]
                self.resolve_point_sectors(final_fill=True)
                fixed_point_owners.update(point_owners)
            jobs = [job for _, ordinary_jobs, _ in plans for job in ordinary_jobs]
            clipped = [job for _, _, clipped_jobs in plans for job in clipped_jobs]
            updated, fixed = [], []
            for face in self.faces():
                owners = {o for loop in face.loops for o in members(loop)}
                updated.append((face, [j for j in jobs if members(j.source)[0] in owners],
                                [j for j in clipped if members(j.source)[0] in owners]))
                fixed.extend(part for loop in face.loops for part in front_parts(loop, self.group_ids)
                             if fixed_point_owners.intersection(members(part)))
            grids = self.complete(updated, fixed)
        elif final:
            grids = self.complete(plans, self.sector_fronts)
        else:
            for job in ordinary:
                try:
                    self.ordinary(job)
                except QuadLayerError as err:
                    raise self.local_error(err, [job.source])
        active = []
        chains = [[] for _ in self.records]
        remaining = self.faces()
        fronts = [part for face in remaining for contour in face.loops for part in front_parts(contour, self.group_ids)
                  if not point_owners.intersection(members(part))]
        fronts.extend(point_fronts)
        grouped, point_records = point_front_records(fronts, junctions, self.mesh.nodes[:, :2]) if junctions else (set(), [])
        for i, loop in enumerate(fronts):
            parts = list(split_chains(loop))
            for owner, front_chain in parts:
                chains[owner].append(front_chain)
            if i in grouped:
                continue
            active.append(dict(boundary_indices=members(loop), closed=loop.closed_front,
                               chains=[part.nodes for _, part in parts]))
            if loop.closed_front:
                active[-1]['nodes'] = list(loop.ids)
        active.extend(point_records)
        for record, segments in zip(self.records, chains):
            record["clipped"] = not (len(segments) == 1 and segments[0].closed)
            record["active_chain_count"] = len(segments)
            check_element_limit(record['added_elements'], 1_000_000,
                                stage='layer_construction', layer_index=index)
        self.active.append(active)
        if grids:
            anchors = {tuple(p): i for face in remaining for loop in face.loops
                       for p, i in zip(loop.xy, loop.ids) if i is not None}
            for grid, interfaces in grids:
                self.mesh, _ = attach(self.mesh, grid, anchors | interfaces.node_ids,
                                      rounding_scale=self.size if point_owners or self.point_bands else None)
        self.initial_repairs = None
        return chains, self.records
