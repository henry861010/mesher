"""Plan source repairs and front contact before constructing a full layer."""

from dataclasses import dataclass

import numpy as np

from ..generators._canonical import canonical_geometry
from ..model import Mesh2D
from ._full_geometry import complement_domains, full_expand_size, validate_fronts
from ._growth_space import GrowthSpace
from .layer._pattern_index import PatternIndex
from .layer._geometry import BoxIndex
from .layer._mesher import _prepare_layer_source, _repair_proposals
from .layer._planning.front import _front, _requests_contact
from .layer._types import QuadLayerError


@dataclass(frozen=True)
class LayerSources:
    """Sources and repair geometry shared by full planning and construction."""

    mesh: Mesh2D
    outlines: list[list[int]]
    prepared: list[dict]
    contact: bool

    @property
    def repairs(self):
        return [data["_repair_diagnostics"] for data in self.prepared]


def _repair_reservations(working, outlines, loops, spaces, size, patterns, ratio, floor, policy,
                         *, joined_oblique=(), joined_owners=(), completed=()):
    """Reserve competing repair proposals before any owner can consume a gap."""
    # Slot mouths and stair caps stay inside their owner's bounding box.
    # Disjoint owners need no second candidate-discovery pass.
    lower = np.asarray([loop.min(axis=0) for loop in loops])
    upper = np.asarray([loop.max(axis=0) for loop in loops])
    boxes = BoxIndex(lower, upper, policy.absolute)
    neighbours = [[int(j) for j in boxes.query(lo, hi)
                   if j != i and spaces[i] is spaces[j]]
                  for i, (lo, hi) in enumerate(zip(lower, upper))]
    features, footprints = [], []
    for owner, outline in enumerate(outlines):
        original, polygons = (None, [])
        if neighbours[owner] and owner not in joined_oblique and owner not in completed:
            original, polygons = _repair_proposals(working, outline, size, patterns, ratio, policy,
                                                   floor, spaces[owner], owner, expand_size=full_expand_size(size),
                                                   geometric_order=owner in joined_owners)
        features.append(original)
        footprints.append(polygons)
    reservations = [[(j, polygon) for j in nearby for polygon in footprints[j]] for nearby in neighbours]
    return features, reservations


def _owner_spaces(topology, loops, *, exact=False):
    spaces = {}
    for domain in complement_domains(topology, loops):
        # A replacement mouth can be oblique even when the original supports
        # were orthogonal. Query its actual edges before choosing a builder.
        space = (GrowthSpace.from_loops(domain, topology.tolerance) if exact
                 else GrowthSpace(domain, topology.tolerance))
        for owner in domain.hole_boundary_indices:
            spaces[owner] = space
        if domain.boundary_index is not None:
            spaces[domain.boundary_index] = space
    return spaces


def _stage_sources(working, outlines, spaces, features, reservations, size, patterns, ratio, floor,
                   policy, *, orthogonal_owners=(), skip_repairs=(), joined_oblique=(), joined_owners=()):
    prepared, repaired = [], []
    for owner, outline in enumerate(outlines):
        try:
            data, _, source = _prepare_layer_source(
                working, outline, size, patterns, ratio, policy,
                min_expand_ratio=floor, expand_size=full_expand_size(size),
                max_added_elements=1_000_000, free_space=spaces[owner], source_owner=owner,
                repair_slots=owner not in skip_repairs and owner not in joined_oblique, geometric_order=owner in joined_owners,
                repair_features=features[owner], reserved_repairs=reservations[owner], defer_blocked=True,
                orthogonal_repairs_only=owner in orthogonal_owners, joined_oblique=owner in joined_oblique)
        except QuadLayerError as error:
            error.context.setdefault("boundary_index", owner)
            raise
        working = data.pop("_source_mesh")
        # Retain the boundary and its plan. Node coordinates and old-edge
        # inventories refer to the entire mesh and are rebuilt on the staged
        # mesh at construction; storing them per boundary is quadratic.
        for key in ("xy", "old_edge_keys", "old_boundary_edge_keys", "_original_data"):
            data.pop(key, None)
        prepared.append(data)
        repaired.append(outline if source is None else list(source.outline))
    return working, repaired, prepared


def _plan_fronts(working, outlines, prepared, topology, spaces):
    if any(data["_repair_diagnostics"]["repair_added_elements"] for data in prepared):
        spaces = _owner_spaces(topology, [working.nodes[o, :2] for o in outlines], exact=True)
    fronts = []
    contact = False
    for owner, data in enumerate(prepared):
        space = spaces[owner]
        data["growth_space"] = space
        try:
            _front(data)
        except QuadLayerError as error:
            if error.code != "topology_change":
                error.context.setdefault("boundary_index", owner)
                raise
            contact = True
        else:
            fronts.append(data["front"] * data["scale"] + data["origin"])
            if data["_repair_diagnostics"].get("blocked_repairs") or _requests_contact(data, space):
                contact = True
    if not contact:
        try:
            validate_fronts(topology, fronts)
        except QuadLayerError as error:
            if error.code != "topology_change":
                raise
            contact = True
    return LayerSources(working, outlines, prepared, contact)


def plan_layer_sources(working, outlines, topology, size, patterns, ratio, floor):
    """Resolve competing repairs on a shared snapshot, then plan the staged fronts."""
    patterns = PatternIndex.of(patterns)
    policy = topology.tolerance
    _, loops, _ = canonical_geometry(topology.outer_outline,
        [working.nodes[o, :2] for o in outlines], patterns.lines, policy, fixed_constraints=True)
    spaces = _owner_spaces(topology, loops)
    features, reservations = _repair_reservations(
        working, outlines, loops, spaces, size, patterns, ratio, floor, policy)
    options = dict(reservations=reservations, size=size, patterns=patterns, ratio=ratio,
                   floor=floor, policy=policy)
    staged = _stage_sources(working, outlines, spaces, features, **options)
    plan = _plan_fronts(*staged, topology, spaces)
    oblique = {i for i, data in enumerate(plan.prepared) if data.get("_oblique_repair")}
    if plan.contact and oblique:
        # Witnesses use the orthogonal snapshot. Each deferred mouth is then
        # reconsidered against the actual obstacles of its own layer.
        staged = _stage_sources(working, outlines, spaces, features, **options, skip_repairs=oblique)
        return LayerSources(*staged, True)
    return plan
