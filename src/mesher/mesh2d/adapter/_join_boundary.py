"""Weld a proposed patch into existing boundary cycles without copying cells."""
from __future__ import annotations

import numpy as np

from ._free_faces import key, pairs
from .layer._types import QuadLayerError


class JoinBoundary:
    def __init__(self, outlines):
        self.outlines = outlines
        self.owners = {key(a, b): owner for owner, loop in enumerate(outlines)
                       for a, b in pairs(list(map(int, loop)))}

    def splice(self, boundary, lip_edges):
        """Walk directed boundary successors, crossing twins on the two lips."""
        try:
            changed = {self.owners[edge] for edge in lip_edges}
        except KeyError as error:
            raise QuadLayerError("a join lip is no longer exposed", code="fixed_boundary_conflict") from error
        material = [list(pairs(list(map(int, self.outlines[i])))) for i in sorted(changed)]
        previous = {edge for loop in material for edge in loop}
        patch = list(pairs(boundary))
        if any(edge in previous for edge in patch):
            patch = list(pairs(boundary[::-1]))
        twins = {e for e in patch if e[::-1] in previous}
        if {key(*edge) for edge in twins} != lip_edges or any(e in previous for e in patch):
            raise QuadLayerError("a join must weld exactly its two lips", code="fixed_boundary_conflict")
        hidden = twins | {e[::-1] for e in twins}
        following = {e: nxt for loop in [*material, patch] for e, nxt in pairs(loop)}
        remaining = following.keys() - hidden
        outlines = [ids for i, ids in enumerate(self.outlines) if i not in changed]
        while remaining:
            start = edge = min(remaining)
            ring = []
            while edge in remaining:
                remaining.remove(edge)
                ring.append(edge[0])
                edge = following[edge]
                while edge in hidden:
                    edge = following[edge[::-1]]
            if edge != start or len(ring) < 3:
                raise QuadLayerError("a join leaves an open boundary", code="invalid_section_boundary")
            outlines.append(np.asarray(ring, dtype=np.int64))
        return sorted(outlines, key=lambda ids: (ids[0], ids[-1]))
