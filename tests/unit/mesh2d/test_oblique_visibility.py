"""A projected cardinal support is only a search envelope for a sloping cap."""
import unittest

import numpy as np

from mesher.mesh2d.adapter._free_faces import Face, Loop
from mesher.mesh2d.adapter._growth_space import GrowthSpace
from mesher.mesh2d.adapter._join_continuation import project_face
from mesher.mesh2d.adapter._join_search import ContactSearch
from mesher.mesh2d.adapter._local_layers import face_domain
from mesher.mesh2d.adapter._oblique_visibility import physical_witnesses
from mesher.mesh2d.adapter.layer._pattern_index import PatternIndex
from mesher.tolerance import GeometryTolerance
from tests.unit.mesh2d.test_full_adaptive_mesh import _rectangle


class SlopingReachTests(unittest.TestCase):
    def contacts(self, bottom, *, left=.3, right=.6, guide=None, lines=(), transpose=False):
        def loop(xy, owner, start):
            xy = np.asarray(xy, dtype=float)
            if transpose:
                xy = xy[::-1, ::-1]
            return Loop(xy, list(range(start, start+len(xy))), [owner]*len(xy))

        first = loop([(0, 0), (0, 2), (4, 3), (4, 0)], 0, 0)
        other = loop(_rectangle(left, bottom, right, bottom+.5)[::-1], 1, 4)
        face = Face(loop(_rectangle(-6., -6., 9., 9.), None, 8), [first, other])
        policy = GeometryTolerance(absolute=1e-6)
        proxy = project_face(face, {frozenset(first.ids)}, policy.absolute, envelope=True)
        domain, actual = face_domain(face, [0, 1])
        _, projected = face_domain(proxy, [0, 1])
        space = GrowthSpace.from_loops(domain, policy)
        guides = list(map(np.asarray, lines)) if guide is None else [np.array([[-.5, guide], [2., guide]])]
        patterns = PatternIndex.of([line[:, ::-1] for line in guides] if transpose else guides)
        search = ContactSearch({'recomputed_fronts': 0})
        hits = search.witnesses(projected, space, 2., patterns, 1.5, 0., policy)
        self.assertIn((0, 1), hits, 'the projection must overestimate reach in this fixture')
        return physical_witnesses(hits, actual, projected, face, 2., patterns, 1.5, 0., policy, space)

    def test_remote_sloping_cap_allows_a_visible_cardinal_clearance(self):
        def loop(points, owner, start):
            return Loop(np.asarray(points), list(range(start, start+4)), [owner]*4)

        remote = loop([(10., 0.), (10., 2.), (14., 3.), (14., 0.)], 2, 8)
        face = Face(loop(_rectangle(-6, -6, 20, 14), None, 12), [
            loop(_rectangle(0, 0, 2, 2)[::-1], 0, 0),
            loop(_rectangle(0, 4, 2, 6)[::-1], 1, 4), remote])
        policy = GeometryTolerance(.001)
        proxy = project_face(face, {frozenset(remote.ids)}, policy.absolute, envelope=True)
        domain, actual = face_domain(face, [0, 1, 2])
        _, projected = face_domain(proxy, [0, 1, 2])
        space = GrowthSpace.from_loops(domain, policy)
        patterns = PatternIndex.of([])
        search = ContactSearch({'recomputed_fronts': 0})
        hits = search.witnesses(projected, space, 1.9995, patterns, 1.5, 0., policy)
        contacts, points = physical_witnesses(hits, actual, projected, face, 1.9995, patterns,
                                              1.5, 0., policy, space)
        self.assertEqual(set(contacts), {(0, 1)})
        self.assertFalse(points)

    def test_real_corner_rechecks_both_supports_for_a_shared_guide_tip(self):
        guides = [[[-1.25, 3.25], [-1.25, 7.]], [[-1.25, 3.25], [-5., 3.25]]]
        reached, tips = self.contacts(4.25, left=-2.75, right=-2.25, lines=guides)
        self.assertIn((0, 1), reached)
        np.testing.assert_allclose(tips[0, 1], [-1.25, 3.25])

    def test_true_support_distinguishes_a_gap_a_tangent_and_positive_overlap(self):
        # The lower target is y=3+x/4. The other miter reaches at most
        # x=1.6, giving the physical, single-point threshold at y=3.4.
        for transpose in (False, True):
            for bottom, visible in ((4.65, False), (4.401, False), (4.4, True), (4.1, True)):
                with self.subTest(bottom=bottom, transpose=transpose):
                    reached, tips = self.contacts(bottom, transpose=transpose)
                    self.assertEqual(bool(reached), visible)
                    self.assertFalse(tips, 'a side interior is not the shared tip of two convex corners')
                    if bottom == 4.4:
                        point = reached[0, 1][0][0]
                        np.testing.assert_allclose(point, [3.4, 1.6] if transpose else [1.6, 3.4])

    def test_a_guide_must_be_within_reach_from_the_real_edge(self):
        # At x=1.6 the source is y=2.4. The guide at 3.91 exceeds
        # expand_ratio*expand_size=1.5 everywhere that the other miter can reach.
        for guide, reachable in ((3.91, False), (3.8, True)):
            with self.subTest(guide=guide):
                reached, tips = self.contacts(4.65, guide=guide)
                self.assertEqual(bool(reached), reachable)
                self.assertFalse(tips)
                if reached:
                    self.assertTrue(all(abs(p[1]-guide) <= 1e-12 for p, _, _ in reached[0, 1]))

    def test_two_true_miter_tips_still_have_one_point(self):
        reached, tips = self.contacts(5., left=6., right=6.5)
        self.assertIn((0, 1), reached)
        np.testing.assert_allclose(tips[0, 1], [5., 4.])
