import unittest
from unittest.mock import patch

import numpy as np

from mesher.mesh2d.adapter import _join_search, _merge_patch, generate_full_adaptive_mesh
from mesher.mesh2d.adapter._free_faces import Face, Loop
from mesher.mesh2d.adapter._full_geometry import ComplementDomain
from mesher.mesh2d.adapter._growth_space import GrowthSpace
from mesher.mesh2d.adapter.layer._pattern_index import PatternIndex
from mesher.tolerance import GeometryTolerance
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle


class ContactSearchTests(unittest.TestCase):
    def test_remote_sweeps_are_queried_only_before_the_first_of_two_local_merges(self):
        queries = []
        original = _join_search.ContactSearch.witnesses

        class CountIndex(_join_search.BoxIndex):
            def query(self, lo, hi):
                queries[-1].append(lo[0])
                return super().query(lo, hi)

        def measure(*args):
            queries.append([])
            with patch.object(_join_search, 'BoxIndex', CountIndex):
                return original(*args)

        cells = set.union(*(_block(x, 0) for x in (0, 6, 12, 32, 42)))
        with patch.object(_join_search.ContactSearch, 'witnesses', measure):
            result = generate_full_adaptive_mesh(_cell_mesh(cells, spacing=1.), [2.],
                                                 outer_outline=_rectangle(-4., -4., 50., 12.))
        merges = [event for event in result.diagnostics['contact_events'] if event['kind'] == 'region_merge']
        self.assertEqual(len(merges), 2)
        self.assertTrue(any(x > 29 for x in queries[0]))
        self.assertEqual(len(queries), 3)
        for later in queries[1:]:
            self.assertTrue(later)
            self.assertTrue(all(x < 29 for x in later))

    def test_split_face_rebinds_cached_overlaps_and_rollback_discards_them(self):
        loops = [Loop(_rectangle(x, 0, x + 1, 2)[::-1], list(range(4*i, 4*i+4)), [i]*4)
                 for i, x in enumerate((0, 3, 20, 23))]
        patterns = PatternIndex.of([])
        policy = GeometryTolerance(absolute=1.e-6)

        def space_for(sources):
            domain = ComplementDomain(None, _rectangle(-4, -4, 40, 8), tuple(range(len(sources))),
                                      [loop.xy for loop in sources])
            return GrowthSpace(domain, policy)

        def witnesses(search, sources):
            return search.witnesses(sources, space_for(sources), 2., patterns, 1.5, 0., policy)

        search = _join_search.ContactSearch(dict(recomputed_fronts=0, candidate_pairs=0, candidate_layouts=0))
        search.begin(0)
        original = witnesses(search, loops)
        self.assertEqual(set(original), {(0, 1), (2, 3)})
        lower, upper = np.array([[-4., -4.]]), np.array([[40., 8.]])
        slabs = lower, upper, _join_search.BoxIndex(lower, upper)
        outer = Loop(_rectangle(-4., -4., 40., 8.), list(range(16, 20)), [None]*4)
        with patch.object(search, 'footprint', return_value=slabs):
            exact = search.reachable(None, loops, original, None, space=space_for(loops))
        layouts, _ = search.layouts(Face(outer, loops), loops, exact, None, 1., policy.absolute)
        moved_order = [loops[3], loops[2]]
        with patch.object(_join_search, 'BoxIndex', side_effect=AssertionError('queried an unchanged face')):
            split = witnesses(search, moved_order)
        self.assertEqual(set(split), {(0, 1)})

        def signature(hits):
            return sorted((tuple(lo), tuple(hi), s.side.start, t.side.start, tuple(tol)) for lo, hi, s, t, tol in hits)

        self.assertEqual(signature(split[0, 1]), signature(
            [(lo, hi, t, s, tol) for lo, hi, s, t, tol in original[2, 3]]))
        self.assertTrue(all((s.side.owner, t.side.owner) == (0, 1) for _, _, s, t, _ in split[0, 1]))
        with patch.object(_join_search, 'intersect_sweeps', side_effect=AssertionError('repeated precise overlap')):
            split_exact = search.reachable(None, moved_order, split, None, space=space_for(moved_order))
        self.assertEqual([(tuple(p), s.start, t.start, s.owner, t.owner) for p, s, t in split_exact[0, 1]],
                         [(tuple(p), t.start, s.start, 0, 1) for p, s, t in exact[2, 3]])
        with patch.object(_merge_patch, 'candidates', side_effect=AssertionError('repeated layout search')):
            split_layouts, _ = search.layouts(Face(outer, moved_order), moved_order, split_exact, None, 1., policy.absolute)
        self.assertTrue(split_layouts)
        self.assertEqual([(q.perimeter, q.sources) for q in split_layouts],
                         [(q.perimeter, tuple(3-i for i in q.sources)) for q in layouts if set(q.sources) == {2, 3}])
        search.begin(None)
        search.begin(0)
        moved = Loop(loops[3].xy + (5., 0.), loops[3].ids, loops[3].owners)
        self.assertEqual(witnesses(search, [moved, loops[2]]), {})

    def test_remote_material_does_not_add_local_trials(self):
        outer = _rectangle(-4., -4., 48., 12.)
        pair = _block() | _block(6, 0)
        remote = _block(32, 0) | _block(42, 0)
        stats = []
        for cells in (pair, pair | remote, remote):
            result = generate_full_adaptive_mesh(_cell_mesh(cells, spacing=1.), [2.], outer_outline=outer)
            stats.append(result.diagnostics['join_planning'])
        for metric in ('candidate_pairs', 'candidate_layouts', 'patch_trials'):
            self.assertGreater(stats[0][metric], 0)
            self.assertEqual(stats[0][metric], stats[1][metric])
            self.assertEqual(stats[2][metric], 0)
