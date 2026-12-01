"""Concrete finite-state seam rings must close and optimize the whole layer."""

import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np

from mesher.mesh2d.adapter.layer._construction.sections import seam_states, solve_section_ring
from mesher.mesh2d.adapter.layer._construction.ring import select_patches
from mesher.mesh2d.adapter.layer._types import QuadLayerError


def _ring(count=3):
    sections = [SimpleNamespace(id=i, left_seam=i, right_seam=(i + 1) % count)
                for i in range(count)]
    states = {i: {2: None, 3: None} for i in range(count)}
    return sections, states


def _candidate(error=0.0, quality=1.0, alignment=0.0, angle=0.0):
    return SimpleNamespace(size_error=error, quality=quality, alignment_error=alignment,
                           diagnostics={"max_alignment_angle": angle})


class SectionRingTests(unittest.TestCase):
    def test_budgeted_physical_scores_match_exhaustive_closed_rings(self):
        sections, _ = _ring()
        for section in sections:
            section.kind = "LINE"

        def candidate(angle, shear, jacobian, count):
            return SimpleNamespace(diagnostics={"bridge_score": (angle, shear, -jacobian, count)})

        # Spending cells on the easy first side can prevent the second side
        # from straightening. A cheap but incompatible seam cannot close.
        choices = [
            {(2, 2): [candidate(5., .01, .9, 7), candidate(20., .1, .4, 3)],
             (2, 3): [candidate(0., 0., 1., 1)]},
            {(2, 2): [candidate(70., 2., .9, 3), candidate(25., .2, .3, 8)]},
            {(2, 2): [candidate(12., .1, .8, 2), candidate(12., .2, 1., 1)]},
        ]
        for budget in range(7, 19):
            with self.subTest(budget=budget):
                def score(patches):
                    angles, errors, jacobians, counts = zip(*(p.diagnostics["bridge_score"] for p in patches))
                    return max(angles), sum(errors), max(jacobians), sum(counts)
                legal = (score(p) for p in product(*(row[2, 2] for row in choices)))
                expected = min(key for key in legal if key[-1] <= budget)
                result = select_patches(sections, choices, 7, budget)
                self.assertTrue(all(pair == (2, 2) for pair, _ in result))
                self.assertEqual(score([p for _, p in result]), expected)

    def test_solver_tries_second_initial_state_to_close(self):
        sections, states = _ring()
        options = [{(3, 2): _candidate()}, {(2, 3): _candidate()}, {(3, 3): _candidate()}]
        self.assertEqual(solve_section_ring(sections, states, options),
                         ((3, 2), (2, 3), (3, 3)))

    def test_individually_feasible_sections_can_have_no_closed_assignment(self):
        sections, states = _ring()
        options = [{(2, 3): _candidate(), (3, 2): _candidate()} for _ in sections]
        with self.assertRaises(QuadLayerError) as caught:
            solve_section_ring(sections, states, options)
        self.assertEqual(caught.exception.code, "unmeshable_seam_assignment")
        self.assertEqual(caught.exception.context["section_ids"], [0, 1, 2])

    def test_size_priority_precedes_better_quality(self):
        sections, states = _ring()
        options = [{(2, 2): _candidate(0, 100), (3, 3): _candidate(.01, 1)}
                   for _ in sections]
        self.assertEqual(solve_section_ring(sections, states, options), ((2, 2),) * 3)

    def test_line_alignment_precedes_size_error_after_constraints_are_satisfied(self):
        sections, states = _ring()
        options = [{(2, 2): _candidate(0, 1, alignment=.2),
                    (3, 3): _candidate(.1, 2, alignment=.01)} for _ in sections]
        self.assertEqual(solve_section_ring(sections, states, options), ((3, 3),) * 3)

    def test_use_ordinary_spacing_when_the_ring_can_close_without_a_parity_split(self):
        sections, states = _ring()
        split = _candidate()
        split.diagnostics["parity_split_index"] = 1
        options = [{(2, 2): split, (3, 3): _candidate(error=1, angle=30)}
                   for _ in sections]
        self.assertEqual(solve_section_ring(sections, states, options), ((3, 3),) * 3)

    def test_later_peak_allows_lower_total_error_prefix_to_win(self):
        sections, states = _ring(4)
        options = [
            {(2, 2): _candidate(error=2, angle=5), (2, 3): _candidate(angle=10)},
            {(2, 2): _candidate(), (3, 2): _candidate()},
            {(2, 2): _candidate(angle=20)},
            {(2, 2): _candidate()},
        ]
        self.assertEqual(solve_section_ring(sections, states, options),
                         ((2, 3), (3, 2), (2, 2), (2, 2)))
        options[2] = {(2, 2): _candidate(angle=7)}
        self.assertEqual(solve_section_ring(sections, states, options), ((2, 2),) * 4)

    def test_solver_matches_exhaustive_objective_and_is_deterministic(self):
        sections, states = _ring(4)
        options = []
        for index in range(4):
            options.append({(left, right): _candidate(
                float((left + 2 * right + index) % 3),
                float(1 + (3 * left + right + index) % 5))
                for left, right in product((2, 3), repeat=2)})
        expected = []
        for assignment in product((2, 3), repeat=4):
            path = tuple(zip(assignment, assignment[1:] + assignment[:1]))
            patches = [candidate[pair] for candidate, pair in zip(options, path)]
            expected.append((sum(p.size_error for p in patches), max(p.quality for p in patches)))
        selected = solve_section_ring(sections, states, options)
        patches = [candidate[pair] for candidate, pair in zip(options, selected)]
        self.assertEqual((sum(p.size_error for p in patches), max(p.quality for p in patches)),
                         min(expected))
        self.assertEqual(selected, solve_section_ring(sections, states, options))

    def test_mismatched_seam_identity_is_rejected(self):
        sections, states = _ring()
        sections[1].left_seam = 99
        with self.assertRaises(QuadLayerError) as caught:
            solve_section_ring(sections, states, [{}] * 3)
        self.assertEqual(caught.exception.code, "unmeshable_section_layout")

    def test_pattern_kink_has_three_and_four_node_canonical_states(self):
        points = np.array([[0., 0], [0, 2], [1, 2]])
        seam = SimpleNamespace(id=4, points=points)
        states = seam_states(seam, 1e-10)
        self.assertEqual(set(states), {3, 4})
        np.testing.assert_array_equal(states[3][:, :2], points)
        np.testing.assert_array_equal(states[4][:, :2], [[0, 0], [0, 1], [0, 2], [1, 2]])
        self.assertTrue(np.all(states[4][:, 2] == 0))


if __name__ == "__main__":
    unittest.main()
