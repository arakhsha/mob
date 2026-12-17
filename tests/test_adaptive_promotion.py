"""Characterize a one-place promotion with adaptive and fixed bootstrap sizes."""
import unittest
import numpy as np
from mob.algorithms import _bootstrap_bestofn_dist, mob_adaptive_m
class TestAdaptivePromotion(unittest.TestCase):
    def test_promoting_one_a_changes_the_selected_size(self):
        answers = np.array(list("ABBBACBA"))
        before = np.arange(1, 9, dtype=float)
        after = before.copy()
        after[4] = 6.5
        def adaptive(rewards):
            i, m = mob_adaptive_m(answers, rewards, return_m_value=True)
            return answers[i], m
        self.assertEqual(adaptive(before), ("A", 4))
        self.assertEqual(adaptive(after), ("B", 2))
        for m, expected in ((4, "A"), (2, "B")):
            with self.subTest(m=m):
                for rewards in (before, after):
                    mass, labels = _bootstrap_bestofn_dist(answers, rewards, m)
                    self.assertEqual(labels[mass.argmax()], expected)
                    self.assertEqual(np.count_nonzero(mass == mass.max()), 1)
