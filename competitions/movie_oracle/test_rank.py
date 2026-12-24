"""Small independent checks for MAP@3, top-five export and split discipline."""
from itertools import permutations
import unittest

import numpy as np

from ensemble import correlated_rank, paired_delta
from common import ap3, rank, split, extra_folds
from fusion import blend, rerank
from train import expected_ap_rank


class RankingTest(unittest.TestCase):
    def test_examples(self):
        y = np.array([[1, 0, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]])
        p = np.array([[0, 1, 2], [1, 2, 0], [1, 2, 3], [0, 2, 1]])
        np.testing.assert_allclose(ap3(y, p), [5 / 9, 1 / 3, 1, 5 / 6])
        with self.assertRaises(AssertionError):
            ap3(y[:1], np.array([[0, 0, 1]]))

    def test_expected_gain_matches_brute_force(self):
        # A discrete distribution of possible true movie genre sets.
        rng = np.random.default_rng(42)
        y = (rng.random((40, 8)) < .3).astype(float)
        y = y[y.sum(1) > 0]
        den = np.minimum(y.sum(1), 3)
        marginal = (y / den[:, None]).mean(0)[None, :]
        pair = ((y / den[:, None]).T @ y / len(y))[None, :, :]
        top = rank(expected_ap_rank(marginal, pair, marginal))
        self.assertEqual(len(set(top[0])), 5)
        achieved = ap3(y, np.tile(top, (len(y), 1))).mean()
        exhaustive = max(ap3(y, np.tile(p, (len(y), 1))).mean() for p in permutations(range(8), 3))
        self.assertAlmostEqual(achieved, exhaustive)

    def test_cooccurrence_rank(self):
        rng = np.random.default_rng(42)
        y = (rng.random((60, 12)) < .4).astype(float)
        p = rng.random((18, 12))
        independent = rank(correlated_rank(p, y, strength=0.))
        np.testing.assert_array_equal(independent, rank(p))
        adjusted = rank(correlated_rank(p, y))
        self.assertTrue(all(len(set(row)) == 5 for row in adjusted))
        self.assertTrue(all(set(row[:3]) <= set(np.argsort(-s)[:8])
                            for row, s in zip(adjusted, p)))
        for row, scores in zip(adjusted, p):
            rest = [i for i in np.argsort(-scores) if i not in row[:3]]
            self.assertEqual(list(row[3:]), rest[:2])

    def test_paired_check(self):
        result = paired_delta(np.array([1., -.5, .25, .25]), np.array([4,4,8,7]))
        self.assertEqual(result["bootstrap_95"], [.25, .25])
        self.assertEqual(result["improved"], 3)
        self.assertEqual(result["worse"], 1)

    def test_fresh_groups(self):
        g = np.repeat(np.arange(100), 2)
        original, tune, holdout = split(g)
        folds = extra_folds(g)
        checks = np.concatenate([te for _,te in folds.values()])
        self.assertEqual(len(checks), len(set(checks)))
        self.assertTrue(set(checks) == set(original))
        self.assertFalse(set(g[checks]) & set(g[np.r_[tune,holdout]]))
        for tr, va in folds.values():
            self.assertFalse(set(g[tr]) & set(g[va]))
            self.assertEqual(len(tr)+len(va),len(g))

    def test_pair_residual(self):
        from ensemble import pair_moments
        rng = np.random.default_rng(92)
        p = rng.random((40, 22))
        target = (rng.random((128,22)) < .15).astype(float)
        j = pair_moments(p, target)
        np.testing.assert_array_equal(rerank(p,p,j,target), correlated_rank(p,target))
        np.testing.assert_array_equal(rerank(p,p,j.transpose(0,2,1),target), correlated_rank(p,target))

    def test_blend(self):
        scores = {"before":np.array([.1,.9]), "after":np.array([.5,.5])}
        np.testing.assert_allclose(blend(scores,{"before":.25,"after":.75}),[.4,.6])
        with self.assertRaises(ValueError):
            blend(scores,{"before":1.1,"after":-.1})

    def test_equal_scores_and_groups(self):
        self.assertEqual(rank(np.zeros((1, 22)))[0].tolist(), list(range(5)))
        g = np.array([4, 2, 3, 4, 2, 7, 9, 0, 5, 8, 11, 12])
        a, b, c = split(g)
        self.assertEqual(sorted(np.r_[a,b,c].tolist()), list(range(len(g))))
        self.assertFalse(set(g[a]) & set(g[b]))
        self.assertFalse(set(g[c]) & set(g[np.r_[a,b]]))


if __name__ == "__main__":
    unittest.main()
