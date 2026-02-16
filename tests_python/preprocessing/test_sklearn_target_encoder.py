#!/usr/bin/env python3
"""TargetEncoder versus sklearn for continuous targets and an unshuffled KFold."""

import os
import sys
import unittest

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder as SkTargetEncoder

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.preprocessing as ing_pre


class TestTargetEncoder(unittest.TestCase):
    def test_fit_encodings_and_transform_match_sklearn(self):
        rng = np.random.RandomState(0)
        categories = rng.randint(0, 4, size=(60, 2)).astype(float)
        target = 3.0 * categories[:, 0] - categories[:, 1] + rng.randn(60)
        ing = ing_pre.TargetEncoder(smooth=10.0, cv=4)
        sk = SkTargetEncoder(smooth=10.0, target_type="continuous", cv=KFold(n_splits=4, shuffle=False))
        ing.fit(categories, target)
        sk.fit(categories, target)
        self.assertAlmostEqual(float(ing.target_mean()), float(sk.target_mean_), places=12)
        for feature in range(categories.shape[1]):
            np.testing.assert_allclose(ing.encodings()[feature], sk.encodings_[feature], atol=1e-12)
        held_out = np.array([[0.0, 9.0], [3.0, 1.0], [8.0, 2.0]])
        np.testing.assert_allclose(ing.transform(held_out), sk.transform(held_out), atol=1e-12)

    def test_fit_transform_cross_fit_matches_sklearn(self):
        rng = np.random.RandomState(1)
        categories = rng.randint(0, 5, size=(40, 1)).astype(float)
        target = np.where(categories[:, 0] < 2, 1.0, 5.0) + rng.randn(40) * 0.1
        ing = ing_pre.TargetEncoder(smooth=1.0, cv=5).fit_transform(categories, target)
        sk = SkTargetEncoder(
            smooth=1.0, target_type="continuous", cv=KFold(n_splits=5, shuffle=False)
        ).fit_transform(categories, target)
        np.testing.assert_allclose(ing, sk, atol=1e-12)

    def test_auto_smooth_matches_sklearn(self):
        rng = np.random.RandomState(2)
        categories = rng.randint(0, 3, size=(50, 1)).astype(float)
        target = categories[:, 0] * 4.0 + rng.randn(50)
        ing = ing_pre.TargetEncoder(auto_smooth=True).fit(categories, target)
        sk = SkTargetEncoder(smooth="auto", target_type="continuous", cv=KFold(n_splits=5, shuffle=False)).fit(
            categories, target
        )
        np.testing.assert_allclose(ing.encodings()[0], sk.encodings_[0], atol=1e-12)

    def test_shuffled_cross_fit_matches_sklearn(self):
        rng = np.random.RandomState(3)
        categories = rng.randint(0, 4, size=(48, 2)).astype(float)
        target = categories[:, 0] - 2.0 * categories[:, 1] + rng.randn(48) * 0.2
        ing = ing_pre.TargetEncoder(smooth=5.0, cv=4, shuffle=True, random_state=7).fit_transform(categories, target)
        sk = SkTargetEncoder(
            smooth=5.0, target_type="continuous", cv=4, shuffle=True, random_state=7
        ).fit_transform(categories, target)
        np.testing.assert_allclose(ing, sk, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
