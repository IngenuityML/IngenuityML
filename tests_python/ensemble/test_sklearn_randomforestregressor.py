#!/usr/bin/env python3
"""RandomForestRegressor versus sklearn's bootstrap and feature draws."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor as SkForest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.ensemble as ing_ensemble


class TestRandomForestRegressor(unittest.TestCase):
    def test_bootstrap_forest_matches_sklearn(self):
        features, target = make_regression(n_samples=70, n_features=5, noise=0.3, random_state=0)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_ensemble.RandomForestRegressor(
            n_estimators=4, max_depth=4, max_features=2, random_state=1
        ).fit(features, target)
        expected = SkForest(
            n_estimators=4, max_depth=4, max_features=2, random_state=1
        ).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=0, atol=1e-6)

    def test_default_features_match_sklearn(self):
        features, target = make_regression(n_samples=50, n_features=3, noise=0.1, random_state=3)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_ensemble.RandomForestRegressor(n_estimators=3, max_depth=3, random_state=5).fit(features, target)
        expected = SkForest(n_estimators=3, max_depth=3, random_state=5).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
