#!/usr/bin/env python3
"""DecisionTreeRegressor versus sklearn's best squared-error splitter."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_regression
from sklearn.tree import DecisionTreeRegressor as SkTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.tree as ing_tree


class TestDecisionTreeRegressor(unittest.TestCase):
    def test_mse_tree_matches_sklearn(self):
        features, target = make_regression(n_samples=80, n_features=4, noise=0.2, random_state=0)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_tree.DecisionTreeRegressor(random_state=0).fit(features, target)
        expected = SkTree(random_state=0).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=0, atol=1e-8)
        query, _ = make_regression(n_samples=20, n_features=4, noise=0.2, random_state=1)
        query = np.asarray(query, dtype=float)
        np.testing.assert_allclose(actual.predict(query), expected.predict(query), rtol=0, atol=1e-8)

    def test_limited_depth_matches_sklearn(self):
        features, target = make_regression(n_samples=60, n_features=5, noise=0.4, random_state=2)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_tree.DecisionTreeRegressor(max_depth=3, min_samples_leaf=2, random_state=4).fit(features, target)
        expected = SkTree(max_depth=3, min_samples_leaf=2, random_state=4).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=0, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
