#!/usr/bin/env python3
"""ExtraTreeClassifier versus sklearn's random splitter."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.tree import ExtraTreeClassifier as SkExtraTree
from sklearn.tree import ExtraTreeRegressor as SkExtraTreeRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.tree as ing_tree


class TestExtraTreeClassifier(unittest.TestCase):
    def test_blobs_match_sklearn(self):
        features, target = make_classification(
            n_samples=80,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            n_clusters_per_class=1,
            random_state=0,
        )
        features = np.asarray(features, dtype=float)
        actual = ing_tree.ExtraTreeClassifier(max_features=2, random_state=0).fit(features, target)
        expected = SkExtraTree(max_features=2, random_state=0).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=0)
        query, _ = make_classification(
            n_samples=25,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            n_clusters_per_class=1,
            random_state=1,
        )
        query = np.asarray(query, dtype=float)
        np.testing.assert_array_equal(actual.predict(query), expected.predict(query))
        np.testing.assert_allclose(actual.predict_proba(query), expected.predict_proba(query), atol=0)

    def test_sqrt_features_and_depth_match_sklearn(self):
        features, target = make_classification(
            n_samples=60, n_features=6, n_informative=4, n_redundant=0, random_state=2
        )
        features = np.asarray(features, dtype=float)
        actual = ing_tree.ExtraTreeClassifier(max_depth=3, random_state=4).fit(features, target)
        expected = SkExtraTree(max_depth=3, max_features="sqrt", random_state=4).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=0)


class TestExtraTreeRegressor(unittest.TestCase):
    def test_regression_matches_sklearn(self):
        features, target = make_regression(n_samples=70, n_features=4, noise=0.2, random_state=0)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_tree.ExtraTreeRegressor(max_features=3, random_state=1).fit(features, target)
        expected = SkExtraTreeRegressor(max_features=3, random_state=1).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=1e-10, atol=1e-10)
        query, _ = make_regression(n_samples=20, n_features=4, noise=0.2, random_state=3)
        query = np.asarray(query, dtype=float)
        np.testing.assert_allclose(actual.predict(query), expected.predict(query), rtol=1e-10, atol=1e-10)

    def test_default_uses_every_feature(self):
        features, target = make_regression(n_samples=40, n_features=5, noise=0.1, random_state=5)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_tree.ExtraTreeRegressor(max_depth=4, random_state=2).fit(features, target)
        expected = SkExtraTreeRegressor(max_depth=4, random_state=2).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
