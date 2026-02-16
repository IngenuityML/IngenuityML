#!/usr/bin/env python3
"""Bagging versus sklearn using extremely randomized trees."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import BaggingClassifier as SkBaggingClassifier
from sklearn.ensemble import BaggingRegressor as SkBaggingRegressor
from sklearn.tree import ExtraTreeClassifier as SkExtraTree
from sklearn.tree import ExtraTreeRegressor as SkExtraTreeRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.ensemble as ing_ensemble
import ingenuityml.tree as ing_tree


class TestBagging(unittest.TestCase):
    def test_classifier_matches_sklearn(self):
        features, target = make_classification(
            n_samples=50, n_features=4, n_informative=3, n_redundant=0, random_state=0
        )
        features = np.asarray(features, dtype=float)
        actual = ing_ensemble.BaggingClassifier(
            ing_tree.ExtraTreeClassifier(max_features=3), n_estimators=4, random_state=1
        ).fit(features, target)
        expected = SkBaggingClassifier(
            estimator=SkExtraTree(max_features=3), n_estimators=4, random_state=1
        ).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-12)

    def test_regressor_matches_sklearn(self):
        features, target = make_regression(n_samples=40, n_features=3, noise=0.1, random_state=2)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_ensemble.BaggingRegressor(
            ing_tree.ExtraTreeRegressor(max_features=2), n_estimators=4, random_state=3
        ).fit(features, target)
        expected = SkBaggingRegressor(
            estimator=SkExtraTreeRegressor(max_features=2), n_estimators=4, random_state=3
        ).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
