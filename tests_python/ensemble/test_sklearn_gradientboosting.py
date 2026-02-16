#!/usr/bin/env python3
"""GradientBoostingRegressor versus sklearn's squared-error stages."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_regression
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier as SkBoostClassifier
from sklearn.ensemble import GradientBoostingRegressor as SkBoost

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.gradient_boosting as ing_boost


class TestGradientBoostingRegressor(unittest.TestCase):
    def test_squared_error_matches_sklearn(self):
        features, target = make_regression(n_samples=60, n_features=4, noise=0.4, random_state=0)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_boost.GradientBoostingRegressor(
            n_estimators=5, learning_rate=0.1, max_depth=3, random_state=1
        ).fit(features, target)
        expected = SkBoost(n_estimators=5, learning_rate=0.1, max_depth=3, random_state=1).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=0, atol=1e-8)
        query, _ = make_regression(n_samples=15, n_features=4, noise=0.4, random_state=2)
        query = np.asarray(query, dtype=float)
        np.testing.assert_allclose(actual.predict(query), expected.predict(query), rtol=0, atol=1e-8)


class TestGradientBoostingClassifier(unittest.TestCase):
    def test_binary_matches_sklearn(self):
        features, target = make_classification(
            n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=0
        )
        features = np.asarray(features, dtype=float)
        actual = ing_boost.GradientBoostingClassifier(
            n_estimators=5, learning_rate=0.1, max_depth=2, random_state=1
        ).fit(features, target)
        expected = SkBoostClassifier(
            n_estimators=5, learning_rate=0.1, max_depth=2, random_state=1
        ).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-8)

    def test_multiclass_matches_sklearn(self):
        features, target = make_classification(
            n_samples=90, n_features=5, n_informative=4, n_redundant=0, n_classes=3, random_state=2
        )
        features = np.asarray(features, dtype=float)
        actual = ing_boost.GradientBoostingClassifier(
            n_estimators=4, learning_rate=0.1, max_depth=2, random_state=3
        ).fit(features, target)
        expected = SkBoostClassifier(
            n_estimators=4, learning_rate=0.1, max_depth=2, random_state=3
        ).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
