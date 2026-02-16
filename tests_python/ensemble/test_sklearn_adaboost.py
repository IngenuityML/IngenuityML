#!/usr/bin/env python3
"""AdaBoost versus sklearn's discrete SAMME weighting."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification
from sklearn.datasets import make_regression
from sklearn.ensemble import AdaBoostClassifier as SkAda
from sklearn.ensemble import AdaBoostRegressor as SkAdaRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.adaboost as ing_ada


class TestAdaBoostClassifier(unittest.TestCase):
    def test_binary_matches_sklearn(self):
        features, target = make_classification(
            n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=0
        )
        features = np.asarray(features, dtype=float)
        actual = ing_ada.AdaBoostClassifier(n_estimators=8, learning_rate=1.0, random_state=1).fit(features, target)
        expected = SkAda(n_estimators=8, learning_rate=1.0, random_state=1).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-8)

    def test_multiclass_matches_sklearn(self):
        features, target = make_classification(
            n_samples=90, n_features=5, n_informative=4, n_redundant=0, n_classes=3, random_state=2
        )
        features = np.asarray(features, dtype=float)
        actual = ing_ada.AdaBoostClassifier(n_estimators=6, learning_rate=0.8, random_state=3).fit(features, target)
        expected = SkAda(n_estimators=6, learning_rate=0.8, random_state=3).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-8)


class TestAdaBoostRegressor(unittest.TestCase):
    def test_linear_loss_matches_sklearn(self):
        features, target = make_regression(n_samples=60, n_features=4, noise=0.3, random_state=0)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_ada.AdaBoostRegressor(n_estimators=5, learning_rate=1.0, random_state=1).fit(features, target)
        expected = SkAdaRegressor(n_estimators=5, learning_rate=1.0, random_state=1).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=0, atol=1e-8)

    def test_square_loss_matches_sklearn(self):
        features, target = make_regression(n_samples=50, n_features=3, noise=0.2, random_state=4)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_ada.AdaBoostRegressor(n_estimators=4, learning_rate=0.8, loss="square", random_state=2).fit(
            features, target
        )
        expected = SkAdaRegressor(n_estimators=4, learning_rate=0.8, loss="square", random_state=2).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=0, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
