#!/usr/bin/env python3
"""ExtraTrees forests versus sklearn, including bootstrap weights."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import ExtraTreesClassifier as SkClassifier
from sklearn.ensemble import ExtraTreesRegressor as SkRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.ensemble as ing_ensemble


class TestExtraTrees(unittest.TestCase):
    def test_classifier_matches_sklearn(self):
        features, target = make_classification(
            n_samples=60, n_features=4, n_informative=3, n_redundant=0, random_state=0
        )
        features = np.asarray(features, dtype=float)
        actual = ing_ensemble.ExtraTreesClassifier(n_estimators=5, max_features=2, random_state=0).fit(features, target)
        expected = SkClassifier(n_estimators=5, max_features=2, random_state=0).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-12)

    def test_classifier_bootstrap_matches_sklearn(self):
        features, target = make_classification(
            n_samples=50, n_features=4, n_informative=3, n_redundant=0, n_classes=3, random_state=1
        )
        features = np.asarray(features, dtype=float)
        actual = ing_ensemble.ExtraTreesClassifier(
            n_estimators=4, max_features=2, bootstrap=True, random_state=2
        ).fit(features, target)
        expected = SkClassifier(n_estimators=4, max_features=2, bootstrap=True, random_state=2).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-12)

    def test_regressor_matches_sklearn(self):
        features, target = make_regression(n_samples=50, n_features=3, noise=0.1, random_state=0)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_ensemble.ExtraTreesRegressor(n_estimators=4, max_features=2, random_state=1).fit(features, target)
        expected = SkRegressor(n_estimators=4, max_features=2, random_state=1).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=1e-10, atol=1e-10)

    def test_regressor_bootstrap_matches_sklearn(self):
        features, target = make_regression(n_samples=40, n_features=3, noise=0.2, random_state=4)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_ensemble.ExtraTreesRegressor(
            n_estimators=4, max_features=2, bootstrap=True, random_state=3
        ).fit(features, target)
        expected = SkRegressor(n_estimators=4, max_features=2, bootstrap=True, random_state=3).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
