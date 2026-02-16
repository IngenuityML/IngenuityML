#!/usr/bin/env python3
"""RandomForestClassifier versus sklearn's bootstrap and feature draws."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier as SkForest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.ensemble as ing_ensemble


class TestRandomForestClassifier(unittest.TestCase):
    def test_bootstrap_forest_matches_sklearn(self):
        features, target = make_classification(
            n_samples=80, n_features=6, n_informative=4, n_redundant=0, random_state=0
        )
        features = np.asarray(features, dtype=float)
        actual = ing_ensemble.RandomForestClassifier(
            n_estimators=5, max_depth=4, max_features=3, random_state=1
        ).fit(features, target)
        expected = SkForest(
            n_estimators=5, max_depth=4, max_features=3, random_state=1
        ).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-12)

    def test_sqrt_features_match_sklearn(self):
        features, target = make_classification(
            n_samples=60, n_features=4, n_informative=3, n_redundant=0, n_classes=3, random_state=2
        )
        features = np.asarray(features, dtype=float)
        actual = ing_ensemble.RandomForestClassifier(n_estimators=4, max_depth=3, random_state=7).fit(features, target)
        expected = SkForest(n_estimators=4, max_depth=3, random_state=7).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
