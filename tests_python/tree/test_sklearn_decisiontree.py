#!/usr/bin/env python3
"""DecisionTreeClassifier versus sklearn's best splitter."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier as SkTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.tree as ing_tree


class TestDecisionTreeClassifier(unittest.TestCase):
    def test_gini_tree_matches_sklearn(self):
        features, target = make_classification(
            n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=0
        )
        features = np.asarray(features, dtype=float)
        actual = ing_tree.DecisionTreeClassifier(random_state=0).fit(features, target)
        expected = SkTree(random_state=0).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=0)
        query, _ = make_classification(
            n_samples=20, n_features=4, n_informative=3, n_redundant=0, random_state=1
        )
        query = np.asarray(query, dtype=float)
        np.testing.assert_array_equal(actual.predict(query), expected.predict(query))
        np.testing.assert_allclose(actual.predict_proba(query), expected.predict_proba(query), atol=0)

    def test_limited_depth_matches_sklearn(self):
        features, target = make_classification(
            n_samples=60, n_features=5, n_informative=4, n_redundant=0, n_classes=3, random_state=2
        )
        features = np.asarray(features, dtype=float)
        actual = ing_tree.DecisionTreeClassifier(max_depth=3, min_samples_leaf=2, random_state=4).fit(features, target)
        expected = SkTree(max_depth=3, min_samples_leaf=2, random_state=4).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=0)


if __name__ == "__main__":
    unittest.main()
