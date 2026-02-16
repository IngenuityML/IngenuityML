#!/usr/bin/env python3
"""Histogram gradient boosting versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as SkHistClassifier
from sklearn.ensemble import HistGradientBoostingRegressor as SkHist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.gradient_boosting as ing_ensemble


class TestHistGradientBoosting(unittest.TestCase):
    def test_squared_error_predictions_match_sklearn(self):
        generator = np.random.RandomState(0)
        features = generator.normal(size=(80, 3))
        target = features @ np.array([1.4, -0.7, 0.4]) + 0.05 * generator.normal(size=80)
        reference = SkHist(
            loss="squared_error",
            learning_rate=0.1,
            max_iter=6,
            max_leaf_nodes=6,
            max_depth=None,
            min_samples_leaf=5,
            l2_regularization=0.0,
            max_bins=16,
            early_stopping=False,
            random_state=0,
        )
        reference.fit(features, target)
        model = ing_ensemble.HistGradientBoostingRegressor(
            max_iter=6,
            learning_rate=0.1,
            max_depth=-1,
            min_samples_leaf=5,
            max_leaf_nodes=6,
            max_bins=16,
            l2_regularization=0.0,
        )
        model.fit(features, target)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-5)

    def test_binary_log_loss_matches_sklearn(self):
        generator = np.random.RandomState(0)
        features = generator.normal(size=(80, 3))
        target = (features @ np.array([1.4, -0.7, 0.4]) > 0).astype(np.float64)
        reference = SkHistClassifier(
            loss="log_loss",
            learning_rate=0.1,
            max_iter=6,
            max_leaf_nodes=6,
            max_depth=None,
            min_samples_leaf=5,
            l2_regularization=0.0,
            max_bins=16,
            early_stopping=False,
            random_state=0,
        )
        reference.fit(features, target)
        model = ing_ensemble.HistGradientBoostingClassifier(
            max_iter=6,
            learning_rate=0.1,
            max_depth=-1,
            min_samples_leaf=5,
            max_leaf_nodes=6,
            max_bins=16,
            l2_regularization=0.0,
        )
        model.fit(features, target)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-5)
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-5)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_multiclass_log_loss_matches_sklearn(self):
        generator = np.random.RandomState(1)
        features = generator.normal(size=(90, 3))
        scores = features @ np.array([[1.2, -0.4, 0.2], [0.3, 0.9, -0.6], [-0.5, 0.1, 1.1]])
        target = scores.argmax(axis=1).astype(np.float64)
        reference = SkHistClassifier(
            loss="log_loss",
            learning_rate=0.1,
            max_iter=4,
            max_leaf_nodes=6,
            max_depth=None,
            min_samples_leaf=5,
            l2_regularization=0.0,
            max_bins=16,
            early_stopping=False,
            random_state=0,
        )
        reference.fit(features, target)
        model = ing_ensemble.HistGradientBoostingClassifier(
            max_iter=4,
            learning_rate=0.1,
            max_depth=-1,
            min_samples_leaf=5,
            max_leaf_nodes=6,
            max_bins=16,
            l2_regularization=0.0,
        )
        model.fit(features, target)
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-5)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_early_stopping_regression_matches_sklearn(self):
        generator = np.random.RandomState(2)
        features = generator.normal(size=(70, 3))
        target = features @ np.array([0.4, -0.2, 0.1]) + 0.8 * generator.normal(size=70)
        reference = SkHist(
            loss="squared_error",
            learning_rate=0.2,
            max_iter=20,
            max_leaf_nodes=4,
            max_depth=None,
            min_samples_leaf=5,
            l2_regularization=0.0,
            max_bins=12,
            early_stopping=True,
            validation_fraction=0.2,
            n_iter_no_change=3,
            tol=1e-7,
            random_state=5,
        )
        reference.fit(features, target)
        model = ing_ensemble.HistGradientBoostingRegressor(
            max_iter=20,
            learning_rate=0.2,
            max_depth=-1,
            min_samples_leaf=5,
            max_leaf_nodes=4,
            max_bins=12,
            l2_regularization=0.0,
            early_stopping=True,
            validation_fraction=0.2,
            n_iter_no_change=3,
            tol=1e-7,
            random_state=5,
        )
        model.fit(features, target)
        self.assertLess(reference.n_iter_, reference.max_iter)
        self.assertEqual(model.n_iter(), reference.n_iter_)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-5)

    def test_early_stopping_classifier_matches_sklearn(self):
        generator = np.random.RandomState(3)
        features = generator.normal(size=(80, 3))
        target = (features @ np.array([0.6, -0.3, 0.2]) > 0).astype(np.float64)
        reference = SkHistClassifier(
            loss="log_loss",
            learning_rate=0.3,
            max_iter=8,
            max_leaf_nodes=4,
            max_depth=None,
            min_samples_leaf=4,
            l2_regularization=0.0,
            max_bins=12,
            early_stopping=True,
            validation_fraction=0.25,
            n_iter_no_change=1,
            tol=0.1,
            random_state=6,
        )
        reference.fit(features, target)
        model = ing_ensemble.HistGradientBoostingClassifier(
            max_iter=8,
            learning_rate=0.3,
            max_depth=-1,
            min_samples_leaf=4,
            max_leaf_nodes=4,
            max_bins=12,
            l2_regularization=0.0,
            early_stopping=True,
            validation_fraction=0.25,
            n_iter_no_change=1,
            tol=0.1,
            random_state=6,
        )
        model.fit(features, target)
        self.assertLess(reference.n_iter_, reference.max_iter)
        self.assertEqual(model.n_iter(), reference.n_iter_)
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-5)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_accuracy_scoring_matches_sklearn(self):
        generator = np.random.RandomState(4)
        features = generator.normal(size=(90, 3))
        target = (features @ np.array([0.5, -0.4, 0.15]) > 0).astype(np.float64)
        shared = dict(
            learning_rate=0.3,
            max_iter=6,
            max_leaf_nodes=4,
            min_samples_leaf=4,
            l2_regularization=0.0,
            max_bins=12,
            early_stopping=True,
            validation_fraction=0.25,
            n_iter_no_change=1,
            tol=0.0,
            random_state=7,
            scoring="accuracy",
        )
        reference = SkHistClassifier(loss="log_loss", max_depth=None, **shared)
        reference.fit(features, target)
        model = ing_ensemble.HistGradientBoostingClassifier(max_depth=-1, **shared)
        model.fit(features, target)
        self.assertLess(reference.n_iter_, reference.max_iter)
        self.assertEqual(model.n_iter(), reference.n_iter_)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-5)

    def test_neg_mean_squared_error_scoring_matches_sklearn(self):
        generator = np.random.RandomState(5)
        features = generator.normal(size=(70, 3))
        target = features @ np.array([0.4, -0.2, 0.1]) + 0.8 * generator.normal(size=70)
        shared = dict(
            learning_rate=0.2,
            max_iter=12,
            max_leaf_nodes=4,
            min_samples_leaf=5,
            l2_regularization=0.0,
            max_bins=12,
            early_stopping=True,
            validation_fraction=0.2,
            n_iter_no_change=2,
            tol=1e-4,
            random_state=8,
            scoring="neg_mean_squared_error",
        )
        reference = SkHist(loss="squared_error", max_depth=None, **shared)
        reference.fit(features, target)
        model = ing_ensemble.HistGradientBoostingRegressor(max_depth=-1, **shared)
        model.fit(features, target)
        self.assertLess(reference.n_iter_, reference.max_iter)
        self.assertEqual(model.n_iter(), reference.n_iter_)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
