#!/usr/bin/env python3
"""LinearSVC dual coordinate descent versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.svm import LinearSVC as SkLinearSVC
from sklearn.svm import LinearSVR as SkLinearSVR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.svm as ing_svm


def separable_points():
    generator = np.random.RandomState(0)
    features = generator.normal(size=(40, 4))
    labels = np.where(features[:, 0] + 0.3 * features[:, 1] > 0.0, 1, 0)
    return features, labels


def three_class_points():
    generator = np.random.RandomState(1)
    features = generator.normal(size=(60, 3))
    labels = np.zeros(60, dtype=int)
    labels[20:40] = 1
    labels[40:] = 2
    features[:20] += np.array([2.0, 0.0, 0.0])
    features[20:40] += np.array([0.0, 2.0, 0.0])
    features[40:] += np.array([0.0, 0.0, 2.0])
    return features, labels


class TestLinearSVC(unittest.TestCase):
    def test_squared_hinge_matches_sklearn(self):
        features, labels = separable_points()
        reference = SkLinearSVC(
            C=1.0, loss="squared_hinge", dual=True, fit_intercept=True, tol=1e-4, max_iter=1000, random_state=0
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1000, random_state=0, tol=1e-4, fit_intercept=True, loss="squared_hinge", dual="true"
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-8)

    def test_hinge_without_intercept_matches_sklearn(self):
        features, labels = separable_points()
        reference = SkLinearSVC(
            C=0.5, loss="hinge", dual=True, fit_intercept=False, tol=1e-5, max_iter=2000, random_state=2
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=0.5, max_iter=2000, random_state=2, tol=1e-5, fit_intercept=False, loss="hinge", dual="true"
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_multiclass_ovr_matches_sklearn(self):
        features, labels = three_class_points()
        reference = SkLinearSVC(
            C=1.0, loss="squared_hinge", dual=True, fit_intercept=True, tol=1e-4, max_iter=1000, random_state=3
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(C=1.0, max_iter=1000, random_state=3, tol=1e-4, loss="squared_hinge", dual="true")
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_primal_squared_hinge_matches_sklearn(self):
        features, labels = separable_points()
        reference = SkLinearSVC(
            C=1.0, loss="squared_hinge", dual=False, fit_intercept=True, tol=1e-4, max_iter=1000, random_state=0
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1000, random_state=0, tol=1e-4, fit_intercept=True, loss="squared_hinge", dual="false"
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-8)

    def test_auto_uses_primal_when_rows_dominate(self):
        features, labels = separable_points()
        reference = SkLinearSVC(C=1.0, loss="squared_hinge", dual="auto", tol=1e-4, max_iter=1000, random_state=0)
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(C=1.0, tol=1e-4, max_iter=1000, random_state=0, loss="squared_hinge", dual="auto")
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)

    def test_l1_squared_hinge_matches_sklearn(self):
        features, labels = separable_points()
        reference = SkLinearSVC(
            C=0.5, penalty="l1", loss="squared_hinge", dual=False, fit_intercept=True,
            tol=1e-4, max_iter=1000, random_state=0,
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=0.5, max_iter=1000, random_state=0, tol=1e-4, fit_intercept=True,
            loss="squared_hinge", dual="false", penalty="l1",
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_l1_multiclass_matches_sklearn(self):
        features, labels = three_class_points()
        reference = SkLinearSVC(
            C=1.0, penalty="l1", loss="squared_hinge", dual=False, fit_intercept=True,
            tol=1e-4, max_iter=1000, random_state=1,
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1000, random_state=1, tol=1e-4, loss="squared_hinge", dual="false", penalty="l1",
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_crammer_singer_matches_sklearn(self):
        features, labels = three_class_points()
        reference = SkLinearSVC(
            C=1.0, multi_class="crammer_singer", fit_intercept=True, tol=1e-4, max_iter=1000, random_state=0
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1000, random_state=0, tol=1e-4, fit_intercept=True, multi_class="crammer_singer"
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_crammer_singer_binary_matches_sklearn(self):
        features, labels = separable_points()
        reference = SkLinearSVC(
            C=0.8, multi_class="crammer_singer", fit_intercept=False, tol=1e-4, max_iter=50, random_state=2
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=0.8, max_iter=50, random_state=2, tol=1e-4, fit_intercept=False, multi_class="crammer_singer"
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_scaled_intercept_matches_sklearn(self):
        features, labels = separable_points()
        reference = SkLinearSVC(
            C=1.0, loss="squared_hinge", dual=False, fit_intercept=True, intercept_scaling=2.0,
            tol=1e-4, max_iter=1000, random_state=0,
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1000, random_state=0, tol=1e-4, fit_intercept=True,
            loss="squared_hinge", dual="false", intercept_scaling=2.0,
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-8)

    def test_scaled_intercept_dual_matches_sklearn(self):
        features, labels = separable_points()
        reference = SkLinearSVC(
            C=1.0, loss="squared_hinge", dual=True, fit_intercept=True, intercept_scaling=2.5,
            tol=1e-4, max_iter=1000, random_state=0,
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1000, random_state=0, tol=1e-4, fit_intercept=True,
            loss="squared_hinge", dual="true", intercept_scaling=2.5,
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)

    def test_balanced_class_weight_matches_sklearn(self):
        generator = np.random.RandomState(6)
        features = generator.normal(size=(48, 3))
        labels = np.zeros(48, dtype=int)
        labels[:12] = 1
        features[:12] += np.array([1.4, 0.2, -0.3])
        reference = SkLinearSVC(
            C=1.0, loss="squared_hinge", dual=True, class_weight="balanced",
            fit_intercept=True, tol=1e-4, max_iter=1000, random_state=0,
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1000, random_state=0, tol=1e-4, fit_intercept=True,
            loss="squared_hinge", dual="true", class_weight="balanced",
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_dict_class_weight_primal_matches_sklearn(self):
        features, labels = separable_points()
        reference = SkLinearSVC(
            C=0.7, loss="squared_hinge", dual=False, class_weight={0: 2.0, 1: 0.4},
            fit_intercept=True, tol=1e-4, max_iter=1000, random_state=1,
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=0.7, max_iter=1000, random_state=1, tol=1e-4, fit_intercept=True,
            loss="squared_hinge", dual="false", class_weight={0: 2.0, 1: 0.4},
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)

    def test_balanced_multiclass_matches_sklearn(self):
        features, labels = three_class_points()
        labels = labels.copy()
        labels[:8] = 0
        reference = SkLinearSVC(
            C=1.0, loss="squared_hinge", dual=True, class_weight="balanced",
            fit_intercept=True, tol=1e-4, max_iter=1500, random_state=3,
        )
        reference.fit(features, labels)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1500, random_state=3, tol=1e-4, fit_intercept=True,
            loss="squared_hinge", dual="true", class_weight="balanced",
        )
        model.fit(features, labels)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)

    def test_sample_weight_matches_sklearn(self):
        features, labels = separable_points()
        weight = np.linspace(0.25, 1.8, features.shape[0])
        weight[4] = 0.0
        reference = SkLinearSVC(
            C=1.0, loss="squared_hinge", dual=True, fit_intercept=True, tol=1e-4, max_iter=1000, random_state=0
        )
        reference.fit(features, labels, sample_weight=weight)
        model = ing_svm.LinearSVC(
            C=1.0, max_iter=1000, random_state=0, tol=1e-4, fit_intercept=True, loss="squared_hinge", dual="true"
        )
        model.fit(features, labels, weight)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_sample_weight_and_balanced_class_weight_match_sklearn(self):
        features, labels = separable_points()
        weight = np.linspace(0.4, 1.6, features.shape[0])
        reference = SkLinearSVC(
            C=0.8, loss="squared_hinge", dual=False, class_weight="balanced",
            fit_intercept=True, tol=1e-4, max_iter=1000, random_state=2,
        )
        reference.fit(features, labels, sample_weight=weight)
        model = ing_svm.LinearSVC(
            C=0.8, max_iter=1000, random_state=2, tol=1e-4, fit_intercept=True,
            loss="squared_hinge", dual="false", class_weight="balanced",
        )
        model.fit(features, labels, weight)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-8)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-8)


def regression_points():
    generator = np.random.RandomState(4)
    features = generator.normal(size=(50, 3))
    target = features @ np.array([1.5, -0.7, 0.2]) + 0.4 + generator.normal(size=50) * 0.2
    return features, target


class TestLinearSVR(unittest.TestCase):
    def test_epsilon_insensitive_matches_sklearn(self):
        features, target = regression_points()
        reference = SkLinearSVR(
            C=1.0, epsilon=0.1, loss="epsilon_insensitive", dual=True,
            fit_intercept=True, tol=1e-4, max_iter=2000, random_state=0,
        )
        reference.fit(features, target)
        model = ing_svm.LinearSVR(
            C=1.0, epsilon=0.1, max_iter=2000, random_state=0, tol=1e-4,
            fit_intercept=True, loss="epsilon_insensitive", dual="true",
        )
        model.fit(features, target)
        np.testing.assert_allclose(model.coef(), np.ravel(reference.coef_), atol=1e-8)
        np.testing.assert_allclose(model.intercept(), np.ravel(reference.intercept_), atol=1e-8)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-8)

    def test_squared_epsilon_without_intercept_matches_sklearn(self):
        features, target = regression_points()
        reference = SkLinearSVR(
            C=0.7, epsilon=0.05, loss="squared_epsilon_insensitive", dual=True,
            fit_intercept=False, tol=1e-5, max_iter=2000, random_state=1,
        )
        reference.fit(features, target)
        model = ing_svm.LinearSVR(
            C=0.7, epsilon=0.05, max_iter=2000, random_state=1, tol=1e-5,
            fit_intercept=False, loss="squared_epsilon_insensitive", dual="true",
        )
        model.fit(features, target)
        np.testing.assert_allclose(model.coef(), np.ravel(reference.coef_), atol=1e-8)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-8)

    def test_primal_squared_epsilon_matches_sklearn(self):
        features, target = regression_points()
        reference = SkLinearSVR(
            C=1.0, epsilon=0.1, loss="squared_epsilon_insensitive", dual=False,
            fit_intercept=True, tol=1e-4, max_iter=1000, random_state=0,
        )
        reference.fit(features, target)
        model = ing_svm.LinearSVR(
            C=1.0, epsilon=0.1, max_iter=1000, random_state=0, tol=1e-4,
            fit_intercept=True, loss="squared_epsilon_insensitive", dual="false",
        )
        model.fit(features, target)
        np.testing.assert_allclose(model.coef(), np.ravel(reference.coef_), atol=1e-8)
        np.testing.assert_allclose(model.intercept(), np.ravel(reference.intercept_), atol=1e-8)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-8)

    def test_scaled_intercept_matches_sklearn(self):
        features, target = regression_points()
        reference = SkLinearSVR(
            C=1.0, epsilon=0.1, loss="squared_epsilon_insensitive", dual=False,
            fit_intercept=True, intercept_scaling=3.0, tol=1e-4, max_iter=1000, random_state=0,
        )
        reference.fit(features, target)
        model = ing_svm.LinearSVR(
            C=1.0, epsilon=0.1, max_iter=1000, random_state=0, tol=1e-4,
            fit_intercept=True, loss="squared_epsilon_insensitive", dual="false", intercept_scaling=3.0,
        )
        model.fit(features, target)
        np.testing.assert_allclose(model.coef(), np.ravel(reference.coef_), atol=1e-8)
        np.testing.assert_allclose(model.intercept(), np.ravel(reference.intercept_), atol=1e-8)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
