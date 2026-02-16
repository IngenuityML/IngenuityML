#!/usr/bin/env python3
"""Kernel SVC SMO versus sklearn."""

import os
import sys
import unittest
import warnings

import numpy as np
from sklearn.svm import NuSVC as SkNuSVC
from sklearn.svm import NuSVR as SkNuSVR
from sklearn.svm import OneClassSVM as SkOneClassSVM
from sklearn.svm import SVC as SkSVC
from sklearn.svm import SVR as SkSVR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.svm as ing_svm


def binary_points():
    generator = np.random.RandomState(0)
    features = generator.normal(size=(40, 2))
    labels = np.where(features[:, 0] ** 2 + features[:, 1] > 0.8, 1, 0)
    return features, labels


def three_class_points():
    generator = np.random.RandomState(1)
    features = generator.normal(size=(45, 2))
    labels = np.array([0] * 15 + [1] * 15 + [2] * 15)
    features[:15] += np.array([2.0, 0.0])
    features[15:30] += np.array([-1.0, 1.8])
    features[30:] += np.array([0.0, -2.0])
    return features, labels


class TestSVC(unittest.TestCase):
    def test_rbf_decision_matches_sklearn(self):
        features, labels = binary_points()
        reference = SkSVC(kernel="rbf", C=1.0, gamma=0.5, tol=1e-3, max_iter=-1)
        reference.fit(features, labels)
        model = ing_svm.SVC(kernel="rbf", C=1.0, gamma=0.5, tol=1e-3, max_iter=-1)
        model.fit(features, labels)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_default_gamma_scale_matches_sklearn(self):
        features, labels = binary_points()
        reference = SkSVC(kernel="rbf", C=1.0, tol=1e-3, max_iter=-1)
        reference.fit(features, labels)
        model = ing_svm.SVC(kernel="rbf", C=1.0, tol=1e-3, max_iter=-1)
        model.fit(features, labels)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_linear_kernel_matches_sklearn(self):
        features, labels = binary_points()
        reference = SkSVC(kernel="linear", C=0.7, tol=1e-4, max_iter=-1)
        reference.fit(features, labels)
        model = ing_svm.SVC(kernel="linear", C=0.7, tol=1e-4, max_iter=-1)
        model.fit(features, labels)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_three_class_predictions_match_sklearn(self):
        features, labels = three_class_points()
        reference = SkSVC(kernel="rbf", C=1.0, gamma=0.8, tol=1e-3, max_iter=-1)
        reference.fit(features, labels)
        model = ing_svm.SVC(kernel="rbf", C=1.0, gamma=0.8, tol=1e-3, max_iter=-1)
        model.fit(features, labels)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_platt_probabilities_match_sklearn(self):
        warnings.filterwarnings("ignore", category=FutureWarning)
        features, labels = binary_points()
        query = np.array([[0.2, -0.4], [1.5, 0.2], [-1.2, 0.7]])
        reference = SkSVC(kernel="rbf", C=1.0, gamma=0.5, tol=1e-3, max_iter=-1, probability=True, random_state=0)
        reference.fit(features, labels)
        model = ing_svm.SVC(kernel="rbf", C=1.0, gamma=0.5, tol=1e-3, max_iter=-1, probability=True, random_state=0)
        model.fit(features, labels)
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-6)
        np.testing.assert_allclose(model.predict_proba(query), reference.predict_proba(query), atol=1e-6)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-6)

    def test_multiclass_platt_probabilities_match_sklearn(self):
        warnings.filterwarnings("ignore", category=FutureWarning)
        features, labels = three_class_points()
        reference = SkSVC(kernel="rbf", C=1.0, gamma=0.8, tol=1e-3, max_iter=-1, probability=True, random_state=0)
        reference.fit(features, labels)
        model = ing_svm.SVC(kernel="rbf", C=1.0, gamma=0.8, tol=1e-3, max_iter=-1, probability=True, random_state=0)
        model.fit(features, labels)
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))


def regression_points():
    generator = np.random.RandomState(2)
    features = generator.normal(size=(35, 2))
    target = np.sin(features[:, 0]) + 0.3 * features[:, 1]
    return features, target


class TestSVR(unittest.TestCase):
    def test_rbf_predictions_match_sklearn(self):
        features, target = regression_points()
        reference = SkSVR(kernel="rbf", C=1.0, epsilon=0.1, gamma=0.5, tol=1e-3, max_iter=-1)
        reference.fit(features, target)
        model = ing_svm.SVR(C=1.0, epsilon=0.1, max_iter=-1, kernel="rbf", gamma=0.5, tol=1e-3)
        model.fit(features, target)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-6)
        np.testing.assert_allclose(model.intercept(), float(np.ravel(reference.intercept_)[0]), atol=1e-6)

    def test_linear_kernel_matches_sklearn(self):
        features, target = regression_points()
        reference = SkSVR(kernel="linear", C=0.8, epsilon=0.05, tol=1e-4, max_iter=-1)
        reference.fit(features, target)
        model = ing_svm.SVR(C=0.8, epsilon=0.05, max_iter=-1, kernel="linear", tol=1e-4)
        model.fit(features, target)
        np.testing.assert_allclose(model.coef(), np.ravel(reference.coef_), atol=1e-6)
        np.testing.assert_allclose(model.intercept(), float(np.ravel(reference.intercept_)[0]), atol=1e-6)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-6)


class TestOneClassSVM(unittest.TestCase):
    def test_rbf_decision_matches_sklearn(self):
        generator = np.random.RandomState(0)
        features = generator.normal(size=(40, 2))
        features[:30] += np.array([1.5, -0.5])
        reference = SkOneClassSVM(nu=0.2, kernel="rbf", gamma=0.6, tol=1e-3, max_iter=-1)
        reference.fit(features)
        model = ing_svm.OneClassSVM(nu=0.2, gamma=0.6, kernel="rbf", max_iter=-1, tol=1e-3)
        model.fit(features)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-6)
        np.testing.assert_allclose(model.score_samples(features), reference.score_samples(features), atol=1e-6)
        np.testing.assert_allclose(model.get_threshold(), reference.offset_, atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))


class TestNuSVM(unittest.TestCase):
    def test_nu_svc_predictions_match_sklearn(self):
        features, labels = binary_points()
        reference = SkNuSVC(nu=0.4, kernel="rbf", gamma=0.5, tol=1e-3, max_iter=-1)
        reference.fit(features, labels)
        model = ing_svm.NuSVC(nu=0.4, kernel="rbf", gamma=0.5, tol=1e-3, max_iter=-1)
        model.fit(features, labels)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_platt_probabilities_match_sklearn(self):
        warnings.filterwarnings("ignore", category=FutureWarning)
        features, labels = binary_points()
        reference = SkNuSVC(nu=0.4, kernel="rbf", gamma=0.5, tol=1e-3, max_iter=-1, probability=True, random_state=0)
        reference.fit(features, labels)
        model = ing_svm.NuSVC(nu=0.4, kernel="rbf", gamma=0.5, tol=1e-3, max_iter=-1, probability=True, random_state=0)
        model.fit(features, labels)
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-6)
        np.testing.assert_allclose(model.decision_function(features), reference.decision_function(features), atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_nu_svr_linear_matches_sklearn(self):
        features, target = regression_points()
        reference = SkNuSVR(nu=0.4, C=1.2, kernel="linear", tol=1e-4, max_iter=-1)
        reference.fit(features, target)
        model = ing_svm.NuSVR(nu=0.4, C=1.2, kernel="linear", tol=1e-4, max_iter=-1)
        model.fit(features, target)
        np.testing.assert_allclose(model.coef(), np.ravel(reference.coef_), atol=1e-6)
        np.testing.assert_allclose(model.intercept(), float(np.ravel(reference.intercept_)[0]), atol=1e-6)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
