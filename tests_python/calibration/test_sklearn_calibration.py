#!/usr/bin/env python3
"""Probability calibration versus sklearn's single-estimator cross-validated fit."""

import os
import sys
import unittest

import numpy as np
from sklearn.calibration import CalibratedClassifierCV as SkCalibrated
from sklearn.datasets import make_classification
from sklearn.svm import LinearSVC as SkLinearSVC

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.calibration as ing_calibration
import ingenuityml.svm as ing_svm


def classification_points():
    features, labels = make_classification(
        n_samples=90,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=0,
    )
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


class TestCalibration(unittest.TestCase):
    def test_sigmoid_probabilities_match_sklearn(self):
        features, labels = classification_points()
        reference = SkCalibrated(
            SkLinearSVC(dual=True, random_state=0, tol=1e-4, max_iter=1000),
            method="sigmoid",
            cv=3,
            ensemble=False,
        )
        reference.fit(features, labels)
        base = ing_svm.LinearSVC(random_state=0, tol=1e-4, max_iter=1000, dual="true")
        model = ing_calibration.CalibratedClassifierCV(base, method="sigmoid", cv=3, ensemble=False)
        model.fit(features, labels)
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_isotonic_probabilities_match_sklearn(self):
        features, labels = classification_points()
        reference = SkCalibrated(
            SkLinearSVC(dual=True, random_state=1, tol=1e-4, max_iter=1000),
            method="isotonic",
            cv=3,
            ensemble=False,
        )
        reference.fit(features, labels)
        base = ing_svm.LinearSVC(random_state=1, tol=1e-4, max_iter=1000, dual="true")
        model = ing_calibration.CalibratedClassifierCV(base, method="isotonic", cv=3, ensemble=False)
        model.fit(features, labels)
        np.testing.assert_allclose(model.predict_proba(features), reference.predict_proba(features), atol=1e-6)
        np.testing.assert_array_equal(model.predict(features), reference.predict(features))

    def test_default_ensemble_averages_fold_models(self):
        features, labels = classification_points()
        reference = SkCalibrated(
            SkLinearSVC(dual=True, random_state=0, tol=1e-4, max_iter=1000),
            method="sigmoid",
            cv=3,
        )
        reference.fit(features, labels)
        base = ing_svm.LinearSVC(random_state=0, tol=1e-4, max_iter=1000, dual="true")
        model = ing_calibration.CalibratedClassifierCV(base, method="sigmoid", cv=3)
        model.fit(features, labels)
        query = features[:12]
        np.testing.assert_allclose(model.predict_proba(query), reference.predict_proba(query), atol=1e-6)
        np.testing.assert_array_equal(model.predict(query), reference.predict(query))

    def test_isotonic_ensemble_matches_sklearn(self):
        features, labels = classification_points()
        reference = SkCalibrated(
            SkLinearSVC(dual=True, random_state=1, tol=1e-4, max_iter=1000),
            method="isotonic",
            cv=3,
        )
        reference.fit(features, labels)
        base = ing_svm.LinearSVC(random_state=1, tol=1e-4, max_iter=1000, dual="true")
        model = ing_calibration.CalibratedClassifierCV(base, method="isotonic", cv=3, ensemble=True)
        model.fit(features, labels)
        query = features[:12]
        np.testing.assert_allclose(model.predict_proba(query), reference.predict_proba(query), atol=1e-6)
        np.testing.assert_array_equal(model.predict(query), reference.predict(query))


if __name__ == "__main__":
    unittest.main()
