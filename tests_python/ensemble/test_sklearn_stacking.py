#!/usr/bin/env python3
"""Stacking versus sklearn's out-of-fold meta features."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import StackingClassifier as SkStackingClassifier
from sklearn.ensemble import StackingRegressor as SkStackingRegressor
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Ridge as SkRidge
from sklearn.naive_bayes import GaussianNB as SkGaussianNB

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.ensemble as ing_ensemble
import ingenuityml.linear_model as ing_linear
import ingenuityml.naive_bayes as ing_nb


class TestStacking(unittest.TestCase):
    def test_classifier_matches_sklearn(self):
        features, target = make_classification(
            n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=0
        )
        features = np.asarray(features, dtype=float)
        actual = ing_ensemble.StackingClassifier(
            [("wide", ing_nb.GaussianNB()), ("smooth", ing_nb.GaussianNB(1e-5))],
            ing_nb.GaussianNB(),
        ).fit(features, target)
        expected = SkStackingClassifier(
            estimators=[("wide", SkGaussianNB()), ("smooth", SkGaussianNB(var_smoothing=1e-5))],
            final_estimator=SkGaussianNB(),
            cv=5,
        ).fit(features, target)
        np.testing.assert_array_equal(actual.predict(features), expected.predict(features))
        np.testing.assert_allclose(actual.predict_proba(features), expected.predict_proba(features), atol=1e-10)

    def test_regressor_matches_sklearn(self):
        features, target = make_regression(n_samples=60, n_features=3, noise=0.3, random_state=1)
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        actual = ing_ensemble.StackingRegressor(
            [("ols", ing_linear.LinearRegression()), ("ridge", ing_linear.Ridge(alpha=1.0))],
            ing_linear.LinearRegression(),
        ).fit(features, target)
        expected = SkStackingRegressor(
            estimators=[("ols", SkLinearRegression()), ("ridge", SkRidge(alpha=1.0))],
            final_estimator=SkLinearRegression(),
            cv=5,
        ).fit(features, target)
        np.testing.assert_allclose(actual.predict(features), expected.predict(features), rtol=1e-8, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
