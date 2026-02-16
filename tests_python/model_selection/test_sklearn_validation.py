#!/usr/bin/env python3
"""Cross-validation helpers versus sklearn on ordinary least squares and ridge."""

import os
import sys
import unittest

import numpy as np
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Ridge as SkRidge
from sklearn.metrics import make_scorer as sk_make_scorer
from sklearn.metrics import mean_squared_error as sk_mse
from sklearn.metrics import r2_score as sk_r2
from sklearn.model_selection import KFold as SkKFold
from sklearn.model_selection import cross_val_predict as sk_cross_val_predict
from sklearn.model_selection import cross_validate as sk_cross_validate
from sklearn.model_selection import learning_curve as sk_learning_curve
from sklearn.model_selection import validation_curve as sk_validation_curve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.linear_model as ing_linear
import ingenuityml.metrics as ing_metrics
import ingenuityml.model_selection as ing_ms


class TestValidationHelpers(unittest.TestCase):
    def test_kfold_matches_sklearn_when_folds_are_uneven(self):
        X = np.arange(17 * 2, dtype=float).reshape(17, 2)
        ing = list(ing_ms.KFold(n_splits=3, shuffle=False).split(X))
        sk = list(SkKFold(n_splits=3, shuffle=False).split(X))
        self.assertEqual(len(ing), len(sk))
        for (train, test), (sk_train, sk_test) in zip(ing, sk):
            np.testing.assert_array_equal(train, sk_train)
            np.testing.assert_array_equal(test, sk_test)

    def test_shuffled_kfold_matches_sklearn(self):
        X = np.arange(17 * 2, dtype=float).reshape(17, 2)
        ing = list(ing_ms.KFold(n_splits=3, shuffle=True, random_state=4).split(X))
        sk = list(SkKFold(n_splits=3, shuffle=True, random_state=4).split(X))
        for (train, test), (sk_train, sk_test) in zip(ing, sk):
            np.testing.assert_array_equal(train, sk_train)
            np.testing.assert_array_equal(test, sk_test)

    def test_cross_validate_and_predict_match_sklearn(self):
        rng = np.random.RandomState(0)
        X = rng.randn(40, 3)
        y = X @ np.array([1.5, -2.0, 0.3]) + 0.4 + rng.randn(40) * 0.05
        cv = ing_ms.KFold(n_splits=4, shuffle=False)
        sk_cv = SkKFold(n_splits=4, shuffle=False)
        result = ing_ms.cross_validate(
            ing_linear.LinearRegression(), X, y, cv=cv, scoring="r2", return_train_score=True
        )
        sk_result = sk_cross_validate(
            SkLinearRegression(), X, y, cv=sk_cv, scoring="r2", return_train_score=True
        )
        np.testing.assert_allclose(result["test_score"], sk_result["test_score"], atol=1e-8)
        np.testing.assert_allclose(result["train_score"], sk_result["train_score"], atol=1e-8)

        predicted = ing_ms.cross_val_predict(ing_linear.LinearRegression(), X, y, cv=cv)
        sk_predicted = sk_cross_val_predict(SkLinearRegression(), X, y, cv=sk_cv)
        np.testing.assert_allclose(predicted, sk_predicted, atol=1e-8)

    def test_learning_curve_matches_sklearn(self):
        rng = np.random.RandomState(1)
        X = rng.randn(50, 3)
        y = X @ np.array([0.2, 0.5, -1.0]) + rng.randn(50) * 0.01
        train_sizes = np.array([0.4, 0.7, 1.0])
        sizes, train_scores, test_scores = ing_ms.learning_curve(
            ing_linear.LinearRegression(), X, y, cv=ing_ms.KFold(n_splits=5), train_sizes=train_sizes, scoring="r2"
        )
        sk_sizes, sk_train, sk_test = sk_learning_curve(
            SkLinearRegression(), X, y, cv=SkKFold(n_splits=5), train_sizes=train_sizes, scoring="r2"
        )
        np.testing.assert_array_equal(sizes, sk_sizes)
        np.testing.assert_allclose(train_scores, sk_train, atol=1e-8)
        np.testing.assert_allclose(test_scores, sk_test, atol=1e-8)

    def test_validation_curve_matches_sklearn(self):
        rng = np.random.RandomState(2)
        X = rng.randn(36, 4)
        y = X @ np.array([1.0, -0.5, 0.25, 0.1]) + rng.randn(36) * 0.2
        param_range = np.array([0.1, 1.0, 10.0])
        train_scores, test_scores = ing_ms.validation_curve(
            ing_linear.Ridge(alpha=1.0),
            X,
            y,
            param_name="alpha",
            param_range=param_range,
            cv=ing_ms.KFold(n_splits=3),
            scoring="r2",
        )
        sk_train, sk_test = sk_validation_curve(
            SkRidge(alpha=1.0),
            X,
            y,
            param_name="alpha",
            param_range=param_range,
            cv=SkKFold(n_splits=3),
            scoring="r2",
        )
        np.testing.assert_allclose(train_scores, sk_train, atol=1e-6)
        np.testing.assert_allclose(test_scores, sk_test, atol=1e-6)

    def test_make_scorer_matches_sklearn(self):
        rng = np.random.RandomState(3)
        X = rng.randn(20, 2)
        y = X @ np.array([1.0, -1.0]) + 0.2
        model = ing_linear.LinearRegression()
        model.fit(X, y)
        sk_model = SkLinearRegression().fit(X, y)
        r2 = ing_metrics.make_scorer("r2")
        loss = ing_metrics.make_scorer("mean_squared_error", greater_is_better=False)
        self.assertAlmostEqual(float(r2(model, X, y)), float(sk_make_scorer(sk_r2)(sk_model, X, y)), places=8)
        self.assertAlmostEqual(
            float(loss(model, X, y)),
            float(sk_make_scorer(sk_mse, greater_is_better=False)(sk_model, X, y)),
            places=8,
        )


if __name__ == "__main__":
    unittest.main()
