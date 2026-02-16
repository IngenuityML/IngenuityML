#!/usr/bin/env python3
"""Numerical agreement with scikit-learn for the solvers that used to be shortcuts."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import ElasticNet as SkElasticNet
from sklearn.linear_model import Lasso as SkLasso
from sklearn.linear_model import LogisticRegression as SkLogistic

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.linear_model as ing_lm


class TestSklearnAgreement(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.X = rng.randn(120, 8).astype(np.float64)
        true = np.array([1.5, 0.0, 0.0, -2.0, 0.0, 0.0, 0.8, 0.0])
        self.y = (self.X @ true + 0.01 * rng.randn(120)).astype(np.float64)

    def test_lasso_matches_sklearn_coefficients(self):
        sk = SkLasso(alpha=0.05, fit_intercept=True, max_iter=8000, tol=1e-8)
        ing = ing_lm.Lasso(alpha=0.05, fit_intercept=True, max_iter=8000, tol=1e-8)
        sk.fit(self.X, self.y)
        ing.fit(self.X, self.y)
        np.testing.assert_allclose(ing.coef(), sk.coef_, atol=2e-2)
        self.assertAlmostEqual(float(ing.intercept()), float(sk.intercept_), places=2)
        self.assertGreater(np.count_nonzero(np.abs(ing.coef()) < 1e-6), 0)

    def test_elasticnet_matches_sklearn_coefficients(self):
        sk = SkElasticNet(alpha=0.05, l1_ratio=0.7, fit_intercept=True, max_iter=8000, tol=1e-8)
        ing = ing_lm.ElasticNet(alpha=0.05, l1_ratio=0.7, fit_intercept=True, max_iter=8000, tol=1e-8)
        sk.fit(self.X, self.y)
        ing.fit(self.X, self.y)
        np.testing.assert_allclose(ing.coef(), sk.coef_, atol=2e-2)
        self.assertAlmostEqual(float(ing.intercept()), float(sk.intercept_), places=2)

    def test_multiclass_logistic_learns_three_classes(self):
        X, y = make_classification(
            n_samples=240,
            n_features=6,
            n_informative=4,
            n_redundant=0,
            n_classes=3,
            n_clusters_per_class=1,
            random_state=0,
        )
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        ing = ing_lm.LogisticRegression(C=1.0, max_iter=500, tol=1e-4)
        ing.fit(X, y)
        pred = ing.predict(X)
        acc = float(np.mean(pred == y))
        sk = SkLogistic(C=1.0, max_iter=500)
        sk.fit(X, y.astype(int))
        sk_acc = float(sk.score(X, y.astype(int)))
        self.assertGreater(acc, 0.75)
        self.assertGreater(acc, sk_acc - 0.15)
        proba = ing.predict_proba(X)
        self.assertEqual(proba.shape, (X.shape[0], 3))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
