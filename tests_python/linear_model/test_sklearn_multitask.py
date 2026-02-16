#!/usr/bin/env python3
"""Multi-task Lasso and ElasticNet versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.linear_model import MultiTaskElasticNet as SkMultiTaskElasticNet
from sklearn.linear_model import MultiTaskElasticNetCV as SkMultiTaskElasticNetCV
from sklearn.linear_model import MultiTaskLasso as SkMultiTaskLasso
from sklearn.linear_model import MultiTaskLassoCV as SkMultiTaskLassoCV

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.linear_model as ing_linear


def toy_targets():
    generator = np.random.RandomState(0)
    features = generator.normal(size=(60, 5))
    shared = generator.normal(size=(5, 1))
    private = generator.normal(size=(5, 3)) * 0.3
    weights = shared + private
    weights[2:, :] = 0.0
    targets = features @ weights + generator.normal(size=(60, 3)) * 0.05
    return features, targets


class TestMultiTaskLinear(unittest.TestCase):
    def test_lasso_matches_sklearn(self):
        features, targets = toy_targets()
        reference = SkMultiTaskLasso(alpha=0.05, fit_intercept=True, max_iter=2000, tol=1e-8)
        reference.fit(features, targets)
        model = ing_linear.MultiTaskLasso(alpha=0.05, fit_intercept=True, max_iter=2000, tol=1e-8)
        model.fit(features, targets)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-6)
        np.testing.assert_allclose(model.intercept(), reference.intercept_, atol=1e-6)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-6)

    def test_elastic_net_without_intercept_matches_sklearn(self):
        features, targets = toy_targets()
        reference = SkMultiTaskElasticNet(
            alpha=0.08, l1_ratio=0.4, fit_intercept=False, max_iter=2000, tol=1e-8
        )
        reference.fit(features, targets)
        model = ing_linear.MultiTaskElasticNet(
            alpha=0.08, l1_ratio=0.4, fit_intercept=False, max_iter=2000, tol=1e-8
        )
        model.fit(features, targets)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-6)
        np.testing.assert_allclose(model.predict(features), reference.predict(features), atol=1e-6)

    def test_lasso_cv_matches_sklearn(self):
        features, targets = toy_targets()
        alphas = [0.02, 0.05, 0.2]
        reference = SkMultiTaskLassoCV(alphas=alphas, cv=3, fit_intercept=True, max_iter=2000, tol=1e-8)
        reference.fit(features, targets)
        model = ing_linear.MultiTaskLassoCV(alphas, 3, True, 2000, 1e-8)
        model.fit(features, targets)
        self.assertAlmostEqual(model.best_alpha(), reference.alpha_, places=8)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-6)

    def test_elastic_net_cv_matches_sklearn(self):
        features, targets = toy_targets()
        alphas = [0.05, 0.15]
        ratios = [0.3, 0.8]
        reference = SkMultiTaskElasticNetCV(
            alphas=alphas, l1_ratio=ratios, cv=3, fit_intercept=True, max_iter=2000, tol=1e-8
        )
        reference.fit(features, targets)
        model = ing_linear.MultiTaskElasticNetCV(alphas, ratios, 3, True, 2000, 1e-8)
        model.fit(features, targets)
        self.assertAlmostEqual(model.best_alpha(), reference.alpha_, places=8)
        self.assertAlmostEqual(model.best_l1_ratio(), reference.l1_ratio_, places=8)
        np.testing.assert_allclose(model.coef(), reference.coef_, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
