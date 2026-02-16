#!/usr/bin/env python3
"""Graphical lasso versus sklearn on a shared Gaussian sample."""

import os
import sys
import unittest

import numpy as np
from sklearn.covariance import GraphicalLasso as SkGraphicalLasso
from sklearn.covariance import GraphicalLassoCV as SkGraphicalLassoCV
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.covariance as ing_cov


TRUE_COV = np.array(
    [
        [0.8, 0.0, 0.2, 0.0],
        [0.0, 0.4, 0.0, 0.0],
        [0.2, 0.0, 0.3, 0.1],
        [0.0, 0.0, 0.1, 0.7],
    ]
)


def sample(size, seed):
    rng = np.random.RandomState(seed)
    return rng.multivariate_normal(np.zeros(4), TRUE_COV, size=size)


class TestGraphicalLasso(unittest.TestCase):
    def test_precision_and_covariance_match_sklearn(self):
        features = sample(200, 0)
        ing = ing_cov.GraphicalLasso(alpha=0.01).fit(features)
        sk = SkGraphicalLasso(alpha=0.01).fit(features)
        np.testing.assert_allclose(ing.location(), sk.location_, atol=1e-12)
        np.testing.assert_allclose(ing.covariance(), sk.covariance_, atol=1e-6)
        np.testing.assert_allclose(ing.precision(), sk.precision_, atol=1e-6)

    def test_cross_validated_alpha_matches_sklearn(self):
        features = sample(90, 1)
        alphas = [0.2, 0.08, 0.03]
        ing = ing_cov.GraphicalLassoCV(alphas=alphas, cv=3).fit(features)
        sk = SkGraphicalLassoCV(alphas=alphas, cv=KFold(n_splits=3, shuffle=False)).fit(features)
        self.assertAlmostEqual(ing.alpha(), float(sk.alpha_), places=12)
        np.testing.assert_allclose(ing.covariance(), sk.covariance_, atol=1e-6)
        np.testing.assert_allclose(ing.precision(), sk.precision_, atol=1e-6)
        np.testing.assert_allclose(ing.location(), sk.location_, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
