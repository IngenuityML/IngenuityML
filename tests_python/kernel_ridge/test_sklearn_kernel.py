#!/usr/bin/env python3
"""Kernel ridge, kernel centering, kernel PCA, and polynomial features vs sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.decomposition import KernelPCA as SkKernelPCA
from sklearn.kernel_ridge import KernelRidge as SkKernelRidge
from sklearn.preprocessing import KernelCenterer as SkKernelCenterer
from sklearn.preprocessing import PolynomialFeatures as SkPolynomial

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.decomposition as ing_decomp
import ingenuityml.kernel_ridge as ing_kr
import ingenuityml.preprocessing as ing_pre


def _align_signs(got, expected):
    aligned = np.array(got, copy=True)
    for j in range(aligned.shape[1]):
        if np.dot(aligned[:, j], expected[:, j]) < 0:
            aligned[:, j] *= -1
    return aligned


class TestKernelAndPolynomial(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.X = rng.randn(40, 3).astype(np.float64)
        self.y = (self.X @ np.array([0.5, -1.0, 0.3]) + 0.05 * rng.randn(40)).astype(np.float64)
        self.X_test = rng.randn(12, 3).astype(np.float64)

    def test_polynomial_features_degree3(self):
        X = self.X[:, :2]
        for interaction_only, include_bias, degree in (
            (False, True, 3),
            (True, True, 3),
            (False, False, 2),
        ):
            sk = SkPolynomial(degree=degree, interaction_only=interaction_only, include_bias=include_bias)
            ing = ing_pre.PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=include_bias)
            expected = sk.fit_transform(X)
            got = ing.fit_transform(X, np.zeros(X.shape[0]))
            np.testing.assert_allclose(got, expected, atol=1e-10)

    def test_kernel_centerer_matches_sklearn(self):
        rng = np.random.RandomState(1)
        A = rng.randn(15, 4)
        K = A @ A.T
        K_test = rng.randn(6, 4) @ A.T
        sk = SkKernelCenterer().fit(K)
        ing = ing_pre.KernelCenterer()
        ing.fit(K, np.zeros(K.shape[0]))
        np.testing.assert_allclose(ing.transform(K), sk.transform(K), atol=1e-10)
        np.testing.assert_allclose(ing.transform(K_test), sk.transform(K_test), atol=1e-10)

    def test_kernel_ridge_rbf_matches_sklearn(self):
        sk = SkKernelRidge(alpha=0.4, kernel="rbf", gamma=0.3)
        ing = ing_kr.KernelRidge(alpha=0.4, kernel="rbf", gamma=0.3)
        sk.fit(self.X, self.y)
        ing.fit(self.X, self.y)
        np.testing.assert_allclose(ing.predict(self.X_test), sk.predict(self.X_test), atol=1e-6)
        np.testing.assert_allclose(ing.dual_coef(), sk.dual_coef_, atol=1e-6)

    def test_kernel_ridge_poly_matches_sklearn(self):
        sk = SkKernelRidge(alpha=1.0, kernel="poly", gamma=0.5, degree=2, coef0=1.0)
        ing = ing_kr.KernelRidge(alpha=1.0, kernel="poly", gamma=0.5, degree=2.0, coef0=1.0)
        sk.fit(self.X, self.y)
        ing.fit(self.X, self.y)
        np.testing.assert_allclose(ing.predict(self.X_test), sk.predict(self.X_test), atol=1e-5)

    def test_kernel_pca_rbf_matches_sklearn(self):
        sk = SkKernelPCA(n_components=2, kernel="rbf", gamma=0.4, eigen_solver="dense")
        ing = ing_decomp.KernelPCA(n_components=2, kernel="rbf", gamma=0.4)
        y_dummy = np.zeros(self.X.shape[0])
        expected = sk.fit_transform(self.X)
        got = _align_signs(ing.fit_transform(self.X, y_dummy), expected)
        np.testing.assert_allclose(got, expected, atol=1e-5)
        expected_test = sk.transform(self.X_test)
        got_test = _align_signs(ing.transform(self.X_test), expected_test)
        np.testing.assert_allclose(got_test, expected_test, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
