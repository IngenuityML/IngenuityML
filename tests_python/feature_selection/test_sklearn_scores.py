#!/usr/bin/env python3
"""Univariate scores and isotonic/imputer agreement with scikit-learn."""

import os
import sys
import unittest

import numpy as np
from sklearn.feature_selection import chi2 as sk_chi2
from sklearn.feature_selection import f_classif as sk_f_classif
from sklearn.feature_selection import f_regression as sk_f_regression
from sklearn.feature_selection import mutual_info_classif as sk_mi
from sklearn.feature_selection import mutual_info_regression as sk_mi_regression
from sklearn.impute import SimpleImputer as SkImputer
from sklearn.isotonic import IsotonicRegression as SkIsotonic

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.feature_selection as ing_fs
import ingenuityml.isotonic as ing_iso
import ingenuityml.preprocessing as ing_pre


class TestUnivariateScores(unittest.TestCase):
    def test_f_classif_matches_sklearn(self):
        rng = np.random.RandomState(0)
        X = rng.randn(80, 4)
        y = np.array([0] * 40 + [1] * 40, dtype=float)
        X[:40] += 0.8
        expected, _ = sk_f_classif(X, y.astype(int))
        for j in range(X.shape[1]):
            got = ing_fs.scores.f_classif(X[:, j].astype(np.float64), y.astype(np.float64))
            self.assertAlmostEqual(float(got), float(expected[j]), places=6)

    def test_f_regression_matches_sklearn(self):
        rng = np.random.RandomState(1)
        X = rng.randn(60, 3)
        y = X[:, 0] * 1.5 - X[:, 2] * 0.4 + 0.05 * rng.randn(60)
        expected, _ = sk_f_regression(X, y)
        for j in range(X.shape[1]):
            got = ing_fs.scores.f_regression(X[:, j].astype(np.float64), y.astype(np.float64))
            self.assertAlmostEqual(float(got), float(expected[j]), places=6)

    def test_chi2_matches_sklearn(self):
        rng = np.random.RandomState(2)
        X = rng.randint(0, 6, size=(50, 3)).astype(np.float64)
        y = rng.randint(0, 3, size=50)
        expected, _ = sk_chi2(X, y)
        for j in range(X.shape[1]):
            got = ing_fs.scores.chi2(X[:, j], y.astype(np.int32))
            self.assertAlmostEqual(float(got), float(expected[j]), places=6)

    def test_discrete_mutual_info_matches_sklearn(self):
        rng = np.random.RandomState(3)
        X = rng.randint(0, 4, size=(100, 2)).astype(np.float64)
        y = rng.randint(0, 3, size=100).astype(np.float64)
        expected = sk_mi(X, y.astype(int), discrete_features=True, random_state=0)
        for j in range(X.shape[1]):
            got = ing_fs.scores.mutual_info_classif(X[:, j], y)
            self.assertAlmostEqual(float(got), float(expected[j]), places=6)

    def test_continuous_mutual_info_matches_sklearn(self):
        rng = np.random.RandomState(4)
        feature = rng.normal(size=80)
        target = 0.7 * feature + rng.normal(scale=0.3, size=80)
        expected = sk_mi_regression(feature.reshape(-1, 1), target, n_neighbors=3, random_state=4)
        got = ing_fs.scores.mutual_info_regression(feature, target, n_neighbors=3, random_state=4)
        self.assertAlmostEqual(float(got), float(expected[0]), places=8)


class TestImputerAndIsotonic(unittest.TestCase):
    def test_simple_imputer_mean_skips_nan(self):
        X = np.array([[1.0, 2.0], [np.nan, 4.0], [3.0, np.nan], [5.0, 8.0]], dtype=np.float64)
        sk = SkImputer(strategy="mean").fit(X)
        ing = ing_pre.SimpleImputer(strategy="mean")
        ing.fit(X, np.zeros(X.shape[0]))
        np.testing.assert_allclose(ing.statistics(), sk.statistics_, atol=1e-12)
        query = np.array([[np.nan, np.nan]], dtype=np.float64)
        np.testing.assert_allclose(ing.transform(query), sk.transform(query), atol=1e-12)

    def test_simple_imputer_median_skips_nan(self):
        X = np.array([[1.0, 10.0], [np.nan, 1.0], [4.0, np.nan], [9.0, 3.0], [2.0, 7.0]], dtype=np.float64)
        sk = SkImputer(strategy="median").fit(X)
        ing = ing_pre.SimpleImputer(strategy="median")
        ing.fit(X, np.zeros(X.shape[0]))
        np.testing.assert_allclose(ing.statistics(), sk.statistics_, atol=1e-12)

    def test_isotonic_matches_sklearn(self):
        x = np.array([0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        y = np.array([1.0, 3.0, 2.0, 4.0, 3.5, 6.0, 5.0, 8.0])
        X = x.reshape(-1, 1)
        sk = SkIsotonic(increasing=True, out_of_bounds="clip").fit(x, y)
        ing = ing_iso.IsotonicRegression(increasing=True)
        ing.fit(X, y)
        grid = np.linspace(0.0, 6.0, 13).reshape(-1, 1)
        np.testing.assert_allclose(ing.predict(grid), sk.predict(grid.ravel()), atol=1e-8)

        sk_down = SkIsotonic(increasing=False, out_of_bounds="clip").fit(x, y)
        ing_down = ing_iso.IsotonicRegression(increasing=False)
        ing_down.fit(X, y)
        np.testing.assert_allclose(ing_down.predict(grid), sk_down.predict(grid.ravel()), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
