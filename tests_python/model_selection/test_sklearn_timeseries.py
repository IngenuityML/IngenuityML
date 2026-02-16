#!/usr/bin/env python3
"""TimeSeriesSplit and Normalizer versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.model_selection import TimeSeriesSplit as SkTimeSeriesSplit
from sklearn.preprocessing import Normalizer as SkNormalizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.model_selection as ing_ms
import ingenuityml.preprocessing as ing_pre


class TestTimeSeriesAndNormalizer(unittest.TestCase):
    def _assert_splits(self, ing, sk, X):
        ing_splits = list(ing.split(X))
        sk_splits = list(sk.split(X))
        self.assertEqual(len(ing_splits), len(sk_splits))
        for (train, test), (sk_train, sk_test) in zip(ing_splits, sk_splits):
            np.testing.assert_array_equal(train, sk_train)
            np.testing.assert_array_equal(test, sk_test)

    def test_timeseries_default_matches_sklearn_example(self):
        X = np.array([[1, 2], [3, 4], [1, 2], [3, 4], [1, 2], [3, 4]], dtype=float)
        self._assert_splits(ing_ms.TimeSeriesSplit(), SkTimeSeriesSplit(), X)

    def test_timeseries_test_size_gap_and_max_train_match_sklearn(self):
        X = np.arange(12, dtype=float).reshape(12, 1)
        self._assert_splits(
            ing_ms.TimeSeriesSplit(n_splits=3, test_size=2),
            SkTimeSeriesSplit(n_splits=3, test_size=2),
            X,
        )
        self._assert_splits(
            ing_ms.TimeSeriesSplit(n_splits=3, test_size=2, gap=2),
            SkTimeSeriesSplit(n_splits=3, test_size=2, gap=2),
            X,
        )
        self._assert_splits(
            ing_ms.TimeSeriesSplit(n_splits=3, test_size=2, max_train_size=4),
            SkTimeSeriesSplit(n_splits=3, test_size=2, max_train_size=4),
            X,
        )
        with self.assertRaises(ValueError):
            ing_ms.TimeSeriesSplit(n_splits=3, test_size=5).split(X)

    def test_normalizer_matches_sklearn(self):
        X = np.array(
            [[4, 1, 2, 2], [1, 3, 9, 3], [5, 7, 5, 1], [0, 0, 0, 0], [1e-12, -2e-12, 0, 3e-12]],
            dtype=float,
        )
        for norm in ("l1", "l2", "max"):
            model = ing_pre.Normalizer(norm)
            model.fit(X, np.zeros(X.shape[0]))
            actual = model.transform(X)
            expected = SkNormalizer(norm).fit_transform(X)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-16)
            if norm == "l2":
                np.testing.assert_array_equal(actual[:3], expected[:3])


if __name__ == "__main__":
    unittest.main()
