#!/usr/bin/env python3
"""Threshold, frozen, and nested set_params behavior versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.frozen import FrozenEstimator as SkFrozenEstimator
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Ridge as SkRidge
from sklearn.model_selection import FixedThresholdClassifier as SkFixedThreshold
from sklearn.naive_bayes import GaussianNB as SkGaussianNB
from sklearn.pipeline import FeatureUnion as SkFeatureUnion
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import MinMaxScaler as SkMinMaxScaler
from sklearn.preprocessing import StandardScaler as SkStandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.compose as ing_compose
import ingenuityml.frozen as ing_frozen
import ingenuityml.linear_model as ing_linear
import ingenuityml.model_selection as ing_ms
import ingenuityml.naive_bayes as ing_nb
import ingenuityml.pipeline as ing_pipeline
import ingenuityml.preprocessing as ing_pre


class TestWrappers(unittest.TestCase):
    def test_fixed_threshold_matches_sklearn(self):
        rng = np.random.RandomState(0)
        X = rng.randn(80, 3)
        y = (X[:, 0] + 0.2 * X[:, 1] > 0).astype(float)
        threshold = 0.7
        ing = ing_ms.FixedThresholdClassifier(ing_nb.GaussianNB(), threshold=threshold)
        ing.fit(X, y)
        sk = SkFixedThreshold(SkGaussianNB(), threshold=threshold, response_method="predict_proba")
        sk.fit(X, y)
        np.testing.assert_array_equal(ing.predict(X), sk.predict(X))
        positive = ing.predict_proba(X)[:, 1]
        expected = np.where(positive >= threshold, 1, 0)
        np.testing.assert_array_equal(ing.predict(X), expected)

    def test_frozen_estimator_matches_sklearn(self):
        rng = np.random.RandomState(1)
        X = rng.randn(30, 2)
        y = X @ np.array([1.5, -0.7]) + 0.2
        model = ing_linear.LinearRegression().fit(X, y)
        frozen = ing_frozen.FrozenEstimator(model)
        before = np.array(frozen.predict(X))
        frozen.fit(X, np.zeros_like(y))
        np.testing.assert_allclose(frozen.predict(X), before)
        sk = SkFrozenEstimator(SkLinearRegression().fit(X, y))
        sk.fit(X, np.zeros_like(y))
        np.testing.assert_allclose(frozen.predict(X), sk.predict(X), atol=1e-8)

    def test_nested_set_params_match_sklearn(self):
        rng = np.random.RandomState(2)
        X = rng.randn(40, 4)
        y = X @ np.array([0.4, -0.2, 0.1, 0.8])
        scale = ing_pre.StandardScaler(with_mean=True)
        ridge = ing_linear.Ridge(alpha=1.0)
        pipe = ing_pipeline.Pipeline([("scale", scale), ("model", ridge)])
        pipe.set_params({"scale__with_mean": "false", "model__alpha": "2.5"})
        predicted = pipe.fit(X, y).predict(X)
        sk = SkPipeline([
            ("scale", SkStandardScaler(with_mean=False)),
            ("model", SkRidge(alpha=2.5)),
        ])
        np.testing.assert_allclose(predicted, sk.fit(X, y).predict(X), atol=1e-6)

        first = ing_pre.StandardScaler()
        second = ing_pre.MinMaxScaler()
        union = ing_pipeline.FeatureUnion([("first", first), ("second", second)])
        union.set_params({"first__with_mean": "false", "second__feature_range_min": "-1", "second__feature_range_max": "1"})
        transformed = union.fit(X, y).transform(X)
        sk_union = SkFeatureUnion([
            ("first", SkStandardScaler(with_mean=False)),
            ("second", SkMinMaxScaler(feature_range=(-1, 1))),
        ])
        np.testing.assert_allclose(transformed, sk_union.fit_transform(X), atol=1e-8)

        left = ing_pre.StandardScaler()
        right = ing_pre.MinMaxScaler()
        columns = ing_compose.ColumnTransformer(
            [("left", left, [0, 1]), ("right", right, [2, 3])],
            remainder="drop",
        )
        columns.set_params({"left__with_std": "false", "right__feature_range_min": "0", "right__feature_range_max": "2"})
        column_out = columns.fit(X, y).transform(X)
        from sklearn.compose import ColumnTransformer as SkColumnTransformer
        sk_columns = SkColumnTransformer(
            [("left", SkStandardScaler(with_std=False), [0, 1]), ("right", SkMinMaxScaler(feature_range=(0, 2)), [2, 3])],
            remainder="drop",
        )
        np.testing.assert_allclose(column_out, sk_columns.fit_transform(X), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
