#!/usr/bin/env python3
"""Tuned probability cutoff versus sklearn on GaussianNB scores."""

import os
import sys
import unittest

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import TunedThresholdClassifierCV as SkTuned
from sklearn.naive_bayes import GaussianNB as SkGaussianNB

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.model_selection as ing_ms
import ingenuityml.naive_bayes as ing_nb


class TestTunedThreshold(unittest.TestCase):
    def test_balanced_accuracy_threshold_matches_sklearn(self):
        rng = np.random.RandomState(0)
        features = rng.randn(90, 3)
        features[:30, 0] += 1.5
        labels = np.array([0] * 60 + [1] * 30, dtype=float)
        tuned = ing_ms.TunedThresholdClassifierCV(
            ing_nb.GaussianNB(), scoring="balanced_accuracy", thresholds=40, cv=3
        ).fit(features, labels)
        reference = SkTuned(
            SkGaussianNB(),
            scoring="balanced_accuracy",
            thresholds=40,
            cv=StratifiedKFold(n_splits=3, shuffle=False),
        ).fit(features, labels)
        self.assertAlmostEqual(tuned.best_threshold(), float(reference.best_threshold_), places=8)
        self.assertAlmostEqual(tuned.best_score(), float(reference.best_score_), places=8)
        np.testing.assert_array_equal(tuned.predict(features), reference.predict(features))

    def test_accuracy_threshold_matches_sklearn(self):
        rng = np.random.RandomState(1)
        features = rng.randn(80, 2)
        labels = (features[:, 0] + 0.2 * rng.randn(80) > 0).astype(float)
        tuned = ing_ms.TunedThresholdClassifierCV(
            ing_nb.GaussianNB(), scoring="accuracy", thresholds=25, cv=4
        ).fit(features, labels)
        reference = SkTuned(
            SkGaussianNB(),
            scoring="accuracy",
            thresholds=25,
            cv=StratifiedKFold(n_splits=4, shuffle=False),
        ).fit(features, labels)
        self.assertAlmostEqual(tuned.best_threshold(), float(reference.best_threshold_), places=8)
        np.testing.assert_array_equal(tuned.predict(features), reference.predict(features))


if __name__ == "__main__":
    unittest.main()
