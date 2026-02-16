#!/usr/bin/env python3
"""ROC, precision-recall, pairwise distances, and classical MDS versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.manifold import ClassicalMDS as SkClassicalMDS
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import euclidean_distances as sk_euclidean
from sklearn.metrics import precision_recall_curve as sk_pr
from sklearn.metrics import roc_curve as sk_roc
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.manifold as ing_manifold
import ingenuityml.metrics as ing_metrics


def _align_signs(got, expected):
    aligned = np.array(got, copy=True)
    for j in range(aligned.shape[1]):
        if np.dot(aligned[:, j], expected[:, j]) < 0:
            aligned[:, j] *= -1
    return aligned


class TestCurvesAndDistances(unittest.TestCase):
    def test_roc_curve_and_auc_match_sklearn(self):
        y = np.array([0, 0, 1, 1, 1, 0, 1, 0], dtype=np.int32)
        scores = np.array([0.1, 0.4, 0.35, 0.8, 0.8, 0.2, 0.65, 0.05])
        fpr, tpr, thresholds = ing_metrics.roc_curve(y, scores)
        sk_fpr, sk_tpr, sk_thresholds = sk_roc(y, scores)
        np.testing.assert_allclose(fpr, sk_fpr, atol=1e-12)
        np.testing.assert_allclose(tpr, sk_tpr, atol=1e-12)
        np.testing.assert_allclose(thresholds, sk_thresholds, atol=1e-12)
        self.assertAlmostEqual(float(ing_metrics.auc(fpr, tpr)), float(sk_auc(sk_fpr, sk_tpr)), places=12)

    def test_precision_recall_curve_matches_sklearn(self):
        y = np.array([0, 0, 1, 1], dtype=np.int32)
        scores = np.array([0.1, 0.4, 0.35, 0.8])
        precision, recall, thresholds = ing_metrics.precision_recall_curve(y, scores)
        sk_precision, sk_recall, sk_thresholds = sk_pr(y, scores)
        np.testing.assert_allclose(precision, sk_precision, atol=1e-12)
        np.testing.assert_allclose(recall, sk_recall, atol=1e-12)
        np.testing.assert_allclose(thresholds, sk_thresholds, atol=1e-12)

    def test_euclidean_and_cosine_match_sklearn(self):
        rng = np.random.RandomState(0)
        X = rng.randn(12, 4)
        Y = rng.randn(7, 4)
        Y[0] = 0.0
        np.testing.assert_allclose(ing_metrics.euclidean_distances(X, Y), sk_euclidean(X, Y), atol=1e-10)
        np.testing.assert_allclose(ing_metrics.cosine_similarity(X, Y), sk_cosine(X, Y), atol=1e-10)

    def test_classical_mds_matches_sklearn(self):
        rng = np.random.RandomState(1)
        X = rng.randn(18, 5)
        sk = SkClassicalMDS(n_components=2).fit_transform(X)
        ing = ing_manifold.ClassicalMDS(n_components=2).fit_transform(X, np.zeros(X.shape[0]))
        np.testing.assert_allclose(_align_signs(ing, sk), sk, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
