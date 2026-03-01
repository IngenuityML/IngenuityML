import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml
from sklearn.feature_selection import r_regression as sk_r
from sklearn.metrics import det_curve as sk_det
from sklearn.metrics import fbeta_score as sk_fbeta
from sklearn.metrics import pairwise_distances as sk_pairwise
from sklearn.metrics.pairwise import manhattan_distances as sk_manhattan
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf
from sklearn.neighbors import KDTree as SkKDTree
from sklearn.preprocessing import label_binarize as sk_binarize
from sklearn.preprocessing import scale as sk_scale
from sklearn.svm import l1_min_c as sk_l1
from sklearn.linear_model import ridge_regression as sk_ridge
from sklearn.svm import LinearSVR as SkLinearSVR


class TestSklearnSurface(unittest.TestCase):
    def test_fbeta_and_det_curve(self):
        y_true = np.array([0, 0, 1, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        score = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.05])
        self.assertAlmostEqual(
            ingenuityml.metrics.fbeta_score(y_true, y_pred, beta=0.5),
            sk_fbeta(y_true, y_pred, beta=0.5),
        )
        ours = ingenuityml.metrics.det_curve(y_true, score)
        reference = sk_det(y_true, score)
        for left, right in zip(ours, reference):
            np.testing.assert_allclose(left, right, atol=1e-8)

    def test_kernels_and_distances(self):
        rng = np.random.RandomState(0)
        features = rng.normal(size=(12, 3))
        other = rng.normal(size=(5, 3))
        np.testing.assert_allclose(
            ingenuityml.metrics.rbf_kernel(features, other, gamma=0.4),
            sk_rbf(features, other, gamma=0.4),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            ingenuityml.metrics.manhattan_distances(features, other),
            sk_manhattan(features, other),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            ingenuityml.metrics.pairwise_distances(features, metric="euclidean"),
            sk_pairwise(features, metric="euclidean"),
            atol=1e-8,
        )
        gram = ingenuityml.gaussian_process.RBF(length_scale=1.5)(features)
        self.assertEqual(gram.shape, (12, 12))
        np.testing.assert_allclose(gram, gram.T, atol=1e-8)

    def test_ridge_scale_binarize_correlation(self):
        rng = np.random.RandomState(1)
        features = rng.normal(size=(20, 4))
        target = features @ np.array([0.5, -1.0, 0.2, 0.0])
        np.testing.assert_allclose(
            ingenuityml.linear_model.ridge_regression(features, target, alpha=0.7),
            sk_ridge(features, target, alpha=0.7),
            atol=1e-8,
        )
        np.testing.assert_allclose(ingenuityml.preprocessing.scale(features), sk_scale(features), atol=1e-8)
        labels = np.array([0, 1, 2, 1, 0])
        np.testing.assert_allclose(
            ingenuityml.preprocessing.label_binarize(labels, classes=[0, 1, 2]),
            sk_binarize(labels, classes=[0, 1, 2]),
        )
        np.testing.assert_allclose(
            ingenuityml.feature_selection.r_regression(features, target),
            sk_r(features, target),
            atol=1e-8,
        )

    def test_l1_min_c_and_kdtree_and_display(self):
        features = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.3], [0.9, 0.8]])
        labels = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(ingenuityml.svm.l1_min_c(features, labels), sk_l1(features, labels))
        ours = ingenuityml.neighbors.KDTree(features)
        reference = SkKDTree(features)
        distances, indices = ours.query(features[:2], k=2)
        ref_dist, ref_ind = reference.query(features[:2], k=2)
        np.testing.assert_allclose(distances, ref_dist, atol=1e-8)
        np.testing.assert_array_equal(indices, ref_ind)
        display = ingenuityml.metrics.RocCurveDisplay.from_predictions(labels, features[:, 0])
        self.assertEqual(len(display.fpr), len(display.tpr))

    def test_linear_svr_sample_weight(self):
        rng = np.random.RandomState(4)
        features = rng.normal(size=(40, 3))
        target = features @ np.array([1.5, -0.7, 0.2]) + 0.4
        weight = np.linspace(0.3, 1.7, features.shape[0])
        weight[6] = 0.0
        reference = SkLinearSVR(
            C=1.0, epsilon=0.1, loss="epsilon_insensitive", dual=True,
            fit_intercept=True, tol=1e-4, max_iter=2000, random_state=0,
        )
        reference.fit(features, target, sample_weight=weight)
        model = ingenuityml.svm.LinearSVR(
            C=1.0, epsilon=0.1, max_iter=2000, random_state=0, tol=1e-4,
            fit_intercept=True, loss="epsilon_insensitive", dual="true",
        )
        model.fit(features, target, weight)
        np.testing.assert_allclose(model.coef(), np.ravel(reference.coef_), atol=1e-6)
        np.testing.assert_allclose(model.intercept(), np.ravel(reference.intercept_), atol=1e-6)

    def test_kmeans_exposes_predict_and_score(self):
        features = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.2, 4.8]])
        model = ingenuityml.cluster.KMeans(2, 20, 1e-4, "random", 0)
        model.fit(features)
        labels = np.asarray(model.predict(features))
        self.assertEqual(labels.shape, (4,))
        self.assertLess(model.score(features, np.zeros(4)), 0.0)


if __name__ == "__main__":
    unittest.main()
