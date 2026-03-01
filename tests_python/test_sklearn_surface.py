"""Presence and numerical checks for the sklearn surface added in one pass."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import ingenuityml as ing
from sklearn.datasets import make_classification
from sklearn.metrics import fbeta_score as sk_fbeta
from sklearn.metrics import mean_squared_log_error as sk_msle
from sklearn.metrics import pairwise_distances as sk_pairwise
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf
from sklearn.svm import l1_min_c as sk_l1_min_c


class SurfaceTests(unittest.TestCase):
    def test_names_exist(self):
        required = {
            "metrics": [
                "fbeta_score", "precision_recall_fscore_support", "mean_squared_log_error",
                "root_mean_squared_log_error", "mean_pinball_loss", "d2_log_loss_score",
                "d2_brier_score", "coverage_error", "label_ranking_loss",
                "label_ranking_average_precision_score", "dcg_score", "ndcg_score", "det_curve",
                "rand_score", "pair_confusion_matrix", "mutual_info_score",
                "homogeneity_completeness_v_measure", "class_likelihood_ratios",
                "multilabel_confusion_matrix", "consensus_score", "confusion_matrix_at_thresholds",
                "metric_at_thresholds", "get_scorer", "get_scorer_names", "check_scoring",
                "pairwise_distances", "rbf_kernel", "DistanceMetric", "RocCurveDisplay",
                "ConfusionMatrixDisplay",
            ],
            "gaussian_process": ["RBF", "Matern", "WhiteKernel", "Sum", "Product"],
            "cluster": ["k_means", "dbscan", "estimate_bandwidth", "ward_tree"],
            "linear_model": ["lasso_path", "enet_path", "ridge_regression", "orthogonal_mp", "lars_path"],
            "svm": ["l1_min_c"],
            "preprocessing": ["scale", "normalize", "label_binarize", "add_dummy_feature"],
            "feature_selection": ["chi2", "f_classif", "f_oneway", "r_regression"],
            "neighbors": ["KDTree", "BallTree", "kneighbors_graph"],
            "inspection": ["partial_dependence", "permutation_importance", "PartialDependenceDisplay"],
            "model_selection": ["check_cv", "permutation_test_score", "LearningCurveDisplay"],
            "tree": ["export_text", "export_graphviz", "plot_tree"],
            "feature_extraction": ["extract_patches_2d", "strip_accents_ascii", "grid_to_graph"],
        }
        missing = []
        for module_name, names in required.items():
            module = getattr(ing, module_name)
            for name in names:
                if not hasattr(module, name):
                    missing.append(f"{module_name}.{name}")
        self.assertEqual(missing, [])

    def test_fbeta_and_msle_match_sklearn(self):
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        self.assertAlmostEqual(ing.metrics.fbeta_score(y_true, y_pred, beta=2.0), sk_fbeta(y_true, y_pred, beta=2.0))
        yt = np.array([0.2, 1.0, 3.0])
        yp = np.array([0.1, 1.2, 2.5])
        self.assertAlmostEqual(ing.metrics.mean_squared_log_error(yt, yp), sk_msle(yt, yp))

    def test_distances_kernel_and_l1_min_c(self):
        rng = np.random.RandomState(0)
        X = rng.normal(size=(12, 4))
        np.testing.assert_allclose(ing.metrics.pairwise_distances(X), sk_pairwise(X), atol=1e-8)
        np.testing.assert_allclose(ing.metrics.rbf_kernel(X, gamma=0.3), sk_rbf(X, gamma=0.3), atol=1e-8)
        y = rng.randint(0, 2, size=12)
        self.assertAlmostEqual(ing.svm.l1_min_c(X, y), sk_l1_min_c(X, y))

    def test_kmeans_predict_and_score(self):
        X, y = make_classification(n_samples=40, n_features=4, n_informative=2, random_state=0)
        model = ing.cluster.KMeans(3, 50, 1e-4, "k-means++", 0)
        model.fit(X, y.astype(float))
        labels = np.asarray(model.predict(X))
        self.assertEqual(labels.shape, (40,))
        score = model.score(X, y)
        self.assertTrue(np.isfinite(score))

    def test_rbf_kernel_gram(self):
        X = np.random.RandomState(1).normal(size=(6, 2))
        gram = ing.gaussian_process.RBF(length_scale=1.0)(X)
        self.assertEqual(gram.shape, (6, 6))
        np.testing.assert_allclose(np.diag(gram), np.ones(6), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
