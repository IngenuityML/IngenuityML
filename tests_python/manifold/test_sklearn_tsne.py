#!/usr/bin/env python3
"""Exact t-SNE versus sklearn, including the per-point perplexity bandwidth."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.manifold import _t_sne
from sklearn.metrics.pairwise import pairwise_distances

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.decomposition as ing_decomposition


class TestTSNE(unittest.TestCase):
    def test_first_updates_match_sklearn(self):
        features, _ = make_blobs(n_samples=36, centers=3, n_features=4, random_state=0)
        features = np.asarray(features, dtype=float)
        actual = ing_decomposition.TSNE(
            n_components=2, perplexity=5.0, early_exaggeration=12.0, learning_rate=200.0, max_iter=2,
            random_state=0, method="exact",
        ).fit_transform(features, np.zeros(len(features)))

        scores = PCA(n_components=2, random_state=0).fit_transform(features).astype(np.float32)
        start = (scores / np.std(scores[:, 0]) * 1e-4).astype(np.float32)
        distances = pairwise_distances(features, metric="euclidean", squared=True).astype(np.float32)
        joint = _t_sne._joint_probabilities(distances, 5.0, 0) * 12.0
        expected, _, _ = _t_sne._gradient_descent(
            _t_sne._kl_divergence,
            start.ravel().copy(),
            0,
            2,
            n_iter_check=50,
            n_iter_without_progress=250,
            momentum=0.5,
            learning_rate=200.0,
            args=[joint, 1, features.shape[0], 2],
            kwargs={"skip_num_points": 0},
        )
        np.testing.assert_allclose(np.asarray(actual).ravel(), expected, atol=1e-6, rtol=1e-6)

    def test_barnes_hut_first_updates_match_sklearn(self):
        features, _ = make_blobs(n_samples=40, centers=3, n_features=4, random_state=1)
        features = np.asarray(features, dtype=float)
        actual = ing_decomposition.TSNE(
            n_components=2,
            perplexity=5.0,
            early_exaggeration=12.0,
            learning_rate=200.0,
            max_iter=2,
            random_state=0,
            method="barnes_hut",
            angle=0.5,
        ).fit_transform(features, np.zeros(len(features)))

        from sklearn.neighbors import NearestNeighbors

        n_neighbors = min(features.shape[0] - 1, int(3.0 * 5.0 + 1))
        neighbors = NearestNeighbors(n_neighbors=n_neighbors, algorithm="brute")
        neighbors.fit(features)
        distances = neighbors.kneighbors_graph(mode="distance")
        distances.data **= 2
        joint = _t_sne._joint_probabilities_nn(distances, 5.0, 0) * 12.0
        scores = PCA(n_components=2, random_state=0).fit_transform(features).astype(np.float32)
        start = (scores / np.std(scores[:, 0]) * 1e-4).astype(np.float32)
        expected, _, _ = _t_sne._gradient_descent(
            _t_sne._kl_divergence_bh,
            start.ravel().copy(),
            0,
            2,
            n_iter_check=50,
            n_iter_without_progress=250,
            momentum=0.5,
            learning_rate=200.0,
            args=[joint, 1, features.shape[0], 2],
            kwargs={"angle": 0.5, "skip_num_points": 0, "verbose": 0, "num_threads": 1},
        )
        np.testing.assert_allclose(np.asarray(actual).ravel(), expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
