#!/usr/bin/env python3
"""MiniBatchKMeans versus sklearn's seeded mini-batch updates."""

import os
import sys
import unittest

import numpy as np
from sklearn.cluster import MiniBatchKMeans as SkMiniBatch
from sklearn.datasets import make_blobs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.cluster as ing_cluster

EXAMPLE = np.array(
    [[1, 2], [1, 4], [1, 0], [4, 2], [4, 0], [4, 4], [4, 5], [0, 1], [2, 2], [3, 2], [5, 5], [1, -1]],
    dtype=float,
)


class TestMiniBatchKMeans(unittest.TestCase):
    def test_documented_fit_matches_sklearn(self):
        actual = ing_cluster.MiniBatchKMeans(n_clusters=2, random_state=0, batch_size=6, max_iter=10).fit(EXAMPLE)
        expected = SkMiniBatch(n_clusters=2, random_state=0, batch_size=6, max_iter=10, n_init="auto").fit(EXAMPLE)
        np.testing.assert_allclose(actual.cluster_centers(), expected.cluster_centers_, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(actual.labels(), expected.labels_)
        query = np.array([[0, 0], [4, 4]], dtype=float)
        np.testing.assert_array_equal(actual.predict(query), expected.predict(query))

    def test_blobs_match_sklearn(self):
        features, _ = make_blobs(n_samples=90, centers=3, cluster_std=0.7, random_state=1)
        features = np.asarray(features, dtype=float)
        actual = ing_cluster.MiniBatchKMeans(
            n_clusters=3, random_state=0, batch_size=16, max_iter=20, reassignment_ratio=0.01
        ).fit(features)
        expected = SkMiniBatch(
            n_clusters=3, random_state=0, batch_size=16, max_iter=20, n_init="auto", reassignment_ratio=0.01
        ).fit(features)
        np.testing.assert_allclose(actual.cluster_centers(), expected.cluster_centers_, rtol=1e-8, atol=1e-8)
        np.testing.assert_array_equal(actual.labels(), expected.labels_)

    def test_random_init_matches_sklearn(self):
        generator = np.random.RandomState(5)
        features = generator.normal(size=(40, 3))
        actual = ing_cluster.MiniBatchKMeans(
            n_clusters=3, random_state=2, batch_size=8, max_iter=5, init="random", reassignment_ratio=0.0
        ).fit(features)
        expected = SkMiniBatch(
            n_clusters=3, random_state=2, batch_size=8, max_iter=5, init="random", n_init="auto", reassignment_ratio=0.0
        ).fit(features)
        np.testing.assert_allclose(actual.cluster_centers(), expected.cluster_centers_, rtol=1e-8, atol=1e-8)
        np.testing.assert_array_equal(actual.labels(), expected.labels_)

    def test_partial_fit_matches_sklearn(self):
        generator = np.random.RandomState(6)
        first = generator.normal(size=(24, 2))
        second = generator.normal(size=(18, 2))
        actual = ing_cluster.MiniBatchKMeans(
            n_clusters=2, random_state=1, batch_size=12, init="random", reassignment_ratio=0.0
        )
        expected = SkMiniBatch(
            n_clusters=2, random_state=1, batch_size=12, init="random", n_init="auto", reassignment_ratio=0.0
        )
        actual.partial_fit(first)
        expected.partial_fit(first)
        np.testing.assert_allclose(actual.cluster_centers(), expected.cluster_centers_, rtol=1e-8, atol=1e-8)
        actual.partial_fit(second)
        expected.partial_fit(second)
        np.testing.assert_allclose(actual.cluster_centers(), expected.cluster_centers_, rtol=1e-8, atol=1e-8)
        np.testing.assert_array_equal(actual.labels(), expected.labels_)


if __name__ == "__main__":
    unittest.main()
