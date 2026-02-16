#!/usr/bin/env python3
"""Ward agglomerative clustering versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.cluster import AgglomerativeClustering as SkAgg
from sklearn.datasets import make_blobs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.cluster as ing_cluster


class TestAgglomerative(unittest.TestCase):
    def test_default_ward_matches_sklearn(self):
        features, _ = make_blobs(n_samples=40, centers=3, n_features=2, random_state=0)
        features = np.asarray(features, dtype=float)
        actual = ing_cluster.AgglomerativeClustering(n_clusters=3).fit(features, np.zeros(len(features)))
        expected = SkAgg(n_clusters=3).fit(features)
        np.testing.assert_array_equal(np.asarray(actual.labels()), expected.labels_)

    def test_two_clusters_match_sklearn(self):
        features, _ = make_blobs(n_samples=30, centers=2, n_features=3, cluster_std=0.6, random_state=1)
        features = np.asarray(features, dtype=float)
        actual = ing_cluster.AgglomerativeClustering().fit(features, np.zeros(len(features)))
        expected = SkAgg().fit(features)
        np.testing.assert_array_equal(np.asarray(actual.labels()), expected.labels_)


if __name__ == "__main__":
    unittest.main()
