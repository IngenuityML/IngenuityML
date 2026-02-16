#!/usr/bin/env python3
"""HDBSCAN labels and membership probabilities versus sklearn's brute-force path."""

import os
import sys
import unittest

import numpy as np
from sklearn.cluster import HDBSCAN as SkHDBSCAN
from sklearn.datasets import make_blobs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.cluster as ing_cluster


class TestHDBSCAN(unittest.TestCase):
    def test_blob_labels_and_probabilities_match_sklearn(self):
        features, _ = make_blobs(n_samples=80, centers=3, cluster_std=0.4, random_state=0)
        features = np.asarray(features, dtype=float)
        reference = SkHDBSCAN(min_cluster_size=8, min_samples=5, algorithm="brute", copy=True)
        reference.fit(features)
        model = ing_cluster.HDBSCAN(min_cluster_size=8, min_samples=5)
        model.fit(features)
        np.testing.assert_array_equal(np.asarray(model.labels()), reference.labels_)
        np.testing.assert_allclose(np.asarray(model.probabilities()), reference.probabilities_, atol=1e-8)

    def test_noise_points_match_sklearn(self):
        features, _ = make_blobs(n_samples=60, centers=2, cluster_std=0.35, random_state=1)
        features = np.vstack([features, np.array([[12.0, -9.0], [-11.0, 8.0]])])
        reference = SkHDBSCAN(min_cluster_size=6, algorithm="brute", copy=True)
        reference.fit(features)
        model = ing_cluster.HDBSCAN(min_cluster_size=6)
        model.fit(features)
        np.testing.assert_array_equal(np.asarray(model.labels()), reference.labels_)
        np.testing.assert_allclose(np.asarray(model.probabilities()), reference.probabilities_, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
