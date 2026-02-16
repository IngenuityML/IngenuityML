#!/usr/bin/env python3
"""Birch versus sklearn's clustering-feature tree and Ward labels."""

import os
import sys
import unittest

import numpy as np
from sklearn.cluster import Birch as SkBirch
from sklearn.datasets import make_blobs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.cluster as ing_cluster

EXAMPLE = np.array([[0, 1], [0.3, 1], [-0.3, 1], [0, -1], [0.3, -1], [-0.3, -1]], dtype=float)


class TestBirch(unittest.TestCase):
    def test_documented_example_matches_sklearn(self):
        actual = ing_cluster.Birch(n_clusters=None).fit(EXAMPLE)
        expected = SkBirch(n_clusters=None).fit(EXAMPLE)
        np.testing.assert_allclose(actual.subcluster_centers(), expected.subcluster_centers_, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(actual.labels(), expected.labels_)
        np.testing.assert_array_equal(actual.predict(EXAMPLE), expected.predict(EXAMPLE))

    def test_too_few_subclusters_keeps_identity_labels(self):
        actual = ing_cluster.Birch(n_clusters=3).fit(EXAMPLE)
        expected = SkBirch(n_clusters=3).fit(EXAMPLE)
        np.testing.assert_array_equal(actual.subcluster_labels(), expected.subcluster_labels_)
        np.testing.assert_array_equal(actual.labels(), expected.labels_)

    def test_split_tree_and_ward_labels_match_sklearn(self):
        features, _ = make_blobs(n_samples=80, centers=3, cluster_std=0.6, random_state=0)
        features = np.asarray(features, dtype=float)
        for threshold, branching, clusters in ((0.4, 20, 3), (0.15, 3, None), (0.15, 3, 3)):
            actual = ing_cluster.Birch(n_clusters=clusters, threshold=threshold, branching_factor=branching).fit(features)
            expected = SkBirch(n_clusters=clusters, threshold=threshold, branching_factor=branching).fit(features)
            np.testing.assert_allclose(actual.subcluster_centers(), expected.subcluster_centers_, rtol=1e-10, atol=1e-10)
            np.testing.assert_array_equal(actual.subcluster_labels(), expected.subcluster_labels_)
            np.testing.assert_array_equal(actual.labels(), expected.labels_)
            query = features[:7] + np.array([0.05, -0.02])
            np.testing.assert_array_equal(actual.predict(query), expected.predict(query))


if __name__ == "__main__":
    unittest.main()
