#!/usr/bin/env python3
"""MeanShift versus sklearn's flat-kernel clustering."""

import os
import sys
import unittest

import numpy as np
from sklearn.cluster import MeanShift as SkMeanShift
from sklearn.cluster import estimate_bandwidth
from sklearn.datasets import make_blobs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.cluster as ing_cluster


class TestMeanShift(unittest.TestCase):
    def test_documented_example_matches_sklearn(self):
        features = np.array([[1, 1], [2, 1], [1, 0], [4, 7], [3, 5], [3, 6]], dtype=float)
        actual = ing_cluster.MeanShift(bandwidth=2).fit(features)
        expected = SkMeanShift(bandwidth=2).fit(features)
        np.testing.assert_allclose(actual.cluster_centers(), expected.cluster_centers_, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(actual.labels(), expected.labels_)
        query = np.array([[0, 0], [5, 5]], dtype=float)
        np.testing.assert_array_equal(actual.predict(query), expected.predict(query))

    def test_bin_seeding_and_orphans_match_sklearn(self):
        features, _ = make_blobs(n_samples=80, centers=3, cluster_std=0.4, random_state=0)
        features = np.asarray(features, dtype=float)
        bandwidth = float(estimate_bandwidth(features, quantile=0.2, random_state=0))
        for bin_seeding, cluster_all in ((False, True), (True, True), (True, False)):
            actual = ing_cluster.MeanShift(
                bandwidth=bandwidth, bin_seeding=bin_seeding, cluster_all=cluster_all, min_bin_freq=1
            ).fit(features)
            expected = SkMeanShift(
                bandwidth=bandwidth, bin_seeding=bin_seeding, cluster_all=cluster_all, min_bin_freq=1
            ).fit(features)
            np.testing.assert_allclose(actual.cluster_centers(), expected.cluster_centers_, rtol=1e-10, atol=1e-10)
            np.testing.assert_array_equal(actual.labels(), expected.labels_)

    def test_default_bandwidth_matches_sklearn(self):
        features, _ = make_blobs(n_samples=40, centers=2, cluster_std=0.5, random_state=1)
        features = np.asarray(features, dtype=float)
        actual = ing_cluster.MeanShift().fit(features)
        expected = SkMeanShift().fit(features)
        np.testing.assert_allclose(actual.cluster_centers(), expected.cluster_centers_, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(actual.labels(), expected.labels_)


if __name__ == "__main__":
    unittest.main()
