#!/usr/bin/env python3
"""OPTICS versus sklearn on the documented graph and cluster extraction."""

import os
import sys
import unittest

import numpy as np
from sklearn.cluster import OPTICS as SkOPTICS
from sklearn.datasets import make_blobs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.cluster as ing_cluster

EXAMPLE = np.array([[1, 2], [2, 5], [3, 6], [8, 7], [8, 8], [7, 3]], dtype=float)


def assert_graph(test, actual, expected):
    np.testing.assert_array_equal(actual.ordering(), expected.ordering_)
    np.testing.assert_array_equal(actual.predecessor(), expected.predecessor_)
    np.testing.assert_allclose(actual.core_distances(), expected.core_distances_, rtol=0, atol=0)
    np.testing.assert_allclose(actual.reachability(), expected.reachability_, rtol=0, atol=0)
    np.testing.assert_array_equal(actual.labels(), expected.labels_)


class TestOPTICS(unittest.TestCase):
    def test_documented_xi_example_matches_sklearn(self):
        actual = ing_cluster.OPTICS(min_samples=2).fit(EXAMPLE)
        expected = SkOPTICS(min_samples=2).fit(EXAMPLE)
        assert_graph(self, actual, expected)
        self.assertEqual(list(actual.labels()), [0, 0, 0, 1, 1, 1])

    def test_dbscan_extraction_matches_sklearn(self):
        actual = ing_cluster.OPTICS(min_samples=2, cluster_method="dbscan", eps=4.5).fit(EXAMPLE)
        expected = SkOPTICS(min_samples=2, cluster_method="dbscan", eps=4.5).fit(EXAMPLE)
        assert_graph(self, actual, expected)

    def test_blobs_match_sklearn(self):
        features, _ = make_blobs(n_samples=60, centers=3, cluster_std=0.35, random_state=0)
        features = np.asarray(features, dtype=float)
        actual = ing_cluster.OPTICS(min_samples=5, xi=0.05).fit(features)
        expected = SkOPTICS(min_samples=5, xi=0.05).fit(features)
        assert_graph(self, actual, expected)


if __name__ == "__main__":
    unittest.main()
