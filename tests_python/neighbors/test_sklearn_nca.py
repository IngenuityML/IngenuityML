#!/usr/bin/env python3
"""Neighborhood component analysis versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.neighbors import NeighborhoodComponentsAnalysis as SkNCA

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.neighbors as ing_neighbors


def labeled_cloud():
    generator = np.random.RandomState(0)
    features = generator.normal(size=(24, 3))
    labels = np.array([0] * 8 + [1] * 8 + [2] * 8, dtype=float)
    return features, labels


class TestNeighborhoodComponentsAnalysis(unittest.TestCase):
    def test_identity_components_match_sklearn(self):
        features, labels = labeled_cloud()
        reference = SkNCA(init="identity", max_iter=30, tol=1e-5).fit(features, labels)
        model = ing_neighbors.NeighborhoodComponentsAnalysis(init="identity", max_iter=30, tol=1e-5)
        model.fit(features, labels)
        np.testing.assert_allclose(np.asarray(model.components()), reference.components_, atol=1e-8)
        np.testing.assert_allclose(np.asarray(model.transform(features)), reference.transform(features), atol=1e-8)
        self.assertEqual(model.n_iter(), reference.n_iter_ - 1)

    def test_reduced_identity_map_matches_sklearn(self):
        generator = np.random.RandomState(1)
        features = generator.normal(size=(30, 4))
        labels = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=float)
        reference = SkNCA(n_components=2, init="identity", max_iter=40, tol=1e-5).fit(features, labels)
        model = ing_neighbors.NeighborhoodComponentsAnalysis(n_components=2, init="identity", max_iter=40, tol=1e-5)
        model.fit(features, labels)
        np.testing.assert_allclose(np.asarray(model.components()), reference.components_, atol=1e-8)

    def test_default_auto_init_matches_identity_solution(self):
        features, labels = labeled_cloud()
        reference = SkNCA(max_iter=30, tol=1e-5).fit(features, labels)
        model = ing_neighbors.NeighborhoodComponentsAnalysis(max_iter=30, tol=1e-5)
        model.fit(features, labels)
        np.testing.assert_allclose(np.asarray(model.components()), reference.components_, atol=1e-8)

    def test_auto_pca_init_matches_sklearn(self):
        generator = np.random.RandomState(2)
        features = generator.normal(size=(40, 6))
        labels = np.array([0] * 20 + [1] * 20, dtype=float)
        reference = SkNCA(n_components=3, max_iter=10, tol=1e-8).fit(features, labels)
        model = ing_neighbors.NeighborhoodComponentsAnalysis(n_components=3, max_iter=10, tol=1e-8)
        model.fit(features, labels)
        np.testing.assert_allclose(np.asarray(model.components()), reference.components_, atol=1e-6)

    def test_auto_pca_covariance_solver_matches_sklearn(self):
        generator = np.random.RandomState(3)
        features = generator.normal(size=(80, 4))
        labels = np.array([0] * 40 + [1] * 40, dtype=float)
        reference = SkNCA(n_components=3, max_iter=15, tol=1e-5).fit(features, labels)
        model = ing_neighbors.NeighborhoodComponentsAnalysis(n_components=3, max_iter=15, tol=1e-5)
        model.fit(features, labels)
        np.testing.assert_allclose(np.asarray(model.components()), reference.components_, atol=1e-6)

    def test_auto_lda_init_matches_sklearn(self):
        generator = np.random.RandomState(4)
        features = generator.normal(size=(36, 5))
        labels = np.array([0] * 9 + [1] * 9 + [2] * 9 + [3] * 9, dtype=float)
        reference = SkNCA(n_components=2, max_iter=20, tol=1e-5).fit(features, labels)
        model = ing_neighbors.NeighborhoodComponentsAnalysis(n_components=2, max_iter=20, tol=1e-5)
        model.fit(features, labels)
        np.testing.assert_allclose(np.asarray(model.components()), reference.components_, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
