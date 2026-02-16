#!/usr/bin/env python3
"""Spectral clustering embedding versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.manifold import spectral_embedding
from sklearn.metrics.pairwise import rbf_kernel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.cluster as ing_cluster


class TestSpectralClustering(unittest.TestCase):
    def test_rbf_embedding_matches_sklearn(self):
        generator = np.random.RandomState(0)
        features = generator.normal(size=(30, 2))
        features[:15] += np.array([3.0, 0.0])
        affinity = rbf_kernel(features, gamma=0.8)
        reference = spectral_embedding(
            affinity, n_components=2, random_state=0, drop_first=False, norm_laplacian=True
        )
        model = ing_cluster.SpectralClustering(n_clusters=2, affinity="rbf", gamma=0.8, random_state=0)
        model.fit(features, np.zeros(features.shape[0]))
        np.testing.assert_allclose(model.embedding(), reference, atol=1e-8)
        self.assertEqual(len(model.labels()), features.shape[0])
        self.assertEqual(set(np.asarray(model.labels()).tolist()), {0, 1})


if __name__ == "__main__":
    unittest.main()
