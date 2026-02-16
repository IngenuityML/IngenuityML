#!/usr/bin/env python3
"""Random trees embedding versus sklearn's one-hot leaves."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.ensemble import RandomTreesEmbedding as SkEmbed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.ensemble as ing_ensemble


class TestRandomTreesEmbedding(unittest.TestCase):
    def test_docstring_example(self):
        features = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
        actual = ing_ensemble.RandomTreesEmbedding(n_estimators=5, random_state=0, max_depth=1).fit_transform(
            features, np.zeros(len(features))
        )
        expected = SkEmbed(n_estimators=5, random_state=0, max_depth=1, sparse_output=False).fit_transform(features)
        np.testing.assert_array_equal(np.asarray(actual), expected)

    def test_default_depth_on_blobs(self):
        features, _ = make_blobs(n_samples=24, centers=3, n_features=4, random_state=2)
        features = np.asarray(features, dtype=float)
        actual = ing_ensemble.RandomTreesEmbedding(n_estimators=8, random_state=1).fit_transform(
            features, np.zeros(len(features))
        )
        expected = SkEmbed(n_estimators=8, random_state=1, sparse_output=False).fit_transform(features)
        np.testing.assert_array_equal(np.asarray(actual), expected)


if __name__ == "__main__":
    unittest.main()
