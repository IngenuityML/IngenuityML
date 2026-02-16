#!/usr/bin/env python3
"""SparseCoder orthogonal matching pursuit and thresholding versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.decomposition import SparseCoder as SkSparseCoder

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.decomposition as ing_decomp


def dictionary_and_data():
    rng = np.random.RandomState(0)
    dictionary = rng.randn(8, 5)
    dictionary /= np.linalg.norm(dictionary, axis=1, keepdims=True)
    data = rng.randn(6, 5)
    return dictionary, data


class TestSparseCoder(unittest.TestCase):
    def test_omp_codes_match_sklearn(self):
        dictionary, data = dictionary_and_data()
        coded = ing_decomp.SparseCoder(dictionary, algorithm="omp", n_nonzero=3).transform(data)
        reference = SkSparseCoder(
            dictionary=dictionary, transform_algorithm="omp", transform_n_nonzero_coefs=3
        ).transform(data)
        np.testing.assert_allclose(coded, reference, atol=1e-8)
        np.testing.assert_allclose(ing_decomp.SparseCoder(dictionary).inverse_transform(coded), coded @ dictionary, atol=1e-12)

    def test_threshold_codes_match_sklearn(self):
        dictionary, data = dictionary_and_data()
        coded = ing_decomp.SparseCoder(dictionary, algorithm="threshold", alpha=0.3, split_sign=True).transform(data)
        reference = SkSparseCoder(
            dictionary=dictionary,
            transform_algorithm="threshold",
            transform_alpha=0.3,
            split_sign=True,
        ).transform(data)
        np.testing.assert_allclose(coded, reference, atol=1e-12)
        coder = SkSparseCoder(
            dictionary=dictionary, transform_algorithm="threshold", transform_alpha=0.3, split_sign=True
        )
        recovered = ing_decomp.SparseCoder(dictionary, algorithm="threshold", alpha=0.3, split_sign=True).inverse_transform(
            coded
        )
        np.testing.assert_allclose(recovered, coder.inverse_transform(reference), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
