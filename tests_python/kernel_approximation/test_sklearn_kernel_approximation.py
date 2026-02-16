#!/usr/bin/env python3
"""Kernel approximation maps versus sklearn on shared toy matrices."""

import os
import sys
import unittest

import numpy as np
from sklearn.kernel_approximation import AdditiveChi2Sampler as SkAdditiveChi2
from sklearn.kernel_approximation import Nystroem as SkNystroem
from sklearn.kernel_approximation import PolynomialCountSketch as SkPolynomialCountSketch
from sklearn.kernel_approximation import RBFSampler as SkRBFSampler
from sklearn.kernel_approximation import SkewedChi2Sampler as SkSkewedChi2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.kernel_approximation as ing_ka


class TestKernelApproximation(unittest.TestCase):
    def test_additive_chi2_matches_sklearn(self):
        rng = np.random.RandomState(0)
        features = rng.rand(12, 4)
        labels = np.zeros(12)
        for steps, interval in ((1, -1.0), (2, -1.0), (3, 0.3)):
            ing = ing_ka.AdditiveChi2Sampler(sample_steps=steps, sample_interval=interval)
            sk_interval = None if interval < 0 else interval
            sk = SkAdditiveChi2(sample_steps=steps, sample_interval=sk_interval)
            np.testing.assert_allclose(
                ing.fit_transform(features, labels),
                sk.fit_transform(features),
                atol=1e-12,
            )

    def test_rbf_sampler_matches_sklearn_fourier_map(self):
        rng = np.random.RandomState(1)
        features = rng.randn(8, 3)
        labels = np.zeros(8)
        reference = SkRBFSampler(gamma=0.8, n_components=7, random_state=1).fit(features)
        sampler = ing_ka.RBFSampler(gamma=0.8, n_components=7)
        sampler.set_fourier(reference.random_weights_, reference.random_offset_)
        query = rng.randn(3, 3)
        np.testing.assert_allclose(sampler.transform(features), reference.transform(features), atol=1e-12)
        np.testing.assert_allclose(sampler.transform(query), reference.transform(query), atol=1e-12)

        sampled = ing_ka.RBFSampler(gamma=0.8, n_components=7, random_state=1).fit(features, labels)
        np.testing.assert_allclose(sampled.random_weights(), reference.random_weights_, atol=1e-12)
        np.testing.assert_allclose(sampled.random_offset(), reference.random_offset_, atol=1e-12)
        np.testing.assert_allclose(sampled.transform(features), reference.transform(features), atol=1e-12)

        scaled = ing_ka.RBFSampler(gamma=-1.0, n_components=4, random_state=0).fit(features, labels)
        self.assertAlmostEqual(scaled.gamma_used(), 1.0 / (features.shape[1] * features.var()), places=12)
        weights = scaled.random_weights()
        offset = scaled.random_offset()
        expected = np.cos(features @ weights + offset) * np.sqrt(2.0 / 4)
        np.testing.assert_allclose(scaled.transform(features), expected, atol=1e-12)

    def test_skewed_chi2_matches_sklearn_fourier_map(self):
        rng = np.random.RandomState(2)
        features = np.abs(rng.randn(6, 3)) + 0.2
        reference = SkSkewedChi2(skewedness=0.4, n_components=5, random_state=2).fit(features)
        sampler = ing_ka.SkewedChi2Sampler(skewedness=0.4, n_components=5)
        sampler.set_fourier(reference.random_weights_, reference.random_offset_)
        np.testing.assert_allclose(sampler.transform(features), reference.transform(features), atol=1e-12)
        sampled = ing_ka.SkewedChi2Sampler(skewedness=0.4, n_components=5, random_state=2).fit(features, np.zeros(6))
        np.testing.assert_allclose(sampled.transform(features), reference.transform(features), atol=1e-12)

    def test_polynomial_count_sketch_matches_sklearn(self):
        rng = np.random.RandomState(3)
        features = rng.randn(5, 4)
        reference = SkPolynomialCountSketch(
            gamma=0.5, degree=3, coef0=0.2, n_components=8, random_state=1
        ).fit(features)
        sketch = ing_ka.PolynomialCountSketch(gamma=0.5, degree=3, coef0=0.2, n_components=8, random_state=1)
        sketch.set_hashes(reference.indexHash_.astype(float), reference.bitHash_.astype(float))
        query = rng.randn(2, 4)
        np.testing.assert_allclose(sketch.transform(features), reference.transform(features), atol=1e-8)
        np.testing.assert_allclose(sketch.transform(query), reference.transform(query), atol=1e-8)
        sampled = ing_ka.PolynomialCountSketch(
            gamma=0.5, degree=3, coef0=0.2, n_components=8, random_state=1
        ).fit(features, np.zeros(5))
        np.testing.assert_allclose(sampled.transform(features), reference.transform(features), atol=1e-8)

    def test_nystroem_matches_sklearn_on_the_same_basis(self):
        rng = np.random.RandomState(4)
        features = rng.randn(7, 3)
        labels = np.zeros(7)
        reference = SkNystroem(kernel="rbf", gamma=0.5, n_components=4, random_state=0).fit(features)
        basis = features[np.asarray(reference.component_indices_)]
        training = np.vstack([basis, features[:1]])
        mapped = ing_ka.Nystroem(kernel="rbf", gamma=0.5, n_components=4, random_state=-1)
        mapped.fit(training, np.zeros(training.shape[0]))
        query = rng.randn(3, 3)
        np.testing.assert_allclose(mapped.transform(basis), reference.transform(basis), atol=1e-8)
        np.testing.assert_allclose(mapped.transform(query), reference.transform(query), atol=1e-8)

        poly_reference = SkNystroem(
            kernel="polynomial", gamma=0.3, coef0=0.5, degree=2, n_components=7, random_state=1
        ).fit(features)
        ordered = features[np.asarray(poly_reference.component_indices_)]
        poly = ing_ka.Nystroem(
            kernel="poly", gamma=0.3, coef0=0.5, degree=2, n_components=7, random_state=-1
        )
        poly.fit(ordered, labels)
        np.testing.assert_allclose(poly.transform(ordered), poly_reference.transform(ordered), atol=1e-8)
        np.testing.assert_allclose(poly.transform(query), poly_reference.transform(query), atol=1e-8)
        seeded = ing_ka.Nystroem(kernel="rbf", gamma=0.5, n_components=4, random_state=0).fit(features, labels)
        np.testing.assert_allclose(seeded.transform(features), reference.transform(features), atol=1e-8)
        np.testing.assert_allclose(seeded.transform(query), reference.transform(query), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
