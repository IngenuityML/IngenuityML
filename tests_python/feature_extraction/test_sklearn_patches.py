#!/usr/bin/env python3
"""Image patch extraction versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.feature_extraction.image import PatchExtractor as SkPatchExtractor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.feature_extraction as ing_features


class TestPatchExtractor(unittest.TestCase):
    def test_all_gray_and_color_patches_match_sklearn(self):
        gray = np.arange(2 * 6 * 7, dtype=float).reshape(2, 6, 7)
        color = np.arange(2 * 5 * 6 * 3, dtype=float).reshape(2, 5, 6, 3)
        for images, patch_size in ((gray, (2, 3)), (color, (2, 2))):
            reference = SkPatchExtractor(patch_size=patch_size).transform(images)
            ours = ing_features.PatchExtractor(patch_size=patch_size).transform(images)
            np.testing.assert_allclose(ours, reference, atol=0)

    def test_default_patch_size_matches_sklearn(self):
        images = np.arange(20 * 30, dtype=float).reshape(1, 20, 30)
        reference = SkPatchExtractor().transform(images)
        ours = ing_features.PatchExtractor().transform(images)
        np.testing.assert_allclose(ours, reference, atol=0)
        self.assertEqual(ours.shape[1:], (2, 3))

    def test_random_patch_sample_matches_sklearn(self):
        images = np.arange(2 * 8 * 9, dtype=float).reshape(2, 8, 9)
        reference = SkPatchExtractor(patch_size=(3, 4), max_patches=5, random_state=0).transform(images)
        ours = ing_features.PatchExtractor(patch_size=(3, 4), max_patches=5, random_state=0).transform(images)
        np.testing.assert_allclose(ours, reference, atol=0)

        full_count = (8 - 3 + 1) * (9 - 4 + 1)
        reference_full = SkPatchExtractor(patch_size=(3, 4), max_patches=full_count, random_state=1).transform(images[:1])
        ours_full = ing_features.PatchExtractor(patch_size=(3, 4), max_patches=full_count, random_state=1).transform(images[:1])
        np.testing.assert_allclose(ours_full, reference_full, atol=0)

    def test_patch_fraction_matches_sklearn(self):
        images = np.arange(3 * 7 * 8 * 2, dtype=float).reshape(3, 7, 8, 2)
        reference = SkPatchExtractor(patch_size=(2, 2), max_patches=0.25, random_state=2).fit_transform(images)
        model = ing_features.PatchExtractor(patch_size=(2, 2), max_patches=0.25, random_state=2)
        ours = model.fit(images, None).transform(images)
        np.testing.assert_allclose(ours, reference, atol=0)
        self.assertTrue(model.is_fitted())


if __name__ == "__main__":
    unittest.main()
