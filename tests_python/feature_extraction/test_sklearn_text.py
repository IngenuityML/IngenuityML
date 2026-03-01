#!/usr/bin/env python3
"""Text and dict feature extraction versus sklearn."""

import os
import sys
import unittest

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer as SkDictVectorizer
from sklearn.feature_extraction import FeatureHasher as SkFeatureHasher
from sklearn.feature_extraction.text import CountVectorizer as SkCountVectorizer
from sklearn.feature_extraction.text import HashingVectorizer as SkHashingVectorizer
from sklearn.feature_extraction.text import TfidfTransformer as SkTfidfTransformer
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidfVectorizer
from sklearn.utils.murmurhash import murmurhash3_32

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.feature_extraction as ing_text

CORPUS = [
    "This is the first document.",
    "This document is the second document.",
    "And this is the third one.",
    "Is this the first document?",
]


class TestTextFeatures(unittest.TestCase):
    def test_murmurhash_matches_sklearn(self):
        for token in ["document", "first", "this is", "a", "third"]:
            self.assertEqual(int(ing_text.murmurhash3_32(token, 0)), int(murmurhash3_32(token, seed=0)))

    def test_count_and_tfidf_match_sklearn(self):
        counts = ing_text.CountVectorizer().fit_transform(CORPUS)
        sk_counts = SkCountVectorizer().fit_transform(CORPUS).toarray()
        np.testing.assert_allclose(counts, sk_counts)

        bigrams = ing_text.CountVectorizer(min_n=1, max_n=2).fit_transform(CORPUS)
        sk_bigrams = SkCountVectorizer(ngram_range=(1, 2)).fit_transform(CORPUS).toarray()
        np.testing.assert_allclose(bigrams, sk_bigrams)

        tfidf = ing_text.TfidfTransformer().fit_transform(counts, np.zeros(counts.shape[0]))
        sk_tfidf = SkTfidfTransformer().fit_transform(sk_counts).toarray()
        np.testing.assert_allclose(tfidf, sk_tfidf, atol=1e-12)

        vectorized = ing_text.TfidfVectorizer().fit_transform(CORPUS)
        sk_vectorized = SkTfidfVectorizer().fit_transform(CORPUS).toarray()
        np.testing.assert_allclose(vectorized, sk_vectorized, atol=1e-12)

        held_out = ing_text.TfidfVectorizer().fit(CORPUS).transform(["This one is new."])
        sk_model = SkTfidfVectorizer().fit(CORPUS)
        np.testing.assert_allclose(held_out, sk_model.transform(["This one is new."]).toarray(), atol=1e-12)

    def test_hashing_vectorizer_matches_sklearn(self):
        hashed = ing_text.HashingVectorizer(n_features=32).fit_transform(CORPUS)
        sk_hashed = SkHashingVectorizer(n_features=32).fit_transform(CORPUS).toarray()
        np.testing.assert_allclose(hashed, sk_hashed, atol=1e-12)

    def test_dict_vectorizer_and_feature_hasher_match_sklearn(self):
        rows = [{"foo": 1.0, "bar": 2.0}, {"foo": 3.0, "baz": 1.0}, {"bar": 4.0, "missing": 0.0}]
        encoded = ing_text.DictVectorizer().fit_transform(rows)
        sk_encoded = SkDictVectorizer(sparse=False).fit_transform(rows)
        np.testing.assert_allclose(encoded, sk_encoded)
        transformed = ing_text.DictVectorizer().fit(rows).transform([{"foo": 4.0, "unseen": 3.0}])
        sk_dict = SkDictVectorizer(sparse=False).fit(rows)
        np.testing.assert_allclose(transformed, sk_dict.transform([{"foo": 4.0, "unseen": 3.0}]))

        mixed = [{"city": "paris", "temp": 2.0, "tags": ["a", "b"]}, {"city": "lyon", "temp": 3.0, "tags": ["b"]}]
        separated = ing_text.DictVectorizer(separator=":", sparse=False).fit(mixed)
        sk_separated = SkDictVectorizer(separator=":", sparse=False).fit(mixed)
        self.assertEqual(list(separated.feature_names()), list(sk_separated.feature_names_))
        np.testing.assert_allclose(separated.transform(mixed), sk_separated.transform(mixed))
        self.assertIn("city:paris", separated.feature_names())
        default_names = ing_text.DictVectorizer(sparse=False).fit(mixed).feature_names()
        self.assertIn("city=paris", default_names)
        self.assertNotIn("city:paris", default_names)

        sparse_encoded = ing_text.DictVectorizer(separator=":", sparse=True).fit_transform(mixed)
        self.assertTrue(sp.issparse(sparse_encoded))
        np.testing.assert_allclose(sparse_encoded.toarray(), sk_separated.transform(mixed))
        restored = separated.inverse_transform(separated.transform(mixed))
        reference = sk_separated.inverse_transform(sk_separated.transform(mixed))
        for ours, expected in zip(restored, reference):
            self.assertEqual(set(ours), set(expected))
            for key, value in expected.items():
                np.testing.assert_allclose(ours[key], float(value))

        hashed = ing_text.FeatureHasher(n_features=16).transform(rows)
        sk_hashed = SkFeatureHasher(n_features=16, input_type="dict").transform(rows).toarray()
        np.testing.assert_allclose(hashed, sk_hashed, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
