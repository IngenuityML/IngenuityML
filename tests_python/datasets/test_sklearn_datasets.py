#!/usr/bin/env python3
"""Bundled datasets and deterministic generators versus sklearn."""

import hashlib
import os
import sys
import tempfile
import unittest

import numpy as np
import sklearn.datasets
from scipy import sparse
from sklearn.datasets import (
    clear_data_home,
    fetch_20newsgroups,
    fetch_20newsgroups_vectorized,
    fetch_california_housing,
    fetch_covtype,
    fetch_species_distributions,
    fetch_kddcup99,
    fetch_lfw_pairs,
    fetch_lfw_people,
    fetch_olivetti_faces,
    fetch_openml,
    fetch_rcv1,
    dump_svmlight_file,
    get_data_home,
    load_files,
    load_sample_image,
    load_sample_images,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_linnerud,
    load_svmlight_file,
    load_svmlight_files,
    load_wine,
    make_biclusters,
    make_blobs,
    make_checkerboard,
    make_classification,
    make_circles,
    make_friedman1,
    make_friedman2,
    make_friedman3,
    make_gaussian_quantiles,
    make_hastie_10_2,
    make_low_rank_matrix,
    make_moons,
    make_multilabel_classification,
    make_regression,
    make_s_curve,
    make_sparse_coded_signal,
    make_sparse_spd_matrix,
    make_spd_matrix,
    make_sparse_uncorrelated,
    make_swiss_roll,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.datasets as ing_data


class TestDatasets(unittest.TestCase):
    def test_bundled_tables_match_sklearn(self):
        pairs = [
            (ing_data.load_iris, load_iris),
            (ing_data.load_wine, load_wine),
            (ing_data.load_breast_cancer, load_breast_cancer),
            (ing_data.load_diabetes, load_diabetes),
            (ing_data.load_digits, load_digits),
            (ing_data.load_linnerud, load_linnerud),
        ]
        for ours, reference in pairs:
            features, target = ours()
            expected_features, expected_target = reference(return_X_y=True)
            np.testing.assert_allclose(features, np.asarray(expected_features, dtype=float), atol=0)
            np.testing.assert_allclose(target.reshape(np.asarray(expected_target).shape), np.asarray(expected_target, dtype=float), atol=0)

    def test_circles_and_moons_match_unshuffled_sklearn(self):
        circles, circle_labels = ing_data.make_circles(n_samples=37, factor=0.6)
        expected_circles, expected_circle_labels = make_circles(
            n_samples=37, shuffle=False, noise=None, factor=0.6
        )
        np.testing.assert_allclose(circles, expected_circles, atol=1e-12)
        np.testing.assert_array_equal(circle_labels, expected_circle_labels)

        moons, moon_labels = ing_data.make_moons(n_samples=21)
        expected_moons, expected_moon_labels = make_moons(n_samples=21, shuffle=False, noise=None)
        np.testing.assert_allclose(moons, expected_moons, atol=1e-12)
        np.testing.assert_array_equal(moon_labels, expected_moon_labels)

    def test_seeded_generators_match_sklearn(self):
        blobs, blob_labels = ing_data.make_blobs(
            n_samples=40, n_features=3, centers=4, cluster_std=0.7, center_min=-8.0, center_max=8.0,
            shuffle=True, random_state=7,
        )
        expected_blobs, expected_blob_labels = make_blobs(
            n_samples=40, n_features=3, centers=4, cluster_std=0.7, center_box=(-8.0, 8.0),
            shuffle=True, random_state=7,
        )
        np.testing.assert_allclose(blobs, expected_blobs, atol=1e-12)
        np.testing.assert_array_equal(blob_labels, expected_blob_labels)

        friedman, friedman_target = ing_data.make_friedman1(n_samples=30, n_features=6, noise=0.2, random_state=3)
        expected_friedman, expected_friedman_target = make_friedman1(
            n_samples=30, n_features=6, noise=0.2, random_state=3
        )
        np.testing.assert_allclose(friedman, expected_friedman, atol=1e-12)
        np.testing.assert_allclose(friedman_target, expected_friedman_target, atol=1e-12)

        for ours, reference in (
            (ing_data.make_friedman2(25, 0.1, 4), make_friedman2(n_samples=25, noise=0.1, random_state=4)),
            (ing_data.make_friedman3(25, 0.1, 4), make_friedman3(n_samples=25, noise=0.1, random_state=4)),
        ):
            np.testing.assert_allclose(ours[0], reference[0], atol=1e-12)
            np.testing.assert_allclose(ours[1], reference[1], atol=1e-12)

        hastie, hastie_labels = ing_data.make_hastie_10_2(n_samples=50, random_state=2)
        expected_hastie, expected_hastie_labels = make_hastie_10_2(n_samples=50, random_state=2)
        np.testing.assert_allclose(hastie, expected_hastie, atol=1e-12)
        np.testing.assert_array_equal(hastie_labels, expected_hastie_labels)

        sparse, sparse_target = ing_data.make_sparse_uncorrelated(n_samples=35, n_features=6, random_state=5)
        expected_sparse, expected_sparse_target = make_sparse_uncorrelated(
            n_samples=35, n_features=6, random_state=5
        )
        np.testing.assert_allclose(sparse, expected_sparse, atol=1e-12)
        np.testing.assert_allclose(sparse_target, expected_sparse_target, atol=1e-12)

        roll, roll_position = ing_data.make_swiss_roll(n_samples=28, noise=0.05, random_state=1)
        expected_roll, expected_roll_position = make_swiss_roll(n_samples=28, noise=0.05, random_state=1)
        np.testing.assert_allclose(roll, expected_roll, atol=1e-12)
        np.testing.assert_allclose(roll_position, expected_roll_position, atol=1e-12)

        curve, curve_position = ing_data.make_s_curve(n_samples=28, noise=0.05, random_state=1)
        expected_curve, expected_curve_position = make_s_curve(n_samples=28, noise=0.05, random_state=1)
        np.testing.assert_allclose(curve, expected_curve, atol=1e-12)
        np.testing.assert_allclose(curve_position, expected_curve_position, atol=1e-12)

        quantiles, quantile_labels = ing_data.make_gaussian_quantiles(
            n_samples=40, n_features=3, n_classes=4, cov=1.5, shuffle=True, random_state=9
        )
        expected_quantiles, expected_quantile_labels = make_gaussian_quantiles(
            n_samples=40, n_features=3, n_classes=4, cov=1.5, shuffle=True, random_state=9
        )
        np.testing.assert_allclose(quantiles, expected_quantiles, atol=1e-12)
        np.testing.assert_array_equal(quantile_labels, expected_quantile_labels)

        regression, regression_target = ing_data.make_regression(
            n_samples=20, n_features=8, n_informative=3, n_targets=2, bias=0.4, noise=0.3,
            shuffle=True, random_state=6,
        )
        expected_regression, expected_regression_target = make_regression(
            n_samples=20, n_features=8, n_informative=3, n_targets=2, bias=0.4, noise=0.3,
            shuffle=True, random_state=6,
        )
        np.testing.assert_allclose(regression, expected_regression, atol=1e-12)
        np.testing.assert_allclose(regression_target, expected_regression_target, atol=1e-12)

        signal, dictionary, code = ing_data.make_sparse_coded_signal(12, 7, 5, 3, 8)
        expected_signal, expected_dictionary, expected_code = make_sparse_coded_signal(
            n_samples=12, n_components=7, n_features=5, n_nonzero_coefs=3, random_state=8
        )
        np.testing.assert_allclose(signal, expected_signal, atol=1e-12)
        np.testing.assert_allclose(dictionary, expected_dictionary, atol=1e-12)
        np.testing.assert_allclose(code, expected_code, atol=1e-12)

    def test_classification_matches_sklearn(self):
        cases = [
            dict(n_samples=80, n_features=10, n_informative=3, n_redundant=2, n_repeated=1, n_classes=2,
                 n_clusters_per_class=2, flip_y=0.05, class_sep=1.2, hypercube=True, shift=0.3, scale=1.4,
                 shuffle=True, random_state=4),
            dict(n_samples=40, n_features=6, n_informative=2, n_redundant=1, n_repeated=0, n_classes=2,
                 n_clusters_per_class=2, flip_y=0.0, class_sep=1.0, hypercube=False, shift=0.0, scale=1.0,
                 shuffle=True, random_state=11),
            dict(n_samples=30, n_features=12, n_informative=10, n_redundant=0, n_repeated=0, n_classes=2,
                 n_clusters_per_class=1, flip_y=0.1, class_sep=0.8, hypercube=True, shift=-0.2, scale=2.0,
                 shuffle=False, random_state=13),
        ]
        for case in cases:
            features, labels = ing_data.make_classification(**case)
            expected_features, expected_labels = make_classification(**case)
            np.testing.assert_allclose(features, expected_features, atol=1e-12)
            np.testing.assert_array_equal(labels, expected_labels)

        low_rank = ing_data.make_low_rank_matrix(
            n_samples=6, n_features=5, effective_rank=2, tail_strength=0.4, random_state=1
        )
        np.testing.assert_allclose(
            low_rank,
            make_low_rank_matrix(n_samples=6, n_features=5, effective_rank=2, tail_strength=0.4, random_state=1),
            atol=1e-10,
        )

    def test_block_generators_match_sklearn(self):
        cases = [
            dict(n_rows=40, n_cols=25, n_clusters=3, noise=0.1, minval=2.0, maxval=8.0, shuffle=True, random_state=7),
            dict(n_rows=200, n_cols=180, n_clusters=2, noise=0.0, minval=10.0, maxval=30.0, shuffle=True,
                 random_state=3),
            dict(n_rows=12, n_cols=9, n_clusters=5, noise=0.4, minval=-2.0, maxval=2.0, shuffle=False, random_state=19),
        ]
        for case in cases:
            reference_case = dict(case)
            reference_case["shape"] = (reference_case.pop("n_rows"), reference_case.pop("n_cols"))
            for ours, reference in ((ing_data.make_biclusters, make_biclusters),
                                    (ing_data.make_checkerboard, make_checkerboard)):
                values, rows, columns = ours(**case)
                expected_values, expected_rows, expected_columns = reference(**reference_case)
                np.testing.assert_allclose(values, expected_values, atol=1e-12)
                np.testing.assert_array_equal(rows, expected_rows)
                np.testing.assert_array_equal(columns, expected_columns)

    def test_multilabel_matches_sklearn(self):
        cases = [
            dict(n_samples=30, n_features=8, n_classes=4, n_labels=1, length=4, allow_unlabeled=True, random_state=5),
            dict(n_samples=20, n_features=12, n_classes=3, n_labels=2, length=50, allow_unlabeled=False, random_state=8),
        ]
        for case in cases:
            features, labels = ing_data.make_multilabel_classification(**case)
            expected_features, expected_labels = make_multilabel_classification(**case)
            np.testing.assert_array_equal(features, expected_features)
            np.testing.assert_array_equal(labels, expected_labels)

    def test_spd_matrix_matches_sklearn(self):
        cases = [
            dict(n_dim=4, random_state=0),
            dict(n_dim=6, random_state=3),
            dict(n_dim=1, random_state=8),
        ]
        for case in cases:
            np.testing.assert_allclose(ing_data.make_spd_matrix(**case), make_spd_matrix(**case), atol=1e-12)

    def test_sparse_spd_matches_sklearn(self):
        cases = [
            dict(n_dim=4, random_state=42),
            dict(n_dim=8, alpha=0.7, norm_diag=True, smallest_coef=0.05, largest_coef=0.4, random_state=2),
            dict(n_dim=3, alpha=0.5, norm_diag=False, smallest_coef=0.0, largest_coef=1.0, random_state=9),
        ]
        for case in cases:
            np.testing.assert_allclose(
                ing_data.make_sparse_spd_matrix(**case),
                make_sparse_spd_matrix(**case),
                atol=1e-12,
            )

    def test_svmlight_matches_sklearn(self):
        fixture_dir = os.path.join(os.path.dirname(sklearn.datasets.__file__), "tests", "data")
        classification = os.path.join(fixture_dir, "svmlight_classification.txt")
        features, labels = ing_data.load_svmlight_file(classification)
        expected_features, expected_labels = load_svmlight_file(classification)
        np.testing.assert_allclose(features, expected_features.toarray(), atol=1e-12)
        np.testing.assert_array_equal(np.ravel(labels), expected_labels)

        multilabel = os.path.join(fixture_dir, "svmlight_multilabel.txt")
        _, ours = ing_data.load_svmlight_file(multilabel, multilabel=True)
        _, expected = load_svmlight_file(multilabel, multilabel=True)
        self.assertEqual([tuple(row) for row in ours], list(expected))

        with tempfile.TemporaryDirectory() as directory:
            first = os.path.join(directory, "first.txt")
            second = os.path.join(directory, "second.txt")
            with open(first, "w", encoding="ascii") as handle:
                handle.write("1 qid:4 1:0.5 3:1.25\n0 qid:9 2:-2\n")
            with open(second, "w", encoding="ascii") as handle:
                handle.write("1 2:4\n")
            loaded = ing_data.load_svmlight_files([first, second], query_id=True)
            expected_loaded = load_svmlight_files([first, second], query_id=True)
            np.testing.assert_allclose(loaded[0], expected_loaded[0].toarray(), atol=1e-12)
            np.testing.assert_array_equal(np.ravel(loaded[1]), expected_loaded[1])
            np.testing.assert_array_equal(np.ravel(loaded[2]), expected_loaded[2])
            np.testing.assert_allclose(loaded[3], expected_loaded[3].toarray(), atol=1e-12)
            np.testing.assert_array_equal(np.ravel(loaded[4]), expected_loaded[4])

            matrix = np.array([[0.0, 1.5, 0.0], [2.0, 0.0, -3.25]])
            target = np.array([1.0, -1.0])
            dumped = os.path.join(directory, "dumped.txt")
            ing_data.dump_svmlight_file(matrix, target, dumped, zero_based=False, comment="round trip")
            reloaded, reloaded_target = load_svmlight_file(dumped)
            np.testing.assert_allclose(reloaded.toarray(), matrix, atol=1e-12)
            np.testing.assert_array_equal(reloaded_target, target)
            sklearn_dump = os.path.join(directory, "sklearn.txt")
            dump_svmlight_file(matrix, target, sklearn_dump, zero_based=False)
            ours_matrix, ours_target = ing_data.load_svmlight_file(sklearn_dump)
            np.testing.assert_allclose(ours_matrix, matrix, atol=1e-12)
            np.testing.assert_array_equal(np.ravel(ours_target), target)

            offset_file = os.path.join(directory, "offset.txt")
            payload = "1 1:1\n2 1:2\n3 1:3\n"
            with open(offset_file, "w", encoding="ascii") as handle:
                handle.write(payload)
            sliced, sliced_target = ing_data.load_svmlight_file(offset_file, n_features=2, offset=1, length=6)
            expected_slice, expected_slice_target = load_svmlight_file(
                offset_file, n_features=2, offset=1, length=6
            )
            np.testing.assert_allclose(sliced, expected_slice.toarray(), atol=1e-12)
            np.testing.assert_array_equal(np.ravel(sliced_target), expected_slice_target)

        with self.assertRaises(ValueError):
            invalid = os.path.join(fixture_dir, "svmlight_invalid_order.txt")
            ing_data.load_svmlight_file(invalid)

    def test_data_home_and_load_files_match_sklearn(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = os.path.join(directory, "cache")
            self.assertEqual(ing_data.get_data_home(cache), get_data_home(cache))
            self.assertTrue(os.path.isdir(cache))
            with open(os.path.join(cache, "marker.txt"), "w", encoding="ascii") as handle:
                handle.write("keep")
            ing_data.clear_data_home(cache)
            self.assertFalse(os.path.exists(cache))

            previous = os.environ.get("SCIKIT_LEARN_DATA")
            configured = os.path.join(directory, "from-env")
            os.environ["SCIKIT_LEARN_DATA"] = configured
            try:
                self.assertEqual(ing_data.get_data_home(), get_data_home())
            finally:
                if previous is None:
                    os.environ.pop("SCIKIT_LEARN_DATA", None)
                else:
                    os.environ["SCIKIT_LEARN_DATA"] = previous
                if os.path.isdir(configured):
                    os.rmdir(configured)

            container = os.path.join(directory, "texts")
            os.makedirs(os.path.join(container, "beta"))
            os.makedirs(os.path.join(container, "alpha"))
            samples = {
                os.path.join(container, "alpha", "b.txt"): "alpha second",
                os.path.join(container, "alpha", "a.txt"): "alpha first",
                os.path.join(container, "alpha", "note.md"): "skip me",
                os.path.join(container, "beta", "c.txt"): "beta only",
            }
            for path, text in samples.items():
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(text)

            def assert_bundle(actual, expected):
                self.assertEqual(list(actual["filenames"]), list(expected.filenames))
                np.testing.assert_array_equal(actual["target"], expected.target)
                self.assertEqual(list(actual["target_names"]), list(expected.target_names))
                self.assertEqual(actual["DESCR"], expected.DESCR)
                if "data" in actual:
                    self.assertEqual(list(actual["data"]), list(expected.data))

            assert_bundle(
                ing_data.load_files(container, description="letters", encoding="utf-8", random_state=0),
                load_files(container, description="letters", encoding="utf-8", random_state=0),
            )
            assert_bundle(
                ing_data.load_files(container, categories=["beta", "missing"], allowed_extensions=[".txt"],
                                    shuffle=False, load_content=False),
                load_files(container, categories=["beta", "missing"], allowed_extensions=[".txt"],
                           shuffle=False, load_content=False),
            )

    def test_sample_images_match_sklearn(self):
        bundle = ing_data.load_sample_images()
        expected = load_sample_images()
        self.assertEqual(bundle["DESCR"], expected.DESCR)
        self.assertEqual([os.path.basename(name) for name in bundle["filenames"]],
                         [os.path.basename(name) for name in expected.filenames])
        for image, reference in zip(bundle["images"], expected.images):
            np.testing.assert_array_equal(image, reference)
        for name in ("china.jpg", "flower.jpg"):
            np.testing.assert_array_equal(ing_data.load_sample_image(name), load_sample_image(name))
        with self.assertRaises(ValueError):
            ing_data.load_sample_image("missing.jpg")

    def test_fetch_file_uses_sklearn_cache_path(self):
        from sklearn.datasets._base import _derive_folder_and_filename_from_url

        url = "https://ndownloader.figshare.com/files/5976036"
        relative, name = _derive_folder_and_filename_from_url(url)
        content = b"cached-bytes"
        digest = hashlib.sha256(content).hexdigest()
        previous = os.environ.get("SCIKIT_LEARN_DATA")
        with tempfile.TemporaryDirectory() as directory:
            os.environ["SCIKIT_LEARN_DATA"] = directory
            try:
                destination = os.path.join(directory, relative, name)
                os.makedirs(os.path.dirname(destination))
                with open(destination, "wb") as handle:
                    handle.write(content)
                found = ing_data.fetch_file(url, sha256=digest)
                self.assertTrue(os.path.samefile(found, destination))
                with self.assertRaises(ValueError):
                    ing_data.fetch_file(url, local_filename="../escape")
            finally:
                if previous is None:
                    os.environ.pop("SCIKIT_LEARN_DATA", None)
                else:
                    os.environ["SCIKIT_LEARN_DATA"] = previous

    def test_california_housing_matches_sklearn(self):
        with tempfile.TemporaryDirectory() as directory:
            housing = ing_data.fetch_california_housing(data_home=directory)
            expected = fetch_california_housing(data_home=os.path.join(directory, "sklearn"))
            np.testing.assert_allclose(housing["data"], expected.data, atol=1e-12)
            np.testing.assert_allclose(np.ravel(housing["target"]), expected.target, atol=1e-12)
            self.assertEqual(list(housing["feature_names"]), list(expected.feature_names))
            self.assertEqual(housing["data"].shape, (20640, 8))
            features, target = ing_data.fetch_california_housing(data_home=directory, return_X_y=True)
            np.testing.assert_allclose(features, housing["data"], atol=0)
            empty = os.path.join(directory, "missing")
            os.makedirs(empty)
            with self.assertRaises(RuntimeError):
                ing_data.fetch_california_housing(data_home=empty, download_if_missing=False)

    def test_olivetti_faces_match_sklearn(self):
        with tempfile.TemporaryDirectory() as directory:
            faces = ing_data.fetch_olivetti_faces(data_home=directory)
            expected = fetch_olivetti_faces(data_home=os.path.join(directory, "sklearn"))
            np.testing.assert_array_equal(faces["target"], expected.target)
            np.testing.assert_allclose(faces["data"], expected.data, atol=0)
            np.testing.assert_allclose(faces["images"], expected.images, atol=0)
            shuffled = ing_data.fetch_olivetti_faces(data_home=directory, shuffle=True, random_state=1)
            expected_shuffled = fetch_olivetti_faces(
                data_home=os.path.join(directory, "sklearn"), shuffle=True, random_state=1
            )
            np.testing.assert_array_equal(shuffled["target"], expected_shuffled.target)
            np.testing.assert_allclose(shuffled["data"], expected_shuffled.data, atol=0)

    def assert_same_posts(self, ours, expected):
        self.assertEqual(list(ours["target_names"]), list(expected.target_names))
        np.testing.assert_array_equal(ours["target"], expected.target)
        self.assertEqual(len(ours["data"]), len(expected.data))

        def tail(path):
            parent, name = os.path.split(path)
            return os.path.join(os.path.basename(parent), name)

        self.assertEqual([tail(path) for path in ours["filenames"]], [tail(path) for path in expected.filenames])
        for index, (left, right) in enumerate(zip(ours["data"], expected.data)):
            if left != right:
                self.fail(f"document {index} differs\nours={left[:160]!r}\nsklearn={right[:160]!r}")

    def test_20newsgroups_matches_sklearn(self):
        categories = ["alt.atheism", "sci.space"]
        with tempfile.TemporaryDirectory() as directory:
            ours = ing_data.fetch_20newsgroups(data_home=directory, subset="train", categories=categories)
            expected = fetch_20newsgroups(
                data_home=os.path.join(directory, "sklearn"), subset="train", categories=categories
            )
            self.assertEqual(len(ours["data"]), 1073)
            self.assertEqual(list(np.asarray(ours["target"])[:10]), [0, 1, 1, 1, 0, 1, 1, 0, 0, 0])
            self.assert_same_posts(ours, expected)
            features, target = ing_data.fetch_20newsgroups(
                data_home=directory, subset="train", categories=categories, return_X_y=True
            )
            self.assertEqual(list(features), list(ours["data"]))
            np.testing.assert_array_equal(target, ours["target"])

            cleaned = ing_data.fetch_20newsgroups(
                data_home=directory,
                subset="train",
                categories=categories,
                remove=("headers", "footers", "quotes"),
            )
            expected_cleaned = fetch_20newsgroups(
                data_home=os.path.join(directory, "sklearn"),
                subset="train",
                categories=categories,
                remove=("headers", "footers", "quotes"),
            )
            self.assert_same_posts(cleaned, expected_cleaned)

            combined = ing_data.fetch_20newsgroups(data_home=directory, subset="all", categories=categories)
            expected_combined = fetch_20newsgroups(
                data_home=os.path.join(directory, "sklearn"), subset="all", categories=categories
            )
            self.assert_same_posts(combined, expected_combined)
            with self.assertRaises(ValueError):
                ing_data.fetch_20newsgroups(data_home=directory, subset="holdout")
            missing = os.path.join(directory, "missing")
            os.makedirs(missing)
            with self.assertRaises(RuntimeError):
                ing_data.fetch_20newsgroups(data_home=missing, download_if_missing=False)

    def test_covtype_matches_sklearn(self):
        with tempfile.TemporaryDirectory() as directory:
            cover = ing_data.fetch_covtype(data_home=directory)
            expected = fetch_covtype(data_home=os.path.join(directory, "sklearn"))
            np.testing.assert_array_equal(cover["data"], expected.data)
            np.testing.assert_array_equal(cover["target"], expected.target)
            self.assertEqual(cover["data"].shape, (581012, 54))
            self.assertEqual(list(cover["feature_names"]), list(expected.feature_names))
            self.assertEqual(list(cover["target_names"]), list(expected.target_names))
            features, target = ing_data.fetch_covtype(data_home=directory, return_X_y=True)
            np.testing.assert_array_equal(features, cover["data"])
            np.testing.assert_array_equal(target, cover["target"])
            shuffled = ing_data.fetch_covtype(data_home=directory, shuffle=True, random_state=0)
            expected_shuffled = fetch_covtype(data_home=os.path.join(directory, "sklearn"), shuffle=True, random_state=0)
            np.testing.assert_array_equal(shuffled["target"], expected_shuffled.target)
            np.testing.assert_array_equal(shuffled["data"], expected_shuffled.data)
            missing = os.path.join(directory, "missing")
            os.makedirs(missing)
            with self.assertRaises(RuntimeError):
                ing_data.fetch_covtype(data_home=missing, download_if_missing=False)

    def test_species_distributions_match_sklearn(self):
        with tempfile.TemporaryDirectory() as directory:
            species = ing_data.fetch_species_distributions(data_home=directory)
            expected = fetch_species_distributions(data_home=os.path.join(directory, "sklearn"))
            np.testing.assert_array_equal(species["coverages"], expected.coverages)
            self.assertEqual(species["coverages"].shape, (14, 1592, 1212))
            np.testing.assert_array_equal(species["train_species"], expected.train["species"])
            np.testing.assert_array_equal(species["train_longitude"], expected.train["dd long"])
            np.testing.assert_array_equal(species["train_latitude"], expected.train["dd lat"])
            np.testing.assert_array_equal(species["test_species"], expected.test["species"])
            np.testing.assert_array_equal(species["test_longitude"], expected.test["dd long"])
            np.testing.assert_array_equal(species["test_latitude"], expected.test["dd lat"])
            self.assertEqual(species["Nx"], expected.Nx)
            self.assertEqual(species["Ny"], expected.Ny)
            self.assertEqual(species["x_left_lower_corner"], expected.x_left_lower_corner)
            self.assertEqual(species["y_left_lower_corner"], expected.y_left_lower_corner)
            self.assertEqual(species["grid_size"], expected.grid_size)
            self.assertEqual(len(species["train_species"]), 1624)
            self.assertEqual(len(species["test_species"]), 620)
            missing = os.path.join(directory, "missing")
            os.makedirs(missing)
            with self.assertRaises(RuntimeError):
                ing_data.fetch_species_distributions(data_home=missing, download_if_missing=False)

    def assert_same_kdd(self, ours, expected):
        self.assertEqual(list(ours["feature_names"]), list(expected.feature_names))
        self.assertEqual(list(ours["target_names"]), list(expected.target_names))
        np.testing.assert_array_equal(ours["data"], expected.data)
        np.testing.assert_array_equal(ours["target"], expected.target)

    def test_kddcup99_matches_sklearn(self):
        with tempfile.TemporaryDirectory() as directory:
            sklearn_home = os.path.join(directory, "sklearn")
            ours = ing_data.fetch_kddcup99(data_home=directory)
            expected = fetch_kddcup99(data_home=sklearn_home)
            self.assertEqual(ours["data"].shape, (494021, 41))
            self.assert_same_kdd(ours, expected)
            features, target = ing_data.fetch_kddcup99(data_home=directory, return_X_y=True)
            np.testing.assert_array_equal(features, ours["data"])
            np.testing.assert_array_equal(target, ours["target"])

            for subset in ("http", "smtp", "SF", "SA"):
                kwargs = {"subset": subset, "random_state": 0}
                self.assert_same_kdd(
                    ing_data.fetch_kddcup99(data_home=directory, **kwargs),
                    fetch_kddcup99(data_home=sklearn_home, **kwargs),
                )
            self.assert_same_kdd(
                ing_data.fetch_kddcup99(data_home=directory, shuffle=True, random_state=0),
                fetch_kddcup99(data_home=sklearn_home, shuffle=True, random_state=0),
            )
            self.assert_same_kdd(
                ing_data.fetch_kddcup99(data_home=directory, subset="SA", shuffle=True, random_state=1),
                fetch_kddcup99(data_home=sklearn_home, subset="SA", shuffle=True, random_state=1),
            )
            with self.assertRaises(ValueError):
                ing_data.fetch_kddcup99(data_home=directory, subset="all")
            missing = os.path.join(directory, "missing")
            os.makedirs(missing)
            with self.assertRaises(RuntimeError):
                ing_data.fetch_kddcup99(data_home=missing, download_if_missing=False)

    def assert_same_rcv1(self, ours, expected):
        self.assertEqual(ours["data"].shape, expected.data.shape)
        self.assertEqual(ours["target"].shape, expected.target.shape)
        self.assertEqual((sparse.csr_matrix(ours["data"]) != sparse.csr_matrix(expected.data)).nnz, 0)
        self.assertEqual((sparse.csr_matrix(ours["target"]) != sparse.csr_matrix(expected.target)).nnz, 0)
        np.testing.assert_array_equal(ours["sample_id"], expected.sample_id)
        np.testing.assert_array_equal(ours["target_names"], expected.target_names)

    def test_rcv1_matches_sklearn(self):
        with tempfile.TemporaryDirectory() as directory:
            sklearn_home = os.path.join(directory, "sklearn")
            ours = ing_data.fetch_rcv1(data_home=directory, subset="train")
            expected = fetch_rcv1(data_home=sklearn_home, subset="train")
            self.assertEqual(ours["data"].shape, (23149, 47236))
            self.assertEqual(ours["target"].shape, (23149, 103))
            self.assert_same_rcv1(ours, expected)
            features, target = ing_data.fetch_rcv1(data_home=directory, subset="train", return_X_y=True)
            self.assertEqual((sparse.csr_matrix(features) != sparse.csr_matrix(ours["data"])).nnz, 0)
            self.assertEqual((sparse.csr_matrix(target) != sparse.csr_matrix(ours["target"])).nnz, 0)
            self.assert_same_rcv1(
                ing_data.fetch_rcv1(data_home=directory, subset="train", shuffle=True, random_state=0),
                fetch_rcv1(data_home=sklearn_home, subset="train", shuffle=True, random_state=0),
            )
            self.assert_same_rcv1(
                ing_data.fetch_rcv1(data_home=directory, subset="test"),
                fetch_rcv1(data_home=sklearn_home, subset="test"),
            )
            with self.assertRaises(ValueError):
                ing_data.fetch_rcv1(data_home=directory, subset="holdout")
            missing = os.path.join(directory, "missing")
            os.makedirs(missing)
            with self.assertRaises(RuntimeError):
                ing_data.fetch_rcv1(data_home=missing, download_if_missing=False)

    def test_lfw_matches_sklearn(self):
        with tempfile.TemporaryDirectory() as directory:
            pairs = ing_data.fetch_lfw_pairs(data_home=directory, subset="train")
            expected_pairs = fetch_lfw_pairs(data_home=directory, subset="train")
            self.assertEqual(pairs["pairs"].shape, (2200, 2, 62, 47))
            self.assertEqual(pairs["data"].shape, (2200, 5828))
            np.testing.assert_array_equal(pairs["target"], expected_pairs.target)
            np.testing.assert_array_equal(pairs["target_names"], expected_pairs.target_names)
            np.testing.assert_array_equal(pairs["pairs"], expected_pairs.pairs)
            np.testing.assert_array_equal(pairs["data"], expected_pairs.data)

            people = ing_data.fetch_lfw_people(data_home=directory)
            expected_people = fetch_lfw_people(data_home=directory)
            self.assertEqual(people["data"].shape, (13233, 2914))
            self.assertEqual(list(people["target_names"][:5]),
                             ["AJ Cook", "AJ Lamas", "Aaron Eckhart", "Aaron Guiel", "Aaron Patterson"])
            np.testing.assert_array_equal(people["target"], expected_people.target)
            np.testing.assert_array_equal(people["target_names"], expected_people.target_names)
            np.testing.assert_array_equal(people["images"], expected_people.images)
            np.testing.assert_array_equal(people["data"], expected_people.data)
            filtered = ing_data.fetch_lfw_people(data_home=directory, min_faces_per_person=70)
            expected_filtered = fetch_lfw_people(data_home=directory, min_faces_per_person=70)
            np.testing.assert_array_equal(filtered["target"], expected_filtered.target)
            np.testing.assert_array_equal(filtered["target_names"], expected_filtered.target_names)
            np.testing.assert_array_equal(filtered["images"], expected_filtered.images)
            with self.assertRaises(ValueError):
                ing_data.fetch_lfw_pairs(data_home=directory, subset="holdout")
            missing = os.path.join(directory, "missing")
            os.makedirs(missing)
            with self.assertRaises(RuntimeError):
                ing_data.fetch_lfw_people(data_home=missing, download_if_missing=False)

    def test_20newsgroups_vectorized_matches_sklearn(self):
        def assert_same_matrix(actual, expected):
            self.assertEqual((sparse.csr_matrix(actual) != sparse.csr_matrix(expected)).nnz, 0)

        with tempfile.TemporaryDirectory() as directory:
            vectorized = ing_data.fetch_20newsgroups_vectorized(data_home=directory, subset="test")
            expected = fetch_20newsgroups_vectorized(data_home=directory, subset="test")
            self.assertEqual(vectorized["data"].shape, (7532, 130107))
            assert_same_matrix(vectorized["data"], expected.data)
            np.testing.assert_array_equal(vectorized["target"], expected.target)
            self.assertEqual(list(vectorized["feature_names"]), list(expected.feature_names))
            self.assertEqual(list(vectorized["target_names"]), list(expected.target_names))

            raw = ing_data.fetch_20newsgroups_vectorized(data_home=directory, subset="test", normalize=False)
            expected_raw = fetch_20newsgroups_vectorized(data_home=directory, subset="test", normalize=False)
            self.assertEqual(raw["data"].dtype, np.int16)
            assert_same_matrix(raw["data"], expected_raw.data)

            removed = ing_data.fetch_20newsgroups_vectorized(
                data_home=directory, subset="train", remove=("headers", "footers", "quotes"), normalize=False
            )
            expected_removed = fetch_20newsgroups_vectorized(
                data_home=directory, subset="train", remove=("headers", "footers", "quotes"), normalize=False
            )
            assert_same_matrix(removed["data"], expected_removed.data)
            np.testing.assert_array_equal(removed["target"], expected_removed.target)
            with self.assertRaises(ValueError):
                ing_data.fetch_20newsgroups_vectorized(data_home=directory, subset="holdout")

    def test_openml_matches_sklearn(self):
        def assert_same(actual, expected):
            np.testing.assert_allclose(actual["data"], expected.data, equal_nan=True)
            np.testing.assert_array_equal(actual["target"], expected.target)
            self.assertEqual(list(actual["feature_names"]), list(expected.feature_names))
            self.assertEqual(list(actual["target_names"]), list(expected.target_names))
            self.assertEqual({key: list(value) for key, value in actual["categories"].items()},
                             {key: list(value) for key, value in dict(expected.categories).items()})

        with tempfile.TemporaryDirectory() as directory:
            iris = ing_data.fetch_openml(name="iris", version=1, data_home=directory, as_frame=False, parser="liac-arff")
            expected_iris = fetch_openml(name="iris", version=1, data_home=directory, as_frame=False, parser="liac-arff")
            self.assertEqual(iris["data"].shape, (150, 4))
            assert_same(iris, expected_iris)

            servo = ing_data.fetch_openml(data_id=747, data_home=directory, as_frame=False, parser="liac-arff")
            expected_servo = fetch_openml(data_id=747, data_home=directory, as_frame=False, parser="liac-arff")
            assert_same(servo, expected_servo)

            cholesterol = ing_data.fetch_openml(
                name="cholesterol", version=1, data_home=directory, as_frame=False, parser="liac-arff"
            )
            expected_cholesterol = fetch_openml(
                name="cholesterol", version=1, data_home=directory, as_frame=False, parser="liac-arff"
            )
            assert_same(cholesterol, expected_cholesterol)
            with self.assertRaises(ValueError):
                ing_data.fetch_openml(data_home=directory)
            with self.assertRaises(ValueError):
                ing_data.fetch_openml(name="iris", data_id=61, data_home=directory)


if __name__ == "__main__":
    unittest.main()
