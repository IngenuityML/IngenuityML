"""Methods the class-gap matrix listed as absent."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml
from sklearn.cluster import AgglomerativeClustering as SkAgg
from sklearn.cluster import OPTICS as SkOPTICS
from sklearn.cluster import DBSCAN as SkDBSCAN
from sklearn.cluster import Birch as SkBirch
from sklearn.decomposition import FastICA as SkFastICA
from sklearn.decomposition import FactorAnalysis as SkFactorAnalysis
from sklearn.decomposition import TruncatedSVD as SkTruncatedSVD
from sklearn.covariance import EmpiricalCovariance as SkEmpiricalEstimator
from sklearn.covariance import OAS as SkOASEstimator
from sklearn.decomposition import PCA as SkPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SkLDA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as SkQDA
from sklearn.cluster import MiniBatchKMeans as SkMini
from sklearn.feature_extraction import FeatureHasher as SkHasher
from sklearn.feature_selection import VarianceThreshold as SkVariance
from sklearn.covariance import EmpiricalCovariance as SkEmpirical
from sklearn.covariance import GraphicalLasso as SkGraphicalLasso
from sklearn.covariance import OAS as SkOAS
from sklearn.covariance import ShrunkCovariance as SkShrunk
from sklearn.naive_bayes import BernoulliNB as SkBernoulliNB
from sklearn.naive_bayes import CategoricalNB as SkCategoricalNB
from sklearn.naive_bayes import ComplementNB as SkComplementNB
from sklearn.naive_bayes import GaussianNB as SkGaussian
from sklearn.naive_bayes import MultinomialNB as SkMultinomialNB
from sklearn.neighbors import KNeighborsClassifier as SkKNN
from sklearn.neighbors import RadiusNeighborsClassifier as SkRadius
from sklearn.cluster import AffinityPropagation as SkAffinity
from sklearn.covariance import EllipticEnvelope as SkEnvelope
from sklearn.covariance import LedoitWolf as SkLedoit
from sklearn.kernel_approximation import Nystroem as SkNystroem
from sklearn.linear_model import OrthogonalMatchingPursuit as SkOMP
from sklearn.feature_extraction import FeatureHasher as SkHasherInput
from sklearn.feature_extraction.text import TfidfTransformer as SkTfidf
from sklearn.preprocessing import PolynomialFeatures as SkPolynomial
from sklearn.preprocessing import MaxAbsScaler as SkMaxAbs
from sklearn.preprocessing import RobustScaler as SkRobust
from sklearn.semi_supervised import LabelPropagation as SkLabelPropagation
from sklearn.semi_supervised import LabelSpreading as SkLabelSpreading
from sklearn.manifold import ClassicalMDS as SkClassicalMDS
from sklearn.manifold import SpectralEmbedding as SkSpectral
from sklearn.preprocessing import LabelBinarizer as SkLabelBinarizer
from sklearn.preprocessing import MultiLabelBinarizer as SkMultiLabel
from sklearn.preprocessing import LabelEncoder as SkLabelEncoder
from sklearn.preprocessing import MinMaxScaler as SkMinMax
from sklearn.dummy import DummyRegressor as SkDummy
from sklearn.dummy import DummyClassifier as SkDummyClassifier
from sklearn.preprocessing import QuantileTransformer as SkQuantile
from sklearn.kernel_ridge import KernelRidge as SkKernelRidge
from sklearn.impute import MissingIndicator as SkMissingIndicator
from sklearn.impute import KNNImputer as SkKNNImputer
from sklearn.impute import SimpleImputer as SkSimpleImputer
from sklearn.neighbors import NearestCentroid as SkNearestCentroid
from sklearn.isotonic import IsotonicRegression as SkIsotonicRegression
from sklearn.linear_model import ARDRegression as SkARDRegression
from sklearn.linear_model import BayesianRidge as SkBayesianRidge
from sklearn.linear_model import TheilSenRegressor as SkTheilSen
from sklearn.cross_decomposition import CCA as SkCCA
from sklearn.cross_decomposition import PLSCanonical as SkPLSCanonical
from sklearn.cross_decomposition import PLSRegression as SkPLSRegression
from sklearn.preprocessing import TargetEncoder as SkTargetEncoder
from sklearn.neighbors import KNeighborsClassifier as SkKNeighborsClassifier
from sklearn.neighbors import KNeighborsRegressor as SkKNeighborsRegressor
from sklearn.neighbors import KNeighborsTransformer as SkKNeighborsTransformer
from sklearn.neighbors import NearestNeighbors as SkNearestNeighbors
from sklearn.neighbors import LocalOutlierFactor as SkLocalOutlierFactor
from sklearn.neighbors import RadiusNeighborsRegressor as SkRadiusNeighborsRegressor
from sklearn.neighbors import RadiusNeighborsTransformer as SkRadiusNeighborsTransformer
from sklearn.linear_model import LinearRegression as SkLinear
from sklearn.svm import LinearSVR as SkLinearSVR
from sklearn.random_projection import GaussianRandomProjection as SkGaussianProjection
from sklearn.random_projection import SparseRandomProjection as SkSparseProjection
import scipy.sparse as sp
from sklearn.preprocessing import KBinsDiscretizer as SkKBins
from sklearn.preprocessing import StandardScaler as SkStandard


class ClassMethodTests(unittest.TestCase):
    def test_kneighbors_matches_sklearn(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(12, 3))
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        query = rng.normal(size=(4, 3))
        ours = ingenuityml.neighbors.KNeighborsClassifier(n_neighbors=3).fit(X, y)
        theirs = SkKNN(n_neighbors=3).fit(X, y)
        dist, idx = ours.kneighbors(query)
        sk_dist, sk_idx = theirs.kneighbors(query)
        np.testing.assert_allclose(dist, sk_dist, atol=1e-8)
        np.testing.assert_array_equal(idx, sk_idx)
        graph = ours.kneighbors_graph(query, mode="distance")
        sk_graph = theirs.kneighbors_graph(query, mode="distance")
        np.testing.assert_allclose(graph, sk_graph.toarray(), atol=1e-8)

    def test_radius_neighbors_matches_sklearn(self):
        X = np.array([[0.0, 0.0], [0.1, 0.0], [3.0, 3.0], [3.1, 3.0]])
        y = np.array([0, 0, 1, 1])
        ours = ingenuityml.neighbors.RadiusNeighborsClassifier(radius=0.5).fit(X, y)
        theirs = SkRadius(radius=0.5).fit(X, y)
        dist, idx = ours.radius_neighbors(X, sort_results=True)
        sk_dist, sk_idx = theirs.radius_neighbors(X, sort_results=True)
        for left, right in zip(idx, sk_idx):
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
        for left, right in zip(dist, sk_dist):
            np.testing.assert_allclose(np.asarray(left, dtype=float), np.asarray(right, dtype=float), atol=1e-8)

    def test_select_inverse_transform_matches_sklearn(self):
        X = np.array([[0.0, 1.0, 5.0], [0.0, 2.0, 6.0], [0.0, 3.0, 7.0], [0.0, 4.0, 8.0]])
        ours = ingenuityml.feature_selection.VarianceThreshold(threshold=0.1).fit(X)
        theirs = SkVariance(threshold=0.1).fit(X)
        restored = ours.inverse_transform(ours.transform(X))
        sk_restored = theirs.inverse_transform(theirs.transform(X))
        np.testing.assert_allclose(restored, sk_restored, atol=1e-8)

    def test_agglomerative_fit_predict_is_labels(self):
        X = np.array([[0.0, 0.0], [0.2, 0.1], [3.0, 3.2], [3.1, 2.9]])
        labels = ingenuityml.cluster.AgglomerativeClustering(n_clusters=2).fit_predict(X)
        again = ingenuityml.cluster.AgglomerativeClustering(n_clusters=2).fit(X).labels()
        np.testing.assert_array_equal(np.asarray(labels).reshape(-1), np.asarray(again).reshape(-1))
        sk = SkAgg(n_clusters=2).fit_predict(X)
        self.assertEqual(len(np.unique(labels)), len(np.unique(sk)))

    def test_minibatch_transform_is_distance_to_centers(self):
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal(size=(20, 2)), rng.normal(loc=3, size=(20, 2))])
        model = ingenuityml.cluster.MiniBatchKMeans(n_clusters=2, random_state=0, batch_size=10).fit(X)
        transformed = np.asarray(model.transform(X), dtype=float)
        centers = np.asarray(model.cluster_centers(), dtype=float)
        delta = X[:, None, :] - centers[None, :, :]
        expected = np.sqrt(np.square(delta).sum(axis=2))
        np.testing.assert_allclose(transformed, expected, atol=1e-8)
        both = np.asarray(model.fit_transform(X), dtype=float)
        self.assertEqual(both.shape, (X.shape[0], 2))

    def test_scaler_partial_fit_matches_sklearn(self):
        rng = np.random.default_rng(2)
        first = rng.normal(size=(15, 3))
        second = rng.normal(loc=1.0, size=(11, 3))
        whole = np.vstack([first, second])
        y1 = np.zeros(first.shape[0])
        y2 = np.zeros(second.shape[0])

        standard = ingenuityml.preprocessing.StandardScaler()
        standard.partial_fit(first, y1)
        standard.partial_fit(second, y2)
        sk_standard = SkStandard().partial_fit(first).partial_fit(second)
        np.testing.assert_allclose(standard.transform(whole), sk_standard.transform(whole), atol=1e-8)

        limits = ingenuityml.preprocessing.MinMaxScaler()
        limits.partial_fit(first, y1)
        limits.partial_fit(second, y2)
        sk_limits = SkMinMax().partial_fit(first).partial_fit(second)
        np.testing.assert_allclose(limits.transform(whole), sk_limits.transform(whole), atol=1e-8)

        absolute = ingenuityml.preprocessing.MaxAbsScaler()
        absolute.partial_fit(first)
        absolute.partial_fit(second)
        sk_absolute = SkMaxAbs().partial_fit(first).partial_fit(second)
        np.testing.assert_allclose(absolute.transform(whole), sk_absolute.transform(whole), atol=1e-8)

    def test_gaussian_nb_partial_fit_matches_sklearn(self):
        rng = np.random.default_rng(3)
        first = rng.normal(size=(20, 2))
        second = rng.normal(loc=1.0, size=(16, 2))
        y1 = np.array([0, 1] * 10)
        y2 = np.array([1, 0] * 8)
        query = rng.normal(size=(6, 2))
        ours = ingenuityml.naive_bayes.GaussianNB()
        ours.partial_fit(first, y1, classes=[0, 1])
        ours.partial_fit(second, y2)
        theirs = SkGaussian().partial_fit(first, y1, classes=[0, 1]).partial_fit(second, y2)
        np.testing.assert_allclose(ours.predict_proba(query), theirs.predict_proba(query), atol=1e-8)
        np.testing.assert_allclose(ours.predict_log_proba(query), theirs.predict_log_proba(query), atol=1e-8)

        weight = np.ones(first.shape[0])
        weight[0] = 3.0
        weighted = ingenuityml.naive_bayes.GaussianNB().fit(first, y1, sample_weight=weight)
        sk_weighted = SkGaussian().fit(first, y1, sample_weight=weight)
        np.testing.assert_allclose(weighted.predict_proba(query), sk_weighted.predict_proba(query), atol=1e-8)

    def test_gaussian_nb_priors_match_sklearn(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(40, 2))
        y = np.array([0, 1] * 20)
        query = rng.normal(size=(5, 2))
        priors = np.array([0.2, 0.8])
        ours = ingenuityml.naive_bayes.GaussianNB(priors=priors).fit(X, y)
        theirs = SkGaussian(priors=priors).fit(X, y)
        np.testing.assert_allclose(ours.predict_proba(query), theirs.predict_proba(query), atol=1e-8)

    def test_scaler_clip_matches_sklearn(self):
        train = np.array([[0.0, -2.0], [2.0, 0.0], [4.0, 2.0]])
        held = np.array([[-1.0, 3.0], [8.0, -4.0]])
        minmax = ingenuityml.preprocessing.MinMaxScaler(feature_range=(0.0, 1.0), clip=True).fit(train)
        sk_minmax = SkMinMax(feature_range=(0.0, 1.0), clip=True).fit(train)
        np.testing.assert_allclose(minmax.transform(held), sk_minmax.transform(held), atol=1e-8)
        absolute = ingenuityml.preprocessing.MaxAbsScaler(clip=True).fit(train)
        sk_absolute = SkMaxAbs(clip=True).fit(train)
        np.testing.assert_allclose(absolute.transform(held), sk_absolute.transform(held), atol=1e-8)

    def test_store_precision_false_still_scores(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(30, 3))
        query = rng.normal(size=(4, 3))
        pairs = [
            (ingenuityml.covariance.EmpiricalCovariance(store_precision=False), SkEmpirical(store_precision=False)),
            (ingenuityml.covariance.ShrunkCovariance(shrinkage=0.2, store_precision=False), SkShrunk(shrinkage=0.2, store_precision=False)),
            (ingenuityml.covariance.OAS(store_precision=False), SkOAS(store_precision=False)),
        ]
        for ours, theirs in pairs:
            ours.fit(X)
            theirs.fit(X)
            with self.assertRaises(RuntimeError):
                ours.precision()
            np.testing.assert_allclose(ours.mahalanobis(query), theirs.mahalanobis(query), atol=1e-6)
        hidden = ingenuityml.covariance.MinCovDet(store_precision=False, random_state=0).fit(X)
        stored = ingenuityml.covariance.MinCovDet(store_precision=True, random_state=0).fit(X)
        with self.assertRaises(RuntimeError):
            hidden.precision()
        np.testing.assert_allclose(hidden.mahalanobis(query), stored.mahalanobis(query), atol=1e-12)

    def test_tfidf_l1_and_robust_range_match_sklearn(self):
        counts = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 1.0], [4.0, 1.0, 0.0]])
        ours = ingenuityml.feature_extraction.TfidfTransformer(norm="l1").fit_transform(counts, np.zeros(3))
        theirs = SkTfidf(norm="l1").fit_transform(counts)
        np.testing.assert_allclose(np.asarray(ours), theirs.toarray(), atol=1e-8)

        rng = np.random.default_rng(6)
        X = rng.normal(size=(40, 3))
        robust = ingenuityml.preprocessing.RobustScaler(quantile_range=(10.0, 90.0), unit_variance=True).fit(X)
        sk_robust = SkRobust(quantile_range=(10.0, 90.0), unit_variance=True).fit(X)
        np.testing.assert_allclose(robust.transform(X), sk_robust.transform(X), atol=1e-6)

    def test_label_propagation_neighbors_match_sklearn(self):
        X = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.2], [3.0, 3.0], [3.2, 3.1], [2.8, 3.3]])
        y = np.array([0, -1, 0, 1, -1, 1])
        ours = ingenuityml.semi_supervised.LabelPropagation(kernel="knn", n_neighbors=2, max_iter=50).fit(X, y)
        theirs = SkLabelPropagation(kernel="knn", n_neighbors=2, max_iter=50).fit(X, y)
        np.testing.assert_array_equal(np.asarray(ours.predict(X)).reshape(-1), theirs.predict(X))
        spread = ingenuityml.semi_supervised.LabelSpreading(kernel="knn", n_neighbors=2, max_iter=50).fit(X, y)
        sk_spread = SkLabelSpreading(kernel="knn", n_neighbors=2, max_iter=50).fit(X, y)
        np.testing.assert_array_equal(np.asarray(spread.predict(X)).reshape(-1), sk_spread.predict(X))

    def test_polynomial_order_and_precomputed_affinity(self):
        X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 0.5]])
        row_major = ingenuityml.preprocessing.PolynomialFeatures(order="C").fit(X).transform(X)
        column_major = ingenuityml.preprocessing.PolynomialFeatures(order="F").fit(X).transform(X)
        sk_row = SkPolynomial(order="C").fit_transform(X)
        sk_column = SkPolynomial(order="F").fit_transform(X)
        self.assertTrue(row_major.flags["C_CONTIGUOUS"])
        self.assertTrue(column_major.flags["F_CONTIGUOUS"])
        np.testing.assert_allclose(np.array(row_major, copy=True, order="C"), sk_row, atol=1e-12)
        np.testing.assert_allclose(np.array(column_major, copy=True, order="C"), sk_column, atol=1e-12)

        points = np.array([[0.0, 0.0], [0.1, 0.0], [3.0, 3.0], [3.1, 2.9]])
        delta = points[:, None, :] - points[None, :, :]
        similarity = -np.square(delta).sum(axis=2)
        euclidean = ingenuityml.cluster.AffinityPropagation(preference=-0.5, random_state=0).fit(points)
        precomputed = ingenuityml.cluster.AffinityPropagation(affinity="precomputed", preference=-0.5, random_state=0).fit(similarity)
        np.testing.assert_array_equal(np.asarray(euclidean.labels()).reshape(-1), np.asarray(precomputed.labels()).reshape(-1))
        sk = SkAffinity(affinity="precomputed", preference=-0.5, random_state=0).fit(similarity)
        np.testing.assert_array_equal(np.asarray(precomputed.labels()).reshape(-1), sk.labels_)

    def test_hasher_input_types_and_envelope_flags(self):
        pairs = [[("dog", 1.0), ("cat", 2.0)], [("dog", 3.0), ("bird", 1.0)]]
        tokens = [["dog", "cat", "cat"], ["dog", "dog", "dog", "bird"]]
        pair_hash = ingenuityml.feature_extraction.FeatureHasher(n_features=8, input_type="pair")
        token_hash = ingenuityml.feature_extraction.FeatureHasher(n_features=8, input_type="string")
        np.testing.assert_allclose(pair_hash.transform(pairs), SkHasherInput(n_features=8, input_type="pair").transform(pairs).toarray(), atol=1e-8)
        np.testing.assert_allclose(token_hash.transform(tokens), SkHasherInput(n_features=8, input_type="string").transform(tokens).toarray(), atol=1e-8)

        rng = np.random.default_rng(7)
        X = rng.normal(size=(40, 2))
        hidden = ingenuityml.covariance.EllipticEnvelope(store_precision=False, random_state=0).fit(X)
        stored = ingenuityml.covariance.EllipticEnvelope(store_precision=True, random_state=0).fit(X)
        with self.assertRaises(RuntimeError):
            hidden.precision()
        np.testing.assert_allclose(hidden.decision_function(X), stored.decision_function(X), atol=1e-12)
        centered = ingenuityml.covariance.EllipticEnvelope(assume_centered=True, random_state=0).fit(X)
        np.testing.assert_allclose(centered.location(), np.zeros(2), atol=1e-12)
        self.assertGreater(np.max(np.abs(stored.location())), 1e-3)

    def test_ledoit_omp_and_nystroem_options(self):
        rng = np.random.default_rng(1)
        base = rng.normal(size=(80, 1))
        X = np.hstack([base, base * 0.5 + 0.01 * rng.normal(size=(80, 1)), rng.normal(size=(80, 2))])
        blocked = ingenuityml.covariance.LedoitWolf(block_size=1).fit(X)
        hidden = ingenuityml.covariance.LedoitWolf(store_precision=False, block_size=2).fit(X)
        sk = SkLedoit(block_size=1).fit(X)
        np.testing.assert_allclose(blocked.covariance(), sk.covariance_, atol=1e-8)
        np.testing.assert_allclose(hidden.covariance(), SkLedoit(block_size=2).fit(X).covariance_, atol=1e-8)
        with self.assertRaises(RuntimeError):
            hidden.precision()
        np.testing.assert_allclose(hidden.mahalanobis(X), blocked.mahalanobis(X), atol=1e-8)

        y = X[:, 0] * 2 - X[:, 2] + rng.normal(scale=0.05, size=80)
        wide = np.hstack([X, rng.normal(size=(80, 20))])
        gram = ingenuityml.linear_model.OrthogonalMatchingPursuit(n_nonzero_coefs=3, precompute=True).fit(wide, y)
        direct = ingenuityml.linear_model.OrthogonalMatchingPursuit(n_nonzero_coefs=3, precompute=False).fit(wide, y)
        sk_omp = SkOMP(n_nonzero_coefs=3, precompute=True).fit(wide, y)
        np.testing.assert_allclose(np.asarray(gram.coef()).reshape(-1), sk_omp.coef_, atol=1e-8)
        np.testing.assert_allclose(np.asarray(direct.coef()).reshape(-1), SkOMP(n_nonzero_coefs=3, precompute=False).fit(wide, y).coef_, atol=1e-8)

        points = rng.normal(size=(12, 3))
        mapped = ingenuityml.kernel_approximation.Nystroem(n_components=4, random_state=0, kernel_params={"gamma": 0.4}).fit(points)
        explicit = ingenuityml.kernel_approximation.Nystroem(gamma=0.4, n_components=4, random_state=0).fit(points)
        sk_map = SkNystroem(n_components=4, random_state=0, kernel_params={"gamma": 0.4}).fit(points)
        np.testing.assert_allclose(mapped.transform(points), explicit.transform(points), atol=1e-8)
        np.testing.assert_allclose(mapped.transform(points), sk_map.transform(points), atol=1e-6)

    def test_projection_eps_and_sparse_labels(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(5, 50))
        gaussian = ingenuityml.random_projection.GaussianRandomProjection(eps=0.9, random_state=0).fit(X)
        sk_gaussian = SkGaussianProjection(n_components="auto", eps=0.9, random_state=0).fit(X)
        self.assertEqual(np.asarray(gaussian.components()).shape[1], sk_gaussian.n_components_)
        stored = ingenuityml.random_projection.GaussianRandomProjection(
            n_components=4, random_state=1, compute_inverse_components=True).fit(X)
        fresh = ingenuityml.random_projection.GaussianRandomProjection(
            n_components=4, random_state=1, compute_inverse_components=False).fit(X)
        projected = stored.transform(X)
        np.testing.assert_allclose(stored.inverse_transform(projected), fresh.inverse_transform(projected), atol=1e-8)
        with self.assertRaises(RuntimeError):
            fresh.inverse_components()

        sparse_proj = ingenuityml.random_projection.SparseRandomProjection(
            eps=0.9, dense_output=False, random_state=0).fit(X)
        dense_proj = ingenuityml.random_projection.SparseRandomProjection(
            n_components=np.asarray(sparse_proj.components()).shape[1], dense_output=True, random_state=0).fit(X)
        self.assertEqual(np.asarray(sparse_proj.components()).shape[1], SkSparseProjection(eps=0.9, random_state=0).fit(X).n_components_)
        sparse_values = sparse_proj.transform(X)
        self.assertTrue(sp.issparse(sparse_values))
        np.testing.assert_allclose(sparse_values.toarray(), dense_proj.transform(X), atol=1e-12)

        y = np.array([0.0, 1.0, 2.0, 1.0])
        labels = y.reshape(-1, 1)
        sparse_labels = ingenuityml.preprocessing.LabelBinarizer(sparse_output=True).fit(labels, y).transform(labels)
        dense_labels = ingenuityml.preprocessing.LabelBinarizer(sparse_output=False).fit(labels, y).transform(labels)
        sk_labels = SkLabelBinarizer(sparse_output=True).fit_transform(y)
        self.assertTrue(sp.issparse(sparse_labels))
        np.testing.assert_allclose(sparse_labels.toarray(), sk_labels.toarray(), atol=1e-12)
        np.testing.assert_allclose(dense_labels, sk_labels.toarray(), atol=1e-12)

        self.assertEqual(list(ingenuityml.preprocessing.LabelEncoder().fit(labels, y).transform(labels).reshape(-1)), list(SkLabelEncoder().fit_transform(y)))
        with self.assertRaises(TypeError):
            ingenuityml.preprocessing.LabelEncoder(1)
        with self.assertRaises(TypeError):
            SkLabelEncoder(1)

    def test_multilabel_order_and_spectral_affinity(self):
        rows = np.array([[0.0, 1.0], [2.0, np.nan], [1.0, 0.0]])
        sk_rows = [[0, 1], [2], [1, 0]]
        ordered = ingenuityml.preprocessing.MultiLabelBinarizer(classes=[2, 0, 1], sparse_output=True).fit(rows).transform(rows)
        sk_ordered = SkMultiLabel(classes=[2, 0, 1], sparse_output=True).fit_transform(sk_rows)
        self.assertTrue(sp.issparse(ordered))
        np.testing.assert_allclose(ordered.toarray(), sk_ordered.toarray(), atol=1e-12)
        discovered = ingenuityml.preprocessing.MultiLabelBinarizer().fit(rows).transform(rows)
        np.testing.assert_allclose(discovered, SkMultiLabel().fit_transform(sk_rows), atol=1e-12)

        rng = np.random.default_rng(3)
        points = rng.normal(size=(8, 2))
        rbf = ingenuityml.manifold.SpectralEmbedding(n_components=2, affinity="rbf", gamma=0.5).fit(points)
        sk_rbf = SkSpectral(n_components=2, affinity="rbf", gamma=0.5, random_state=0).fit(points)
        np.testing.assert_allclose(rbf.embedding(), sk_rbf.embedding_, atol=1e-6)
        neighbors = ingenuityml.manifold.SpectralEmbedding(n_components=2, affinity="nearest_neighbors", n_neighbors=3).fit(points)
        sk_neighbors = SkSpectral(n_components=2, affinity="nearest_neighbors", n_neighbors=3, random_state=0).fit(points)
        np.testing.assert_allclose(neighbors.embedding(), sk_neighbors.embedding_, atol=1e-6)

    def test_classical_mds_metric(self):
        rng = np.random.default_rng(4)
        points = rng.normal(size=(10, 3))
        manhattan = ingenuityml.manifold.ClassicalMDS(metric="manhattan").fit(points)
        sk_manhattan = SkClassicalMDS(metric="manhattan").fit(points)
        np.testing.assert_allclose(manhattan.embedding(), sk_manhattan.embedding_, atol=1e-8)
        minkowski = ingenuityml.manifold.ClassicalMDS(metric="minkowski", metric_params={"p": 3}).fit(points)
        sk_minkowski = SkClassicalMDS(metric="minkowski", metric_params={"p": 3}).fit(points)
        np.testing.assert_allclose(minkowski.embedding(), sk_minkowski.embedding_, atol=1e-8)
        distances = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))
        precomputed = ingenuityml.manifold.ClassicalMDS(metric="precomputed").fit(distances)
        direct = ingenuityml.manifold.ClassicalMDS().fit(points)
        np.testing.assert_allclose(precomputed.embedding(), direct.embedding(), atol=1e-8)
        np.testing.assert_allclose(precomputed.embedding(), SkClassicalMDS(metric="precomputed").fit(distances).embedding_, atol=1e-8)

    def test_quantile_subsample(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(30, 2))
        held = rng.normal(size=(6, 2))
        sampled = ingenuityml.preprocessing.QuantileTransformer(n_quantiles=5, subsample=8, random_state=0).fit(X)
        sk_sampled = SkQuantile(n_quantiles=5, subsample=8, random_state=0).fit(X)
        np.testing.assert_allclose(sampled.transform(held), sk_sampled.transform(held), atol=1e-8)
        full = ingenuityml.preprocessing.QuantileTransformer(n_quantiles=5, subsample=None, random_state=0).fit(X)
        sk_full = SkQuantile(n_quantiles=5, subsample=None, random_state=0).fit(X)
        np.testing.assert_allclose(full.transform(held), sk_full.transform(held), atol=1e-8)
        self.assertGreater(np.max(np.abs(sampled.transform(held) - full.transform(held))), 1e-3)
        ignored = ingenuityml.preprocessing.QuantileTransformer(
            n_quantiles=5, subsample=None, ignore_implicit_zeros=True).fit(X)
        np.testing.assert_allclose(ignored.transform(held), full.transform(held), atol=1e-12)

    def test_sample_weights_on_scaler_dummy_and_svr(self):
        rng = np.random.default_rng(6)
        X = rng.normal(size=(25, 3))
        weight = rng.uniform(0.2, 3.0, size=25)
        weight[2] = 0.0
        ours = ingenuityml.preprocessing.StandardScaler().fit(X, sample_weight=weight)
        sk = SkStandard().fit(X, sample_weight=weight)
        np.testing.assert_allclose(ours.mean(), sk.mean_, atol=1e-10)
        np.testing.assert_allclose(ours.scale(), sk.scale_, atol=1e-10)
        held = rng.normal(size=(4, 3))
        np.testing.assert_allclose(ours.transform(held), sk.transform(held), atol=1e-10)

        y = rng.normal(size=25)
        features = np.ones((25, 1))
        for strategy, quantile in (("mean", None), ("median", None), ("quantile", 0.25)):
            dummy = ingenuityml.ensemble.DummyRegressor(strategy, 0.5 if quantile is None else quantile).fit(features, y, weight)
            reference = SkDummy(strategy=strategy, quantile=quantile).fit(features, y, sample_weight=weight)
            np.testing.assert_allclose(dummy.statistic(), np.ravel(reference.constant_), atol=1e-10)

        target = X @ np.array([1.5, -0.7, 0.2]) + rng.normal(scale=0.05, size=25)
        svr = ingenuityml.svm.LinearSVR(
            C=1.0, epsilon=0.1, max_iter=2000, random_state=0, tol=1e-4,
            fit_intercept=True, loss="epsilon_insensitive", dual="true").fit(X, target, weight)
        sk_svr = SkLinearSVR(
            C=1.0, epsilon=0.1, loss="epsilon_insensitive", dual=True,
            fit_intercept=True, tol=1e-4, max_iter=2000, random_state=0).fit(X, target, sample_weight=weight)
        np.testing.assert_allclose(np.asarray(svr.coef()).reshape(-1), sk_svr.coef_, atol=1e-8)
        np.testing.assert_allclose(np.asarray(svr.intercept()).reshape(-1), np.ravel(sk_svr.intercept_), atol=1e-8)

    def test_linear_regression_weight_positive_and_tol(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(40, 3))
        y = X @ np.array([1.2, -0.8, 0.3]) + 0.4
        weight = rng.uniform(0.2, 2.0, size=40)
        weight[1] = 0.0
        weighted = ingenuityml.linear_model.LinearRegression().fit(X, y, weight)
        sk_weighted = SkLinear().fit(X, y, sample_weight=weight)
        np.testing.assert_allclose(weighted.coef(), sk_weighted.coef_, atol=1e-8)
        np.testing.assert_allclose(weighted.intercept(), sk_weighted.intercept_, atol=1e-8)

        positive = ingenuityml.linear_model.LinearRegression(positive=True).fit(X, y)
        sk_positive = SkLinear(positive=True).fit(X, y)
        np.testing.assert_allclose(positive.coef(), sk_positive.coef_, atol=1e-6)
        self.assertGreater(float(np.min(sk_positive.coef_)), -1e-8)
        self.assertLess(float(np.min(SkLinear().fit(X, y).coef_)), -1e-2)

        wide = np.column_stack([X, X[:, 0] + 1e-3 * rng.normal(size=40)])
        target = wide @ np.array([0.7, -0.2, 0.4, 0.5])
        loose = ingenuityml.linear_model.LinearRegression(tol=1e-1, fit_intercept=False).fit(wide, target)
        sk_loose = SkLinear(tol=1e-1, fit_intercept=False).fit(wide, target)
        np.testing.assert_allclose(loose.coef(), sk_loose.coef_, atol=1e-6)
        tight = ingenuityml.linear_model.LinearRegression(tol=1e-12, fit_intercept=False).fit(wide, target)
        self.assertGreater(float(np.max(np.abs(np.asarray(tight.coef()) - np.asarray(loose.coef())))), 1e-3)

    def test_kernel_ridge_weight_and_named_kernel_params(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(25, 3))
        y = X @ np.array([0.4, -0.2, 0.7])
        weight = rng.uniform(0.3, 2.0, size=25)
        weight[4] = 0.0
        weighted = ingenuityml.kernel_ridge.KernelRidge(alpha=0.7, kernel="rbf", gamma=0.4).fit(X, y, weight)
        reference = SkKernelRidge(alpha=0.7, kernel="rbf", gamma=0.4).fit(X, y, sample_weight=weight)
        np.testing.assert_allclose(weighted.dual_coef(), reference.dual_coef_, atol=1e-8)
        held = rng.normal(size=(5, 3))
        np.testing.assert_allclose(weighted.predict(held), reference.predict(held), atol=1e-8)
        plain = ingenuityml.kernel_ridge.KernelRidge(alpha=0.7, kernel="rbf", gamma=0.4).fit(X, y)
        overridden = ingenuityml.kernel_ridge.KernelRidge(
            alpha=0.7, kernel="rbf", gamma=0.4, kernel_params={"gamma": 9.0}).fit(X, y)
        sk_overridden = SkKernelRidge(alpha=0.7, kernel="rbf", gamma=0.4, kernel_params={"gamma": 9.0}).fit(X, y)
        np.testing.assert_allclose(overridden.dual_coef(), plain.dual_coef(), atol=1e-12)
        np.testing.assert_allclose(overridden.dual_coef(), sk_overridden.dual_coef_, atol=1e-8)

    def test_neighbor_metric_params_override_minkowski(self):
        rng = np.random.default_rng(9)
        X = rng.normal(size=(28, 4))
        labels = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(float)
        target = 1.4 * X[:, 0] - 0.6 * X[:, 2]
        held = rng.normal(size=(6, 4))
        feature_weight = np.array([4.0, 0.2, 0.2, 0.2])
        classifier = ingenuityml.neighbors.KNeighborsClassifier(
            n_neighbors=3, algorithm="brute", metric="minkowski", p=2, leaf_size=5,
            metric_params={"p": 1}).fit(X, labels)
        sk_classifier = SkKNeighborsClassifier(
            n_neighbors=3, algorithm="brute", metric="minkowski", p=2, leaf_size=5,
            metric_params={"p": 1}).fit(X, labels)
        np.testing.assert_array_equal(classifier.predict(held), sk_classifier.predict(held))
        corners = np.array([[2.0, 2.0], [3.0, 0.0]])
        corner_labels = np.array([0.0, 1.0])
        query = np.array([[0.0, 0.0]])
        manhattan = ingenuityml.neighbors.KNeighborsClassifier(
            n_neighbors=1, algorithm="brute", metric="minkowski", p=2, metric_params={"p": 1}).fit(corners, corner_labels)
        euclidean = ingenuityml.neighbors.KNeighborsClassifier(
            n_neighbors=1, algorithm="brute", metric="minkowski", p=2).fit(corners, corner_labels)
        self.assertEqual(int(manhattan.predict(query)[0]), 1)
        self.assertEqual(int(euclidean.predict(query)[0]), 0)

        regressor = ingenuityml.neighbors.KNeighborsRegressor(
            n_neighbors=3, algorithm="brute", metric="minkowski", leaf_size=40,
            metric_params={"p": 1, "w": feature_weight}).fit(X, target)
        sk_regressor = SkKNeighborsRegressor(
            n_neighbors=3, algorithm="brute", metric="minkowski", leaf_size=40,
            metric_params={"p": 1, "w": feature_weight}).fit(X, target)
        np.testing.assert_allclose(regressor.predict(held), sk_regressor.predict(held), atol=1e-8)

        radius = ingenuityml.neighbors.RadiusNeighborsRegressor(
            radius=8.0, algorithm="brute", metric="minkowski", leaf_size=2,
            metric_params={"p": 1}).fit(X, target)
        sk_radius = SkRadiusNeighborsRegressor(
            radius=8.0, algorithm="brute", metric="minkowski", leaf_size=2,
            metric_params={"p": 1}).fit(X, target)
        np.testing.assert_allclose(radius.predict(held), sk_radius.predict(held), atol=1e-8)

    def test_radius_classifier_outlier_and_metric_params(self):
        train = np.array([[0.0, 0.0], [1.5, 0.0], [-3.0, -3.0]])
        labels = np.array([0, 1, 0])
        query = np.array([[0.8, 0.8]])
        with self.assertRaises(ValueError):
            ingenuityml.neighbors.RadiusNeighborsClassifier(radius=0.9, algorithm="brute").fit(train, labels).predict(query)
        with self.assertRaises(ValueError):
            SkRadius(radius=0.9, algorithm="brute").fit(train, labels).predict(query)
        labeled = ingenuityml.neighbors.RadiusNeighborsClassifier(
            radius=1.1, algorithm="brute", outlier_label=0, leaf_size=4).fit(train, labels)
        sk_labeled = SkRadius(radius=1.1, algorithm="brute", outlier_label=0, leaf_size=4).fit(train, labels)
        np.testing.assert_array_equal(labeled.predict(query), sk_labeled.predict(query))
        np.testing.assert_allclose(labeled.predict_proba(query), sk_labeled.predict_proba(query), atol=1e-8)
        frequent = ingenuityml.neighbors.RadiusNeighborsClassifier(
            radius=0.9, algorithm="brute", outlier_label="most_frequent").fit(train, labels)
        sk_frequent = SkRadius(radius=0.9, algorithm="brute", outlier_label="most_frequent").fit(train, labels)
        np.testing.assert_array_equal(frequent.predict(query), sk_frequent.predict(query))
        manhattan = ingenuityml.neighbors.RadiusNeighborsClassifier(
            radius=1.1, algorithm="brute", metric="minkowski", p=2, outlier_label=0,
            metric_params={"p": 1}).fit(train, labels)
        sk_manhattan = SkRadius(
            radius=1.1, algorithm="brute", metric="minkowski", p=2, outlier_label=0,
            metric_params={"p": 1}).fit(train, labels)
        np.testing.assert_array_equal(manhattan.predict(query), sk_manhattan.predict(query))
        self.assertEqual(int(manhattan.predict(query)[0]), 0)
        self.assertEqual(int(labeled.predict(query)[0]), 1)

    def test_neighbor_graphs_follow_metric_params(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(16, 3))
        query = rng.normal(size=(4, 3))
        weight = np.array([3.0, 0.25, 0.25])
        for algorithm in ("brute", "kd_tree", "ball_tree"):
            graph = ingenuityml.neighbors.KNeighborsTransformer(
                n_neighbors=4, mode="distance", metric="minkowski", p=2, algorithm=algorithm,
                leaf_size=8, metric_params={"p": 1}).fit(X).transform(query)
            reference = SkKNeighborsTransformer(
                n_neighbors=4, mode="distance", metric="minkowski", p=2, algorithm=algorithm,
                leaf_size=8, metric_params={"p": 1}).fit(X).transform(query)
            np.testing.assert_allclose(graph, reference.toarray(), atol=1e-8)
        weighted = ingenuityml.neighbors.KNeighborsTransformer(
            n_neighbors=4, mode="distance", metric="minkowski", algorithm="brute",
            metric_params={"p": 1, "w": weight}).fit(X).transform(query)
        sk_weighted = SkKNeighborsTransformer(
            n_neighbors=4, mode="distance", metric="minkowski", algorithm="brute",
            metric_params={"p": 1, "w": weight}).fit(X).transform(query)
        np.testing.assert_allclose(weighted, sk_weighted.toarray(), atol=1e-8)
        euclidean = ingenuityml.neighbors.KNeighborsTransformer(
            n_neighbors=4, metric="minkowski", p=2).fit(X).transform(query)
        self.assertGreater(float(np.max(np.abs(weighted - euclidean))), 1e-3)

        radius_graph = ingenuityml.neighbors.RadiusNeighborsTransformer(
            radius=2.5, mode="connectivity", metric="minkowski", algorithm="kd_tree",
            leaf_size=3, metric_params={"p": 1}).fit(X).transform(query)
        sk_radius_graph = SkRadiusNeighborsTransformer(
            radius=2.5, mode="connectivity", metric="minkowski", algorithm="kd_tree",
            leaf_size=3, metric_params={"p": 1}).fit(X).transform(query)
        np.testing.assert_array_equal(radius_graph, sk_radius_graph.toarray())

        model = ingenuityml.neighbors.NearestNeighbors(
            n_neighbors=3, radius=1.5, algorithm="brute", metric="minkowski",
            leaf_size=6, metric_params={"p": 1, "w": weight}).fit(X)
        reference_model = SkNearestNeighbors(
            n_neighbors=3, radius=1.5, algorithm="brute", metric="minkowski",
            leaf_size=6, metric_params={"p": 1, "w": weight}).fit(X)
        distance_graph = model.radius_neighbors_graph(query, radius=1.5, mode="distance")
        sk_distance_graph = reference_model.radius_neighbors_graph(query, radius=1.5, mode="distance")
        np.testing.assert_allclose(distance_graph, sk_distance_graph.toarray(), atol=1e-8)
        connectivity = model.radius_neighbors_graph(mode="connectivity")
        sk_connectivity = reference_model.radius_neighbors_graph(mode="connectivity")
        np.testing.assert_array_equal(connectivity, sk_connectivity.toarray())

    def test_target_encoder_categories_and_target_type(self):
        rng = np.random.default_rng(12)
        features = rng.integers(0, 3, size=(36, 2)).astype(float)
        continuous = features[:, 0] * 1.5 - features[:, 1] + rng.normal(scale=0.2, size=36)
        base = ingenuityml.preprocessing.TargetEncoder(smooth=1.0, cv=5, target_type="continuous").fit(features, continuous)
        sk_base = SkTargetEncoder(smooth=1.0, cv=5, shuffle=False, target_type="continuous").fit(features, continuous)
        np.testing.assert_allclose(base.transform(features), sk_base.transform(features), atol=1e-10)

        supplied = [np.array([0.0, 2.0]), np.array([0.0, 1.0, 4.0])]
        limited = ingenuityml.preprocessing.TargetEncoder(
            smooth=1.0, cv=5, categories=supplied, target_type="continuous").fit(features, continuous)
        sk_limited = SkTargetEncoder(
            smooth=1.0, cv=5, shuffle=False, categories=supplied, target_type="continuous").fit(features, continuous)
        held = np.array([[1.0, 4.0], [2.0, 9.0]])
        np.testing.assert_allclose(limited.transform(held), sk_limited.transform(held), atol=1e-10)
        self.assertGreater(float(np.max(np.abs(limited.transform(held) - base.transform(held)))), 1e-3)

        binary_target = np.where(rng.normal(size=36) > 0, 5.0, 2.0)
        binary = ingenuityml.preprocessing.TargetEncoder(smooth=1.0, cv=5, target_type="binary").fit(features, binary_target)
        sk_binary = SkTargetEncoder(smooth=1.0, cv=5, shuffle=False, target_type="binary").fit(features, binary_target)
        np.testing.assert_allclose(binary.transform(features), sk_binary.transform(features), atol=1e-10)

        multiclass_target = rng.integers(0, 3, size=36).astype(float)
        multiple = ingenuityml.preprocessing.TargetEncoder(smooth=1.0, cv=5, target_type="multiclass").fit(features, multiclass_target)
        sk_multiple = SkTargetEncoder(smooth=1.0, cv=5, shuffle=False, target_type="multiclass").fit(features, multiclass_target)
        np.testing.assert_allclose(multiple.transform(features), sk_multiple.transform(features), atol=1e-10)
        self.assertEqual(multiple.transform(features).shape[1], 6)

    def test_ard_threshold_and_score_match_sklearn(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 6))
        features[:, 4] *= 0.01
        target = features[:, 0] * 2 - features[:, 1] + rng.normal(scale=0.1, size=40)
        ours = ingenuityml.linear_model.ARDRegression(compute_score=True).fit(features, target)
        sk = SkARDRegression(compute_score=True).fit(features, target)
        np.testing.assert_allclose(ours.coef(), sk.coef_, atol=1e-6)
        np.testing.assert_allclose(ours.intercept(), sk.intercept_, atol=1e-6)
        np.testing.assert_allclose(ours.scores(), sk.scores_, atol=1e-5)
        loose = ingenuityml.linear_model.ARDRegression(threshold_lambda=1e18).fit(features, target)
        sk_loose = SkARDRegression(threshold_lambda=1e18).fit(features, target)
        np.testing.assert_allclose(loose.coef(), sk_loose.coef_, atol=1e-6)
        self.assertGreater(float(np.max(np.abs(loose.coef() - ours.coef()))), 1e-4)

    def test_bayesian_ridge_init_score_and_sample_weight(self):
        rng = np.random.default_rng(8)
        features = rng.normal(size=(40, 5))
        target = features @ np.array([1.5, -0.7, 0.2, 0.0, 0.4]) + rng.normal(scale=0.15, size=40)
        weights = rng.uniform(0.2, 2.0, size=40)
        weights[0] = 0.0
        ours = ingenuityml.linear_model.BayesianRidge(compute_score=True).fit(features, target)
        sk = SkBayesianRidge(compute_score=True).fit(features, target)
        np.testing.assert_allclose(ours.coef(), sk.coef_, atol=1e-8)
        np.testing.assert_allclose(ours.intercept(), sk.intercept_, atol=1e-8)
        np.testing.assert_allclose(ours.scores(), sk.scores_, atol=1e-6)
        started = ingenuityml.linear_model.BayesianRidge(alpha_init=2.5, lambda_init=0.3, compute_score=True).fit(features, target)
        sk_started = SkBayesianRidge(alpha_init=2.5, lambda_init=0.3, compute_score=True).fit(features, target)
        np.testing.assert_allclose(started.coef(), sk_started.coef_, atol=1e-8)
        np.testing.assert_allclose(started.scores(), sk_started.scores_, atol=1e-6)
        short = ingenuityml.linear_model.BayesianRidge(max_iter=1, alpha_init=50.0, lambda_init=1e-4).fit(features, target)
        sk_short = SkBayesianRidge(max_iter=1, alpha_init=50.0, lambda_init=1e-4).fit(features, target)
        np.testing.assert_allclose(short.coef(), sk_short.coef_, atol=1e-8)
        self.assertGreater(float(np.max(np.abs(short.coef() - ingenuityml.linear_model.BayesianRidge(max_iter=1).fit(features, target).coef()))), 1e-4)
        weighted = ingenuityml.linear_model.BayesianRidge().fit(features, target, sample_weight=weights)
        sk_weighted = SkBayesianRidge().fit(features, target, sample_weight=weights)
        np.testing.assert_allclose(weighted.coef(), sk_weighted.coef_, atol=1e-8)
        np.testing.assert_allclose(weighted.intercept(), sk_weighted.intercept_, atol=1e-8)
        self.assertGreater(float(np.max(np.abs(weighted.coef() - ours.coef()))), 1e-4)

    def test_knn_imputer_weights_sentinel_and_empty_columns(self):
        rng = np.random.default_rng(5)
        values = rng.normal(size=(24, 4))
        values[0, 0] = np.nan
        values[2, 1] = np.nan
        values[5, 0] = np.nan
        values[7, 2] = np.nan
        values[11, 3] = np.nan
        uniform = ingenuityml.impute.KNNImputer(n_neighbors=3).fit_transform(values)
        sk_uniform = SkKNNImputer(n_neighbors=3).fit_transform(values)
        np.testing.assert_allclose(uniform, sk_uniform, atol=1e-8)
        distance = ingenuityml.impute.KNNImputer(n_neighbors=3, weights="distance").fit_transform(values)
        sk_distance = SkKNNImputer(n_neighbors=3, weights="distance").fit_transform(values)
        np.testing.assert_allclose(distance, sk_distance, atol=1e-8)
        self.assertGreater(float(np.max(np.abs(distance - uniform))), 1e-6)

        zeros = np.abs(rng.normal(size=(18, 3))) + 0.2
        zeros[1, 0] = 0.0
        zeros[4, 1] = 0.0
        zeros[6, 0] = 0.0
        zeros[9, 2] = 0.0
        sentinel = ingenuityml.impute.KNNImputer(n_neighbors=3, missing_values=0.0).fit_transform(zeros)
        sk_sentinel = SkKNNImputer(n_neighbors=3, missing_values=0.0).fit_transform(zeros)
        np.testing.assert_allclose(sentinel, sk_sentinel, atol=1e-8)

        empty = values.copy()
        empty[:, 2] = np.nan
        kept = ingenuityml.impute.KNNImputer(n_neighbors=3, keep_empty_features=True, add_indicator=True).fit_transform(empty)
        sk_kept = SkKNNImputer(n_neighbors=3, keep_empty_features=True, add_indicator=True).fit_transform(empty)
        np.testing.assert_allclose(kept, np.asarray(sk_kept).astype(float), atol=1e-8)
        dropped = ingenuityml.impute.KNNImputer(n_neighbors=3).fit_transform(empty)
        sk_dropped = SkKNNImputer(n_neighbors=3).fit_transform(empty)
        np.testing.assert_allclose(dropped, sk_dropped, atol=1e-8)
        self.assertEqual(kept.shape[1], empty.shape[1] + 4)
        self.assertEqual(dropped.shape[1], empty.shape[1] - 1)

    def test_isotonic_bounds_weights_and_fit_transform(self):
        features = np.array([[0.0], [1.0], [2.0], [2.0], [4.0]])
        target = np.array([1.0, 3.0, 0.5, 2.5, 4.0])
        weights = np.array([1.0, 1.0, 0.0, 4.0, 1.0])
        query = np.array([[-1.0], [0.5], [3.0], [6.0]])
        ours = ingenuityml.isotonic.IsotonicRegression(y_min=0.2, y_max=3.5).fit(features, target, sample_weight=weights)
        sk = SkIsotonicRegression(y_min=0.2, y_max=3.5).fit(features, target, sample_weight=weights)
        np.testing.assert_allclose(ours.predict(query), sk.predict(query), atol=1e-8, equal_nan=True)
        clipped = ingenuityml.isotonic.IsotonicRegression(y_min=0.2, y_max=3.5, out_of_bounds="clip").fit(
            features, target, sample_weight=weights)
        sk_clipped = SkIsotonicRegression(y_min=0.2, y_max=3.5, out_of_bounds="clip").fit(
            features, target, sample_weight=weights)
        np.testing.assert_allclose(clipped.predict(query), sk_clipped.predict(query), atol=1e-8)
        transformed = ingenuityml.isotonic.IsotonicRegression().fit_transform(features, target, sample_weight=weights)
        sk_transformed = SkIsotonicRegression().fit_transform(features, target, sample_weight=weights)
        np.testing.assert_allclose(transformed, sk_transformed, atol=1e-8)
        with self.assertRaises(ValueError):
            ingenuityml.isotonic.IsotonicRegression(out_of_bounds="raise").fit(features, target).predict(query)

    def test_missing_indicator_sentinel_sparse_and_new_columns(self):
        import scipy.sparse
        training = np.array([[0.0, 1.0, 5.0], [2.0, 0.0, 5.0], [4.0, 3.0, 5.0]])
        query = np.array([[0.0, 8.0, 5.0], [1.0, 0.0, 5.0]])
        ours = ingenuityml.impute.MissingIndicator(missing_values=0.0).fit(training)
        sk = SkMissingIndicator(missing_values=0.0).fit(training)
        np.testing.assert_allclose(ours.transform(query), sk.transform(query).astype(float))
        with self.assertRaises(ValueError):
            ours.transform(np.array([[0.0, 8.0, 0.0]]))
        self.assertGreater(ours.transform(query).shape[1], ingenuityml.impute.MissingIndicator().fit(training).transform(query).shape[1])
        sparse = ingenuityml.impute.MissingIndicator(missing_values=0.0, sparse=True, features="all").fit_transform(training)
        sk_sparse = SkMissingIndicator(missing_values=0.0, sparse=True, features="all").fit_transform(training)
        self.assertTrue(scipy.sparse.issparse(sparse))
        np.testing.assert_allclose(sparse.toarray(), np.asarray(sk_sparse.toarray()).astype(float))
        fresh = np.array([[np.nan, 1.0], [2.0, 3.0]])
        later = np.array([[1.0, np.nan], [2.0, 3.0]])
        with self.assertRaises(ValueError):
            ingenuityml.impute.MissingIndicator().fit(fresh).transform(later)
        kept = ingenuityml.impute.MissingIndicator(error_on_new=False).fit(fresh).transform(later)
        sk_kept = SkMissingIndicator(error_on_new=False).fit(fresh).transform(later)
        np.testing.assert_allclose(kept, sk_kept.astype(float))

    def test_simple_imputer_missing_indicator_and_empty_columns(self):
        values = np.array([[0.0, 1.0, 4.0], [2.0, 0.0, 6.0], [4.0, 3.0, 8.0]])
        zeros = np.zeros(values.shape[0])
        ours = ingenuityml.preprocessing.SimpleImputer(strategy="mean", missing_values=0.0).fit(values, zeros)
        sk = SkSimpleImputer(strategy="mean", missing_values=0.0).fit(values)
        np.testing.assert_allclose(ours.statistics(), sk.statistics_, atol=1e-12)
        query = np.array([[0.0, 5.0, 0.0]])
        np.testing.assert_allclose(ours.transform(query), sk.transform(query), atol=1e-12)
        self.assertGreater(float(np.max(np.abs(
            ours.transform(query) - ingenuityml.preprocessing.SimpleImputer(strategy="mean").fit(values, zeros).transform(query)))), 1e-6)

        marked = np.array([[1.0, np.nan], [3.0, 5.0], [np.nan, 7.0]])
        marked_query = np.array([[np.nan, 2.0], [4.0, np.nan]])
        with_indicator = ingenuityml.preprocessing.SimpleImputer(add_indicator=True).fit(marked, np.zeros(marked.shape[0]))
        sk_indicator = SkSimpleImputer(add_indicator=True).fit(marked)
        np.testing.assert_allclose(with_indicator.transform(marked_query), sk_indicator.transform(marked_query).astype(float), atol=1e-12)

        empty = np.array([[np.nan, 1.0], [np.nan, 3.0]])
        dropped = ingenuityml.preprocessing.SimpleImputer().fit(empty, np.zeros(2)).transform(empty)
        sk_dropped = SkSimpleImputer().fit(empty).transform(empty)
        np.testing.assert_allclose(dropped, sk_dropped, atol=1e-12)
        kept_empty = ingenuityml.preprocessing.SimpleImputer(keep_empty_features=True).fit(empty, np.zeros(2))
        sk_kept_empty = SkSimpleImputer(keep_empty_features=True).fit(empty)
        np.testing.assert_allclose(kept_empty.statistics(), sk_kept_empty.statistics_, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(kept_empty.transform(empty), sk_kept_empty.transform(empty), atol=1e-12)
        self.assertEqual(kept_empty.transform(empty).shape[1], 2)
        self.assertEqual(dropped.shape[1], 1)

    def test_nearest_centroid_shrink_priors_and_log_proba(self):
        rng = np.random.default_rng(4)
        features = rng.normal(size=(48, 3))
        labels = np.zeros(48, dtype=int)
        labels[30:] = 1
        features[labels == 1] += np.array([0.4, -0.2, 0.1])
        query = rng.normal(size=(12, 3))
        shrunk = ingenuityml.NearestCentroid(shrink_threshold=0.4).fit(features, labels)
        sk_shrunk = SkNearestCentroid(shrink_threshold=0.4).fit(features, labels)
        np.testing.assert_array_equal(shrunk.predict(query), sk_shrunk.predict(query))
        np.testing.assert_allclose(shrunk.predict_log_proba(query), sk_shrunk.predict_log_proba(query), atol=1e-8)
        plain = ingenuityml.NearestCentroid().fit(features, labels)
        self.assertGreater(float(np.max(np.abs(shrunk.predict_log_proba(query) - plain.predict_log_proba(query)))), 1e-4)

        empirical = ingenuityml.NearestCentroid(priors="empirical").fit(features, labels)
        sk_empirical = SkNearestCentroid(priors="empirical").fit(features, labels)
        np.testing.assert_array_equal(empirical.predict(query), sk_empirical.predict(query))
        np.testing.assert_allclose(empirical.predict_log_proba(query), sk_empirical.predict_log_proba(query), atol=1e-8)
        weighted = ingenuityml.NearestCentroid(priors=[0.85, 0.15]).fit(features, labels)
        sk_weighted = SkNearestCentroid(priors=[0.85, 0.15]).fit(features, labels)
        np.testing.assert_array_equal(weighted.predict(query), sk_weighted.predict(query))
        np.testing.assert_allclose(weighted.predict_log_proba(query), sk_weighted.predict_log_proba(query), atol=1e-8)

    def test_theilsen_subpopulation_iteration_and_tolerance(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(10, 2))
        target = features @ np.array([1.2, -0.4]) + rng.normal(scale=0.05, size=10)
        full = ingenuityml.linear_model.TheilSenRegressor(
            n_subsamples=3, random_state=0, max_subpopulation=1000, max_iter=300, tol=1e-3)
        sk_full = SkTheilSen(n_subsamples=3, random_state=0, max_subpopulation=1000, max_iter=300, tol=1e-3)
        full.fit(features, target)
        sk_full.fit(features, target)
        np.testing.assert_allclose(full.coef(), sk_full.coef_, atol=1e-8)
        np.testing.assert_allclose(full.intercept(), sk_full.intercept_, atol=1e-8)

        short = ingenuityml.linear_model.TheilSenRegressor(
            n_subsamples=3, random_state=0, max_subpopulation=1000, max_iter=1, tol=1e-3)
        sk_short = SkTheilSen(n_subsamples=3, random_state=0, max_subpopulation=1000, max_iter=1, tol=1e-3)
        short.fit(features, target)
        sk_short.fit(features, target)
        np.testing.assert_allclose(short.coef(), sk_short.coef_, atol=1e-8)
        np.testing.assert_allclose(short.intercept(), sk_short.intercept_, atol=1e-8)
        self.assertGreater(float(np.max(np.abs(short.coef() - full.coef()))), 1e-4)

        limited = ingenuityml.linear_model.TheilSenRegressor(
            n_subsamples=3, random_state=0, max_subpopulation=5, max_iter=300, tol=1e-12)
        sk_limited = SkTheilSen(n_subsamples=3, random_state=0, max_subpopulation=5, max_iter=300, tol=1e-12)
        limited.fit(features, target)
        sk_limited.fit(features, target)
        np.testing.assert_allclose(limited.coef(), sk_limited.coef_, atol=1e-8)
        np.testing.assert_allclose(limited.intercept(), sk_limited.intercept_, atol=1e-8)
        self.assertGreater(float(np.max(np.abs(limited.coef() - full.coef()))), 1e-4)

    def test_graphical_lasso_mode_precomputed_and_eps(self):
        rng = np.random.default_rng(1)
        features = rng.normal(size=(40, 5))
        features[:, 1] += 0.7 * features[:, 0]
        coordinate = ingenuityml.covariance.GraphicalLasso(alpha=0.15, mode="cd").fit(features)
        sk_coordinate = SkGraphicalLasso(alpha=0.15, mode="cd").fit(features)
        np.testing.assert_allclose(coordinate.covariance(), sk_coordinate.covariance_, atol=1e-8)
        np.testing.assert_allclose(coordinate.precision(), sk_coordinate.precision_, atol=1e-8)

        lars = ingenuityml.covariance.GraphicalLasso(alpha=0.15, mode="lars").fit(features)
        sk_lars = SkGraphicalLasso(alpha=0.15, mode="lars").fit(features)
        np.testing.assert_allclose(lars.covariance(), sk_lars.covariance_, atol=1e-6)
        np.testing.assert_allclose(lars.precision(), sk_lars.precision_, atol=1e-6)
        self.assertGreater(float(np.max(np.abs(lars.covariance() - coordinate.covariance()))), 1e-8)

        empirical = sk_coordinate.covariance_
        precomputed = ingenuityml.covariance.GraphicalLasso(alpha=0.05, covariance="precomputed").fit(empirical)
        sk_precomputed = SkGraphicalLasso(alpha=0.05, covariance="precomputed").fit(empirical)
        np.testing.assert_allclose(precomputed.covariance(), sk_precomputed.covariance_, atol=1e-8)
        np.testing.assert_allclose(precomputed.location(), sk_precomputed.location_, atol=1e-12)
        as_data = ingenuityml.covariance.GraphicalLasso(alpha=0.05).fit(empirical)
        self.assertGreater(float(np.max(np.abs(precomputed.covariance() - as_data.covariance()))), 1e-6)

        loose = ingenuityml.covariance.GraphicalLasso(alpha=0.15, eps=1e-2).fit(features)
        sk_loose = SkGraphicalLasso(alpha=0.15, eps=1e-2).fit(features)
        np.testing.assert_allclose(loose.covariance(), sk_loose.covariance_, atol=1e-6)
        self.assertGreater(float(np.max(np.abs(loose.covariance() - coordinate.covariance()))), 1e-8)

    def test_pls_and_cca_match_sklearn(self):
        rng = np.random.default_rng(2)
        features = rng.normal(size=(40, 5))
        targets = features @ rng.normal(size=(5, 2)) + rng.normal(scale=0.1, size=(40, 2))
        query = rng.normal(size=(8, 5))
        scores = rng.normal(size=(8, 2))

        pls = ingenuityml.cross_decomposition.PLSRegression(n_components=2).fit(features, targets)
        sk_pls = SkPLSRegression(n_components=2).fit(features, targets)
        np.testing.assert_allclose(pls.coef().T, sk_pls.coef_, atol=1e-8)
        np.testing.assert_allclose(pls.intercept(), sk_pls.intercept_, atol=1e-8)
        np.testing.assert_allclose(pls.predict(query), sk_pls.predict(query), atol=1e-8)
        np.testing.assert_allclose(pls.transform(features), sk_pls.transform(features), atol=1e-8)
        np.testing.assert_allclose(pls.inverse_transform(scores), sk_pls.inverse_transform(scores), atol=1e-8)
        np.testing.assert_allclose(pls.x_scores(), sk_pls.x_scores_, atol=1e-8)

        canonical = ingenuityml.cross_decomposition.PLSCanonical(n_components=2, algorithm="nipals").fit(features, targets)
        sk_canonical = SkPLSCanonical(n_components=2, algorithm="nipals").fit(features, targets)
        svd = ingenuityml.cross_decomposition.PLSCanonical(n_components=2, algorithm="svd").fit(features, targets)
        sk_svd = SkPLSCanonical(n_components=2, algorithm="svd").fit(features, targets)
        np.testing.assert_allclose(canonical.predict(query), sk_canonical.predict(query), atol=1e-8)
        np.testing.assert_allclose(svd.predict(query), sk_svd.predict(query), atol=1e-8)
        np.testing.assert_allclose(canonical.inverse_transform(scores), sk_canonical.inverse_transform(scores), atol=1e-8)
        self.assertGreater(float(np.max(np.abs(svd.x_weights() - canonical.x_weights()))), 1e-8)

        cca = ingenuityml.cross_decomposition.CCA(n_components=2).fit(features, targets)
        sk_cca = SkCCA(n_components=2).fit(features, targets)
        np.testing.assert_allclose(cca.predict(query), sk_cca.predict(query), atol=1e-8)
        np.testing.assert_allclose(cca.transform(features), sk_cca.transform(features), atol=1e-8)
        np.testing.assert_allclose(cca.inverse_transform(scores), sk_cca.inverse_transform(scores), atol=1e-8)

    def test_dummy_classifier_weights_constant_and_random_state(self):
        features = np.zeros((8, 2))
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        weights = np.array([1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0])
        query = np.zeros((5, 2))
        frequent = ingenuityml.ensemble.DummyClassifier(strategy="most_frequent").fit(features, labels, sample_weight=weights)
        sk_frequent = SkDummyClassifier(strategy="most_frequent").fit(features, labels, sample_weight=weights)
        np.testing.assert_array_equal(frequent.predict(query), sk_frequent.predict(query))
        np.testing.assert_allclose(frequent.predict_proba(query), sk_frequent.predict_proba(query))
        unweighted = ingenuityml.ensemble.DummyClassifier(strategy="most_frequent").fit(features, labels)
        self.assertFalse(np.array_equal(frequent.predict(query), unweighted.predict(query)))

        prior = ingenuityml.ensemble.DummyClassifier(strategy="prior").fit(features, labels, sample_weight=weights)
        sk_prior = SkDummyClassifier(strategy="prior").fit(features, labels, sample_weight=weights)
        np.testing.assert_allclose(prior.predict_proba(query), sk_prior.predict_proba(query))
        np.testing.assert_allclose(prior.predict_log_proba(query), sk_prior.predict_log_proba(query))
        self.assertGreater(float(np.max(np.abs(prior.predict_proba(query) - frequent.predict_proba(query)))), 1e-6)

        constant = ingenuityml.ensemble.DummyClassifier(strategy="constant", constant=0).fit(features, labels)
        sk_constant = SkDummyClassifier(strategy="constant", constant=0).fit(features, labels)
        np.testing.assert_array_equal(constant.predict(query), sk_constant.predict(query))
        np.testing.assert_allclose(constant.predict_log_proba(query), sk_constant.predict_log_proba(query))
        with self.assertRaises(ValueError):
            ingenuityml.ensemble.DummyClassifier(strategy="constant", constant=7).fit(features, labels)

        stratified = ingenuityml.ensemble.DummyClassifier(strategy="stratified", random_state=0).fit(features, labels, sample_weight=weights)
        sk_stratified = SkDummyClassifier(strategy="stratified", random_state=0).fit(features, labels, sample_weight=weights)
        np.testing.assert_array_equal(stratified.predict(query), sk_stratified.predict(query))
        np.testing.assert_allclose(
            ingenuityml.ensemble.DummyClassifier(strategy="stratified", random_state=0).fit(features, labels, sample_weight=weights).predict_proba(query),
            SkDummyClassifier(strategy="stratified", random_state=0).fit(features, labels, sample_weight=weights).predict_proba(query))
        longer = np.zeros((40, 2))
        other = ingenuityml.ensemble.DummyClassifier(strategy="stratified", random_state=1).fit(features, labels, sample_weight=weights)
        self.assertFalse(np.array_equal(stratified.predict(longer), other.predict(longer)))

        uniform = ingenuityml.ensemble.DummyClassifier(strategy="uniform", random_state=1).fit(features, labels)
        sk_uniform = SkDummyClassifier(strategy="uniform", random_state=1).fit(features, labels)
        np.testing.assert_array_equal(uniform.predict(query), sk_uniform.predict(query))
        np.testing.assert_allclose(uniform.predict_proba(query), sk_uniform.predict_proba(query))

    def test_optics_metric_params_algorithm_and_leaf_size(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(24, 2))
        features[:12] += np.array([2.5, -1.0])
        euclidean = ingenuityml.cluster.OPTICS(min_samples=4, metric="minkowski", p=2).fit(features)
        manhattan = ingenuityml.cluster.OPTICS(min_samples=4, metric="minkowski", p=1).fit(features)
        sk_euclidean = SkOPTICS(min_samples=4, metric="minkowski", p=2).fit(features)
        sk_manhattan = SkOPTICS(min_samples=4, metric="minkowski", p=1).fit(features)
        np.testing.assert_array_equal(euclidean.labels(), sk_euclidean.labels_)
        np.testing.assert_allclose(euclidean.reachability(), sk_euclidean.reachability_, atol=1e-8)
        np.testing.assert_array_equal(manhattan.labels(), sk_manhattan.labels_)
        np.testing.assert_allclose(manhattan.reachability(), sk_manhattan.reachability_, atol=1e-8)
        self.assertFalse(np.array_equal(euclidean.reachability(), manhattan.reachability()))

        weights = {"w": [1.0, 4.0]}
        weighted = ingenuityml.cluster.OPTICS(min_samples=4, metric="minkowski", p=2, metric_params=weights, algorithm="brute").fit(features)
        sk_weighted = SkOPTICS(min_samples=4, metric="minkowski", p=2, metric_params=weights, algorithm="brute").fit(features)
        np.testing.assert_array_equal(weighted.labels(), sk_weighted.labels_)
        np.testing.assert_allclose(weighted.reachability(), sk_weighted.reachability_, atol=1e-8)
        self.assertGreater(float(np.nanmax(np.abs(weighted.reachability() - euclidean.reachability()))), 1e-6)

        tree = ingenuityml.cluster.OPTICS(min_samples=4, metric="minkowski", p=1, algorithm="kd_tree", leaf_size=10).fit(features)
        ball = ingenuityml.cluster.OPTICS(min_samples=4, metric="minkowski", p=1, algorithm="ball_tree", leaf_size=5).fit(features)
        sk_tree = SkOPTICS(min_samples=4, metric="minkowski", p=1, algorithm="kd_tree", leaf_size=10).fit(features)
        sk_ball = SkOPTICS(min_samples=4, metric="minkowski", p=1, algorithm="ball_tree", leaf_size=5).fit(features)
        np.testing.assert_array_equal(tree.labels(), sk_tree.labels_)
        np.testing.assert_array_equal(ball.ordering(), sk_ball.ordering_)
        with self.assertRaises(ValueError):
            ingenuityml.cluster.OPTICS(min_samples=4, leaf_size=0).fit(features)

    def test_dbscan_metric_weights_and_sample_weight(self):
        rng = np.random.default_rng(4)
        features = rng.normal(size=(36, 2))
        features[:18] += np.array([2.0, 0.4])
        euclidean = ingenuityml.cluster.DBSCAN(eps=0.7, min_samples=4, metric="minkowski", p=2).fit(features)
        manhattan = ingenuityml.cluster.DBSCAN(eps=0.9, min_samples=4, metric="minkowski", p=1).fit(features)
        sk_euclidean = SkDBSCAN(eps=0.7, min_samples=4, metric="minkowski", p=2).fit(features)
        sk_manhattan = SkDBSCAN(eps=0.9, min_samples=4, metric="minkowski", p=1).fit(features)
        np.testing.assert_array_equal(euclidean.labels(), sk_euclidean.labels_)
        np.testing.assert_array_equal(manhattan.labels(), sk_manhattan.labels_)
        self.assertFalse(np.array_equal(euclidean.labels(), manhattan.labels()))

        weights = {"w": [1.0, 3.0]}
        weighted = ingenuityml.cluster.DBSCAN(eps=0.8, min_samples=4, metric="minkowski", p=2, metric_params=weights, algorithm="brute").fit(features)
        sk_weighted = SkDBSCAN(eps=0.8, min_samples=4, metric="minkowski", p=2, metric_params=weights, algorithm="brute").fit(features)
        np.testing.assert_array_equal(weighted.labels(), sk_weighted.labels_)
        self.assertFalse(np.array_equal(weighted.labels(), ingenuityml.cluster.DBSCAN(eps=0.8, min_samples=4).fit(features).labels()))

        tree = ingenuityml.cluster.DBSCAN(eps=0.9, min_samples=4, metric="minkowski", p=1, algorithm="kd_tree", leaf_size=12).fit(features)
        ball = ingenuityml.cluster.DBSCAN(eps=0.9, min_samples=4, metric="minkowski", p=1, algorithm="ball_tree", leaf_size=6).fit(features)
        np.testing.assert_array_equal(tree.labels(), SkDBSCAN(eps=0.9, min_samples=4, metric="minkowski", p=1, algorithm="kd_tree", leaf_size=12).fit(features).labels_)
        np.testing.assert_array_equal(ball.labels(), SkDBSCAN(eps=0.9, min_samples=4, metric="minkowski", p=1, algorithm="ball_tree", leaf_size=6).fit(features).labels_)

        sample_weight = np.ones(features.shape[0])
        sample_weight[:6] = 0.2
        weighted_samples = ingenuityml.cluster.DBSCAN(eps=0.7, min_samples=4).fit(features, sample_weight=sample_weight)
        sk_samples = SkDBSCAN(eps=0.7, min_samples=4).fit(features, sample_weight=sample_weight)
        np.testing.assert_array_equal(weighted_samples.labels(), sk_samples.labels_)
        self.assertFalse(np.array_equal(weighted_samples.labels(), euclidean.labels()))
        with self.assertRaises(ValueError):
            ingenuityml.cluster.DBSCAN(eps=0.5, leaf_size=0).fit(features)

    def test_birch_partial_fit_transform_and_compute_labels(self):
        rng = np.random.default_rng(5)
        features = rng.normal(size=(60, 3))
        features[:30] += 2.0
        first, second = features[:30], features[30:]
        incremental = ingenuityml.cluster.Birch(n_clusters=3, threshold=0.5, branching_factor=8)
        incremental.partial_fit(first)
        incremental.partial_fit(second)
        sk = SkBirch(n_clusters=3, threshold=0.5, branching_factor=8)
        sk.partial_fit(first)
        sk.partial_fit(second)
        np.testing.assert_allclose(incremental.subcluster_centers(), sk.subcluster_centers_, atol=1e-10)
        np.testing.assert_array_equal(incremental.labels(), sk.labels_)
        first_only = ingenuityml.cluster.Birch(n_clusters=3, threshold=0.5, branching_factor=8).partial_fit(first)
        self.assertNotEqual(incremental.subcluster_centers().shape, first_only.subcluster_centers().shape)

        transformed = incremental.transform(features[:8])
        np.testing.assert_allclose(transformed, sk.transform(features[:8]), atol=1e-7)
        fitted = ingenuityml.cluster.Birch(n_clusters=3, threshold=0.5, branching_factor=8).fit_transform(features)
        np.testing.assert_allclose(fitted, SkBirch(n_clusters=3, threshold=0.5, branching_factor=8).fit_transform(features), atol=1e-7)

        unlabeled = ingenuityml.cluster.Birch(n_clusters=3, threshold=0.5, branching_factor=8, compute_labels=False).fit(features)
        sk_unlabeled = SkBirch(n_clusters=3, threshold=0.5, branching_factor=8, compute_labels=False).fit(features)
        np.testing.assert_allclose(unlabeled.subcluster_centers(), sk_unlabeled.subcluster_centers_, atol=1e-10)
        np.testing.assert_array_equal(unlabeled.predict(features), sk_unlabeled.predict(features))
        with self.assertRaises(RuntimeError):
            unlabeled.labels()

    def test_fastica_whiten_solver_init_and_contrast(self):
        rng = np.random.default_rng(6)
        features = rng.normal(size=(36, 4)) + np.array([0.4, -1.0, 0.2, 1.5])
        initial = np.array([[0.2, -0.4, 0.1], [0.5, 0.3, -0.2], [-0.1, 0.6, 0.4]])
        svd = ingenuityml.decomposition.FastICA(n_components=3, random_state=0, whiten_solver="svd").fit(features)
        eigh = ingenuityml.decomposition.FastICA(n_components=3, random_state=0, whiten_solver="eigh").fit(features)
        sk_svd = SkFastICA(n_components=3, random_state=0, whiten_solver="svd").fit(features)
        sk_eigh = SkFastICA(n_components=3, random_state=0, whiten_solver="eigh").fit(features)
        np.testing.assert_allclose(svd.transform(features), sk_svd.transform(features), atol=1e-6)
        np.testing.assert_allclose(eigh.transform(features), sk_eigh.transform(features), atol=1e-6)

        arbitrary = ingenuityml.decomposition.FastICA(n_components=3, random_state=0, whiten="arbitrary-variance").fit(features)
        np.testing.assert_allclose(
            arbitrary.transform(features),
            SkFastICA(n_components=3, random_state=0, whiten="arbitrary-variance").fit(features).transform(features),
            atol=1e-6)
        self.assertGreater(float(np.max(np.abs(arbitrary.transform(features) - svd.transform(features)))), 1e-6)

        cube = ingenuityml.decomposition.FastICA(n_components=3, random_state=0, fun="cube", max_iter=15, tol=0).fit(features)
        np.testing.assert_allclose(
            cube.transform(features),
            SkFastICA(n_components=3, random_state=0, fun="cube", max_iter=15, tol=0).fit(features).transform(features),
            atol=1e-6)
        exponential = ingenuityml.decomposition.FastICA(n_components=3, random_state=0, fun="exp").fit(features)
        np.testing.assert_allclose(
            exponential.transform(features),
            SkFastICA(n_components=3, random_state=0, fun="exp").fit(features).transform(features),
            atol=1e-6)
        steep = ingenuityml.decomposition.FastICA(n_components=3, random_state=0, fun="logcosh", fun_args={"alpha": 1.8}).fit(features)
        np.testing.assert_allclose(
            steep.transform(features),
            SkFastICA(n_components=3, random_state=0, fun="logcosh", fun_args={"alpha": 1.8}).fit(features).transform(features),
            atol=1e-6)
        self.assertGreater(float(np.max(np.abs(steep.transform(features) - svd.transform(features)))), 1e-6)

        started = ingenuityml.decomposition.FastICA(n_components=3, w_init=initial, algorithm="deflation", whiten="unit-variance").fit(features)
        np.testing.assert_allclose(
            started.transform(features),
            SkFastICA(n_components=3, w_init=initial, algorithm="deflation", whiten="unit-variance").fit(features).transform(features),
            atol=1e-6)
        np.testing.assert_allclose(started.inverse_transform(started.transform(features)), SkFastICA(n_components=3, w_init=initial, algorithm="deflation").fit(features).inverse_transform(started.transform(features)), atol=1e-5)

    def test_pca_solvers_whiten_and_scores(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 12))
        features[:, 6:] += 0.3 * features[:, :6]
        query = rng.normal(size=(8, 12))
        for solver, extra in (
            ("full", {}),
            ("arpack", {"tol": 0.0}),
            ("randomized", {"iterated_power": 4, "n_oversamples": 6, "power_iteration_normalizer": "LU"}),
        ):
            ours = ingenuityml.decomposition.PCA(n_components=3, svd_solver=solver, random_state=1, **extra).fit(features)
            theirs = SkPCA(n_components=3, svd_solver=solver, random_state=1, **extra).fit(features)
            np.testing.assert_allclose(ours.components(), theirs.components_, atol=1e-8)
            np.testing.assert_allclose(ours.explained_variance(), theirs.explained_variance_, atol=1e-8)
            np.testing.assert_allclose(ours.explained_variance_ratio(), theirs.explained_variance_ratio_, atol=1e-8)
            np.testing.assert_allclose(ours.singular_values(), theirs.singular_values_, atol=1e-8)
            self.assertAlmostEqual(ours.noise_variance(), theirs.noise_variance_, places=8)
            np.testing.assert_allclose(ours.transform(query), theirs.transform(query), atol=1e-8)
            np.testing.assert_allclose(ours.score_samples(query), theirs.score_samples(query), atol=1e-6)
        tall = rng.normal(size=(80, 4))
        ours_cov = ingenuityml.decomposition.PCA(n_components=2, svd_solver="covariance_eigh", whiten=True).fit(tall)
        sk_cov = SkPCA(n_components=2, svd_solver="covariance_eigh", whiten=True).fit(tall)
        np.testing.assert_allclose(ours_cov.components(), sk_cov.components_, atol=1e-8)
        np.testing.assert_allclose(ours_cov.transform(tall), sk_cov.transform(tall), atol=1e-7)
        np.testing.assert_allclose(ours_cov.inverse_transform(ours_cov.transform(tall[:5])), sk_cov.inverse_transform(sk_cov.transform(tall[:5])), atol=1e-7)
        shallow = ingenuityml.decomposition.PCA(
            n_components=2, svd_solver="randomized", iterated_power=0, n_oversamples=2, random_state=0
        ).fit(features)
        deep = ingenuityml.decomposition.PCA(
            n_components=2, svd_solver="randomized", iterated_power=5, n_oversamples=10, random_state=0
        ).fit(features)
        self.assertGreater(np.max(np.abs(shallow.components() - deep.components())), 1e-3)

    def test_truncated_svd_randomized_arpack_and_variance(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 18))
        features[:, 10:] += 0.05 * features[:, :8]
        wide = rng.normal(size=(14, 28))
        for data in (features, wide):
            for kwargs in (
                {"n_iter": 0, "n_oversamples": 2, "power_iteration_normalizer": "none", "random_state": 0},
                {"n_iter": 5, "n_oversamples": 10, "power_iteration_normalizer": "auto", "random_state": 1},
                {"n_iter": 4, "n_oversamples": 3, "power_iteration_normalizer": "QR", "random_state": 2},
                {"n_iter": 4, "n_oversamples": 3, "power_iteration_normalizer": "LU", "random_state": 2},
                {"n_iter": 1, "n_oversamples": 12, "power_iteration_normalizer": "none", "random_state": 3},
            ):
                ours = ingenuityml.decomposition.TruncatedSVD(n_components=3, algorithm="randomized", **kwargs)
                theirs = SkTruncatedSVD(n_components=3, algorithm="randomized", **kwargs)
                np.testing.assert_allclose(ours.fit_transform(data), theirs.fit_transform(data), atol=1e-8)
                np.testing.assert_allclose(ours.components(), theirs.components_, atol=1e-8)
                np.testing.assert_allclose(ours.singular_values(), theirs.singular_values_, atol=1e-8)
                np.testing.assert_allclose(ours.explained_variance(), theirs.explained_variance_, atol=1e-8)
                np.testing.assert_allclose(ours.explained_variance_ratio(), theirs.explained_variance_ratio_, atol=1e-8)
        shallow = ingenuityml.decomposition.TruncatedSVD(
            n_components=4, algorithm="randomized", n_iter=0, n_oversamples=2, random_state=0
        ).fit(features)
        deep = ingenuityml.decomposition.TruncatedSVD(
            n_components=4, algorithm="randomized", n_iter=5, n_oversamples=10, random_state=0
        ).fit(features)
        self.assertGreater(np.max(np.abs(shallow.components() - deep.components())), 0.1)
        spectrum = rng.normal(size=(36, 16))
        left, values, right = np.linalg.svd(spectrum, full_matrices=False)
        values = np.linspace(4.0, 0.2, values.shape[0])
        slow = (left * values) @ right
        ours_exact = ingenuityml.decomposition.TruncatedSVD(
            n_components=3, algorithm="arpack", tol=0.0, random_state=0
        )
        sk_exact = SkTruncatedSVD(n_components=3, algorithm="arpack", tol=0.0, random_state=0)
        np.testing.assert_allclose(ours_exact.fit_transform(slow), sk_exact.fit_transform(slow), atol=1e-8)
        np.testing.assert_allclose(ours_exact.components(), sk_exact.components_, atol=1e-8)
        np.testing.assert_allclose(ours_exact.singular_values(), sk_exact.singular_values_, atol=1e-8)
        ours_tol = ingenuityml.decomposition.TruncatedSVD(
            n_components=3, algorithm="arpack", tol=1e-8, random_state=0
        )
        sk_tol = SkTruncatedSVD(n_components=3, algorithm="arpack", tol=1e-8, random_state=0)
        np.testing.assert_allclose(ours_tol.fit_transform(slow), sk_tol.fit_transform(slow), atol=1e-8)
        np.testing.assert_allclose(ours_tol.explained_variance(), sk_tol.explained_variance_, atol=1e-8)

    def test_local_outlier_factor_metric_novelty_and_scores(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(36, 3))
        X[:4] += 6.0
        query = np.vstack([X[:3], rng.normal(size=(4, 3)) + 5.0])
        weights = np.array([1.0, 0.25, 2.0])
        ours = ingenuityml.outlier_detection.LocalOutlierFactor(
            n_neighbors=5, metric="minkowski", contamination=0.15, novelty=True,
            metric_params={"p": 1, "w": weights}, algorithm="brute", leaf_size=12,
        ).fit(X)
        theirs = SkLocalOutlierFactor(
            n_neighbors=5, metric="minkowski", contamination=0.15, novelty=True,
            metric_params={"p": 1, "w": weights}, algorithm="brute", leaf_size=12,
        ).fit(X)
        np.testing.assert_allclose(ours.negative_outlier_factor_, theirs.negative_outlier_factor_, atol=1e-10)
        self.assertAlmostEqual(ours.offset_, theirs.offset_)
        np.testing.assert_allclose(ours.score_samples(query), theirs.score_samples(query), atol=1e-10)
        np.testing.assert_allclose(ours.decision_function(query), theirs.decision_function(query), atol=1e-10)
        np.testing.assert_array_equal(ours.predict(query), theirs.predict(query))
        euclidean = ingenuityml.outlier_detection.LocalOutlierFactor(n_neighbors=5, contamination="auto", novelty=True, algorithm="kd_tree").fit(X)
        tree = SkLocalOutlierFactor(n_neighbors=5, contamination="auto", novelty=True, algorithm="kd_tree").fit(X)
        np.testing.assert_allclose(euclidean.negative_outlier_factor_, tree.negative_outlier_factor_, atol=1e-10)
        training = ingenuityml.outlier_detection.LocalOutlierFactor(
            n_neighbors=5, metric="minkowski", contamination=0.15,
            metric_params={"p": 1, "w": weights}, algorithm="brute",
        )
        sk_training = SkLocalOutlierFactor(
            n_neighbors=5, metric="minkowski", contamination=0.15,
            metric_params={"p": 1, "w": weights}, algorithm="brute",
        )
        np.testing.assert_array_equal(training.fit_predict(X), sk_training.fit_predict(X))
        with self.assertRaises(Exception):
            ingenuityml.outlier_detection.LocalOutlierFactor(n_neighbors=5, novelty=False).fit(X).predict(query)
        with self.assertRaises(Exception):
            ingenuityml.outlier_detection.LocalOutlierFactor(n_neighbors=5, novelty=True).fit_predict(X)

    def test_factor_analysis_noise_svd_rotation_and_scores(self):
        rng = np.random.default_rng(7)
        features = rng.normal(size=(48, 5))
        features[:, 3] = 0.7 * features[:, 0] + 0.2 * rng.normal(size=48)
        noise = np.array([0.2, 0.8, 0.4, 1.1, 0.3])
        lapack = ingenuityml.decomposition.FactorAnalysis(n_components=2, svd_method="lapack", noise_variance_init=noise, random_state=0).fit(features)
        sk_lapack = SkFactorAnalysis(n_components=2, svd_method="lapack", noise_variance_init=noise, random_state=0).fit(features)
        np.testing.assert_allclose(np.abs(lapack.components()), np.abs(sk_lapack.components_), atol=1e-6)
        np.testing.assert_allclose(lapack.noise_variance(), sk_lapack.noise_variance_, atol=1e-6)
        np.testing.assert_allclose(lapack.score_samples(features[:10]), sk_lapack.score_samples(features[:10]), atol=1e-6)
        self.assertGreater(float(np.max(np.abs(lapack.noise_variance() - np.ones(5)))), 1e-3)

        randomized = ingenuityml.decomposition.FactorAnalysis(n_components=2, svd_method="randomized", iterated_power=3, random_state=0).fit(features)
        sk_random = SkFactorAnalysis(n_components=2, svd_method="randomized", iterated_power=3, random_state=0).fit(features)
        np.testing.assert_allclose(np.abs(randomized.components()), np.abs(sk_random.components_), atol=1e-5)
        np.testing.assert_allclose(randomized.noise_variance(), sk_random.noise_variance_, atol=1e-5)
        wide = np.random.default_rng(2).normal(size=(80, 20))
        wide[:, 10:] += 0.05 * wide[:, :10]
        powered = ingenuityml.decomposition.FactorAnalysis(n_components=4, svd_method="randomized", iterated_power=3, random_state=0).fit(wide)
        sk_powered = SkFactorAnalysis(n_components=4, svd_method="randomized", iterated_power=3, random_state=0).fit(wide)
        shallow = ingenuityml.decomposition.FactorAnalysis(n_components=4, svd_method="randomized", iterated_power=0, random_state=0).fit(wide)
        sk_shallow = SkFactorAnalysis(n_components=4, svd_method="randomized", iterated_power=0, random_state=0).fit(wide)
        np.testing.assert_allclose(np.abs(powered.components()), np.abs(sk_powered.components_), atol=1e-5)
        np.testing.assert_allclose(shallow.noise_variance(), sk_shallow.noise_variance_, atol=1e-5)
        self.assertGreater(float(np.max(np.abs(powered.noise_variance() - shallow.noise_variance()))), 1e-3)

        rotated = ingenuityml.decomposition.FactorAnalysis(n_components=2, svd_method="lapack", rotation="varimax", random_state=0).fit(features)
        sk_rotated = SkFactorAnalysis(n_components=2, svd_method="lapack", rotation="varimax", random_state=0).fit(features)
        np.testing.assert_allclose(np.abs(rotated.components()), np.abs(sk_rotated.components_), atol=1e-5)
        plain = ingenuityml.decomposition.FactorAnalysis(n_components=2, svd_method="lapack", random_state=0).fit(features)
        self.assertGreater(float(np.max(np.abs(np.abs(rotated.components()) - np.abs(plain.components())))), 1e-4)

    def test_feature_hasher_fit_returns_self(self):
        rows = [{"dog": 1, "cat": 2}, {"dog": 3, "bird": 1}]
        hasher = ingenuityml.feature_extraction.FeatureHasher(n_features=8)
        self.assertIs(hasher.fit(rows), hasher)
        hashed = np.asarray(hasher.transform(rows))
        sk = SkHasher(n_features=8).fit(rows).transform(rows)
        np.testing.assert_allclose(hashed, sk.toarray(), atol=1e-8)

    def test_discrete_naive_bayes_weights_priors_and_partial_fit(self):
        rng = np.random.default_rng(0)
        counts = rng.integers(0, 6, size=(40, 5)).astype(float)
        labels = rng.integers(0, 2, size=40)
        weight = rng.uniform(0.2, 2.0, size=40)
        prior = np.array([0.2, 0.8])
        query = rng.integers(0, 6, size=(8, 5)).astype(float)

        ours = ingenuityml.naive_bayes.MultinomialNB(alpha=0.5, class_prior=prior, force_alpha=False).fit(
            counts, labels, sample_weight=weight
        )
        theirs = SkMultinomialNB(alpha=0.5, class_prior=prior, force_alpha=False).fit(
            counts, labels, sample_weight=weight
        )
        np.testing.assert_allclose(ours.predict_log_proba(query), theirs.predict_log_proba(query), atol=1e-8)
        np.testing.assert_array_equal(ours.predict(query), theirs.predict(query))

        tiny = ingenuityml.naive_bayes.MultinomialNB(alpha=1e-12, force_alpha=False).fit(counts, labels)
        kept = ingenuityml.naive_bayes.MultinomialNB(alpha=1e-12, force_alpha=True).fit(counts, labels)
        sk_tiny = SkMultinomialNB(alpha=1e-12, force_alpha=False).fit(counts, labels)
        sk_kept = SkMultinomialNB(alpha=1e-12, force_alpha=True).fit(counts, labels)
        np.testing.assert_allclose(tiny.predict_proba(query), sk_tiny.predict_proba(query), atol=1e-8)
        np.testing.assert_allclose(kept.predict_proba(query), sk_kept.predict_proba(query), atol=1e-8)

        incremental = ingenuityml.naive_bayes.MultinomialNB(alpha=0.5, class_prior=prior)
        incremental.partial_fit(counts[:15], labels[:15], classes=np.array([0, 1]), sample_weight=weight[:15])
        incremental.partial_fit(counts[15:], labels[15:], sample_weight=weight[15:])
        sk_incremental = SkMultinomialNB(alpha=0.5, class_prior=prior)
        sk_incremental.partial_fit(counts[:15], labels[:15], classes=np.array([0, 1]), sample_weight=weight[:15])
        sk_incremental.partial_fit(counts[15:], labels[15:], sample_weight=weight[15:])
        np.testing.assert_allclose(incremental.predict_log_proba(query), sk_incremental.predict_log_proba(query), atol=1e-8)
        whole = ingenuityml.naive_bayes.MultinomialNB(alpha=0.5, class_prior=prior).fit(counts, labels, sample_weight=weight)
        np.testing.assert_allclose(incremental.predict_log_proba(query), whole.predict_log_proba(query), atol=1e-8)

        continuous = rng.normal(size=(40, 5))
        held_out_binary = rng.normal(size=(8, 5))
        bernoulli = ingenuityml.naive_bayes.BernoulliNB(alpha=0.7, binarize=0.0, class_prior=prior).fit(
            continuous, labels, sample_weight=weight
        )
        sk_bernoulli = SkBernoulliNB(alpha=0.7, binarize=0.0, class_prior=prior).fit(
            continuous, labels, sample_weight=weight
        )
        np.testing.assert_allclose(bernoulli.predict_log_proba(held_out_binary), sk_bernoulli.predict_log_proba(held_out_binary), atol=1e-8)

        complement = ingenuityml.naive_bayes.ComplementNB(alpha=0.4, norm=True).fit(counts, labels, sample_weight=weight)
        sk_complement = SkComplementNB(alpha=0.4, norm=True).fit(counts, labels, sample_weight=weight)
        np.testing.assert_allclose(complement.predict_log_proba(query), sk_complement.predict_log_proba(query), atol=1e-8)
        unnormalized = ingenuityml.naive_bayes.ComplementNB(alpha=0.4, norm=False).fit(counts, labels, sample_weight=weight)
        self.assertGreater(float(np.max(np.abs(complement.predict_proba(query) - unnormalized.predict_proba(query)))), 1e-4)

        categories = rng.integers(0, 4, size=(40, 3))
        categorical = ingenuityml.naive_bayes.CategoricalNB(alpha=0.3, min_categories=6, class_prior=prior).fit(
            categories, labels, sample_weight=weight
        )
        sk_categorical = SkCategoricalNB(alpha=0.3, min_categories=6, class_prior=prior).fit(
            categories, labels, sample_weight=weight
        )
        held_out = rng.integers(0, 4, size=(8, 3))
        np.testing.assert_allclose(categorical.predict_log_proba(held_out), sk_categorical.predict_log_proba(held_out), atol=1e-8)
        self.assertEqual(list(categorical.n_categories()), [6, 6, 6])

    def test_discriminant_analysis_solvers_priors_and_shrinkage(self):
        rng = np.random.default_rng(0)
        features = np.vstack([
            rng.normal(loc=[-1.0, 0.2, 0.0, 0.4], scale=[1.0, 0.6, 0.8, 0.5], size=(50, 4)),
            rng.normal(loc=[1.2, -0.4, 0.6, -0.2], scale=[0.7, 1.1, 0.5, 0.9], size=(40, 4)),
            rng.normal(loc=[0.1, 1.3, -1.0, 0.8], scale=[0.8, 0.4, 0.9, 0.6], size=(36, 4)),
        ])
        labels = np.array([0] * 50 + [1] * 40 + [2] * 36)
        query = rng.normal(size=(12, 4))
        prior = np.array([0.2, 0.5, 0.3])

        svd = ingenuityml.discriminant_analysis.LinearDiscriminantAnalysis(solver="svd", priors=prior, store_covariance=True).fit(features, labels)
        sk_svd = SkLDA(solver="svd", priors=prior, store_covariance=True).fit(features, labels)
        np.testing.assert_allclose(svd.predict_log_proba(query), sk_svd.predict_log_proba(query), atol=1e-8)
        np.testing.assert_allclose(svd.transform(query), sk_svd.transform(query), atol=1e-8)
        np.testing.assert_allclose(svd.covariance(), sk_svd.covariance_, atol=1e-8)
        np.testing.assert_allclose(svd.decision_function(query), sk_svd.decision_function(query), atol=1e-8)
        narrow = ingenuityml.discriminant_analysis.LinearDiscriminantAnalysis(n_components=1, priors=prior).fit(features, labels)
        sk_narrow = SkLDA(n_components=1, priors=prior).fit(features, labels)
        self.assertEqual(narrow.transform(query).shape[1], 1)
        np.testing.assert_allclose(narrow.transform(query), sk_narrow.transform(query), atol=1e-8)

        eigen = ingenuityml.discriminant_analysis.LinearDiscriminantAnalysis(solver="eigen", shrinkage=0.2).fit(features, labels)
        sk_eigen = SkLDA(solver="eigen", shrinkage=0.2).fit(features, labels)
        np.testing.assert_allclose(eigen.predict_log_proba(query), sk_eigen.predict_log_proba(query), atol=1e-8)
        np.testing.assert_allclose(np.abs(eigen.transform(query)), np.abs(sk_eigen.transform(query)), atol=1e-7)
        least = ingenuityml.discriminant_analysis.LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=prior).fit(features, labels)
        sk_least = SkLDA(solver="lsqr", shrinkage="auto", priors=prior).fit(features, labels)
        np.testing.assert_allclose(least.predict_log_proba(query), sk_least.predict_log_proba(query), atol=1e-8)
        estimated = ingenuityml.discriminant_analysis.LinearDiscriminantAnalysis(
            solver="lsqr", covariance_estimator=SkEmpiricalEstimator()
        ).fit(features, labels)
        sk_estimated = SkLDA(solver="lsqr", covariance_estimator=SkEmpiricalEstimator()).fit(features, labels)
        np.testing.assert_allclose(estimated.predict_log_proba(query), sk_estimated.predict_log_proba(query), atol=1e-8)

        ill = features.copy()
        ill[:, 3] = ill[:, 0] + 0.5 * ill[:, 1] + 1e-4 * rng.normal(size=ill.shape[0])
        loose = ingenuityml.discriminant_analysis.LinearDiscriminantAnalysis(solver="svd", tol=0.2).fit(ill, labels)
        tight = ingenuityml.discriminant_analysis.LinearDiscriminantAnalysis(solver="svd", tol=1e-12).fit(ill, labels)
        sk_loose = SkLDA(solver="svd", tol=0.2).fit(ill, labels)
        sk_tight = SkLDA(solver="svd", tol=1e-12).fit(ill, labels)
        np.testing.assert_allclose(loose.predict_log_proba(query), sk_loose.predict_log_proba(query), atol=1e-7)
        np.testing.assert_allclose(tight.predict_log_proba(query), sk_tight.predict_log_proba(query), atol=1e-7)
        self.assertGreater(float(np.max(np.abs(loose.predict_log_proba(query) - tight.predict_log_proba(query)))), 1e-6)

        binary = labels.copy()
        binary[labels == 2] = 1
        quadratic = ingenuityml.discriminant_analysis.QuadraticDiscriminantAnalysis(reg_param=0.1, priors=np.array([0.35, 0.65]), store_covariance=True).fit(features, binary)
        sk_quadratic = SkQDA(reg_param=0.1, priors=np.array([0.35, 0.65]), store_covariance=True).fit(features, binary)
        np.testing.assert_allclose(quadratic.predict_log_proba(query), sk_quadratic.predict_log_proba(query), atol=1e-8)
        np.testing.assert_allclose(quadratic.decision_function(query), sk_quadratic.decision_function(query), atol=1e-8)
        for ours_cov, sk_cov in zip(quadratic.covariance(), sk_quadratic.covariance_):
            np.testing.assert_allclose(ours_cov, sk_cov, atol=1e-8)
        shrunk = ingenuityml.discriminant_analysis.QuadraticDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(features, binary)
        sk_shrunk = SkQDA(solver="eigen", shrinkage="auto").fit(features, binary)
        np.testing.assert_allclose(shrunk.predict_log_proba(query), sk_shrunk.predict_log_proba(query), atol=1e-7)
        custom = ingenuityml.discriminant_analysis.QuadraticDiscriminantAnalysis(solver="eigen", covariance_estimator=SkOASEstimator()).fit(features, binary)
        sk_custom = SkQDA(solver="eigen", covariance_estimator=SkOASEstimator()).fit(features, binary)
        np.testing.assert_allclose(custom.predict_log_proba(query), sk_custom.predict_log_proba(query), atol=1e-7)

    def test_kbins_quantile_method_weights_and_subsample(self):
        rng = np.random.default_rng(1)
        features = rng.normal(size=(60, 2))
        features[:8, 0] += 4.0
        query = rng.normal(size=(10, 2))
        weight = rng.uniform(0.1, 3.0, size=60)
        weight[3] = 0.0

        for method in ("averaged_inverted_cdf", "linear", "weibull", "hazen"):
            ours = ingenuityml.preprocessing.KBinsDiscretizer(
                n_bins=4, encode="ordinal", strategy="quantile", quantile_method=method, subsample=None
            ).fit(features)
            theirs = SkKBins(n_bins=4, encode="ordinal", strategy="quantile", quantile_method=method, subsample=None).fit(features)
            np.testing.assert_allclose(ours.transform(query), theirs.transform(query), atol=0)
            for left, right in zip(ours.bin_edges(), theirs.bin_edges_):
                np.testing.assert_allclose(left, right, atol=1e-10)

        weighted = ingenuityml.preprocessing.KBinsDiscretizer(
            n_bins=4, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf", subsample=None
        ).fit(features, sample_weight=weight)
        sk_weighted = SkKBins(
            n_bins=4, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf", subsample=None
        ).fit(features, sample_weight=weight)
        np.testing.assert_allclose(weighted.transform(query), sk_weighted.transform(query), atol=0)
        uniform = ingenuityml.preprocessing.KBinsDiscretizer(
            n_bins=4, encode="onehot-dense", strategy="uniform", subsample=None
        ).fit(features, sample_weight=weight)
        sk_uniform = SkKBins(n_bins=4, encode="onehot-dense", strategy="uniform", subsample=None).fit(features, sample_weight=weight)
        np.testing.assert_allclose(uniform.transform(features), sk_uniform.transform(features), atol=0)
        sampled = ingenuityml.preprocessing.KBinsDiscretizer(
            n_bins=3, encode="ordinal", strategy="quantile", quantile_method="linear", subsample=15, random_state=0
        ).fit(features, sample_weight=weight)
        sk_sampled = SkKBins(
            n_bins=3, encode="ordinal", strategy="quantile", quantile_method="linear", subsample=15, random_state=0
        ).fit(features, sample_weight=weight)
        np.testing.assert_allclose(sampled.transform(query), sk_sampled.transform(query), atol=0)
        other_seed = ingenuityml.preprocessing.KBinsDiscretizer(
            n_bins=3, encode="ordinal", strategy="quantile", subsample=15, random_state=1
        ).fit(features)
        self.assertGreater(float(np.max(np.abs(sampled.transform(query) - other_seed.transform(query)))), 0.0)
        clustered = ingenuityml.preprocessing.KBinsDiscretizer(
            n_bins=3, encode="ordinal", strategy="kmeans", subsample=None
        ).fit(features)
        sk_clustered = SkKBins(n_bins=3, encode="ordinal", strategy="kmeans", subsample=None).fit(features)
        np.testing.assert_allclose(clustered.transform(query), sk_clustered.transform(query), atol=0)


if __name__ == "__main__":
    unittest.main()
