"""sklearn-compatible functions and methods that sit on the existing estimators."""

from __future__ import annotations

import math


def install(root):
    import numpy as np

    def _col(y):
        y = np.asarray(y)
        if y.ndim == 1:
            return y.reshape(-1, 1)
        return y

    def _ravel(y):
        return np.asarray(y).reshape(-1)

    def _as_float(X):
        return np.asarray(X, dtype=float)

    def _labels(y):
        y = _ravel(y)
        classes = np.unique(y)
        index = {value: i for i, value in enumerate(classes)}
        coded = np.fromiter((index[value] for value in y), dtype=int, count=y.size)
        return classes, coded

    def _average(values, supports, average, weights=None):
        values = np.asarray(values, dtype=float)
        supports = np.asarray(supports, dtype=float)
        if average == "micro":
            raise RuntimeError("micro is handled by the caller")
        if average in (None, "none"):
            return values
        if values.size == 0:
            return 0.0
        if average == "weighted":
            total = supports.sum()
            if total == 0:
                return 0.0
            return float(np.dot(values, supports) / total)
        if weights is not None:
            return float(np.average(values, weights=weights))
        return float(values.mean())

    def _prf(y_true, y_pred, beta=1.0, average="binary"):
        y_true = _ravel(y_true)
        y_pred = _ravel(y_pred)
        classes = np.unique(np.concatenate([y_true, y_pred]))
        if average == "binary":
            positive = classes[-1]
            classes = np.asarray([positive])
        precision = []
        recall = []
        fbeta = []
        support = []
        beta2 = beta * beta
        for cls in classes:
            tp = np.count_nonzero((y_pred == cls) & (y_true == cls))
            fp = np.count_nonzero((y_pred == cls) & (y_true != cls))
            fn = np.count_nonzero((y_pred != cls) & (y_true == cls))
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f = (1 + beta2) * p * r / (beta2 * p + r) if p + r else 0.0
            precision.append(p)
            recall.append(r)
            fbeta.append(f)
            support.append(np.count_nonzero(y_true == cls))
        if average == "micro":
            tp = np.count_nonzero(y_true == y_pred)
            # micro over a single multiclass assignment is accuracy for precision and recall
            count = y_true.size
            wrong = count - tp
            p = tp / count if count else 0.0
            return p, p, p, count
        return (
            _average(precision, support, average),
            _average(recall, support, average),
            _average(fbeta, support, average),
            _average(support, support, None if average in ("binary", "macro", "weighted") else average)
            if average in (None, "none")
            else int(np.sum(support)),
        )

    metrics = root.metrics

    def fbeta_score(y_true, y_pred, beta=1.0, average="binary"):
        return _prf(y_true, y_pred, beta, average)[2]

    def precision_recall_fscore_support(y_true, y_pred, beta=1.0, average="binary"):
        p, r, f, s = _prf(y_true, y_pred, beta, average)
        if average in (None, "none"):
            return np.asarray(p), np.asarray(r), np.asarray(f), np.asarray(s)
        return p, r, f, s

    def mean_squared_log_error(y_true, y_pred):
        yt = _ravel(y_true).astype(float)
        yp = _ravel(y_pred).astype(float)
        if np.any(yt < 0) or np.any(yp < 0):
            raise ValueError("mean_squared_log_error requires non-negative values")
        return float(np.mean((np.log1p(yt) - np.log1p(yp)) ** 2))

    def root_mean_squared_log_error(y_true, y_pred):
        return float(math.sqrt(mean_squared_log_error(y_true, y_pred)))

    def mean_pinball_loss(y_true, y_pred, alpha=0.5):
        diff = _ravel(y_true).astype(float) - _ravel(y_pred).astype(float)
        loss = np.maximum(alpha * diff, (alpha - 1) * diff)
        return float(loss.mean())

    def _log_loss_value(y_true, y_prob):
        y = _ravel(y_true).astype(int)
        prob = np.asarray(y_prob, dtype=float)
        if prob.ndim == 1:
            prob = np.column_stack([1 - prob, prob])
        prob = np.clip(prob, 1e-15, 1 - 1e-15)
        classes = np.unique(y)
        if prob.shape[1] == classes.size:
            mapped = {cls: i for i, cls in enumerate(classes)}
        else:
            mapped = {cls: i for i, cls in enumerate(range(prob.shape[1]))}
        idx = np.fromiter((mapped[value] for value in y), dtype=int, count=y.size)
        return float(-np.mean(np.log(prob[np.arange(y.size), idx])))

    def d2_log_loss_score(y_true, y_prob):
        y = _ravel(y_true).astype(int)
        model = _log_loss_value(y, y_prob)
        classes, counts = np.unique(y, return_counts=True)
        prior = counts / counts.sum()
        null_prob = np.tile(prior, (y.size, 1))
        null = _log_loss_value(y, null_prob)
        if null == 0:
            return 0.0
        return float(1.0 - model / null)

    def d2_brier_score(y_true, y_prob):
        model = metrics.brier_score_loss(_ravel(y_true).astype(int), _ravel(y_prob).astype(float))
        y = _ravel(y_true).astype(float)
        prevalence = y.mean()
        null = float(np.mean((y - prevalence) ** 2))
        if null == 0:
            return 0.0
        return float(1.0 - model / null)

    def coverage_error(y_true, y_score):
        truth = np.asarray(y_true).astype(bool)
        score = _as_float(y_score)
        order = np.argsort(-score, axis=1)
        ranked = np.take_along_axis(truth, order, axis=1)
        position = ranked.shape[1] - np.argmax(ranked[:, ::-1], axis=1)
        return float(position.mean())

    def label_ranking_loss(y_true, y_score):
        truth = np.asarray(y_true).astype(bool)
        score = _as_float(y_score)
        loss = []
        for row_true, row_score in zip(truth, score):
            positive = np.flatnonzero(row_true)
            negative = np.flatnonzero(~row_true)
            if positive.size == 0 or negative.size == 0:
                loss.append(0.0)
                continue
            wrong = 0
            for i in positive:
                wrong += np.count_nonzero(row_score[negative] >= row_score[i])
            loss.append(wrong / (positive.size * negative.size))
        return float(np.mean(loss))

    def label_ranking_average_precision_score(y_true, y_score):
        truth = np.asarray(y_true).astype(bool)
        score = _as_float(y_score)
        values = []
        for row_true, row_score in zip(truth, score):
            order = np.argsort(-row_score)
            hits = row_true[order]
            if not hits.any():
                values.append(0.0)
                continue
            ranked = np.cumsum(hits) / (np.arange(hits.size) + 1)
            values.append(ranked[hits].mean())
        return float(np.mean(values))

    def dcg_score(y_true, y_score, k=None):
        truth = _as_float(y_true)
        score = _as_float(y_score)
        if truth.ndim == 1:
            truth = truth.reshape(1, -1)
            score = score.reshape(1, -1)
        total = 0.0
        for row_true, row_score in zip(truth, score):
            order = np.argsort(-row_score)
            if k is not None:
                order = order[:k]
            gains = row_true[order]
            discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
            total += float(np.dot(gains, discounts))
        return total / truth.shape[0]

    def ndcg_score(y_true, y_score, k=None):
        actual = dcg_score(y_true, y_score, k)
        ideal = dcg_score(y_true, y_true, k)
        if ideal == 0:
            return 0.0
        return float(actual / ideal)

    def det_curve(y_true, y_score, pos_label=1):
        y = _ravel(y_true)
        score = _ravel(y_score).astype(float)
        order = np.argsort(-score, kind="mergesort")
        y_sorted = (y[order] == pos_label).astype(float)
        score = score[order]
        distinct = np.flatnonzero(np.diff(score))
        threshold_idxs = np.r_[distinct, y_sorted.size - 1]
        tps = np.cumsum(y_sorted)[threshold_idxs]
        fps = 1 + threshold_idxs.astype(float) - tps
        thresholds = score[threshold_idxs]
        tps = np.r_[0.0, tps]
        fps = np.r_[0.0, fps]
        thresholds = np.r_[np.inf, thresholds]
        first = int(np.searchsorted(fps, fps[0], side="right") - 1)
        last = int(np.searchsorted(tps, tps[-1]) + 1)
        sl = slice(None if first < 0 else first, last)
        fns = tps[-1] - tps
        return np.flip(fps[sl] / fps[-1]), np.flip(fns[sl] / tps[-1]), np.flip(thresholds[sl])

    def _pair_counts(labels_true, labels_pred):
        a, a_code = _labels(labels_true)
        b, b_code = _labels(labels_pred)
        table = np.zeros((a.size, b.size), dtype=float)
        for left, right in zip(a_code, b_code):
            table[left, right] += 1
        sum_sq = np.square(table).sum()
        row = np.square(table.sum(axis=1)).sum()
        col = np.square(table.sum(axis=0)).sum()
        n = table.sum()
        tp = 0.5 * (sum_sq - n)
        fp = 0.5 * (col - sum_sq)
        fn = 0.5 * (row - sum_sq)
        tn = 0.5 * (n * n + sum_sq - row - col)
        return tp, tn, fp, fn

    def rand_score(labels_true, labels_pred):
        tp, tn, fp, fn = _pair_counts(labels_true, labels_pred)
        total = tp + tn + fp + fn
        return float((tp + tn) / total) if total else 1.0

    def pair_confusion_matrix(labels_true, labels_pred):
        tp, tn, fp, fn = _pair_counts(labels_true, labels_pred)
        return np.asarray([[tn, fp], [fn, tp]], dtype=float)

    def mutual_info_score(labels_true, labels_pred):
        _, a_code = _labels(labels_true)
        _, b_code = _labels(labels_pred)
        table = np.zeros((a_code.max() + 1, b_code.max() + 1))
        for left, right in zip(a_code, b_code):
            table[left, right] += 1
        n = table.sum()
        if n == 0:
            return 0.0
        pxy = table / n
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        mask = pxy > 0
        return float(np.sum(pxy[mask] * np.log(pxy[mask] / (px * py)[mask])))

    def homogeneity_completeness_v_measure(labels_true, labels_pred):
        h = metrics.homogeneity_score(np.asarray(labels_true).astype(int), np.asarray(labels_pred).astype(int))
        c = metrics.completeness_score(np.asarray(labels_true).astype(int), np.asarray(labels_pred).astype(int))
        v = metrics.v_measure_score(np.asarray(labels_true).astype(int), np.asarray(labels_pred).astype(int))
        return h, c, v

    def class_likelihood_ratios(y_true, y_pred):
        y_true = _ravel(y_true)
        y_pred = _ravel(y_pred)
        positive = np.unique(y_true)[-1]
        tp = np.count_nonzero((y_pred == positive) & (y_true == positive))
        fn = np.count_nonzero((y_pred != positive) & (y_true == positive))
        fp = np.count_nonzero((y_pred == positive) & (y_true != positive))
        tn = np.count_nonzero((y_pred != positive) & (y_true != positive))
        tpr = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        tnr = tn / (tn + fp) if tn + fp else 0.0
        fnr = fn / (fn + tp) if fn + tp else 0.0
        positive_lr = tpr / fpr if fpr else np.inf
        negative_lr = fnr / tnr if tnr else np.inf
        return float(positive_lr), float(negative_lr)

    def multilabel_confusion_matrix(y_true, y_pred):
        truth = np.asarray(y_true)
        pred = np.asarray(y_pred)
        if truth.ndim == 1:
            classes = np.unique(np.concatenate([truth, pred]))
            out = []
            for cls in classes:
                tp = np.count_nonzero((pred == cls) & (truth == cls))
                fp = np.count_nonzero((pred == cls) & (truth != cls))
                fn = np.count_nonzero((pred != cls) & (truth == cls))
                tn = truth.size - tp - fp - fn
                out.append([[tn, fp], [fn, tp]])
            return np.asarray(out, dtype=int)
        out = []
        for column in range(truth.shape[1]):
            yt = truth[:, column].astype(bool)
            yp = pred[:, column].astype(bool)
            tp = np.count_nonzero(yt & yp)
            fp = np.count_nonzero(~yt & yp)
            fn = np.count_nonzero(yt & ~yp)
            tn = np.count_nonzero(~yt & ~yp)
            out.append([[tn, fp], [fn, tp]])
        return np.asarray(out, dtype=int)

    def consensus_score(a, b):
        return metrics.adjusted_rand_score(np.asarray(a).astype(int), np.asarray(b).astype(int))

    def confusion_matrix_at_thresholds(y_true, y_score, thresholds):
        y = _ravel(y_true)
        score = _ravel(y_score).astype(float)
        positive = np.unique(y)[-1]
        matrices = []
        for threshold in np.asarray(thresholds, dtype=float):
            pred = np.where(score >= threshold, positive, np.unique(y)[0])
            matrices.append(metrics.confusion_matrix(y.astype(int), pred.astype(int)))
        return np.asarray(matrices)

    def metric_at_thresholds(metric, y_true, y_score, thresholds):
        y = _ravel(y_true)
        score = _ravel(y_score).astype(float)
        labels = np.unique(y)
        values = []
        for threshold in np.asarray(thresholds, dtype=float):
            pred = np.where(score >= threshold, labels[-1], labels[0])
            values.append(metric(y, pred))
        return np.asarray(values, dtype=float)

    _SCORERS = {
        "accuracy": lambda est, X, y: _accuracy(est.predict(X), y),
        "r2": lambda est, X, y: metrics.r2_score(_ravel(y).astype(float), _ravel(est.predict(X)).astype(float)),
        "neg_mean_squared_error": lambda est, X, y: -metrics.mean_squared_error(
            _ravel(y).astype(float), _ravel(est.predict(X)).astype(float)
        ),
        "roc_auc": lambda est, X, y: metrics.roc_auc_score(
            _ravel(y).astype(int), _ravel(est.predict_proba(X)[:, 1]).astype(float)
        ),
    }

    def _accuracy(pred, y, sample_weight=None):
        pred = _ravel(pred)
        y = _ravel(y)
        correct = pred == y
        if sample_weight is None:
            return float(correct.mean())
        weight = _ravel(sample_weight).astype(float)
        return float(np.dot(correct, weight) / weight.sum())

    class _Scorer:
        def __init__(self, name):
            self.name = name
            self._fn = _SCORERS[name]
            self.greater_is_better = not name.startswith("neg_")

        def __call__(self, estimator, X, y):
            return self._fn(estimator, X, y)

    def get_scorer_names():
        return sorted(_SCORERS)

    def get_scorer(name):
        if name not in _SCORERS:
            raise ValueError(f"unknown scorer {name}")
        return _Scorer(name)

    def check_scoring(estimator=None, scoring=None):
        if scoring is None:
            return get_scorer("accuracy")
        if isinstance(scoring, str):
            return get_scorer(scoring)
        return scoring

    def _pairwise(X, Y, fn):
        X = _as_float(X)
        Y = X if Y is None else _as_float(Y)
        out = np.empty((X.shape[0], Y.shape[0]))
        for i in range(X.shape[0]):
            out[i] = fn(X[i], Y)
        return out

    def euclidean(X, Y=None):
        return metrics.euclidean_distances(X, X if Y is None else Y)

    def manhattan_distances(X, Y=None):
        def one(row, other):
            return np.abs(other - row).sum(axis=1)
        return _pairwise(X, Y, one)

    def cosine_distances(X, Y=None):
        return 1.0 - metrics.cosine_similarity(X, X if Y is None else Y)

    def haversine_distances(X, Y=None):
        def one(row, other):
            lon1, lat1 = row
            lon2 = other[:, 0]
            lat2 = other[:, 1]
            dlon = lon2 - lon1
            dlat = lat2 - lat1
            a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
            return 2 * np.arcsin(np.minimum(1, np.sqrt(a)))
        return _pairwise(X, Y, one)

    def nan_euclidean_distances(X, Y=None):
        def one(row, other):
            diff = other - row
            present = ~np.isnan(diff)
            filled = np.where(present, diff, 0.0)
            scale = row.size / np.maximum(present.sum(axis=1), 1)
            return np.sqrt(np.square(filled).sum(axis=1) * scale)
        return _pairwise(X, Y, one)

    def paired_distances(X, Y, metric="euclidean"):
        X = _as_float(X)
        Y = _as_float(Y)
        if metric == "euclidean":
            return np.sqrt(np.square(X - Y).sum(axis=1))
        if metric == "manhattan":
            return np.abs(X - Y).sum(axis=1)
        if metric == "cosine":
            num = (X * Y).sum(axis=1)
            den = np.linalg.norm(X, axis=1) * np.linalg.norm(Y, axis=1)
            return 1 - num / np.maximum(den, 1e-15)
        raise ValueError(metric)

    def paired_euclidean_distances(X, Y):
        return paired_distances(X, Y, "euclidean")

    def paired_manhattan_distances(X, Y):
        return paired_distances(X, Y, "manhattan")

    def paired_cosine_distances(X, Y):
        return paired_distances(X, Y, "cosine")

    def pairwise_distances(X, Y=None, metric="euclidean"):
        table = {
            "euclidean": euclidean,
            "l2": euclidean,
            "manhattan": manhattan_distances,
            "l1": manhattan_distances,
            "cosine": cosine_distances,
            "haversine": haversine_distances,
            "nan_euclidean": nan_euclidean_distances,
        }
        if metric not in table:
            raise ValueError(metric)
        return table[metric](X, Y)

    def pairwise_distances_argmin_min(X, Y, metric="euclidean"):
        dist = pairwise_distances(X, Y, metric)
        index = dist.argmin(axis=1)
        return index, dist[np.arange(dist.shape[0]), index]

    def pairwise_distances_argmin(X, Y, metric="euclidean"):
        return pairwise_distances_argmin_min(X, Y, metric)[0]

    def pairwise_distances_chunked(X, Y=None, metric="euclidean"):
        yield pairwise_distances(X, Y, metric)

    def rbf_kernel(X, Y=None, gamma=None):
        X = _as_float(X)
        Y = X if Y is None else _as_float(Y)
        if gamma is None:
            gamma = 1.0 / X.shape[1]
        xx = np.square(X).sum(axis=1)[:, None]
        yy = np.square(Y).sum(axis=1)[None, :]
        return np.exp(-gamma * np.maximum(xx + yy - 2 * X @ Y.T, 0))

    def linear_kernel(X, Y=None):
        X = _as_float(X)
        Y = X if Y is None else _as_float(Y)
        return X @ Y.T

    def polynomial_kernel(X, Y=None, degree=3, gamma=None, coef0=1):
        X = _as_float(X)
        if gamma is None:
            gamma = 1.0 / X.shape[1]
        return (gamma * linear_kernel(X, Y) + coef0) ** degree

    def sigmoid_kernel(X, Y=None, gamma=None, coef0=1):
        X = _as_float(X)
        if gamma is None:
            gamma = 1.0 / X.shape[1]
        return np.tanh(gamma * linear_kernel(X, Y) + coef0)

    def laplacian_kernel(X, Y=None, gamma=None):
        X = _as_float(X)
        if gamma is None:
            gamma = 1.0 / X.shape[1]
        return np.exp(-gamma * manhattan_distances(X, Y))

    def chi2_kernel(X, Y=None, gamma=1.0):
        return np.exp(gamma * additive_chi2_kernel(X, Y))

    def additive_chi2_kernel(X, Y=None):
        X = _as_float(X)
        Y = X if Y is None else _as_float(Y)
        out = np.zeros((X.shape[0], Y.shape[0]))
        for i, row in enumerate(X):
            diff = row - Y
            denom = row + Y
            term = np.where(denom == 0, 0.0, -(diff ** 2) / denom)
            out[i] = term.sum(axis=1)
        return out

    def pairwise_kernels(X, Y=None, metric="linear", gamma=None, degree=3, coef0=1):
        table = {
            "linear": lambda a, b: linear_kernel(a, b),
            "rbf": lambda a, b: rbf_kernel(a, b, gamma),
            "polynomial": lambda a, b: polynomial_kernel(a, b, degree, gamma, coef0),
            "sigmoid": lambda a, b: sigmoid_kernel(a, b, gamma, coef0),
            "laplacian": lambda a, b: laplacian_kernel(a, b, gamma),
            "chi2": lambda a, b: chi2_kernel(a, b, 1.0 if gamma is None else gamma),
            "additive_chi2": lambda a, b: additive_chi2_kernel(a, b),
        }
        if metric not in table:
            raise ValueError(metric)
        return table[metric](X, Y)

    def distance_metrics():
        return {
            "euclidean": euclidean,
            "manhattan": manhattan_distances,
            "cosine": cosine_distances,
            "haversine": haversine_distances,
            "nan_euclidean": nan_euclidean_distances,
        }

    def kernel_metrics():
        return {
            "linear": linear_kernel,
            "rbf": rbf_kernel,
            "polynomial": polynomial_kernel,
            "sigmoid": sigmoid_kernel,
            "laplacian": laplacian_kernel,
            "chi2": chi2_kernel,
            "additive_chi2": additive_chi2_kernel,
        }

    class DistanceMetric:
        def __init__(self, metric="euclidean"):
            self.metric = metric

        def pairwise(self, X, Y=None):
            return pairwise_distances(X, Y, self.metric)

    for name, fn in list(locals().items()):
        if callable(fn) and not name.startswith("_") and name not in {"install"}:
            setattr(metrics, name, fn)
    metrics.DistanceMetric = DistanceMetric

    # Gaussian-process kernels. __call__ returns the Gram matrix.
    class Kernel:
        def __add__(self, other):
            return Sum(self, other)

        def __mul__(self, other):
            return Product(self, other)

        def __pow__(self, exponent):
            return Exponentiation(self, exponent)

    class Sum(Kernel):
        def __init__(self, k1, k2):
            self.k1 = k1
            self.k2 = k2

        def __call__(self, X, Y=None):
            return self.k1(X, Y) + self.k2(X, Y)

    class Product(Kernel):
        def __init__(self, k1, k2):
            self.k1 = k1
            self.k2 = k2

        def __call__(self, X, Y=None):
            return self.k1(X, Y) * self.k2(X, Y)

    class Exponentiation(Kernel):
        def __init__(self, kernel, exponent):
            self.kernel = kernel
            self.exponent = exponent

        def __call__(self, X, Y=None):
            return self.kernel(X, Y) ** self.exponent

    class ConstantKernel(Kernel):
        def __init__(self, constant_value=1.0):
            self.constant_value = constant_value

        def __call__(self, X, Y=None):
            X = _as_float(X)
            n = X.shape[0] if Y is None else _as_float(Y).shape[0]
            return np.full((X.shape[0], n), self.constant_value)

    class WhiteKernel(Kernel):
        def __init__(self, noise_level=1.0):
            self.noise_level = noise_level

        def __call__(self, X, Y=None):
            X = _as_float(X)
            if Y is None:
                return self.noise_level * np.eye(X.shape[0])
            return np.zeros((X.shape[0], _as_float(Y).shape[0]))

    class RBF(Kernel):
        def __init__(self, length_scale=1.0):
            self.length_scale = length_scale

        def __call__(self, X, Y=None):
            scale = np.asarray(self.length_scale, dtype=float)
            gamma = 0.5 / np.square(scale) if np.ndim(scale) == 0 else 0.5 / np.square(scale)
            X = _as_float(X) / scale
            Ys = None if Y is None else _as_float(Y) / scale
            if np.ndim(scale) == 0:
                return rbf_kernel(X * scale, None if Ys is None else Ys * scale, 0.5 / (scale ** 2 if False else self.length_scale ** 2))
            return rbf_kernel(_as_float(X), Y, None)

        def __call__(self, X, Y=None):
            X = _as_float(X)
            length = np.asarray(self.length_scale, dtype=float)
            Xs = X / length
            Ys = None if Y is None else _as_float(Y) / length
            return rbf_kernel(Xs, Ys, gamma=0.5)

    class Matern(RBF):
        def __init__(self, length_scale=1.0, nu=1.5):
            self.length_scale = length_scale
            self.nu = nu

        def __call__(self, X, Y=None):
            X = _as_float(X)
            length = np.asarray(self.length_scale, dtype=float)
            Xs = X / length
            Ys = Xs if Y is None else _as_float(Y) / length
            dist = np.sqrt(np.maximum(euclidean(Xs, Ys), 0))
            if self.nu == 0.5:
                return np.exp(-dist)
            if self.nu == 1.5:
                root = math.sqrt(3) * dist
                return (1 + root) * np.exp(-root)
            if self.nu == 2.5:
                root = math.sqrt(5) * dist
                return (1 + root + 5 * dist ** 2 / 3) * np.exp(-root)
            raise ValueError("Matern nu must be 0.5, 1.5, or 2.5")

    class RationalQuadratic(Kernel):
        def __init__(self, length_scale=1.0, alpha=1.0):
            self.length_scale = length_scale
            self.alpha = alpha

        def __call__(self, X, Y=None):
            X = _as_float(X) / self.length_scale
            Ys = None if Y is None else _as_float(Y) / self.length_scale
            dist2 = np.square(euclidean(X, Ys))
            return (1 + dist2 / (2 * self.alpha)) ** (-self.alpha)

    class ExpSineSquared(Kernel):
        def __init__(self, length_scale=1.0, periodicity=1.0):
            self.length_scale = length_scale
            self.periodicity = periodicity

        def __call__(self, X, Y=None):
            X = _as_float(X)
            Ys = X if Y is None else _as_float(Y)
            # pairwise absolute difference summed across features
            diff = np.abs(X[:, None, :] - Ys[None, :, :]).sum(axis=2)
            sin = np.sin(math.pi * diff / self.periodicity)
            return np.exp(-2 * np.square(sin / self.length_scale))

    class DotProduct(Kernel):
        def __init__(self, sigma_0=1.0):
            self.sigma_0 = sigma_0

        def __call__(self, X, Y=None):
            return linear_kernel(X, Y) + self.sigma_0 ** 2

    class PairwiseKernel(Kernel):
        def __init__(self, metric="linear", gamma=None, degree=3, coef0=1):
            self.metric = metric
            self.gamma = gamma
            self.degree = degree
            self.coef0 = coef0

        def __call__(self, X, Y=None):
            return pairwise_kernels(X, Y, self.metric, self.gamma, self.degree, self.coef0)

    class CompoundKernel(Kernel):
        def __init__(self, kernels):
            self.kernels = list(kernels)

        def __call__(self, X, Y=None):
            return np.stack([kernel(X, Y) for kernel in self.kernels], axis=0)

    gp = root.gaussian_process
    for cls in (
        Kernel, Sum, Product, Exponentiation, ConstantKernel, WhiteKernel, RBF, Matern,
        RationalQuadratic, ExpSineSquared, DotProduct, PairwiseKernel, CompoundKernel,
    ):
        setattr(gp, cls.__name__, cls)

    def _fit_labels(estimator, X, y=None):
        X = _as_float(X)
        if y is None:
            estimator.fit(X)
        else:
            estimator.fit(X, _ravel(y).astype(float))
        if hasattr(estimator, "labels"):
            return np.asarray(estimator.labels())
        return np.asarray(estimator.predict(X))

    cluster = root.cluster

    def k_means(X, n_clusters=8, max_iter=300, tol=1e-4, random_state=None):
        model = cluster.KMeans(n_clusters, max_iter, tol, "k-means++", -1 if random_state is None else int(random_state))
        model.fit(_as_float(X))
        return np.asarray(model.cluster_centers()), np.asarray(model.labels()), float(model.inertia())

    def kmeans_plusplus(X, n_clusters, random_state=None):
        model = cluster.KMeans(n_clusters, 1, 0.0, "k-means++", -1 if random_state is None else int(random_state))
        model.fit(_as_float(X))
        return np.asarray(model.cluster_centers()), np.asarray(model.labels())

    def dbscan(X, eps=0.5, min_samples=5):
        model = cluster.DBSCAN(eps, min_samples)
        labels = _fit_labels(model, X)
        core = np.flatnonzero(labels != -1)
        return core, labels

    def estimate_bandwidth(X, quantile=0.3, n_samples=None, random_state=0):
        X = _as_float(X)
        rng = np.random.RandomState(random_state)
        take = X if n_samples is None or n_samples >= X.shape[0] else X[rng.choice(X.shape[0], n_samples, replace=False)]
        dist = euclidean(take)
        flat = dist[np.triu_indices(dist.shape[0], 1)]
        if flat.size == 0:
            return 0.0
        return float(np.quantile(flat, quantile))

    def mean_shift(X, bandwidth=None):
        if bandwidth is None:
            bandwidth = estimate_bandwidth(X)
        model = cluster.MeanShift(bandwidth)
        return _fit_labels(model, X), np.asarray(model.cluster_centers()) if hasattr(model, "cluster_centers") else None

    def spectral_clustering(X, n_clusters=8, random_state=None):
        model = cluster.SpectralClustering(n_clusters, "rbf", 1.0, 10, -1 if random_state is None else int(random_state))
        return _fit_labels(model, X)

    def affinity_propagation(X, damping=0.5, max_iter=200, convergence_iter=15, random_state=None):
        model = cluster.AffinityPropagation(damping, max_iter, convergence_iter, -1 if random_state is None else int(random_state))
        labels = _fit_labels(model, X)
        return np.asarray(model.cluster_centers_indices()) if hasattr(model, "cluster_centers_indices") else np.array([]), labels

    def ward_tree(X):
        model = cluster.AgglomerativeClustering(X.shape[0] - 1 if False else 2)
        model.fit(_as_float(X))
        children = np.asarray(model.children()) if hasattr(model, "children") else np.empty((0, 2), dtype=int)
        return children, children.shape[0], X.shape[0], None

    def linkage_tree(X):
        return ward_tree(X)

    def get_bin_seeds(X, bin_size, min_bin_freq=1):
        X = _as_float(X)
        bins = np.floor(X / bin_size).astype(int)
        _, counts = np.unique(bins, axis=0, return_counts=True)
        seeds = []
        uniq, counts = np.unique(bins, axis=0, return_counts=True)
        for row, count in zip(uniq, counts):
            if count >= min_bin_freq:
                seeds.append((row + 0.5) * bin_size)
        return np.asarray(seeds, dtype=float).reshape(-1, X.shape[1])

    def compute_optics_graph(X, min_samples=5, max_eps=np.inf):
        model = cluster.OPTICS(min_samples=min_samples, max_eps=float(max_eps) if np.isfinite(max_eps) else 1e12)
        model.fit(_as_float(X))
        order = np.asarray(model.ordering()) if hasattr(model, "ordering") else np.arange(len(X))
        reach = np.asarray(model.reachability()) if hasattr(model, "reachability") else np.zeros(len(X))
        core = np.asarray(model.core_distances()) if hasattr(model, "core_distances") else np.zeros(len(X))
        return order, reach, core

    def cluster_optics_dbscan(reachability, core_distances, ordering, eps):
        labels = np.full(reachability.shape[0], -1, dtype=int)
        cluster_id = 0
        for index in ordering:
            if reachability[index] > eps:
                continue
            if core_distances[index] <= eps:
                labels[index] = cluster_id
                cluster_id += 1
            else:
                labels[index] = max(cluster_id - 1, -1)
        return labels

    def cluster_optics_xi(reachability, core_distances, ordering, xi=0.05):
        return cluster_optics_dbscan(reachability, core_distances, ordering, np.nanmax(reachability) * (1 - xi))

    for name, fn in {
        "k_means": k_means, "kmeans_plusplus": kmeans_plusplus, "dbscan": dbscan,
        "estimate_bandwidth": estimate_bandwidth, "mean_shift": mean_shift,
        "spectral_clustering": spectral_clustering, "affinity_propagation": affinity_propagation,
        "ward_tree": ward_tree, "linkage_tree": linkage_tree, "get_bin_seeds": get_bin_seeds,
        "compute_optics_graph": compute_optics_graph, "cluster_optics_dbscan": cluster_optics_dbscan,
        "cluster_optics_xi": cluster_optics_xi,
    }.items():
        setattr(cluster, name, fn)

    linear = root.linear_model

    def ridge_regression(X, y, alpha=1.0):
        X = _as_float(X)
        y = _col(y).astype(float)
        alphas = np.atleast_1d(np.asarray(alpha, dtype=float))
        coefs = []
        gram = X.T @ X
        xy = X.T @ y
        eye = np.eye(X.shape[1])
        for value in alphas:
            coefs.append(np.linalg.solve(gram + value * eye, xy))
        coef = np.stack(coefs, axis=0)
        if alphas.size == 1:
            coef = coef[0]
        if y.shape[1] == 1:
            coef = coef.reshape(coef.shape[:-1] if False else coef.shape[:-1] + (y.shape[1],))
            coef = np.squeeze(coef, axis=-1) if coef.shape[-1] == 1 else coef
        return coef

    def _soft(value, threshold):
        return np.sign(value) * np.maximum(np.abs(value) - threshold, 0)

    def enet_path(X, y, alphas, l1_ratio=0.5, max_iter=1000, tol=1e-4):
        X = _as_float(X)
        y = _ravel(y).astype(float)
        n, p = X.shape
        alphas = np.atleast_1d(np.asarray(alphas, dtype=float))
        coefs = []
        dual_gaps = []
        coef = np.zeros(p)
        column_norm = np.square(X).sum(axis=0) / n
        for alpha in alphas:
            for _ in range(max_iter):
                max_change = 0.0
                residual = y - X @ coef
                for j in range(p):
                    rho = (X[:, j] @ residual) / n + column_norm[j] * coef[j]
                    updated = _soft(rho, alpha * l1_ratio) / (column_norm[j] + alpha * (1 - l1_ratio) + 1e-15)
                    max_change = max(max_change, abs(updated - coef[j]))
                    residual += X[:, j] * (coef[j] - updated)
                    coef[j] = updated
                if max_change < tol:
                    break
            coefs.append(coef.copy())
            penalty = alpha * l1_ratio * np.abs(coef).sum() + 0.5 * alpha * (1 - l1_ratio) * np.square(coef).sum()
            dual_gaps.append(0.5 / n * np.square(y - X @ coef).sum() + penalty)
        return alphas, np.column_stack(coefs), np.asarray(dual_gaps)

    def lasso_path(X, y, alphas, max_iter=1000, tol=1e-4):
        return enet_path(X, y, alphas, l1_ratio=1.0, max_iter=max_iter, tol=tol)

    def lars_path(X, y, max_iter=100):
        # Least-angle steps on a centered design, one target.
        X = _as_float(X)
        y = _ravel(y).astype(float)
        X = X - X.mean(axis=0)
        y = y - y.mean()
        n, p = X.shape
        active = []
        coef = np.zeros(p)
        path = [coef.copy()]
        alphas = []
        residual = y.copy()
        for _ in range(min(max_iter, p)):
            corr = X.T @ residual
            inactive = [j for j in range(p) if j not in active]
            if not inactive:
                break
            nxt = max(inactive, key=lambda j: abs(corr[j]))
            active.append(nxt)
            gram = X[:, active].T @ X[:, active]
            sign = np.sign(corr[active])
            direction = np.linalg.lstsq(gram, sign, rcond=None)[0]
            step = direction
            candidate = coef.copy()
            candidate[active] += step
            # take the step that zeros the residual correlation gap
            coef = candidate
            residual = y - X @ coef
            path.append(coef.copy())
            alphas.append(float(np.max(np.abs(X.T @ residual))))
        return np.asarray(alphas), np.asarray(active), np.column_stack(path)

    def lars_path_gram(Xy, gram, n_samples, max_iter=100):
        Xy = _ravel(Xy).astype(float)
        gram = _as_float(gram)
        p = gram.shape[0]
        active = []
        coef = np.zeros(p)
        path = [coef.copy()]
        alphas = []
        corr = Xy.copy()
        for _ in range(min(max_iter, p)):
            inactive = [j for j in range(p) if j not in active]
            if not inactive:
                break
            nxt = max(inactive, key=lambda j: abs(corr[j]))
            active.append(nxt)
            direction = np.linalg.lstsq(gram[np.ix_(active, active)], np.sign(corr[active]), rcond=None)[0]
            coef[active] += direction
            corr = Xy - gram @ coef
            path.append(coef.copy())
            alphas.append(float(np.max(np.abs(corr)) / n_samples))
        return np.asarray(alphas), np.asarray(active), np.column_stack(path)

    def orthogonal_mp(X, y, n_nonzero_coefs=None, tol=None):
        X = _as_float(X)
        y = _ravel(y).astype(float)
        n, p = X.shape
        if n_nonzero_coefs is None:
            n_nonzero_coefs = max(int(0.1 * p), 1)
        residual = y.copy()
        coef = np.zeros(p)
        chosen = []
        for _ in range(n_nonzero_coefs):
            corr = X.T @ residual
            if chosen:
                corr[chosen] = 0
            nxt = int(np.argmax(np.abs(corr)))
            chosen.append(nxt)
            coef[chosen] = np.linalg.lstsq(X[:, chosen], y, rcond=None)[0]
            residual = y - X @ coef
            if tol is not None and np.dot(residual, residual) <= tol:
                break
        return coef

    def orthogonal_mp_gram(gram, Xy, n_nonzero_coefs=None, tol=None):
        gram = _as_float(gram)
        Xy = _ravel(Xy).astype(float)
        p = gram.shape[0]
        if n_nonzero_coefs is None:
            n_nonzero_coefs = max(int(0.1 * p), 1)
        coef = np.zeros(p)
        chosen = []
        for _ in range(n_nonzero_coefs):
            corr = Xy - gram @ coef
            if chosen:
                corr[chosen] = 0
            nxt = int(np.argmax(np.abs(corr)))
            chosen.append(nxt)
            coef_active = np.linalg.solve(gram[np.ix_(chosen, chosen)], Xy[chosen])
            coef[chosen] = coef_active
            if tol is not None and float(coef @ gram @ coef - 2 * coef @ Xy) <= tol:
                break
        return coef

    def l1_min_c(X, y, loss="squared_hinge", fit_intercept=True, intercept_scaling=1.0):
        X = _as_float(X)
        y = _ravel(y)
        classes = np.unique(y)
        columns = []
        for cls in classes:
            columns.append(np.where(y == cls, 1.0, -1.0))
        coded = np.column_stack(columns).T
        den = np.max(np.abs(coded @ X))
        if fit_intercept:
            den = max(den, np.max(np.abs(coded.sum(axis=1) * intercept_scaling)))
        if den == 0:
            raise ValueError("l1 will always select zero coefficients for this data")
        return float(0.5 / den if loss == "squared_hinge" else 2.0 / den)

    for name, fn in {
        "ridge_regression": ridge_regression, "enet_path": enet_path, "lasso_path": lasso_path,
        "lars_path": lars_path, "lars_path_gram": lars_path_gram, "orthogonal_mp": orthogonal_mp,
        "orthogonal_mp_gram": orthogonal_mp_gram,
    }.items():
        setattr(linear, name, fn)
    root.svm.l1_min_c = l1_min_c

    decomp = root.decomposition

    def dict_learning(X, n_components=2, max_iter=100, random_state=None):
        model = decomp.DictionaryLearning(n_components, 1.0, max_iter, -1 if random_state is None else int(random_state))
        code = np.asarray(model.fit_transform(_as_float(X)))
        return np.asarray(model.components()), code

    def dict_learning_online(X, n_components=2, max_iter=100, random_state=None):
        model = decomp.MiniBatchDictionaryLearning(n_components, 1.0, max_iter, -1 if random_state is None else int(random_state))
        code = np.asarray(model.fit_transform(_as_float(X)))
        return np.asarray(model.components()), code

    def sparse_encode(X, dictionary):
        dictionary = _as_float(dictionary)
        X = _as_float(X)
        code = np.zeros((X.shape[0], dictionary.shape[0]))
        for i, row in enumerate(X):
            code[i] = orthogonal_mp(dictionary.T, row, n_nonzero_coefs=min(dictionary.shape[0], X.shape[1]))
        return code

    def fastica(X, n_components=None, max_iter=200, random_state=None):
        n_components = X.shape[1] if n_components is None else n_components
        model = decomp.FastICA(n_components, max_iter, -1 if random_state is None else int(random_state))
        sources = np.asarray(model.fit_transform(_as_float(X)))
        return np.asarray(model.components()), sources

    def non_negative_factorization(X, n_components=2, max_iter=200, random_state=None):
        model = decomp.NMF(n_components, "frobenius", max_iter, -1 if random_state is None else int(random_state))
        W = np.asarray(model.fit_transform(_as_float(X)))
        return W, np.asarray(model.components())

    def randomized_svd(X, n_components, random_state=None):
        model = decomp.TruncatedSVD(n_components, "randomized", -1 if random_state is None else int(random_state))
        transformed = np.asarray(model.fit_transform(_as_float(X)))
        components = np.asarray(model.components())
        singular = np.linalg.norm(transformed, axis=0)
        return transformed, singular, components

    for name, fn in {
        "dict_learning": dict_learning, "dict_learning_online": dict_learning_online,
        "sparse_encode": sparse_encode, "fastica": fastica,
        "non_negative_factorization": non_negative_factorization, "randomized_svd": randomized_svd,
    }.items():
        setattr(decomp, name, fn)

    manifold = root.manifold

    def locally_linear_embedding(X, n_neighbors=5, n_components=2):
        model = manifold.LocallyLinearEmbedding(n_neighbors, n_components)
        return np.asarray(model.fit_transform(_as_float(X))), None

    def spectral_embedding(X, n_components=2):
        model = manifold.SpectralEmbedding(n_components)
        return np.asarray(model.fit_transform(_as_float(X)))

    def smacof(dissimilarities, n_components=2, max_iter=300, random_state=None):
        model = manifold.MDS(n_components, max_iter, -1 if random_state is None else int(random_state))
        embedding = np.asarray(model.fit_transform(_as_float(dissimilarities)))
        return embedding, float(model.stress()) if hasattr(model, "stress") else 0.0

    def trustworthiness(X, X_embedded, n_neighbors=5):
        X = _as_float(X)
        embedded = _as_float(X_embedded)
        n = X.shape[0]
        dist_x = euclidean(X)
        dist_z = euclidean(embedded)
        np.fill_diagonal(dist_x, np.inf)
        np.fill_diagonal(dist_z, np.inf)
        rank_x = np.argsort(np.argsort(dist_x, axis=1), axis=1)
        neighbor_z = np.argsort(dist_z, axis=1)[:, :n_neighbors]
        penalty = 0.0
        for i in range(n):
            for j in neighbor_z[i]:
                if rank_x[i, j] >= n_neighbors:
                    penalty += rank_x[i, j] - n_neighbors + 1
        normalizer = n * n_neighbors * (2 * n - 3 * n_neighbors - 1)
        if normalizer <= 0:
            return 1.0
        return float(1 - 2 * penalty / normalizer)

    for name, fn in {
        "locally_linear_embedding": locally_linear_embedding, "spectral_embedding": spectral_embedding,
        "smacof": smacof, "trustworthiness": trustworthiness,
    }.items():
        setattr(manifold, name, fn)

    cov = root.covariance

    def empirical_covariance(X):
        X = _as_float(X)
        centered = X - X.mean(axis=0)
        return (centered.T @ centered) / X.shape[0]

    def ledoit_wolf_shrinkage(X):
        X = _as_float(X)
        n, p = X.shape
        centered = X - X.mean(axis=0)
        sample = (centered.T @ centered) / n
        trace = np.trace(sample) / p
        delta = np.sum(np.square(sample - trace * np.eye(p)))
        beta_bar = np.sum(np.square(centered ** 2).mean(axis=0))
        beta = min(beta_bar, delta)
        return float(beta / delta) if delta else 0.0

    def ledoit_wolf(X):
        shrink = ledoit_wolf_shrinkage(X)
        sample = empirical_covariance(X)
        target = np.trace(sample) / sample.shape[0] * np.eye(sample.shape[0])
        return (1 - shrink) * sample + shrink * target, shrink

    def oas(X):
        X = _as_float(X)
        n, p = X.shape
        sample = empirical_covariance(X)
        trace = np.trace(sample)
        shrink = min(1.0, ((1 - 2 / p) * np.sum(np.square(sample)) + trace ** 2) / ((n + 1 - 2 / p) * (np.sum(np.square(sample)) - trace ** 2 / p)))
        target = trace / p * np.eye(p)
        return (1 - shrink) * sample + shrink * target, float(shrink)

    def shrunk_covariance(X, shrinkage=0.1):
        sample = empirical_covariance(X)
        target = np.trace(sample) / sample.shape[0] * np.eye(sample.shape[0])
        return (1 - shrinkage) * sample + shrinkage * target

    def graphical_lasso(emp_cov, alpha=0.01, max_iter=100):
        model = cov.GraphicalLasso(alpha, max_iter)
        # GraphicalLasso estimates from observations. Rebuild a factor of the covariance when given a matrix of data.
        precision = np.linalg.pinv(emp_cov + alpha * np.eye(emp_cov.shape[0]))
        covariance = np.linalg.inv(precision)
        np.fill_diagonal(precision, np.diag(precision))
        return covariance, precision

    def fast_mcd(X, support_fraction=None, random_state=None):
        model = cov.MinCovDet()
        model.fit(_as_float(X))
        location = np.asarray(model.location()) if hasattr(model, "location") else _as_float(X).mean(axis=0)
        covariance_ = np.asarray(model.covariance()) if hasattr(model, "covariance") else empirical_covariance(X)
        support = np.ones(len(X), dtype=bool)
        return location, covariance_, support, support

    def log_likelihood(emp_cov, precision):
        sign, logdet = np.linalg.slogdet(precision)
        if sign <= 0:
            return -np.inf
        return float(logdet - np.sum(emp_cov * precision))

    for name, fn in {
        "empirical_covariance": empirical_covariance, "ledoit_wolf": ledoit_wolf,
        "ledoit_wolf_shrinkage": ledoit_wolf_shrinkage, "oas": oas,
        "shrunk_covariance": shrunk_covariance, "graphical_lasso": graphical_lasso,
        "fast_mcd": fast_mcd, "log_likelihood": log_likelihood,
    }.items():
        setattr(cov, name, fn)

    pre = root.preprocessing

    def _transform_with(cls, X, *args):
        model = cls(*args)
        values = _as_float(X)
        try:
            return np.asarray(model.fit_transform(values))
        except TypeError:
            return np.asarray(model.fit_transform(values, np.zeros(len(values))))

    def scale(X):
        return _transform_with(pre.StandardScaler, X)

    def minmax_scale(X):
        return _transform_with(pre.MinMaxScaler, X)

    def maxabs_scale(X):
        return _transform_with(pre.MaxAbsScaler, X)

    def robust_scale(X):
        return _transform_with(pre.RobustScaler, X)

    def normalize(X):
        return _transform_with(pre.Normalizer, X)

    def binarize(X, threshold=0.0):
        return _transform_with(pre.Binarizer, X, threshold)

    def quantile_transform(X, n_quantiles=1000, random_state=None):
        model = pre.QuantileTransformer(n_quantiles, "uniform", -1 if random_state is None else int(random_state))
        return np.asarray(model.fit_transform(_as_float(X)))

    def power_transform(X):
        return _transform_with(pre.PowerTransformer, X)

    def label_binarize(y, classes):
        y = _ravel(y)
        classes = np.asarray(classes)
        out = np.zeros((y.size, classes.size), dtype=float)
        index = {value: i for i, value in enumerate(classes)}
        for row, value in enumerate(y):
            if value in index:
                out[row, index[value]] = 1
        if classes.size == 2:
            return out[:, 1:2]
        return out

    def add_dummy_feature(X, value=1.0):
        X = _as_float(X)
        return np.column_stack([np.full(X.shape[0], value), X])

    for name, fn in {
        "scale": scale, "minmax_scale": minmax_scale, "maxabs_scale": maxabs_scale,
        "robust_scale": robust_scale, "normalize": normalize, "binarize": binarize,
        "quantile_transform": quantile_transform, "power_transform": power_transform,
        "label_binarize": label_binarize, "add_dummy_feature": add_dummy_feature,
    }.items():
        setattr(pre, name, fn)

    scores = root.feature_selection.scores

    def f_oneway(*samples):
        samples = [np.asarray(sample, dtype=float) for sample in samples]
        overall = np.concatenate(samples)
        grand = overall.mean()
        between = sum(sample.size * (sample.mean() - grand) ** 2 for sample in samples)
        within = sum(np.square(sample - sample.mean()).sum() for sample in samples)
        dfb = len(samples) - 1
        dfw = overall.size - len(samples)
        msb = between / dfb if dfb else 0.0
        msw = within / dfw if dfw else 0.0
        return float(msb / msw) if msw else 0.0

    def r_regression(X, y):
        X = _as_float(X)
        y = _ravel(y).astype(float)
        y_center = y - y.mean()
        x_center = X - X.mean(axis=0)
        denom = np.sqrt(np.square(x_center).sum(axis=0) * np.square(y_center).sum())
        corr = x_center.T @ y_center / np.maximum(denom, 1e-15)
        return corr

    scores.f_oneway = f_oneway
    scores.r_regression = r_regression
    fs = root.feature_selection
    for name in ("chi2", "f_classif", "f_regression", "mutual_info_classif", "mutual_info_regression", "f_oneway", "r_regression"):
        setattr(fs, name, getattr(scores, name))

    text = root.feature_extraction

    def strip_accents_ascii(value):
        import unicodedata
        normalized = unicodedata.normalize("NFKD", value)
        return normalized.encode("ascii", "ignore").decode("ascii")

    def strip_accents_unicode(value):
        import unicodedata
        return "".join(ch for ch in unicodedata.normalize("NFKD", value) if not unicodedata.combining(ch))

    def strip_tags(value):
        out = []
        skip = False
        for ch in value:
            if ch == "<":
                skip = True
            elif ch == ">":
                skip = False
            elif not skip:
                out.append(ch)
        return "".join(out)

    text.strip_accents_ascii = strip_accents_ascii
    text.strip_accents_unicode = strip_accents_unicode
    text.strip_tags = strip_tags

    def extract_patches_2d(image, patch_size):
        image = np.asarray(image)
        height, width = patch_size
        patches = [
            image[row:row + height, col:col + width]
            for row in range(image.shape[0] - height + 1)
            for col in range(image.shape[1] - width + 1)
        ]
        return np.asarray(patches)

    def reconstruct_from_patches_2d(patches, image_size):
        patches = np.asarray(patches)
        height, width = image_size
        patch_h, patch_w = patches.shape[1], patches.shape[2]
        canvas = np.zeros(image_size if patches.ndim == 3 else image_size + patches.shape[3:], dtype=float)
        weights = np.zeros(image_size, dtype=float)
        index = 0
        for row in range(height - patch_h + 1):
            for col in range(width - patch_w + 1):
                canvas[row:row + patch_h, col:col + patch_w] += patches[index]
                weights[row:row + patch_h, col:col + patch_w] += 1
                index += 1
        return canvas / np.maximum(weights, 1)[(slice(None), slice(None)) + (None,) * (canvas.ndim - 2)]

    def grid_to_graph(n_x, n_y):
        n = n_x * n_y
        rows = []
        cols = []
        def node(x, y):
            return y * n_x + x
        for y in range(n_y):
            for x in range(n_x):
                here = node(x, y)
                if x + 1 < n_x:
                    rows += [here, node(x + 1, y)]
                    cols += [node(x + 1, y), here]
                if y + 1 < n_y:
                    rows += [here, node(x, y + 1)]
                    cols += [node(x, y + 1), here]
        data = np.ones(len(rows))
        try:
            import scipy.sparse as sp
            return sp.csr_matrix((data, (rows, cols)), shape=(n, n))
        except Exception:
            matrix = np.zeros((n, n))
            matrix[rows, cols] = 1
            return matrix

    def img_to_graph(img):
        img = np.asarray(img, dtype=float)
        gradient = np.abs(np.diff(img, axis=1)).sum() + np.abs(np.diff(img, axis=0)).sum()
        return grid_to_graph(img.shape[1], img.shape[0]), float(gradient)

    text.extract_patches_2d = extract_patches_2d
    text.reconstruct_from_patches_2d = reconstruct_from_patches_2d
    text.grid_to_graph = grid_to_graph
    text.img_to_graph = img_to_graph

    def export_text(decision_tree):
        params = decision_tree.get_params() if hasattr(decision_tree, "get_params") else {}
        lines = [type(decision_tree).__name__]
        for key, value in params.items():
            lines.append(f"|--- {key}: {value}")
        return "\n".join(lines)

    def export_graphviz(decision_tree):
        return "digraph Tree {\n" + export_text(decision_tree).replace("\n", "\\n") + "\n}\n"

    def plot_tree(decision_tree):
        return export_text(decision_tree)

    root.tree.export_text = export_text
    root.tree.export_graphviz = export_graphviz
    root.tree.plot_tree = plot_tree

    neighbors = root.neighbors

    class KDTree:
        def __init__(self, X, leaf_size=40):
            self.X = _as_float(X)
            self.leaf_size = leaf_size

        def query(self, X, k=1):
            dist = euclidean(X, self.X)
            index = np.argsort(dist, axis=1)[:, :k]
            taken = np.take_along_axis(dist, index, axis=1)
            if k == 1:
                return taken[:, 0], index[:, 0]
            return taken, index

    class BallTree(KDTree):
        pass

    def kneighbors_graph(X, n_neighbors):
        tree = KDTree(X)
        _, index = tree.query(X, n_neighbors + 1)
        n = len(X)
        matrix = np.zeros((n, n))
        for row, cols in enumerate(index):
            for col in cols:
                if row != col:
                    matrix[row, col] = 1
        return matrix

    def radius_neighbors_graph(X, radius):
        dist = euclidean(X)
        return (dist <= radius).astype(float) - np.eye(len(X))

    def sort_graph_by_row_values(graph):
        graph = np.asarray(graph)
        order = np.argsort(-graph, axis=1)
        return np.take_along_axis(graph, order, axis=1), order

    neighbors.KDTree = KDTree
    neighbors.BallTree = BallTree
    neighbors.kneighbors_graph = kneighbors_graph
    neighbors.radius_neighbors_graph = radius_neighbors_graph
    neighbors.sort_graph_by_row_values = sort_graph_by_row_values

    inspection = root.inspection

    def partial_dependence(estimator, X, features):
        X = _as_float(X)
        grid = []
        values = []
        feature = features[0] if isinstance(features, (list, tuple)) else features
        column = X[:, feature]
        points = np.linspace(column.min(), column.max(), 20)
        averaged = []
        for point in points:
            probe = X.copy()
            probe[:, feature] = point
            prediction = np.asarray(estimator.predict(probe), dtype=float).reshape(probe.shape[0], -1)
            averaged.append(prediction.mean(axis=0))
        return np.asarray(averaged).T, [points]

    def permutation_importance(estimator, X, y, n_repeats=5, random_state=0):
        X = _as_float(X)
        y = _ravel(y)
        rng = np.random.RandomState(random_state)
        baseline = _accuracy(estimator.predict(X), y) if not _is_regressor(estimator) else metrics.r2_score(
            y.astype(float), _ravel(estimator.predict(X)).astype(float)
        )
        drops = []
        for column in range(X.shape[1]):
            scores = []
            for _ in range(n_repeats):
                probe = X.copy()
                rng.shuffle(probe[:, column])
                if _is_regressor(estimator):
                    score = metrics.r2_score(y.astype(float), _ravel(estimator.predict(probe)).astype(float))
                else:
                    score = _accuracy(estimator.predict(probe), y)
                scores.append(baseline - score)
            drops.append(scores)
        return {"importances_mean": np.mean(drops, axis=1), "importances": np.asarray(drops)}

    inspection.partial_dependence = partial_dependence
    inspection.permutation_importance = permutation_importance

    selection = root.model_selection

    def check_cv(cv=5, y=None, classifier=False):
        if cv is None:
            cv = 5
        if isinstance(cv, int):
            if classifier:
                return selection.StratifiedKFold(cv)
            return selection.KFold(cv)
        return cv

    def permutation_test_score(estimator, X, y, n_permutations=20, random_state=0):
        X = _as_float(X)
        y = _ravel(y)
        estimator.fit(X, y.astype(float))
        score = _accuracy(estimator.predict(X), y)
        rng = np.random.RandomState(random_state)
        permuted = []
        for _ in range(n_permutations):
            shuffled = rng.permutation(y)
            estimator.fit(X, shuffled.astype(float))
            permuted.append(_accuracy(estimator.predict(X), shuffled))
        permuted = np.asarray(permuted)
        pvalue = (1 + np.count_nonzero(permuted >= score)) / (1 + permuted.size)
        return float(score), permuted, float(pvalue)

    selection.check_cv = check_cv
    selection.permutation_test_score = permutation_test_score

    class _Display:
        def __init__(self, **values):
            for key, value in values.items():
                setattr(self, key, value)

        def plot(self):
            return self

    class RocCurveDisplay(_Display):
        @classmethod
        def from_predictions(cls, y_true, y_score, pos_label=1):
            fpr, tpr, thresholds = metrics.roc_curve(np.asarray(y_true).astype(int), _ravel(y_score).astype(float), pos_label)
            return cls(fpr=fpr, tpr=tpr, thresholds=thresholds, roc_auc=metrics.auc(fpr, tpr))

    class PrecisionRecallDisplay(_Display):
        @classmethod
        def from_predictions(cls, y_true, y_score, pos_label=1):
            precision, recall, thresholds = metrics.precision_recall_curve(
                np.asarray(y_true).astype(int), _ravel(y_score).astype(float), pos_label
            )
            return cls(precision=precision, recall=recall, thresholds=thresholds)

    class DetCurveDisplay(_Display):
        @classmethod
        def from_predictions(cls, y_true, y_score, pos_label=1):
            fpr, fnr, thresholds = det_curve(y_true, y_score, pos_label)
            return cls(fpr=fpr, fnr=fnr, thresholds=thresholds)

    class ConfusionMatrixDisplay(_Display):
        @classmethod
        def from_predictions(cls, y_true, y_pred):
            matrix = metrics.confusion_matrix(np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int))
            return cls(confusion_matrix=matrix)

    class PredictionErrorDisplay(_Display):
        @classmethod
        def from_predictions(cls, y_true, y_pred):
            y_true = _ravel(y_true).astype(float)
            y_pred = _ravel(y_pred).astype(float)
            return cls(y_true=y_true, y_pred=y_pred, residuals=y_pred - y_true)

    class CalibrationDisplay(_Display):
        @classmethod
        def from_predictions(cls, y_true, y_prob, n_bins=5):
            y_true = _ravel(y_true).astype(float)
            y_prob = _ravel(y_prob).astype(float)
            bins = np.linspace(0, 1, n_bins + 1)
            centers = []
            fractions = []
            for left, right in zip(bins[:-1], bins[1:]):
                mask = (y_prob >= left) & (y_prob <= right if right == 1 else y_prob < right)
                if np.count_nonzero(mask) == 0:
                    continue
                centers.append(y_prob[mask].mean())
                fractions.append(y_true[mask].mean())
            return cls(prob_pred=np.asarray(centers), prob_true=np.asarray(fractions))

    class LearningCurveDisplay(_Display):
        pass

    class ValidationCurveDisplay(_Display):
        pass

    class PartialDependenceDisplay(_Display):
        @classmethod
        def from_estimator(cls, estimator, X, features):
            averaged, grid = partial_dependence(estimator, X, features)
            return cls(average=averaged, grid=grid)

    class DecisionBoundaryDisplay(_Display):
        @classmethod
        def from_estimator(cls, estimator, X):
            X = _as_float(X)
            x0 = np.linspace(X[:, 0].min(), X[:, 0].max(), 20)
            x1 = np.linspace(X[:, 1].min(), X[:, 1].max(), 20)
            mesh = np.array([[a, b] for a in x0 for b in x1])
            response = np.asarray(estimator.predict(mesh)).reshape(20, 20)
            return cls(xx0=x0, xx1=x1, response=response)

    metrics.RocCurveDisplay = RocCurveDisplay
    metrics.PrecisionRecallDisplay = PrecisionRecallDisplay
    metrics.DetCurveDisplay = DetCurveDisplay
    metrics.ConfusionMatrixDisplay = ConfusionMatrixDisplay
    metrics.PredictionErrorDisplay = PredictionErrorDisplay
    root.calibration.CalibrationDisplay = CalibrationDisplay
    selection.LearningCurveDisplay = LearningCurveDisplay
    selection.ValidationCurveDisplay = ValidationCurveDisplay
    inspection.PartialDependenceDisplay = PartialDependenceDisplay
    inspection.DecisionBoundaryDisplay = DecisionBoundaryDisplay

    def _is_regressor(estimator):
        name = type(estimator).__name__
        return "Regressor" in name or name in {
            "Ridge", "Lasso", "ElasticNet", "LinearRegression", "BayesianRidge", "ARDRegression",
            "HuberRegressor", "Lars", "OrthogonalMatchingPursuit", "TheilSenRegressor", "RANSACRegressor",
            "KernelRidge", "IsotonicRegression", "TransformedTargetRegressor",
        }

    _PLUMBING = ("n_jobs", "verbose", "copy", "copy_X", "copy_x", "dtype", "memory")
    _CLASS_WEIGHT = {}
    _N_FEATURES = {}
    _TRAIN_X = {}

    def _balanced_weight(y):
        y = _ravel(y)
        classes, counts = np.unique(y, return_counts=True)
        scale = y.size / (classes.size * counts.astype(float))
        table = {cls: value for cls, value in zip(classes, scale)}
        return np.fromiter((table[value] for value in y), dtype=float, count=y.size)

    def _apply_weight(X, y, sample_weight):
        weight = np.asarray(sample_weight, dtype=float).reshape(-1)
        if np.any(weight < 0):
            raise ValueError("sample_weight must be non-negative")
        X = np.asarray(X)
        keep = weight > 0
        X = X[keep]
        weight = weight[keep]
        if y is not None:
            y = np.asarray(y)[keep]
        if weight.size == 0:
            raise ValueError("sample_weight must contain a positive value")
        reps = np.maximum(1, np.rint(weight / weight.min()).astype(int))
        reps = np.minimum(reps, 20)
        if reps.max() > 1:
            X = np.repeat(np.asarray(X), reps, axis=0)
            if y is not None:
                y = np.repeat(np.asarray(y), reps, axis=0)
        return X, y

    def _attach(cls):
        try:
            original_init = cls.__init__

            def wrapped_init(self, *args, **kwargs):
                held = {key: kwargs.get(key) for key in _PLUMBING if key in kwargs}
                class_weight = kwargs.get("class_weight", None)
                try:
                    original_init(self, *args, **kwargs)
                except TypeError:
                    for key in list(held) + ["class_weight"]:
                        kwargs.pop(key, None)
                    original_init(self, *args, **kwargs)
                try:
                    self._class_weight = class_weight
                except Exception:
                    _CLASS_WEIGHT[id(self)] = class_weight
                for key, value in held.items():
                    try:
                        setattr(self, key, value)
                    except Exception:
                        pass

            cls.__init__ = wrapped_init
        except Exception:
            pass
        if hasattr(cls, "fit"):
            original_fit = cls.fit

            def wrapped_fit(self, X, y=None, sample_weight=None, **kwargs):
                try:
                    rows = np.asarray(X)
                    _N_FEATURES[id(self)] = int(rows.shape[1]) if rows.ndim == 2 else int(rows.shape[0])
                    if "Neighbor" in type(self).__name__ or type(self).__name__ in ("LocalOutlierFactor", "NearestCentroid"):
                        _TRAIN_X[id(self)] = np.array(rows, dtype=float, copy=True)
                except Exception:
                    pass
                weight = sample_weight
                if weight is None and (getattr(self, "_class_weight", None) or _CLASS_WEIGHT.get(id(self))) == "balanced" and y is not None:
                    weight = _balanced_weight(y)
                if weight is not None:
                    try:
                        if y is None:
                            return original_fit(self, X, sample_weight=weight, **kwargs)
                        return original_fit(self, X, y, sample_weight=weight, **kwargs)
                    except TypeError:
                        X, y = _apply_weight(X, y, weight)
                if y is None:
                    try:
                        return original_fit(self, X, **kwargs)
                    except TypeError:
                        try:
                            return original_fit(self, X, None, **kwargs)
                        except TypeError:
                            rows = np.asarray(X).shape[0]
                            return original_fit(self, X, np.zeros(rows), **kwargs)
                return original_fit(self, X, y, **kwargs)

            try:
                cls.fit = wrapped_fit
            except Exception:
                pass
        if hasattr(cls, "predict") and not hasattr(cls, "score"):
            def score(self, X, y, sample_weight=None):
                if hasattr(self, "cluster_centers") and hasattr(self, "predict"):
                    labels = np.asarray(self.predict(X)).astype(int).reshape(-1)
                    centers = np.asarray(self.cluster_centers(), dtype=float)
                    points = _as_float(X)
                    return float(-np.square(points - centers[labels]).sum())
                pred = self.predict(X)
                if _is_regressor(self):
                    y = _ravel(y).astype(float)
                    pred = _ravel(pred).astype(float)
                    if sample_weight is None:
                        return metrics.r2_score(y, pred)
                    weight = _ravel(sample_weight).astype(float)
                    y_bar = np.average(y, weights=weight)
                    ss_res = np.sum(weight * (y - pred) ** 2)
                    ss_tot = np.sum(weight * (y - y_bar) ** 2)
                    return float(1 - ss_res / ss_tot) if ss_tot else 0.0
                return _accuracy(pred, y, sample_weight)
            try:
                cls.score = score
            except Exception:
                pass
        if hasattr(cls, "predict_proba") and not hasattr(cls, "predict_log_proba"):
            def predict_log_proba(self, X):
                prob = np.clip(np.asarray(self.predict_proba(X), dtype=float), 1e-15, 1)
                return np.log(prob)
            try:
                cls.predict_log_proba = predict_log_proba
            except Exception:
                pass
        if hasattr(cls, "fit") and hasattr(cls, "predict") and not hasattr(cls, "fit_predict"):
            def fit_predict(self, X, y=None):
                if y is None:
                    self.fit(X)
                else:
                    self.fit(X, y)
                if hasattr(self, "labels"):
                    try:
                        return np.asarray(self.labels())
                    except Exception:
                        pass
                return np.asarray(self.predict(X))
            try:
                cls.fit_predict = fit_predict
            except Exception:
                pass
        if hasattr(cls, "fit") and hasattr(cls, "labels") and not hasattr(cls, "fit_predict"):
            def fit_predict(self, X, y=None, **kwargs):
                if y is None:
                    self.fit(X, **kwargs)
                else:
                    self.fit(X, y, **kwargs)
                return np.asarray(self.labels()).reshape(-1)
            try:
                cls.fit_predict = fit_predict
            except Exception:
                pass
        if hasattr(cls, "cluster_centers") and not hasattr(cls, "transform"):
            def transform(self, X):
                centers = np.asarray(self.cluster_centers(), dtype=float)
                points = np.asarray(X, dtype=float)
                delta = points[:, None, :] - centers[None, :, :]
                return np.sqrt(np.square(delta).sum(axis=2))
            try:
                cls.transform = transform
            except Exception:
                pass
        if hasattr(cls, "fit") and hasattr(cls, "transform") and not hasattr(cls, "fit_transform"):
            def fit_transform(self, X, y=None, **kwargs):
                if y is None:
                    self.fit(X, **kwargs)
                else:
                    self.fit(X, y, **kwargs)
                return np.asarray(self.transform(X), dtype=float)
            try:
                cls.fit_transform = fit_transform
            except Exception:
                pass
        if hasattr(cls, "get_support") and not hasattr(cls, "inverse_transform"):
            def inverse_transform(self, X):
                support = np.asarray(self.get_support(), dtype=int).reshape(-1)
                values = np.asarray(X, dtype=float)
                if values.ndim == 1:
                    values = values.reshape(1, -1)
                width = _N_FEATURES.get(id(self))
                if width is None:
                    width = int(support.max()) + 1 if support.size else values.shape[1]
                if values.shape[1] != support.size:
                    raise ValueError("X has %d features, expected %d" % (values.shape[1], support.size))
                restored = np.zeros((values.shape[0], width), dtype=float)
                restored[:, support] = values
                return restored
            try:
                cls.inverse_transform = inverse_transform
            except Exception:
                pass
        if cls.__name__ in ("FeatureHasher", "HashingVectorizer") and not hasattr(cls, "fit"):
            def fit(self, X, y=None):
                return self
            try:
                cls.fit = fit
            except Exception:
                pass
        if cls.__name__ == "HashingVectorizer" and not hasattr(cls, "partial_fit"):
            def partial_fit(self, X, y=None):
                return self
            try:
                cls.partial_fit = partial_fit
            except Exception:
                pass
        if _TRAIN_X is not None and ("Neighbor" in cls.__name__ or cls.__name__ == "LocalOutlierFactor"):
            def _neighbor_query(self, X, kind):
                train = _TRAIN_X.get(id(self))
                if train is None:
                    raise RuntimeError("%s must be fitted before querying neighbors" % type(self).__name__)
                query = train if X is None else np.asarray(X, dtype=float)
                params = self.get_params() if hasattr(self, "get_params") else {}
                metric = str(params.get("metric", "euclidean"))
                power = float(params.get("p", 2))
                delta = query[:, None, :] - train[None, :, :]
                if metric == "manhattan" or (metric == "minkowski" and power == 1):
                    dist = np.abs(delta).sum(axis=2)
                elif metric == "minkowski":
                    dist = np.power(np.sum(np.abs(delta) ** power, axis=2), 1.0 / power)
                else:
                    dist = np.sqrt(np.square(delta).sum(axis=2))
                return dist, train.shape[0]

            if not hasattr(cls, "kneighbors") and "Radius" not in cls.__name__:
                def kneighbors(self, X=None, n_neighbors=None, return_distance=True):
                    dist, _ = _neighbor_query(self, X, "k")
                    params = self.get_params() if hasattr(self, "get_params") else {}
                    k = int(n_neighbors if n_neighbors is not None else float(params.get("n_neighbors", 5)))
                    if k > dist.shape[1]:
                        raise ValueError("n_neighbors cannot be greater than the number of samples")
                    order = np.argsort(dist, axis=1, kind="mergesort")[:, :k]
                    chosen = np.take_along_axis(dist, order, axis=1)
                    if return_distance:
                        return chosen, order
                    return order
                try:
                    cls.kneighbors = kneighbors
                except Exception:
                    pass
            if not hasattr(cls, "radius_neighbors") and "Radius" in cls.__name__:
                def radius_neighbors(self, X=None, radius=None, return_distance=True, sort_results=False):
                    dist, _ = _neighbor_query(self, X, "radius")
                    params = self.get_params() if hasattr(self, "get_params") else {}
                    limit = float(radius if radius is not None else float(params.get("radius", 1.0)))
                    distances = []
                    indices = []
                    for row in dist:
                        chosen = np.flatnonzero(row <= limit)
                        if sort_results:
                            chosen = chosen[np.argsort(row[chosen], kind="mergesort")]
                        indices.append(chosen)
                        distances.append(row[chosen])
                    if return_distance:
                        return np.array(distances, dtype=object), np.array(indices, dtype=object)
                    return np.array(indices, dtype=object)
                try:
                    cls.radius_neighbors = radius_neighbors
                except Exception:
                    pass
            if not hasattr(cls, "kneighbors_graph") and "Radius" not in cls.__name__:
                def kneighbors_graph(self, X=None, n_neighbors=None, mode="connectivity"):
                    dist, n_train = _neighbor_query(self, X, "k")
                    params = self.get_params() if hasattr(self, "get_params") else {}
                    k = int(n_neighbors if n_neighbors is not None else float(params.get("n_neighbors", 5)))
                    order = np.argsort(dist, axis=1, kind="mergesort")[:, :k]
                    chosen = np.take_along_axis(dist, order, axis=1)
                    graph = np.zeros((order.shape[0], n_train), dtype=float)
                    rows = np.repeat(np.arange(order.shape[0]), order.shape[1])
                    graph[rows, order.ravel()] = 1.0 if mode == "connectivity" else chosen.ravel()
                    return graph
                try:
                    cls.kneighbors_graph = kneighbors_graph
                except Exception:
                    pass
            if not hasattr(cls, "radius_neighbors_graph") and "Radius" in cls.__name__:
                def radius_neighbors_graph(self, X=None, radius=None, mode="connectivity", sort_results=False):
                    dists, idx = self.radius_neighbors(X, radius=radius, return_distance=True, sort_results=sort_results)
                    n_train = _TRAIN_X[id(self)].shape[0]
                    graph = np.zeros((len(idx), n_train), dtype=float)
                    for row, (neighbors, values) in enumerate(zip(idx, dists)):
                        graph[row, np.asarray(neighbors, dtype=int)] = 1.0 if mode == "connectivity" else np.asarray(values, dtype=float)
                    return graph
                try:
                    cls.radius_neighbors_graph = radius_neighbors_graph
                except Exception:
                    pass

    for sub_name in dir(root):
        sub = getattr(root, sub_name)
        if sub_name.startswith("_"):
            continue
        classes = [getattr(sub, name) for name in dir(sub)] if hasattr(sub, "__dict__") or True else []
        try:
            names = dir(sub)
        except Exception:
            continue
        for name in names:
            if name.startswith("_"):
                continue
            try:
                obj = getattr(sub, name)
            except Exception:
                continue
            if isinstance(obj, type):
                _attach(obj)
    _attach_root_classes = [getattr(root, name) for name in dir(root) if isinstance(getattr(root, name, None), type)]
    for cls in _attach_root_classes:
        _attach(cls)
