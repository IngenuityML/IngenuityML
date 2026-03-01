#include "ingenuityml/discriminant_analysis.hpp"
#include "ingenuityml/covariance.hpp"
#include "ingenuityml/lapack_detail.hpp"

#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace ingenuityml {
namespace discriminant_analysis {

namespace {

struct Labels {
    VectorXi classes;
    std::vector<int> index;
};

Labels encode_labels(const VectorXd& y) {
    std::set<int> unique;
    for (int row = 0; row < y.size(); ++row) {
        unique.insert(static_cast<int>(y(row)));
    }
    Labels labels;
    labels.classes.resize(static_cast<int>(unique.size()));
    int position = 0;
    for (int label : unique) {
        labels.classes(position++) = label;
    }
    labels.index.assign(static_cast<size_t>(y.size()), -1);
    for (int row = 0; row < y.size(); ++row) {
        const int label = static_cast<int>(y(row));
        for (int index = 0; index < labels.classes.size(); ++index) {
            if (labels.classes(index) == label) {
                labels.index[static_cast<size_t>(row)] = index;
                break;
            }
        }
    }
    return labels;
}

MatrixXd class_means(const MatrixXd& X, const std::vector<int>& index, int n_classes) {
    MatrixXd means = MatrixXd::Zero(n_classes, X.cols());
    VectorXd counts = VectorXd::Zero(n_classes);
    for (int row = 0; row < X.rows(); ++row) {
        const int label = index[static_cast<size_t>(row)];
        means.row(label) += X.row(row);
        counts(label) += 1.0;
    }
    for (int label = 0; label < n_classes; ++label) {
        means.row(label) /= counts(label);
    }
    return means;
}

MatrixXd rows_of_class(const MatrixXd& X, const std::vector<int>& index, int label) {
    int count = 0;
    for (int value : index) {
        if (value == label) {
            ++count;
        }
    }
    MatrixXd group(count, X.cols());
    int row_out = 0;
    for (int row = 0; row < X.rows(); ++row) {
        if (index[static_cast<size_t>(row)] == label) {
            group.row(row_out++) = X.row(row);
        }
    }
    return group;
}

VectorXd column_mean(const MatrixXd& X) {
    VectorXd mean(X.cols());
    for (int column = 0; column < X.cols(); ++column) {
        mean(column) = X.col(column).mean();
    }
    return mean;
}

MatrixXd center_rows(const MatrixXd& X, const VectorXd& mean) {
    MatrixXd centered(X.rows(), X.cols());
    for (int column = 0; column < X.cols(); ++column) {
        centered.col(column) = X.col(column).array() - mean(column);
    }
    return centered;
}

MatrixXd empirical_covariance(const MatrixXd& X) {
    const VectorXd mean = column_mean(X);
    const MatrixXd centered = center_rows(X, mean);
    return (centered.transpose() * centered) / static_cast<double>(X.rows());
}

MatrixXd shrink_diagonal(const MatrixXd& covariance, double shrinkage) {
    const double mu = covariance.trace() / static_cast<double>(covariance.rows());
    MatrixXd shrunk = (1.0 - shrinkage) * covariance;
    shrunk.diagonal().array() += shrinkage * mu;
    return shrunk;
}

MatrixXd ledoit_wolf_rescaled(const MatrixXd& X) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const VectorXd mean = column_mean(X);
    VectorXd scale(n_features);
    MatrixXd standardized(n_samples, n_features);
    for (int column = 0; column < n_features; ++column) {
        double sum_squares = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            const double delta = X(row, column) - mean(column);
            sum_squares += delta * delta;
        }
        const double deviation = std::sqrt(sum_squares / static_cast<double>(n_samples));
        scale(column) = deviation == 0.0 ? 1.0 : deviation;
        for (int row = 0; row < n_samples; ++row) {
            standardized(row, column) = (X(row, column) - mean(column)) / scale(column);
        }
    }
    covariance::LedoitWolf estimator(false, false, 1000);
    estimator.fit(standardized, VectorXd::Zero(n_samples));
    MatrixXd shrunk = estimator.covariance();
    for (int row = 0; row < n_features; ++row) {
        for (int column = 0; column < n_features; ++column) {
            shrunk(row, column) *= scale(row) * scale(column);
        }
    }
    return shrunk;
}

MatrixXd estimate_covariance(const MatrixXd& X, int shrinkage_mode, double shrinkage, const CovarianceCallback& estimator) {
    if (estimator) {
        if (shrinkage_mode == 1 || (shrinkage_mode == 2 && shrinkage != 0.0)) {
            throw std::invalid_argument("covariance_estimator and shrinkage parameters are not None. Only one of the two can be set.");
        }
        return estimator(X);
    }
    if (shrinkage_mode == 1) {
        return ledoit_wolf_rescaled(X);
    }
    if (shrinkage_mode == 2) {
        return shrink_diagonal(empirical_covariance(X), shrinkage);
    }
    return empirical_covariance(X);
}

MatrixXd class_covariance(const MatrixXd& X, const std::vector<int>& index, const VectorXd& priors, int shrinkage_mode,
                          double shrinkage, const CovarianceCallback& estimator) {
    MatrixXd covariance = MatrixXd::Zero(X.cols(), X.cols());
    for (int label = 0; label < priors.size(); ++label) {
        covariance += priors(label) * estimate_covariance(rows_of_class(X, index, label), shrinkage_mode, shrinkage, estimator);
    }
    return covariance;
}

lapack_detail::LapackSvd symmetric_eigen(MatrixXd gram) {
    const int size = static_cast<int>(gram.rows());
    lapack_detail::LapackSvd result;
    result.singular = VectorXd::Zero(size);
    result.left = MatrixXd::Zero(size, size);
#ifdef __APPLE__
    std::vector<double> matrix(static_cast<size_t>(size * size));
    for (int row = 0; row < size; ++row) {
        for (int column = 0; column < size; ++column) {
            matrix[static_cast<size_t>(column * size + row)] = gram(row, column);
        }
    }
    std::vector<double> values(static_cast<size_t>(size));
    char job = 'V';
    char uplo = 'U';
    __LAPACK_int n = size;
    __LAPACK_int lda = std::max(size, 1);
    __LAPACK_int info = 0;
    __LAPACK_int lwork = -1;
    __LAPACK_int liwork = -1;
    double work_query = 0.0;
    __LAPACK_int iwork_query = 0;
    dsyevd_(&job, &uplo, &n, matrix.data(), &lda, values.data(), &work_query, &lwork, &iwork_query, &liwork, &info);
    lwork = static_cast<__LAPACK_int>(work_query);
    liwork = iwork_query;
    std::vector<double> work(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})));
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(std::max(liwork, __LAPACK_int{1})));
    dsyevd_(&job, &uplo, &n, matrix.data(), &lda, values.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) {
        throw std::runtime_error("eigen decomposition failed");
    }
    for (int index = 0; index < size; ++index) {
        result.singular(index) = values[static_cast<size_t>(index)];
        for (int row = 0; row < size; ++row) {
            result.left(row, index) = matrix[static_cast<size_t>(index * size + row)];
        }
    }
#else
    Eigen::SelfAdjointEigenSolver<MatrixXd> solver(gram);
    result.singular = solver.eigenvalues();
    result.left = solver.eigenvectors();
#endif
    return result;
}

lapack_detail::LapackSvd generalized_eigen(MatrixXd left, MatrixXd right) {
    const int size = static_cast<int>(left.rows());
    lapack_detail::LapackSvd result;
    result.singular = VectorXd::Zero(size);
    result.left = MatrixXd::Zero(size, size);
#ifdef __APPLE__
    std::vector<double> matrix_a(static_cast<size_t>(size * size));
    std::vector<double> matrix_b(static_cast<size_t>(size * size));
    for (int row = 0; row < size; ++row) {
        for (int column = 0; column < size; ++column) {
            matrix_a[static_cast<size_t>(column * size + row)] = left(row, column);
            matrix_b[static_cast<size_t>(column * size + row)] = right(row, column);
        }
    }
    std::vector<double> values(static_cast<size_t>(size));
    __LAPACK_int itype = 1;
    char job = 'V';
    char uplo = 'U';
    __LAPACK_int n = size;
    __LAPACK_int lda = std::max(size, 1);
    __LAPACK_int ldb = lda;
    __LAPACK_int info = 0;
    __LAPACK_int lwork = -1;
    __LAPACK_int liwork = -1;
    double work_query = 0.0;
    __LAPACK_int iwork_query = 0;
    dsygvd_(&itype, &job, &uplo, &n, matrix_a.data(), &lda, matrix_b.data(), &ldb, values.data(), &work_query, &lwork,
            &iwork_query, &liwork, &info);
    lwork = static_cast<__LAPACK_int>(work_query);
    liwork = iwork_query;
    std::vector<double> work(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})));
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(std::max(liwork, __LAPACK_int{1})));
    dsygvd_(&itype, &job, &uplo, &n, matrix_a.data(), &lda, matrix_b.data(), &ldb, values.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info);
    if (info != 0) {
        throw std::runtime_error("generalized eigen decomposition failed");
    }
    for (int index = 0; index < size; ++index) {
        result.singular(index) = values[static_cast<size_t>(index)];
        for (int row = 0; row < size; ++row) {
            result.left(row, index) = matrix_a[static_cast<size_t>(index * size + row)];
        }
    }
#else
    Eigen::GeneralizedSelfAdjointEigenSolver<MatrixXd> solver(left, right);
    result.singular = solver.eigenvalues();
    result.left = solver.eigenvectors();
#endif
    return result;
}

void sort_descending(VectorXd& values, MatrixXd& vectors) {
    std::vector<int> order(static_cast<size_t>(values.size()));
    for (int index = 0; index < values.size(); ++index) {
        order[static_cast<size_t>(index)] = index;
    }
    std::sort(order.begin(), order.end(), [&](int left, int right) { return values(left) > values(right); });
    VectorXd sorted_values(values.size());
    MatrixXd sorted_vectors(vectors.rows(), vectors.cols());
    for (int index = 0; index < values.size(); ++index) {
        sorted_values(index) = values(order[static_cast<size_t>(index)]);
        sorted_vectors.col(index) = vectors.col(order[static_cast<size_t>(index)]);
    }
    values = sorted_values;
    vectors = sorted_vectors;
}

VectorXd resolve_priors(const VectorXd& y_counts, int n_samples, const VectorXd& supplied, bool has_priors) {
    VectorXd priors = has_priors ? supplied : y_counts / static_cast<double>(n_samples);
    if (priors.size() != y_counts.size()) {
        throw std::invalid_argument("priors must have one value per class");
    }
    if ((priors.array() < 0.0).any()) {
        throw std::invalid_argument("priors must be non-negative");
    }
    const double total = priors.sum();
    if (std::abs(total - 1.0) > 1e-5) {
        priors /= total;
    }
    return priors;
}

MatrixXd log_softmax(const MatrixXd& scores) {
    MatrixXd log_probability(scores.rows(), scores.cols());
    for (int row = 0; row < scores.rows(); ++row) {
        const double maximum = scores.row(row).maxCoeff();
        double sum = 0.0;
        for (int column = 0; column < scores.cols(); ++column) {
            sum += std::exp(scores(row, column) - maximum);
        }
        const double normalizer = maximum + std::log(sum);
        for (int column = 0; column < scores.cols(); ++column) {
            log_probability(row, column) = scores(row, column) - normalizer;
        }
    }
    return log_probability;
}

VectorXi predict_from_scores(const MatrixXd& scores, const VectorXi& classes) {
    VectorXi predictions(scores.rows());
    for (int row = 0; row < scores.rows(); ++row) {
        int best = 0;
        for (int column = 1; column < scores.cols(); ++column) {
            if (scores(row, column) > scores(row, best)) {
                best = column;
            }
        }
        predictions(row) = classes(best);
    }
    return predictions;
}

void require_solver(const std::string& solver, const std::vector<std::string>& allowed) {
    if (std::find(allowed.begin(), allowed.end(), solver) == allowed.end()) {
        throw std::invalid_argument("solver must be one of the supported values");
    }
}

}

QuadraticDiscriminantAnalysis::QuadraticDiscriminantAnalysis(const std::string& solver, int shrinkage_mode, double shrinkage,
                                                             const VectorXd& priors, bool has_priors, double reg_param,
                                                             bool store_covariance, double tol)
    : solver_(solver), shrinkage_mode_(shrinkage_mode), shrinkage_(shrinkage), priors_init_(priors), has_priors_(has_priors),
      reg_param_(reg_param), store_covariance_(store_covariance), tol_(tol), fitted_(false) {}

void QuadraticDiscriminantAnalysis::set_covariance_estimator(CovarianceCallback callback) {
    covariance_estimator_ = std::move(callback);
}

Estimator& QuadraticDiscriminantAnalysis::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    require_solver(solver_, {"svd", "eigen"});
    if (reg_param_ < 0.0 || reg_param_ > 1.0) {
        throw std::invalid_argument("reg_param must be between 0 and 1");
    }
    if (tol_ < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }
    if (shrinkage_mode_ == 2 && (shrinkage_ < 0.0 || shrinkage_ > 1.0)) {
        throw std::invalid_argument("shrinkage must be between 0 and 1");
    }
    const Labels labels = encode_labels(y);
    classes_ = labels.classes;
    const int n_classes = static_cast<int>(classes_.size());
    const int n_features = static_cast<int>(X.cols());
    if (n_classes < 2) {
        throw std::invalid_argument("The number of classes has to be greater than one.");
    }
    VectorXd counts = VectorXd::Zero(n_classes);
    for (int index : labels.index) {
        counts(index) += 1.0;
    }
    priors_ = resolve_priors(counts, static_cast<int>(X.rows()), priors_init_, has_priors_);
    if (solver_ == "svd") {
        if (shrinkage_mode_ != 0) {
            throw std::runtime_error("shrinkage not supported with 'svd' solver.");
        }
        if (covariance_estimator_) {
            throw std::invalid_argument("covariance_estimator is not supported with solver='svd'. Try solver='eigen' instead.");
        }
    }
    means_.resize(n_classes, n_features);
    scalings_.clear();
    rotations_.clear();
    covariances_.clear();
    for (int label = 0; label < n_classes; ++label) {
        const MatrixXd group = rows_of_class(X, labels.index, label);
        if (group.rows() == 1) {
            throw std::invalid_argument("y has only 1 sample in a class, covariance is ill defined.");
        }
        means_.row(label) = column_mean(group).transpose();
        VectorXd scaling;
        MatrixXd rotation;
        MatrixXd covariance;
        bool have_covariance = false;
        if (solver_ == "svd") {
            const MatrixXd centered = center_rows(group, column_mean(group));
            const lapack_detail::LapackSvd svd = lapack_detail::lapack_svd(centered);
            scaling = svd.singular.array().square() / static_cast<double>(group.rows());
            scaling = ((1.0 - reg_param_) * scaling.array() + reg_param_).matrix();
            rotation = svd.vt.transpose();
            if (store_covariance_) {
                MatrixXd scaled = rotation;
                for (int column = 0; column < scaling.size(); ++column) {
                    scaled.col(column) *= scaling(column);
                }
                covariance = scaled * svd.vt;
                have_covariance = true;
            }
        } else {
            covariance = estimate_covariance(group, shrinkage_mode_, shrinkage_, covariance_estimator_);
            lapack_detail::LapackSvd eigen = symmetric_eigen(covariance);
            sort_descending(eigen.singular, eigen.left);
            scaling = eigen.singular;
            rotation = eigen.left;
            have_covariance = true;
        }
        int rank = 0;
        for (int index = 0; index < scaling.size(); ++index) {
            if (scaling(index) > tol_) {
                ++rank;
            }
        }
        if (rank < n_features) {
            if (solver_ == "svd" && group.rows() <= n_features) {
                throw std::runtime_error("The covariance matrix of a class is not full rank for solver='svd'.");
            }
            throw std::runtime_error("The covariance matrix of a class is not full rank.");
        }
        scalings_.push_back(scaling);
        rotations_.push_back(rotation);
        if (have_covariance) {
            covariances_.push_back(covariance);
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd QuadraticDiscriminantAnalysis::log_posterior(const MatrixXd& X) const {
    MatrixXd scores(X.rows(), classes_.size());
    for (int label = 0; label < classes_.size(); ++label) {
        MatrixXd factor = rotations_[static_cast<size_t>(label)];
        const VectorXd& scaling = scalings_[static_cast<size_t>(label)];
        double log_scale = 0.0;
        for (int column = 0; column < scaling.size(); ++column) {
            factor.col(column) /= std::sqrt(scaling(column));
            log_scale += std::log(scaling(column));
        }
        const MatrixXd centered = center_rows(X, means_.row(label).transpose());
        const MatrixXd projected = centered * factor;
        for (int row = 0; row < X.rows(); ++row) {
            scores(row, label) = -0.5 * (projected.row(row).squaredNorm() + log_scale) + std::log(priors_(label));
        }
    }
    return scores;
}

MatrixXd QuadraticDiscriminantAnalysis::decision_scores(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("QuadraticDiscriminantAnalysis must be fitted before decision_function");
    }
    validation::check_X(X);
    return log_posterior(X);
}

VectorXd QuadraticDiscriminantAnalysis::decision_function(const MatrixXd& X) const {
    const MatrixXd scores = decision_scores(X);
    if (scores.cols() == 2) {
        return scores.col(1) - scores.col(0);
    }
    VectorXd collapsed(scores.rows());
    for (int row = 0; row < scores.rows(); ++row) {
        collapsed(row) = scores.row(row).maxCoeff();
    }
    return collapsed;
}

VectorXi QuadraticDiscriminantAnalysis::predict_classes(const MatrixXd& X) const {
    return predict_from_scores(decision_scores(X), classes_);
}

MatrixXd QuadraticDiscriminantAnalysis::predict_log_proba(const MatrixXd& X) const {
    return log_softmax(decision_scores(X));
}

MatrixXd QuadraticDiscriminantAnalysis::predict_proba(const MatrixXd& X) const {
    return predict_log_proba(X).array().exp().matrix();
}

const MatrixXd& QuadraticDiscriminantAnalysis::means() const { return means_; }
const VectorXd& QuadraticDiscriminantAnalysis::priors() const { return priors_; }

std::vector<MatrixXd> QuadraticDiscriminantAnalysis::covariance() const {
    if (!store_covariance_) {
        throw std::runtime_error("covariance is stored only when store_covariance is true");
    }
    return covariances_;
}

Params QuadraticDiscriminantAnalysis::get_params() const {
    Params params;
    params["solver"] = solver_;
    params["reg_param"] = std::to_string(reg_param_);
    params["store_covariance"] = store_covariance_ ? "true" : "false";
    params["tol"] = std::to_string(tol_);
    return params;
}

Estimator& QuadraticDiscriminantAnalysis::set_params(const Params& params) {
    if (params.count("solver")) {
        solver_ = params.at("solver");
    }
    reg_param_ = utils::get_param_double(params, "reg_param", reg_param_);
    store_covariance_ = utils::get_param_bool(params, "store_covariance", store_covariance_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    return *this;
}

LinearDiscriminantAnalysis::LinearDiscriminantAnalysis(const std::string& solver, int shrinkage_mode, double shrinkage,
                                                       const VectorXd& priors, bool has_priors, int n_components,
                                                       bool store_covariance, double tol)
    : solver_(solver), shrinkage_mode_(shrinkage_mode), shrinkage_(shrinkage), priors_init_(priors), has_priors_(has_priors),
      n_components_(n_components), store_covariance_(store_covariance), tol_(tol), fitted_(false), has_covariance_(false),
      has_xbar_(false), max_components_(0) {}

void LinearDiscriminantAnalysis::set_covariance_estimator(CovarianceCallback callback) {
    covariance_estimator_ = std::move(callback);
}

Estimator& LinearDiscriminantAnalysis::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if (X.rows() < 2) {
        throw std::invalid_argument("LinearDiscriminantAnalysis requires at least two samples");
    }
    require_solver(solver_, {"svd", "lsqr", "eigen"});
    if (tol_ < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }
    if (shrinkage_mode_ == 2 && (shrinkage_ < 0.0 || shrinkage_ > 1.0)) {
        throw std::invalid_argument("shrinkage must be between 0 and 1");
    }
    const Labels labels = encode_labels(y);
    classes_ = labels.classes;
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const int n_classes = static_cast<int>(classes_.size());
    if (n_samples == n_classes) {
        throw std::invalid_argument("The number of samples must be more than the number of classes.");
    }
    VectorXd counts = VectorXd::Zero(n_classes);
    for (int index : labels.index) {
        counts(index) += 1.0;
    }
    priors_ = resolve_priors(counts, n_samples, priors_init_, has_priors_);
    means_ = class_means(X, labels.index, n_classes);
    const int limit = std::min(n_classes - 1, n_features);
    if (n_components_ < 0) {
        max_components_ = limit;
    } else {
        if (n_components_ < 1 || n_components_ > limit) {
            throw std::invalid_argument("n_components cannot be larger than min(n_features, n_classes - 1).");
        }
        max_components_ = n_components_;
    }
    has_covariance_ = false;
    has_xbar_ = false;
    if (solver_ == "svd") {
        if (shrinkage_mode_ != 0) {
            throw std::runtime_error("shrinkage not supported with 'svd' solver.");
        }
        if (covariance_estimator_) {
            throw std::invalid_argument("covariance estimator is not supported with svd solver. Try another solver");
        }
        if (store_covariance_) {
            covariance_ = class_covariance(X, labels.index, priors_, 0, 0.0, CovarianceCallback());
            has_covariance_ = true;
        }
        xbar_ = VectorXd::Zero(n_features);
        for (int label = 0; label < n_classes; ++label) {
            xbar_ += priors_(label) * means_.row(label).transpose();
        }
        has_xbar_ = true;
        int centered_rows = 0;
        for (int label = 0; label < n_classes; ++label) {
            centered_rows += static_cast<int>(counts(label));
        }
        MatrixXd centered(centered_rows, n_features);
        int destination = 0;
        for (int label = 0; label < n_classes; ++label) {
            const MatrixXd group = rows_of_class(X, labels.index, label);
            const MatrixXd shifted = center_rows(group, means_.row(label).transpose());
            centered.middleRows(destination, shifted.rows()) = shifted;
            destination += static_cast<int>(shifted.rows());
        }
        VectorXd deviation(n_features);
        for (int column = 0; column < n_features; ++column) {
            deviation(column) = std::sqrt(centered.col(column).array().square().mean());
            if (deviation(column) == 0.0) {
                deviation(column) = 1.0;
            }
        }
        MatrixXd scaled(centered.rows(), n_features);
        const double factor = std::sqrt(1.0 / static_cast<double>(n_samples));
        for (int column = 0; column < n_features; ++column) {
            scaled.col(column) = factor * centered.col(column).array() / deviation(column);
        }
        const lapack_detail::LapackSvd within = lapack_detail::lapack_svd(scaled);
        int within_rank = 0;
        for (int index = 0; index < within.singular.size(); ++index) {
            if (within.singular(index) > tol_) {
                ++within_rank;
            }
        }
        MatrixXd scalings(n_features, within_rank);
        for (int column = 0; column < within_rank; ++column) {
            for (int row = 0; row < n_features; ++row) {
                scalings(row, column) = (within.vt(column, row) / deviation(row)) / within.singular(column);
            }
        }
        const double between_factor = n_classes == 1 ? 1.0 : 1.0 / static_cast<double>(n_classes - 1);
        MatrixXd between(n_classes, within_rank);
        for (int label = 0; label < n_classes; ++label) {
            const double weight = std::sqrt(static_cast<double>(n_samples) * priors_(label) * between_factor);
            VectorXd centered_mean = means_.row(label).transpose() - xbar_;
            between.row(label) = (weight * centered_mean.transpose()) * scalings;
        }
        VectorXd explained;
        MatrixXd right = MatrixXd::Zero(within_rank, 0);
        if (within_rank > 0 && n_classes > 0) {
            const lapack_detail::LapackSvd between_svd = lapack_detail::lapack_svd(between);
            if (max_components_ == 0 || between_svd.singular.size() == 0) {
                explained = VectorXd::Zero(0);
            } else {
                const double square_sum = between_svd.singular.array().square().sum();
                const int kept = std::min(max_components_, static_cast<int>(between_svd.singular.size()));
                explained = VectorXd::Zero(kept);
                for (int index = 0; index < kept; ++index) {
                    explained(index) = between_svd.singular(index) * between_svd.singular(index) / square_sum;
                }
            }
            int between_rank = 0;
            if (between_svd.singular.size() > 0) {
                const double threshold = tol_ * between_svd.singular(0);
                for (int index = 0; index < between_svd.singular.size(); ++index) {
                    if (between_svd.singular(index) > threshold) {
                        ++between_rank;
                    }
                }
            }
            right = between_svd.vt.transpose().leftCols(between_rank);
            scalings_ = scalings * right;
        } else {
            explained = VectorXd::Zero(0);
            scalings_ = MatrixXd::Zero(n_features, 0);
        }
        explained_variance_ratio_ = explained;
        MatrixXd centered_means(n_classes, n_features);
        for (int label = 0; label < n_classes; ++label) {
            centered_means.row(label) = means_.row(label) - xbar_.transpose();
        }
        const MatrixXd coef = centered_means * scalings_;
        intercept_ = VectorXd::Zero(n_classes);
        for (int label = 0; label < n_classes; ++label) {
            intercept_(label) = -0.5 * coef.row(label).squaredNorm() + std::log(priors_(label));
        }
        coef_ = coef * scalings_.transpose();
        intercept_ -= coef_ * xbar_;
    } else if (solver_ == "lsqr") {
        covariance_ = class_covariance(X, labels.index, priors_, shrinkage_mode_, shrinkage_, covariance_estimator_);
        has_covariance_ = true;
        Eigen::CompleteOrthogonalDecomposition<MatrixXd> solver(covariance_);
        coef_ = solver.solve(means_.transpose()).transpose();
        intercept_ = VectorXd::Zero(n_classes);
        for (int label = 0; label < n_classes; ++label) {
            intercept_(label) = -0.5 * means_.row(label).dot(coef_.row(label)) + std::log(priors_(label));
        }
    } else {
        covariance_ = class_covariance(X, labels.index, priors_, shrinkage_mode_, shrinkage_, covariance_estimator_);
        has_covariance_ = true;
        const MatrixXd total = estimate_covariance(X, shrinkage_mode_, shrinkage_, covariance_estimator_);
        const MatrixXd between = total - covariance_;
        lapack_detail::LapackSvd eigen = generalized_eigen(between, covariance_);
        sort_descending(eigen.singular, eigen.left);
        const double total_variance = eigen.singular.sum();
        const int kept = std::max(max_components_, 0);
        explained_variance_ratio_ = VectorXd::Zero(kept);
        for (int index = 0; index < kept && index < eigen.singular.size(); ++index) {
            explained_variance_ratio_(index) = eigen.singular(index) / total_variance;
        }
        scalings_ = eigen.left;
        coef_ = (means_ * scalings_) * scalings_.transpose();
        intercept_ = VectorXd::Zero(n_classes);
        for (int label = 0; label < n_classes; ++label) {
            intercept_(label) = -0.5 * means_.row(label).dot(coef_.row(label)) + std::log(priors_(label));
        }
    }
    if (n_classes == 2) {
        coef_ = (coef_.row(1) - coef_.row(0)).eval();
        const double difference = intercept_(1) - intercept_(0);
        intercept_ = VectorXd::Constant(1, difference);
    }
    fitted_ = true;
    return *this;
}

MatrixXd LinearDiscriminantAnalysis::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LinearDiscriminantAnalysis must be fitted before transform");
    }
    if (solver_ == "lsqr") {
        throw std::runtime_error("transform not implemented for 'lsqr' solver (use 'svd' or 'eigen').");
    }
    validation::check_X(X);
    MatrixXd projected;
    if (solver_ == "svd") {
        projected = center_rows(X, xbar_) * scalings_;
    } else {
        projected = X * scalings_;
    }
    const int columns = std::min(max_components_, static_cast<int>(projected.cols()));
    return projected.leftCols(columns);
}

MatrixXd LinearDiscriminantAnalysis::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd LinearDiscriminantAnalysis::decision_scores(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LinearDiscriminantAnalysis must be fitted before decision_function");
    }
    validation::check_X(X);
    MatrixXd scores = X * coef_.transpose();
    scores.rowwise() += intercept_.transpose();
    return scores;
}

VectorXd LinearDiscriminantAnalysis::decision_function(const MatrixXd& X) const {
    const MatrixXd scores = decision_scores(X);
    if (scores.cols() == 1) {
        return scores.col(0);
    }
    VectorXd collapsed(scores.rows());
    for (int row = 0; row < scores.rows(); ++row) {
        collapsed(row) = scores.row(row).maxCoeff();
    }
    return collapsed;
}

VectorXi LinearDiscriminantAnalysis::predict_classes(const MatrixXd& X) const {
    const MatrixXd scores = decision_scores(X);
    if (scores.cols() == 1) {
        VectorXi predictions(scores.rows());
        for (int row = 0; row < scores.rows(); ++row) {
            predictions(row) = classes_(scores(row, 0) > 0.0 ? 1 : 0);
        }
        return predictions;
    }
    return predict_from_scores(scores, classes_);
}

MatrixXd LinearDiscriminantAnalysis::predict_proba(const MatrixXd& X) const {
    const MatrixXd scores = decision_scores(X);
    if (scores.cols() == 1) {
        MatrixXd probability(scores.rows(), 2);
        for (int row = 0; row < scores.rows(); ++row) {
            const double positive = 1.0 / (1.0 + std::exp(-scores(row, 0)));
            probability(row, 1) = positive;
            probability(row, 0) = 1.0 - positive;
        }
        return probability;
    }
    return log_softmax(scores).array().exp().matrix();
}

MatrixXd LinearDiscriminantAnalysis::predict_log_proba(const MatrixXd& X) const {
    MatrixXd probability = predict_proba(X);
    const double smallest = std::numeric_limits<double>::min();
    for (int row = 0; row < probability.rows(); ++row) {
        for (int column = 0; column < probability.cols(); ++column) {
            if (probability(row, column) == 0.0) {
                probability(row, column) = smallest;
            }
        }
    }
    return probability.array().log().matrix();
}

const MatrixXd& LinearDiscriminantAnalysis::means() const { return means_; }
const VectorXd& LinearDiscriminantAnalysis::priors() const { return priors_; }

const MatrixXd& LinearDiscriminantAnalysis::covariance() const {
    if (!has_covariance_) {
        throw std::runtime_error("covariance is not stored");
    }
    return covariance_;
}

const VectorXd& LinearDiscriminantAnalysis::explained_variance_ratio() const { return explained_variance_ratio_; }
const MatrixXd& LinearDiscriminantAnalysis::scalings() const { return scalings_; }
const VectorXd& LinearDiscriminantAnalysis::xbar() const { return xbar_; }

Params LinearDiscriminantAnalysis::get_params() const {
    Params params;
    params["solver"] = solver_;
    params["store_covariance"] = store_covariance_ ? "true" : "false";
    params["tol"] = std::to_string(tol_);
    params["n_components"] = n_components_ < 0 ? "None" : std::to_string(n_components_);
    return params;
}

Estimator& LinearDiscriminantAnalysis::set_params(const Params& params) {
    if (params.count("solver")) {
        solver_ = params.at("solver");
    }
    store_covariance_ = utils::get_param_bool(params, "store_covariance", store_covariance_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    if (params.count("n_components")) {
        if (params.at("n_components") == "None") {
            n_components_ = -1;
        } else {
            n_components_ = utils::get_param_int(params, "n_components", n_components_);
        }
    }
    return *this;
}

} // namespace discriminant_analysis
} // namespace ingenuityml
