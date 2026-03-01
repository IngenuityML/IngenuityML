#include "ingenuityml/pca.hpp"
#include "ingenuityml/lapack_detail.hpp"
#include <Eigen/Cholesky>
#include <numeric>
#include <functional>
#include <random>
#include <cmath>
#include <limits>
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace ingenuityml {
namespace decomposition {

namespace {

VectorXd column_mean(const MatrixXd& matrix) {
    VectorXd mean(matrix.cols());
    for (int column = 0; column < matrix.cols(); ++column) {
        mean(column) = matrix.col(column).mean();
    }
    return mean;
}

MatrixXd center_columns(const MatrixXd& matrix, const VectorXd& mean) {
    MatrixXd centered = matrix;
    for (int column = 0; column < matrix.cols(); ++column) {
        centered.col(column).array() -= mean(column);
    }
    return centered;
}

double slogdet_positive(const MatrixXd& matrix) {
    Eigen::PartialPivLU<MatrixXd> factorization(matrix);
    const MatrixXd& triangle = factorization.matrixLU();
    double sign = factorization.permutationP().determinant() < 0.0 ? -1.0 : 1.0;
    double log_abs = 0.0;
    for (int index = 0; index < matrix.rows(); ++index) {
        const double diagonal = triangle(index, index);
        if (diagonal < 0.0) {
            sign = -sign;
        }
        const double magnitude = std::abs(diagonal);
        if (magnitude == 0.0) {
            return -std::numeric_limits<double>::infinity();
        }
        log_abs += std::log(magnitude);
    }
    return sign > 0.0 ? log_abs : -std::numeric_limits<double>::infinity();
}

}

Estimator& PCA::fit(const MatrixXd& X, const VectorXd& /*y*/) {
    validation::check_X(X);
    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }
    if (samples < 2) {
        throw std::invalid_argument("PCA requires at least two samples");
    }
    if (svd_solver_ != "auto" && svd_solver_ != "full" && svd_solver_ != "covariance_eigh" && svd_solver_ != "arpack" &&
        svd_solver_ != "randomized") {
        throw std::invalid_argument("svd_solver must be auto, full, covariance_eigh, arpack, or randomized");
    }
    if (tol_ < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }
    if (n_oversamples_ < 1) {
        throw std::invalid_argument("n_oversamples must be at least 1");
    }
    std::string solver = svd_solver_;
    if (solver == "auto") {
        if (features <= 1000 && samples >= 10 * features) {
            solver = "covariance_eigh";
        } else if (std::max(samples, features) <= 500) {
            solver = "full";
        } else if (n_components_ < 0.8 * std::min(samples, features)) {
            solver = "randomized";
        } else {
            solver = "full";
        }
    }
    const int limit = std::min(samples, features);
    if (solver == "arpack" && n_components_ >= limit) {
        throw std::invalid_argument("arpack n_components must be strictly less than min(n_samples, n_features)");
    }
    if (n_components_ > limit) {
        throw std::invalid_argument("n_components must be between 1 and min(n_samples, n_features)");
    }

    mean_ = column_mean(X);
    MatrixXd centered = center_columns(X, mean_);
    n_samples_seen_ = samples;
    VectorXd explained_full;
    VectorXd singular_full;
    MatrixXd components_full;
    double total_variance = 0.0;
    bool noise_from_tail = false;

    if (solver == "covariance_eigh") {
        MatrixXd gram = X.transpose() * X;
        gram -= static_cast<double>(samples) * (mean_ * mean_.transpose());
        gram /= static_cast<double>(samples - 1);
        const lapack_detail::LapackSvd eigh = lapack_detail::symmetric_eigh(gram);
        explained_full = eigh.singular;
        singular_full = (explained_full.array() * static_cast<double>(samples - 1)).sqrt();
        components_full = eigh.left.transpose();
        MatrixXd unused(0, components_full.rows());
        lapack_detail::svd_flip(unused, components_full);
        total_variance = explained_full.sum();
        noise_from_tail = true;
    } else if (solver == "randomized") {
        int power = iterated_power_;
        if (power < 0) {
            power = n_components_ < 0.1 * limit ? 7 : 4;
        }
        lapack_detail::NumpyStream stream(static_cast<uint32_t>(std::max(random_state_, 0)));
        const lapack_detail::RandomizedParts parts = lapack_detail::randomized_svd(
            centered, n_components_, power, n_oversamples_, power_iteration_normalizer_, stream);
        components_full = parts.vt;
        singular_full = parts.singular;
        explained_full = singular_full.array().square() / static_cast<double>(samples - 1);
        total_variance = centered.array().square().sum() / static_cast<double>(samples - 1);
    } else {
        const lapack_detail::LapackSvd svd = lapack_detail::lapack_svd(centered);
        const int kept = solver == "arpack" ? n_components_ : static_cast<int>(svd.singular.size());
        MatrixXd left = svd.left.leftCols(kept);
        components_full = svd.vt.topRows(kept);
        singular_full = svd.singular.head(kept);
        lapack_detail::svd_flip(left, components_full);
        explained_full = singular_full.array().square() / static_cast<double>(samples - 1);
        if (solver == "arpack") {
            total_variance = centered.array().square().sum() / static_cast<double>(samples - 1);
        } else {
            total_variance = explained_full.sum();
            noise_from_tail = true;
        }
    }

    const int kept = std::min(n_components_, static_cast<int>(components_full.rows()));
    components_ = components_full.topRows(kept);
    explained_variance_ = explained_full.head(kept);
    singular_values_ = singular_full.head(kept);
    explained_variance_ratio_ = total_variance == 0.0 ? VectorXd::Zero(kept) : VectorXd(explained_variance_ / total_variance);
    if (noise_from_tail && kept < explained_full.size()) {
        noise_variance_ = explained_full.tail(explained_full.size() - kept).mean();
    } else if (kept < limit) {
        noise_variance_ = (total_variance - explained_variance_.sum()) / static_cast<double>(limit - kept);
    } else {
        noise_variance_ = 0.0;
    }
    fitted_ = true;
    return *this;
}

MatrixXd PCA::covariance() const {
    MatrixXd directions = components_;
    if (whiten_) {
        for (int component = 0; component < directions.rows(); ++component) {
            directions.row(component) *= std::sqrt(explained_variance_(component));
        }
    }
    VectorXd scale(directions.rows());
    for (int component = 0; component < directions.rows(); ++component) {
        scale(component) = explained_variance_(component) > noise_variance_
                               ? explained_variance_(component) - noise_variance_
                               : 0.0;
    }
    MatrixXd weighted = directions.transpose();
    for (int component = 0; component < weighted.cols(); ++component) {
        weighted.col(component) *= scale(component);
    }
    MatrixXd cov = weighted * directions;
    for (int feature = 0; feature < cov.rows(); ++feature) {
        cov(feature, feature) += noise_variance_;
    }
    return cov;
}

MatrixXd PCA::precision() const {
    const int features = static_cast<int>(components_.cols());
    if (components_.rows() == 0) {
        return MatrixXd::Identity(features, features) / noise_variance_;
    }
    if (noise_variance_ == 0.0) {
        return covariance().inverse();
    }
    MatrixXd directions = components_;
    if (whiten_) {
        for (int component = 0; component < directions.rows(); ++component) {
            directions.row(component) *= std::sqrt(explained_variance_(component));
        }
    }
    VectorXd scale(directions.rows());
    for (int component = 0; component < directions.rows(); ++component) {
        scale(component) = explained_variance_(component) > noise_variance_
                               ? explained_variance_(component) - noise_variance_
                               : 0.0;
    }
    MatrixXd inner = directions * directions.transpose() / noise_variance_;
    for (int component = 0; component < inner.rows(); ++component) {
        inner(component, component) += 1.0 / scale(component);
    }
    MatrixXd precision = directions.transpose() * inner.inverse() * directions;
    precision /= -(noise_variance_ * noise_variance_);
    for (int feature = 0; feature < features; ++feature) {
        precision(feature, feature) += 1.0 / noise_variance_;
    }
    return precision;
}

VectorXd PCA::score_samples(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PCA must be fitted before score_samples.");
    }
    validation::check_X(X);
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const MatrixXd centered = center_columns(X, mean_);
    const MatrixXd precision_matrix = precision();
    const MatrixXd scaled = centered * precision_matrix;
    VectorXd scores(X.rows());
    const double features = static_cast<double>(X.cols());
    const double log_det = slogdet_positive(precision_matrix);
    const double offset = 0.5 * (features * std::log(2.0 * 3.14159265358979323846) - log_det);
    for (int row = 0; row < X.rows(); ++row) {
        scores(row) = -0.5 * centered.row(row).dot(scaled.row(row)) - offset;
    }
    return scores;
}

MatrixXd PCA::transform(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("PCA must be fitted before transform.");
    validation::check_X(X);
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd projected = center_columns(X, mean_) * components_.transpose();
    if (whiten_) {
        const double smallest = std::numeric_limits<double>::epsilon();
        for (int component = 0; component < explained_variance_.size(); ++component) {
            double scale = std::sqrt(explained_variance_(component));
            if (scale < smallest) {
                scale = smallest;
            }
            projected.col(component) /= scale;
        }
    }
    return projected;
}

MatrixXd PCA::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("PCA must be fitted before inverse_transform.");
    MatrixXd restored;
    if (whiten_) {
        MatrixXd scaled = components_;
        for (int component = 0; component < scaled.rows(); ++component) {
            scaled.row(component) *= std::sqrt(explained_variance_(component));
        }
        restored = X * scaled;
    } else {
        restored = X * components_;
    }
    for (int column = 0; column < restored.cols(); ++column) {
        restored.col(column).array() += mean_(column);
    }
    return restored;
}

MatrixXd PCA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params PCA::get_params() const {
    Params params;
    params["n_components"] = std::to_string(n_components_);
    params["whiten"] = whiten_ ? "true" : "false";
    params["svd_solver"] = svd_solver_;
    params["tol"] = std::to_string(tol_);
    params["iterated_power"] = iterated_power_ < 0 ? "auto" : std::to_string(iterated_power_);
    params["n_oversamples"] = std::to_string(n_oversamples_);
    params["power_iteration_normalizer"] = power_iteration_normalizer_;
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& PCA::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    whiten_ = utils::get_param_bool(params, "whiten", whiten_);
    svd_solver_ = utils::get_param_string(params, "svd_solver", svd_solver_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    if (params.count("iterated_power") && params.at("iterated_power") == "auto") {
        iterated_power_ = -1;
    } else {
        iterated_power_ = utils::get_param_int(params, "iterated_power", iterated_power_);
    }
    n_oversamples_ = utils::get_param_int(params, "n_oversamples", n_oversamples_);
    power_iteration_normalizer_ = utils::get_param_string(params, "power_iteration_normalizer", power_iteration_normalizer_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// KernelPCA implementation
KernelPCA::KernelPCA(int n_components, const std::string& kernel, double gamma, double degree, double coef0,
                     const std::map<std::string, double>& kernel_params, double alpha, bool fit_inverse_transform,
                     const std::string& eigen_solver, double tol, int max_iter, int iterated_power,
                     bool remove_zero_eig, int random_state)
    : n_components_(n_components), kernel_(kernel), gamma_(gamma), degree_(degree), coef0_(coef0),
      kernel_params_(kernel_params), alpha_(alpha), fit_inverse_transform_(fit_inverse_transform),
      eigen_solver_(eigen_solver), tol_(tol), max_iter_(max_iter), iterated_power_(iterated_power),
      remove_zero_eig_(remove_zero_eig), random_state_(random_state), K_fit_all_(0.0), gamma_used_(gamma),
      degree_used_(degree), coef0_used_(coef0), fitted_(false) {}

double KernelPCA::kernel_function(const VectorXd& x1, const VectorXd& x2) const {
    if (kernel_ == "linear") {
        return x1.dot(x2);
    }
    if (kernel_ == "rbf") {
        return std::exp(-gamma_used_ * (x1 - x2).squaredNorm());
    }
    if (kernel_ == "poly") {
        return std::pow(gamma_used_ * x1.dot(x2) + coef0_used_, degree_used_);
    }
    if (kernel_ == "sigmoid") {
        return std::tanh(gamma_used_ * x1.dot(x2) + coef0_used_);
    }
    if (kernel_ == "cosine") {
        const double left = x1.norm();
        const double right = x2.norm();
        if (left == 0.0 || right == 0.0) {
            return 0.0;
        }
        return x1.dot(x2) / (left * right);
    }
    throw std::invalid_argument("kernel must be linear, poly, rbf, sigmoid, cosine, or precomputed");
}

MatrixXd KernelPCA::compute_kernel_matrix(const MatrixXd& X1, const MatrixXd* X2) const {
    if (kernel_ == "precomputed") {
        return X1;
    }
    const MatrixXd& right = X2 == nullptr ? X1 : *X2;
    MatrixXd kernel(X1.rows(), right.rows());
    for (int row = 0; row < X1.rows(); ++row) {
        for (int column = 0; column < right.rows(); ++column) {
            kernel(row, column) = kernel_function(X1.row(row), right.row(column));
        }
    }
    return kernel;
}

MatrixXd KernelPCA::center_training(MatrixXd kernel) {
    const int samples = static_cast<int>(kernel.rows());
    K_fit_rows_ = VectorXd::Zero(samples);
    for (int column = 0; column < samples; ++column) {
        double total = 0.0;
        for (int row = 0; row < samples; ++row) {
            total += kernel(row, column);
        }
        K_fit_rows_(column) = total / static_cast<double>(samples);
    }
    double all = 0.0;
    for (int index = 0; index < samples; ++index) {
        all += K_fit_rows_(index);
    }
    K_fit_all_ = all / static_cast<double>(samples);
    for (int row = 0; row < samples; ++row) {
        double row_sum = 0.0;
        for (int column = 0; column < samples; ++column) {
            row_sum += kernel(row, column);
        }
        const double prediction = row_sum / static_cast<double>(samples);
        for (int column = 0; column < samples; ++column) {
            kernel(row, column) += K_fit_all_ - K_fit_rows_(column) - prediction;
        }
    }
    return kernel;
}

MatrixXd KernelPCA::center_transform(const MatrixXd& kernel) const {
    const int rows = static_cast<int>(kernel.rows());
    const int columns = static_cast<int>(K_fit_rows_.size());
    MatrixXd centered = kernel;
    for (int row = 0; row < rows; ++row) {
        double row_sum = 0.0;
        for (int column = 0; column < columns; ++column) {
            row_sum += kernel(row, column);
        }
        const double prediction = row_sum / static_cast<double>(columns);
        for (int column = 0; column < columns; ++column) {
            centered(row, column) += K_fit_all_ - K_fit_rows_(column) - prediction;
        }
    }
    return centered;
}

void KernelPCA::solve_eigen(const MatrixXd& kernel) {
    const int samples = static_cast<int>(kernel.rows());
    const bool use_all = n_components_ <= 0;
    int count = use_all ? samples : std::min(n_components_, samples);
    std::string solver = eigen_solver_;
    if (solver == "auto") {
        solver = (samples > 200 && count < 10) ? "arpack" : "dense";
    }
    uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    lapack_detail::NumpyStream stream(seed);
    lapack_detail::EigenPairs pairs;
    if (solver == "dense") {
        pairs = lapack_detail::dense_extremal_eigen(kernel, count, true);
    } else if (solver == "arpack") {
        pairs = lapack_detail::lanczos_largest_eigen(kernel, count, tol_, max_iter_, stream.uniform_signed(samples));
    } else if (solver == "randomized") {
        pairs = lapack_detail::randomized_module_eigen(kernel, count, iterated_power_, stream);
    } else {
        throw std::invalid_argument("eigen_solver must be auto, dense, arpack, or randomized");
    }
    pairs.values = lapack_detail::clip_psd_eigenvalues(pairs.values);
    lapack_detail::flip_eigen_signs(pairs.vectors);
    std::vector<int> order(static_cast<size_t>(pairs.values.size()));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int left, int right) { return pairs.values(left) > pairs.values(right); });
    lambdas_.resize(static_cast<int>(order.size()));
    alphas_.resize(samples, static_cast<int>(order.size()));
    for (int column = 0; column < static_cast<int>(order.size()); ++column) {
        lambdas_(column) = pairs.values(order[static_cast<size_t>(column)]);
        alphas_.col(column) = pairs.vectors.col(order[static_cast<size_t>(column)]);
    }
    if (remove_zero_eig_ || use_all) {
        int positive = 0;
        while (positive < lambdas_.size() && lambdas_(positive) > 0.0) {
            ++positive;
        }
        lambdas_.conservativeResize(positive);
        alphas_.conservativeResize(Eigen::NoChange, positive);
    }
}

void KernelPCA::fit_inverse(const MatrixXd& transformed, const MatrixXd& X) {
    MatrixXd kernel = compute_kernel_matrix(transformed, nullptr);
    for (int index = 0; index < kernel.rows(); ++index) {
        kernel(index, index) += alpha_;
    }
    Eigen::LLT<MatrixXd> factor(kernel);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument("Kernel ridge system for inverse_transform is not positive definite");
    }
    dual_coef_ = factor.solve(X);
    X_transformed_fit_ = transformed;
}

Estimator& KernelPCA::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (alpha_ < 0.0 || tol_ < 0.0) {
        throw std::invalid_argument("alpha and tol must be non-negative");
    }
    if (fit_inverse_transform_ && kernel_ == "precomputed") {
        throw std::invalid_argument("Cannot fit_inverse_transform with a precomputed kernel");
    }
    const int features = static_cast<int>(X.cols());
    gamma_used_ = gamma_ <= 0.0 ? 1.0 / static_cast<double>(std::max(features, 1)) : gamma_;
    degree_used_ = degree_;
    coef0_used_ = coef0_;
    const auto gamma_param = kernel_params_.find("gamma");
    if (gamma_param != kernel_params_.end()) {
        gamma_used_ = gamma_param->second <= 0.0 ? 1.0 / static_cast<double>(std::max(features, 1)) : gamma_param->second;
    }
    const auto degree_param = kernel_params_.find("degree");
    if (degree_param != kernel_params_.end()) {
        degree_used_ = degree_param->second;
    }
    const auto coef_param = kernel_params_.find("coef0");
    if (coef_param != kernel_params_.end()) {
        coef0_used_ = coef_param->second;
    }
    X_fit_ = X;
    MatrixXd kernel = center_training(compute_kernel_matrix(X, nullptr));
    solve_eigen(kernel);
    if (fit_inverse_transform_) {
        MatrixXd transformed = alphas_;
        for (int column = 0; column < lambdas_.size(); ++column) {
            transformed.col(column) *= std::sqrt(std::max(lambdas_(column), 0.0));
        }
        fit_inverse(transformed, X);
    }
    fitted_ = true;
    return *this;
}

MatrixXd KernelPCA::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("KernelPCA must be fitted before transform");
    }
    validation::check_X(X);
    const MatrixXd centered = center_transform(compute_kernel_matrix(X, &X_fit_));
    MatrixXd scaled = MatrixXd::Zero(alphas_.rows(), alphas_.cols());
    for (int column = 0; column < lambdas_.size(); ++column) {
        if (lambdas_(column) > 0.0) {
            scaled.col(column) = alphas_.col(column) / std::sqrt(lambdas_(column));
        }
    }
    return centered * scaled;
}

MatrixXd KernelPCA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    MatrixXd transformed = alphas_;
    for (int column = 0; column < lambdas_.size(); ++column) {
        transformed.col(column) *= std::sqrt(std::max(lambdas_(column), 0.0));
    }
    return transformed;
}

MatrixXd KernelPCA::inverse_transform(const MatrixXd& X) const {
    if (!fit_inverse_transform_) {
        throw std::runtime_error("The fit_inverse_transform parameter was not set to True");
    }
    if (!fitted_) {
        throw std::runtime_error("KernelPCA must be fitted before inverse_transform");
    }
    return compute_kernel_matrix(X, &X_transformed_fit_) * dual_coef_;
}

Params KernelPCA::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"kernel", kernel_},
            {"gamma", std::to_string(gamma_)},
            {"degree", std::to_string(degree_)},
            {"coef0", std::to_string(coef0_)},
            {"alpha", std::to_string(alpha_)},
            {"fit_inverse_transform", fit_inverse_transform_ ? "true" : "false"},
            {"eigen_solver", eigen_solver_},
            {"tol", std::to_string(tol_)},
            {"max_iter", std::to_string(max_iter_)},
            {"iterated_power", std::to_string(iterated_power_)},
            {"remove_zero_eig", remove_zero_eig_ ? "true" : "false"},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& KernelPCA::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    degree_ = utils::get_param_double(params, "degree", degree_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    fit_inverse_transform_ = utils::get_param_bool(params, "fit_inverse_transform", fit_inverse_transform_);
    eigen_solver_ = utils::get_param_string(params, "eigen_solver", eigen_solver_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    iterated_power_ = utils::get_param_int(params, "iterated_power", iterated_power_);
    remove_zero_eig_ = utils::get_param_bool(params, "remove_zero_eig", remove_zero_eig_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

namespace {

class FastIcaStream {
public:
    explicit FastIcaStream(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    double random() {
        const double high = static_cast<double>(next() >> 5) * 67108864.0;
        const double low = static_cast<double>(next() >> 6);
        return (high + low) / 9007199254740992.0;
    }

    double standard_normal() {
        if (has_gauss_) {
            has_gauss_ = false;
            return cached_gauss_;
        }
        double x1 = 0.0;
        double x2 = 0.0;
        double radius = 0.0;
        do {
            x1 = 2.0 * random() - 1.0;
            x2 = 2.0 * random() - 1.0;
            radius = x1 * x1 + x2 * x2;
        } while (radius >= 1.0 || radius == 0.0);
        const double factor = std::sqrt(-2.0 * std::log(radius) / radius);
        cached_gauss_ = factor * x1;
        has_gauss_ = true;
        return factor * x2;
    }

private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;
    bool has_gauss_ = false;
    double cached_gauss_ = 0.0;

    void twist() {
        for (int index = 0; index < 227; ++index) {
            const uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                                   (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index + 397)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        for (int index = 227; index < 623; ++index) {
            const uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                                   (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index - 227)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        const uint32_t mixed = (key_[623] & 0x80000000u) | (key_[0] & 0x7fffffffu);
        key_[623] = key_[396] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        position_ = 0;
    }

    uint32_t next() {
        if (position_ >= 624) {
            twist();
        }
        uint32_t value = key_[static_cast<size_t>(position_++)];
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680u;
        value ^= (value << 15) & 0xefc60000u;
        value ^= value >> 18;
        return value;
    }
};

void sign_columns(MatrixXd& vectors) {
    for (int column = 0; column < vectors.cols(); ++column) {
        const double first = vectors(0, column);
        const double sign = first > 0.0 ? 1.0 : (first < 0.0 ? -1.0 : 0.0);
        vectors.col(column) *= sign;
    }
}

MatrixXd symmetric_decorrelation(const MatrixXd& weights) {
    const MatrixXd gram = weights * weights.transpose();
    Eigen::SelfAdjointEigenSolver<MatrixXd> solver(gram);
    const double tiny = std::numeric_limits<double>::min();
    VectorXd scale = solver.eigenvalues().cwiseMax(tiny).cwiseSqrt().cwiseInverse();
    return solver.eigenvectors() * scale.asDiagonal() * solver.eigenvectors().transpose() * weights;
}

void contrast(const MatrixXd& values, const std::string& fun, double alpha, MatrixXd& activation, VectorXd& derivative) {
    if (fun == "logcosh") {
        const MatrixXd scaled = values * alpha;
        activation = scaled.array().tanh();
        if (values.rows() == 1) {
            derivative = (alpha * (1.0 - activation.array().square())).transpose();
            return;
        }
        derivative = VectorXd(activation.rows());
        for (int row = 0; row < activation.rows(); ++row) {
            derivative(row) = (alpha * (1.0 - activation.row(row).array().square())).mean();
        }
        return;
    }
    if (fun == "exp") {
        const MatrixXd exponential = (-0.5 * values.array().square()).exp();
        activation = values.cwiseProduct(exponential);
        derivative = ((1.0 - values.array().square()) * exponential.array()).rowwise().mean();
        return;
    }
    if (fun == "cube") {
        activation = values.array().cube();
        derivative = (3.0 * values.array().square()).rowwise().mean();
        return;
    }
    throw std::invalid_argument("fun must be 'logcosh', 'exp', or 'cube'");
}

MatrixXd pseudoinverse(const MatrixXd& matrix) {
    Eigen::JacobiSVD<MatrixXd> svd(matrix, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.singularValues().size() == 0) {
        return MatrixXd::Zero(matrix.cols(), matrix.rows());
    }
    const double cutoff = std::max(matrix.rows(), matrix.cols()) * std::numeric_limits<double>::epsilon() *
                          svd.singularValues()(0);
    VectorXd inverse = VectorXd::Zero(svd.singularValues().size());
    for (int index = 0; index < inverse.size(); ++index) {
        if (svd.singularValues()(index) > cutoff) {
            inverse(index) = 1.0 / svd.singularValues()(index);
        }
    }
    return svd.matrixV() * inverse.asDiagonal() * svd.matrixU().transpose();
}

}  // namespace

// FastICA implementation
FastICA::FastICA(int n_components, const std::string& algorithm, const std::string& fun, int max_iter, double tol,
                 int random_state, const std::string& whiten, double alpha, bool has_w_init, const MatrixXd& w_init,
                 const std::string& whiten_solver)
    : n_components_(n_components), algorithm_(algorithm), fun_(fun), max_iter_(max_iter), tol_(tol),
      random_state_(random_state), whiten_(whiten), alpha_(alpha), has_w_init_(has_w_init), w_init_(w_init),
      whiten_solver_(whiten_solver), fitted_(false) {}

Estimator& FastICA::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (X.rows() < 2) {
        throw std::invalid_argument("FastICA requires at least two samples");
    }
    if (algorithm_ != "parallel" && algorithm_ != "deflation") {
        throw std::invalid_argument("algorithm must be 'parallel' or 'deflation'");
    }
    if (whiten_ != "unit-variance" && whiten_ != "arbitrary-variance" && whiten_ != "false") {
        throw std::invalid_argument("whiten must be 'unit-variance', 'arbitrary-variance', or False");
    }
    if (whiten_solver_ != "svd" && whiten_solver_ != "eigh") {
        throw std::invalid_argument("whiten_solver must be 'svd' or 'eigh'");
    }
    if (!(alpha_ >= 1.0 && alpha_ <= 2.0)) {
        throw std::invalid_argument("alpha must be in [1,2]");
    }
    if (max_iter_ < 1) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (tol_ < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }

    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const bool whiten = whiten_ != "false";
    int n_components = n_components_;
    if (!whiten) {
        n_components = -1;
    }
    if (n_components <= 0 || n_components > std::min(n_samples, n_features)) {
        n_components = std::min(n_samples, n_features);
    }

    MatrixXd features = X.transpose();
    MatrixXd white;
    if (whiten) {
        mean_ = features.rowwise().mean();
        features.colwise() -= mean_;
        MatrixXd basis;
        VectorXd singular;
        if (whiten_solver_ == "eigh") {
            Eigen::SelfAdjointEigenSolver<MatrixXd> solver(features * X);
            VectorXd values = solver.eigenvalues();
            MatrixXd vectors = solver.eigenvectors();
            const double eps = std::numeric_limits<double>::epsilon() * 10.0;
            for (int index = 0; index < values.size(); ++index) {
                if (values(index) < eps) {
                    values(index) = eps;
                }
            }
            values = values.cwiseSqrt();
            std::vector<int> order(static_cast<size_t>(values.size()));
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int left, int right) { return values(left) > values(right); });
            basis = MatrixXd(vectors.rows(), vectors.cols());
            singular = VectorXd(values.size());
            for (int index = 0; index < static_cast<int>(order.size()); ++index) {
                basis.col(index) = vectors.col(order[static_cast<size_t>(index)]);
                singular(index) = values(order[static_cast<size_t>(index)]);
            }
        } else {
            Eigen::JacobiSVD<MatrixXd> svd(features, Eigen::ComputeThinU);
            basis = svd.matrixU();
            singular = svd.singularValues();
        }
        sign_columns(basis);
        whitening_ = (basis.array().rowwise() / singular.transpose().array()).transpose().topRows(n_components);
        white = whitening_ * features * std::sqrt(static_cast<double>(n_samples));
    } else {
        mean_ = VectorXd::Zero(n_features);
        whitening_ = MatrixXd();
        white = features;
    }

    MatrixXd initial;
    if (!has_w_init_) {
        FastIcaStream stream(static_cast<uint32_t>(std::max(random_state_, 0)));
        initial = MatrixXd(n_components, n_components);
        for (int row = 0; row < n_components; ++row) {
            for (int column = 0; column < n_components; ++column) {
                initial(row, column) = stream.standard_normal();
            }
        }
    } else {
        if (w_init_.rows() != n_components || w_init_.cols() != n_components) {
            throw std::invalid_argument("w_init has an invalid shape");
        }
        initial = w_init_;
    }

    MatrixXd unmixing(n_components, n_components);
    if (algorithm_ == "parallel") {
        unmixing = symmetric_decorrelation(initial);
        for (int iteration = 0; iteration < max_iter_; ++iteration) {
            MatrixXd activation;
            VectorXd derivative;
            contrast(unmixing * white, fun_, alpha_, activation, derivative);
            MatrixXd updated = symmetric_decorrelation(activation * white.transpose() / static_cast<double>(n_samples) -
                                                       derivative.asDiagonal() * unmixing);
            double limit = 0.0;
            for (int row = 0; row < n_components; ++row) {
                limit = std::max(limit, std::abs(std::abs(updated.row(row).dot(unmixing.row(row))) - 1.0));
            }
            unmixing = updated;
            if (limit < tol_) {
                break;
            }
        }
    } else {
        unmixing.setZero();
        for (int component = 0; component < n_components; ++component) {
            VectorXd weight = initial.row(component).transpose();
            weight.normalize();
            for (int iteration = 0; iteration < max_iter_; ++iteration) {
                MatrixXd activation;
                VectorXd derivative;
                contrast(weight.transpose() * white, fun_, alpha_, activation, derivative);
                VectorXd updated = (white.array().rowwise() * activation.row(0).array()).rowwise().mean();
                updated -= derivative.mean() * weight;
                if (component > 0) {
                    updated -= unmixing.topRows(component).transpose() * (unmixing.topRows(component) * updated);
                }
                updated.normalize();
                const double limit = std::abs(std::abs(updated.dot(weight)) - 1.0);
                weight = updated;
                if (limit < tol_) {
                    break;
                }
            }
            unmixing.row(component) = weight.transpose();
        }
    }

    MatrixXd sources;
    if (whiten) {
        sources = (unmixing * whitening_ * features).transpose();
        if (whiten_ == "unit-variance") {
            for (int column = 0; column < sources.cols(); ++column) {
                const double mean = sources.col(column).mean();
                const double scale = std::sqrt((sources.col(column).array() - mean).square().mean());
                if (scale > 0.0) {
                    sources.col(column) /= scale;
                    unmixing.row(column) /= scale;
                }
            }
        }
        components_ = unmixing * whitening_;
    } else {
        components_ = unmixing;
    }
    mixing_ = pseudoinverse(components_);
    fitted_ = true;
    return *this;
}

MatrixXd FastICA::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FastICA must be fitted before transform");
    }
    
    MatrixXd centered = X;
    if (whiten_ != "false") {
        centered.rowwise() -= mean_.transpose();
    }
    return centered * components_.transpose();
}

MatrixXd FastICA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd FastICA::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FastICA must be fitted before inverse_transform");
    }
    
    MatrixXd restored = X * mixing_.transpose();
    if (whiten_ != "false") {
        restored.rowwise() += mean_.transpose();
    }
    return restored;
}

void FastICA::whiten(const MatrixXd& X) {
    // PCA whitening
    MatrixXd cov = (X.transpose() * X) / (X.rows() - 1);
    Eigen::SelfAdjointEigenSolver<MatrixXd> solver(cov);
    
    VectorXd eigenvalues = solver.eigenvalues();
    MatrixXd eigenvectors = solver.eigenvectors();
    
    // Sort eigenvalues and eigenvectors in descending order
    std::vector<int> indices(eigenvalues.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](int i, int j) {
        return eigenvalues(i) > eigenvalues(j);
    });
    
    MatrixXd sorted_vectors(eigenvectors.rows(), eigenvectors.cols());
    VectorXd sorted_values(eigenvalues.size());
    for (int i = 0; i < indices.size(); ++i) {
        sorted_vectors.col(i) = eigenvectors.col(indices[i]);
        sorted_values(i) = eigenvalues(indices[i]);
    }
    
    // Whitening matrix
    VectorXd inv_sqrt_vals = sorted_values.array().sqrt().inverse();
    whitening_ = inv_sqrt_vals.asDiagonal() * sorted_vectors.transpose();
}

MatrixXd FastICA::g_function(const MatrixXd& X) const {
    if (fun_ == "logcosh") {
        return X.array().tanh();
    } else if (fun_ == "exp") {
        return X.cwiseProduct((-0.5 * X.array().square()).exp().matrix());
    } else if (fun_ == "cube") {
        return X.array().cube();
    }
    return X.array().tanh(); // default
}

MatrixXd FastICA::g_prime_function(const MatrixXd& X) const {
    if (fun_ == "logcosh") {
        return 1.0 - X.array().tanh().square();
    } else if (fun_ == "exp") {
        return (1.0 - X.array().square()).cwiseProduct((-0.5 * X.array().square()).exp().matrix().array());
    } else if (fun_ == "cube") {
        return 3.0 * X.array().square();
    }
    return 1.0 - X.array().tanh().square(); // default
}

Params FastICA::get_params() const {
    return {
        {"n_components", std::to_string(n_components_)},
        {"algorithm", algorithm_},
        {"fun", fun_},
        {"max_iter", std::to_string(max_iter_)},
        {"tol", std::to_string(tol_)},
        {"random_state", std::to_string(random_state_)}
    };
}

Estimator& FastICA::set_params(const Params& params) {
    if (params.count("n_components")) n_components_ = std::stoi(params.at("n_components"));
    if (params.count("algorithm")) algorithm_ = params.at("algorithm");
    if (params.count("fun")) fun_ = params.at("fun");
    if (params.count("max_iter")) max_iter_ = std::stoi(params.at("max_iter"));
    if (params.count("tol")) tol_ = std::stod(params.at("tol"));
    if (params.count("random_state")) random_state_ = std::stoi(params.at("random_state"));
    return *this;
}

namespace {

MatrixXd permuted_lower(const MatrixXd& input) {
    const int rows = static_cast<int>(input.rows());
    const int cols = static_cast<int>(input.cols());
    const int rank = std::min(rows, cols);
    MatrixXd factor = input;
    std::vector<int> permutation(static_cast<size_t>(rows));
    std::iota(permutation.begin(), permutation.end(), 0);
    for (int column = 0; column < rank; ++column) {
        int pivot = column;
        double best = std::abs(factor(column, column));
        for (int row = column + 1; row < rows; ++row) {
            const double value = std::abs(factor(row, column));
            if (value > best) {
                best = value;
                pivot = row;
            }
        }
        if (pivot != column) {
            factor.row(column).swap(factor.row(pivot));
            std::swap(permutation[static_cast<size_t>(column)], permutation[static_cast<size_t>(pivot)]);
        }
        if (factor(column, column) != 0.0) {
            for (int row = column + 1; row < rows; ++row) {
                factor(row, column) /= factor(column, column);
                for (int next = column + 1; next < cols; ++next) {
                    factor(row, next) -= factor(row, column) * factor(column, next);
                }
            }
        }
    }
    MatrixXd lower = MatrixXd::Zero(rows, rank);
    for (int column = 0; column < rank; ++column) {
        lower(column, column) = 1.0;
        for (int row = column + 1; row < rows; ++row) {
            lower(row, column) = factor(row, column);
        }
    }
    MatrixXd permuted = MatrixXd::Zero(rows, rank);
    for (int row = 0; row < rows; ++row) {
        permuted.row(permutation[static_cast<size_t>(row)]) = lower.row(row);
    }
    return permuted;
}

struct LapackSvd {
    VectorXd singular;
    MatrixXd left;
    MatrixXd vt;
};

LapackSvd lapack_svd(const MatrixXd& input) {
    const int rows = static_cast<int>(input.rows());
    const int cols = static_cast<int>(input.cols());
    const int rank = std::min(rows, cols);
    LapackSvd result;
    result.singular = VectorXd::Zero(rank);
    result.left = MatrixXd::Zero(rows, rank);
    result.vt = MatrixXd::Zero(rank, cols);
#ifdef __APPLE__
    std::vector<double> matrix(static_cast<size_t>(rows * cols));
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < cols; ++column) {
            matrix[static_cast<size_t>(column * rows + row)] = input(row, column);
        }
    }
    std::vector<double> singular(static_cast<size_t>(rank));
    std::vector<double> left(static_cast<size_t>(rows * rank), 0.0);
    std::vector<double> right(static_cast<size_t>(rank * cols), 0.0);
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(8 * std::max(rank, 1)));
    char job = 'S';
    __LAPACK_int m = rows;
    __LAPACK_int n = cols;
    __LAPACK_int lda = std::max(rows, 1);
    __LAPACK_int ldu = std::max(rows, 1);
    __LAPACK_int ldvt = std::max(rank, 1);
    __LAPACK_int info = 0;
    __LAPACK_int lwork = -1;
    double query = 0.0;
    std::vector<double> original = matrix;
    dgesdd_(&job, &m, &n, matrix.data(), &lda, singular.data(), left.data(), &ldu, right.data(), &ldvt, &query,
            &lwork, iwork.data(), &info);
    lwork = static_cast<__LAPACK_int>(query);
    std::vector<double> work(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})));
    dgesdd_(&job, &m, &n, original.data(), &lda, singular.data(), left.data(), &ldu, right.data(), &ldvt, work.data(),
            &lwork, iwork.data(), &info);
    for (int index = 0; index < rank; ++index) {
        result.singular(index) = singular[static_cast<size_t>(index)];
        for (int row = 0; row < rows; ++row) {
            result.left(row, index) = left[static_cast<size_t>(index * rows + row)];
        }
        for (int column = 0; column < cols; ++column) {
            result.vt(index, column) = right[static_cast<size_t>(index + column * rank)];
        }
    }
#else
    Eigen::JacobiSVD<MatrixXd> svd(input, Eigen::ComputeThinU | Eigen::ComputeThinV);
    result.singular = svd.singularValues();
    result.left = svd.matrixU();
    result.vt = svd.matrixV().transpose();
#endif
    return result;
}

MatrixXd thin_q(const MatrixXd& input) {
    const int rows = static_cast<int>(input.rows());
    const int cols = static_cast<int>(input.cols());
    const int rank = std::min(rows, cols);
#ifdef __APPLE__
    std::vector<double> matrix(static_cast<size_t>(rows * cols));
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < cols; ++column) {
            matrix[static_cast<size_t>(column * rows + row)] = input(row, column);
        }
    }
    std::vector<double> tau(static_cast<size_t>(rank));
    __LAPACK_int m = rows;
    __LAPACK_int n = cols;
    __LAPACK_int lda = std::max(rows, 1);
    __LAPACK_int info = 0;
    __LAPACK_int lwork = -1;
    double query = 0.0;
    dgeqrf_(&m, &n, matrix.data(), &lda, tau.data(), &query, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(query);
    std::vector<double> work(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})));
    dgeqrf_(&m, &n, matrix.data(), &lda, tau.data(), work.data(), &lwork, &info);
    __LAPACK_int columns = rank;
    __LAPACK_int reflectors = rank;
    lwork = -1;
    dorgqr_(&m, &columns, &reflectors, matrix.data(), &lda, tau.data(), &query, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(query);
    work.assign(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})), 0.0);
    dorgqr_(&m, &columns, &reflectors, matrix.data(), &lda, tau.data(), work.data(), &lwork, &info);
    MatrixXd basis(rows, rank);
    for (int column = 0; column < rank; ++column) {
        for (int row = 0; row < rows; ++row) {
            basis(row, column) = matrix[static_cast<size_t>(column * rows + row)];
        }
    }
    return basis;
#else
    Eigen::HouseholderQR<MatrixXd> qr(input);
    return qr.householderQ() * MatrixXd::Identity(rows, rank);
#endif
}

void svd_flip(MatrixXd& left, MatrixXd& right, bool use_left) {
    const MatrixXd& basis = use_left ? left : right;
    const int count = use_left ? static_cast<int>(left.cols()) : static_cast<int>(right.rows());
    VectorXd signs(count);
    for (int index = 0; index < count; ++index) {
        int best = 0;
        double magnitude = 0.0;
        const int length = use_left ? static_cast<int>(left.rows()) : static_cast<int>(right.cols());
        for (int entry = 0; entry < length; ++entry) {
            const double value = std::abs(use_left ? left(entry, index) : right(index, entry));
            if (value > magnitude) {
                magnitude = value;
                best = entry;
            }
        }
        const double chosen = use_left ? left(best, index) : right(index, best);
        signs(index) = chosen > 0.0 ? 1.0 : (chosen < 0.0 ? -1.0 : 0.0);
        (void)basis;
    }
    for (int index = 0; index < signs.size(); ++index) {
        left.col(index) *= signs(index);
        right.row(index) *= signs(index);
    }
}

struct SvdParts {
    VectorXd singular;
    MatrixXd vt;
    double unexplained = 0.0;
};

SvdParts factor_svd(const MatrixXd& matrix, int n_components, const std::string& method, int iterated_power,
                    FastIcaStream* stream) {
    SvdParts parts;
    if (method == "lapack") {
        const LapackSvd svd = lapack_svd(matrix);
        const int kept = std::min(n_components, static_cast<int>(svd.singular.size()));
        parts.vt = svd.vt.topRows(kept);
        parts.singular = svd.singular.head(kept);
        parts.unexplained = svd.singular.tail(svd.singular.size() - kept).squaredNorm();
        return parts;
    }
    MatrixXd working = matrix;
    const bool transpose = working.rows() < working.cols();
    if (transpose) {
        working.transposeInPlace();
    }
    const int samples = static_cast<int>(working.rows());
    const int features = static_cast<int>(working.cols());
    const int size = n_components + 10;
    MatrixXd basis(features, size);
    for (int row = 0; row < features; ++row) {
        for (int column = 0; column < size; ++column) {
            basis(row, column) = stream->standard_normal();
        }
    }
    const bool use_lu = iterated_power > 2;
    auto normalize = [&](const MatrixXd& value) { return use_lu ? permuted_lower(value) : thin_q(value); };
    for (int iteration = 0; iteration < iterated_power; ++iteration) {
        basis = normalize(working * basis);
        basis = normalize(working.transpose() * basis);
    }
    basis = thin_q(working * basis);
    const MatrixXd projected = basis.transpose() * working;
    const LapackSvd svd = lapack_svd(projected);
    MatrixXd left = basis * svd.left;
    MatrixXd right = svd.vt;
    svd_flip(left, right, !transpose);
    const int kept = std::min(n_components, static_cast<int>(svd.singular.size()));
    parts.singular = svd.singular.head(kept);
    if (transpose) {
        parts.vt = left.leftCols(kept).transpose();
    } else {
        parts.vt = right.topRows(kept);
    }
    parts.unexplained = matrix.squaredNorm() - parts.singular.squaredNorm();
    return parts;
}

MatrixXd rotate_components(const MatrixXd& components, const std::string& method) {
    const int features = static_cast<int>(components.cols());
    const int count = static_cast<int>(components.rows());
    const MatrixXd loadings = components.transpose();
    MatrixXd rotation = MatrixXd::Identity(count, count);
    double variance = 0.0;
    for (int iteration = 0; iteration < 100; ++iteration) {
        const MatrixXd rotated = loadings * rotation;
        MatrixXd target = rotated.array().cube().matrix();
        if (method == "varimax") {
            for (int column = 0; column < rotated.cols(); ++column) {
                const double scale = rotated.col(column).squaredNorm() / static_cast<double>(features);
                target.col(column) -= scale * rotated.col(column);
            }
        }
        const LapackSvd svd = lapack_svd(loadings.transpose() * target);
        rotation = svd.left * svd.vt;
        const double updated = svd.singular.sum();
        if (variance != 0.0 && updated < variance * (1.0 + 1e-6)) {
            break;
        }
        variance = updated;
    }
    return (loadings * rotation).transpose();
}

}  // namespace

// FactorAnalysis implementation
FactorAnalysis::FactorAnalysis(int n_components, double tol, int max_iter, int random_state, bool has_noise_init,
                               const VectorXd& noise_variance_init, const std::string& svd_method, int iterated_power,
                               const std::string& rotation)
    : n_components_(n_components), tol_(tol), max_iter_(max_iter), random_state_(random_state),
      has_noise_init_(has_noise_init), noise_variance_init_(noise_variance_init), svd_method_(svd_method),
      iterated_power_(iterated_power), rotation_(rotation), loglike_(0.0), fitted_(false) {}

Estimator& FactorAnalysis::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (X.rows() == 0 || X.cols() == 0) {
        throw std::invalid_argument("X cannot be empty");
    }
    if (svd_method_ != "lapack" && svd_method_ != "randomized") {
        throw std::invalid_argument("svd_method must be 'lapack' or 'randomized'");
    }
    if (iterated_power_ < 0) {
        throw std::invalid_argument("iterated_power must be non-negative");
    }
    if (!rotation_.empty() && rotation_ != "varimax" && rotation_ != "quartimax") {
        throw std::invalid_argument("rotation must be 'varimax', 'quartimax', or None");
    }
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    if (n_components_ <= 0) {
        n_components_ = n_features;
    }
    if (n_components_ > n_features) {
        throw std::invalid_argument("n_components cannot be greater than n_features");
    }
    if (has_noise_init_ && noise_variance_init_.size() != n_features) {
        throw std::invalid_argument("noise_variance_init dimension does not match the number of features");
    }

    mean_ = X.colwise().mean();
    MatrixXd centered = X.rowwise() - mean_.transpose();
    const VectorXd variance = centered.array().square().colwise().mean();
    VectorXd psi = has_noise_init_ ? noise_variance_init_ : VectorXd::Ones(n_features);
    const double nsqrt = std::sqrt(static_cast<double>(n_samples));
    const double constant = static_cast<double>(n_features) * std::log(2.0 * 3.14159265358979323846) +
                            static_cast<double>(n_components_);
    constexpr double kSmall = 1e-12;
    FastIcaStream stream(static_cast<uint32_t>(std::max(random_state_, 0)));
    MatrixXd weights = MatrixXd::Zero(n_components_, n_features);
    double previous = -std::numeric_limits<double>::infinity();
    for (int iteration = 0; iteration < max_iter_; ++iteration) {
        const VectorXd sqrt_psi = psi.array().sqrt() + kSmall;
        MatrixXd scaled = centered;
        for (int feature = 0; feature < n_features; ++feature) {
            scaled.col(feature) /= sqrt_psi(feature) * nsqrt;
        }
        const SvdParts parts = factor_svd(scaled, n_components_, svd_method_, iterated_power_, &stream);
        const VectorXd squared = parts.singular.array().square();
        weights = (squared.array() - 1.0).cwiseMax(0.0).sqrt().matrix().asDiagonal() * parts.vt;
        for (int feature = 0; feature < n_features; ++feature) {
            weights.col(feature) *= sqrt_psi(feature);
        }
        double log_likelihood = constant + squared.array().log().sum();
        log_likelihood += parts.unexplained + psi.array().log().sum();
        log_likelihood *= -static_cast<double>(n_samples) / 2.0;
        loglike_ = log_likelihood;
        if (log_likelihood - previous < tol_) {
            break;
        }
        previous = log_likelihood;
        VectorXd explained(n_features);
        for (int feature = 0; feature < n_features; ++feature) {
            explained(feature) = weights.col(feature).squaredNorm();
        }
        psi = (variance - explained).cwiseMax(kSmall);
    }
    if (!rotation_.empty()) {
        weights = rotate_components(weights, rotation_);
    }
    components_ = weights;
    noise_variance_ = psi;
    fitted_ = true;
    return *this;
}

void FactorAnalysis::fit_em_algorithm(const MatrixXd& X) {
    const int n_samples = X.rows();
    const int n_features = X.cols();
    const int k = n_components_;
    const double eps = 1e-6;

    MatrixXd cov = (X.transpose() * X) / static_cast<double>(n_samples);
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(cov);
    VectorXd evals = es.eigenvalues();
    MatrixXd evecs = es.eigenvectors();

    std::vector<int> idx(n_features);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return evals(a) > evals(b); });

    MatrixXd W = MatrixXd::Zero(n_features, k);
    for (int i = 0; i < k; ++i) {
        double val = std::max(evals(idx[i]) - eps, eps);
        W.col(i) = evecs.col(idx[i]) * std::sqrt(val);
    }

    double noise = eps;
    if (n_features > k) {
        double sum = 0.0;
        for (int i = k; i < n_features; ++i) {
            sum += evals(idx[i]);
        }
        noise = sum / static_cast<double>(n_features - k);
    }
    noise = std::max(noise, eps);
    VectorXd psi = VectorXd::Constant(n_features, noise);

    double prev_loglike = -std::numeric_limits<double>::infinity();
    const double kTwoPi = 6.28318530717958647692;

    for (int iter = 0; iter < max_iter_; ++iter) {
        MatrixXd psi_inv = psi.cwiseInverse().asDiagonal();
        MatrixXd M = W.transpose() * psi_inv * W + MatrixXd::Identity(k, k);
        MatrixXd M_inv = M.inverse();

        MatrixXd Ez = X * psi_inv * W * M_inv;
        MatrixXd Ezz = Ez.transpose() * Ez + static_cast<double>(n_samples) * M_inv;

        MatrixXd W_new = (X.transpose() * Ez) * Ezz.inverse();
        MatrixXd S = (X.transpose() * X) / static_cast<double>(n_samples);
        MatrixXd W_EzX = W_new * (Ez.transpose() * X) / static_cast<double>(n_samples);
        VectorXd psi_new = (S - W_EzX).diagonal();
        for (int i = 0; i < psi_new.size(); ++i) {
            psi_new(i) = std::max(psi_new(i), eps);
        }

        MatrixXd cov_new = W_new * W_new.transpose();
        cov_new.diagonal() += psi_new;
        Eigen::SelfAdjointEigenSolver<MatrixXd> es_cov(cov_new);
        VectorXd cov_evals = es_cov.eigenvalues();
        double log_det = 0.0;
        for (int i = 0; i < cov_evals.size(); ++i) {
            log_det += std::log(std::max(cov_evals(i), eps));
        }
        MatrixXd cov_inv = cov_new.ldlt().solve(MatrixXd::Identity(n_features, n_features));
        double trace_term = (cov_inv * S).trace();
        double loglike = -0.5 * static_cast<double>(n_samples) * (n_features * std::log(kTwoPi) + log_det + trace_term);

        if (std::abs(loglike - prev_loglike) < tol_) {
            W = W_new;
            psi = psi_new;
            prev_loglike = loglike;
            break;
        }

        W = W_new;
        psi = psi_new;
        prev_loglike = loglike;
    }

    components_ = W.transpose();
    noise_variance_ = psi;
    loglike_ = prev_loglike;
}

MatrixXd FactorAnalysis::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FactorAnalysis must be fitted before transform");
    }
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd Xc = X.rowwise() - mean_.transpose();
    MatrixXd W = components_.transpose();
    MatrixXd psi_inv = noise_variance_.cwiseInverse().asDiagonal();
    MatrixXd M = W.transpose() * psi_inv * W + MatrixXd::Identity(n_components_, n_components_);
    MatrixXd M_inv = M.inverse();
    return Xc * psi_inv * W * M_inv;
}

VectorXd FactorAnalysis::score_samples(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FactorAnalysis must be fitted before score_samples");
    }
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const int features = static_cast<int>(components_.cols());
    MatrixXd precision;
    if (n_components_ == 0) {
        precision = noise_variance_.cwiseInverse().asDiagonal();
    } else if (n_components_ == features) {
        MatrixXd covariance = components_.transpose() * components_;
        covariance.diagonal() += noise_variance_;
        precision = covariance.inverse();
    } else {
        MatrixXd weighted = components_.array().rowwise() / noise_variance_.transpose().array();
        MatrixXd inner = weighted * components_.transpose();
        inner.diagonal().array() += 1.0;
        precision = components_.transpose() * inner.inverse() * components_;
        for (int row = 0; row < features; ++row) {
            precision.row(row) /= noise_variance_(row);
        }
        for (int column = 0; column < features; ++column) {
            precision.col(column) /= -noise_variance_(column);
        }
        precision.diagonal().array() += noise_variance_.cwiseInverse().array();
    }
    Eigen::LLT<MatrixXd> cholesky(precision);
    double log_det = -std::numeric_limits<double>::infinity();
    if (cholesky.info() == Eigen::Success) {
        log_det = 2.0 * cholesky.matrixL().toDenseMatrix().diagonal().array().log().sum();
    }
    const MatrixXd centered = X.rowwise() - mean_.transpose();
    const MatrixXd solved = centered * precision;
    VectorXd scores(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        scores(row) = -0.5 * centered.row(row).dot(solved.row(row));
        scores(row) -= 0.5 * (static_cast<double>(features) * std::log(2.0 * 3.14159265358979323846) - log_det);
    }
    return scores;
}

MatrixXd FactorAnalysis::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd FactorAnalysis::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FactorAnalysis must be fitted before inverse_transform");
    }
    MatrixXd W = components_.transpose();
    MatrixXd reconstructed = X * W.transpose();
    return reconstructed.rowwise() + mean_.transpose();
}

Params FactorAnalysis::get_params() const {
    return {
        {"n_components", std::to_string(n_components_)},
        {"tol", std::to_string(tol_)},
        {"max_iter", std::to_string(max_iter_)},
        {"random_state", std::to_string(random_state_)}
    };
}

Estimator& FactorAnalysis::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// TSNE implementation
TSNE::TSNE(int n_components, double perplexity, double early_exaggeration, double learning_rate, int max_iter,
           int random_state, const std::string& method, double angle, const std::string& metric,
           const std::map<std::string, double>& metric_params, const std::string& init, double min_grad_norm,
           int n_iter_without_progress, bool has_init_embedding, const MatrixXd& init_embedding)
    : n_components_(n_components), perplexity_(perplexity), early_exaggeration_(early_exaggeration),
      learning_rate_(learning_rate), max_iter_(max_iter), random_state_(random_state), method_(method), angle_(angle),
      metric_(metric), metric_params_(metric_params), init_(init), min_grad_norm_(min_grad_norm),
      n_iter_without_progress_(n_iter_without_progress), has_init_embedding_(has_init_embedding),
      init_embedding_(init_embedding), fitted_(false) {}

double TSNE::pair_distance(const MatrixXd& X, int left, int right) const {
    if (metric_ == "precomputed") {
        return X(left, right);
    }
    double minkowski_p = 2.0;
    const auto parameter = metric_params_.find("p");
    if (parameter != metric_params_.end()) {
        minkowski_p = parameter->second;
    }
    if (metric_ == "euclidean" || (metric_ == "minkowski" && minkowski_p == 2.0)) {
        double squared = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            const double delta = X(left, feature) - X(right, feature);
            squared += delta * delta;
        }
        return squared;
    }
    if (metric_ == "manhattan" || (metric_ == "minkowski" && minkowski_p == 1.0)) {
        double total = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            total += std::abs(X(left, feature) - X(right, feature));
        }
        return total;
    }
    if (metric_ == "chebyshev" || metric_ == "minkowski" && std::isinf(minkowski_p)) {
        double largest = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            largest = std::max(largest, std::abs(X(left, feature) - X(right, feature)));
        }
        return largest;
    }
    if (metric_ == "cosine") {
        double dot = 0.0;
        double left_norm = 0.0;
        double right_norm = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            dot += X(left, feature) * X(right, feature);
            left_norm += X(left, feature) * X(left, feature);
            right_norm += X(right, feature) * X(right, feature);
        }
        if (left_norm == 0.0 || right_norm == 0.0) {
            return 0.0;
        }
        return 1.0 - dot / std::sqrt(left_norm * right_norm);
    }
    if (metric_ == "minkowski") {
        double total = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            total += std::pow(std::abs(X(left, feature) - X(right, feature)), minkowski_p);
        }
        return std::pow(total, 1.0 / minkowski_p);
    }
    throw std::invalid_argument("metric must be euclidean, minkowski, manhattan, chebyshev, cosine, or precomputed");
}

Estimator& TSNE::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    (void)y;
    const int n_samples = static_cast<int>(X.rows());
    if (n_components_ < 1) {
        throw std::invalid_argument("n_components must be at least 1");
    }
    if (!(perplexity_ > 0.0) || perplexity_ >= static_cast<double>(n_samples)) {
        throw std::invalid_argument("perplexity must be positive and less than the number of samples");
    }
    if (method_ != "exact" && method_ != "barnes_hut") {
        throw std::invalid_argument("method must be 'barnes_hut' or 'exact'");
    }
    if (angle_ < 0.0 || angle_ > 1.0) {
        throw std::invalid_argument("angle must be between 0 and 1");
    }
    if (method_ == "barnes_hut" && n_components_ > 3) {
        throw std::invalid_argument("n_components must be less than 4 for method='barnes_hut'");
    }
    if (init_ != "pca" && init_ != "random") {
        throw std::invalid_argument("init must be 'pca' or 'random'");
    }

    std::vector<double> joint;
    if (method_ == "exact") {
        joint = joint_probabilities(X);
    }
    embedding_ = MatrixXd::Zero(n_samples, n_components_);
    if (has_init_embedding_) {
        if (init_embedding_.rows() != n_samples || init_embedding_.cols() != n_components_) {
            throw std::invalid_argument("init embedding must have shape (n_samples, n_components)");
        }
        embedding_ = init_embedding_;
    } else if (init_ == "random") {
        uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
        lapack_detail::NumpyStream stream(seed);
        for (int row = 0; row < n_samples; ++row) {
            for (int component = 0; component < n_components_; ++component) {
                embedding_(row, component) = 1e-4 * stream.standard_normal();
            }
        }
    } else {
    VectorXd mean = VectorXd::Zero(X.cols());
    for (int row = 0; row < n_samples; ++row) {
        mean += X.row(row).transpose();
    }
    if (n_samples > 0) {
        mean /= static_cast<double>(n_samples);
    }
    const MatrixXd centered = X.rowwise() - mean.transpose();
    Eigen::BDCSVD<MatrixXd> svd(centered, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int components = std::min(n_components_, static_cast<int>(svd.singularValues().size()));
    MatrixXd scores = svd.matrixU().leftCols(components) * svd.singularValues().head(components).asDiagonal();
    for (int component = 0; component < components; ++component) {
        int pivot = 0;
        double largest = std::abs(svd.matrixV()(0, component));
        for (int feature = 1; feature < svd.matrixV().rows(); ++feature) {
            const double magnitude = std::abs(svd.matrixV()(feature, component));
            if (magnitude > largest) {
                largest = magnitude;
                pivot = feature;
            }
        }
        if (svd.matrixV()(pivot, component) < 0.0) {
            scores.col(component) *= -1.0;
        }
    }
    std::vector<float> first_column(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        first_column[static_cast<size_t>(row)] = static_cast<float>(scores(row, 0));
    }
    double column_sum = 0.0;
    for (float value : first_column) {
        column_sum += static_cast<double>(value);
    }
    const double column_mean = column_sum / static_cast<double>(n_samples);
    double variance = 0.0;
    for (float value : first_column) {
        const double delta = static_cast<double>(value) - column_mean;
        variance += delta * delta;
    }
    const double deviation = std::sqrt(variance / static_cast<double>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < components; ++component) {
            const double coordinate = static_cast<double>(static_cast<float>(scores(row, component)));
            embedding_(row, component) = static_cast<double>(static_cast<float>(coordinate / deviation * 1e-4));
        }
    }
    }

    if (method_ == "exact") {
        gradient_descent(joint, n_samples);
    } else {
        barnes_hut_descent(X);
    }
    fitted_ = true;
    return *this;
}

MatrixXd TSNE::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TSNE must be fitted before transform");
    }
    return embedding_;
}

MatrixXd TSNE::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return embedding_;
}

MatrixXd TSNE::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("TSNE does not support inverse_transform");
}

std::vector<double> TSNE::joint_probabilities(const MatrixXd& X) const {
    const int n_samples = static_cast<int>(X.rows());
    const double machine_eps = std::numeric_limits<double>::epsilon();
    std::vector<float> squared(static_cast<size_t>(n_samples * n_samples), 0.0f);
    for (int left = 0; left < n_samples; ++left) {
        for (int right = left + 1; right < n_samples; ++right) {
            const float distance = static_cast<float>(pair_distance(X, left, right));
            squared[static_cast<size_t>(left * n_samples + right)] = distance;
            squared[static_cast<size_t>(right * n_samples + left)] = distance;
        }
    }
    const double desired_entropy = std::log(perplexity_);
    std::vector<double> conditional(static_cast<size_t>(n_samples * n_samples), 0.0);
    for (int sample = 0; sample < n_samples; ++sample) {
        double beta_min = -std::numeric_limits<double>::infinity();
        double beta_max = std::numeric_limits<double>::infinity();
        double beta = 1.0;
        for (int step = 0; step < 100; ++step) {
            double sum_probabilities = 0.0;
            for (int neighbor = 0; neighbor < n_samples; ++neighbor) {
                if (neighbor == sample) {
                    continue;
                }
                const double probability = std::exp(
                    -static_cast<double>(squared[static_cast<size_t>(sample * n_samples + neighbor)]) * beta);
                conditional[static_cast<size_t>(sample * n_samples + neighbor)] = probability;
                sum_probabilities += probability;
            }
            if (sum_probabilities == 0.0) {
                sum_probabilities = 1e-8;
            }
            double sum_distance = 0.0;
            for (int neighbor = 0; neighbor < n_samples; ++neighbor) {
                conditional[static_cast<size_t>(sample * n_samples + neighbor)] /= sum_probabilities;
                sum_distance += static_cast<double>(squared[static_cast<size_t>(sample * n_samples + neighbor)]) *
                                conditional[static_cast<size_t>(sample * n_samples + neighbor)];
            }
            const double entropy = std::log(sum_probabilities) + beta * sum_distance;
            const double entropy_diff = entropy - desired_entropy;
            if (std::abs(entropy_diff) <= 1e-5) {
                break;
            }
            if (entropy_diff > 0.0) {
                beta_min = beta;
                beta = std::isinf(beta_max) ? beta * 2.0 : (beta + beta_max) / 2.0;
            } else {
                beta_max = beta;
                beta = std::isinf(beta_min) ? beta / 2.0 : (beta + beta_min) / 2.0;
            }
        }
    }
    double sum_joint = 0.0;
    for (int left = 0; left < n_samples; ++left) {
        for (int right = 0; right < n_samples; ++right) {
            sum_joint += conditional[static_cast<size_t>(left * n_samples + right)] +
                         conditional[static_cast<size_t>(right * n_samples + left)];
        }
    }
    sum_joint = std::max(sum_joint, machine_eps);
    std::vector<double> joint(static_cast<size_t>(n_samples * (n_samples - 1) / 2));
    int cursor = 0;
    for (int left = 0; left < n_samples; ++left) {
        for (int right = left + 1; right < n_samples; ++right) {
            const double symmetric = conditional[static_cast<size_t>(left * n_samples + right)] +
                                     conditional[static_cast<size_t>(right * n_samples + left)];
            joint[static_cast<size_t>(cursor++)] = std::max(symmetric / sum_joint, machine_eps);
        }
    }
    return joint;
}

#pragma clang fp contract(off)
void TSNE::gradient_descent(std::vector<double>& joint, int n_samples) {
    const int pairs = n_samples * (n_samples - 1) / 2;
    const int width = n_components_;
    const double machine_eps = std::numeric_limits<double>::epsilon();
    const double degrees = std::max(width - 1, 1);
    const double power = (degrees + 1.0) / -2.0;
    const double gradient_scale = 2.0 * (degrees + 1.0) / degrees;
    std::vector<float> position(static_cast<size_t>(n_samples * width));
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < width; ++component) {
            position[static_cast<size_t>(row * width + component)] = static_cast<float>(embedding_(row, component));
        }
    }
    auto descend = [&](int start, int stop, double momentum, int patience) {
#pragma clang fp contract(off)
        std::vector<double> update(position.size(), 0.0);
        std::vector<float> gains(position.size(), 1.0f);
        double best_error = std::numeric_limits<double>::max();
        int best_iter = start;
        int last = start;
        for (int iteration = start; iteration < stop; ++iteration) {
            last = iteration;
            const bool check = ((iteration + 1) % 50 == 0) || iteration == stop - 1;
            std::vector<double> distance(static_cast<size_t>(pairs));
            int cursor = 0;
            for (int left = 0; left < n_samples; ++left) {
                for (int right = left + 1; right < n_samples; ++right) {
                    float squared = 0.0f;
                    for (int component = 0; component < width; ++component) {
                        const float delta = position[static_cast<size_t>(left * width + component)] -
                                            position[static_cast<size_t>(right * width + component)];
                        squared += delta * delta;
                    }
                    double value = static_cast<double>(squared) / degrees + 1.0;
                    value = std::pow(value, power);
                    distance[static_cast<size_t>(cursor++)] = value;
                }
            }
            double distance_sum = 0.0;
            for (double value : distance) {
                distance_sum += value;
            }
            std::vector<double> low_dim(static_cast<size_t>(pairs));
            for (int index = 0; index < pairs; ++index) {
                low_dim[static_cast<size_t>(index)] = std::max(distance[static_cast<size_t>(index)] / (2.0 * distance_sum), machine_eps);
            }
            std::vector<float> gradient(position.size(), 0.0f);
            std::vector<double> affinity(static_cast<size_t>(n_samples * n_samples), 0.0);
            cursor = 0;
            for (int left = 0; left < n_samples; ++left) {
                for (int right = left + 1; right < n_samples; ++right) {
                    const double value = (joint[static_cast<size_t>(cursor)] - low_dim[static_cast<size_t>(cursor)]) *
                                         distance[static_cast<size_t>(cursor)];
                    affinity[static_cast<size_t>(left * n_samples + right)] = value;
                    affinity[static_cast<size_t>(right * n_samples + left)] = value;
                    ++cursor;
                }
            }
            for (int row = 0; row < n_samples; ++row) {
                for (int component = 0; component < width; ++component) {
                    double component_gradient = 0.0;
                    const float here = position[static_cast<size_t>(row * width + component)];
                    for (int other = 0; other < n_samples; ++other) {
                        const float difference = here - position[static_cast<size_t>(other * width + component)];
                        component_gradient += affinity[static_cast<size_t>(row * n_samples + other)] * static_cast<double>(difference);
                    }
                    gradient[static_cast<size_t>(row * width + component)] =
                        static_cast<float>(component_gradient) * static_cast<float>(gradient_scale);
                }
            }
            double error = 0.0;
            if (check) {
                for (int index = 0; index < pairs; ++index) {
                    error += joint[static_cast<size_t>(index)] *
                             std::log(std::max(joint[static_cast<size_t>(index)], machine_eps) / low_dim[static_cast<size_t>(index)]);
                }
                error *= 2.0;
            }
            double gradient_norm = 0.0;
            for (size_t index = 0; index < gradient.size(); ++index) {
                float gain = gains[index];
                if (update[index] * gradient[index] < 0.0) {
                    gain += 0.2f;
                } else {
                    gain *= 0.8f;
                }
                gain = std::max(gain, 0.01f);
                gains[index] = gain;
                const float gained = gradient[index] * gain;
                update[index] = momentum * update[index] - learning_rate_ * static_cast<double>(gained);
                position[index] = static_cast<float>(static_cast<double>(position[index]) + update[index]);
                gradient_norm += static_cast<double>(gained) * static_cast<double>(gained);
            }
            if (!check) {
                continue;
            }
            gradient_norm = std::sqrt(gradient_norm);
            if (error < best_error) {
                best_error = error;
                best_iter = iteration;
            } else if (iteration - best_iter > patience) {
                return iteration;
            }
            if (gradient_norm <= min_grad_norm_) {
                return iteration;
            }
        }
        return last;
    };
    for (double& probability : joint) {
        probability *= early_exaggeration_;
    }
    const int explored = descend(0, std::min(max_iter_, 250), 0.5, 250);
    for (double& probability : joint) {
        probability /= early_exaggeration_;
    }
    const int remaining = max_iter_ - 250;
    const int progress_patience = n_iter_without_progress_ < 0 ? max_iter_ + 1 : n_iter_without_progress_;
    if (explored < 250 || remaining > 0) {
        descend(explored + 1, max_iter_, 0.8, progress_patience);
    }
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < width; ++component) {
            embedding_(row, component) = static_cast<double>(position[static_cast<size_t>(row * width + component)]);
        }
    }
}

namespace {

struct QuadCell {
    int64_t parent = -1;
    int64_t children[8];
    int64_t cell_id = 0;
    int64_t point_index = -1;
    bool is_leaf = true;
    float squared_max_width = 0.0f;
    int64_t depth = 0;
    int64_t cumulative_size = 0;
    float center[3] = {};
    float barycenter[3] = {};
    float min_bounds[3] = {};
    float max_bounds[3] = {};

    QuadCell() {
        for (int child = 0; child < 8; ++child) {
            children[child] = -1;
        }
    }
};

struct QuadTree {
    int n_dimensions = 2;
    int n_children = 4;
    int64_t cell_count = 0;
    int64_t n_points = 0;
    std::vector<QuadCell> cells;
};

void init_quad_cell(QuadCell& cell, int64_t parent, int64_t depth, int n_children) {
    cell.parent = parent;
    cell.is_leaf = true;
    cell.depth = depth;
    cell.squared_max_width = 0.0f;
    cell.cumulative_size = 0;
    for (int child = 0; child < n_children; ++child) {
        cell.children[child] = -1;
    }
}

int64_t select_quad_child(const QuadTree& tree, const float* point, const QuadCell& cell) {
    int64_t slot = 0;
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        slot *= 2;
        if (point[axis] >= cell.center[axis]) {
            slot += 1;
        }
    }
    return cell.children[slot];
}

bool quad_duplicate(const QuadTree& tree, const float* left, const float* right) {
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        if (std::fabs(left[axis] - right[axis]) > 1e-6f) {
            return false;
        }
    }
    return true;
}

int64_t insert_quad_child(QuadTree& tree, const float* point, int64_t parent_id, int64_t point_index, int64_t size) {
    if (tree.cell_count + 1 > static_cast<int64_t>(tree.cells.size())) {
        tree.cells.resize(tree.cells.size() * 2);
    }
    const int64_t cell_id = tree.cell_count++;
    QuadCell& parent = tree.cells[static_cast<size_t>(parent_id)];
    QuadCell& child = tree.cells[static_cast<size_t>(cell_id)];
    init_quad_cell(child, parent_id, parent.depth + 1, tree.n_children);
    child.cell_id = cell_id;
    parent.is_leaf = false;
    parent.point_index = -1;
    int slot = 0;
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        slot *= 2;
        if (point[axis] >= parent.center[axis]) {
            slot += 1;
            child.min_bounds[axis] = parent.center[axis];
            child.max_bounds[axis] = parent.max_bounds[axis];
        } else {
            child.min_bounds[axis] = parent.min_bounds[axis];
            child.max_bounds[axis] = parent.center[axis];
        }
        child.center[axis] = (child.min_bounds[axis] + child.max_bounds[axis]) / 2.0f;
        const float width = child.max_bounds[axis] - child.min_bounds[axis];
        child.barycenter[axis] = point[axis];
        child.squared_max_width = std::max(child.squared_max_width, width * width);
    }
    child.point_index = point_index;
    child.cumulative_size = size;
    parent.children[slot] = child.cell_id;
    return cell_id;
}

int64_t insert_quad_point(QuadTree& tree, const float* point, int64_t point_index, int64_t cell_id) {
    QuadCell& cell = tree.cells[static_cast<size_t>(cell_id)];
    if (cell.cumulative_size == 0) {
        cell.cumulative_size = 1;
        tree.n_points += 1;
        for (int axis = 0; axis < tree.n_dimensions; ++axis) {
            cell.barycenter[axis] = point[axis];
        }
        cell.point_index = point_index;
        return cell_id;
    }
    if (!cell.is_leaf) {
        const int64_t count = cell.cumulative_size;
        for (int axis = 0; axis < tree.n_dimensions; ++axis) {
            cell.barycenter[axis] = (static_cast<float>(count) * cell.barycenter[axis] + point[axis]) /
                                    static_cast<float>(count + 1);
        }
        cell.cumulative_size += 1;
        const int64_t selected = select_quad_child(tree, point, cell);
        if (selected == -1) {
            tree.n_points += 1;
            return insert_quad_child(tree, point, cell_id, point_index, 1);
        }
        return insert_quad_point(tree, point, point_index, selected);
    }
    if (quad_duplicate(tree, point, cell.barycenter)) {
        cell.cumulative_size += 1;
        tree.n_points += 1;
        return cell_id;
    }
    float previous[3] = {};
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        previous[axis] = cell.barycenter[axis];
    }
    const int64_t previous_index = cell.point_index;
    const int64_t previous_size = cell.cumulative_size;
    insert_quad_child(tree, previous, cell_id, previous_index, previous_size);
    return insert_quad_point(tree, point, point_index, cell_id);
}

void build_quad_tree(QuadTree& tree, const std::vector<float>& position, int n_samples) {
    tree.n_children = 1 << tree.n_dimensions;
    tree.cells.assign(100, QuadCell{});
    tree.cell_count = 0;
    tree.n_points = 0;
    float minimum[3] = {};
    float maximum[3] = {};
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        minimum[axis] = position[static_cast<size_t>(axis)];
        maximum[axis] = position[static_cast<size_t>(axis)];
    }
    for (int row = 0; row < n_samples; ++row) {
        for (int axis = 0; axis < tree.n_dimensions; ++axis) {
            const float value = position[static_cast<size_t>(row * tree.n_dimensions + axis)];
            minimum[axis] = std::min(minimum[axis], value);
            maximum[axis] = std::max(maximum[axis], value);
        }
    }
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        const double high = static_cast<double>(maximum[axis]);
        const double sign = high > 0.0 ? 1.0 : (high < 0.0 ? -1.0 : 0.0);
        maximum[axis] = static_cast<float>(std::max(high * (1.0 + 1e-3 * sign), high + 1e-3));
    }
    QuadCell& root = tree.cells[0];
    init_quad_cell(root, -1, 0, tree.n_children);
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        root.min_bounds[axis] = minimum[axis];
        root.max_bounds[axis] = maximum[axis];
        root.center[axis] = (maximum[axis] + minimum[axis]) / 2.0f;
        const float width = maximum[axis] - minimum[axis];
        root.squared_max_width = std::max(root.squared_max_width, width * width);
    }
    root.cell_id = 0;
    tree.cell_count = 1;
    for (int row = 0; row < n_samples; ++row) {
        float point[3] = {};
        for (int axis = 0; axis < tree.n_dimensions; ++axis) {
            point[axis] = position[static_cast<size_t>(row * tree.n_dimensions + axis)];
        }
        insert_quad_point(tree, point, row, 0);
    }
}

long summarize_quad_tree(const QuadTree& tree, const float* point, std::vector<float>& summary, float squared_theta,
                         int64_t cell_id, long index) {
    const QuadCell& cell = tree.cells[static_cast<size_t>(cell_id)];
    const int dimensions = tree.n_dimensions;
    const long distance_index = index + dimensions;
    if (static_cast<size_t>(distance_index + 2) > summary.size()) {
        summary.resize(static_cast<size_t>(distance_index + 2));
    }
    summary[static_cast<size_t>(distance_index)] = 0.0f;
    bool duplicate = true;
    for (int axis = 0; axis < dimensions; ++axis) {
        const float delta = point[axis] - cell.barycenter[axis];
        summary[static_cast<size_t>(index + axis)] = delta;
        summary[static_cast<size_t>(distance_index)] += delta * delta;
        duplicate = duplicate && std::fabs(delta) <= 1e-6f;
    }
    if (duplicate && cell.is_leaf) {
        return index;
    }
    const float distance = summary[static_cast<size_t>(distance_index)];
    if (cell.is_leaf || (cell.squared_max_width / distance) < squared_theta) {
        summary[static_cast<size_t>(distance_index + 1)] = static_cast<float>(cell.cumulative_size);
        return index + dimensions + 2;
    }
    for (int child = 0; child < tree.n_children; ++child) {
        const int64_t child_id = cell.children[child];
        if (child_id != -1) {
            index = summarize_quad_tree(tree, point, summary, squared_theta, child_id, index);
        }
    }
    return index;
}

struct NeighborJoint {
    std::vector<double> values;
    std::vector<int> indices;
    std::vector<int> indptr;
};

NeighborJoint neighbor_joint(const MatrixXd& X, double perplexity,
                             const std::function<double(int, int)>& distance_of) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_neighbors = std::min(n_samples - 1, static_cast<int>(3.0 * perplexity + 1.0));
    const int fetched = n_neighbors + 1;
    std::vector<float> squared(static_cast<size_t>(n_samples * n_neighbors));
    std::vector<int> neighbor_index(static_cast<size_t>(n_samples * n_neighbors));
    for (int row = 0; row < n_samples; ++row) {
        std::vector<std::pair<double, int>> distances;
        distances.reserve(static_cast<size_t>(n_samples));
        for (int other = 0; other < n_samples; ++other) {
            distances.emplace_back(distance_of(row, other), other);
        }
        std::partial_sort(distances.begin(), distances.begin() + fetched, distances.end(),
                          [](const std::pair<double, int>& left, const std::pair<double, int>& right) {
                              return left.first < right.first;
                          });
        std::vector<std::pair<double, int>> kept;
        kept.reserve(static_cast<size_t>(n_neighbors));
        bool dropped_self = false;
        for (int neighbor = 0; neighbor < fetched; ++neighbor) {
            if (!dropped_self && distances[static_cast<size_t>(neighbor)].second == row) {
                dropped_self = true;
                continue;
            }
            kept.push_back(distances[static_cast<size_t>(neighbor)]);
        }
        if (!dropped_self) {
            kept.erase(kept.begin());
        }
        std::sort(kept.begin(), kept.end(),
                  [](const std::pair<double, int>& left, const std::pair<double, int>& right) {
                      return left.second < right.second;
                  });
        for (int neighbor = 0; neighbor < n_neighbors; ++neighbor) {
            const double distance = kept[static_cast<size_t>(neighbor)].first;
            squared[static_cast<size_t>(row * n_neighbors + neighbor)] = static_cast<float>(distance);
            neighbor_index[static_cast<size_t>(row * n_neighbors + neighbor)] = kept[static_cast<size_t>(neighbor)].second;
        }
    }

    const double desired_entropy = std::log(perplexity);
    std::vector<double> conditional(squared.size(), 0.0);
    for (int row = 0; row < n_samples; ++row) {
        double beta_min = -std::numeric_limits<double>::infinity();
        double beta_max = std::numeric_limits<double>::infinity();
        double beta = 1.0;
        for (int step = 0; step < 100; ++step) {
            double sum_probabilities = 0.0;
            for (int neighbor = 0; neighbor < n_neighbors; ++neighbor) {
                const double probability = std::exp(
                    -static_cast<double>(squared[static_cast<size_t>(row * n_neighbors + neighbor)]) * beta);
                conditional[static_cast<size_t>(row * n_neighbors + neighbor)] = probability;
                sum_probabilities += probability;
            }
            if (sum_probabilities == 0.0) {
                sum_probabilities = 1e-8;
            }
            double sum_distance = 0.0;
            for (int neighbor = 0; neighbor < n_neighbors; ++neighbor) {
                conditional[static_cast<size_t>(row * n_neighbors + neighbor)] /= sum_probabilities;
                sum_distance += static_cast<double>(squared[static_cast<size_t>(row * n_neighbors + neighbor)]) *
                                conditional[static_cast<size_t>(row * n_neighbors + neighbor)];
            }
            const double entropy = std::log(sum_probabilities) + beta * sum_distance;
            const double entropy_diff = entropy - desired_entropy;
            if (std::abs(entropy_diff) <= 1e-5) {
                break;
            }
            if (entropy_diff > 0.0) {
                beta_min = beta;
                beta = std::isinf(beta_max) ? beta * 2.0 : (beta + beta_max) / 2.0;
            } else {
                beta_max = beta;
                beta = std::isinf(beta_min) ? beta / 2.0 : (beta + beta_min) / 2.0;
            }
        }
    }

    std::vector<std::map<int, double>> rows(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        for (int neighbor = 0; neighbor < n_neighbors; ++neighbor) {
            const int other = neighbor_index[static_cast<size_t>(row * n_neighbors + neighbor)];
            const double probability = conditional[static_cast<size_t>(row * n_neighbors + neighbor)];
            rows[static_cast<size_t>(row)][other] += probability;
            rows[static_cast<size_t>(other)][row] += probability;
        }
    }
    double sum_joint = 0.0;
    for (const std::map<int, double>& row : rows) {
        for (const auto& entry : row) {
            sum_joint += entry.second;
        }
    }
    sum_joint = std::max(sum_joint, std::numeric_limits<double>::epsilon());
    NeighborJoint joint;
    joint.indptr.push_back(0);
    for (int row = 0; row < n_samples; ++row) {
        for (const auto& entry : rows[static_cast<size_t>(row)]) {
            joint.indices.push_back(entry.first);
            joint.values.push_back(entry.second / sum_joint);
        }
        joint.indptr.push_back(static_cast<int>(joint.values.size()));
    }
    return joint;
}

float barnes_hut_gradient(const std::vector<float>& position, const NeighborJoint& joint, int n_samples, int width,
                          double degrees, float theta, bool compute_error, std::vector<float>& gradient) {
    QuadTree tree;
    tree.n_dimensions = width;
    build_quad_tree(tree, position, n_samples);
    const int offset = width + 2;
    const float float_degrees = static_cast<float>(degrees);
    const float exponent = static_cast<float>((degrees + 1.0) / 2.0);
    const float squared_theta = theta * theta;
    double sum_q = 0.0;
    std::vector<float> negative(static_cast<size_t>(n_samples * width), 0.0f);
    std::vector<float> summary;
    summary.reserve(static_cast<size_t>(n_samples * offset));
    for (int row = 0; row < n_samples; ++row) {
        float query[3] = {};
        for (int axis = 0; axis < width; ++axis) {
            query[axis] = position[static_cast<size_t>(row * width + axis)];
        }
        const long written = summarize_quad_tree(tree, query, summary, squared_theta, 0, 0);
        const long groups = written / offset;
        float force[3] = {};
        for (long group = 0; group < groups; ++group) {
            const float* record = summary.data() + group * offset;
            const float distance = record[width];
            const float size = record[width + 1];
            float attraction = float_degrees / (float_degrees + distance);
            if (degrees != 1.0) {
                attraction = std::pow(attraction, exponent);
            }
            sum_q += static_cast<double>(size * attraction);
            const float weight = size * attraction * attraction;
            for (int axis = 0; axis < width; ++axis) {
                force[axis] += weight * record[axis];
            }
        }
        for (int axis = 0; axis < width; ++axis) {
            negative[static_cast<size_t>(row * width + axis)] = force[axis];
        }
    }
    sum_q = std::max(sum_q, std::numeric_limits<double>::epsilon());

    const float tiny = std::numeric_limits<float>::min();
    float error = 0.0f;
    std::vector<float> positive(static_cast<size_t>(n_samples * width), 0.0f);
    for (int row = 0; row < n_samples; ++row) {
        for (int cursor = joint.indptr[static_cast<size_t>(row)]; cursor < joint.indptr[static_cast<size_t>(row + 1)];
             ++cursor) {
            const int other = joint.indices[static_cast<size_t>(cursor)];
            const float probability = static_cast<float>(joint.values[static_cast<size_t>(cursor)]);
            float delta[3] = {};
            float distance = 0.0f;
            for (int axis = 0; axis < width; ++axis) {
                delta[axis] = position[static_cast<size_t>(row * width + axis)] -
                              position[static_cast<size_t>(other * width + axis)];
                distance += delta[axis] * delta[axis];
            }
            float affinity = float_degrees / (float_degrees + distance);
            if (degrees != 1.0) {
                affinity = std::pow(affinity, exponent);
            }
            const float weighted = probability * affinity;
            if (compute_error) {
                const float normalized = static_cast<float>(static_cast<double>(affinity) / sum_q);
                const double numerator = std::max(probability, tiny);
                const double denominator = std::max(normalized, tiny);
                error += static_cast<float>(static_cast<double>(probability) * std::log(numerator / denominator));
            }
            for (int axis = 0; axis < width; ++axis) {
                positive[static_cast<size_t>(row * width + axis)] += weighted * delta[axis];
            }
        }
    }
    const float scale = static_cast<float>(2.0 * (degrees + 1.0) / degrees);
    for (int row = 0; row < n_samples; ++row) {
        for (int axis = 0; axis < width; ++axis) {
            const size_t index = static_cast<size_t>(row * width + axis);
            const float force = positive[index] - static_cast<float>(static_cast<double>(negative[index]) / sum_q);
            gradient[index] = force * scale;
        }
    }
    return error;
}

}  // namespace

void TSNE::barnes_hut_descent(const MatrixXd& X) {
    const int n_samples = static_cast<int>(X.rows());
    const int width = n_components_;
    const double degrees = std::max(width - 1, 1);
    const float theta = static_cast<float>(angle_);
    NeighborJoint joint = neighbor_joint(X, perplexity_, [&](int left, int right) { return pair_distance(X, left, right); });
    std::vector<float> position(static_cast<size_t>(n_samples * width));
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < width; ++component) {
            position[static_cast<size_t>(row * width + component)] = static_cast<float>(embedding_(row, component));
        }
    }
    auto descend = [&](int start, int stop, double momentum, int patience) {
        std::vector<double> update(position.size(), 0.0);
        std::vector<float> gains(position.size(), 1.0f);
        double best_error = std::numeric_limits<double>::max();
        int best_iter = start;
        int last = start;
        for (int iteration = start; iteration < stop; ++iteration) {
            last = iteration;
            const bool check = ((iteration + 1) % 50 == 0) || iteration == stop - 1;
            std::vector<float> gradient(position.size(), 0.0f);
            const float error = barnes_hut_gradient(position, joint, n_samples, width, degrees, theta, check, gradient);
            double gradient_norm = 0.0;
            for (size_t index = 0; index < gradient.size(); ++index) {
                float gain = gains[index];
                if (update[index] * gradient[index] < 0.0) {
                    gain += 0.2f;
                } else {
                    gain *= 0.8f;
                }
                gain = std::max(gain, 0.01f);
                gains[index] = gain;
                const float gained = gradient[index] * gain;
                update[index] = momentum * update[index] - learning_rate_ * static_cast<double>(gained);
                position[index] = static_cast<float>(static_cast<double>(position[index]) + update[index]);
                gradient_norm += static_cast<double>(gained) * static_cast<double>(gained);
            }
            if (!check) {
                continue;
            }
            gradient_norm = std::sqrt(gradient_norm);
            if (static_cast<double>(error) < best_error) {
                best_error = static_cast<double>(error);
                best_iter = iteration;
            } else if (iteration - best_iter > patience) {
                return iteration;
            }
            if (gradient_norm <= min_grad_norm_) {
                return iteration;
            }
        }
        return last;
    };
    for (double& probability : joint.values) {
        probability *= early_exaggeration_;
    }
    const int explored = descend(0, std::min(max_iter_, 250), 0.5, 250);
    for (double& probability : joint.values) {
        probability /= early_exaggeration_;
    }
    const int remaining = max_iter_ - 250;
    const int progress_patience = n_iter_without_progress_ < 0 ? max_iter_ + 1 : n_iter_without_progress_;
    if (explored < 250 || remaining > 0) {
        descend(explored + 1, max_iter_, 0.8, progress_patience);
    }
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < width; ++component) {
            embedding_(row, component) = static_cast<double>(position[static_cast<size_t>(row * width + component)]);
        }
    }
}

Params TSNE::get_params() const {
    return {
        {"n_components", std::to_string(n_components_)},
        {"perplexity", std::to_string(perplexity_)},
        {"early_exaggeration", std::to_string(early_exaggeration_)},
        {"learning_rate", std::to_string(learning_rate_)},
        {"max_iter", std::to_string(max_iter_)},
        {"random_state", std::to_string(random_state_)},
        {"method", method_},
        {"angle", std::to_string(angle_)},
        {"metric", metric_},
        {"init", init_},
        {"min_grad_norm", std::to_string(min_grad_norm_)},
        {"n_iter_without_progress", std::to_string(n_iter_without_progress_)}
    };
}

Estimator& TSNE::set_params(const Params& params) {
    if (params.count("n_components")) n_components_ = std::stoi(params.at("n_components"));
    if (params.count("perplexity")) perplexity_ = std::stod(params.at("perplexity"));
    if (params.count("early_exaggeration")) early_exaggeration_ = std::stod(params.at("early_exaggeration"));
    if (params.count("learning_rate")) learning_rate_ = std::stod(params.at("learning_rate"));
    if (params.count("max_iter")) max_iter_ = std::stoi(params.at("max_iter"));
    if (params.count("random_state")) random_state_ = std::stoi(params.at("random_state"));
    if (params.count("method")) method_ = params.at("method");
    if (params.count("angle")) angle_ = std::stod(params.at("angle"));
    metric_ = utils::get_param_string(params, "metric", metric_);
    init_ = utils::get_param_string(params, "init", init_);
    min_grad_norm_ = utils::get_param_double(params, "min_grad_norm", min_grad_norm_);
    n_iter_without_progress_ = utils::get_param_int(params, "n_iter_without_progress", n_iter_without_progress_);
    return *this;
}

} // namespace decomposition
} // namespace ingenuityml
