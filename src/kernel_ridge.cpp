#include "ingenuityml/kernel_ridge.hpp"
#include "ingenuityml/base.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ingenuityml {
namespace kernel_ridge {

KernelRidge::KernelRidge(double alpha, const std::string& kernel, double gamma, double degree, double coef0,
                         const std::map<std::string, double>& kernel_params)
    : alpha_(alpha), kernel_(kernel), gamma_(gamma), degree_(degree), coef0_(coef0),
      gamma_used_(gamma), kernel_params_(kernel_params), fitted_(false) {}

double KernelRidge::kernel_function(const VectorXd& x1, const VectorXd& x2) const {
    if (kernel_ == "rbf") {
        return std::exp(-gamma_used_ * (x1 - x2).squaredNorm());
    }
    if (kernel_ == "poly") {
        return std::pow(gamma_used_ * x1.dot(x2) + coef0_, degree_);
    }
    if (kernel_ == "sigmoid") {
        return std::tanh(gamma_used_ * x1.dot(x2) + coef0_);
    }
    return x1.dot(x2);
}

MatrixXd KernelRidge::compute_kernel(const MatrixXd& A, const MatrixXd& B) const {
    MatrixXd K(A.rows(), B.rows());
    for (int i = 0; i < A.rows(); ++i) {
        for (int j = 0; j < B.rows(); ++j) {
            K(i, j) = kernel_function(A.row(i), B.row(j));
        }
    }
    return K;
}

Estimator& KernelRidge::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& KernelRidge::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    X_fit_ = X;
    gamma_used_ = gamma_ > 0.0 ? gamma_ : 1.0 / static_cast<double>(std::max<Eigen::Index>(1, X.cols()));
    MatrixXd K = compute_kernel(X, X);
    VectorXd target = y;
    VectorXd weight_sqrt;
    if (sample_weight.size() != 0) {
        if ((sample_weight.array() < 0.0).any()) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
        weight_sqrt = sample_weight.array().sqrt().matrix();
        target = y.cwiseProduct(weight_sqrt);
        K = K.cwiseProduct(weight_sqrt * weight_sqrt.transpose());
    }
    K.diagonal().array() += alpha_;
    Eigen::LLT<MatrixXd> llt(K);
    if (llt.info() == Eigen::Success) {
        dual_coef_ = llt.solve(target);
    } else {
        dual_coef_ = K.completeOrthogonalDecomposition().solve(target);
    }
    if (weight_sqrt.size() != 0) {
        dual_coef_ = dual_coef_.cwiseProduct(weight_sqrt);
    }
    fitted_ = true;
    return *this;
}

VectorXd KernelRidge::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("KernelRidge must be fitted before predict");
    }
    if (X.cols() != X_fit_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return compute_kernel(X, X_fit_) * dual_coef_;
}

Params KernelRidge::get_params() const {
    return {
        {"alpha", std::to_string(alpha_)},
        {"kernel", kernel_},
        {"gamma", std::to_string(gamma_)},
        {"degree", std::to_string(degree_)},
        {"coef0", std::to_string(coef0_)}
    };
}

Estimator& KernelRidge::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    degree_ = utils::get_param_double(params, "degree", degree_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    return *this;
}

KernelCenterer::KernelCenterer() : K_fit_all_(0.0), fitted_(false) {}

Estimator& KernelCenterer::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (X.rows() != X.cols()) {
        throw std::invalid_argument(
            "Kernel matrix must be a square matrix. Input is a " +
            std::to_string(X.rows()) + "x" + std::to_string(X.cols()) + " matrix.");
    }
    const int n_samples = static_cast<int>(X.rows());
    K_fit_rows_.resize(n_samples);
    for (int column = 0; column < n_samples; ++column) {
        double sum = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            sum += X(row, column);
        }
        K_fit_rows_(column) = sum / static_cast<double>(n_samples);
    }
    double total = 0.0;
    for (int column = 0; column < n_samples; ++column) {
        total += K_fit_rows_(column);
    }
    K_fit_all_ = total / static_cast<double>(n_samples);
    fitted_ = true;
    return *this;
}

MatrixXd KernelCenterer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("KernelCenterer must be fitted before transform");
    }
    if (X.cols() != K_fit_rows_.size()) {
        throw std::invalid_argument("Kernel columns must match the training kernel size");
    }
    const int n_fit = static_cast<int>(K_fit_rows_.size());
    MatrixXd centered(X.rows(), X.cols());
    for (int row = 0; row < X.rows(); ++row) {
        double row_sum = 0.0;
        for (int column = 0; column < X.cols(); ++column) {
            row_sum += X(row, column);
        }
        const double row_mean = row_sum / static_cast<double>(n_fit);
        for (int column = 0; column < X.cols(); ++column) {
            centered(row, column) = X(row, column) - K_fit_rows_(column) - row_mean + K_fit_all_;
        }
    }
    return centered;
}

MatrixXd KernelCenterer::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("KernelCenterer does not support inverse_transform");
}

MatrixXd KernelCenterer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params KernelCenterer::get_params() const {
    return {};
}

Estimator& KernelCenterer::set_params(const Params& params) {
    (void)params;
    return *this;
}

} // namespace kernel_ridge
} // namespace ingenuityml
