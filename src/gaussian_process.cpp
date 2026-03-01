#include "ingenuityml/gaussian_process.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>

namespace ingenuityml {
namespace gaussian_process {

namespace {

constexpr double kEps = 1e-12;

double sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    double z = std::exp(x);
    return z / (1.0 + z);
}

} // namespace

GaussianProcessRegressor::GaussianProcessRegressor(double length_scale, double alpha, bool normalize_y,
                                                   const std::string& kernel, const std::string& optimizer,
                                                   int n_restarts_optimizer, int random_state,
                                                   double noise_level, double constant_value)
    : length_scale_(length_scale),
      alpha_(alpha),
      normalize_y_(normalize_y),
      kernel_(kernel),
      optimizer_(optimizer),
      n_restarts_optimizer_(n_restarts_optimizer),
      random_state_(random_state),
      noise_level_(noise_level),
      constant_value_(constant_value),
      fitted_(false),
      y_mean_(0.0) {
    if (kernel_ != "rbf" && kernel_ != "white" && kernel_ != "constant" && kernel_ != "rbf+white" &&
        kernel_ != "constant*rbf") {
        throw std::invalid_argument("kernel must be rbf, white, constant, rbf+white, or constant*rbf");
    }
    if (n_restarts_optimizer_ < 0) {
        throw std::invalid_argument("n_restarts_optimizer must be non-negative");
    }
}

MatrixXd GaussianProcessRegressor::compute_kernel(const MatrixXd& A, const MatrixXd& B, bool include_noise) const {
    if (length_scale_ <= 0.0 && kernel_ != "white" && kernel_ != "constant") {
        throw std::invalid_argument("length_scale must be positive");
    }
    MatrixXd K = MatrixXd::Zero(A.rows(), B.rows());
    const bool same_inputs = include_noise && A.rows() == B.rows() && A.cols() == B.cols();
    const double denom = 2.0 * length_scale_ * length_scale_;
    for (int i = 0; i < A.rows(); ++i) {
        for (int j = 0; j < B.rows(); ++j) {
            double value = 0.0;
            const double squared = (A.row(i) - B.row(j)).squaredNorm();
            const double rbf = std::exp(-squared / denom);
            if (kernel_ == "rbf") {
                value = rbf;
            } else if (kernel_ == "constant") {
                value = constant_value_;
            } else if (kernel_ == "constant*rbf") {
                value = constant_value_ * rbf;
            } else if (kernel_ == "rbf+white") {
                value = rbf;
            } else if (kernel_ == "white") {
                value = 0.0;
            }
            if (same_inputs && i == j && (kernel_ == "white" || kernel_ == "rbf+white")) {
                value += noise_level_;
            }
            K(i, j) = value;
        }
    }
    return K;
}

double GaussianProcessRegressor::marginal_likelihood_for(const MatrixXd& X, const VectorXd& y_centered,
                                                         double length_scale, VectorXd* alpha_out,
                                                         MatrixXd* cholesky_out) const {
    const double saved = length_scale_;
    const_cast<GaussianProcessRegressor*>(this)->length_scale_ = length_scale;
    MatrixXd K = compute_kernel(X, X, true);
    const_cast<GaussianProcessRegressor*>(this)->length_scale_ = saved;
    K.diagonal().array() += alpha_ + kEps;
    Eigen::LLT<MatrixXd> llt(K);
    if (llt.info() != Eigen::Success) {
        return -std::numeric_limits<double>::infinity();
    }
    const MatrixXd L = llt.matrixL();
    VectorXd alpha = llt.solve(y_centered);
    double log_det = 0.0;
    for (int i = 0; i < L.rows(); ++i) {
        log_det += std::log(std::max(L(i, i), 1e-300));
    }
    const double lml = -0.5 * y_centered.dot(alpha) - log_det -
                       0.5 * static_cast<double>(y_centered.size()) * std::log(2.0 * 3.14159265358979323846);
    if (alpha_out != nullptr) {
        *alpha_out = alpha;
    }
    if (cholesky_out != nullptr) {
        *cholesky_out = L;
    }
    return lml;
}

Estimator& GaussianProcessRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }

    X_train_ = X;
    y_train_ = y;

    VectorXd y_centered = y;
    y_mean_ = 0.0;
    if (normalize_y_) {
        y_mean_ = y.mean();
        y_centered = y.array() - y_mean_;
    }

    const bool optimize = optimizer_ != "none" && optimizer_ != "None" && kernel_ != "white" && kernel_ != "constant";
    double best_scale = length_scale_;
    double best_lml = marginal_likelihood_for(X_train_, y_centered, best_scale, &alpha_vec_, &cholesky_);
    if (optimize) {
        std::vector<double> candidates = {length_scale_ * 0.25, length_scale_ * 0.5, length_scale_,
                                          length_scale_ * 2.0, length_scale_ * 4.0};
        std::mt19937 generator(static_cast<unsigned>(random_state_ >= 0 ? random_state_ : 0));
        std::uniform_real_distribution<double> log_uniform(std::log(1e-2), std::log(1e2));
        for (int restart = 0; restart < n_restarts_optimizer_; ++restart) {
            candidates.push_back(std::exp(log_uniform(generator)));
        }
        for (double candidate : candidates) {
            if (!(candidate > 0.0)) {
                continue;
            }
            const double value = marginal_likelihood_for(X_train_, y_centered, candidate, nullptr, nullptr);
            if (value > best_lml) {
                best_lml = value;
                best_scale = candidate;
            }
        }
        length_scale_ = best_scale;
        marginal_likelihood_for(X_train_, y_centered, length_scale_, &alpha_vec_, &cholesky_);
    }

    fitted_ = true;
    return *this;
}

double GaussianProcessRegressor::log_marginal_likelihood() const {
    if (!fitted_) {
        throw std::runtime_error("GaussianProcessRegressor must be fitted before log_marginal_likelihood");
    }
    VectorXd centered = y_train_;
    if (normalize_y_) {
        centered = y_train_.array() - y_mean_;
    }
    return marginal_likelihood_for(X_train_, centered, length_scale_, nullptr, nullptr);
}

double GaussianProcessRegressor::log_marginal_likelihood(double length_scale) const {
    if (!fitted_) {
        throw std::runtime_error("GaussianProcessRegressor must be fitted before log_marginal_likelihood");
    }
    VectorXd centered = y_train_;
    if (normalize_y_) {
        centered = y_train_.array() - y_mean_;
    }
    return marginal_likelihood_for(X_train_, centered, length_scale, nullptr, nullptr);
}

VectorXd GaussianProcessRegressor::sample_y(const MatrixXd& X, int random_state) const {
    if (!fitted_) {
        throw std::runtime_error("GaussianProcessRegressor must be fitted before sample_y");
    }
    const VectorXd mean = predict(X);
    MatrixXd K_star = compute_kernel(X, X_train_, false);
    MatrixXd K_ss = compute_kernel(X, X, true);
    MatrixXd solved = cholesky_.triangularView<Eigen::Lower>().solve(K_star.transpose());
    MatrixXd posterior = K_ss - solved.transpose() * solved;
    posterior.diagonal().array() += 1e-10;
    Eigen::LLT<MatrixXd> llt(posterior);
    if (llt.info() != Eigen::Success) {
        throw std::runtime_error("Failed to sample from the posterior");
    }
    std::mt19937 generator(static_cast<unsigned>(random_state >= 0 ? random_state : 0));
    std::normal_distribution<double> normal(0.0, 1.0);
    VectorXd draw(X.rows());
    for (int row = 0; row < draw.size(); ++row) {
        draw(row) = normal(generator);
    }
    return mean + llt.matrixL() * draw;
}

VectorXd GaussianProcessRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("GaussianProcessRegressor must be fitted before predict");
    }
    if (X.cols() != X_train_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd K_star = compute_kernel(X, X_train_, false);
    VectorXd y_pred = K_star * alpha_vec_;
    if (normalize_y_) {
        y_pred.array() += y_mean_;
    }
    return y_pred;
}

Params GaussianProcessRegressor::get_params() const {
    Params params;
    params["length_scale"] = std::to_string(length_scale_);
    params["alpha"] = std::to_string(alpha_);
    params["normalize_y"] = normalize_y_ ? "true" : "false";
    params["kernel"] = kernel_;
    params["optimizer"] = optimizer_;
    params["n_restarts_optimizer"] = std::to_string(n_restarts_optimizer_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& GaussianProcessRegressor::set_params(const Params& params) {
    length_scale_ = utils::get_param_double(params, "length_scale", length_scale_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    normalize_y_ = utils::get_param_bool(params, "normalize_y", normalize_y_);
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    optimizer_ = utils::get_param_string(params, "optimizer", optimizer_);
    n_restarts_optimizer_ = utils::get_param_int(params, "n_restarts_optimizer", n_restarts_optimizer_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

GaussianProcessClassifier::GaussianProcessClassifier(double length_scale, double alpha, const std::string& kernel,
                                                     const std::string& optimizer, int n_restarts_optimizer,
                                                     int random_state, double noise_level, double constant_value)
    : length_scale_(length_scale),
      alpha_(alpha),
      kernel_(kernel),
      optimizer_(optimizer),
      n_restarts_optimizer_(n_restarts_optimizer),
      random_state_(random_state),
      noise_level_(noise_level),
      constant_value_(constant_value),
      fitted_(false) {}

Estimator& GaussianProcessClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);

    VectorXi y_int = y.cast<int>();
    std::set<int> unique_classes;
    for (int i = 0; i < y_int.size(); ++i) {
        unique_classes.insert(y_int(i));
    }

    if (unique_classes.empty()) {
        throw std::invalid_argument("No classes found in y");
    }

    classes_.resize(static_cast<int>(unique_classes.size()));
    int idx = 0;
    for (int cls : unique_classes) {
        classes_(idx++) = cls;
    }

    regressors_.clear();
    regressors_.reserve(classes_.size());

    for (int c = 0; c < classes_.size(); ++c) {
        VectorXd y_binary(X.rows());
        for (int i = 0; i < y_int.size(); ++i) {
            y_binary(i) = (y_int(i) == classes_(c)) ? 1.0 : 0.0;
        }
        GaussianProcessRegressor reg(length_scale_, alpha_, false, kernel_, optimizer_, n_restarts_optimizer_,
                                     random_state_ + c, noise_level_, constant_value_);
        reg.fit(X, y_binary);
        regressors_.push_back(reg);
    }

    fitted_ = true;
    return *this;
}

MatrixXd GaussianProcessClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("GaussianProcessClassifier must be fitted before predict_proba");
    }
    if (regressors_.empty()) {
        throw std::runtime_error("GaussianProcessClassifier has no trained regressors");
    }

    MatrixXd proba(X.rows(), classes_.size());
    for (int c = 0; c < classes_.size(); ++c) {
        VectorXd scores = regressors_[c].predict(X);
        for (int i = 0; i < scores.size(); ++i) {
            proba(i, c) = sigmoid(scores(i));
        }
    }

    for (int i = 0; i < proba.rows(); ++i) {
        double row_sum = proba.row(i).sum();
        if (row_sum > 0.0) {
            proba.row(i) /= row_sum;
        } else {
            proba.row(i).setConstant(1.0 / static_cast<double>(classes_.size()));
        }
    }

    return proba;
}

VectorXi GaussianProcessClassifier::predict_classes(const MatrixXd& X) const {
    MatrixXd proba = predict_proba(X);
    VectorXi preds(X.rows());
    for (int i = 0; i < proba.rows(); ++i) {
        Eigen::Index max_idx = 0;
        proba.row(i).maxCoeff(&max_idx);
        preds(i) = classes_(static_cast<int>(max_idx));
    }
    return preds;
}

VectorXd GaussianProcessClassifier::decision_function(const MatrixXd& X) const {
    MatrixXd proba = predict_proba(X);
    VectorXd decision(X.rows());
    for (int i = 0; i < proba.rows(); ++i) {
        decision(i) = proba.row(i).maxCoeff();
    }
    return decision;
}

Params GaussianProcessClassifier::get_params() const {
    Params params;
    params["length_scale"] = std::to_string(length_scale_);
    params["alpha"] = std::to_string(alpha_);
    params["kernel"] = kernel_;
    params["optimizer"] = optimizer_;
    params["n_restarts_optimizer"] = std::to_string(n_restarts_optimizer_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& GaussianProcessClassifier::set_params(const Params& params) {
    length_scale_ = utils::get_param_double(params, "length_scale", length_scale_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    optimizer_ = utils::get_param_string(params, "optimizer", optimizer_);
    n_restarts_optimizer_ = utils::get_param_int(params, "n_restarts_optimizer", n_restarts_optimizer_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace gaussian_process
} // namespace ingenuityml
