#include "ingenuityml/truncated_svd.hpp"
#include "ingenuityml/base.hpp"

#include "ingenuityml/lapack_detail.hpp"

namespace ingenuityml {
namespace decomposition {

using lapack_detail::LapackSvd;
using lapack_detail::NumpyStream;
using lapack_detail::RandomizedParts;
using lapack_detail::lapack_svd;
using lapack_detail::population_variance;
using lapack_detail::randomized_svd;
using lapack_detail::svd_flip;

TruncatedSVD::TruncatedSVD(int n_components, const std::string& algorithm, int random_state, int n_iter,
                           int n_oversamples, const std::string& power_iteration_normalizer, double tol)
    : n_components_(n_components), algorithm_(algorithm), random_state_(random_state), n_iter_(n_iter),
      n_oversamples_(n_oversamples), power_iteration_normalizer_(power_iteration_normalizer), tol_(tol) {
    if (algorithm_ != "randomized" && algorithm_ != "arpack") {
        throw std::invalid_argument("algorithm must be 'randomized' or 'arpack'");
    }
    if (n_iter_ < 0) {
        throw std::invalid_argument("n_iter must be non-negative");
    }
    if (n_oversamples_ < 1) {
        throw std::invalid_argument("n_oversamples must be at least 1");
    }
    if (power_iteration_normalizer_ != "auto" && power_iteration_normalizer_ != "QR" &&
        power_iteration_normalizer_ != "LU" && power_iteration_normalizer_ != "none") {
        throw std::invalid_argument("power_iteration_normalizer must be auto, QR, LU, or none");
    }
    if (tol_ < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }
}

MatrixXd TruncatedSVD::project(const MatrixXd& X) {
    validation::check_X(X);
    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    if (n_components_ <= 0 || n_components_ > std::min(samples, features)) {
        throw std::invalid_argument("n_components must be in (0, min(n_samples, n_features)]");
    }
    if (algorithm_ == "arpack" && n_components_ >= features) {
        throw std::invalid_argument("arpack n_components must be strictly less than n_features");
    }
    NumpyStream stream(static_cast<uint32_t>(std::max(random_state_, 0)));
    MatrixXd left;
    if (algorithm_ == "arpack") {
        (void)stream.uniform_signed(std::min(samples, features));
        const LapackSvd svd = lapack_svd(X);
        const int kept = std::min(n_components_, static_cast<int>(svd.singular.size()));
        left = svd.left.leftCols(kept);
        components_ = svd.vt.topRows(kept);
        singular_values_ = svd.singular.head(kept);
        svd_flip(left, components_);
    } else {
        const RandomizedParts parts = randomized_svd(X, n_components_, n_iter_, n_oversamples_,
                                                     power_iteration_normalizer_, stream);
        left = parts.left;
        components_ = parts.vt;
        singular_values_ = parts.singular;
    }
    MatrixXd transformed = (algorithm_ == "randomized" || tol_ > 0.0)
                               ? MatrixXd(X * components_.transpose())
                               : MatrixXd(left * singular_values_.asDiagonal());
    explained_variance_ = population_variance(transformed);
    const double full_variance = population_variance(X).sum();
    explained_variance_ratio_ = full_variance == 0.0 ? VectorXd::Zero(explained_variance_.size())
                                                     : VectorXd(explained_variance_ / full_variance);
    fitted_ = true;
    return transformed;
}

Estimator& TruncatedSVD::fit(const MatrixXd& X, const VectorXd& /*y*/) {
    project(X);
    return *this;
}

MatrixXd TruncatedSVD::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TruncatedSVD must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != components_.cols()) {
        throw std::runtime_error("Feature mismatch in TruncatedSVD::transform");
    }
    return X * components_.transpose();
}

MatrixXd TruncatedSVD::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TruncatedSVD must be fitted before inverse_transform");
    }
    validation::check_X(X);
    if (X.cols() != components_.rows()) {
        throw std::runtime_error("Component mismatch in TruncatedSVD::inverse_transform");
    }
    return X * components_;
}

MatrixXd TruncatedSVD::fit_transform(const MatrixXd& X, const VectorXd& /*y*/) {
    return project(X);
}

const MatrixXd& TruncatedSVD::components() const {
    if (!fitted_) {
        throw std::runtime_error("TruncatedSVD must be fitted before accessing components.");
    }
    return components_;
}

const VectorXd& TruncatedSVD::singular_values() const {
    if (!fitted_) {
        throw std::runtime_error("TruncatedSVD must be fitted before accessing singular values.");
    }
    return singular_values_;
}

const VectorXd& TruncatedSVD::explained_variance() const {
    if (!fitted_) {
        throw std::runtime_error("TruncatedSVD must be fitted before accessing explained variance.");
    }
    return explained_variance_;
}

const VectorXd& TruncatedSVD::explained_variance_ratio() const {
    if (!fitted_) {
        throw std::runtime_error("TruncatedSVD must be fitted before accessing explained variance ratio.");
    }
    return explained_variance_ratio_;
}

Params TruncatedSVD::get_params() const {
    Params params;
    params["n_components"] = std::to_string(n_components_);
    params["algorithm"] = algorithm_;
    params["random_state"] = std::to_string(random_state_);
    params["n_iter"] = std::to_string(n_iter_);
    params["n_oversamples"] = std::to_string(n_oversamples_);
    params["power_iteration_normalizer"] = power_iteration_normalizer_;
    params["tol"] = std::to_string(tol_);
    return params;
}

Estimator& TruncatedSVD::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    algorithm_ = utils::get_param_string(params, "algorithm", algorithm_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    n_iter_ = utils::get_param_int(params, "n_iter", n_iter_);
    n_oversamples_ = utils::get_param_int(params, "n_oversamples", n_oversamples_);
    power_iteration_normalizer_ = utils::get_param_string(params, "power_iteration_normalizer", power_iteration_normalizer_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    return *this;
}

} // namespace decomposition
} // namespace ingenuityml
