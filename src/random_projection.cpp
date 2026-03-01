#include "ingenuityml/random_projection.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace ingenuityml {
namespace random_projection {

namespace {

int johnson_lindenstrauss_min_dim(int n_samples, double eps) {
    if (eps <= 0.0 || eps >= 1.0) {
        throw std::invalid_argument("eps must be in (0, 1)");
    }
    double denominator = (eps * eps) / 2.0 - (eps * eps * eps) / 3.0;
    return static_cast<int>(4.0 * std::log(static_cast<double>(n_samples)) / denominator);
}

MatrixXd pseudo_inverse(const MatrixXd& components) {
    return components.completeOrthogonalDecomposition().pseudoInverse();
}

int target_components(int requested, int n_samples, int n_features, double eps) {
    if (requested > 0) {
        return requested;
    }
    int target = johnson_lindenstrauss_min_dim(n_samples, eps);
    if (target <= 0) {
        throw std::invalid_argument("eps and n_samples lead to an invalid target dimension");
    }
    if (target > n_features) {
        throw std::invalid_argument("eps and n_samples lead to a target dimension larger than n_features");
    }
    return target;
}

} // namespace

GaussianRandomProjection::GaussianRandomProjection(int n_components, int random_state, double eps,
                                                   bool compute_inverse_components)
    : n_components_(n_components),
      requested_components_(n_components),
      random_state_(random_state),
      eps_(eps),
      compute_inverse_components_(compute_inverse_components),
      fitted_(false),
      n_features_(0) {}

Estimator& GaussianRandomProjection::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    (void)y;

    n_features_ = static_cast<int>(X.cols());
    int n_samples = static_cast<int>(X.rows());
    n_components_ = target_components(requested_components_, n_samples, n_features_, eps_);
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }

    components_.resize(n_features_, n_components_);
    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());
    double scale = 1.0 / std::sqrt(static_cast<double>(n_components_));
    std::normal_distribution<double> normal(0.0, scale);

    for (int i = 0; i < n_features_; ++i) {
        for (int j = 0; j < n_components_; ++j) {
            components_(i, j) = normal(rng);
        }
    }

    if (compute_inverse_components_) {
        inverse_components_ = pseudo_inverse(components_);
    }
    fitted_ = true;
    return *this;
}

const MatrixXd& GaussianRandomProjection::inverse_components() const {
    if (!fitted_ || !compute_inverse_components_) {
        throw std::runtime_error("inverse components are not stored");
    }
    return inverse_components_;
}

MatrixXd GaussianRandomProjection::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("GaussianRandomProjection must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return X * components_;
}

MatrixXd GaussianRandomProjection::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("GaussianRandomProjection must be fitted before inverse_transform");
    }
    if (compute_inverse_components_) {
        return X * inverse_components_;
    }
    return X * pseudo_inverse(components_);
}

MatrixXd GaussianRandomProjection::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params GaussianRandomProjection::get_params() const {
    Params params;
    params["n_components"] = std::to_string(n_components_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& GaussianRandomProjection::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

SparseRandomProjection::SparseRandomProjection(int n_components, double density, int random_state, double eps,
                                                 bool dense_output, bool compute_inverse_components)
    : n_components_(n_components),
      requested_components_(n_components),
      density_(density),
      random_state_(random_state),
      eps_(eps),
      dense_output_(dense_output),
      compute_inverse_components_(compute_inverse_components),
      fitted_(false),
      n_features_(0) {}

Estimator& SparseRandomProjection::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    (void)y;

    n_features_ = static_cast<int>(X.cols());
    int n_samples = static_cast<int>(X.rows());
    n_components_ = target_components(requested_components_, n_samples, n_features_, eps_);
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }

    double density = density_;
    if (density <= 0.0) {
        density = 1.0 / std::sqrt(std::max(1, n_features_));
    }
    if (density <= 0.0 || density > 1.0) {
        throw std::invalid_argument("density must be in (0, 1]");
    }
    density_ = density;

    components_.setZero(n_features_, n_components_);
    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double scale = std::sqrt(1.0 / density_) / std::sqrt(static_cast<double>(n_components_));

    for (int i = 0; i < n_features_; ++i) {
        for (int j = 0; j < n_components_; ++j) {
            double u = uni(rng);
            if (u < density_ * 0.5) {
                components_(i, j) = scale;
            } else if (u < density_) {
                components_(i, j) = -scale;
            }
        }
    }

    if (compute_inverse_components_) {
        inverse_components_ = pseudo_inverse(components_);
    }
    fitted_ = true;
    return *this;
}

const MatrixXd& SparseRandomProjection::inverse_components() const {
    if (!fitted_ || !compute_inverse_components_) {
        throw std::runtime_error("inverse components are not stored");
    }
    return inverse_components_;
}

MatrixXd SparseRandomProjection::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SparseRandomProjection must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return X * components_;
}

MatrixXd SparseRandomProjection::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SparseRandomProjection must be fitted before inverse_transform");
    }
    if (compute_inverse_components_) {
        return X * inverse_components_;
    }
    return X * pseudo_inverse(components_);
}

MatrixXd SparseRandomProjection::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SparseRandomProjection::get_params() const {
    Params params;
    params["n_components"] = std::to_string(n_components_);
    params["density"] = std::to_string(density_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& SparseRandomProjection::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    density_ = utils::get_param_double(params, "density", density_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace random_projection
} // namespace ingenuityml
