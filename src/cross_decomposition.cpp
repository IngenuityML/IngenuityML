#include "ingenuityml/cross_decomposition.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ingenuityml {
namespace cross_decomposition {

namespace {

constexpr double kEps = 1e-12;

void validate_xy(const MatrixXd& X, const MatrixXd& Y) {
    validation::check_X(X);
    if (X.rows() != Y.rows()) {
        throw std::invalid_argument("X and Y must have the same number of samples");
    }
    if (Y.cols() == 0) {
        throw std::invalid_argument("Y must have at least one target");
    }
}

int resolve_components(int n_components, int n_samples, int n_features, int n_targets) {
    int max_rank = std::min(n_features, n_targets);
    int sample_limit = std::max(1, n_samples - 1);
    int limit = std::min(max_rank, sample_limit);
    if (limit < 1) {
        throw std::invalid_argument("Not enough samples or features to compute components");
    }
    if (n_components <= 0) {
        return limit;
    }
    return std::min(n_components, limit);
}

void center_scale(const MatrixXd& X, bool scale, VectorXd& mean, VectorXd& std, MatrixXd& Xs) {
    mean = X.colwise().mean();
    MatrixXd Xc = X.rowwise() - mean.transpose();
    if (!scale) {
        std = VectorXd::Ones(X.cols());
        Xs = Xc;
        return;
    }
    int denom = std::max(1, static_cast<int>(X.rows()) - 1);
    VectorXd var = (Xc.array().square().colwise().sum() / static_cast<double>(denom)).matrix();
    std = var.array().sqrt();
    for (int i = 0; i < std.size(); ++i) {
        if (std(i) <= kEps) {
            std(i) = 1.0;
        }
    }
    Xs = Xc.array().rowwise() / std.transpose().array();
}

MatrixXd safe_inverse(const MatrixXd& M) {
    Eigen::CompleteOrthogonalDecomposition<MatrixXd> cod(M);
    return cod.pseudoInverse();
}

MatrixXd invsqrt_sym(const MatrixXd& A) {
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(A);
    if (es.info() != Eigen::Success) {
        throw std::runtime_error("Failed to compute eigen decomposition");
    }
    VectorXd evals = es.eigenvalues();
    MatrixXd evecs = es.eigenvectors();
    VectorXd invsqrt = evals;
    for (int i = 0; i < evals.size(); ++i) {
        double v = std::max(evals(i), kEps);
        invsqrt(i) = 1.0 / std::sqrt(v);
    }
    return evecs * invsqrt.asDiagonal() * evecs.transpose();
}

VectorXd column_mean(const MatrixXd& values) {
    VectorXd mean(values.cols());
    for (int column = 0; column < values.cols(); ++column) {
        mean(column) = values.col(column).mean();
    }
    return mean;
}

VectorXd column_std(const MatrixXd& centered) {
    const double denom = static_cast<double>(std::max(1, static_cast<int>(centered.rows()) - 1));
    VectorXd deviation(centered.cols());
    for (int column = 0; column < centered.cols(); ++column) {
        deviation(column) = std::sqrt(centered.col(column).squaredNorm() / denom);
        if (deviation(column) == 0.0) {
            deviation(column) = 1.0;
        }
    }
    return deviation;
}

MatrixXd pseudoinverse(const MatrixXd& matrix, double relative) {
    if (matrix.size() == 0) {
        return MatrixXd::Zero(matrix.cols(), matrix.rows());
    }
    Eigen::JacobiSVD<MatrixXd> svd(matrix, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto& singular = svd.singularValues();
    const double cutoff = singular.size() == 0 ? 0.0 : singular(0) * relative;
    VectorXd inverted = VectorXd::Zero(singular.size());
    for (int index = 0; index < singular.size(); ++index) {
        if (singular(index) > cutoff) {
            inverted(index) = 1.0 / singular(index);
        }
    }
    return svd.matrixV() * inverted.asDiagonal() * svd.matrixU().transpose();
}

void flip_signs(VectorXd& left, VectorXd& right) {
    if (left.size() == 0) {
        return;
    }
    int pivot = 0;
    double magnitude = std::abs(left(0));
    for (int index = 1; index < left.size(); ++index) {
        const double candidate = std::abs(left(index));
        if (candidate > magnitude) {
            magnitude = candidate;
            pivot = index;
        }
    }
    const double sign = left(pivot) > 0.0 ? 1.0 : (left(pivot) < 0.0 ? -1.0 : 0.0);
    left *= sign;
    right *= sign;
}

bool first_singular_vectors(const MatrixXd& X, const MatrixXd& Y, const std::string& mode, int max_iter, double tol,
                            bool norm_y_weights, VectorXd& x_weights, VectorXd& y_weights) {
    const double eps = std::numeric_limits<double>::epsilon();
    int target = -1;
    for (int column = 0; column < Y.cols(); ++column) {
        if ((Y.col(column).cwiseAbs().array() > eps).any()) {
            target = column;
            break;
        }
    }
    if (target < 0) {
        return false;
    }
    VectorXd y_score = Y.col(target);
    MatrixXd x_pinv;
    MatrixXd y_pinv;
    if (mode == "B") {
        const double factor = 1.0e6 * eps;
        x_pinv = pseudoinverse(X, factor);
        y_pinv = pseudoinverse(Y, factor);
    }
    VectorXd previous = VectorXd::Constant(X.cols(), 100.0);
    for (int iteration = 0; iteration < max_iter; ++iteration) {
        if (mode == "B") {
            x_weights = x_pinv * y_score;
        } else {
            x_weights = X.transpose() * y_score / y_score.squaredNorm();
        }
        x_weights /= std::sqrt(x_weights.squaredNorm()) + eps;
        const VectorXd x_score = X * x_weights;
        if (mode == "B") {
            y_weights = y_pinv * x_score;
        } else {
            y_weights = Y.transpose() * x_score / x_score.squaredNorm();
        }
        if (norm_y_weights) {
            y_weights /= std::sqrt(y_weights.squaredNorm()) + eps;
        }
        y_score = Y * y_weights / (y_weights.squaredNorm() + eps);
        if ((x_weights - previous).squaredNorm() < tol || Y.cols() == 1) {
            break;
        }
        previous = x_weights;
    }
    return true;
}

void singular_vectors_svd(const MatrixXd& X, const MatrixXd& Y, VectorXd& x_weights, VectorXd& y_weights) {
    Eigen::JacobiSVD<MatrixXd> svd(X.transpose() * Y, Eigen::ComputeThinU | Eigen::ComputeThinV);
    x_weights = svd.matrixU().col(0);
    y_weights = svd.matrixV().col(0);
}

struct PlsModel {
    VectorXd x_mean;
    VectorXd y_mean;
    VectorXd x_std;
    VectorXd y_std;
    MatrixXd x_weights;
    MatrixXd y_weights;
    MatrixXd x_scores;
    MatrixXd y_scores;
    MatrixXd x_loadings;
    MatrixXd y_loadings;
    MatrixXd x_rotations;
    MatrixXd y_rotations;
    MatrixXd coef;
    VectorXd intercept;
    int n_components = 0;
};

PlsModel fit_pls(const MatrixXd& X, const MatrixXd& Y, int n_components, bool scale, int max_iter, double tol,
                 const std::string& deflation, const std::string& mode, const std::string& algorithm) {
    if (X.rows() < 2) {
        throw std::invalid_argument("PLS requires at least 2 samples");
    }
    if (n_components < 1) {
        throw std::invalid_argument("n_components must be at least 1");
    }
    if (max_iter < 1) {
        throw std::invalid_argument("max_iter must be at least 1");
    }
    if (tol < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }
    if (algorithm != "nipals" && algorithm != "svd") {
        throw std::invalid_argument("algorithm must be 'nipals' or 'svd'");
    }
    if (mode != "A" && mode != "B") {
        throw std::invalid_argument("PLS mode must be 'A' or 'B'");
    }
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const int n_targets = static_cast<int>(Y.cols());
    const int bound = deflation == "regression" ? std::min(n_samples, n_features)
                                                 : std::min(n_samples, std::min(n_features, n_targets));
    if (n_components > bound) {
        throw std::invalid_argument("n_components exceeds the rank available to this PLS model");
    }

    PlsModel model;
    model.x_mean = column_mean(X);
    model.y_mean = column_mean(Y);
    MatrixXd Xk = X.rowwise() - model.x_mean.transpose();
    MatrixXd Yk = Y.rowwise() - model.y_mean.transpose();
    if (scale) {
        model.x_std = column_std(Xk);
        model.y_std = column_std(Yk);
        Xk.array().rowwise() /= model.x_std.transpose().array();
        Yk.array().rowwise() /= model.y_std.transpose().array();
    } else {
        model.x_std = VectorXd::Ones(n_features);
        model.y_std = VectorXd::Ones(n_targets);
    }

    model.x_weights = MatrixXd::Zero(n_features, n_components);
    model.y_weights = MatrixXd::Zero(n_targets, n_components);
    model.x_scores = MatrixXd::Zero(n_samples, n_components);
    model.y_scores = MatrixXd::Zero(n_samples, n_components);
    model.x_loadings = MatrixXd::Zero(n_features, n_components);
    model.y_loadings = MatrixXd::Zero(n_targets, n_components);
    const double y_eps = std::numeric_limits<double>::epsilon();
    const bool norm_y_weights = deflation == "canonical";
    int kept = 0;
    for (int component = 0; component < n_components; ++component) {
        for (int column = 0; column < n_targets; ++column) {
            if ((Yk.col(column).cwiseAbs().array() < 10.0 * y_eps).all()) {
                Yk.col(column).setZero();
            }
        }
        VectorXd x_weights;
        VectorXd y_weights;
        if (algorithm == "nipals") {
            if (!first_singular_vectors(Xk, Yk, mode, max_iter, tol, norm_y_weights, x_weights, y_weights)) {
                break;
            }
        } else {
            singular_vectors_svd(Xk, Yk, x_weights, y_weights);
        }
        flip_signs(x_weights, y_weights);
        const VectorXd x_scores = Xk * x_weights;
        const double y_scale = norm_y_weights ? 1.0 : y_weights.squaredNorm();
        const VectorXd y_scores = Yk * y_weights / y_scale;
        const VectorXd x_loadings = Xk.transpose() * x_scores / x_scores.squaredNorm();
        Xk -= x_scores * x_loadings.transpose();
        VectorXd y_loadings;
        if (deflation == "canonical") {
            y_loadings = Yk.transpose() * y_scores / y_scores.squaredNorm();
            Yk -= y_scores * y_loadings.transpose();
        } else {
            y_loadings = Yk.transpose() * x_scores / x_scores.squaredNorm();
            Yk -= x_scores * y_loadings.transpose();
        }
        model.x_weights.col(component) = x_weights;
        model.y_weights.col(component) = y_weights;
        model.x_scores.col(component) = x_scores;
        model.y_scores.col(component) = y_scores;
        model.x_loadings.col(component) = x_loadings;
        model.y_loadings.col(component) = y_loadings;
        ++kept;
    }
    if (kept == 0) {
        throw std::runtime_error("PLS could not extract a component because the target residual is constant");
    }
    if (kept < n_components) {
        model.x_weights.conservativeResize(Eigen::NoChange, kept);
        model.y_weights.conservativeResize(Eigen::NoChange, kept);
        model.x_scores.conservativeResize(Eigen::NoChange, kept);
        model.y_scores.conservativeResize(Eigen::NoChange, kept);
        model.x_loadings.conservativeResize(Eigen::NoChange, kept);
        model.y_loadings.conservativeResize(Eigen::NoChange, kept);
    }
    model.n_components = kept;
    const double pinv_cutoff = static_cast<double>(std::max(kept, 1)) * std::numeric_limits<double>::epsilon();
    model.x_rotations = model.x_weights * pseudoinverse(model.x_loadings.transpose() * model.x_weights, pinv_cutoff);
    model.y_rotations = model.y_weights * pseudoinverse(model.y_loadings.transpose() * model.y_weights, pinv_cutoff);
    MatrixXd unscaled = model.x_rotations * model.y_loadings.transpose();
    model.coef = MatrixXd(n_features, n_targets);
    for (int feature = 0; feature < n_features; ++feature) {
        for (int target = 0; target < n_targets; ++target) {
            model.coef(feature, target) = unscaled(feature, target) * model.y_std(target) / model.x_std(feature);
        }
    }
    model.intercept = model.y_mean;
    return model;
}

MatrixXd predict_from_coef(const MatrixXd& X, const VectorXd& x_mean, const MatrixXd& coef, const VectorXd& intercept) {
    MatrixXd centered = X.rowwise() - x_mean.transpose();
    MatrixXd prediction = centered * coef;
    prediction.rowwise() += intercept.transpose();
    return prediction;
}

MatrixXd inverse_from_loadings(const MatrixXd& scores, const MatrixXd& loadings, const VectorXd& scale,
                               const VectorXd& mean) {
    MatrixXd reconstructed = scores * loadings.transpose();
    reconstructed.array().rowwise() *= scale.transpose().array();
    reconstructed.rowwise() += mean.transpose();
    return reconstructed;
}

MatrixXd rotate_scores(const MatrixXd& values, const VectorXd& mean, const VectorXd& scale, bool scaled,
                       const MatrixXd& rotations) {
    MatrixXd centered = values.rowwise() - mean.transpose();
    if (scaled) {
        centered.array().rowwise() /= scale.transpose().array();
    }
    return centered * rotations;
}

} // namespace

PLSCanonical::PLSCanonical(int n_components, bool scale, int max_iter, double tol, const std::string& algorithm)
    : n_components_(n_components),
      scale_(scale),
      max_iter_(max_iter),
      tol_(tol),
      fitted_(false),
      n_features_(0),
      n_targets_(0),
      algorithm_(algorithm) {}

Estimator& PLSCanonical::fit(const MatrixXd& X, const VectorXd& y) {
    MatrixXd Y(X.rows(), 1);
    Y.col(0) = y;
    return fit(X, Y);
}

Estimator& PLSCanonical::fit(const MatrixXd& X, const MatrixXd& Y) {
    validate_xy(X, Y);
    const PlsModel model = fit_pls(X, Y, n_components_, scale_, max_iter_, tol_, "canonical", "A", algorithm_);
    n_features_ = static_cast<int>(X.cols());
    n_targets_ = static_cast<int>(Y.cols());
    n_components_ = model.n_components;
    x_mean_ = model.x_mean;
    y_mean_ = model.y_mean;
    x_std_ = model.x_std;
    y_std_ = model.y_std;
    x_weights_ = model.x_weights;
    y_weights_ = model.y_weights;
    x_scores_ = model.x_scores;
    y_scores_ = model.y_scores;
    x_loadings_ = model.x_loadings;
    y_loadings_ = model.y_loadings;
    x_rotations_ = model.x_rotations;
    y_rotations_ = model.y_rotations;
    coef_ = model.coef;
    intercept_ = model.intercept;
    fitted_ = true;
    return *this;
}

MatrixXd PLSCanonical::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PLSCanonical must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd Xs = X.rowwise() - x_mean_.transpose();
    if (scale_) {
        Xs = Xs.array().rowwise() / x_std_.transpose().array();
    }
    if (x_rotations_.size() > 0) {
        return Xs * x_rotations_;
    }
    return Xs * x_weights_;
}

MatrixXd PLSCanonical::transform_y(const MatrixXd& Y) const {
    if (!fitted_) {
        throw std::runtime_error("PLSCanonical must be fitted before transform_y");
    }
    if (Y.cols() != n_targets_) {
        throw std::invalid_argument("Y must have the same number of targets as training data");
    }
    MatrixXd Ys = Y.rowwise() - y_mean_.transpose();
    if (scale_) {
        Ys = Ys.array().rowwise() / y_std_.transpose().array();
    }
    if (y_rotations_.size() > 0) {
        return Ys * y_rotations_;
    }
    return Ys * y_weights_;
}

MatrixXd PLSCanonical::predict_multi(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PLSCanonical must be fitted before predict");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return predict_from_coef(X, x_mean_, coef_, intercept_);
}

MatrixXd PLSCanonical::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PLSCanonical must be fitted before inverse_transform");
    }
    if (X.cols() != n_components_) {
        throw std::invalid_argument("X must have one column per PLS component");
    }
    return inverse_from_loadings(X, x_loadings_, x_std_, x_mean_);
}

MatrixXd PLSCanonical::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd PLSCanonical::fit_transform(const MatrixXd& X, const MatrixXd& Y) {
    fit(X, Y);
    return transform(X);
}

Params PLSCanonical::get_params() const {
    Params params;
    params["n_components"] = std::to_string(n_components_);
    params["scale"] = scale_ ? "true" : "false";
    params["max_iter"] = std::to_string(max_iter_);
    params["tol"] = std::to_string(tol_);
    params["algorithm"] = algorithm_;
    return params;
}

Estimator& PLSCanonical::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    scale_ = utils::get_param_bool(params, "scale", scale_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    if (params.count("algorithm")) {
        algorithm_ = params.at("algorithm");
    }
    return *this;
}

PLSRegression::PLSRegression(int n_components, bool scale, int max_iter, double tol)
    : n_components_(n_components),
      scale_(scale),
      max_iter_(max_iter),
      tol_(tol),
      fitted_(false),
      n_features_(0),
      n_targets_(0) {}

Estimator& PLSRegression::fit(const MatrixXd& X, const VectorXd& y) {
    MatrixXd Y(X.rows(), 1);
    Y.col(0) = y;
    return fit(X, Y);
}

Estimator& PLSRegression::fit(const MatrixXd& X, const MatrixXd& Y) {
    validate_xy(X, Y);
    const PlsModel model = fit_pls(X, Y, n_components_, scale_, max_iter_, tol_, "regression", "A", "nipals");
    n_features_ = static_cast<int>(X.cols());
    n_targets_ = static_cast<int>(Y.cols());
    n_components_ = model.n_components;
    x_mean_ = model.x_mean;
    y_mean_ = model.y_mean;
    x_std_ = model.x_std;
    y_std_ = model.y_std;
    x_weights_ = model.x_weights;
    y_weights_ = model.y_weights;
    x_scores_ = model.x_scores;
    y_scores_ = model.y_scores;
    x_loadings_ = model.x_loadings;
    y_loadings_ = model.y_loadings;
    x_rotations_ = model.x_rotations;
    y_rotations_ = model.y_rotations;
    coef_ = model.coef;
    intercept_ = model.intercept;
    fitted_ = true;
    return *this;
}

VectorXd PLSRegression::predict(const MatrixXd& X) const {
    MatrixXd Y_pred = predict_multi(X);
    if (Y_pred.cols() != 1) {
        throw std::runtime_error("PLSRegression has multiple targets; use predict_multi");
    }
    return Y_pred.col(0);
}

MatrixXd PLSRegression::predict_multi(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PLSRegression must be fitted before predict");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return predict_from_coef(X, x_mean_, coef_, intercept_);
}

MatrixXd PLSRegression::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PLSRegression must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd Xs = X.rowwise() - x_mean_.transpose();
    if (scale_) {
        Xs = Xs.array().rowwise() / x_std_.transpose().array();
    }
    if (x_rotations_.size() > 0) {
        return Xs * x_rotations_;
    }
    return Xs * x_weights_;
}

MatrixXd PLSRegression::transform_y(const MatrixXd& Y) const {
    if (!fitted_) {
        throw std::runtime_error("PLSRegression must be fitted before transform_y");
    }
    if (Y.cols() != n_targets_) {
        throw std::invalid_argument("Y must have the same number of targets as training data");
    }
    MatrixXd Ys = Y.rowwise() - y_mean_.transpose();
    if (scale_) {
        Ys = Ys.array().rowwise() / y_std_.transpose().array();
    }
    return Ys * y_rotations_;
}

MatrixXd PLSRegression::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PLSRegression must be fitted before inverse_transform");
    }
    if (X.cols() != n_components_) {
        throw std::invalid_argument("X must have one column per PLS component");
    }
    return inverse_from_loadings(X, x_loadings_, x_std_, x_mean_);
}

MatrixXd PLSRegression::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd PLSRegression::fit_transform(const MatrixXd& X, const MatrixXd& Y) {
    fit(X, Y);
    return transform(X);
}

Params PLSRegression::get_params() const {
    Params params;
    params["n_components"] = std::to_string(n_components_);
    params["scale"] = scale_ ? "true" : "false";
    params["max_iter"] = std::to_string(max_iter_);
    params["tol"] = std::to_string(tol_);
    return params;
}

Estimator& PLSRegression::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    scale_ = utils::get_param_bool(params, "scale", scale_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    return *this;
}

CCA::CCA(int n_components, bool scale, int max_iter, double tol)
    : n_components_(n_components),
      scale_(scale),
      max_iter_(max_iter),
      tol_(tol),
      fitted_(false),
      n_features_(0),
      n_targets_(0) {}

Estimator& CCA::fit(const MatrixXd& X, const VectorXd& y) {
    MatrixXd Y(X.rows(), 1);
    Y.col(0) = y;
    return fit(X, Y);
}

Estimator& CCA::fit(const MatrixXd& X, const MatrixXd& Y) {
    validate_xy(X, Y);
    const PlsModel model = fit_pls(X, Y, n_components_, scale_, max_iter_, tol_, "canonical", "B", "nipals");
    n_features_ = static_cast<int>(X.cols());
    n_targets_ = static_cast<int>(Y.cols());
    n_components_ = model.n_components;
    x_mean_ = model.x_mean;
    y_mean_ = model.y_mean;
    x_std_ = model.x_std;
    y_std_ = model.y_std;
    x_weights_ = model.x_weights;
    y_weights_ = model.y_weights;
    x_scores_ = model.x_scores;
    y_scores_ = model.y_scores;
    x_loadings_ = model.x_loadings;
    y_loadings_ = model.y_loadings;
    x_rotations_ = model.x_rotations;
    y_rotations_ = model.y_rotations;
    coef_ = model.coef;
    intercept_ = model.intercept;
    correlations_ = VectorXd(n_components_);
    for (int component = 0; component < n_components_; ++component) {
        const VectorXd x_score = x_scores_.col(component);
        const VectorXd y_score = y_scores_.col(component);
        const double denom = x_score.norm() * y_score.norm();
        correlations_(component) = denom == 0.0 ? 0.0 : x_score.dot(y_score) / denom;
    }
    fitted_ = true;
    return *this;
}

MatrixXd CCA::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("CCA must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return rotate_scores(X, x_mean_, x_std_, scale_, x_rotations_);
}

MatrixXd CCA::transform_y(const MatrixXd& Y) const {
    if (!fitted_) {
        throw std::runtime_error("CCA must be fitted before transform_y");
    }
    if (Y.cols() != n_targets_) {
        throw std::invalid_argument("Y must have the same number of targets as training data");
    }
    return rotate_scores(Y, y_mean_, y_std_, scale_, y_rotations_);
}

MatrixXd CCA::predict_multi(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("CCA must be fitted before predict");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return predict_from_coef(X, x_mean_, coef_, intercept_);
}

MatrixXd CCA::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("CCA must be fitted before inverse_transform");
    }
    if (X.cols() != n_components_) {
        throw std::invalid_argument("X must have one column per CCA component");
    }
    return inverse_from_loadings(X, x_loadings_, x_std_, x_mean_);
}

MatrixXd CCA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd CCA::fit_transform(const MatrixXd& X, const MatrixXd& Y) {
    fit(X, Y);
    return transform(X);
}

Params CCA::get_params() const {
    Params params;
    params["n_components"] = std::to_string(n_components_);
    params["scale"] = scale_ ? "true" : "false";
    params["max_iter"] = std::to_string(max_iter_);
    params["tol"] = std::to_string(tol_);
    return params;
}

Estimator& CCA::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    scale_ = utils::get_param_bool(params, "scale", scale_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    return *this;
}

PLSSVD::PLSSVD(int n_components, bool scale)
    : n_components_(n_components),
      scale_(scale),
      fitted_(false),
      n_features_(0),
      n_targets_(0) {}

Estimator& PLSSVD::fit(const MatrixXd& X, const VectorXd& y) {
    MatrixXd Y(X.rows(), 1);
    Y.col(0) = y;
    return fit(X, Y);
}

Estimator& PLSSVD::fit(const MatrixXd& X, const MatrixXd& Y) {
    validate_xy(X, Y);
    n_features_ = static_cast<int>(X.cols());
    n_targets_ = static_cast<int>(Y.cols());

    MatrixXd Xs;
    MatrixXd Ys;
    center_scale(X, scale_, x_mean_, x_std_, Xs);
    center_scale(Y, scale_, y_mean_, y_std_, Ys);

    n_components_ = resolve_components(n_components_, static_cast<int>(X.rows()), n_features_, n_targets_);

    MatrixXd cross_cov = Xs.transpose() * Ys;
    Eigen::JacobiSVD<MatrixXd> svd(cross_cov, Eigen::ComputeThinU | Eigen::ComputeThinV);
    MatrixXd U = svd.matrixU();
    MatrixXd V = svd.matrixV();
    int max_comp = std::min(static_cast<int>(U.cols()), static_cast<int>(V.cols()));
    int n_comp = std::min(n_components_, max_comp);
    n_components_ = n_comp;

    x_weights_ = U.leftCols(n_comp);
    y_weights_ = V.leftCols(n_comp);
    x_scores_ = Xs * x_weights_;
    y_scores_ = Ys * y_weights_;

    fitted_ = true;
    return *this;
}

MatrixXd PLSSVD::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PLSSVD must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd Xs = X.rowwise() - x_mean_.transpose();
    if (scale_) {
        Xs = Xs.array().rowwise() / x_std_.transpose().array();
    }
    return Xs * x_weights_;
}

MatrixXd PLSSVD::transform_y(const MatrixXd& Y) const {
    if (!fitted_) {
        throw std::runtime_error("PLSSVD must be fitted before transform_y");
    }
    if (Y.cols() != n_targets_) {
        throw std::invalid_argument("Y must have the same number of targets as training data");
    }
    MatrixXd Ys = Y.rowwise() - y_mean_.transpose();
    if (scale_) {
        Ys = Ys.array().rowwise() / y_std_.transpose().array();
    }
    return Ys * y_weights_;
}

MatrixXd PLSSVD::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("PLSSVD does not support inverse_transform");
}

MatrixXd PLSSVD::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd PLSSVD::fit_transform(const MatrixXd& X, const MatrixXd& Y) {
    fit(X, Y);
    return transform(X);
}

Params PLSSVD::get_params() const {
    Params params;
    params["n_components"] = std::to_string(n_components_);
    params["scale"] = scale_ ? "true" : "false";
    return params;
}

Estimator& PLSSVD::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    scale_ = utils::get_param_bool(params, "scale", scale_);
    return *this;
}

} // namespace cross_decomposition
} // namespace ingenuityml
