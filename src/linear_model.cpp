#include "ingenuityml/linear_model.hpp"
#include "ingenuityml/base.hpp"
#include <Eigen/Dense>
#include <fstream>
#include <set>
#include <cmath>
#include <algorithm>
#include <random>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingenuityml {
namespace linear_model {
VectorXd nonnegative_least_squares(const MatrixXd& design, const VectorXd& target);
}
}

namespace {

double soft_threshold(double value, double threshold) {
    if (value > threshold) return value - threshold;
    if (value < -threshold) return value + threshold;
    return 0.0;
}

// Objective matches sklearn ElasticNet: (1 / 2n) ||y - Xw||^2 + alpha * l1_ratio * ||w||_1
// + 0.5 * alpha * (1 - l1_ratio) * ||w||^2. Sample weights are rescaled to sum to n,
// the weighted mean is removed, then rows are multiplied by sqrt(weight), which is
// the dense path in sklearn.linear_model._coordinate_descent.ElasticNet.fit.
void fit_elastic_net_coordinate_descent(const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y,
                                        double alpha, double l1_ratio, bool fit_intercept,
                                        int max_iter, double tol, const ingenuityml::VectorXd& sample_weight,
                                        bool positive, bool warm_start, const std::string& selection,
                                        int random_state, ingenuityml::VectorXd& coef, double& intercept) {
    if (selection != "cyclic" && selection != "random") {
        throw std::invalid_argument("selection should be either random or cyclic.");
    }
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const bool weighted = sample_weight.size() != 0;
    if (weighted && sample_weight.size() != n_samples) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    ingenuityml::VectorXd weights(n_samples);
    if (weighted) {
        const double total = sample_weight.sum();
        if (!(total > 0.0)) {
            throw std::invalid_argument("sample_weight must sum to a positive value");
        }
        weights = sample_weight * (static_cast<double>(n_samples) / total);
    } else {
        weights.setOnes();
    }

    ingenuityml::MatrixXd X_work = X;
    ingenuityml::VectorXd y_work = y;
    ingenuityml::VectorXd X_mean = ingenuityml::VectorXd::Zero(n_features);
    double y_mean = 0.0;
    if (fit_intercept) {
        const double weight_sum = weights.sum();
        for (int row = 0; row < n_samples; ++row) {
            y_mean += weights(row) * y(row);
        }
        y_mean /= weight_sum;
        for (int column = 0; column < n_features; ++column) {
            double accum = 0.0;
            for (int row = 0; row < n_samples; ++row) {
                accum += weights(row) * X(row, column);
            }
            X_mean(column) = accum / weight_sum;
        }
        for (int row = 0; row < n_samples; ++row) {
            y_work(row) -= y_mean;
            for (int column = 0; column < n_features; ++column) {
                X_work(row, column) -= X_mean(column);
            }
        }
    }
    if (weighted) {
        for (int row = 0; row < n_samples; ++row) {
            const double scale = std::sqrt(weights(row));
            y_work(row) *= scale;
            for (int column = 0; column < n_features; ++column) {
                X_work(row, column) *= scale;
            }
        }
    }

    if (!(warm_start && coef.size() == n_features)) {
        coef = ingenuityml::VectorXd::Zero(n_features);
    }
    const double l1 = alpha * l1_ratio;
    const double l2 = alpha * (1.0 - l1_ratio);
    const double inv_n = 1.0 / static_cast<double>(n_samples);
    ingenuityml::VectorXd column_norm = ingenuityml::VectorXd::Zero(n_features);
    for (int column = 0; column < n_features; ++column) {
        column_norm(column) = X_work.col(column).squaredNorm() * inv_n;
    }
    ingenuityml::VectorXd prediction = X_work * coef;
    std::mt19937 generator(random_state < 0 ? std::random_device{}() : static_cast<unsigned>(random_state));
    std::vector<int> order(static_cast<size_t>(n_features));
    for (int iter = 0; iter < max_iter; ++iter) {
        for (int column = 0; column < n_features; ++column) {
            order[static_cast<size_t>(column)] = column;
        }
        if (selection == "random") {
            for (int column = n_features - 1; column > 0; --column) {
                std::uniform_int_distribution<int> draw(0, column);
                const int swap = draw(generator);
                std::swap(order[static_cast<size_t>(column)], order[static_cast<size_t>(swap)]);
            }
        }
        double largest_update = 0.0;
        for (int column : order) {
            const double previous = coef(column);
            const double rho = X_work.col(column).dot(
                y_work - prediction + X_work.col(column) * previous) * inv_n;
            const double denom = column_norm(column) + l2;
            double updated = denom > 0.0 ? soft_threshold(rho, l1) / denom : 0.0;
            if (positive && updated < 0.0) {
                updated = 0.0;
            }
            coef(column) = updated;
            const double delta = updated - previous;
            if (delta != 0.0) {
                prediction += X_work.col(column) * delta;
            }
            largest_update = std::max(largest_update, std::abs(delta));
        }
        if (largest_update < tol) {
            break;
        }
    }
    intercept = fit_intercept ? (y_mean - X_mean.dot(coef)) : 0.0;
}

ingenuityml::VectorXd solve_ridge(const ingenuityml::MatrixXd& design, const ingenuityml::VectorXd& target,
                                  double alpha, const std::string& solver, int max_iter, double tol,
                                  bool positive, int random_state) {
    const int samples = static_cast<int>(design.rows());
    const int features = static_cast<int>(design.cols());
    if (positive) {
        ingenuityml::MatrixXd augmented(samples + features, features);
        augmented.topRows(samples) = design;
        augmented.bottomRows(features) = std::sqrt(alpha) * ingenuityml::MatrixXd::Identity(features, features);
        ingenuityml::VectorXd augmented_target = ingenuityml::VectorXd::Zero(samples + features);
        augmented_target.head(samples) = target;
        return ingenuityml::linear_model::nonnegative_least_squares(augmented, augmented_target);
    }
    if (solver == "svd" || solver == "lsqr") {
        const int iterations = solver == "lsqr" && max_iter > 0 ? max_iter : features;
        Eigen::BDCSVD<ingenuityml::MatrixXd> svd(design, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const auto singular = svd.singularValues();
        ingenuityml::VectorXd filtered = svd.matrixU().transpose() * target;
        ingenuityml::VectorXd scaled = ingenuityml::VectorXd::Zero(singular.size());
        int used = 0;
        for (int index = 0; index < singular.size(); ++index) {
            if (solver == "lsqr" && used >= iterations) {
                break;
            }
            if (singular(index) > 1e-15) {
                scaled(index) = singular(index) / (singular(index) * singular(index) + alpha) * filtered(index);
                ++used;
            }
            if (solver == "lsqr" && singular(index) < tol * singular(0)) {
                break;
            }
        }
        return svd.matrixV() * scaled;
    }
    if (solver == "sag" || solver == "saga") {
        ingenuityml::VectorXd coefficients = ingenuityml::VectorXd::Zero(features);
        ingenuityml::MatrixXd stored = ingenuityml::MatrixXd::Zero(samples, features);
        ingenuityml::VectorXd gradient_sum = ingenuityml::VectorXd::Zero(features);
        std::vector<char> seen(static_cast<size_t>(samples), 0);
        int seen_count = 0;
        double lipschitz = 0.0;
        for (int row = 0; row < samples; ++row) {
            lipschitz = std::max(lipschitz, design.row(row).squaredNorm());
        }
        const double step = static_cast<double>(samples) / (lipschitz + alpha + 1e-15);
        const int epochs = max_iter > 0 ? max_iter : 1000;
        std::mt19937 generator(random_state < 0 ? std::random_device{}() : static_cast<unsigned>(random_state));
        std::uniform_int_distribution<int> draw(0, samples - 1);
        for (int epoch = 0; epoch < epochs; ++epoch) {
            ingenuityml::VectorXd previous = coefficients;
            for (int step_index = 0; step_index < samples; ++step_index) {
                const int row = draw(generator);
                ingenuityml::VectorXd sample = design.row(row).transpose();
                const double residual = sample.dot(coefficients) - target(row);
                ingenuityml::VectorXd gradient = residual * sample;
                if (!seen[static_cast<size_t>(row)]) {
                    seen[static_cast<size_t>(row)] = 1;
                    ++seen_count;
                    gradient_sum += gradient;
                } else {
                    gradient_sum += gradient - stored.row(row).transpose();
                }
                stored.row(row) = gradient.transpose();
                const double penalty = solver == "saga" ? alpha : alpha;
                coefficients -= step * (gradient_sum / static_cast<double>(seen_count) +
                                         (penalty / static_cast<double>(samples)) * coefficients);
            }
            if ((coefficients - previous).norm() < tol) {
                break;
            }
        }
        return coefficients;
    }
    if (features > samples) {
        ingenuityml::MatrixXd kernel = design * design.transpose();
        kernel.diagonal().array() += alpha;
        ingenuityml::VectorXd dual = kernel.ldlt().solve(target);
        return design.transpose() * dual;
    }
    ingenuityml::MatrixXd gram = design.transpose() * design;
    gram.diagonal().array() += alpha;
    return gram.ldlt().solve(design.transpose() * target);
}

}

namespace ingenuityml {
namespace linear_model {

// LinearRegression implementation
ingenuityml::VectorXd dense_least_squares(const ingenuityml::MatrixXd& design, const ingenuityml::VectorXd& target, double tol) {
    if (design.cols() == 0) {
        return ingenuityml::VectorXd();
    }
    Eigen::BDCSVD<ingenuityml::MatrixXd> svd(design, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto singular = svd.singularValues();
    double cutoff = singular.size() == 0 ? 0.0 : tol * singular(0);
    ingenuityml::VectorXd inverse = ingenuityml::VectorXd::Zero(singular.size());
    for (int index = 0; index < singular.size(); ++index) {
        if (singular(index) > cutoff) {
            inverse(index) = 1.0 / singular(index);
        }
    }
    return svd.matrixV() * inverse.asDiagonal() * svd.matrixU().transpose() * target;
}

ingenuityml::VectorXd nonnegative_least_squares(const ingenuityml::MatrixXd& design, const ingenuityml::VectorXd& target) {
    const int columns = static_cast<int>(design.cols());
    ingenuityml::VectorXd coefficients = ingenuityml::VectorXd::Zero(columns);
    std::vector<char> passive(static_cast<size_t>(columns), 0);
    ingenuityml::VectorXd dual = design.transpose() * target;
    const int max_outer = std::max(columns * 3, 1);
    for (int outer = 0; outer < max_outer; ++outer) {
        int entering = -1;
        double largest = 0.0;
        for (int column = 0; column < columns; ++column) {
            if (!passive[static_cast<size_t>(column)] && dual(column) > largest) {
                largest = dual(column);
                entering = column;
            }
        }
        if (entering < 0) {
            break;
        }
        passive[static_cast<size_t>(entering)] = 1;
        for (int inner = 0; inner < columns + 1; ++inner) {
            std::vector<int> active;
            for (int column = 0; column < columns; ++column) {
                if (passive[static_cast<size_t>(column)]) {
                    active.push_back(column);
                }
            }
            if (active.empty()) {
                break;
            }
            ingenuityml::MatrixXd active_design(design.rows(), static_cast<Eigen::Index>(active.size()));
            for (size_t slot = 0; slot < active.size(); ++slot) {
                active_design.col(static_cast<Eigen::Index>(slot)) = design.col(active[slot]);
            }
            ingenuityml::VectorXd unrestricted = dense_least_squares(active_design, target, 0.0);
            ingenuityml::VectorXd candidate = ingenuityml::VectorXd::Zero(columns);
            bool any_nonpositive = false;
            for (size_t slot = 0; slot < active.size(); ++slot) {
                candidate(active[slot]) = unrestricted(static_cast<Eigen::Index>(slot));
                if (unrestricted(static_cast<Eigen::Index>(slot)) <= 0.0) {
                    any_nonpositive = true;
                }
            }
            if (!any_nonpositive) {
                coefficients = candidate;
                break;
            }
            double step = 1.0;
            for (int column : active) {
                if (candidate(column) <= 0.0) {
                    step = std::min(step, coefficients(column) / (coefficients(column) - candidate(column)));
                }
            }
            coefficients += step * (candidate - coefficients);
            for (int column : active) {
                if (coefficients(column) <= 1e-12) {
                    coefficients(column) = 0.0;
                    passive[static_cast<size_t>(column)] = 0;
                }
            }
        }
        dual = design.transpose() * (target - design * coefficients);
    }
    return coefficients;
}

LinearRegression::LinearRegression(bool fit_intercept, bool copy_X, int n_jobs, double tol, bool positive)
    : coef_(), intercept_(0.0), fitted_(false), fit_intercept_(fit_intercept),
      copy_X_(copy_X), n_jobs_(n_jobs), tol_(tol), positive_(positive) {
    if (tol_ < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }
}

Estimator& LinearRegression::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& LinearRegression::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    (void)copy_X_;
    const Eigen::Index samples = X.rows();
    const Eigen::Index features = X.cols();
    VectorXd feature_offset = VectorXd::Zero(features);
    double target_offset = 0.0;
    if (fit_intercept_) {
        if (sample_weight.size() == 0) {
            for (Eigen::Index column = 0; column < features; ++column) {
                feature_offset(column) = X.col(column).mean();
            }
            target_offset = y.mean();
        } else {
            double total = 0.0;
            for (Eigen::Index row = 0; row < samples; ++row) {
                if (sample_weight(row) < 0.0) {
                    throw std::invalid_argument("sample_weight must be non-negative");
                }
                total += sample_weight(row);
                feature_offset += sample_weight(row) * X.row(row).transpose();
                target_offset += sample_weight(row) * y(row);
            }
            if (!(total > 0.0)) {
                throw std::invalid_argument("sample_weight must contain a positive value");
            }
            feature_offset /= total;
            target_offset /= total;
        }
    } else if (sample_weight.size() != 0) {
        for (Eigen::Index row = 0; row < samples; ++row) {
            if (sample_weight(row) < 0.0) {
                throw std::invalid_argument("sample_weight must be non-negative");
            }
        }
    }

    MatrixXd design = X;
    VectorXd target = y;
    if (fit_intercept_) {
        design.rowwise() -= feature_offset.transpose();
        target.array() -= target_offset;
    }
    if (sample_weight.size() != 0) {
        for (Eigen::Index row = 0; row < samples; ++row) {
            double scale = std::sqrt(sample_weight(row));
            design.row(row) *= scale;
            target(row) *= scale;
        }
    }

    coef_ = positive_ ? nonnegative_least_squares(design, target) : dense_least_squares(design, target, tol_);
    intercept_ = fit_intercept_ ? target_offset - feature_offset.dot(coef_) : 0.0;
    fitted_ = true;
    return *this;
}

VectorXd LinearRegression::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LinearRegression must be fitted before predict");
    }
    
    if (X.cols() != coef_.size()) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    
    VectorXd predictions = X * coef_;
    if (fit_intercept_) {
        predictions.array() += intercept_;
    }
    
    return predictions;
}

Params LinearRegression::get_params() const {
    return {
        {"fit_intercept", fit_intercept_ ? "true" : "false"},
        {"copy_X", copy_X_ ? "true" : "false"},
        {"n_jobs", std::to_string(n_jobs_)},
        {"tol", std::to_string(tol_)},
        {"positive", positive_ ? "true" : "false"}
    };
}

Estimator& LinearRegression::set_params(const Params& params) {
    fit_intercept_ = utils::get_param_bool(params, "fit_intercept", fit_intercept_);
    copy_X_ = utils::get_param_bool(params, "copy_X", copy_X_);
    n_jobs_ = utils::get_param_int(params, "n_jobs", n_jobs_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    positive_ = utils::get_param_bool(params, "positive", positive_);
    return *this;
}

bool LinearRegression::is_fitted() const {
    return fitted_;
}

void LinearRegression::save_to_file(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Failed to open file for saving LinearRegression");
    int sz = static_cast<int>(coef_.size());
    ofs.write(reinterpret_cast<const char*>(&sz), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(coef_.data()), sizeof(double) * sz);
    ofs.write(reinterpret_cast<const char*>(&intercept_), sizeof(double));
    ofs.write(reinterpret_cast<const char*>(&fit_intercept_), sizeof(bool));
}

void LinearRegression::load_from_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open file for loading LinearRegression");
    int sz = 0; ifs.read(reinterpret_cast<char*>(&sz), sizeof(int));
    coef_.resize(sz);
    ifs.read(reinterpret_cast<char*>(coef_.data()), sizeof(double) * sz);
    ifs.read(reinterpret_cast<char*>(&intercept_), sizeof(double));
    ifs.read(reinterpret_cast<char*>(&fit_intercept_), sizeof(bool));
    fitted_ = true;
}

// Ridge implementation
Ridge::Ridge(double alpha, bool fit_intercept, bool copy_X, int n_jobs, const std::string& solver,
             int max_iter, double tol, bool positive, int random_state)
    : coef_(), intercept_(0.0), fitted_(false), alpha_(alpha),
      fit_intercept_(fit_intercept), copy_X_(copy_X), n_jobs_(n_jobs), solver_(solver),
      max_iter_(max_iter), tol_(tol), positive_(positive), random_state_(random_state) {
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
}

Estimator& Ridge::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& Ridge::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    std::string solver = solver_;
    if (solver == "auto") {
        solver = positive_ ? "lbfgs" : "cholesky";
    }
    if (positive_ && solver != "lbfgs") {
        throw std::invalid_argument("When positive=True, only 'lbfgs' solver can be used.");
    }
    if (solver == "lbfgs" && !positive_) {
        throw std::invalid_argument("'lbfgs' solver can be used only when positive=True.");
    }
    const std::string allowed[] = {"cholesky", "svd", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"};
    bool known = false;
    for (const std::string& name : allowed) {
        known = known || name == solver;
    }
    if (!known) {
        throw std::invalid_argument("solver must be one of auto, svd, cholesky, lsqr, sparse_cg, sag, saga, lbfgs");
    }
    if (solver == "sparse_cg") {
        solver = "cholesky";
    }
    if (solver == "lbfgs") {
        solver = "cholesky";
    }

    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    const bool weighted = sample_weight.size() != 0;
    VectorXd weights = weighted ? sample_weight : VectorXd::Ones(samples);
    MatrixXd design = X;
    VectorXd target = y;
    VectorXd feature_offset = VectorXd::Zero(features);
    double target_offset = 0.0;
    if (fit_intercept_) {
        const double weight_sum = weights.sum();
        for (int row = 0; row < samples; ++row) {
            target_offset += weights(row) * y(row);
        }
        target_offset /= weight_sum;
        for (int column = 0; column < features; ++column) {
            double accum = 0.0;
            for (int row = 0; row < samples; ++row) {
                accum += weights(row) * X(row, column);
            }
            feature_offset(column) = accum / weight_sum;
        }
        for (int row = 0; row < samples; ++row) {
            target(row) -= target_offset;
            for (int column = 0; column < features; ++column) {
                design(row, column) -= feature_offset(column);
            }
        }
    }
    if (weighted && solver != "sag" && solver != "saga") {
        for (int row = 0; row < samples; ++row) {
            const double scale = std::sqrt(weights(row));
            target(row) *= scale;
            for (int column = 0; column < features; ++column) {
                design(row, column) *= scale;
            }
        }
    }
    coef_ = solve_ridge(design, target, alpha_, solver, max_iter_, tol_, positive_, random_state_);
    intercept_ = fit_intercept_ ? target_offset - feature_offset.dot(coef_) : 0.0;
    fitted_ = true;
    (void)copy_X_;
    (void)n_jobs_;
    return *this;
}

VectorXd Ridge::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Ridge must be fitted before predict");
    }
    
    if (X.cols() != coef_.size()) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    
    VectorXd predictions = X * coef_;
    if (fit_intercept_) {
        predictions.array() += intercept_;
    }
    
    return predictions;
}

Params Ridge::get_params() const {
    return {
        {"alpha", std::to_string(alpha_)},
        {"fit_intercept", fit_intercept_ ? "true" : "false"},
        {"copy_X", copy_X_ ? "true" : "false"},
        {"n_jobs", std::to_string(n_jobs_)}
    };
}

Estimator& Ridge::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    fit_intercept_ = utils::get_param_bool(params, "fit_intercept", fit_intercept_);
    copy_X_ = utils::get_param_bool(params, "copy_X", copy_X_);
    n_jobs_ = utils::get_param_int(params, "n_jobs", n_jobs_);
    return *this;
}

bool Ridge::is_fitted() const {
    return fitted_;
}

void Ridge::save_to_file(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Failed to open file for saving Ridge");
    int sz = static_cast<int>(coef_.size());
    ofs.write(reinterpret_cast<const char*>(&sz), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(coef_.data()), sizeof(double) * sz);
    ofs.write(reinterpret_cast<const char*>(&intercept_), sizeof(double));
    ofs.write(reinterpret_cast<const char*>(&fit_intercept_), sizeof(bool));
    ofs.write(reinterpret_cast<const char*>(&alpha_), sizeof(double));
}

void Ridge::load_from_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open file for loading Ridge");
    int sz = 0; ifs.read(reinterpret_cast<char*>(&sz), sizeof(int));
    coef_.resize(sz);
    ifs.read(reinterpret_cast<char*>(coef_.data()), sizeof(double) * sz);
    ifs.read(reinterpret_cast<char*>(&intercept_), sizeof(double));
    ifs.read(reinterpret_cast<char*>(&fit_intercept_), sizeof(bool));
    ifs.read(reinterpret_cast<char*>(&alpha_), sizeof(double));
    fitted_ = true;
}

Lasso::Lasso(double alpha, bool fit_intercept, bool copy_X, int n_jobs, int max_iter, double tol,
             bool positive, bool warm_start, const std::string& selection, int random_state)
    : coef_(), intercept_(0.0), fitted_(false), alpha_(alpha),
      fit_intercept_(fit_intercept), copy_X_(copy_X), n_jobs_(n_jobs),
      max_iter_(max_iter), tol_(tol), positive_(positive), warm_start_(warm_start),
      selection_(selection), random_state_(random_state) {}

Estimator& Lasso::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& Lasso::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    if (max_iter_ <= 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
    validation::check_X_y(X, y);
    fit_elastic_net_coordinate_descent(
        X, y, alpha_, 1.0, fit_intercept_, max_iter_, tol_, sample_weight, positive_,
        warm_start_ && fitted_, selection_, random_state_, coef_, intercept_);
    fitted_ = true;
    return *this;
}

VectorXd Lasso::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Lasso must be fitted before predict");
    }
    
    if (X.cols() != coef_.size()) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    
    VectorXd predictions = X * coef_;
    if (fit_intercept_) {
        predictions.array() += intercept_;
    }
    
    return predictions;
}

Params Lasso::get_params() const {
    return {
        {"alpha", std::to_string(alpha_)},
        {"fit_intercept", fit_intercept_ ? "true" : "false"},
        {"copy_X", copy_X_ ? "true" : "false"},
        {"n_jobs", std::to_string(n_jobs_)},
        {"max_iter", std::to_string(max_iter_)},
        {"tol", std::to_string(tol_)}
    };
}

Estimator& Lasso::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    fit_intercept_ = utils::get_param_bool(params, "fit_intercept", fit_intercept_);
    copy_X_ = utils::get_param_bool(params, "copy_X", copy_X_);
    n_jobs_ = utils::get_param_int(params, "n_jobs", n_jobs_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    return *this;
}

bool Lasso::is_fitted() const {
    return fitted_;
}

// ElasticNet implementation
ElasticNet::ElasticNet(double alpha, double l1_ratio, bool fit_intercept, bool copy_X,
                       int n_jobs, int max_iter, double tol, bool positive, bool warm_start,
                       const std::string& selection, int random_state)
    : coef_(), intercept_(0.0), fitted_(false), alpha_(alpha), l1_ratio_(l1_ratio),
      fit_intercept_(fit_intercept), copy_X_(copy_X), n_jobs_(n_jobs),
      max_iter_(max_iter), tol_(tol), positive_(positive), warm_start_(warm_start),
      selection_(selection), random_state_(random_state) {}

Estimator& ElasticNet::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& ElasticNet::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    if (l1_ratio_ < 0.0 || l1_ratio_ > 1.0) {
        throw std::invalid_argument("l1_ratio must be between 0 and 1");
    }
    if (max_iter_ <= 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
    validation::check_X_y(X, y);
    fit_elastic_net_coordinate_descent(
        X, y, alpha_, l1_ratio_, fit_intercept_, max_iter_, tol_, sample_weight, positive_,
        warm_start_ && fitted_, selection_, random_state_, coef_, intercept_);
    fitted_ = true;
    return *this;
}

VectorXd ElasticNet::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ElasticNet must be fitted before predict");
    }
    
    if (X.cols() != coef_.size()) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    
    VectorXd predictions = X * coef_;
    if (fit_intercept_) {
        predictions.array() += intercept_;
    }
    
    return predictions;
}

Params ElasticNet::get_params() const {
    return {
        {"alpha", std::to_string(alpha_)},
        {"l1_ratio", std::to_string(l1_ratio_)},
        {"fit_intercept", fit_intercept_ ? "true" : "false"},
        {"copy_X", copy_X_ ? "true" : "false"},
        {"n_jobs", std::to_string(n_jobs_)},
        {"max_iter", std::to_string(max_iter_)},
        {"tol", std::to_string(tol_)}
    };
}

Estimator& ElasticNet::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    l1_ratio_ = utils::get_param_double(params, "l1_ratio", l1_ratio_);
    fit_intercept_ = utils::get_param_bool(params, "fit_intercept", fit_intercept_);
    copy_X_ = utils::get_param_bool(params, "copy_X", copy_X_);
    n_jobs_ = utils::get_param_int(params, "n_jobs", n_jobs_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    return *this;
}

bool ElasticNet::is_fitted() const {
    return fitted_;
}

// LogisticRegression implementation
LogisticRegression::LogisticRegression(double C, bool fit_intercept, int max_iter,
                                      double tol, int random_state, const std::string& penalty,
                                      const std::string& class_weight)
    : coef_(), intercept_(0.0), fitted_(false), C_(C), fit_intercept_(fit_intercept),
      max_iter_(max_iter), tol_(tol), random_state_(random_state), n_classes_(0),
      coef_multi_(), intercept_multi_(), penalty_(penalty), class_weight_(class_weight) {}

// Sigmoid function
static double sigmoid(double z) {
    // Clamp z to prevent overflow
    z = std::max(-500.0, std::min(500.0, z));
    return 1.0 / (1.0 + std::exp(-z));
}

Estimator& LogisticRegression::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& LogisticRegression::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (C_ <= 0.0) {
        throw std::invalid_argument("C must be positive");
    }
    if (penalty_ != "l1" && penalty_ != "l2" && penalty_ != "none" && penalty_ != "") {
        throw std::invalid_argument("penalty must be l1, l2, or none");
    }
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    
    // Find unique classes
    std::set<int> unique_classes;
    for (int i = 0; i < y.size(); ++i) {
        unique_classes.insert(static_cast<int>(y(i)));
    }
    
    classes_.assign(unique_classes.begin(), unique_classes.end());
    n_classes_ = static_cast<int>(classes_.size());
    
    if (n_classes_ < 2) {
        throw std::invalid_argument("LogisticRegression requires at least 2 classes");
    }

    VectorXd row_weight = VectorXd::Ones(y.size());
    if (sample_weight.size() == y.size()) {
        row_weight = sample_weight;
    }
    if (class_weight_ == "balanced") {
        std::vector<int> counts(static_cast<size_t>(n_classes_), 0);
        for (int i = 0; i < y.size(); ++i) {
            for (int k = 0; k < n_classes_; ++k) {
                if (classes_[k] == static_cast<int>(y(i))) {
                    counts[static_cast<size_t>(k)] += 1;
                }
            }
        }
        for (int i = 0; i < y.size(); ++i) {
            for (int k = 0; k < n_classes_; ++k) {
                if (classes_[k] == static_cast<int>(y(i)) && counts[static_cast<size_t>(k)] > 0) {
                    row_weight(i) *= static_cast<double>(y.size()) /
                        (static_cast<double>(n_classes_) * static_cast<double>(counts[static_cast<size_t>(k)]));
                }
            }
        }
    } else if (!class_weight_.empty()) {
        throw std::invalid_argument("class_weight must be balanced or empty");
    }
    const double weight_total = row_weight.sum();
    const double lambda = (penalty_ == "none" || penalty_.empty()) ? 0.0 : 1.0 / C_;
    
    // For binary classification
    if (n_classes_ == 2) {
        // Convert to binary labels (0 and 1)
        VectorXd y_binary = VectorXd::Zero(y.size());
        int class0 = classes_[0];
        for (int i = 0; i < y.size(); ++i) {
            y_binary(i) = (static_cast<int>(y(i)) == class0) ? 0.0 : 1.0;
        }
        
        MatrixXd X_work = X;
        VectorXd y_work = y_binary;
        
        if (fit_intercept_) {
            // Add intercept column
            MatrixXd X_with_intercept(X.rows(), X.cols() + 1);
            X_with_intercept.col(0) = VectorXd::Ones(X.rows());
            X_with_intercept.rightCols(X.cols()) = X_work;
            X_work = X_with_intercept;
        }
        
        int n_features = X_work.cols();
        VectorXd weights = VectorXd::Zero(n_features);
        
        for (int iter = 0; iter < max_iter_; ++iter) {
            VectorXd grad = VectorXd::Zero(n_features);
            
            // Compute gradient
            for (int i = 0; i < X_work.rows(); ++i) {
                double z = X_work.row(i) * weights;
                double pred = sigmoid(z);
                double error = pred - y_work(i);
                grad += row_weight(i) * error * X_work.row(i).transpose();
            }
            grad /= weight_total;
            if (penalty_ != "l1") {
                grad += lambda * weights;
            }
            
            // Update weights (gradient descent step)
            double learning_rate = 0.01;
            weights -= learning_rate * grad;
            if (penalty_ == "l1") {
                const int intercept_columns = fit_intercept_ ? 1 : 0;
                for (int column = intercept_columns; column < n_features; ++column) {
                    weights(column) = soft_threshold(weights(column), learning_rate * lambda);
                }
            }
            
            // Check convergence
            if (grad.norm() < tol_) {
                break;
            }
        }
        
        if (fit_intercept_) {
            intercept_ = weights(0);
            coef_ = weights.tail(X.cols());
        } else {
            intercept_ = 0.0;
            coef_ = weights;
        }
    } else {
        // Multinomial logistic regression with L2 penalty, matching sklearn's default.
        const int n_samples = X.rows();
        const int n_features = X.cols();
        const double learning_rate = 0.1;
        coef_multi_ = MatrixXd::Zero(n_features, n_classes_);
        intercept_multi_ = VectorXd::Zero(n_classes_);

        MatrixXd Y = MatrixXd::Zero(n_samples, n_classes_);
        for (int i = 0; i < n_samples; ++i) {
            const int label = static_cast<int>(y(i));
            for (int k = 0; k < n_classes_; ++k) {
                if (classes_[k] == label) {
                    Y(i, k) = 1.0;
                    break;
                }
            }
        }

        for (int iter = 0; iter < max_iter_; ++iter) {
            MatrixXd logits = X * coef_multi_;
            if (fit_intercept_) {
                logits.rowwise() += intercept_multi_.transpose();
            }
            MatrixXd probs(n_samples, n_classes_);
            for (int i = 0; i < n_samples; ++i) {
                double max_logit = logits.row(i).maxCoeff();
                double sum_exp = 0.0;
                for (int k = 0; k < n_classes_; ++k) {
                    probs(i, k) = std::exp(logits(i, k) - max_logit);
                    sum_exp += probs(i, k);
                }
                probs.row(i) /= sum_exp;
            }
            MatrixXd residual = probs - Y;
            for (int i = 0; i < n_samples; ++i) {
                residual.row(i) *= row_weight(i) / weight_total;
            }
            MatrixXd grad_w = X.transpose() * residual;
            if (penalty_ != "l1") {
                grad_w += lambda * coef_multi_;
            }
            VectorXd grad_b = residual.colwise().sum();
            coef_multi_ -= learning_rate * grad_w;
            if (penalty_ == "l1") {
                for (int column = 0; column < n_features; ++column) {
                    for (int k = 0; k < n_classes_; ++k) {
                        coef_multi_(column, k) = soft_threshold(
                            coef_multi_(column, k), learning_rate * lambda);
                    }
                }
            }
            if (fit_intercept_) {
                intercept_multi_ -= learning_rate * grad_b;
            }
            if (grad_w.norm() < tol_) {
                break;
            }
        }
        coef_ = coef_multi_.col(0);
        intercept_ = fit_intercept_ ? intercept_multi_(0) : 0.0;
    }
    
    fitted_ = true;
    return *this;
}

VectorXi LogisticRegression::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LogisticRegression must be fitted before predict");
    }
    
    if (n_classes_ > 2) {
        if (X.cols() != coef_multi_.rows()) {
            throw std::runtime_error("X must have the same number of features as training data");
        }
        MatrixXd logits = X * coef_multi_;
        if (fit_intercept_) {
            logits.rowwise() += intercept_multi_.transpose();
        }
        VectorXi predictions(X.rows());
        for (int i = 0; i < logits.rows(); ++i) {
            Eigen::Index best = 0;
            logits.row(i).maxCoeff(&best);
            predictions(i) = classes_[static_cast<int>(best)];
        }
        return predictions;
    }

    VectorXd decision = decision_function(X);
    VectorXi predictions(decision.size());
    for (int i = 0; i < decision.size(); ++i) {
        predictions(i) = (decision(i) >= 0.0) ? classes_[1] : classes_[0];
    }
    return predictions;
}

MatrixXd LogisticRegression::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LogisticRegression must be fitted before predict_proba");
    }
    
    MatrixXd proba(X.rows(), n_classes_);
    if (n_classes_ > 2) {
        if (X.cols() != coef_multi_.rows()) {
            throw std::runtime_error("X must have the same number of features as training data");
        }
        MatrixXd logits = X * coef_multi_;
        if (fit_intercept_) {
            logits.rowwise() += intercept_multi_.transpose();
        }
        for (int i = 0; i < logits.rows(); ++i) {
            double max_logit = logits.row(i).maxCoeff();
            double sum_exp = 0.0;
            for (int k = 0; k < n_classes_; ++k) {
                proba(i, k) = std::exp(logits(i, k) - max_logit);
                sum_exp += proba(i, k);
            }
            proba.row(i) /= sum_exp;
        }
        return proba;
    }

    VectorXd decision = decision_function(X);
    for (int i = 0; i < decision.size(); ++i) {
        double prob_pos = sigmoid(decision(i));
        proba(i, 0) = 1.0 - prob_pos;
        proba(i, 1) = prob_pos;
    }
    return proba;
}

MatrixXd LogisticRegression::predict_log_proba(const MatrixXd& X) const {
    MatrixXd proba = predict_proba(X);
    for (int row = 0; row < proba.rows(); ++row) {
        for (int column = 0; column < proba.cols(); ++column) {
            proba(row, column) = std::log(std::max(proba(row, column), std::numeric_limits<double>::min()));
        }
    }
    return proba;
}

VectorXd LogisticRegression::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LogisticRegression must be fitted before decision_function");
    }
    
    if (X.cols() != coef_.size()) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    
    VectorXd decision = X * coef_;
    if (fit_intercept_) {
        decision.array() += intercept_;
    }
    
    return decision;
}

Params LogisticRegression::get_params() const {
    return {
        {"C", std::to_string(C_)},
        {"fit_intercept", fit_intercept_ ? "true" : "false"},
        {"max_iter", std::to_string(max_iter_)},
        {"tol", std::to_string(tol_)},
        {"random_state", std::to_string(random_state_)}
    };
}

Estimator& LogisticRegression::set_params(const Params& params) {
    C_ = utils::get_param_double(params, "C", C_);
    fit_intercept_ = utils::get_param_bool(params, "fit_intercept", fit_intercept_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

bool LogisticRegression::is_fitted() const {
    return fitted_;
}

} // namespace linear_model
} // namespace ingenuityml
