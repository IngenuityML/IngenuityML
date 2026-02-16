#include "ingenuityml/covariance.hpp"
#include "ingenuityml/model_selection.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ingenuityml {
namespace covariance {

namespace {

constexpr double kMachineEps = 2.2204460492503131e-16;

MatrixXd empirical_covariance(const MatrixXd& X, bool assume_centered) {
    if (assume_centered) {
        return (X.transpose() * X) / static_cast<double>(X.rows());
    }
    MatrixXd centered = X.rowwise() - X.colwise().mean();
    return (centered.transpose() * centered) / static_cast<double>(X.rows());
}

MatrixXd symmetric_inverse(const MatrixXd& matrix) {
    Eigen::LLT<MatrixXd> llt(matrix);
    if (llt.info() == Eigen::Success) {
        return llt.solve(MatrixXd::Identity(matrix.rows(), matrix.cols()));
    }
    Eigen::SelfAdjointEigenSolver<MatrixXd> solver(matrix);
    const VectorXd& values = solver.eigenvalues();
    double cutoff = kMachineEps * static_cast<double>(matrix.rows()) * values.cwiseAbs().maxCoeff();
    VectorXd inverted = VectorXd::Zero(values.size());
    for (int index = 0; index < values.size(); ++index) {
        if (std::abs(values(index)) > cutoff) {
            inverted(index) = 1.0 / values(index);
        }
    }
    return solver.eigenvectors() * inverted.asDiagonal() * solver.eigenvectors().transpose();
}

double log_abs_det(const MatrixXd& matrix) {
    Eigen::LLT<MatrixXd> llt(matrix);
    if (llt.info() != Eigen::Success) {
        return -std::numeric_limits<double>::infinity();
    }
    double log_det = 0.0;
    for (int index = 0; index < matrix.rows(); ++index) {
        log_det += std::log(llt.matrixL()(index, index));
    }
    return 2.0 * log_det;
}

double gaussian_log_likelihood(const MatrixXd& emp_cov, const MatrixXd& precision) {
    double log_det = log_abs_det(precision);
    if (!std::isfinite(log_det)) {
        return -std::numeric_limits<double>::infinity();
    }
    double trace_term = (emp_cov.array() * precision.array()).sum();
    double likelihood = -trace_term + log_det;
    likelihood -= static_cast<double>(precision.rows()) * std::log(2.0 * 3.14159265358979323846);
    return likelihood / 2.0;
}

double dual_gap(const VectorXd& weights, double alpha, const VectorXd& gram_weights, const VectorXd& target,
                double target_norm2) {
    double target_dot = weights.dot(target);
    double quadratic = weights.dot(gram_weights);
    double residual_norm2 = target_norm2 + quadratic - 2.0 * target_dot;
    double residual_dot_target = target_norm2 - target_dot;
    double dual_norm = (target - gram_weights).cwiseAbs().maxCoeff();
    double primal = 0.5 * residual_norm2 + alpha * weights.cwiseAbs().sum();
    double scale = dual_norm > alpha ? alpha / dual_norm : 1.0;
    double dual = -0.5 * scale * scale * residual_norm2 + scale * residual_dot_target;
    return primal - dual;
}

VectorXd elastic_net_gram(VectorXd weights, double alpha, const MatrixXd& gram, const VectorXd& target, int max_iter,
                          double tol) {
    VectorXd gram_weights = gram * weights;
    const double target_norm2 = target.squaredNorm();
    const double gap_tol = tol * target_norm2;
    double initial_gap = dual_gap(weights, alpha, gram_weights, target, target_norm2);
    if (initial_gap >= 0.0 && initial_gap <= gap_tol) {
        return weights;
    }
    const int features = static_cast<int>(weights.size());
    for (int iteration = 0; iteration < max_iter; ++iteration) {
        double max_weight = 0.0;
        double max_step = 0.0;
        for (int feature = 0; feature < features; ++feature) {
            if (gram(feature, feature) == 0.0) {
                continue;
            }
            double previous = weights(feature);
            double residual = target(feature) - gram_weights(feature) + previous * gram(feature, feature);
            double updated = std::copysign(std::max(std::abs(residual) - alpha, 0.0), residual) / gram(feature, feature);
            if (updated != previous) {
                gram_weights += (updated - previous) * gram.col(feature);
            }
            weights(feature) = updated;
            max_step = std::max(max_step, std::abs(updated - previous));
            max_weight = std::max(max_weight, std::abs(updated));
        }
        if (max_weight == 0.0 || max_step / max_weight <= tol || iteration == max_iter - 1) {
            if (dual_gap(weights, alpha, gram_weights, target, target_norm2) <= gap_tol) {
                break;
            }
        }
    }
    return weights;
}

struct GlassoFit {
    MatrixXd covariance;
    MatrixXd precision;
    int n_iter;
};

GlassoFit graphical_lasso(const MatrixXd& emp_cov, double alpha, const MatrixXd* cov_init, double tol, double enet_tol,
                          int max_iter, double eps) {
    const int features = static_cast<int>(emp_cov.rows());
    if (alpha == 0.0) {
        return {emp_cov, symmetric_inverse(emp_cov), 0};
    }
    MatrixXd covariance = cov_init == nullptr ? emp_cov : *cov_init;
    VectorXd diagonal = emp_cov.diagonal();
    covariance *= 0.95;
    covariance.diagonal() = diagonal;
    MatrixXd precision = symmetric_inverse(covariance);
    int iterations = 0;
    double gap = std::numeric_limits<double>::infinity();
    const int inner_iterations = std::max(20, max_iter);
    for (int iteration = 0; iteration < max_iter; ++iteration) {
        iterations = iteration + 1;
        for (int column = 0; column < features; ++column) {
            const int rest = features - 1;
            MatrixXd sub(rest, rest);
            VectorXd target(rest);
            VectorXd coefs(rest);
            std::vector<int> others;
            others.reserve(static_cast<size_t>(rest));
            for (int feature = 0; feature < features; ++feature) {
                if (feature != column) {
                    others.push_back(feature);
                }
            }
            for (int row = 0; row < rest; ++row) {
                target(row) = emp_cov(column, others[static_cast<size_t>(row)]);
                coefs(row) = -precision(others[static_cast<size_t>(row)], column) /
                             (precision(column, column) + 1000.0 * eps);
                for (int col = 0; col < rest; ++col) {
                    sub(row, col) = covariance(others[static_cast<size_t>(row)], others[static_cast<size_t>(col)]);
                }
            }
            coefs = elastic_net_gram(coefs, alpha, sub, target, inner_iterations, enet_tol);
            double explained = 0.0;
            for (int row = 0; row < rest; ++row) {
                explained += covariance(others[static_cast<size_t>(row)], column) * coefs(row);
            }
            precision(column, column) = 1.0 / (covariance(column, column) - explained);
            for (int row = 0; row < rest; ++row) {
                double value = -precision(column, column) * coefs(row);
                precision(others[static_cast<size_t>(row)], column) = value;
                precision(column, others[static_cast<size_t>(row)]) = value;
            }
            VectorXd updated = sub * coefs;
            for (int row = 0; row < rest; ++row) {
                covariance(column, others[static_cast<size_t>(row)]) = updated(row);
                covariance(others[static_cast<size_t>(row)], column) = updated(row);
            }
        }
        if (!precision.allFinite()) {
            throw std::runtime_error("GraphicalLasso failed because the system is ill-conditioned");
        }
        gap = (emp_cov.array() * precision.array()).sum() - static_cast<double>(features);
        gap += alpha * (precision.cwiseAbs().sum() - precision.diagonal().cwiseAbs().sum());
        if (std::abs(gap) < tol) {
            break;
        }
    }
    return {covariance, precision, iterations};
}

MatrixXd rows_of(const MatrixXd& X, const std::vector<int>& rows) {
    MatrixXd out(static_cast<int>(rows.size()), X.cols());
    for (size_t row = 0; row < rows.size(); ++row) {
        out.row(static_cast<int>(row)) = X.row(rows[row]);
    }
    return out;
}

double alpha_max(const MatrixXd& emp_cov) {
    MatrixXd off = emp_cov;
    off.diagonal().setZero();
    return off.cwiseAbs().maxCoeff();
}

std::vector<double> log_space(double start, double stop, int count) {
    std::vector<double> values(static_cast<size_t>(count));
    if (count == 1) {
        values[0] = start;
        return values;
    }
    double log_start = std::log10(start);
    double log_stop = std::log10(stop);
    for (int index = 0; index < count; ++index) {
        double step = log_start + (log_stop - log_start) * static_cast<double>(index) / static_cast<double>(count - 1);
        values[static_cast<size_t>(index)] = std::pow(10.0, step);
    }
    return values;
}

} // namespace

GraphicalLasso::GraphicalLasso(double alpha, double tol, double enet_tol, int max_iter, bool assume_centered)
    : alpha_(alpha), tol_(tol), enet_tol_(enet_tol), max_iter_(max_iter), assume_centered_(assume_centered) {
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
}

Estimator& GraphicalLasso::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (X.rows() < 2 || X.cols() < 2) {
        throw std::invalid_argument("GraphicalLasso requires at least 2 samples and 2 features");
    }
    location_ = assume_centered_ ? VectorXd::Zero(X.cols()) : VectorXd(X.colwise().mean());
    MatrixXd emp_cov = empirical_covariance(X, assume_centered_);
    GlassoFit fitted = graphical_lasso(emp_cov, alpha_, nullptr, tol_, enet_tol_, max_iter_, kMachineEps);
    covariance_ = fitted.covariance;
    precision_ = fitted.precision;
    n_iter_ = fitted.n_iter;
    fitted_ = true;
    return *this;
}

Params GraphicalLasso::get_params() const {
    return {{"alpha", std::to_string(alpha_)},
            {"tol", std::to_string(tol_)},
            {"enet_tol", std::to_string(enet_tol_)},
            {"max_iter", std::to_string(max_iter_)},
            {"assume_centered", assume_centered_ ? "true" : "false"}};
}

Estimator& GraphicalLasso::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    enet_tol_ = utils::get_param_double(params, "enet_tol", enet_tol_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    assume_centered_ = utils::get_param_bool(params, "assume_centered", assume_centered_);
    return *this;
}

GraphicalLassoCV::GraphicalLassoCV(std::vector<double> alphas, int n_alphas, int n_refinements, int cv, double tol,
                                   double enet_tol, int max_iter, bool assume_centered)
    : alphas_(std::move(alphas)), n_alphas_(n_alphas), n_refinements_(n_refinements), cv_(cv), tol_(tol),
      enet_tol_(enet_tol), max_iter_(max_iter), assume_centered_(assume_centered) {
    if (cv_ < 2) {
        throw std::invalid_argument("cv must be at least 2");
    }
    if (n_alphas_ < 1 || n_refinements_ < 1) {
        throw std::invalid_argument("n_alphas and n_refinements must be at least 1");
    }
}

Estimator& GraphicalLassoCV::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (X.cols() < 2) {
        throw std::invalid_argument("GraphicalLassoCV requires at least 2 features");
    }
    location_ = assume_centered_ ? VectorXd::Zero(X.cols()) : VectorXd(X.colwise().mean());
    MatrixXd emp_cov = empirical_covariance(X, assume_centered_);
    const bool explicit_alphas = !alphas_.empty();
    int refinements = explicit_alphas ? 1 : n_refinements_;
    std::vector<double> alphas = alphas_;
    if (!explicit_alphas) {
        double high = alpha_max(emp_cov);
        double low = 1e-2 * high;
        alphas = log_space(low, high, n_alphas_);
        std::reverse(alphas.begin(), alphas.end());
    }
    struct Candidate {
        double alpha;
        std::vector<double> scores;
    };
    std::vector<Candidate> path;
    model_selection::KFold splitter(cv_, false, -1);
    auto splits = splitter.split(X);
    const int path_iterations = std::max(1, max_iter_ / 10);
    for (int refinement = 0; refinement < refinements; ++refinement) {
        std::vector<std::vector<double>> fold_scores(alphas.size());
        for (const auto& split : splits) {
            MatrixXd train = rows_of(X, split.first);
            MatrixXd test = rows_of(X, split.second);
            MatrixXd train_cov = empirical_covariance(train, false);
            MatrixXd test_cov = empirical_covariance(test, false);
            MatrixXd warm = train_cov;
            bool have_warm = false;
            for (size_t index = 0; index < alphas.size(); ++index) {
                double score = -std::numeric_limits<double>::infinity();
                try {
                    GlassoFit fitted = graphical_lasso(train_cov, alphas[index], have_warm ? &warm : nullptr, tol_,
                                                       enet_tol_, path_iterations, kMachineEps);
                    warm = fitted.covariance;
                    have_warm = true;
                    if (fitted.precision.allFinite()) {
                        score = gaussian_log_likelihood(test_cov, fitted.precision);
                    }
                } catch (const std::runtime_error&) {
                    score = -std::numeric_limits<double>::infinity();
                }
                if (!std::isfinite(score)) {
                    score = -std::numeric_limits<double>::infinity();
                }
                fold_scores[index].push_back(score);
            }
        }
        for (size_t index = 0; index < alphas.size(); ++index) {
            path.push_back({alphas[index], fold_scores[index]});
        }
        std::stable_sort(path.begin(), path.end(),
                         [](const Candidate& left, const Candidate& right) { return left.alpha > right.alpha; });
        double best_score = -std::numeric_limits<double>::infinity();
        size_t best_index = 0;
        size_t last_finite = 0;
        for (size_t index = 0; index < path.size(); ++index) {
            double mean = 0.0;
            for (double score : path[index].scores) {
                mean += score;
            }
            mean /= static_cast<double>(path[index].scores.size());
            if (mean >= 0.1 / kMachineEps) {
                mean = std::numeric_limits<double>::quiet_NaN();
            }
            if (std::isfinite(mean)) {
                last_finite = index;
            }
            if (std::isfinite(mean) && mean >= best_score) {
                best_score = mean;
                best_index = index;
            }
        }
        alpha_ = path[best_index].alpha;
        if (!explicit_alphas) {
            double high = 0.0;
            double low = 0.0;
            if (best_index == 0) {
                high = path[0].alpha;
                low = path[1].alpha;
            } else if (best_index == last_finite && best_index != path.size() - 1) {
                high = path[best_index].alpha;
                low = path[best_index + 1].alpha;
            } else if (best_index == path.size() - 1) {
                high = path[best_index].alpha;
                low = 0.01 * path[best_index].alpha;
            } else {
                high = path[best_index - 1].alpha;
                low = path[best_index + 1].alpha;
            }
            alphas = log_space(high, low, n_alphas_ + 2);
            alphas.erase(alphas.begin());
            alphas.pop_back();
        }
    }
    GlassoFit fitted = graphical_lasso(emp_cov, alpha_, nullptr, tol_, enet_tol_, max_iter_, kMachineEps);
    covariance_ = fitted.covariance;
    precision_ = fitted.precision;
    n_iter_ = fitted.n_iter;
    fitted_ = true;
    return *this;
}

Params GraphicalLassoCV::get_params() const {
    return {{"n_alphas", std::to_string(n_alphas_)},
            {"n_refinements", std::to_string(n_refinements_)},
            {"cv", std::to_string(cv_)},
            {"tol", std::to_string(tol_)},
            {"max_iter", std::to_string(max_iter_)}};
}

Estimator& GraphicalLassoCV::set_params(const Params& params) {
    n_alphas_ = utils::get_param_int(params, "n_alphas", n_alphas_);
    n_refinements_ = utils::get_param_int(params, "n_refinements", n_refinements_);
    cv_ = utils::get_param_int(params, "cv", cv_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    return *this;
}

} // namespace covariance
} // namespace ingenuityml
