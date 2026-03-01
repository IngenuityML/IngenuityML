#include "ingenuityml/covariance.hpp"
#include "ingenuityml/model_selection.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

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

double positive_minimum(const VectorXd& values) {
    double best = std::numeric_limits<double>::infinity();
    for (int index = 0; index < values.size(); ++index) {
        if (values(index) > 0.0 && values(index) < best) {
            best = values(index);
        }
    }
    return best;
}

double round_digits(double value) {
    const double scale = 1.0e15;
    return std::nearbyint(value * scale) / scale;
}

VectorXd solve_cholesky_factor(const MatrixXd& factor, const VectorXd& right_hand) {
    const VectorXd forward = factor.triangularView<Eigen::Lower>().solve(right_hand);
    return factor.triangularView<Eigen::Lower>().transpose().solve(forward);
}

void permute_symmetric(MatrixXd& gram, int left, int right) {
    if (left == right) {
        return;
    }
    gram.row(left).swap(gram.row(right));
    gram.col(left).swap(gram.col(right));
}

VectorXd lars_gram(const VectorXd& correlations_in, const MatrixXd& gram_in, double alpha_min, double eps) {
    const int n_features = static_cast<int>(correlations_in.size());
    const double n_samples = static_cast<double>(n_features);
    const int max_iter = 500;
    const double tiny = static_cast<double>(std::numeric_limits<float>::min());
    const double equality_tolerance = static_cast<double>(std::numeric_limits<float>::epsilon());
    MatrixXd gram = gram_in;
    std::vector<double> inactive(static_cast<size_t>(n_features));
    std::vector<int> order(static_cast<size_t>(n_features));
    for (int index = 0; index < n_features; ++index) {
        inactive[static_cast<size_t>(index)] = correlations_in(index);
        order[static_cast<size_t>(index)] = index;
    }
    MatrixXd factor = MatrixXd::Zero(std::min(max_iter, n_features), std::min(max_iter, n_features));
    std::vector<int> active;
    std::vector<double> signs(static_cast<size_t>(std::min(max_iter, std::max(n_features, 1))));
    VectorXd coef = VectorXd::Zero(n_features);
    VectorXd previous_coef = coef;
    double alpha = 0.0;
    double previous_alpha = 0.0;
    int n_active = 0;
    int n_iter = 0;
    bool drop = false;

    while (true) {
        double selected = 0.0;
        double magnitude = 0.0;
        int selected_index = 0;
        if (!inactive.empty()) {
            magnitude = std::abs(inactive[0]);
            selected = inactive[0];
            for (size_t index = 1; index < inactive.size(); ++index) {
                const double candidate = std::abs(inactive[index]);
                if (candidate > magnitude) {
                    magnitude = candidate;
                    selected = inactive[index];
                    selected_index = static_cast<int>(index);
                }
            }
        }
        alpha = magnitude / n_samples;
        if (alpha <= alpha_min + equality_tolerance) {
            if (n_iter > 0 && std::abs(alpha - alpha_min) > equality_tolerance) {
                const double step = (previous_alpha - alpha_min) / (previous_alpha - alpha);
                coef = previous_coef + step * (coef - previous_coef);
            }
            break;
        }
        if (n_iter >= max_iter || n_active >= n_features || n_active >= factor.rows()) {
            break;
        }
        if (!drop) {
            signs[static_cast<size_t>(n_active)] = selected > 0.0 ? 1.0 : (selected < 0.0 ? -1.0 : 0.0);
            const int slot = n_active;
            const int source = selected_index + n_active;
            std::swap(inactive[static_cast<size_t>(selected_index)], inactive[0]);
            std::swap(order[static_cast<size_t>(source)], order[static_cast<size_t>(slot)]);
            std::vector<double> before_shortening = inactive;
            inactive.erase(inactive.begin());
            permute_symmetric(gram, slot, source);
            const double diagonal = gram(n_active, n_active);
            VectorXd row = VectorXd::Zero(n_active);
            for (int column = 0; column < n_active; ++column) {
                row(column) = gram(n_active, column);
            }
            if (n_active > 0) {
                row = factor.topLeftCorner(n_active, n_active).triangularView<Eigen::Lower>().solve(row);
                for (int column = 0; column < n_active; ++column) {
                    factor(n_active, column) = row(column);
                }
            }
            const double pivot = std::max(std::sqrt(std::abs(diagonal - row.squaredNorm())), eps);
            factor(n_active, n_active) = pivot;
            if (pivot < 1.0e-7) {
                before_shortening[0] = 0.0;
                std::swap(before_shortening[static_cast<size_t>(selected_index)], before_shortening[0]);
                inactive = std::move(before_shortening);
                continue;
            }
            active.push_back(order[static_cast<size_t>(n_active)]);
            ++n_active;
        }
        drop = false;

        VectorXd direction(n_active);
        for (int index = 0; index < n_active; ++index) {
            direction(index) = signs[static_cast<size_t>(index)];
        }
        MatrixXd factor_active = factor.topLeftCorner(n_active, n_active);
        VectorXd least_squares = solve_cholesky_factor(factor_active, direction);
        double scale = 1.0;
        if (least_squares.size() == 1 && least_squares(0) == 0.0) {
            least_squares(0) = 1.0;
        } else {
            scale = 1.0 / std::sqrt(least_squares.dot(direction));
            int bump = 0;
            while (!std::isfinite(scale) && bump < 60) {
                factor_active.diagonal().array() += std::ldexp(1.0, bump) * eps;
                least_squares = solve_cholesky_factor(factor_active, direction);
                scale = 1.0 / std::sqrt(std::max(least_squares.dot(direction), eps));
                ++bump;
            }
            least_squares *= scale;
        }

        const int n_inactive = n_features - n_active;
        VectorXd correlation = VectorXd::Zero(n_inactive);
        if (n_inactive > 0) {
            correlation = gram.block(0, n_active, n_active, n_inactive).transpose() * least_squares;
            for (int index = 0; index < n_inactive; ++index) {
                correlation(index) = round_digits(correlation(index));
            }
        }
        VectorXd toward_positive(n_inactive);
        VectorXd toward_negative(n_inactive);
        for (int index = 0; index < n_inactive; ++index) {
            toward_positive(index) = (magnitude - inactive[static_cast<size_t>(index)]) /
                                     (scale - correlation(index) + tiny);
            toward_negative(index) = (magnitude + inactive[static_cast<size_t>(index)]) /
                                     (scale + correlation(index) + tiny);
        }
        double gamma = magnitude / scale;
        if (!std::isfinite(gamma)) {
            gamma = std::numeric_limits<double>::infinity();
        }
        gamma = std::min(gamma, std::min(positive_minimum(toward_positive), positive_minimum(toward_negative)));

        VectorXd cross(n_active);
        for (int index = 0; index < n_active; ++index) {
            cross(index) = -coef(active[static_cast<size_t>(index)]) / (least_squares(index) + tiny);
        }
        const double cross_positive = positive_minimum(cross);
        if (cross_positive < gamma) {
            for (int index = n_active - 1; index >= 0; --index) {
                if (cross(index) == cross_positive) {
                    signs[static_cast<size_t>(index)] = -signs[static_cast<size_t>(index)];
                }
            }
            drop = true;
        }

        ++n_iter;
        const VectorXd before = coef;
        const double before_alpha = alpha;
        coef.setZero();
        for (int index = 0; index < n_active; ++index) {
            coef(active[static_cast<size_t>(index)]) = before(active[static_cast<size_t>(index)]) + gamma * least_squares(index);
        }
        previous_coef = before;
        previous_alpha = before_alpha;
        for (int index = 0; index < n_inactive; ++index) {
            inactive[static_cast<size_t>(index)] -= gamma * correlation(index);
        }
    }
    return coef;
}

GlassoFit graphical_lasso(const MatrixXd& emp_cov, double alpha, const MatrixXd* cov_init, double tol, double enet_tol,
                          int max_iter, double eps, const std::string& mode = "cd") {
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
            if (mode == "lars") {
                coefs = lars_gram(target, sub, alpha / static_cast<double>(features - 1), eps);
            } else {
                coefs = elastic_net_gram(coefs, alpha, sub, target, inner_iterations, enet_tol);
            }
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

GraphicalLasso::GraphicalLasso(double alpha, double tol, double enet_tol, int max_iter, bool assume_centered,
                               const std::string& mode, const std::string& covariance, double eps)
    : alpha_(alpha), tol_(tol), enet_tol_(enet_tol), max_iter_(max_iter), assume_centered_(assume_centered),
      mode_(mode), covariance_input_(covariance), eps_(eps) {
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    if (mode_ != "cd" && mode_ != "lars") {
        throw std::invalid_argument("mode must be 'cd' or 'lars'");
    }
    if (!covariance_input_.empty() && covariance_input_ != "precomputed") {
        throw std::invalid_argument("covariance must be None or 'precomputed'");
    }
    if (eps_ < 0.0) {
        throw std::invalid_argument("eps must be non-negative");
    }
}

Estimator& GraphicalLasso::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (X.rows() < 2 || X.cols() < 2) {
        throw std::invalid_argument("GraphicalLasso requires at least 2 samples and 2 features");
    }
    MatrixXd emp_cov;
    if (covariance_input_ == "precomputed") {
        if (X.rows() != X.cols()) {
            throw std::invalid_argument("precomputed covariance must be square");
        }
        emp_cov = X;
        location_ = VectorXd::Zero(X.cols());
    } else {
        location_ = assume_centered_ ? VectorXd::Zero(X.cols()) : VectorXd(X.colwise().mean());
        emp_cov = empirical_covariance(X, assume_centered_);
    }
    GlassoFit fitted = graphical_lasso(emp_cov, alpha_, nullptr, tol_, enet_tol_, max_iter_, eps_, mode_);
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
            {"assume_centered", assume_centered_ ? "true" : "false"},
            {"mode", mode_},
            {"covariance", covariance_input_.empty() ? "none" : covariance_input_},
            {"eps", std::to_string(eps_)}};
}

Estimator& GraphicalLasso::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    enet_tol_ = utils::get_param_double(params, "enet_tol", enet_tol_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    assume_centered_ = utils::get_param_bool(params, "assume_centered", assume_centered_);
    if (params.count("mode")) {
        mode_ = params.at("mode");
    }
    if (params.count("covariance")) {
        covariance_input_ = params.at("covariance") == "none" ? "" : params.at("covariance");
    }
    eps_ = utils::get_param_double(params, "eps", eps_);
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
