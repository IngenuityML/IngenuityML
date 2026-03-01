#include "ingenuityml/svm.hpp"
#include "ingenuityml/base.hpp"
#include <array>
#include <cstdint>
#include <random>
#include <set>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <functional>
#include <limits>

namespace ingenuityml {
namespace svm {

namespace {

constexpr double kEps = 1e-12;

uint32_t probability_seed(int random_state);
uint32_t bounded_rand_int(std::mt19937& rng, uint32_t range);
double sigmoid_predict(double decision, double slope, double offset);
void sigmoid_train(const std::vector<double>& decisions, const std::vector<double>& labels, double& slope,
                   double& offset);
void multiclass_probability(const std::vector<std::vector<double>>& pairwise, std::vector<double>& probability);

double scaled_gamma(double gamma, const MatrixXd& X) {
    if (gamma > 0.0) {
        return gamma;
    }
    const double mean = X.mean();
    const double variance = (X.array() - mean).square().mean();
    const double features = static_cast<double>(std::max<Eigen::Index>(1, X.cols()));
    return variance > 0.0 ? 1.0 / (features * variance) : 1.0;
}

double kernel_value(const VectorXd& x1, const VectorXd& x2,
                    const std::string& kernel, double gamma,
                    double degree, double coef0) {
    if (kernel == "linear") {
        return x1.dot(x2);
    }
    if (kernel == "rbf") {
        double dist = (x1 - x2).squaredNorm();
        return std::exp(-gamma * dist);
    }
    if (kernel == "poly") {
        return std::pow(gamma * x1.dot(x2) + coef0, degree);
    }
    if (kernel == "sigmoid") {
        return std::tanh(gamma * x1.dot(x2) + coef0);
    }
    // Default to linear
    return x1.dot(x2);
}

MatrixXd compute_kernel_matrix(const MatrixXd& A, const MatrixXd& B,
                               const std::string& kernel, double gamma,
                               double degree, double coef0) {
    MatrixXd K(A.rows(), B.rows());
    for (int i = 0; i < A.rows(); ++i) {
        for (int j = 0; j < B.rows(); ++j) {
            K(i, j) = kernel_value(A.row(i), B.row(j), kernel, gamma, degree, coef0);
        }
    }
    return K;
}

double sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    double z = std::exp(x);
    return z / (1.0 + z);
}

VectorXi unique_classes_from_y(const VectorXd& y) {
    std::set<int> unique;
    for (int i = 0; i < y.size(); ++i) {
        unique.insert(static_cast<int>(y(i)));
    }
    VectorXi classes(static_cast<int>(unique.size()));
    int idx = 0;
    for (int cls : unique) {
        classes(idx++) = cls;
    }
    return classes;
}

class NumpyRandomState {
private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;

    void twist() {
        for (int index = 0; index < 227; ++index) {
            uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                             (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index + 397)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        for (int index = 227; index < 623; ++index) {
            uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                             (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index - 227)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        uint32_t mixed = (key_[623] & 0x80000000u) | (key_[0] & 0x7fffffffu);
        key_[623] = key_[396] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        position_ = 0;
    }

    uint32_t next() {
        if (position_ == 624) {
            twist();
        }
        uint32_t value = key_[static_cast<size_t>(position_++)];
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680u;
        value ^= (value << 15) & 0xefc60000u;
        value ^= value >> 18;
        return value;
    }

public:
    explicit NumpyRandomState(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    uint32_t randint(uint32_t high) {
        if (high <= 1) {
            return 0;
        }
        uint32_t max_value = high - 1;
        uint32_t mask = max_value;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        uint32_t draw;
        do {
            draw = next() & mask;
        } while (draw > max_value);
        return draw;
    }
};

class LiblinearRng {
private:
    std::mt19937 engine_;

public:
    explicit LiblinearRng(uint32_t seed) : engine_(seed) {}

    uint32_t bounded(uint32_t range) {
        uint32_t x = engine_();
        uint64_t product = static_cast<uint64_t>(x) * static_cast<uint64_t>(range);
        uint32_t low = static_cast<uint32_t>(product);
        if (low < range) {
            uint32_t threshold = static_cast<uint32_t>(-range);
            if (threshold >= range) {
                threshold -= range;
                if (threshold >= range) {
                    threshold %= range;
                }
            }
            while (low < threshold) {
                x = engine_();
                product = static_cast<uint64_t>(x) * static_cast<uint64_t>(range);
                low = static_cast<uint32_t>(product);
            }
        }
        return static_cast<uint32_t>(product >> 32);
    }
};

uint32_t liblinear_seed(int random_state) {
    if (random_state < 0) {
        return std::random_device{}();
    }
    NumpyRandomState numpy(static_cast<uint32_t>(random_state));
    return numpy.randint(2147483647u);
}

VectorXd solve_l2r_svc_dual(const MatrixXd& X, const std::vector<signed char>& y, double Cp, double Cn,
                            bool squared_hinge, double tol, int max_iter, LiblinearRng& rng,
                            const std::vector<double>& sample_weight) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> alpha(n_samples, 0.0);
    std::vector<double> diag(n_samples, 0.0);
    std::vector<double> upper(n_samples, infinity);
    std::vector<double> qd(n_samples, 0.0);
    std::vector<int> index(n_samples);
    VectorXd weights = VectorXd::Zero(n_features);

    for (int i = 0; i < n_samples; ++i) {
        const double penalty = sample_weight[static_cast<size_t>(i)] * (y[static_cast<size_t>(i)] > 0 ? Cp : Cn);
        if (squared_hinge) {
            diag[static_cast<size_t>(i)] = 0.5 / penalty;
            upper[static_cast<size_t>(i)] = infinity;
        } else {
            diag[static_cast<size_t>(i)] = 0.0;
            upper[static_cast<size_t>(i)] = penalty;
        }
        qd[static_cast<size_t>(i)] = diag[static_cast<size_t>(i)] + X.row(i).squaredNorm();
        index[static_cast<size_t>(i)] = i;
    }

    int active_size = n_samples;
    double pg_max_old = infinity;
    double pg_min_old = -infinity;

    for (int iter = 0; iter < max_iter; ++iter) {
        double pg_max_new = -infinity;
        double pg_min_new = infinity;
        for (int i = 0; i < active_size; ++i) {
            uint32_t span = static_cast<uint32_t>(active_size - i);
            int swap_at = i + static_cast<int>(rng.bounded(span));
            std::swap(index[static_cast<size_t>(i)], index[static_cast<size_t>(swap_at)]);
        }

        for (int s = 0; s < active_size; ++s) {
            const int i = index[static_cast<size_t>(s)];
            const double yi = static_cast<double>(y[static_cast<size_t>(i)]);
            double gradient = yi * X.row(i).dot(weights) - 1.0 + alpha[static_cast<size_t>(i)] * diag[static_cast<size_t>(i)];
            const double bound = upper[static_cast<size_t>(i)];
            double projected = 0.0;
            if (alpha[static_cast<size_t>(i)] == 0.0) {
                if (gradient > pg_max_old) {
                    --active_size;
                    std::swap(index[static_cast<size_t>(s)], index[static_cast<size_t>(active_size)]);
                    --s;
                    continue;
                }
                if (gradient < 0.0) {
                    projected = gradient;
                }
            } else if (alpha[static_cast<size_t>(i)] == bound) {
                if (gradient < pg_min_old) {
                    --active_size;
                    std::swap(index[static_cast<size_t>(s)], index[static_cast<size_t>(active_size)]);
                    --s;
                    continue;
                }
                if (gradient > 0.0) {
                    projected = gradient;
                }
            } else {
                projected = gradient;
            }

            pg_max_new = std::max(pg_max_new, projected);
            pg_min_new = std::min(pg_min_new, projected);
            if (std::abs(projected) <= 1e-12) {
                continue;
            }
            const double alpha_old = alpha[static_cast<size_t>(i)];
            double updated = alpha_old - gradient / qd[static_cast<size_t>(i)];
            if (updated < 0.0) {
                updated = 0.0;
            }
            if (updated > bound) {
                updated = bound;
            }
            alpha[static_cast<size_t>(i)] = updated;
            const double step = (updated - alpha_old) * yi;
            if (step != 0.0) {
                weights += step * X.row(i).transpose();
            }
        }

        if (pg_max_new - pg_min_new <= tol) {
            if (active_size == n_samples) {
                break;
            }
            active_size = n_samples;
            pg_max_old = infinity;
            pg_min_old = -infinity;
            continue;
        }
        pg_max_old = pg_max_new;
        pg_min_old = pg_min_new;
        if (pg_max_old <= 0.0) {
            pg_max_old = infinity;
        }
        if (pg_min_old >= 0.0) {
            pg_min_old = -infinity;
        }
    }
    return weights;
}

struct PrimalObjective {
    const MatrixXd* design = nullptr;
    std::vector<double> penalty;
    std::vector<double> prediction;
    std::vector<double> active_value;
    std::vector<int> active;
    int n_active = 0;

    void multiply(const VectorXd& vector, int row, double& result) const {
        result = 0.0;
        for (int feature = 0; feature < vector.size(); ++feature) {
            result += vector(feature) * (*design)(row, feature);
        }
    }

    void accumulate(const std::vector<double>& values, VectorXd& result) const {
        for (int index = 0; index < n_active; ++index) {
            const int row = active[static_cast<size_t>(index)];
            const double scale = values[static_cast<size_t>(index)];
            for (int feature = 0; feature < result.size(); ++feature) {
                result(feature) += scale * (*design)(row, feature);
            }
        }
    }

    void hessian_vector(const VectorXd& step, VectorXd& product) {
        std::vector<double> projected(static_cast<size_t>(n_active), 0.0);
        for (int index = 0; index < n_active; ++index) {
            double value = 0.0;
            multiply(step, active[static_cast<size_t>(index)], value);
            projected[static_cast<size_t>(index)] = penalty[static_cast<size_t>(active[static_cast<size_t>(index)])] * value;
        }
        product.setZero();
        accumulate(projected, product);
        product = step + 2.0 * product;
    }
};

struct SquaredHingeObjective : PrimalObjective {
    const std::vector<signed char>* labels = nullptr;

    double value(const VectorXd& weights) {
        const int n_samples = static_cast<int>(design->rows());
        prediction.resize(static_cast<size_t>(n_samples));
        double objective = 0.5 * weights.squaredNorm();
        for (int row = 0; row < n_samples; ++row) {
            double score = 0.0;
            multiply(weights, row, score);
            prediction[static_cast<size_t>(row)] = static_cast<double>((*labels)[static_cast<size_t>(row)]) * score;
            const double violation = 1.0 - prediction[static_cast<size_t>(row)];
            if (violation > 0.0) {
                objective += penalty[static_cast<size_t>(row)] * violation * violation;
            }
        }
        return objective;
    }

    void gradient(const VectorXd& weights, VectorXd& grad) {
        const int n_samples = static_cast<int>(design->rows());
        n_active = 0;
        active_value.assign(static_cast<size_t>(n_samples), 0.0);
        for (int row = 0; row < n_samples; ++row) {
            if (prediction[static_cast<size_t>(row)] < 1.0) {
                active_value[static_cast<size_t>(n_active)] =
                    penalty[static_cast<size_t>(row)] * static_cast<double>((*labels)[static_cast<size_t>(row)]) *
                    (prediction[static_cast<size_t>(row)] - 1.0);
                active[static_cast<size_t>(n_active)] = row;
                ++n_active;
            }
        }
        grad.setZero();
        accumulate(active_value, grad);
        grad = weights + 2.0 * grad;
    }
};

struct SquaredEpsilonObjective : PrimalObjective {
    const VectorXd* target = nullptr;
    double epsilon = 0.0;

    double value(const VectorXd& weights) {
        const int n_samples = static_cast<int>(design->rows());
        prediction.resize(static_cast<size_t>(n_samples));
        double objective = 0.5 * weights.squaredNorm();
        for (int row = 0; row < n_samples; ++row) {
            double score = 0.0;
            multiply(weights, row, score);
            prediction[static_cast<size_t>(row)] = score;
            const double residual = score - (*target)(row);
            if (residual < -epsilon) {
                const double violation = residual + epsilon;
                objective += penalty[static_cast<size_t>(row)] * violation * violation;
            } else if (residual > epsilon) {
                const double violation = residual - epsilon;
                objective += penalty[static_cast<size_t>(row)] * violation * violation;
            }
        }
        return objective;
    }

    void gradient(const VectorXd& weights, VectorXd& grad) {
        const int n_samples = static_cast<int>(design->rows());
        n_active = 0;
        active_value.assign(static_cast<size_t>(n_samples), 0.0);
        for (int row = 0; row < n_samples; ++row) {
            const double residual = prediction[static_cast<size_t>(row)] - (*target)(row);
            if (residual < -epsilon) {
                active_value[static_cast<size_t>(n_active)] = penalty[static_cast<size_t>(row)] * (residual + epsilon);
                active[static_cast<size_t>(n_active)] = row;
                ++n_active;
            } else if (residual > epsilon) {
                active_value[static_cast<size_t>(n_active)] = penalty[static_cast<size_t>(row)] * (residual - epsilon);
                active[static_cast<size_t>(n_active)] = row;
                ++n_active;
            }
        }
        grad.setZero();
        accumulate(active_value, grad);
        grad = weights + 2.0 * grad;
    }
};

template <typename Objective>
int trust_region_cg(Objective& objective, double delta, const VectorXd& gradient, VectorXd& step, VectorXd& residual) {
    const int n = static_cast<int>(gradient.size());
    VectorXd direction(n);
    VectorXd curvature(n);
    step.setZero();
    residual = -gradient;
    direction = residual;
    const double cg_tolerance = 0.1 * gradient.norm();
    int cg_iter = 0;
    double residual_norm = residual.squaredNorm();
    while (true) {
        if (residual.norm() <= cg_tolerance) {
            break;
        }
        ++cg_iter;
        objective.hessian_vector(direction, curvature);
        double alpha = residual_norm / direction.dot(curvature);
        step += alpha * direction;
        if (step.norm() > delta) {
            alpha = -alpha;
            step += alpha * direction;
            const double step_direction = step.dot(direction);
            const double step_norm = step.squaredNorm();
            const double direction_norm = direction.squaredNorm();
            const double radius = delta * delta;
            const double radical = std::sqrt(step_direction * step_direction + direction_norm * (radius - step_norm));
            if (step_direction >= 0.0) {
                alpha = (radius - step_norm) / (step_direction + radical);
            } else {
                alpha = (radical - step_direction) / direction_norm;
            }
            step += alpha * direction;
            alpha = -alpha;
            residual += alpha * curvature;
            break;
        }
        alpha = -alpha;
        residual += alpha * curvature;
        const double updated_norm = residual.squaredNorm();
        const double beta = updated_norm / residual_norm;
        direction *= beta;
        direction += residual;
        residual_norm = updated_norm;
    }
    return cg_iter;
}

template <typename Objective>
VectorXd solve_tron(Objective& objective, int n_variables, double tolerance, int max_iter) {
    constexpr double eta0 = 1e-4;
    constexpr double eta1 = 0.25;
    constexpr double eta2 = 0.75;
    constexpr double sigma1 = 0.25;
    constexpr double sigma2 = 0.5;
    constexpr double sigma3 = 4.0;
    VectorXd weights = VectorXd::Zero(n_variables);
    VectorXd step(n_variables);
    VectorXd residual(n_variables);
    VectorXd candidate(n_variables);
    VectorXd gradient(n_variables);
    double value = objective.value(weights);
    objective.gradient(weights, gradient);
    double delta = gradient.norm();
    const double initial_norm = delta;
    bool search = initial_norm > tolerance * initial_norm;
    int iter = 1;
    while (iter <= max_iter && search) {
        trust_region_cg(objective, delta, gradient, step, residual);
        candidate = weights + step;
        const double directional = gradient.dot(step);
        const double predicted = -0.5 * (directional - step.dot(residual));
        const double candidate_value = objective.value(candidate);
        const double actual = value - candidate_value;
        double step_norm = step.norm();
        if (iter == 1) {
            delta = std::min(delta, step_norm);
        }
        double alpha = sigma3;
        if (candidate_value - value - directional > 0.0) {
            alpha = std::max(sigma1, -0.5 * (directional / (candidate_value - value - directional)));
        }
        if (actual < eta0 * predicted) {
            delta = std::min(std::max(alpha, sigma1) * step_norm, sigma2 * delta);
        } else if (actual < eta1 * predicted) {
            delta = std::max(sigma1 * delta, std::min(alpha * step_norm, sigma2 * delta));
        } else if (actual < eta2 * predicted) {
            delta = std::max(sigma1 * delta, std::min(alpha * step_norm, sigma3 * delta));
        } else {
            delta = std::max(delta, std::min(alpha * step_norm, sigma3 * delta));
        }
        if (actual > eta0 * predicted) {
            ++iter;
            weights = candidate;
            value = candidate_value;
            objective.gradient(weights, gradient);
            if (gradient.norm() <= tolerance * initial_norm) {
                break;
            }
        }
        if (value < -1.0e32) {
            break;
        }
        if (std::abs(actual) <= 0.0 && predicted <= 0.0) {
            break;
        }
        if (std::abs(actual) <= 1.0e-12 * std::abs(value) && std::abs(predicted) <= 1.0e-12 * std::abs(value)) {
            break;
        }
    }
    return weights;
}

VectorXd solve_l2r_l2_svc_primal(const MatrixXd& X, const std::vector<signed char>& y, double positive_penalty,
                                 double negative_penalty, double tol, int max_iter,
                                 const std::vector<double>& sample_weight) {
    SquaredHingeObjective objective;
    objective.design = &X;
    objective.labels = &y;
    objective.penalty.resize(static_cast<size_t>(X.rows()));
    for (int row = 0; row < X.rows(); ++row) {
        objective.penalty[static_cast<size_t>(row)] =
            sample_weight[static_cast<size_t>(row)] * (y[static_cast<size_t>(row)] > 0 ? positive_penalty : negative_penalty);
    }
    objective.active.resize(static_cast<size_t>(X.rows()));
    int positive = 0;
    for (signed char label : y) {
        if (label > 0) {
            ++positive;
        }
    }
    const int negative = static_cast<int>(y.size()) - positive;
    const double primal_tol = tol * static_cast<double>(std::max(std::min(positive, negative), 1)) / static_cast<double>(y.size());
    return solve_tron(objective, static_cast<int>(X.cols()), primal_tol, max_iter);
}

VectorXd solve_l2r_l2_svr_primal(const MatrixXd& X, const VectorXd& y, double penalty, double epsilon, double tol,
                                 int max_iter, const std::vector<double>& sample_weight) {
    SquaredEpsilonObjective objective;
    objective.design = &X;
    objective.target = &y;
    objective.epsilon = epsilon;
    objective.penalty.resize(static_cast<size_t>(X.rows()));
    for (int row = 0; row < X.rows(); ++row) {
        objective.penalty[static_cast<size_t>(row)] = sample_weight[static_cast<size_t>(row)] * penalty;
    }
    objective.active.resize(static_cast<size_t>(X.rows()));
    return solve_tron(objective, static_cast<int>(X.cols()), tol, max_iter);
}

VectorXd solve_l1r_l2_svc(const MatrixXd& X, const std::vector<signed char>& labels, double positive_penalty,
                          double negative_penalty, double tol, int max_iter, LiblinearRng& rng,
                          const std::vector<double>& sample_weight) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const double infinity = std::numeric_limits<double>::infinity();
    constexpr int max_line_search = 20;
    constexpr double sigma = 0.01;
    struct ColumnEntry {
        int row;
        double value;
    };
    std::vector<std::vector<ColumnEntry>> columns(static_cast<size_t>(n_features));
    std::vector<double> sample_penalty(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        sample_penalty[static_cast<size_t>(row)] = sample_weight[static_cast<size_t>(row)] *
                                                   (labels[static_cast<size_t>(row)] > 0 ? positive_penalty : negative_penalty);
    }
    std::vector<double> margin(static_cast<size_t>(n_samples), 1.0);
    std::vector<double> column_curvature(static_cast<size_t>(n_features), 0.0);
    for (int row = 0; row < n_samples; ++row) {
        const double sign = static_cast<double>(labels[static_cast<size_t>(row)]);
        for (int feature = 0; feature < n_features; ++feature) {
            const double raw = X(row, feature);
            if (raw == 0.0) {
                continue;
            }
            const double signed_value = sign * raw;
            columns[static_cast<size_t>(feature)].push_back({row, signed_value});
            column_curvature[static_cast<size_t>(feature)] +=
                sample_penalty[static_cast<size_t>(row)] * signed_value * signed_value;
        }
    }

    VectorXd weights = VectorXd::Zero(n_features);
    std::vector<int> index(static_cast<size_t>(n_features));
    for (int feature = 0; feature < n_features; ++feature) {
        index[static_cast<size_t>(feature)] = feature;
    }
    int active_size = n_features;
    double violation_limit = infinity;
    int positive = 0;
    for (signed char label : labels) {
        if (label > 0) {
            ++positive;
        }
    }
    const int negative = n_samples - positive;
    const double primal_tol =
        tol * static_cast<double>(std::max(std::min(positive, negative), 1)) / static_cast<double>(n_samples);
    double initial_violation = -1.0;

    for (int iter = 0; iter < max_iter; ++iter) {
        double largest_violation = 0.0;
        double violation_sum = 0.0;
        for (int slot = 0; slot < active_size; ++slot) {
            const int swap_at = slot + static_cast<int>(rng.bounded(static_cast<uint32_t>(active_size - slot)));
            std::swap(index[static_cast<size_t>(slot)], index[static_cast<size_t>(swap_at)]);
        }
        for (int slot = 0; slot < active_size; ++slot) {
            const int feature = index[static_cast<size_t>(slot)];
            const auto& column = columns[static_cast<size_t>(feature)];
            double loss_gradient = 0.0;
            double curvature = 0.0;
            for (const ColumnEntry& entry : column) {
                if (margin[static_cast<size_t>(entry.row)] > 0.0) {
                    const double weighted = sample_penalty[static_cast<size_t>(entry.row)] * entry.value;
                    loss_gradient -= weighted * margin[static_cast<size_t>(entry.row)];
                    curvature += weighted * entry.value;
                }
            }
            loss_gradient *= 2.0;
            curvature = std::max(2.0 * curvature, 1e-12);
            const double positive_gradient = loss_gradient + 1.0;
            const double negative_gradient = loss_gradient - 1.0;
            double violation = 0.0;
            const double weight = weights(feature);
            if (weight == 0.0) {
                if (positive_gradient < 0.0) {
                    violation = -positive_gradient;
                } else if (negative_gradient > 0.0) {
                    violation = negative_gradient;
                } else if (positive_gradient > violation_limit / n_samples &&
                           negative_gradient < -violation_limit / n_samples) {
                    --active_size;
                    std::swap(index[static_cast<size_t>(slot)], index[static_cast<size_t>(active_size)]);
                    --slot;
                    continue;
                }
            } else if (weight > 0.0) {
                violation = std::abs(positive_gradient);
            } else {
                violation = std::abs(negative_gradient);
            }
            largest_violation = std::max(largest_violation, violation);
            violation_sum += violation;

            double step = -weight;
            if (positive_gradient < curvature * weight) {
                step = -positive_gradient / curvature;
            } else if (negative_gradient > curvature * weight) {
                step = -negative_gradient / curvature;
            }
            if (std::abs(step) < 1e-12) {
                continue;
            }
            double predicted = std::abs(weight + step) - std::abs(weight) + loss_gradient * step;
            double previous_step = 0.0;
            double previous_loss = 0.0;
            int line_search = 0;
            for (; line_search < max_line_search; ++line_search) {
                const double step_change = previous_step - step;
                double condition = std::abs(weight + step) - std::abs(weight) - sigma * predicted;
                const double approximate =
                    column_curvature[static_cast<size_t>(feature)] * step * step + loss_gradient * step + condition;
                if (approximate <= 0.0) {
                    for (const ColumnEntry& entry : column) {
                        margin[static_cast<size_t>(entry.row)] += step_change * entry.value;
                    }
                    break;
                }
                if (line_search == 0) {
                    previous_loss = 0.0;
                    double updated_loss = 0.0;
                    for (const ColumnEntry& entry : column) {
                        const double current = margin[static_cast<size_t>(entry.row)];
                        if (current > 0.0) {
                            previous_loss += sample_penalty[static_cast<size_t>(entry.row)] * current * current;
                        }
                        const double updated = current + step_change * entry.value;
                        margin[static_cast<size_t>(entry.row)] = updated;
                        if (updated > 0.0) {
                            updated_loss += sample_penalty[static_cast<size_t>(entry.row)] * updated * updated;
                        }
                    }
                    condition += updated_loss - previous_loss;
                } else {
                    double updated_loss = 0.0;
                    for (const ColumnEntry& entry : column) {
                        const double updated = margin[static_cast<size_t>(entry.row)] + step_change * entry.value;
                        margin[static_cast<size_t>(entry.row)] = updated;
                        if (updated > 0.0) {
                            updated_loss += sample_penalty[static_cast<size_t>(entry.row)] * updated * updated;
                        }
                    }
                    condition += updated_loss - previous_loss;
                }
                if (condition <= 0.0) {
                    break;
                }
                previous_step = step;
                step *= 0.5;
                predicted *= 0.5;
            }
            weights(feature) += step;
            if (line_search >= max_line_search) {
                std::fill(margin.begin(), margin.end(), 1.0);
                for (int rebuild = 0; rebuild < n_features; ++rebuild) {
                    if (weights(rebuild) == 0.0) {
                        continue;
                    }
                    for (const ColumnEntry& entry : columns[static_cast<size_t>(rebuild)]) {
                        margin[static_cast<size_t>(entry.row)] -= weights(rebuild) * entry.value;
                    }
                }
            }
        }
        if (iter == 0) {
            initial_violation = violation_sum;
        }
        if (violation_sum <= primal_tol * initial_violation) {
            if (active_size == n_features) {
                break;
            }
            active_size = n_features;
            violation_limit = infinity;
            continue;
        }
        violation_limit = largest_violation;
    }
    return weights;
}

int compare_double_descending(const void* left, const void* right) {
    const double first = *static_cast<const double*>(left);
    const double second = *static_cast<const double*>(right);
    if (first > second) {
        return -1;
    }
    if (first < second) {
        return 1;
    }
    return 0;
}

VectorXd solve_mcsvm_cs(const MatrixXd& X, const std::vector<int>& labels, int n_classes,
                        const std::vector<double>& class_penalties, const std::vector<double>& sample_weight,
                        double tolerance,
                        int max_iter, LiblinearRng& rng) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const double infinity = std::numeric_limits<double>::infinity();
    struct Feature {
        int index;
        double value;
    };
    std::vector<std::vector<Feature>> rows(static_cast<size_t>(n_samples));
    std::vector<double> squared_norm(static_cast<size_t>(n_samples), 0.0);
    for (int row = 0; row < n_samples; ++row) {
        for (int feature = 0; feature < n_features; ++feature) {
            const double value = X(row, feature);
            if (value == 0.0) {
                continue;
            }
            rows[static_cast<size_t>(row)].push_back({feature, value});
            squared_norm[static_cast<size_t>(row)] += value * value;
        }
    }
    std::vector<double> class_penalty(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        class_penalty[static_cast<size_t>(row)] =
            sample_weight[static_cast<size_t>(row)] * class_penalties[static_cast<size_t>(labels[static_cast<size_t>(row)])];
    }
    std::vector<double> alpha(static_cast<size_t>(n_samples * n_classes), 0.0);
    std::vector<double> weights(static_cast<size_t>(n_features * n_classes), 0.0);
    std::vector<int> alpha_index(static_cast<size_t>(n_samples * n_classes));
    std::vector<int> label_position(static_cast<size_t>(n_samples));
    std::vector<int> active_classes(static_cast<size_t>(n_samples), n_classes);
    std::vector<int> sample_index(static_cast<size_t>(n_samples));
    std::vector<double> gradient(static_cast<size_t>(n_classes));
    std::vector<double> beta(static_cast<size_t>(n_classes));
    std::vector<double> alpha_new(static_cast<size_t>(n_classes));
    std::vector<int> changed_class(static_cast<size_t>(n_classes));
    std::vector<double> changed_value(static_cast<size_t>(n_classes));
    for (int row = 0; row < n_samples; ++row) {
        label_position[static_cast<size_t>(row)] = labels[static_cast<size_t>(row)];
        sample_index[static_cast<size_t>(row)] = row;
        for (int cls = 0; cls < n_classes; ++cls) {
            alpha_index[static_cast<size_t>(row * n_classes + cls)] = cls;
        }
    }
    int active_size = n_samples;
    double shrink_tolerance = std::max(10.0 * tolerance, 1.0);
    bool restarted = true;
    for (int iter = 0; iter < max_iter; ++iter) {
        double stopping = -infinity;
        for (int slot = 0; slot < active_size; ++slot) {
            const int swap_at = slot + static_cast<int>(rng.bounded(static_cast<uint32_t>(active_size - slot)));
            std::swap(sample_index[static_cast<size_t>(slot)], sample_index[static_cast<size_t>(swap_at)]);
        }
        for (int slot = 0; slot < active_size; ++slot) {
            const int row = sample_index[static_cast<size_t>(slot)];
            const double curvature = squared_norm[static_cast<size_t>(row)];
            if (!(curvature > 0.0)) {
                continue;
            }
            int n_active = active_classes[static_cast<size_t>(row)];
            const int true_label = labels[static_cast<size_t>(row)];
            for (int cls = 0; cls < n_active; ++cls) {
                gradient[static_cast<size_t>(cls)] = 1.0;
            }
            if (label_position[static_cast<size_t>(row)] < n_active) {
                gradient[static_cast<size_t>(label_position[static_cast<size_t>(row)])] = 0.0;
            }
            for (const Feature& feature : rows[static_cast<size_t>(row)]) {
                const double* class_weights = weights.data() + static_cast<size_t>(feature.index * n_classes);
                for (int cls = 0; cls < n_active; ++cls) {
                    const int class_id = alpha_index[static_cast<size_t>(row * n_classes + cls)];
                    gradient[static_cast<size_t>(cls)] += class_weights[class_id] * feature.value;
                }
            }
            double min_gradient = infinity;
            double max_gradient = -infinity;
            for (int cls = 0; cls < n_active; ++cls) {
                const int class_id = alpha_index[static_cast<size_t>(row * n_classes + cls)];
                if (alpha[static_cast<size_t>(row * n_classes + class_id)] < 0.0 &&
                    gradient[static_cast<size_t>(cls)] < min_gradient) {
                    min_gradient = gradient[static_cast<size_t>(cls)];
                }
                max_gradient = std::max(max_gradient, gradient[static_cast<size_t>(cls)]);
            }
            if (label_position[static_cast<size_t>(row)] < n_active &&
                alpha[static_cast<size_t>(row * n_classes + true_label)] < class_penalty[static_cast<size_t>(row)] &&
                gradient[static_cast<size_t>(label_position[static_cast<size_t>(row)])] < min_gradient) {
                min_gradient = gradient[static_cast<size_t>(label_position[static_cast<size_t>(row)])];
            }
            auto shrunk = [&](int position) {
                const int class_id = alpha_index[static_cast<size_t>(row * n_classes + position)];
                const double bound =
                    position == label_position[static_cast<size_t>(row)] ? class_penalty[static_cast<size_t>(row)] : 0.0;
                return alpha[static_cast<size_t>(row * n_classes + class_id)] == bound &&
                       gradient[static_cast<size_t>(position)] < min_gradient;
            };
            for (int cls = 0; cls < n_active; ++cls) {
                if (!shrunk(cls)) {
                    continue;
                }
                --n_active;
                while (n_active > cls) {
                    if (!shrunk(n_active)) {
                        std::swap(alpha_index[static_cast<size_t>(row * n_classes + cls)],
                                  alpha_index[static_cast<size_t>(row * n_classes + n_active)]);
                        std::swap(gradient[static_cast<size_t>(cls)], gradient[static_cast<size_t>(n_active)]);
                        if (label_position[static_cast<size_t>(row)] == n_active) {
                            label_position[static_cast<size_t>(row)] = cls;
                        } else if (label_position[static_cast<size_t>(row)] == cls) {
                            label_position[static_cast<size_t>(row)] = n_active;
                        }
                        break;
                    }
                    --n_active;
                }
            }
            active_classes[static_cast<size_t>(row)] = n_active;
            if (n_active <= 1) {
                --active_size;
                std::swap(sample_index[static_cast<size_t>(slot)], sample_index[static_cast<size_t>(active_size)]);
                --slot;
                continue;
            }
            if (max_gradient - min_gradient <= 1e-12) {
                continue;
            }
            stopping = std::max(max_gradient - min_gradient, stopping);
            for (int cls = 0; cls < n_active; ++cls) {
                const int class_id = alpha_index[static_cast<size_t>(row * n_classes + cls)];
                beta[static_cast<size_t>(cls)] =
                    gradient[static_cast<size_t>(cls)] - curvature * alpha[static_cast<size_t>(row * n_classes + class_id)];
            }
            std::vector<double> ordered(beta.begin(), beta.begin() + n_active);
            const int true_position = label_position[static_cast<size_t>(row)];
            if (true_position < n_active) {
                ordered[static_cast<size_t>(true_position)] += curvature * class_penalty[static_cast<size_t>(row)];
            }
            std::qsort(ordered.data(), static_cast<size_t>(n_active), sizeof(double), compare_double_descending);
            double level = ordered[0] - curvature * class_penalty[static_cast<size_t>(row)];
            int support = 1;
            for (; support < n_active && level < static_cast<double>(support) * ordered[static_cast<size_t>(support)]; ++support) {
                level += ordered[static_cast<size_t>(support)];
            }
            level /= static_cast<double>(support);
            for (int cls = 0; cls < n_active; ++cls) {
                if (cls == true_position) {
                    alpha_new[static_cast<size_t>(cls)] =
                        std::min(class_penalty[static_cast<size_t>(row)], (level - beta[static_cast<size_t>(cls)]) / curvature);
                } else {
                    alpha_new[static_cast<size_t>(cls)] = std::min(0.0, (level - beta[static_cast<size_t>(cls)]) / curvature);
                }
            }
            int n_changed = 0;
            for (int cls = 0; cls < n_active; ++cls) {
                const int class_id = alpha_index[static_cast<size_t>(row * n_classes + cls)];
                const double delta = alpha_new[static_cast<size_t>(cls)] - alpha[static_cast<size_t>(row * n_classes + class_id)];
                alpha[static_cast<size_t>(row * n_classes + class_id)] = alpha_new[static_cast<size_t>(cls)];
                if (std::abs(delta) >= 1e-12) {
                    changed_class[static_cast<size_t>(n_changed)] = class_id;
                    changed_value[static_cast<size_t>(n_changed)] = delta;
                    ++n_changed;
                }
            }
            for (const Feature& feature : rows[static_cast<size_t>(row)]) {
                double* class_weights = weights.data() + static_cast<size_t>(feature.index * n_classes);
                for (int change = 0; change < n_changed; ++change) {
                    class_weights[changed_class[static_cast<size_t>(change)]] +=
                        changed_value[static_cast<size_t>(change)] * feature.value;
                }
            }
        }
        if (stopping < shrink_tolerance) {
            if (stopping < tolerance && restarted) {
                break;
            }
            active_size = n_samples;
            std::fill(active_classes.begin(), active_classes.end(), n_classes);
            shrink_tolerance = std::max(shrink_tolerance / 2.0, tolerance);
            restarted = true;
        } else {
            restarted = false;
        }
    }
    VectorXd result(n_features * n_classes);
    for (int index = 0; index < result.size(); ++index) {
        result(index) = weights[static_cast<size_t>(index)];
    }
    return result;
}

bool use_primal_solver(const std::string& dual, int n_samples, int n_features, bool primal_supported, const std::string& loss) {
    if (dual == "true") {
        return false;
    }
    if (dual == "false") {
        if (!primal_supported) {
            throw std::invalid_argument("loss='" + loss + "' does not support dual=false");
        }
        return true;
    }
    if (dual != "auto") {
        throw std::invalid_argument("dual must be auto, true, or false");
    }
    if (n_samples < n_features) {
        return false;
    }
    return primal_supported;
}

VectorXd solve_kernel_system(const MatrixXd& K, const VectorXd& y, double lambda) {
    MatrixXd K_reg = K;
    K_reg.diagonal().array() += lambda;
    Eigen::LDLT<MatrixXd> ldlt(K_reg);
    if (ldlt.info() == Eigen::Success) {
        return ldlt.solve(y);
    }
    Eigen::CompleteOrthogonalDecomposition<MatrixXd> cod(K_reg);
    return cod.solve(y);
}

} // namespace

struct SmoModel {
    VectorXd dual;
    double rho = 0.0;
    double nu_sum = 0.0;
};

SmoModel solve_c_svc(const MatrixXd& samples, const std::vector<signed char>& labels, double penalty,
                     double tol, int max_iter, const std::function<double(const VectorXd&, const VectorXd&)>& kernel,
                     const std::vector<double>& linear, const std::vector<double>& initial_alpha = {},
                     bool nu_mode = false, bool shrinking = true, double cache_size_mb = 200.0,
                     const std::vector<double>& per_sample_upper = {});

Estimator& LinearSVC::fit(const MatrixXd& X, const VectorXd& y_in) {
    return fit(X, y_in, VectorXd());
}

Estimator& LinearSVC::fit(const MatrixXd& X, const VectorXd& y_in, const VectorXd& sample_weight) {
    validation::check_X_y(X, y_in);
    if (C_ <= 0.0) {
        throw std::invalid_argument("C must be positive");
    }
    if (max_iter_ <= 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (lr_ <= 0.0) {
        throw std::invalid_argument("learning rate must be positive");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
    if (fit_intercept_ && intercept_scaling_ <= 0.0) {
        throw std::invalid_argument("intercept_scaling must be greater than 0 when fit_intercept is true");
    }
    const bool squared_hinge = loss_ == "squared_hinge";
    if (!squared_hinge && loss_ != "hinge") {
        throw std::invalid_argument("loss must be squared_hinge or hinge");
    }
    if (penalty_ != "l1" && penalty_ != "l2") {
        throw std::invalid_argument("penalty must be l1 or l2");
    }
    const bool l1_penalty = penalty_ == "l1";
    if (l1_penalty && !squared_hinge) {
        throw std::invalid_argument("loss='hinge' does not support penalty='l1'");
    }
    if (l1_penalty && dual_ == "true") {
        throw std::invalid_argument("penalty='l1' does not support dual=true");
    }
    if (l1_penalty && dual_ != "auto" && dual_ != "false") {
        throw std::invalid_argument("dual must be auto, true, or false");
    }

    VectorXd row_weight = sample_weight.size() == 0 ? VectorXd::Ones(y_in.size()) : sample_weight;
    if (row_weight.size() != y_in.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    for (int row = 0; row < row_weight.size(); ++row) {
        if (!(row_weight(row) >= 0.0)) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
    }

    std::vector<int> labels;
    labels.reserve(y_in.size());
    for (int i = 0; i < y_in.size(); ++i) {
        labels.push_back(static_cast<int>(std::lround(y_in(i))));
    }
    std::vector<int> unique = labels;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    if (unique.size() < 2) {
        throw std::invalid_argument("LinearSVC needs at least two classes");
    }

    std::vector<std::vector<int>> class_rows(unique.size());
    std::vector<double> class_mass(unique.size(), 0.0);
    double weight_total = 0.0;
    for (int i = 0; i < y_in.size(); ++i) {
        const auto found = std::lower_bound(unique.begin(), unique.end(), labels[static_cast<size_t>(i)]);
        const size_t cls = static_cast<size_t>(found - unique.begin());
        class_mass[cls] += row_weight(i);
        weight_total += row_weight(i);
        if (row_weight(i) > 0.0) {
            class_rows[cls].push_back(i);
        }
    }
    for (size_t cls = 0; cls < class_rows.size(); ++cls) {
        if (class_rows[cls].empty()) {
            throw std::invalid_argument("every class needs a positive sample weight");
        }
    }
    std::vector<int> order;
    order.reserve(static_cast<size_t>(y_in.size()));
    std::vector<int> class_of_ordered;
    std::vector<double> ordered_weight;
    class_of_ordered.reserve(order.capacity());
    ordered_weight.reserve(order.capacity());
    for (size_t cls = 0; cls < class_rows.size(); ++cls) {
        for (int row : class_rows[cls]) {
            order.push_back(row);
            class_of_ordered.push_back(static_cast<int>(cls));
            ordered_weight.push_back(row_weight(row));
        }
    }

    const int n_features = static_cast<int>(X.cols());
    const int augmented = n_features + (fit_intercept_ ? 1 : 0);
    MatrixXd grouped(static_cast<int>(order.size()), augmented);
    for (int i = 0; i < grouped.rows(); ++i) {
        grouped.row(i).head(n_features) = X.row(order[static_cast<size_t>(i)]);
        if (fit_intercept_) {
            grouped(i, n_features) = intercept_scaling_;
        }
    }

    if (multi_class_ != "ovr" && multi_class_ != "crammer_singer") {
        throw std::invalid_argument("multi_class must be ovr or crammer_singer");
    }
    if (class_weight_ != "none" && class_weight_ != "balanced" && class_weight_ != "dict") {
        throw std::invalid_argument("class_weight must be None, 'balanced', or a dict");
    }
    std::vector<double> weight_multiplier(unique.size(), 1.0);
    if (class_weight_ == "balanced") {
        const double n_labels = static_cast<double>(unique.size());
        for (size_t cls = 0; cls < unique.size(); ++cls) {
            weight_multiplier[cls] = weight_total / (n_labels * class_mass[cls]);
        }
    } else if (class_weight_ == "dict") {
        int matched = 0;
        std::vector<int> missing;
        for (size_t cls = 0; cls < unique.size(); ++cls) {
            const auto found = std::find(class_weight_labels_.begin(), class_weight_labels_.end(), unique[cls]);
            if (found == class_weight_labels_.end()) {
                missing.push_back(unique[cls]);
                continue;
            }
            weight_multiplier[cls] = class_weight_values_[static_cast<size_t>(found - class_weight_labels_.begin())];
            ++matched;
        }
        if (!missing.empty() && matched != static_cast<int>(class_weight_labels_.size())) {
            throw std::invalid_argument("class_weight is missing a class label that is present in y");
        }
    }
    if (multi_class_ == "crammer_singer") {
        std::vector<int> class_index(order.size());
        for (size_t row = 0; row < order.size(); ++row) {
            class_index[row] = class_of_ordered[row];
        }
        const int n_labels = static_cast<int>(unique.size());
        std::vector<double> class_penalties(static_cast<size_t>(n_labels));
        for (int label = 0; label < n_labels; ++label) {
            class_penalties[static_cast<size_t>(label)] = C_ * weight_multiplier[static_cast<size_t>(label)];
        }
        LiblinearRng rng(liblinear_seed(random_state_));
        const VectorXd weights = solve_mcsvm_cs(grouped, class_index, n_labels, class_penalties, ordered_weight, tol_, 100000, rng);
        const int n_models = n_labels == 2 ? 1 : n_labels;
        coef_.resize(n_models, n_features);
        intercept_.resize(n_models);
        classes_.resize(n_labels);
        for (int label = 0; label < n_labels; ++label) {
            classes_(label) = unique[static_cast<size_t>(label)];
        }
        auto class_weight = [&](int label, int feature) {
            return weights(feature * n_labels + label);
        };
        if (n_models == 1) {
            for (int feature = 0; feature < n_features; ++feature) {
                coef_(0, feature) = class_weight(1, feature) - class_weight(0, feature);
            }
            intercept_(0) = fit_intercept_
                                ? intercept_scaling_ * (class_weight(1, n_features) - class_weight(0, n_features))
                                : 0.0;
        } else {
            for (int label = 0; label < n_labels; ++label) {
                for (int feature = 0; feature < n_features; ++feature) {
                    coef_(label, feature) = class_weight(label, feature);
                }
                intercept_(label) = fit_intercept_ ? intercept_scaling_ * class_weight(label, n_features) : 0.0;
            }
        }
        fitted_ = true;
        return *this;
    }

    const int n_models = unique.size() == 2 ? 1 : static_cast<int>(unique.size());
    coef_.resize(n_models, n_features);
    intercept_.resize(n_models);
    classes_.resize(static_cast<int>(unique.size()));
    for (int i = 0; i < classes_.size(); ++i) {
        classes_(i) = unique[static_cast<size_t>(i)];
    }

    const bool primal = !l1_penalty && use_primal_solver(dual_, static_cast<int>(X.rows()), n_features, squared_hinge, loss_);
    LiblinearRng rng(liblinear_seed(random_state_));
    auto fit_one = [&](int positive_class) {
        std::vector<signed char> signed_y(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            signed_y[i] = class_of_ordered[i] == positive_class ? 1 : -1;
        }
        const double positive_penalty = C_ * weight_multiplier[static_cast<size_t>(positive_class)];
        const double negative_penalty = n_models == 1 ? C_ * weight_multiplier[static_cast<size_t>(1 - positive_class)] : C_;
        if (l1_penalty) {
            return solve_l1r_l2_svc(grouped, signed_y, positive_penalty, negative_penalty, tol_, max_iter_, rng, ordered_weight);
        }
        if (primal) {
            return solve_l2r_l2_svc_primal(grouped, signed_y, positive_penalty, negative_penalty, tol_, max_iter_, ordered_weight);
        }
        return solve_l2r_svc_dual(grouped, signed_y, positive_penalty, negative_penalty, squared_hinge, tol_, max_iter_, rng,
                                  ordered_weight);
    };

    if (n_models == 1) {
        VectorXd weights = fit_one(1);
        coef_.row(0) = weights.head(n_features).transpose();
        intercept_(0) = fit_intercept_ ? intercept_scaling_ * weights(n_features) : 0.0;
    } else {
        for (int cls = 0; cls < n_models; ++cls) {
            VectorXd weights = fit_one(cls);
            coef_.row(cls) = weights.head(n_features).transpose();
            intercept_(cls) = fit_intercept_ ? intercept_scaling_ * weights(n_features) : 0.0;
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd LinearSVC::scores(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LinearSVC must be fitted before predict");
    }
    validation::check_X(X);
    if (X.cols() != coef_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd values = X * coef_.transpose();
    values.rowwise() += intercept_.transpose();
    return values;
}

VectorXi LinearSVC::predict_classes(const MatrixXd& X) const {
    MatrixXd values = scores(X);
    VectorXi predicted(X.rows());
    if (values.cols() == 1) {
        for (int i = 0; i < values.rows(); ++i) {
            predicted(i) = values(i, 0) >= 0.0 ? classes_(1) : classes_(0);
        }
        return predicted;
    }
    for (int i = 0; i < values.rows(); ++i) {
        Eigen::Index best = 0;
        values.row(i).maxCoeff(&best);
        predicted(i) = classes_(static_cast<int>(best));
    }
    return predicted;
}

MatrixXd LinearSVC::predict_proba(const MatrixXd& X) const {
    MatrixXd values = scores(X);
    MatrixXd probabilities(values.rows(), values.cols());
    for (int i = 0; i < values.rows(); ++i) {
        double largest = values.row(i).maxCoeff();
        double total = 0.0;
        for (int j = 0; j < values.cols(); ++j) {
            probabilities(i, j) = std::exp(values(i, j) - largest);
            total += probabilities(i, j);
        }
        probabilities.row(i) /= total;
    }
    if (probabilities.cols() == 1) {
        MatrixXd binary(values.rows(), 2);
        for (int i = 0; i < values.rows(); ++i) {
            double positive = 1.0 / (1.0 + std::exp(-values(i, 0)));
            binary(i, 1) = positive;
            binary(i, 0) = 1.0 - positive;
        }
        return binary;
    }
    return probabilities;
}

VectorXd LinearSVC::decision_function(const MatrixXd& X) const {
    MatrixXd values = scores(X);
    if (values.cols() == 1) {
        return values.col(0);
    }
    return values.rowwise().maxCoeff();
}

Params LinearSVC::get_params() const {
    return {{"C", std::to_string(C_)},
            {"max_iter", std::to_string(max_iter_)},
            {"lr", std::to_string(lr_)},
            {"random_state", std::to_string(random_state_)},
            {"tol", std::to_string(tol_)},
            {"fit_intercept", fit_intercept_ ? "true" : "false"},
            {"intercept_scaling", std::to_string(intercept_scaling_)},
            {"loss", loss_},
            {"dual", dual_},
            {"penalty", penalty_},
            {"multi_class", multi_class_},
            {"class_weight", [&]() {
                 if (class_weight_ != "dict") {
                     return class_weight_;
                 }
                 std::string encoded;
                 for (size_t index = 0; index < class_weight_labels_.size(); ++index) {
                     if (index > 0) {
                         encoded += ";";
                     }
                     encoded += std::to_string(class_weight_labels_[index]) + ":" +
                                std::to_string(class_weight_values_[index]);
                 }
                 return encoded;
             }()}};
}

Estimator& LinearSVC::set_params(const Params& params) {
    C_ = utils::get_param_double(params, "C", C_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    lr_ = utils::get_param_double(params, "lr", lr_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    loss_ = utils::get_param_string(params, "loss", loss_);
    dual_ = utils::get_param_string(params, "dual", dual_);
    penalty_ = utils::get_param_string(params, "penalty", penalty_);
    multi_class_ = utils::get_param_string(params, "multi_class", multi_class_);
    const std::string intercept = utils::get_param_string(params, "fit_intercept", fit_intercept_ ? "true" : "false");
    if (intercept == "true") {
        fit_intercept_ = true;
    } else if (intercept == "false") {
        fit_intercept_ = false;
    }
    intercept_scaling_ = utils::get_param_double(params, "intercept_scaling", intercept_scaling_);
    std::string weight_text = class_weight_;
    if (class_weight_ == "dict") {
        weight_text.clear();
        for (size_t index = 0; index < class_weight_labels_.size(); ++index) {
            if (index > 0) {
                weight_text += ";";
            }
            weight_text += std::to_string(class_weight_labels_[index]) + ":" + std::to_string(class_weight_values_[index]);
        }
    }
    weight_text = utils::get_param_string(params, "class_weight", weight_text);
    class_weight_labels_.clear();
    class_weight_values_.clear();
    if (weight_text == "none" || weight_text == "balanced") {
        class_weight_ = weight_text;
    } else {
        class_weight_ = "dict";
        size_t cursor = 0;
        while (cursor < weight_text.size()) {
            const size_t end = weight_text.find(';', cursor);
            const std::string piece = weight_text.substr(cursor, end == std::string::npos ? std::string::npos : end - cursor);
            const size_t colon = piece.find(':');
            if (colon == std::string::npos) {
                throw std::invalid_argument("class_weight dict entries must be label:weight");
            }
            class_weight_labels_.push_back(std::stoi(piece.substr(0, colon)));
            class_weight_values_.push_back(std::stod(piece.substr(colon + 1)));
            if (end == std::string::npos) {
                break;
            }
            cursor = end + 1;
        }
    }
    return *this;
}

// LinearSVC save/load implementation
void LinearSVC::save(const std::string& filepath) const {
    if (!fitted_) {
        throw std::runtime_error("LinearSVC must be fitted before saving");
    }
    
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    
    // Save basic parameters
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&C_), sizeof(C_));
    ofs.write(reinterpret_cast<const char*>(&max_iter_), sizeof(max_iter_));
    ofs.write(reinterpret_cast<const char*>(&lr_), sizeof(lr_));
    ofs.write(reinterpret_cast<const char*>(&random_state_), sizeof(random_state_));
    
    int n_models = static_cast<int>(coef_.rows());
    int n_features = static_cast<int>(coef_.cols());
    int n_classes = static_cast<int>(classes_.size());
    ofs.write(reinterpret_cast<const char*>(&n_models), sizeof(n_models));
    ofs.write(reinterpret_cast<const char*>(&n_features), sizeof(n_features));
    ofs.write(reinterpret_cast<const char*>(&n_classes), sizeof(n_classes));
    if (n_models * n_features > 0) {
        ofs.write(reinterpret_cast<const char*>(coef_.data()), n_models * n_features * sizeof(double));
    }
    if (n_models > 0) {
        ofs.write(reinterpret_cast<const char*>(intercept_.data()), n_models * sizeof(double));
    }
    if (n_classes > 0) {
        ofs.write(reinterpret_cast<const char*>(classes_.data()), n_classes * sizeof(int));
    }
    ofs.close();
}

void LinearSVC::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&C_), sizeof(C_));
    ifs.read(reinterpret_cast<char*>(&max_iter_), sizeof(max_iter_));
    ifs.read(reinterpret_cast<char*>(&lr_), sizeof(lr_));
    ifs.read(reinterpret_cast<char*>(&random_state_), sizeof(random_state_));

    int n_models = 0;
    int n_features = 0;
    int n_classes = 0;
    ifs.read(reinterpret_cast<char*>(&n_models), sizeof(n_models));
    ifs.read(reinterpret_cast<char*>(&n_features), sizeof(n_features));
    ifs.read(reinterpret_cast<char*>(&n_classes), sizeof(n_classes));
    coef_.resize(n_models, n_features);
    intercept_.resize(n_models);
    classes_.resize(n_classes);
    if (n_models * n_features > 0) {
        ifs.read(reinterpret_cast<char*>(coef_.data()), n_models * n_features * sizeof(double));
    }
    if (n_models > 0) {
        ifs.read(reinterpret_cast<char*>(intercept_.data()), n_models * sizeof(double));
    }
    if (n_classes > 0) {
        ifs.read(reinterpret_cast<char*>(classes_.data()), n_classes * sizeof(int));
    }
    ifs.close();
}

namespace {

std::vector<double> positive_sample_weight(const VectorXd& sample_weight, int n_samples) {
    std::vector<double> weight(static_cast<size_t>(n_samples), 1.0);
    if (sample_weight.size() == 0) {
        return weight;
    }
    if (sample_weight.size() != n_samples) {
        throw std::invalid_argument("sample_weight and X have incompatible shapes");
    }
    for (int row = 0; row < n_samples; ++row) {
        if (!(sample_weight(row) >= 0.0)) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
        weight[static_cast<size_t>(row)] = sample_weight(row);
    }
    return weight;
}

std::vector<double> class_multipliers(const VectorXi& classes, const VectorXd& y,
                                     const std::vector<double>& sample_weight, const std::string& mode,
                                     const std::vector<int>& labels, const std::vector<double>& values) {
    const int n_classes = static_cast<int>(classes.size());
    std::vector<double> multiplier(static_cast<size_t>(n_classes), 1.0);
    if (mode == "none" || mode.empty()) {
        return multiplier;
    }
    if (mode == "balanced") {
        std::vector<double> counts(static_cast<size_t>(n_classes), 0.0);
        double total = 0.0;
        for (int row = 0; row < y.size(); ++row) {
            const double weight = sample_weight[static_cast<size_t>(row)];
            if (!(weight > 0.0)) {
                continue;
            }
            const int label = static_cast<int>(std::lround(y(row)));
            for (int cls = 0; cls < n_classes; ++cls) {
                if (classes(cls) == label) {
                    counts[static_cast<size_t>(cls)] += weight;
                    total += weight;
                    break;
                }
            }
        }
        for (int cls = 0; cls < n_classes; ++cls) {
            if (!(counts[static_cast<size_t>(cls)] > 0.0)) {
                throw std::invalid_argument("class_weight balanced requires every class to have positive weight");
            }
            multiplier[static_cast<size_t>(cls)] =
                total / (static_cast<double>(n_classes) * counts[static_cast<size_t>(cls)]);
        }
        return multiplier;
    }
    if (mode != "dict") {
        throw std::invalid_argument("class_weight must be None, 'balanced', or a dict");
    }
    int matched = 0;
    std::vector<char> seen(labels.size(), 0);
    for (int cls = 0; cls < n_classes; ++cls) {
        const auto found = std::find(labels.begin(), labels.end(), classes(cls));
        if (found == labels.end()) {
            continue;
        }
        const size_t offset = static_cast<size_t>(std::distance(labels.begin(), found));
        multiplier[static_cast<size_t>(cls)] = values[offset];
        seen[offset] = 1;
        ++matched;
    }
    if ((n_classes - matched) > 0 && matched != static_cast<int>(labels.size())) {
        throw std::invalid_argument("class_weight is missing a class label that is present in y");
    }
    return multiplier;
}

MatrixXd ovr_from_ovo(const MatrixXd& ovo, int n_classes) {
    const int n_samples = static_cast<int>(ovo.rows());
    MatrixXd votes = MatrixXd::Zero(n_samples, n_classes);
    MatrixXd confidence = MatrixXd::Zero(n_samples, n_classes);
    int pair = 0;
    for (int first = 0; first < n_classes; ++first) {
        for (int second = first + 1; second < n_classes; ++second) {
            for (int row = 0; row < n_samples; ++row) {
                const double decision = ovo(row, pair);
                const double signed_confidence = -decision;
                confidence(row, first) -= signed_confidence;
                confidence(row, second) += signed_confidence;
                if (decision < 0.0) {
                    votes(row, second) += 1.0;
                } else {
                    votes(row, first) += 1.0;
                }
            }
            ++pair;
        }
    }
    MatrixXd transformed(n_samples, n_classes);
    for (int row = 0; row < n_samples; ++row) {
        for (int cls = 0; cls < n_classes; ++cls) {
            const double value = confidence(row, cls);
            transformed(row, cls) = votes(row, cls) + value / (3.0 * (std::abs(value) + 1.0));
        }
    }
    return transformed;
}

VectorXd flatten_matrix(const MatrixXd& matrix) {
    VectorXd flat(matrix.rows() * matrix.cols());
    for (int row = 0; row < matrix.rows(); ++row) {
        for (int col = 0; col < matrix.cols(); ++col) {
            flat(row * static_cast<int>(matrix.cols()) + col) = matrix(row, col);
        }
    }
    return flat;
}

}  // namespace

// SVR implementation
SVR::SVR(double C, double epsilon, int max_iter, double lr, int random_state,
         const std::string& kernel, double gamma, double degree, double coef0, double tol,
         bool shrinking, double cache_size)
    : C_(C), epsilon_(epsilon), kernel_(kernel), gamma_(gamma), degree_(degree), coef0_(coef0),
      max_iter_(max_iter), lr_(lr), random_state_(random_state), tol_(tol), shrinking_(shrinking),
      cache_size_(cache_size) {}

double SVR::kernel_between(const VectorXd& left, const VectorXd& right) const {
    return kernel_value(left, right, kernel_, gamma_, degree_, coef0_);
}

Estimator& SVR::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& SVR::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (C_ <= 0.0) {
        throw std::invalid_argument("C must be positive");
    }
    if (max_iter_ == 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (lr_ <= 0.0) {
        throw std::invalid_argument("learning rate must be positive");
    }
    if (epsilon_ < 0.0) {
        throw std::invalid_argument("epsilon must be non-negative");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
    if (!(cache_size_ > 0.0)) {
        throw std::invalid_argument("cache_size must be positive");
    }
    gamma_ = scaled_gamma(gamma_, X);

    const std::vector<double> row_weight = positive_sample_weight(sample_weight, static_cast<int>(X.rows()));
    std::vector<int> keep;
    keep.reserve(row_weight.size());
    for (int row = 0; row < static_cast<int>(row_weight.size()); ++row) {
        if (row_weight[static_cast<size_t>(row)] > 0.0) {
            keep.push_back(row);
        }
    }
    if (keep.empty()) {
        throw std::invalid_argument("sample_weight must contain a positive value");
    }
    const int n_samples = static_cast<int>(keep.size());
    MatrixXd kept(n_samples, X.cols());
    VectorXd kept_y(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        kept.row(row) = X.row(keep[static_cast<size_t>(row)]);
        kept_y(row) = y(keep[static_cast<size_t>(row)]);
    }
    MatrixXd doubled(2 * n_samples, X.cols());
    doubled.topRows(n_samples) = kept;
    doubled.bottomRows(n_samples) = kept;
    std::vector<signed char> signs(static_cast<size_t>(2 * n_samples));
    std::vector<double> linear(static_cast<size_t>(2 * n_samples));
    std::vector<double> upper(static_cast<size_t>(2 * n_samples));
    for (int i = 0; i < n_samples; ++i) {
        const double penalty = row_weight[static_cast<size_t>(keep[static_cast<size_t>(i)])] * C_;
        signs[static_cast<size_t>(i)] = 1;
        signs[static_cast<size_t>(i + n_samples)] = -1;
        linear[static_cast<size_t>(i)] = epsilon_ - kept_y(i);
        linear[static_cast<size_t>(i + n_samples)] = epsilon_ + kept_y(i);
        upper[static_cast<size_t>(i)] = penalty;
        upper[static_cast<size_t>(i + n_samples)] = penalty;
    }
    SmoModel solved = solve_c_svc(doubled, signs, C_, tol_, max_iter_,
                                  [this](const VectorXd& left, const VectorXd& right) {
                                      return kernel_between(left, right);
                                  }, linear, {}, false, shrinking_, cache_size_, upper);
    alpha_.resize(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        const double upper_coef = solved.dual(i);
        const double lower = -solved.dual(i + n_samples);
        alpha_(i) = upper_coef - lower;
    }
    b_ = -solved.rho;
    X_train_ = kept;
    if (kernel_ == "linear") {
        w_ = kept.transpose() * alpha_;
    } else {
        w_.resize(0);
    }
    fitted_ = true;
    return *this;
}

VectorXd SVR::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SVR must be fitted before predict");
    }
    validation::check_X(X);
    if (X.cols() != X_train_.cols()) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    if (kernel_ == "linear") {
        return (X * w_).array() + b_;
    }
    VectorXd predictions(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        double value = b_;
        for (int sample = 0; sample < X_train_.rows(); ++sample) {
            if (alpha_(sample) != 0.0) {
                value += alpha_(sample) * kernel_between(X.row(row), X_train_.row(sample));
            }
        }
        predictions(row) = value;
    }
    return predictions;
}

Params SVR::get_params() const {
    return {
        {"C", std::to_string(C_)},
        {"epsilon", std::to_string(epsilon_)},
        {"kernel", kernel_},
        {"gamma", std::to_string(gamma_)},
        {"degree", std::to_string(degree_)},
        {"coef0", std::to_string(coef0_)},
        {"max_iter", std::to_string(max_iter_)},
        {"lr", std::to_string(lr_)},
        {"random_state", std::to_string(random_state_)},
        {"tol", std::to_string(tol_)},
        {"shrinking", shrinking_ ? "true" : "false"},
        {"cache_size", std::to_string(cache_size_)}
    };
}

Estimator& SVR::set_params(const Params& params) {
    C_ = utils::get_param_double(params, "C", C_);
    epsilon_ = utils::get_param_double(params, "epsilon", epsilon_);
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    degree_ = utils::get_param_double(params, "degree", degree_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    lr_ = utils::get_param_double(params, "lr", lr_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    shrinking_ = utils::get_param_bool(params, "shrinking", shrinking_);
    cache_size_ = utils::get_param_double(params, "cache_size", cache_size_);
    return *this;
}

VectorXd solve_l2r_svr_dual(const MatrixXd& X, const VectorXd& y, double C, double epsilon,
                            bool squared_loss, double tol, int max_iter, LiblinearRng& rng,
                            const std::vector<double>& sample_weight) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> beta(n_samples, 0.0);
    std::vector<double> qd(n_samples, 0.0);
    std::vector<double> lambda(n_samples, 0.0);
    std::vector<double> upper(n_samples, infinity);
    for (int row = 0; row < n_samples; ++row) {
        const double weighted = sample_weight[static_cast<size_t>(row)] * C;
        if (squared_loss) {
            lambda[static_cast<size_t>(row)] = 0.5 / weighted;
        } else {
            upper[static_cast<size_t>(row)] = weighted;
        }
    }
    std::vector<int> index(n_samples);
    VectorXd weights = VectorXd::Zero(n_features);
    for (int i = 0; i < n_samples; ++i) {
        qd[static_cast<size_t>(i)] = X.row(i).squaredNorm();
        index[static_cast<size_t>(i)] = i;
    }

    int active_size = n_samples;
    double gmax_old = infinity;
    double gnorm_init = -1.0;
    for (int iter = 0; iter < max_iter; ++iter) {
        double gmax_new = 0.0;
        double gnorm_new = 0.0;
        for (int i = 0; i < active_size; ++i) {
            uint32_t span = static_cast<uint32_t>(active_size - i);
            int swap_at = i + static_cast<int>(rng.bounded(span));
            std::swap(index[static_cast<size_t>(i)], index[static_cast<size_t>(swap_at)]);
        }
        for (int s = 0; s < active_size; ++s) {
            const int i = index[static_cast<size_t>(s)];
            const double penalty = lambda[static_cast<size_t>(i)];
            const double bound = upper[static_cast<size_t>(i)];
            double gradient = -y(i) + penalty * beta[static_cast<size_t>(i)] + X.row(i).dot(weights);
            const double curvature = qd[static_cast<size_t>(i)] + penalty;
            const double positive = gradient + epsilon;
            const double negative = gradient - epsilon;
            double violation = 0.0;
            if (beta[static_cast<size_t>(i)] == 0.0) {
                if (positive < 0.0) {
                    violation = -positive;
                } else if (negative > 0.0) {
                    violation = negative;
                } else if (positive > gmax_old && negative < -gmax_old) {
                    --active_size;
                    std::swap(index[static_cast<size_t>(s)], index[static_cast<size_t>(active_size)]);
                    --s;
                    continue;
                }
            } else if (beta[static_cast<size_t>(i)] >= bound) {
                if (positive > 0.0) {
                    violation = positive;
                } else if (positive < -gmax_old) {
                    --active_size;
                    std::swap(index[static_cast<size_t>(s)], index[static_cast<size_t>(active_size)]);
                    --s;
                    continue;
                }
            } else if (beta[static_cast<size_t>(i)] <= -bound) {
                if (negative < 0.0) {
                    violation = -negative;
                } else if (negative > gmax_old) {
                    --active_size;
                    std::swap(index[static_cast<size_t>(s)], index[static_cast<size_t>(active_size)]);
                    --s;
                    continue;
                }
            } else if (beta[static_cast<size_t>(i)] > 0.0) {
                violation = std::abs(positive);
            } else {
                violation = std::abs(negative);
            }

            gmax_new = std::max(gmax_new, violation);
            gnorm_new += violation;
            double step;
            if (positive < curvature * beta[static_cast<size_t>(i)]) {
                step = -positive / curvature;
            } else if (negative > curvature * beta[static_cast<size_t>(i)]) {
                step = -negative / curvature;
            } else {
                step = -beta[static_cast<size_t>(i)];
            }
            if (std::abs(step) < 1e-12) {
                continue;
            }
            const double beta_old = beta[static_cast<size_t>(i)];
            double updated = beta_old + step;
            if (updated > bound) {
                updated = bound;
            }
            if (updated < -bound) {
                updated = -bound;
            }
            beta[static_cast<size_t>(i)] = updated;
            step = updated - beta_old;
            if (step != 0.0) {
                weights += step * X.row(i).transpose();
            }
        }
        if (iter == 0) {
            gnorm_init = gnorm_new;
        }
        if (gnorm_new <= tol * gnorm_init) {
            if (active_size == n_samples) {
                break;
            }
            active_size = n_samples;
            gmax_old = infinity;
            continue;
        }
        gmax_old = gmax_new;
    }
    return weights;
}

// LinearSVR implementation
LinearSVR::LinearSVR(double C, double epsilon, int max_iter, double lr, int random_state,
                     double tol, bool fit_intercept, const std::string& loss, const std::string& dual,
                     double intercept_scaling)
    : C_(C), epsilon_(epsilon), max_iter_(max_iter), lr_(lr), random_state_(random_state),
      tol_(tol), fit_intercept_(fit_intercept), intercept_scaling_(intercept_scaling), loss_(loss), dual_(dual) {}

Estimator& LinearSVR::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& LinearSVR::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (C_ <= 0.0) {
        throw std::invalid_argument("C must be positive");
    }
    if (epsilon_ < 0.0) {
        throw std::invalid_argument("epsilon must be non-negative");
    }
    if (max_iter_ <= 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (lr_ <= 0.0) {
        throw std::invalid_argument("learning rate must be positive");
    }
    const bool squared = loss_ == "squared_epsilon_insensitive";
    if (!squared && loss_ != "epsilon_insensitive") {
        throw std::invalid_argument("loss must be epsilon_insensitive or squared_epsilon_insensitive");
    }
    if (fit_intercept_ && intercept_scaling_ <= 0.0) {
        throw std::invalid_argument("intercept_scaling must be greater than 0 when fit_intercept is true");
    }

    VectorXd row_weight = sample_weight.size() == 0 ? VectorXd::Ones(y.size()) : sample_weight;
    if (row_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    std::vector<int> keep;
    keep.reserve(static_cast<size_t>(y.size()));
    for (int row = 0; row < row_weight.size(); ++row) {
        if (!(row_weight(row) >= 0.0)) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
        if (row_weight(row) > 0.0) {
            keep.push_back(row);
        }
    }
    if (keep.empty()) {
        throw std::invalid_argument("sample_weight must contain a positive value");
    }

    const int n_features = static_cast<int>(X.cols());
    const int n_kept = static_cast<int>(keep.size());
    MatrixXd design(n_kept, fit_intercept_ ? n_features + 1 : n_features);
    VectorXd target(n_kept);
    std::vector<double> kept_weight(static_cast<size_t>(n_kept));
    for (int row = 0; row < n_kept; ++row) {
        const int source = keep[static_cast<size_t>(row)];
        design.row(row).head(n_features) = X.row(source);
        if (fit_intercept_) {
            design(row, n_features) = intercept_scaling_;
        }
        target(row) = y(source);
        kept_weight[static_cast<size_t>(row)] = row_weight(source);
    }
    LiblinearRng rng(liblinear_seed(random_state_));
    const bool primal = use_primal_solver(dual_, static_cast<int>(X.rows()), n_features, squared, loss_);
    VectorXd weights = primal ? solve_l2r_l2_svr_primal(design, target, C_, epsilon_, tol_, max_iter_, kept_weight)
                              : solve_l2r_svr_dual(design, target, C_, epsilon_, squared, tol_, max_iter_, rng, kept_weight);
    w_ = weights.head(n_features);
    b_ = fit_intercept_ ? intercept_scaling_ * weights(n_features) : 0.0;
    fitted_ = true;
    return *this;
}

VectorXd LinearSVR::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LinearSVR must be fitted before predict");
    }
    validation::check_X(X);
    
    if (X.cols() != w_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    VectorXd predictions(X.rows());
    for (int i = 0; i < X.rows(); ++i) {
        predictions(i) = X.row(i).dot(w_) + b_;
    }
    
    return predictions;
}

Params LinearSVR::get_params() const {
    return {
        {"C", std::to_string(C_)},
        {"epsilon", std::to_string(epsilon_)},
        {"max_iter", std::to_string(max_iter_)},
        {"lr", std::to_string(lr_)},
        {"random_state", std::to_string(random_state_)},
        {"tol", std::to_string(tol_)},
        {"fit_intercept", fit_intercept_ ? "true" : "false"},
        {"intercept_scaling", std::to_string(intercept_scaling_)},
        {"loss", loss_},
        {"dual", dual_}
    };
}

Estimator& LinearSVR::set_params(const Params& params) {
    C_ = utils::get_param_double(params, "C", C_);
    epsilon_ = utils::get_param_double(params, "epsilon", epsilon_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    lr_ = utils::get_param_double(params, "lr", lr_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    loss_ = utils::get_param_string(params, "loss", loss_);
    dual_ = utils::get_param_string(params, "dual", dual_);
    const std::string intercept = utils::get_param_string(params, "fit_intercept", fit_intercept_ ? "true" : "false");
    if (intercept == "true") {
        fit_intercept_ = true;
    } else if (intercept == "false") {
        fit_intercept_ = false;
    }
    intercept_scaling_ = utils::get_param_double(params, "intercept_scaling", intercept_scaling_);
    return *this;
}

// NuSVC implementation
NuSVC::NuSVC(double nu, int max_iter, double lr, int random_state, const std::string& kernel,
             double gamma, double degree, double coef0, double tol, bool probability, bool shrinking,
             double cache_size, const std::string& class_weight, const std::vector<int>& class_weight_labels,
             const std::vector<double>& class_weight_values, const std::string& decision_function_shape,
             bool break_ties)
    : nu_(nu), max_iter_(max_iter), lr_(lr), random_state_(random_state), kernel_(kernel),
      gamma_(gamma), degree_(degree), coef0_(coef0), tol_(tol), probability_(probability),
      shrinking_(shrinking), cache_size_(cache_size), class_weight_(class_weight),
      class_weight_labels_(class_weight_labels), class_weight_values_(class_weight_values),
      decision_function_shape_(decision_function_shape), break_ties_(break_ties) {}

double NuSVC::kernel_between(const VectorXd& left, const VectorXd& right) const {
    return kernel_value(left, right, kernel_, gamma_, degree_, coef0_);
}

Estimator& NuSVC::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& NuSVC::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (nu_ <= 0.0 || nu_ > 1.0) {
        throw std::invalid_argument("nu must be in (0, 1]");
    }
    if (max_iter_ == 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
    if (!(cache_size_ > 0.0)) {
        throw std::invalid_argument("cache_size must be positive");
    }
    if (decision_function_shape_ != "ovr" && decision_function_shape_ != "ovo") {
        throw std::invalid_argument("decision_function_shape must be 'ovr' or 'ovo'");
    }
    X_train_ = X;
    classes_ = unique_classes_from_y(y);
    if (classes_.size() < 2) {
        throw std::invalid_argument("NuSVC requires at least two classes");
    }
    gamma_ = scaled_gamma(gamma_, X);

    const int n_samples = static_cast<int>(X.rows());
    const int n_classes = static_cast<int>(classes_.size());
    const int n_pairs = n_classes * (n_classes - 1) / 2;
    pair_coef_ = MatrixXd::Zero(n_pairs, n_samples);
    pair_rho_ = VectorXd::Zero(n_pairs);
    const std::vector<double> row_weight = positive_sample_weight(sample_weight, n_samples);
    const std::vector<double> multipliers =
        class_multipliers(classes_, y, row_weight, class_weight_, class_weight_labels_, class_weight_values_);
    class_weight_fitted_ = VectorXd::Ones(n_classes);
    for (int cls = 0; cls < n_classes; ++cls) {
        class_weight_fitted_(cls) = multipliers[static_cast<size_t>(cls)];
    }
    std::vector<std::vector<int>> members(static_cast<size_t>(n_classes));
    for (int i = 0; i < n_samples; ++i) {
        if (!(row_weight[static_cast<size_t>(i)] > 0.0)) {
            continue;
        }
        const int label = static_cast<int>(std::lround(y(i)));
        for (int cls = 0; cls < n_classes; ++cls) {
            if (classes_(cls) == label) {
                members[static_cast<size_t>(cls)].push_back(i);
                break;
            }
        }
    }

    std::mt19937 fold_rng;
    const uint32_t platt_seed = probability_ ? probability_seed(random_state_) : 0u;
    prob_a_.clear();
    prob_b_.clear();
    int pair = 0;
    for (int first = 0; first < n_classes; ++first) {
        for (int second = first + 1; second < n_classes; ++second) {
            const auto& positive = members[static_cast<size_t>(first)];
            const auto& negative = members[static_cast<size_t>(second)];
            const int pair_rows = static_cast<int>(positive.size() + negative.size());
            MatrixXd subset(pair_rows, X.cols());
            std::vector<signed char> signed_y(static_cast<size_t>(pair_rows));
            std::vector<int> origin(static_cast<size_t>(pair_rows));
            std::vector<double> linear(static_cast<size_t>(pair_rows), 0.0);
            std::vector<double> initial(static_cast<size_t>(pair_rows), 0.0);
            std::vector<double> box(static_cast<size_t>(pair_rows), 1.0);
            int row = 0;
            for (int index : positive) {
                subset.row(row) = X.row(index);
                signed_y[static_cast<size_t>(row)] = 1;
                origin[static_cast<size_t>(row)] = index;
                box[static_cast<size_t>(row)] = row_weight[static_cast<size_t>(index)] * multipliers[static_cast<size_t>(first)];
                ++row;
            }
            for (int index : negative) {
                subset.row(row) = X.row(index);
                signed_y[static_cast<size_t>(row)] = -1;
                origin[static_cast<size_t>(row)] = index;
                box[static_cast<size_t>(row)] = row_weight[static_cast<size_t>(index)] * multipliers[static_cast<size_t>(second)];
                ++row;
            }
            double nu_mass = 0.0;
            for (double bound : box) {
                nu_mass += nu_ * bound;
            }
            double positive_mass = nu_mass / 2.0;
            double negative_mass = positive_mass;
            for (int sample = 0; sample < pair_rows; ++sample) {
                double& remaining = signed_y[static_cast<size_t>(sample)] > 0 ? positive_mass : negative_mass;
                const double taken = std::min(box[static_cast<size_t>(sample)], remaining);
                initial[static_cast<size_t>(sample)] = taken;
                remaining -= taken;
            }
            if (probability_) {
                fold_rng.seed(platt_seed);
                std::vector<int> permutation(static_cast<size_t>(pair_rows));
                std::iota(permutation.begin(), permutation.end(), 0);
                for (int index = 0; index < pair_rows; ++index) {
                    const int swap_with = index + static_cast<int>(bounded_rand_int(
                                                      fold_rng, static_cast<uint32_t>(pair_rows - index)));
                    std::swap(permutation[static_cast<size_t>(index)], permutation[static_cast<size_t>(swap_with)]);
                }
                std::vector<double> decisions(static_cast<size_t>(pair_rows), 0.0);
                std::vector<double> platt_labels(static_cast<size_t>(pair_rows));
                for (int index = 0; index < pair_rows; ++index) {
                    platt_labels[static_cast<size_t>(index)] = static_cast<double>(signed_y[static_cast<size_t>(index)]);
                }
                for (int fold = 0; fold < 5; ++fold) {
                    const int begin = fold * pair_rows / 5;
                    const int end = (fold + 1) * pair_rows / 5;
                    const int train_count = pair_rows - (end - begin);
                    MatrixXd train(train_count, subset.cols());
                    std::vector<signed char> train_labels(static_cast<size_t>(train_count));
                    int cursor = 0;
                    int positive_count = 0;
                    int negative_count = 0;
                    auto take = [&](int index) {
                        train.row(cursor) = subset.row(permutation[static_cast<size_t>(index)]);
                        train_labels[static_cast<size_t>(cursor)] = signed_y[static_cast<size_t>(permutation[static_cast<size_t>(index)])];
                        if (train_labels[static_cast<size_t>(cursor)] > 0) {
                            ++positive_count;
                        } else {
                            ++negative_count;
                        }
                        ++cursor;
                    };
                    for (int index = 0; index < begin; ++index) {
                        take(index);
                    }
                    for (int index = end; index < pair_rows; ++index) {
                        take(index);
                    }
                    if (positive_count == 0 && negative_count == 0) {
                        for (int index = begin; index < end; ++index) {
                            decisions[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = 0.0;
                        }
                    } else if (negative_count == 0) {
                        for (int index = begin; index < end; ++index) {
                            decisions[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = 1.0;
                        }
                    } else if (positive_count == 0) {
                        for (int index = begin; index < end; ++index) {
                            decisions[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = -1.0;
                        }
                    } else {
                        std::vector<int> grouped;
                        grouped.reserve(static_cast<size_t>(train_count));
                        for (int sample = 0; sample < train_count; ++sample) {
                            if (train_labels[static_cast<size_t>(sample)] < 0) {
                                grouped.push_back(sample);
                            }
                        }
                        for (int sample = 0; sample < train_count; ++sample) {
                            if (train_labels[static_cast<size_t>(sample)] > 0) {
                                grouped.push_back(sample);
                            }
                        }
                        MatrixXd ordered(train_count, subset.cols());
                        std::vector<signed char> ordered_labels(static_cast<size_t>(train_count));
                        std::vector<double> fold_initial(static_cast<size_t>(train_count), 0.0);
                        double positive_left = nu_ * static_cast<double>(train_count) / 2.0;
                        double negative_left = positive_left;
                        for (int sample = 0; sample < train_count; ++sample) {
                            ordered.row(sample) = train.row(grouped[static_cast<size_t>(sample)]);
                            const signed char label =
                                train_labels[static_cast<size_t>(grouped[static_cast<size_t>(sample)])] < 0 ? 1 : -1;
                            ordered_labels[static_cast<size_t>(sample)] = label;
                            double& remaining = label > 0 ? positive_left : negative_left;
                            const double taken = std::min(1.0, remaining);
                            fold_initial[static_cast<size_t>(sample)] = taken;
                            remaining -= taken;
                        }
                        std::vector<double> fold_linear(static_cast<size_t>(train_count), 0.0);
                        const SmoModel fold_model = solve_c_svc(
                            ordered, ordered_labels, 1.0, tol_, max_iter_,
                            [this](const VectorXd& left, const VectorXd& right) { return kernel_between(left, right); },
                            fold_linear, fold_initial, true, shrinking_, cache_size_);
                        const double scale = fold_model.nu_sum;
                        for (int index = begin; index < end; ++index) {
                            const VectorXd query = subset.row(permutation[static_cast<size_t>(index)]);
                            double value = 0.0;
                            for (int sample = 0; sample < train_count; ++sample) {
                                value += fold_model.dual(sample) * kernel_between(query, ordered.row(sample));
                            }
                            const double decision = scale > 0.0 ? (value - fold_model.rho) / scale : 0.0;
                            decisions[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = -decision;
                        }
                    }
                }
                double slope = 0.0;
                double offset = 0.0;
                sigmoid_train(decisions, platt_labels, slope, offset);
                prob_a_.push_back(slope);
                prob_b_.push_back(offset);
            }
            SmoModel solved = solve_c_svc(subset, signed_y, 1.0, tol_, max_iter_,
                                          [this](const VectorXd& left, const VectorXd& right) {
                                              return kernel_between(left, right);
                                          }, linear, initial, true, shrinking_, cache_size_, box);
            if (!(solved.nu_sum > 0.0)) {
                throw std::invalid_argument("nu is infeasible for this class pair");
            }
            for (int i = 0; i < solved.dual.size(); ++i) {
                pair_coef_(pair, origin[static_cast<size_t>(i)]) = solved.dual(i) / solved.nu_sum;
            }
            pair_rho_(pair) = solved.rho / solved.nu_sum;
            ++pair;
        }
    }
    fitted_ = true;
    return *this;
}

VectorXd NuSVC::pair_scores(const MatrixXd& X, int pair) const {
    if (!fitted_) {
        throw std::runtime_error("NuSVC must be fitted before predict");
    }
    if (X.cols() != X_train_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    VectorXd scores(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        double value = 0.0;
        for (int sample = 0; sample < X_train_.rows(); ++sample) {
            const double weight = pair_coef_(pair, sample);
            if (weight != 0.0) {
                value += weight * kernel_between(X.row(row), X_train_.row(sample));
            }
        }
        scores(row) = value - pair_rho_(pair);
    }
    return scores;
}

MatrixXd NuSVC::predict_proba(const MatrixXd& X) const {
    const int n_classes = static_cast<int>(classes_.size());
    MatrixXd votes = MatrixXd::Zero(X.rows(), n_classes);
    if (!probability_) {
        int pair = 0;
        for (int first = 0; first < n_classes; ++first) {
            for (int second = first + 1; second < n_classes; ++second) {
                VectorXd scores = pair_scores(X, pair);
                for (int row = 0; row < scores.size(); ++row) {
                    if (scores(row) > 0.0) {
                        votes(row, first) += 1.0;
                    } else {
                        votes(row, second) += 1.0;
                    }
                }
                ++pair;
            }
        }
        for (int row = 0; row < votes.rows(); ++row) {
            const double total = votes.row(row).sum();
            if (total > 0.0) {
                votes.row(row) /= total;
            }
        }
        return votes;
    }
    constexpr double min_probability = 1e-7;
    for (int row = 0; row < X.rows(); ++row) {
        std::vector<std::vector<double>> pairwise(static_cast<size_t>(n_classes),
                                                  std::vector<double>(static_cast<size_t>(n_classes), 0.0));
        int pair = 0;
        for (int first = 0; first < n_classes; ++first) {
            for (int second = first + 1; second < n_classes; ++second) {
                const double probability = std::min(
                    1.0 - min_probability,
                    std::max(min_probability, sigmoid_predict(pair_scores(X, pair)(row), prob_a_[static_cast<size_t>(pair)],
                                                              prob_b_[static_cast<size_t>(pair)])));
                pairwise[static_cast<size_t>(first)][static_cast<size_t>(second)] = probability;
                pairwise[static_cast<size_t>(second)][static_cast<size_t>(first)] = 1.0 - probability;
                ++pair;
            }
        }
        std::vector<double> probability;
        multiclass_probability(pairwise, probability);
        for (int cls = 0; cls < n_classes; ++cls) {
            votes(row, cls) = probability[static_cast<size_t>(cls)];
        }
    }
    return votes;
}

MatrixXd NuSVC::ovo_scores(const MatrixXd& X) const {
    const int n_classes = static_cast<int>(classes_.size());
    const int n_pairs = n_classes * (n_classes - 1) / 2;
    MatrixXd scores(X.rows(), std::max(n_pairs, 1));
    for (int pair = 0; pair < n_pairs; ++pair) {
        scores.col(pair) = pair_scores(X, pair);
    }
    return scores;
}

MatrixXd NuSVC::decision_matrix(const MatrixXd& X) const {
    MatrixXd ovo = ovo_scores(X);
    if (classes_.size() <= 2) {
        MatrixXd binary(X.rows(), 1);
        binary.col(0) = -ovo.col(0);
        return binary;
    }
    if (decision_function_shape_ == "ovo") {
        return ovo;
    }
    return ovr_from_ovo(ovo, static_cast<int>(classes_.size()));
}

MatrixXd NuSVC::predict_log_proba(const MatrixXd& X) const {
    return predict_proba(X).array().log().matrix();
}

VectorXi NuSVC::predict_classes(const MatrixXd& X) const {
    if (break_ties_ && decision_function_shape_ == "ovo") {
        throw std::invalid_argument("break_ties must be False when decision_function_shape is 'ovo'");
    }
    const int n_classes = static_cast<int>(classes_.size());
    if (break_ties_ && decision_function_shape_ == "ovr" && n_classes > 2) {
        const MatrixXd decisions = decision_matrix(X);
        VectorXi predicted(decisions.rows());
        for (int row = 0; row < decisions.rows(); ++row) {
            Eigen::Index best = 0;
            decisions.row(row).maxCoeff(&best);
            predicted(row) = classes_(static_cast<int>(best));
        }
        return predicted;
    }
    MatrixXd votes = MatrixXd::Zero(X.rows(), n_classes);
    int pair = 0;
    for (int first = 0; first < n_classes; ++first) {
        for (int second = first + 1; second < n_classes; ++second) {
            VectorXd scores = pair_scores(X, pair);
            for (int row = 0; row < scores.size(); ++row) {
                if (scores(row) > 0.0) {
                    votes(row, first) += 1.0;
                } else {
                    votes(row, second) += 1.0;
                }
            }
            ++pair;
        }
    }
    VectorXi predicted(votes.rows());
    for (int row = 0; row < votes.rows(); ++row) {
        Eigen::Index best = 0;
        votes.row(row).maxCoeff(&best);
        predicted(row) = classes_(static_cast<int>(best));
    }
    return predicted;
}

VectorXd NuSVC::decision_function(const MatrixXd& X) const {
    if (classes_.size() <= 2) {
        VectorXd scores = pair_scores(X, 0);
        scores *= -1.0;
        return scores;
    }
    return flatten_matrix(decision_matrix(X));
}

Params NuSVC::get_params() const {
    return {
        {"nu", std::to_string(nu_)},
        {"kernel", kernel_},
        {"gamma", std::to_string(gamma_)},
        {"degree", std::to_string(degree_)},
        {"coef0", std::to_string(coef0_)},
        {"max_iter", std::to_string(max_iter_)},
        {"tol", std::to_string(tol_)},
        {"lr", std::to_string(lr_)},
        {"random_state", std::to_string(random_state_)},
        {"probability", probability_ ? "true" : "false"},
        {"shrinking", shrinking_ ? "true" : "false"},
        {"cache_size", std::to_string(cache_size_)},
        {"class_weight", class_weight_},
        {"decision_function_shape", decision_function_shape_},
        {"break_ties", break_ties_ ? "true" : "false"}
    };
}

Estimator& NuSVC::set_params(const Params& params) {
    nu_ = utils::get_param_double(params, "nu", nu_);
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    degree_ = utils::get_param_double(params, "degree", degree_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    lr_ = utils::get_param_double(params, "lr", lr_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    const std::string probability = utils::get_param_string(params, "probability", probability_ ? "true" : "false");
    if (probability == "true") {
        probability_ = true;
    } else if (probability == "false") {
        probability_ = false;
    }
    shrinking_ = utils::get_param_bool(params, "shrinking", shrinking_);
    cache_size_ = utils::get_param_double(params, "cache_size", cache_size_);
    class_weight_ = utils::get_param_string(params, "class_weight", class_weight_);
    decision_function_shape_ = utils::get_param_string(params, "decision_function_shape", decision_function_shape_);
    break_ties_ = utils::get_param_bool(params, "break_ties", break_ties_);
    return *this;
}

// NuSVR implementation
NuSVR::NuSVR(double nu, double C, int max_iter, double lr, int random_state, const std::string& kernel,
             double gamma, double degree, double coef0, double tol, bool shrinking, double cache_size)
    : nu_(nu), C_(C), max_iter_(max_iter), lr_(lr), random_state_(random_state), kernel_(kernel),
      gamma_(gamma), degree_(degree), coef0_(coef0), tol_(tol), shrinking_(shrinking),
      cache_size_(cache_size) {}

double NuSVR::kernel_between(const VectorXd& left, const VectorXd& right) const {
    return kernel_value(left, right, kernel_, gamma_, degree_, coef0_);
}

Estimator& NuSVR::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& NuSVR::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (nu_ <= 0.0 || nu_ > 1.0) {
        throw std::invalid_argument("nu must be in (0, 1]");
    }
    if (C_ <= 0.0) {
        throw std::invalid_argument("C must be positive");
    }
    if (max_iter_ == 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
    if (!(cache_size_ > 0.0)) {
        throw std::invalid_argument("cache_size must be positive");
    }
    gamma_ = scaled_gamma(gamma_, X);

    const std::vector<double> row_weight = positive_sample_weight(sample_weight, static_cast<int>(X.rows()));
    std::vector<int> keep;
    for (int row = 0; row < static_cast<int>(row_weight.size()); ++row) {
        if (row_weight[static_cast<size_t>(row)] > 0.0) {
            keep.push_back(row);
        }
    }
    if (keep.empty()) {
        throw std::invalid_argument("sample_weight must contain a positive value");
    }
    const int n_samples = static_cast<int>(keep.size());
    MatrixXd kept(n_samples, X.cols());
    VectorXd kept_y(n_samples);
    std::vector<double> box(static_cast<size_t>(2 * n_samples));
    double sum = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        kept.row(i) = X.row(keep[static_cast<size_t>(i)]);
        kept_y(i) = y(keep[static_cast<size_t>(i)]);
        const double penalty = row_weight[static_cast<size_t>(keep[static_cast<size_t>(i)])] * C_;
        box[static_cast<size_t>(i)] = penalty;
        box[static_cast<size_t>(i + n_samples)] = penalty;
        sum += penalty * nu_;
    }
    sum /= 2.0;
    MatrixXd doubled(2 * n_samples, X.cols());
    doubled.topRows(n_samples) = kept;
    doubled.bottomRows(n_samples) = kept;
    std::vector<signed char> signs(static_cast<size_t>(2 * n_samples));
    std::vector<double> linear(static_cast<size_t>(2 * n_samples));
    std::vector<double> initial(static_cast<size_t>(2 * n_samples), 0.0);
    for (int i = 0; i < n_samples; ++i) {
        const double taken = std::min(sum, box[static_cast<size_t>(i)]);
        initial[static_cast<size_t>(i)] = taken;
        initial[static_cast<size_t>(i + n_samples)] = taken;
        sum -= taken;
        signs[static_cast<size_t>(i)] = 1;
        signs[static_cast<size_t>(i + n_samples)] = -1;
        linear[static_cast<size_t>(i)] = -kept_y(i);
        linear[static_cast<size_t>(i + n_samples)] = kept_y(i);
    }
    SmoModel solved = solve_c_svc(doubled, signs, C_, tol_, max_iter_,
                                  [this](const VectorXd& left, const VectorXd& right) {
                                      return kernel_between(left, right);
                                  }, linear, initial, true, shrinking_, cache_size_, box);
    alpha_.resize(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        const double upper_coef = solved.dual(i);
        const double lower = -solved.dual(i + n_samples);
        alpha_(i) = upper_coef - lower;
    }
    b_ = -solved.rho;
    X_train_ = kept;
    if (kernel_ == "linear") {
        w_ = kept.transpose() * alpha_;
    } else {
        w_.resize(0);
    }
    fitted_ = true;
    return *this;
}

VectorXd NuSVR::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("NuSVR must be fitted before predict");
    }
    validation::check_X(X);
    if (X.cols() != X_train_.cols()) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    if (kernel_ == "linear") {
        return (X * w_).array() + b_;
    }
    VectorXd predictions(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        double value = b_;
        for (int sample = 0; sample < X_train_.rows(); ++sample) {
            if (alpha_(sample) != 0.0) {
                value += alpha_(sample) * kernel_between(X.row(row), X_train_.row(sample));
            }
        }
        predictions(row) = value;
    }
    return predictions;
}

Params NuSVR::get_params() const {
    return {
        {"nu", std::to_string(nu_)},
        {"C", std::to_string(C_)},
        {"kernel", kernel_},
        {"gamma", std::to_string(gamma_)},
        {"max_iter", std::to_string(max_iter_)},
        {"tol", std::to_string(tol_)},
        {"lr", std::to_string(lr_)},
        {"random_state", std::to_string(random_state_)},
        {"shrinking", shrinking_ ? "true" : "false"},
        {"cache_size", std::to_string(cache_size_)}
    };
}

Estimator& NuSVR::set_params(const Params& params) {
    nu_ = utils::get_param_double(params, "nu", nu_);
    C_ = utils::get_param_double(params, "C", C_);
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    lr_ = utils::get_param_double(params, "lr", lr_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    shrinking_ = utils::get_param_bool(params, "shrinking", shrinking_);
    cache_size_ = utils::get_param_double(params, "cache_size", cache_size_);
    return *this;
}

// OneClassSVM implementation
OneClassSVM::OneClassSVM(double nu, double gamma, const std::string& kernel,
                         int max_iter, double lr, int random_state, double tol,
                         double degree, double coef0, bool shrinking, double cache_size)
    : nu_(nu), gamma_(gamma), max_iter_(max_iter), lr_(lr), random_state_(random_state), tol_(tol),
      degree_(degree), coef0_(coef0), shrinking_(shrinking), cache_size_(cache_size) {
    if (kernel == "linear") {
        kernel_ = Kernel::LINEAR;
    } else if (kernel == "rbf") {
        kernel_ = Kernel::RBF;
    } else if (kernel == "poly") {
        kernel_ = Kernel::POLY;
    } else if (kernel == "sigmoid") {
        kernel_ = Kernel::SIGMOID;
    } else {
        throw std::invalid_argument("kernel must be linear, poly, rbf, or sigmoid");
    }
}

double OneClassSVM::linear_kernel(const VectorXd& x1, const VectorXd& x2) const {
    return x1.dot(x2);
}

double OneClassSVM::rbf_kernel(const VectorXd& x1, const VectorXd& x2) const {
    double diff_norm = (x1 - x2).squaredNorm();
    return std::exp(-gamma_ * diff_norm);
}

double OneClassSVM::kernel_function(const VectorXd& x1, const VectorXd& x2) const {
    switch (kernel_) {
        case Kernel::LINEAR:
            return linear_kernel(x1, x2);
        case Kernel::POLY:
            return std::pow(gamma_ * x1.dot(x2) + coef0_, degree_);
        case Kernel::SIGMOID:
            return std::tanh(gamma_ * x1.dot(x2) + coef0_);
        case Kernel::RBF:
            return rbf_kernel(x1, x2);
    }
    return rbf_kernel(x1, x2);
}

Estimator& OneClassSVM::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& OneClassSVM::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    (void)y;
    validation::check_X(X);
    if (nu_ <= 0.0 || nu_ > 1.0) {
        throw std::invalid_argument("nu must be in (0, 1]");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
    if (!(cache_size_ > 0.0)) {
        throw std::invalid_argument("cache_size must be positive");
    }
    if (degree_ < 0.0) {
        throw std::invalid_argument("degree must be non-negative");
    }
    gamma_ = scaled_gamma(gamma_, X);
    const std::vector<double> row_weight = positive_sample_weight(sample_weight, static_cast<int>(X.rows()));
    std::vector<int> keep;
    for (int row = 0; row < static_cast<int>(row_weight.size()); ++row) {
        if (row_weight[static_cast<size_t>(row)] > 0.0) {
            keep.push_back(row);
        }
    }
    if (keep.empty()) {
        throw std::invalid_argument("sample_weight must contain a positive value");
    }
    const int n_samples = static_cast<int>(keep.size());
    MatrixXd kept(n_samples, X.cols());
    std::vector<double> box(static_cast<size_t>(n_samples));
    double remaining = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        kept.row(i) = X.row(keep[static_cast<size_t>(i)]);
        box[static_cast<size_t>(i)] = row_weight[static_cast<size_t>(keep[static_cast<size_t>(i)])];
        remaining += box[static_cast<size_t>(i)] * nu_;
    }
    std::vector<signed char> labels(static_cast<size_t>(n_samples), 1);
    std::vector<double> linear(static_cast<size_t>(n_samples), 0.0);
    std::vector<double> initial(static_cast<size_t>(n_samples), 0.0);
    for (int i = 0; i < n_samples && remaining > 0.0; ++i) {
        const double taken = std::min(box[static_cast<size_t>(i)], remaining);
        initial[static_cast<size_t>(i)] = taken;
        remaining -= taken;
    }
    SmoModel solved = solve_c_svc(kept, labels, 1.0, tol_, max_iter_,
                                  [this](const VectorXd& left, const VectorXd& right) {
                                      return kernel_function(left, right);
                                  }, linear, initial, false, shrinking_, cache_size_, box);
    support_vectors_ = kept;
    coefficients_ = solved.dual;
    rho_ = solved.rho;
    fitted_ = true;
    return *this;
}

VectorXi OneClassSVM::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneClassSVM must be fitted before prediction");
    }
    
    VectorXd scores = decision_function(X);
    VectorXi predictions(X.rows());
    
    for (int i = 0; i < X.rows(); ++i) {
        predictions(i) = scores(i) > 0.0 ? 1 : -1;
    }
    
    return predictions;
}

VectorXd OneClassSVM::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneClassSVM must be fitted before prediction");
    }
    
    if (X.cols() != support_vectors_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    VectorXd scores(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        double value = 0.0;
        for (int sample = 0; sample < support_vectors_.rows(); ++sample) {
            if (coefficients_(sample) != 0.0) {
                value += coefficients_(sample) * kernel_function(X.row(row), support_vectors_.row(sample));
            }
        }
        scores(row) = value - rho_;
    }
    return scores;
}

VectorXd OneClassSVM::score_samples(const MatrixXd& X) const {
    return decision_function(X).array() + rho_;
}

Params OneClassSVM::get_params() const {
    std::string kernel_str = "rbf";
    if (kernel_ == Kernel::LINEAR) {
        kernel_str = "linear";
    } else if (kernel_ == Kernel::POLY) {
        kernel_str = "poly";
    } else if (kernel_ == Kernel::SIGMOID) {
        kernel_str = "sigmoid";
    }
    return {
        {"nu", std::to_string(nu_)},
        {"gamma", std::to_string(gamma_)},
        {"kernel", kernel_str},
        {"degree", std::to_string(degree_)},
        {"coef0", std::to_string(coef0_)},
        {"max_iter", std::to_string(max_iter_)},
        {"lr", std::to_string(lr_)},
        {"random_state", std::to_string(random_state_)},
        {"shrinking", shrinking_ ? "true" : "false"},
        {"cache_size", std::to_string(cache_size_)}
    };
}

Estimator& OneClassSVM::set_params(const Params& params) {
    nu_ = utils::get_param_double(params, "nu", nu_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    lr_ = utils::get_param_double(params, "lr", lr_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    degree_ = utils::get_param_double(params, "degree", degree_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    shrinking_ = utils::get_param_bool(params, "shrinking", shrinking_);
    cache_size_ = utils::get_param_double(params, "cache_size", cache_size_);
    
    auto it = params.find("kernel");
    if (it != params.end()) {
        if (it->second == "linear") {
            kernel_ = Kernel::LINEAR;
        } else if (it->second == "rbf") {
            kernel_ = Kernel::RBF;
        } else if (it->second == "poly") {
            kernel_ = Kernel::POLY;
        } else if (it->second == "sigmoid") {
            kernel_ = Kernel::SIGMOID;
        } else {
            throw std::invalid_argument("kernel must be linear, poly, rbf, or sigmoid");
        }
    }
    
    return *this;
}

SmoModel solve_c_svc(const MatrixXd& samples, const std::vector<signed char>& labels, double penalty,
                     double tol, int max_iter, const std::function<double(const VectorXd&, const VectorXd&)>& kernel,
                     const std::vector<double>& linear, const std::vector<double>& initial_alpha, bool nu_mode,
                     bool shrinking, double cache_size_mb, const std::vector<double>& per_sample_upper) {
    const int n = static_cast<int>(samples.rows());
    constexpr double tau = 1e-12;
    const double infinity = std::numeric_limits<double>::infinity();
    if (!(cache_size_mb > 0.0)) {
        throw std::invalid_argument("cache_size must be positive");
    }
    const double cache_bytes = cache_size_mb * 1024.0 * 1024.0;
    const double full_bytes = static_cast<double>(n) * static_cast<double>(std::max(n, 1)) * static_cast<double>(sizeof(double));
    const bool materialize = cache_bytes >= full_bytes;
    MatrixXd gram;
    std::vector<int> row_index(static_cast<size_t>(n));
    std::iota(row_index.begin(), row_index.end(), 0);
    std::vector<std::vector<float>> cache_rows(static_cast<size_t>(n));
    std::vector<int> cache_order;
    const int cache_capacity = std::max(
        1, static_cast<int>(cache_bytes / (static_cast<double>(std::max(n, 1)) * static_cast<double>(sizeof(float)))));
    if (materialize) {
        gram = MatrixXd(n, n);
        for (int i = 0; i < n; ++i) {
            for (int j = i; j < n; ++j) {
                const double value = kernel(samples.row(i), samples.row(j));
                gram(i, j) = value;
                gram(j, i) = value;
            }
        }
    }
    auto invalidate_cache = [&]() {
        for (auto& row : cache_rows) {
            row.clear();
        }
        cache_order.clear();
    };
    auto ensure_cached_row = [&](int index) {
        if (!cache_rows[static_cast<size_t>(index)].empty()) {
            return;
        }
        if (static_cast<int>(cache_order.size()) >= cache_capacity) {
            const int victim = cache_order.front();
            cache_order.erase(cache_order.begin());
            cache_rows[static_cast<size_t>(victim)].clear();
        }
        std::vector<float> row(static_cast<size_t>(n));
        const int left = row_index[static_cast<size_t>(index)];
        for (int column = 0; column < n; ++column) {
            const int right = row_index[static_cast<size_t>(column)];
            row[static_cast<size_t>(column)] = static_cast<float>(kernel(samples.row(left), samples.row(right)));
        }
        cache_rows[static_cast<size_t>(index)] = std::move(row);
        cache_order.push_back(index);
    };
    auto kernel_at = [&](int left, int right) {
        if (materialize) {
            return gram(left, right);
        }
        ensure_cached_row(left);
        return static_cast<double>(cache_rows[static_cast<size_t>(left)][static_cast<size_t>(right)]);
    };

    std::vector<signed char> y = labels;
    std::vector<double> alpha = initial_alpha.empty() ? std::vector<double>(n, 0.0) : initial_alpha;
    std::vector<double> linear_term = linear;
    std::vector<double> gradient = linear_term;
    std::vector<double> gradient_bar(n, 0.0);
    std::vector<double> upper(n, penalty);
    std::vector<double> diagonal(n);
    std::vector<char> status(n, 0);
    std::vector<int> active(n);
    for (int i = 0; i < n; ++i) {
        diagonal[static_cast<size_t>(i)] = kernel_at(i, i);
        active[static_cast<size_t>(i)] = i;
        status[static_cast<size_t>(i)] = 0;
        if (per_sample_upper.size() == static_cast<size_t>(n)) {
            upper[static_cast<size_t>(i)] = per_sample_upper[static_cast<size_t>(i)];
        }
    }

    auto column = [&](int index, int length, std::vector<double>& out) {
        out.resize(static_cast<size_t>(length));
        const double sign_i = static_cast<double>(y[static_cast<size_t>(index)]);
        for (int j = 0; j < length; ++j) {
            out[static_cast<size_t>(j)] = static_cast<double>(static_cast<float>(
                sign_i * static_cast<double>(y[static_cast<size_t>(j)]) * kernel_at(index, j)));
        }
    };

    auto swap_at = [&](int left, int right) {
        if (left == right) {
            return;
        }
        if (materialize) {
            gram.row(left).swap(gram.row(right));
            gram.col(left).swap(gram.col(right));
        } else {
            std::swap(row_index[static_cast<size_t>(left)], row_index[static_cast<size_t>(right)]);
            invalidate_cache();
        }
        std::swap(y[static_cast<size_t>(left)], y[static_cast<size_t>(right)]);
        std::swap(gradient[static_cast<size_t>(left)], gradient[static_cast<size_t>(right)]);
        std::swap(status[static_cast<size_t>(left)], status[static_cast<size_t>(right)]);
        std::swap(alpha[static_cast<size_t>(left)], alpha[static_cast<size_t>(right)]);
        std::swap(active[static_cast<size_t>(left)], active[static_cast<size_t>(right)]);
        std::swap(gradient_bar[static_cast<size_t>(left)], gradient_bar[static_cast<size_t>(right)]);
        std::swap(linear_term[static_cast<size_t>(left)], linear_term[static_cast<size_t>(right)]);
        std::swap(upper[static_cast<size_t>(left)], upper[static_cast<size_t>(right)]);
        std::swap(diagonal[static_cast<size_t>(left)], diagonal[static_cast<size_t>(right)]);
    };

    auto refresh = [&](int index) {
        if (alpha[static_cast<size_t>(index)] >= upper[static_cast<size_t>(index)]) {
            status[static_cast<size_t>(index)] = 1;
        } else if (alpha[static_cast<size_t>(index)] <= 0.0) {
            status[static_cast<size_t>(index)] = 0;
        } else {
            status[static_cast<size_t>(index)] = 2;
        }
    };

    int active_size = n;
    bool unshrink = false;
    std::vector<double> qi;
    std::vector<double> qj;

    auto reconstruct = [&]() {
        if (active_size == n) {
            return;
        }
        int free_count = 0;
        for (int j = active_size; j < n; ++j) {
            gradient[static_cast<size_t>(j)] = gradient_bar[static_cast<size_t>(j)] + linear_term[static_cast<size_t>(j)];
        }
        for (int j = 0; j < active_size; ++j) {
            if (status[static_cast<size_t>(j)] == 2) {
                ++free_count;
            }
        }
        if (free_count * n > 2 * active_size * (n - active_size)) {
            for (int i = active_size; i < n; ++i) {
                column(i, active_size, qi);
                for (int j = 0; j < active_size; ++j) {
                    if (status[static_cast<size_t>(j)] == 2) {
                        gradient[static_cast<size_t>(i)] += alpha[static_cast<size_t>(j)] * qi[static_cast<size_t>(j)];
                    }
                }
            }
        } else {
            for (int i = 0; i < active_size; ++i) {
                if (status[static_cast<size_t>(i)] != 2) {
                    continue;
                }
                column(i, n, qi);
                for (int j = active_size; j < n; ++j) {
                    gradient[static_cast<size_t>(j)] += alpha[static_cast<size_t>(i)] * qi[static_cast<size_t>(j)];
                }
            }
        }
    };

    auto select_pair = [&](int& first, int& second) {
        double gmax = -infinity;
        double gmax2 = -infinity;
        int gmax_index = -1;
        int gmin_index = -1;
        double best_diff = infinity;
        for (int t = 0; t < active_size; ++t) {
            if (y[static_cast<size_t>(t)] == 1) {
                if (status[static_cast<size_t>(t)] != 1 && -gradient[static_cast<size_t>(t)] >= gmax) {
                    gmax = -gradient[static_cast<size_t>(t)];
                    gmax_index = t;
                }
            } else if (status[static_cast<size_t>(t)] != 0 && gradient[static_cast<size_t>(t)] >= gmax) {
                gmax = gradient[static_cast<size_t>(t)];
                gmax_index = t;
            }
        }
        if (gmax_index != -1) {
            column(gmax_index, active_size, qi);
        }
        for (int j = 0; j < active_size; ++j) {
            if (y[static_cast<size_t>(j)] == 1) {
                if (status[static_cast<size_t>(j)] == 0) {
                    continue;
                }
                if (gradient[static_cast<size_t>(j)] >= gmax2) {
                    gmax2 = gradient[static_cast<size_t>(j)];
                }
                const double gap = gmax + gradient[static_cast<size_t>(j)];
                if (gap > 0.0) {
                    double quad = diagonal[static_cast<size_t>(gmax_index)] + diagonal[static_cast<size_t>(j)]
                        - 2.0 * y[static_cast<size_t>(gmax_index)] * qi[static_cast<size_t>(j)];
                    if (quad <= 0.0) {
                        quad = tau;
                    }
                    const double objective = -(gap * gap) / quad;
                    if (objective <= best_diff) {
                        gmin_index = j;
                        best_diff = objective;
                    }
                }
            } else if (status[static_cast<size_t>(j)] != 1) {
                if (-gradient[static_cast<size_t>(j)] >= gmax2) {
                    gmax2 = -gradient[static_cast<size_t>(j)];
                }
                const double gap = gmax - gradient[static_cast<size_t>(j)];
                if (gap > 0.0) {
                    double quad = diagonal[static_cast<size_t>(gmax_index)] + diagonal[static_cast<size_t>(j)]
                        + 2.0 * y[static_cast<size_t>(gmax_index)] * qi[static_cast<size_t>(j)];
                    if (quad <= 0.0) {
                        quad = tau;
                    }
                    const double objective = -(gap * gap) / quad;
                    if (objective <= best_diff) {
                        gmin_index = j;
                        best_diff = objective;
                    }
                }
            }
        }
        if (gmax + gmax2 < tol || gmin_index == -1) {
            return 1;
        }
        first = gmax_index;
        second = gmin_index;
        return 0;
    };

    auto shrunk = [&](int index, double gmax1, double gmax2) {
        if (status[static_cast<size_t>(index)] == 1) {
            return y[static_cast<size_t>(index)] == 1 ? -gradient[static_cast<size_t>(index)] > gmax1
                                                     : -gradient[static_cast<size_t>(index)] > gmax2;
        }
        if (status[static_cast<size_t>(index)] == 0) {
            return y[static_cast<size_t>(index)] == 1 ? gradient[static_cast<size_t>(index)] > gmax2
                                                     : gradient[static_cast<size_t>(index)] > gmax1;
        }
        return false;
    };

    auto shrink = [&]() {
        double gmax1 = -infinity;
        double gmax2 = -infinity;
        for (int i = 0; i < active_size; ++i) {
            if (y[static_cast<size_t>(i)] == 1) {
                if (status[static_cast<size_t>(i)] != 1) {
                    gmax1 = std::max(gmax1, -gradient[static_cast<size_t>(i)]);
                }
                if (status[static_cast<size_t>(i)] != 0) {
                    gmax2 = std::max(gmax2, gradient[static_cast<size_t>(i)]);
                }
            } else {
                if (status[static_cast<size_t>(i)] != 1) {
                    gmax2 = std::max(gmax2, -gradient[static_cast<size_t>(i)]);
                }
                if (status[static_cast<size_t>(i)] != 0) {
                    gmax1 = std::max(gmax1, gradient[static_cast<size_t>(i)]);
                }
            }
        }
        if (!unshrink && gmax1 + gmax2 <= tol * 10.0) {
            unshrink = true;
            reconstruct();
            active_size = n;
        }
        for (int i = 0; i < active_size; ++i) {
            if (!shrunk(i, gmax1, gmax2)) {
                continue;
            }
            --active_size;
            while (active_size > i) {
                if (!shrunk(active_size, gmax1, gmax2)) {
                    swap_at(i, active_size);
                    break;
                }
                --active_size;
            }
        }
    };

    auto select_nu = [&](int& first, int& second) {
        double positive_max = -infinity;
        double positive_second = -infinity;
        int positive_index = -1;
        double negative_max = -infinity;
        double negative_second = -infinity;
        int negative_index = -1;
        int minimum_index = -1;
        double best_diff = infinity;
        for (int t = 0; t < active_size; ++t) {
            if (y[static_cast<size_t>(t)] == 1) {
                if (status[static_cast<size_t>(t)] != 1 && -gradient[static_cast<size_t>(t)] >= positive_max) {
                    positive_max = -gradient[static_cast<size_t>(t)];
                    positive_index = t;
                }
            } else if (status[static_cast<size_t>(t)] != 0 && gradient[static_cast<size_t>(t)] >= negative_max) {
                negative_max = gradient[static_cast<size_t>(t)];
                negative_index = t;
            }
        }
        std::vector<double> positive_column;
        std::vector<double> negative_column;
        if (positive_index != -1) {
            column(positive_index, active_size, positive_column);
        }
        if (negative_index != -1) {
            column(negative_index, active_size, negative_column);
        }
        for (int j = 0; j < active_size; ++j) {
            if (y[static_cast<size_t>(j)] == 1) {
                if (status[static_cast<size_t>(j)] == 0) {
                    continue;
                }
                const double gap = positive_max + gradient[static_cast<size_t>(j)];
                if (gradient[static_cast<size_t>(j)] >= positive_second) {
                    positive_second = gradient[static_cast<size_t>(j)];
                }
                if (gap > 0.0) {
                    double quad = diagonal[static_cast<size_t>(positive_index)] + diagonal[static_cast<size_t>(j)]
                        - 2.0 * positive_column[static_cast<size_t>(j)];
                    if (quad <= 0.0) {
                        quad = tau;
                    }
                    const double objective = -(gap * gap) / quad;
                    if (objective <= best_diff) {
                        minimum_index = j;
                        best_diff = objective;
                    }
                }
            } else if (status[static_cast<size_t>(j)] != 1) {
                const double gap = negative_max - gradient[static_cast<size_t>(j)];
                if (-gradient[static_cast<size_t>(j)] >= negative_second) {
                    negative_second = -gradient[static_cast<size_t>(j)];
                }
                if (gap > 0.0) {
                    double quad = diagonal[static_cast<size_t>(negative_index)] + diagonal[static_cast<size_t>(j)]
                        - 2.0 * negative_column[static_cast<size_t>(j)];
                    if (quad <= 0.0) {
                        quad = tau;
                    }
                    const double objective = -(gap * gap) / quad;
                    if (objective <= best_diff) {
                        minimum_index = j;
                        best_diff = objective;
                    }
                }
            }
        }
        if (std::max(positive_max + positive_second, negative_max + negative_second) < tol || minimum_index == -1) {
            return 1;
        }
        first = y[static_cast<size_t>(minimum_index)] == 1 ? positive_index : negative_index;
        second = minimum_index;
        return 0;
    };

    auto shrink_nu = [&]() {
        double positive_up = -infinity;
        double positive_low = -infinity;
        double negative_up = -infinity;
        double negative_low = -infinity;
        for (int i = 0; i < active_size; ++i) {
            if (status[static_cast<size_t>(i)] != 1) {
                if (y[static_cast<size_t>(i)] == 1) {
                    positive_up = std::max(positive_up, -gradient[static_cast<size_t>(i)]);
                } else {
                    negative_low = std::max(negative_low, -gradient[static_cast<size_t>(i)]);
                }
            }
            if (status[static_cast<size_t>(i)] != 0) {
                if (y[static_cast<size_t>(i)] == 1) {
                    positive_low = std::max(positive_low, gradient[static_cast<size_t>(i)]);
                } else {
                    negative_up = std::max(negative_up, gradient[static_cast<size_t>(i)]);
                }
            }
        }
        if (!unshrink && std::max(positive_up + positive_low, negative_up + negative_low) <= tol * 10.0) {
            unshrink = true;
            reconstruct();
            active_size = n;
        }
        auto inactive = [&](int index) {
            if (status[static_cast<size_t>(index)] == 1) {
                return y[static_cast<size_t>(index)] == 1 ? -gradient[static_cast<size_t>(index)] > positive_up
                                                         : -gradient[static_cast<size_t>(index)] > negative_low;
            }
            if (status[static_cast<size_t>(index)] == 0) {
                return y[static_cast<size_t>(index)] == 1 ? gradient[static_cast<size_t>(index)] > positive_low
                                                         : gradient[static_cast<size_t>(index)] > negative_up;
            }
            return false;
        };
        for (int i = 0; i < active_size; ++i) {
            if (!inactive(i)) {
                continue;
            }
            --active_size;
            while (active_size > i) {
                if (!inactive(active_size)) {
                    swap_at(i, active_size);
                    break;
                }
                --active_size;
            }
        }
    };

    for (int i = 0; i < n; ++i) {
        refresh(i);
        if (status[static_cast<size_t>(i)] == 0) {
            continue;
        }
        column(i, n, qi);
        for (int j = 0; j < n; ++j) {
            gradient[static_cast<size_t>(j)] += alpha[static_cast<size_t>(i)] * qi[static_cast<size_t>(j)];
        }
        if (status[static_cast<size_t>(i)] == 1) {
            for (int j = 0; j < n; ++j) {
                gradient_bar[static_cast<size_t>(j)] += upper[static_cast<size_t>(i)] * qi[static_cast<size_t>(j)];
            }
        }
    }

    int counter = std::min(n, 1000) + 1;
    for (int iter = 0; max_iter < 0 || iter < max_iter; ++iter) {
        if (--counter == 0) {
            counter = std::min(n, 1000);
            if (shrinking) {
                if (nu_mode) {
                    shrink_nu();
                } else {
                    shrink();
                }
            }
        }
        int first = 0;
        int second = 0;
        const int selected = nu_mode ? select_nu(first, second) : select_pair(first, second);
        if (selected != 0) {
            reconstruct();
            active_size = n;
            if ((nu_mode ? select_nu(first, second) : select_pair(first, second)) != 0) {
                break;
            }
            counter = 1;
        }
        column(first, active_size, qi);
        column(second, active_size, qj);
        const double bound_i = upper[static_cast<size_t>(first)];
        const double bound_j = upper[static_cast<size_t>(second)];
        const double old_i = alpha[static_cast<size_t>(first)];
        const double old_j = alpha[static_cast<size_t>(second)];
        if (y[static_cast<size_t>(first)] != y[static_cast<size_t>(second)]) {
            double quad = diagonal[static_cast<size_t>(first)] + diagonal[static_cast<size_t>(second)] + 2.0 * qi[static_cast<size_t>(second)];
            if (quad <= 0.0) {
                quad = tau;
            }
            const double delta = (-gradient[static_cast<size_t>(first)] - gradient[static_cast<size_t>(second)]) / quad;
            const double diff = old_i - old_j;
            alpha[static_cast<size_t>(first)] += delta;
            alpha[static_cast<size_t>(second)] += delta;
            if (diff > 0.0) {
                if (alpha[static_cast<size_t>(second)] < 0.0) {
                    alpha[static_cast<size_t>(second)] = 0.0;
                    alpha[static_cast<size_t>(first)] = diff;
                }
            } else if (alpha[static_cast<size_t>(first)] < 0.0) {
                alpha[static_cast<size_t>(first)] = 0.0;
                alpha[static_cast<size_t>(second)] = -diff;
            }
            if (diff > bound_i - bound_j) {
                if (alpha[static_cast<size_t>(first)] > bound_i) {
                    alpha[static_cast<size_t>(first)] = bound_i;
                    alpha[static_cast<size_t>(second)] = bound_i - diff;
                }
            } else if (alpha[static_cast<size_t>(second)] > bound_j) {
                alpha[static_cast<size_t>(second)] = bound_j;
                alpha[static_cast<size_t>(first)] = bound_j + diff;
            }
        } else {
            double quad = diagonal[static_cast<size_t>(first)] + diagonal[static_cast<size_t>(second)] - 2.0 * qi[static_cast<size_t>(second)];
            if (quad <= 0.0) {
                quad = tau;
            }
            const double delta = (gradient[static_cast<size_t>(first)] - gradient[static_cast<size_t>(second)]) / quad;
            const double sum = old_i + old_j;
            alpha[static_cast<size_t>(first)] -= delta;
            alpha[static_cast<size_t>(second)] += delta;
            if (sum > bound_i) {
                if (alpha[static_cast<size_t>(first)] > bound_i) {
                    alpha[static_cast<size_t>(first)] = bound_i;
                    alpha[static_cast<size_t>(second)] = sum - bound_i;
                }
            } else if (alpha[static_cast<size_t>(second)] < 0.0) {
                alpha[static_cast<size_t>(second)] = 0.0;
                alpha[static_cast<size_t>(first)] = sum;
            }
            if (sum > bound_j) {
                if (alpha[static_cast<size_t>(second)] > bound_j) {
                    alpha[static_cast<size_t>(second)] = bound_j;
                    alpha[static_cast<size_t>(first)] = sum - bound_j;
                }
            } else if (alpha[static_cast<size_t>(first)] < 0.0) {
                alpha[static_cast<size_t>(first)] = 0.0;
                alpha[static_cast<size_t>(second)] = sum;
            }
        }

        const double delta_i = alpha[static_cast<size_t>(first)] - old_i;
        const double delta_j = alpha[static_cast<size_t>(second)] - old_j;
        for (int k = 0; k < active_size; ++k) {
            gradient[static_cast<size_t>(k)] += qi[static_cast<size_t>(k)] * delta_i + qj[static_cast<size_t>(k)] * delta_j;
        }
        const bool was_upper_i = status[static_cast<size_t>(first)] == 1;
        const bool was_upper_j = status[static_cast<size_t>(second)] == 1;
        refresh(first);
        refresh(second);
        if (was_upper_i != (status[static_cast<size_t>(first)] == 1)) {
            column(first, n, qi);
            const double signed_bound = was_upper_i ? -bound_i : bound_i;
            for (int k = 0; k < n; ++k) {
                gradient_bar[static_cast<size_t>(k)] += signed_bound * qi[static_cast<size_t>(k)];
            }
        }
        if (was_upper_j != (status[static_cast<size_t>(second)] == 1)) {
            column(second, n, qj);
            const double signed_bound = was_upper_j ? -bound_j : bound_j;
            for (int k = 0; k < n; ++k) {
                gradient_bar[static_cast<size_t>(k)] += signed_bound * qj[static_cast<size_t>(k)];
            }
        }
    }

    VectorXd dual = VectorXd::Zero(n);
    for (int i = 0; i < n; ++i) {
        dual(active[static_cast<size_t>(i)]) = alpha[static_cast<size_t>(i)];
    }
    for (int i = 0; i < n; ++i) {
        dual(i) *= static_cast<double>(labels[static_cast<size_t>(i)]);
    }

    double upper_bound = infinity;
    double lower_bound = -infinity;
    double free_sum = 0.0;
    int free_count = 0;
    for (int i = 0; i < active_size; ++i) {
        const double y_gradient = static_cast<double>(y[static_cast<size_t>(i)]) * gradient[static_cast<size_t>(i)];
        if (status[static_cast<size_t>(i)] == 1) {
            if (y[static_cast<size_t>(i)] == -1) {
                upper_bound = std::min(upper_bound, y_gradient);
            } else {
                lower_bound = std::max(lower_bound, y_gradient);
            }
        } else if (status[static_cast<size_t>(i)] == 0) {
            if (y[static_cast<size_t>(i)] == 1) {
                upper_bound = std::min(upper_bound, y_gradient);
            } else {
                lower_bound = std::max(lower_bound, y_gradient);
            }
        } else {
            ++free_count;
            free_sum += y_gradient;
        }
    }
    SmoModel model;
    model.dual = dual;
    if (nu_mode) {
        double positive_lower = -infinity;
        double negative_lower = -infinity;
        double positive_upper = infinity;
        double negative_upper = infinity;
        double positive_sum = 0.0;
        double negative_sum = 0.0;
        int positive_free = 0;
        int negative_free = 0;
        for (int i = 0; i < active_size; ++i) {
            const double value = gradient[static_cast<size_t>(i)];
            if (y[static_cast<size_t>(i)] == 1) {
                if (status[static_cast<size_t>(i)] == 1) {
                    positive_lower = std::max(positive_lower, value);
                } else if (status[static_cast<size_t>(i)] == 0) {
                    positive_upper = std::min(positive_upper, value);
                } else {
                    ++positive_free;
                    positive_sum += value;
                }
            } else if (status[static_cast<size_t>(i)] == 1) {
                negative_lower = std::max(negative_lower, value);
            } else if (status[static_cast<size_t>(i)] == 0) {
                negative_upper = std::min(negative_upper, value);
            } else {
                ++negative_free;
                negative_sum += value;
            }
        }
        const double positive_rho = positive_free > 0 ? positive_sum / static_cast<double>(positive_free)
                                                      : (positive_upper + positive_lower) / 2.0;
        const double negative_rho = negative_free > 0 ? negative_sum / static_cast<double>(negative_free)
                                                      : (negative_upper + negative_lower) / 2.0;
        model.nu_sum = (positive_rho + negative_rho) / 2.0;
        model.rho = (positive_rho - negative_rho) / 2.0;
    } else {
        model.rho = free_count > 0 ? free_sum / static_cast<double>(free_count) : (upper_bound + lower_bound) / 2.0;
    }
    return model;
}

// SVC implementation

namespace {

class NumpySeedStream {
public:
    explicit NumpySeedStream(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    uint32_t randint(uint32_t high) {
        if (high <= 1) {
            return 0;
        }
        const uint32_t maximum = high - 1;
        uint32_t mask = maximum;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        uint32_t draw = 0;
        do {
            draw = next() & mask;
        } while (draw > maximum);
        return draw;
    }

private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;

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
        if (position_ == 624) {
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

uint32_t probability_seed(int random_state) {
    const uint32_t seed = random_state >= 0 ? static_cast<uint32_t>(random_state) : 0u;
    return NumpySeedStream(seed).randint(2147483647u);
}

uint32_t bounded_rand_int(std::mt19937& rng, uint32_t range) {
    uint32_t draw = rng();
    uint64_t product = static_cast<uint64_t>(draw) * static_cast<uint64_t>(range);
    uint32_t low = static_cast<uint32_t>(product);
    if (low < range) {
        uint32_t threshold = 0u - range;
        if (threshold >= range) {
            threshold -= range;
            if (threshold >= range) {
                threshold %= range;
            }
        }
        while (low < threshold) {
            draw = rng();
            product = static_cast<uint64_t>(draw) * static_cast<uint64_t>(range);
            low = static_cast<uint32_t>(product);
        }
    }
    return static_cast<uint32_t>(product >> 32);
}

double sigmoid_predict(double decision, double slope, double offset) {
    const double score = decision * slope + offset;
    if (score >= 0.0) {
        const double tail = std::exp(-score);
        return tail / (1.0 + tail);
    }
    return 1.0 / (1.0 + std::exp(score));
}

void sigmoid_train(const std::vector<double>& decisions, const std::vector<double>& labels, double& slope,
                   double& offset) {
    const int count = static_cast<int>(decisions.size());
    double prior_positive = 0.0;
    double prior_negative = 0.0;
    for (double label : labels) {
        if (label > 0.0) {
            prior_positive += 1.0;
        } else {
            prior_negative += 1.0;
        }
    }
    const double high_target = (prior_positive + 1.0) / (prior_positive + 2.0);
    const double low_target = 1.0 / (prior_negative + 2.0);
    std::vector<double> target(static_cast<size_t>(count));
    slope = 0.0;
    offset = std::log((prior_negative + 1.0) / (prior_positive + 1.0));
    double value = 0.0;
    for (int index = 0; index < count; ++index) {
        target[static_cast<size_t>(index)] = labels[static_cast<size_t>(index)] > 0.0 ? high_target : low_target;
        const double score = decisions[static_cast<size_t>(index)] * slope + offset;
        if (score >= 0.0) {
            value += target[static_cast<size_t>(index)] * score + std::log(1.0 + std::exp(-score));
        } else {
            value += (target[static_cast<size_t>(index)] - 1.0) * score + std::log(1.0 + std::exp(score));
        }
    }
    constexpr int max_iter = 100;
    constexpr double min_step = 1e-10;
    constexpr double sigma = 1e-12;
    constexpr double epsilon = 1e-5;
    for (int iter = 0; iter < max_iter; ++iter) {
        double h11 = sigma;
        double h22 = sigma;
        double h21 = 0.0;
        double g1 = 0.0;
        double g2 = 0.0;
        for (int index = 0; index < count; ++index) {
            const double decision = decisions[static_cast<size_t>(index)];
            const double score = decision * slope + offset;
            double positive = 0.0;
            double negative = 0.0;
            if (score >= 0.0) {
                const double tail = std::exp(-score);
                positive = tail / (1.0 + tail);
                negative = 1.0 / (1.0 + tail);
            } else {
                const double tail = std::exp(score);
                positive = 1.0 / (1.0 + tail);
                negative = tail / (1.0 + tail);
            }
            const double weight = positive * negative;
            h11 += decision * decision * weight;
            h22 += weight;
            h21 += decision * weight;
            const double residual = target[static_cast<size_t>(index)] - positive;
            g1 += decision * residual;
            g2 += residual;
        }
        if (std::abs(g1) < epsilon && std::abs(g2) < epsilon) {
            break;
        }
        const double determinant = h11 * h22 - h21 * h21;
        const double step_slope = -(h22 * g1 - h21 * g2) / determinant;
        const double step_offset = -(-h21 * g1 + h11 * g2) / determinant;
        const double directional = g1 * step_slope + g2 * step_offset;
        double step = 1.0;
        while (step >= min_step) {
            const double next_slope = slope + step * step_slope;
            const double next_offset = offset + step * step_offset;
            double next_value = 0.0;
            for (int index = 0; index < count; ++index) {
                const double score = decisions[static_cast<size_t>(index)] * next_slope + next_offset;
                if (score >= 0.0) {
                    next_value += target[static_cast<size_t>(index)] * score + std::log(1.0 + std::exp(-score));
                } else {
                    next_value += (target[static_cast<size_t>(index)] - 1.0) * score + std::log(1.0 + std::exp(score));
                }
            }
            if (next_value < value + 0.0001 * step * directional) {
                slope = next_slope;
                offset = next_offset;
                value = next_value;
                break;
            }
            step /= 2.0;
        }
        if (step < min_step) {
            break;
        }
    }
}

void multiclass_probability(const std::vector<std::vector<double>>& pairwise, std::vector<double>& probability) {
    const int classes = static_cast<int>(pairwise.size());
    const int max_iter = std::max(100, classes);
    const double epsilon = 0.005 / static_cast<double>(classes);
    std::vector<std::vector<double>> quadratic(static_cast<size_t>(classes), std::vector<double>(static_cast<size_t>(classes), 0.0));
    probability.assign(static_cast<size_t>(classes), 1.0 / static_cast<double>(classes));
    for (int row = 0; row < classes; ++row) {
        for (int column = 0; column < row; ++column) {
            quadratic[static_cast<size_t>(row)][static_cast<size_t>(row)] +=
                pairwise[static_cast<size_t>(column)][static_cast<size_t>(row)] *
                pairwise[static_cast<size_t>(column)][static_cast<size_t>(row)];
            quadratic[static_cast<size_t>(row)][static_cast<size_t>(column)] =
                quadratic[static_cast<size_t>(column)][static_cast<size_t>(row)];
        }
        for (int column = row + 1; column < classes; ++column) {
            quadratic[static_cast<size_t>(row)][static_cast<size_t>(row)] +=
                pairwise[static_cast<size_t>(column)][static_cast<size_t>(row)] *
                pairwise[static_cast<size_t>(column)][static_cast<size_t>(row)];
            quadratic[static_cast<size_t>(row)][static_cast<size_t>(column)] =
                -pairwise[static_cast<size_t>(column)][static_cast<size_t>(row)] *
                pairwise[static_cast<size_t>(row)][static_cast<size_t>(column)];
        }
    }
    std::vector<double> gradient(static_cast<size_t>(classes), 0.0);
    for (int iter = 0; iter < max_iter; ++iter) {
        double product = 0.0;
        for (int row = 0; row < classes; ++row) {
            gradient[static_cast<size_t>(row)] = 0.0;
            for (int column = 0; column < classes; ++column) {
                gradient[static_cast<size_t>(row)] +=
                    quadratic[static_cast<size_t>(row)][static_cast<size_t>(column)] * probability[static_cast<size_t>(column)];
            }
            product += probability[static_cast<size_t>(row)] * gradient[static_cast<size_t>(row)];
        }
        double max_error = 0.0;
        for (int row = 0; row < classes; ++row) {
            max_error = std::max(max_error, std::abs(gradient[static_cast<size_t>(row)] - product));
        }
        if (max_error < epsilon) {
            break;
        }
        for (int row = 0; row < classes; ++row) {
            const double diff = (-gradient[static_cast<size_t>(row)] + product) / quadratic[static_cast<size_t>(row)][static_cast<size_t>(row)];
            probability[static_cast<size_t>(row)] += diff;
            product = (product + diff * (diff * quadratic[static_cast<size_t>(row)][static_cast<size_t>(row)] +
                                         2.0 * gradient[static_cast<size_t>(row)])) /
                      (1.0 + diff) / (1.0 + diff);
            for (int column = 0; column < classes; ++column) {
                gradient[static_cast<size_t>(column)] =
                    (gradient[static_cast<size_t>(column)] + diff * quadratic[static_cast<size_t>(row)][static_cast<size_t>(column)]) /
                    (1.0 + diff);
                probability[static_cast<size_t>(column)] /= 1.0 + diff;
            }
        }
    }
}

}  // namespace

SVC::SVC(const std::string& kernel, double C, int max_iter, double lr, int random_state,
         double gamma, double degree, double coef0, double tol, bool probability,
         bool shrinking, double cache_size, const std::string& class_weight,
         const std::vector<int>& class_weight_labels, const std::vector<double>& class_weight_values,
         const std::string& decision_function_shape, bool break_ties)
    : kernel_(kernel),
      C_(C),
      gamma_(gamma),
      degree_(degree),
      coef0_(coef0),
      max_iter_(max_iter),
      lr_(lr),
      random_state_(random_state),
      tol_(tol),
      probability_(probability),
      shrinking_(shrinking),
      cache_size_(cache_size),
      class_weight_(class_weight),
      class_weight_labels_(class_weight_labels),
      class_weight_values_(class_weight_values),
      decision_function_shape_(decision_function_shape),
      break_ties_(break_ties) {}

double SVC::kernel_between(const VectorXd& left, const VectorXd& right) const {
    return kernel_value(left, right, kernel_, gamma_, degree_, coef0_);
}

Estimator& SVC::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& SVC::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (C_ <= 0.0) {
        throw std::invalid_argument("C must be positive");
    }
    if (lr_ <= 0.0) {
        throw std::invalid_argument("learning rate must be positive");
    }
    if (tol_ <= 0.0) {
        throw std::invalid_argument("tol must be positive");
    }
    if (!(cache_size_ > 0.0)) {
        throw std::invalid_argument("cache_size must be positive");
    }
    if (decision_function_shape_ != "ovr" && decision_function_shape_ != "ovo") {
        throw std::invalid_argument("decision_function_shape must be 'ovr' or 'ovo'");
    }
    X_train_ = X;
    classes_ = unique_classes_from_y(y);
    if (classes_.size() < 2) {
        throw std::invalid_argument("SVC requires at least two classes");
    }
    gamma_ = scaled_gamma(gamma_, X);

    const int n_samples = static_cast<int>(X.rows());
    const int n_classes = static_cast<int>(classes_.size());
    const int n_pairs = n_classes * (n_classes - 1) / 2;
    pair_coef_ = MatrixXd::Zero(n_pairs, n_samples);
    pair_rho_ = VectorXd::Zero(n_pairs);
    const std::vector<double> row_weight = positive_sample_weight(sample_weight, n_samples);
    const std::vector<double> multipliers =
        class_multipliers(classes_, y, row_weight, class_weight_, class_weight_labels_, class_weight_values_);
    class_weight_fitted_ = VectorXd::Ones(n_classes);
    for (int cls = 0; cls < n_classes; ++cls) {
        class_weight_fitted_(cls) = multipliers[static_cast<size_t>(cls)];
    }
    std::vector<std::vector<int>> members(static_cast<size_t>(n_classes));
    for (int i = 0; i < n_samples; ++i) {
        if (!(row_weight[static_cast<size_t>(i)] > 0.0)) {
            continue;
        }
        const int label = static_cast<int>(std::lround(y(i)));
        for (int cls = 0; cls < n_classes; ++cls) {
            if (classes_(cls) == label) {
                members[static_cast<size_t>(cls)].push_back(i);
                break;
            }
        }
    }

    std::mt19937 fold_rng;
    const uint32_t platt_seed = probability_ ? probability_seed(random_state_) : 0u;
    prob_a_.clear();
    prob_b_.clear();
    int pair = 0;
    for (int first = 0; first < n_classes; ++first) {
        for (int second = first + 1; second < n_classes; ++second) {
            const auto& positive = members[static_cast<size_t>(first)];
            const auto& negative = members[static_cast<size_t>(second)];
            MatrixXd subset(static_cast<int>(positive.size() + negative.size()), X.cols());
            std::vector<signed char> signed_y(positive.size() + negative.size());
            std::vector<int> origin(signed_y.size());
            std::vector<double> box(signed_y.size(), C_);
            int row = 0;
            for (int index : positive) {
                subset.row(row) = X.row(index);
                signed_y[static_cast<size_t>(row)] = 1;
                origin[static_cast<size_t>(row)] = index;
                box[static_cast<size_t>(row)] = row_weight[static_cast<size_t>(index)] * multipliers[static_cast<size_t>(first)] * C_;
                ++row;
            }
            for (int index : negative) {
                subset.row(row) = X.row(index);
                signed_y[static_cast<size_t>(row)] = -1;
                origin[static_cast<size_t>(row)] = index;
                box[static_cast<size_t>(row)] = row_weight[static_cast<size_t>(index)] * multipliers[static_cast<size_t>(second)] * C_;
                ++row;
            }
            if (probability_) {
                fold_rng.seed(platt_seed);
                const int subset_count = static_cast<int>(signed_y.size());
                std::vector<int> permutation(static_cast<size_t>(subset_count));
                std::iota(permutation.begin(), permutation.end(), 0);
                for (int index = 0; index < subset_count; ++index) {
                    const int swap_with = index + static_cast<int>(bounded_rand_int(
                                                      fold_rng, static_cast<uint32_t>(subset_count - index)));
                    std::swap(permutation[static_cast<size_t>(index)], permutation[static_cast<size_t>(swap_with)]);
                }
                std::vector<double> decisions(static_cast<size_t>(subset_count), 0.0);
                std::vector<double> platt_labels(static_cast<size_t>(subset_count));
                for (int index = 0; index < subset_count; ++index) {
                    platt_labels[static_cast<size_t>(index)] = static_cast<double>(signed_y[static_cast<size_t>(index)]);
                }
                for (int fold = 0; fold < 5; ++fold) {
                    const int begin = fold * subset_count / 5;
                    const int end = (fold + 1) * subset_count / 5;
                    const int train_count = subset_count - (end - begin);
                    MatrixXd train(train_count, subset.cols());
                    std::vector<signed char> train_labels(static_cast<size_t>(train_count));
                    int cursor = 0;
                    int positive = 0;
                    int negative = 0;
                    auto take = [&](int index) {
                        train.row(cursor) = subset.row(permutation[static_cast<size_t>(index)]);
                        train_labels[static_cast<size_t>(cursor)] = signed_y[static_cast<size_t>(permutation[static_cast<size_t>(index)])];
                        if (train_labels[static_cast<size_t>(cursor)] > 0) {
                            ++positive;
                        } else {
                            ++negative;
                        }
                        ++cursor;
                    };
                    for (int index = 0; index < begin; ++index) {
                        take(index);
                    }
                    for (int index = end; index < subset_count; ++index) {
                        take(index);
                    }
                    if (positive == 0 && negative == 0) {
                        for (int index = begin; index < end; ++index) {
                            decisions[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = 0.0;
                        }
                    } else if (negative == 0) {
                        for (int index = begin; index < end; ++index) {
                            decisions[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = 1.0;
                        }
                    } else if (positive == 0) {
                        for (int index = begin; index < end; ++index) {
                            decisions[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = -1.0;
                        }
                    } else {
                        std::vector<int> grouped;
                        grouped.reserve(static_cast<size_t>(train_count));
                        for (int sample = 0; sample < train_count; ++sample) {
                            if (train_labels[static_cast<size_t>(sample)] < 0) {
                                grouped.push_back(sample);
                            }
                        }
                        for (int sample = 0; sample < train_count; ++sample) {
                            if (train_labels[static_cast<size_t>(sample)] > 0) {
                                grouped.push_back(sample);
                            }
                        }
                        std::vector<double> train_box(static_cast<size_t>(train_count));
                        int box_cursor = 0;
                        auto take_box = [&](int index) {
                            train_box[static_cast<size_t>(box_cursor)] =
                                box[static_cast<size_t>(permutation[static_cast<size_t>(index)])];
                            ++box_cursor;
                        };
                        for (int index = 0; index < begin; ++index) {
                            take_box(index);
                        }
                        for (int index = end; index < subset_count; ++index) {
                            take_box(index);
                        }
                        MatrixXd ordered(train_count, subset.cols());
                        std::vector<signed char> ordered_labels(static_cast<size_t>(train_count));
                        std::vector<double> ordered_box(static_cast<size_t>(train_count));
                        for (int sample = 0; sample < train_count; ++sample) {
                            ordered.row(sample) = train.row(grouped[static_cast<size_t>(sample)]);
                            ordered_labels[static_cast<size_t>(sample)] =
                                train_labels[static_cast<size_t>(grouped[static_cast<size_t>(sample)])] < 0 ? 1 : -1;
                            ordered_box[static_cast<size_t>(sample)] = train_box[static_cast<size_t>(grouped[static_cast<size_t>(sample)])];
                        }
                        std::vector<double> fold_linear(static_cast<size_t>(train_count), -1.0);
                        const SmoModel fold_model = solve_c_svc(
                            ordered, ordered_labels, C_, tol_, max_iter_,
                            [this](const VectorXd& left, const VectorXd& right) { return kernel_between(left, right); },
                            fold_linear, {}, false, shrinking_, cache_size_, ordered_box);
                        for (int index = begin; index < end; ++index) {
                            const VectorXd query = subset.row(permutation[static_cast<size_t>(index)]);
                            double value = 0.0;
                            for (int sample = 0; sample < train_count; ++sample) {
                                value += fold_model.dual(sample) *
                                         kernel_between(query, ordered.row(sample));
                            }
                            decisions[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = -(value - fold_model.rho);
                        }
                    }
                }
                double slope = 0.0;
                double offset = 0.0;
                sigmoid_train(decisions, platt_labels, slope, offset);
                prob_a_.push_back(slope);
                prob_b_.push_back(offset);
            }
            std::vector<double> linear(signed_y.size(), -1.0);
            SmoModel solved = solve_c_svc(subset, signed_y, C_, tol_, max_iter_,
                                          [this](const VectorXd& left, const VectorXd& right) {
                                              return kernel_between(left, right);
                                          }, linear, {}, false, shrinking_, cache_size_, box);
            for (int i = 0; i < solved.dual.size(); ++i) {
                pair_coef_(pair, origin[static_cast<size_t>(i)]) = solved.dual(i);
            }
            pair_rho_(pair) = solved.rho;
            ++pair;
        }
    }
    fitted_ = true;
    return *this;
}

VectorXd SVC::pair_scores(const MatrixXd& X, int pair) const {
    if (!fitted_) {
        throw std::runtime_error("SVC must be fitted before predict");
    }
    if (X.cols() != X_train_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    VectorXd scores(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        double value = 0.0;
        for (int sample = 0; sample < X_train_.rows(); ++sample) {
            const double weight = pair_coef_(pair, sample);
            if (weight != 0.0) {
                value += weight * kernel_between(X.row(row), X_train_.row(sample));
            }
        }
        scores(row) = value - pair_rho_(pair);
    }
    return scores;
}

MatrixXd SVC::predict_proba(const MatrixXd& X) const {
    const int n_classes = static_cast<int>(classes_.size());
    MatrixXd votes = MatrixXd::Zero(X.rows(), n_classes);
    if (!probability_) {
        int pair = 0;
        for (int first = 0; first < n_classes; ++first) {
            for (int second = first + 1; second < n_classes; ++second) {
                VectorXd scores = pair_scores(X, pair);
                for (int row = 0; row < scores.size(); ++row) {
                    if (scores(row) > 0.0) {
                        votes(row, first) += 1.0;
                    } else {
                        votes(row, second) += 1.0;
                    }
                }
                ++pair;
            }
        }
        for (int row = 0; row < votes.rows(); ++row) {
            const double total = votes.row(row).sum();
            if (total > 0.0) {
                votes.row(row) /= total;
            }
        }
        return votes;
    }
    constexpr double min_probability = 1e-7;
    for (int row = 0; row < X.rows(); ++row) {
        std::vector<std::vector<double>> pairwise(static_cast<size_t>(n_classes),
                                                  std::vector<double>(static_cast<size_t>(n_classes), 0.0));
        int pair = 0;
        for (int first = 0; first < n_classes; ++first) {
            for (int second = first + 1; second < n_classes; ++second) {
                const double probability = std::min(
                    1.0 - min_probability,
                    std::max(min_probability, sigmoid_predict(pair_scores(X, pair)(row), prob_a_[static_cast<size_t>(pair)],
                                                              prob_b_[static_cast<size_t>(pair)])));
                pairwise[static_cast<size_t>(first)][static_cast<size_t>(second)] = probability;
                pairwise[static_cast<size_t>(second)][static_cast<size_t>(first)] = 1.0 - probability;
                ++pair;
            }
        }
        std::vector<double> probability;
        multiclass_probability(pairwise, probability);
        for (int cls = 0; cls < n_classes; ++cls) {
            votes(row, cls) = probability[static_cast<size_t>(cls)];
        }
    }
    return votes;
}

MatrixXd SVC::ovo_scores(const MatrixXd& X) const {
    const int n_classes = static_cast<int>(classes_.size());
    const int n_pairs = n_classes * (n_classes - 1) / 2;
    MatrixXd scores(X.rows(), std::max(n_pairs, 1));
    for (int pair = 0; pair < n_pairs; ++pair) {
        scores.col(pair) = pair_scores(X, pair);
    }
    return scores;
}

MatrixXd SVC::decision_matrix(const MatrixXd& X) const {
    MatrixXd ovo = ovo_scores(X);
    if (classes_.size() <= 2) {
        MatrixXd binary(X.rows(), 1);
        binary.col(0) = -ovo.col(0);
        return binary;
    }
    if (decision_function_shape_ == "ovo") {
        return ovo;
    }
    return ovr_from_ovo(ovo, static_cast<int>(classes_.size()));
}

MatrixXd SVC::predict_log_proba(const MatrixXd& X) const {
    return predict_proba(X).array().log().matrix();
}

VectorXi SVC::predict_classes(const MatrixXd& X) const {
    if (break_ties_ && decision_function_shape_ == "ovo") {
        throw std::invalid_argument("break_ties must be False when decision_function_shape is 'ovo'");
    }
    const int n_classes = static_cast<int>(classes_.size());
    if (break_ties_ && decision_function_shape_ == "ovr" && n_classes > 2) {
        const MatrixXd decisions = decision_matrix(X);
        VectorXi predicted(decisions.rows());
        for (int row = 0; row < decisions.rows(); ++row) {
            Eigen::Index best = 0;
            decisions.row(row).maxCoeff(&best);
            predicted(row) = classes_(static_cast<int>(best));
        }
        return predicted;
    }
    MatrixXd votes = MatrixXd::Zero(X.rows(), n_classes);
    int pair = 0;
    for (int first = 0; first < n_classes; ++first) {
        for (int second = first + 1; second < n_classes; ++second) {
            VectorXd scores = pair_scores(X, pair);
            for (int row = 0; row < scores.size(); ++row) {
                if (scores(row) > 0.0) {
                    votes(row, first) += 1.0;
                } else {
                    votes(row, second) += 1.0;
                }
            }
            ++pair;
        }
    }
    VectorXi predicted(votes.rows());
    for (int row = 0; row < votes.rows(); ++row) {
        Eigen::Index best = 0;
        votes.row(row).maxCoeff(&best);
        predicted(row) = classes_(static_cast<int>(best));
    }
    return predicted;
}

VectorXd SVC::decision_function(const MatrixXd& X) const {
    if (classes_.size() <= 2) {
        VectorXd scores = pair_scores(X, 0);
        scores *= -1.0;
        return scores;
    }
    return flatten_matrix(decision_matrix(X));
}

Params SVC::get_params() const {
    Params params;
    params["kernel"] = kernel_;
    params["C"] = std::to_string(C_);
    params["gamma"] = std::to_string(gamma_);
    params["degree"] = std::to_string(degree_);
    params["coef0"] = std::to_string(coef0_);
    params["max_iter"] = std::to_string(max_iter_);
    params["lr"] = std::to_string(lr_);
    params["random_state"] = std::to_string(random_state_);
    params["probability"] = probability_ ? "true" : "false";
    params["tol"] = std::to_string(tol_);
    params["shrinking"] = shrinking_ ? "true" : "false";
    params["cache_size"] = std::to_string(cache_size_);
    params["class_weight"] = class_weight_;
    params["decision_function_shape"] = decision_function_shape_;
    params["break_ties"] = break_ties_ ? "true" : "false";
    return params;
}

Estimator& SVC::set_params(const Params& params) {
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    C_ = utils::get_param_double(params, "C", C_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    degree_ = utils::get_param_double(params, "degree", degree_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    lr_ = utils::get_param_double(params, "lr", lr_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    const std::string probability = utils::get_param_string(params, "probability", probability_ ? "true" : "false");
    if (probability == "true") {
        probability_ = true;
    } else if (probability == "false") {
        probability_ = false;
    }
    tol_ = utils::get_param_double(params, "tol", tol_);
    shrinking_ = utils::get_param_bool(params, "shrinking", shrinking_);
    cache_size_ = utils::get_param_double(params, "cache_size", cache_size_);
    class_weight_ = utils::get_param_string(params, "class_weight", class_weight_);
    decision_function_shape_ = utils::get_param_string(params, "decision_function_shape", decision_function_shape_);
    break_ties_ = utils::get_param_bool(params, "break_ties", break_ties_);
    return *this;
}

} // namespace svm
} // namespace ingenuityml
