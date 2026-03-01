#include "ingenuityml/nca.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace ingenuityml {
namespace neighbors {

namespace {

double dot(const std::vector<double>& left, const std::vector<double>& right) {
    double total = 0.0;
    for (size_t index = 0; index < left.size(); ++index) {
        total += left[index] * right[index];
    }
    return total;
}

double inf_norm(const std::vector<double>& values) {
    double largest = 0.0;
    for (double value : values) {
        largest = std::max(largest, std::abs(value));
    }
    return largest;
}

double euclidean_norm(const std::vector<double>& values) {
    return std::sqrt(dot(values, values));
}

std::vector<double> scaled(const std::vector<double>& values, double factor) {
    std::vector<double> result(values.size());
    for (size_t index = 0; index < values.size(); ++index) {
        result[index] = values[index] * factor;
    }
    return result;
}

std::vector<double> axpy(const std::vector<double>& left, const std::vector<double>& right, double factor) {
    std::vector<double> result(left.size());
    for (size_t index = 0; index < left.size(); ++index) {
        result[index] = left[index] + factor * right[index];
    }
    return result;
}

std::vector<double> difference(const std::vector<double>& left, const std::vector<double>& right) {
    return axpy(left, right, -1.0);
}

double sign_of(double value) {
    if (value > 0.0) {
        return 1.0;
    }
    if (value < 0.0) {
        return -1.0;
    }
    return 0.0;
}

struct StepUpdate {
    double stx;
    double fx;
    double dx;
    double sty;
    double fy;
    double dy;
    double stp;
    bool bracketed;
};

StepUpdate dcstep(double stx, double fx, double dx, double sty, double fy, double dy, double stp, double fp, double dp,
                  bool bracketed, double stpmin, double stpmax) {
    const double sign_product = sign_of(dp) * sign_of(dx);
    double proposed = stp;
    if (fp > fx) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        const double scale = std::max(std::abs(theta), std::max(std::abs(dx), std::abs(dp)));
        double gamma = scale * std::sqrt((theta / scale) * (theta / scale) - (dx / scale) * (dp / scale));
        if (stp < stx) {
            gamma = -gamma;
        }
        const double p = (gamma - dx) + theta;
        const double q = ((gamma - dx) + gamma) + dp;
        const double ratio = p / q;
        const double cubic = stx + ratio * (stp - stx);
        const double quadratic = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
        proposed = std::abs(cubic - stx) <= std::abs(quadratic - stx) ? cubic : cubic + (quadratic - cubic) / 2.0;
        bracketed = true;
    } else if (sign_product < 0.0) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        const double scale = std::max(std::abs(theta), std::max(std::abs(dx), std::abs(dp)));
        double gamma = scale * std::sqrt((theta / scale) * (theta / scale) - (dx / scale) * (dp / scale));
        if (stp > stx) {
            gamma = -gamma;
        }
        const double p = (gamma - dp) + theta;
        const double q = ((gamma - dp) + gamma) + dx;
        const double ratio = p / q;
        const double cubic = stp + ratio * (stx - stp);
        const double secant = stp + (dp / (dp - dx)) * (stx - stp);
        proposed = std::abs(cubic - stp) > std::abs(secant - stp) ? cubic : secant;
        bracketed = true;
    } else if (std::abs(dp) < std::abs(dx)) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        const double scale = std::max(std::abs(theta), std::max(std::abs(dx), std::abs(dp)));
        const double inside = (theta / scale) * (theta / scale) - (dx / scale) * (dp / scale);
        double gamma = scale * std::sqrt(std::max(0.0, inside));
        if (stp > stx) {
            gamma = -gamma;
        }
        const double p = (gamma - dp) + theta;
        const double q = (gamma + (dx - dp)) + gamma;
        const double ratio = p / q;
        double cubic;
        if (ratio < 0.0 && gamma != 0.0) {
            cubic = stp + ratio * (stx - stp);
        } else if (stp > stx) {
            cubic = stpmax;
        } else {
            cubic = stpmin;
        }
        const double secant = stp + (dp / (dp - dx)) * (stx - stp);
        if (bracketed) {
            proposed = std::abs(cubic - stp) < std::abs(secant - stp) ? cubic : secant;
            if (stp > stx) {
                proposed = std::min(stp + 0.66 * (sty - stp), proposed);
            } else {
                proposed = std::max(stp + 0.66 * (sty - stp), proposed);
            }
        } else {
            proposed = std::abs(cubic - stp) > std::abs(secant - stp) ? cubic : secant;
            proposed = std::min(std::max(proposed, stpmin), stpmax);
        }
    } else if (bracketed) {
        const double theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
        const double scale = std::max(std::abs(theta), std::max(std::abs(dy), std::abs(dp)));
        double gamma = scale * std::sqrt((theta / scale) * (theta / scale) - (dy / scale) * (dp / scale));
        if (stp > sty) {
            gamma = -gamma;
        }
        const double p = (gamma - dp) + theta;
        const double q = ((gamma - dp) + gamma) + dy;
        proposed = stp + (p / q) * (sty - stp);
    } else {
        proposed = stp > stx ? stpmax : stpmin;
    }

    if (fp > fx) {
        sty = stp;
        fy = fp;
        dy = dp;
    } else {
        if (sign_product < 0.0) {
            sty = stx;
            fy = fx;
            dy = dx;
        }
        stx = stp;
        fx = fp;
        dx = dp;
    }
    return {stx, fx, dx, sty, fy, dy, proposed, bracketed};
}

struct SearchState {
    int stage = 1;
    bool bracketed = false;
    double ginit = 0.0;
    double gtest = 0.0;
    double gx = 0.0;
    double gy = 0.0;
    double finit = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double stx = 0.0;
    double sty = 0.0;
    double stmin = 0.0;
    double stmax = 0.0;
    double width = 0.0;
    double width1 = 0.0;
    double ftol;
    double gtol;
    double xtol;
    double stpmin;
    double stpmax;

    explicit SearchState(double sufficient, double curvature, double relative, double minimum, double maximum)
        : ftol(sufficient), gtol(curvature), xtol(relative), stpmin(minimum), stpmax(maximum) {}
};

enum class SearchTask { Start, Evaluate, Converged, Failed };

struct SearchIteration {
    double step;
    SearchTask task;
};

SearchIteration dcsrch_iteration(SearchState& state, double step, double value, double derivative, SearchTask task) {
    constexpr double half = 0.5;
    constexpr double two_thirds = 0.66;
    constexpr double expand_lower = 1.1;
    constexpr double expand_upper = 4.0;
    if (task == SearchTask::Start) {
        if (step < state.stpmin || step > state.stpmax || derivative >= 0.0 || state.ftol < 0.0 || state.gtol < 0.0 ||
            state.xtol < 0.0 || state.stpmin < 0.0 || state.stpmax < state.stpmin) {
            return {step, SearchTask::Failed};
        }
        state.bracketed = false;
        state.stage = 1;
        state.finit = value;
        state.ginit = derivative;
        state.gtest = state.ftol * state.ginit;
        state.width = state.stpmax - state.stpmin;
        state.width1 = state.width / half;
        state.stx = 0.0;
        state.fx = state.finit;
        state.gx = state.ginit;
        state.sty = 0.0;
        state.fy = state.finit;
        state.gy = state.ginit;
        state.stmin = 0.0;
        state.stmax = step + expand_upper * step;
        return {step, SearchTask::Evaluate};
    }

    const double sufficient = state.finit + step * state.gtest;
    if (state.stage == 1 && value <= sufficient && derivative >= 0.0) {
        state.stage = 2;
    }
    bool failed = false;
    if (state.bracketed && (step <= state.stmin || step >= state.stmax)) {
        failed = true;
    }
    if (state.bracketed && state.stmax - state.stmin <= state.xtol * state.stmax) {
        failed = true;
    }
    if (step == state.stpmax && value <= sufficient && derivative <= state.gtest) {
        failed = true;
    }
    if (step == state.stpmin && (value > sufficient || derivative >= state.gtest)) {
        failed = true;
    }
    const bool converged = value <= sufficient && std::abs(derivative) <= state.gtol * -state.ginit;
    if (failed) {
        return {step, SearchTask::Failed};
    }
    if (converged) {
        return {step, SearchTask::Converged};
    }

    if (state.stage == 1 && value <= state.fx && value > sufficient) {
        const double modified_value = value - step * state.gtest;
        const double modified_fx = state.fx - state.stx * state.gtest;
        const double modified_fy = state.fy - state.sty * state.gtest;
        const double modified_derivative = derivative - state.gtest;
        const double modified_gx = state.gx - state.gtest;
        const double modified_gy = state.gy - state.gtest;
        StepUpdate update = dcstep(state.stx, modified_fx, modified_gx, state.sty, modified_fy, modified_gy, step,
                                    modified_value, modified_derivative, state.bracketed, state.stmin, state.stmax);
        state.stx = update.stx;
        state.sty = update.sty;
        step = update.stp;
        state.bracketed = update.bracketed;
        state.fx = update.fx + state.stx * state.gtest;
        state.fy = update.fy + state.sty * state.gtest;
        state.gx = update.dx + state.gtest;
        state.gy = update.dy + state.gtest;
    } else {
        StepUpdate update = dcstep(state.stx, state.fx, state.gx, state.sty, state.fy, state.gy, step, value, derivative,
                                    state.bracketed, state.stmin, state.stmax);
        state.stx = update.stx;
        state.fx = update.fx;
        state.gx = update.dx;
        state.sty = update.sty;
        state.fy = update.fy;
        state.gy = update.dy;
        step = update.stp;
        state.bracketed = update.bracketed;
    }

    if (state.bracketed) {
        if (std::abs(state.sty - state.stx) >= two_thirds * state.width1) {
            step = state.stx + half * (state.sty - state.stx);
        }
        state.width1 = state.width;
        state.width = std::abs(state.sty - state.stx);
        state.stmin = std::min(state.stx, state.sty);
        state.stmax = std::max(state.stx, state.sty);
    } else {
        state.stmin = step + expand_lower * (step - state.stx);
        state.stmax = step + expand_upper * (step - state.stx);
    }
    step = std::min(std::max(step, state.stpmin), state.stpmax);
    if (state.bracketed &&
        (step <= state.stmin || step >= state.stmax || state.stmax - state.stmin <= state.xtol * state.stmax)) {
        step = state.stx;
    }
    return {step, SearchTask::Evaluate};
}

struct Objective {
    double value = 0.0;
    std::vector<double> gradient;
};

Objective nca_objective(const MatrixXd& samples, const std::vector<int>& labels, const std::vector<double>& theta,
                        int components, double sign) {
    const int rows = static_cast<int>(samples.rows());
    const int features = static_cast<int>(samples.cols());
    MatrixXd transformation(components, features);
    for (int row = 0; row < components; ++row) {
        for (int column = 0; column < features; ++column) {
            transformation(row, column) = theta[static_cast<size_t>(row * features + column)];
        }
    }
    const MatrixXd embedded = samples * transformation.transpose();
    MatrixXd probability(rows, rows);
    for (int row = 0; row < rows; ++row) {
        double largest = -std::numeric_limits<double>::infinity();
        for (int column = 0; column < rows; ++column) {
            if (row == column) {
                continue;
            }
            const double distance = (embedded.row(row) - embedded.row(column)).squaredNorm();
            largest = std::max(largest, -distance);
        }
        double partition = 0.0;
        for (int column = 0; column < rows; ++column) {
            if (row == column) {
                probability(row, column) = 0.0;
                continue;
            }
            const double distance = (embedded.row(row) - embedded.row(column)).squaredNorm();
            const double weight = std::exp(-distance - largest);
            probability(row, column) = weight;
            partition += weight;
        }
        if (partition > 0.0) {
            probability.row(row) /= partition;
        }
    }

    MatrixXd weighted(rows, rows);
    double loss = 0.0;
    for (int row = 0; row < rows; ++row) {
        double same_class = 0.0;
        for (int column = 0; column < rows; ++column) {
            if (labels[static_cast<size_t>(row)] == labels[static_cast<size_t>(column)]) {
                same_class += probability(row, column);
            }
        }
        loss += same_class;
        for (int column = 0; column < rows; ++column) {
            const double masked = labels[static_cast<size_t>(row)] == labels[static_cast<size_t>(column)]
                                      ? probability(row, column)
                                      : 0.0;
            weighted(row, column) = masked - probability(row, column) * same_class;
        }
    }
    MatrixXd symmetric = weighted + weighted.transpose();
    const VectorXd column_sums = weighted.colwise().sum();
    for (int row = 0; row < rows; ++row) {
        symmetric(row, row) = -column_sums(row);
    }
    const MatrixXd gradient = 2.0 * (embedded.transpose() * symmetric * samples);
    Objective result;
    result.value = sign * loss;
    result.gradient.assign(static_cast<size_t>(components * features), 0.0);
    for (int row = 0; row < components; ++row) {
        for (int column = 0; column < features; ++column) {
            result.gradient[static_cast<size_t>(row * features + column)] = sign * gradient(row, column);
        }
    }
    return result;
}

std::vector<double> lbfgs_direction(const std::vector<double>& gradient, const std::vector<std::vector<double>>& steps,
                                    const std::vector<std::vector<double>>& changes) {
    std::vector<double> q = gradient;
    std::vector<double> alpha(steps.size(), 0.0);
    for (int index = static_cast<int>(steps.size()) - 1; index >= 0; --index) {
        const double rho = 1.0 / dot(changes[static_cast<size_t>(index)], steps[static_cast<size_t>(index)]);
        alpha[static_cast<size_t>(index)] = rho * dot(steps[static_cast<size_t>(index)], q);
        q = axpy(q, changes[static_cast<size_t>(index)], -alpha[static_cast<size_t>(index)]);
    }
    double hessian_scale = 1.0;
    if (!steps.empty()) {
        hessian_scale = dot(steps.back(), changes.back()) / dot(changes.back(), changes.back());
    }
    std::vector<double> direction = scaled(q, hessian_scale);
    for (size_t index = 0; index < steps.size(); ++index) {
        const double rho = 1.0 / dot(changes[index], steps[index]);
        const double beta = rho * dot(changes[index], direction);
        direction = axpy(direction, steps[index], alpha[index] - beta);
    }
    return scaled(direction, -1.0);
}

struct AcceptedStep {
    bool accepted = false;
    std::vector<double> position;
    double value = 0.0;
    std::vector<double> gradient;
};

AcceptedStep more_thuente(const MatrixXd& samples, const std::vector<int>& labels, const std::vector<double>& position,
                          double value, const std::vector<double>& gradient, const std::vector<double>& direction,
                          int components) {
    const double derivative0 = dot(gradient, direction);
    SearchState state(1e-4, 0.9, 1e-14, 1e-8, 50.0);
    double step = 1.0;
    double step_value = value;
    double step_derivative = derivative0;
    SearchTask task = SearchTask::Start;
    std::vector<double> step_gradient = gradient;
    for (int iteration = 0; iteration < 100; ++iteration) {
        SearchIteration next = dcsrch_iteration(state, step, step_value, step_derivative, task);
        step = next.step;
        task = next.task;
        if (!std::isfinite(step)) {
            return {};
        }
        if (task == SearchTask::Evaluate) {
            Objective evaluated = nca_objective(samples, labels, axpy(position, direction, step), components, -1.0);
            step_value = evaluated.value;
            step_gradient = std::move(evaluated.gradient);
            step_derivative = dot(step_gradient, direction);
        } else {
            break;
        }
    }
    if (task != SearchTask::Converged) {
        return {};
    }
    return {true, axpy(position, direction, step), step_value, step_gradient};
}

std::vector<int> encode_labels(const VectorXd& targets) {
    std::vector<double> unique;
    for (Eigen::Index row = 0; row < targets.size(); ++row) {
        const double label = targets(row);
        if (std::find(unique.begin(), unique.end(), label) == unique.end()) {
            unique.push_back(label);
        }
    }
    std::sort(unique.begin(), unique.end());
    std::vector<int> encoded(static_cast<size_t>(targets.size()));
    for (Eigen::Index row = 0; row < targets.size(); ++row) {
        encoded[static_cast<size_t>(row)] =
            static_cast<int>(std::find(unique.begin(), unique.end(), targets(row)) - unique.begin());
    }
    return encoded;
}

void flip_right_singular_rows(MatrixXd& vt) {
    for (int row = 0; row < vt.rows(); ++row) {
        int pivot = 0;
        double largest = std::abs(vt(row, 0));
        for (int column = 1; column < vt.cols(); ++column) {
            const double magnitude = std::abs(vt(row, column));
            if (magnitude > largest) {
                largest = magnitude;
                pivot = column;
            }
        }
        if (vt(row, pivot) < 0.0) {
            vt.row(row) *= -1.0;
        }
    }
}

MatrixXd pca_components(const MatrixXd& X, int n_components) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const VectorXd mean = X.colwise().mean();
    MatrixXd vt;
    if (n_features <= 1000 && n_samples >= 10 * n_features) {
        MatrixXd covariance = X.transpose() * X;
        covariance -= static_cast<double>(n_samples) * mean * mean.transpose();
        covariance /= static_cast<double>(n_samples - 1);
        Eigen::SelfAdjointEigenSolver<MatrixXd> solver(covariance);
        vt.resize(n_features, n_features);
        const MatrixXd vectors = solver.eigenvectors();
        for (int component = 0; component < n_features; ++component) {
            vt.row(component) = vectors.col(n_features - 1 - component).transpose();
        }
    } else {
        const MatrixXd centered = X.rowwise() - mean.transpose();
        Eigen::BDCSVD<MatrixXd> svd(centered, Eigen::ComputeThinV);
        vt = svd.matrixV().transpose();
    }
    flip_right_singular_rows(vt);
    return vt.topRows(n_components);
}

struct ThinSvd {
    VectorXd values;
    MatrixXd vt;
};

ThinSvd thin_svd(const MatrixXd& input) {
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
    std::vector<double> singular(static_cast<size_t>(rank));
    std::vector<double> left(static_cast<size_t>(rows * rank));
    std::vector<double> right(static_cast<size_t>(rank * cols));
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(8 * rank));
    char job = 'S';
    __LAPACK_int m = rows;
    __LAPACK_int n = cols;
    __LAPACK_int lda = rows;
    __LAPACK_int ldu = rows;
    __LAPACK_int ldvt = rank;
    __LAPACK_int info = 0;
    __LAPACK_int lwork = -1;
    double query = 0.0;
    std::vector<double> original = matrix;
    dgesdd_(&job, &m, &n, matrix.data(), &lda, singular.data(), left.data(), &ldu, right.data(), &ldvt, &query,
            &lwork, iwork.data(), &info);
    lwork = static_cast<__LAPACK_int>(query);
    std::vector<double> work(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})));
    dgesdd_(&job, &m, &n, original.data(), &lda, singular.data(), left.data(), &ldu, right.data(), &ldvt,
            work.data(), &lwork, iwork.data(), &info);
    if (info != 0) {
        throw std::invalid_argument("SVD failed while initializing neighborhood components analysis");
    }
    ThinSvd result;
    result.values = VectorXd::Map(singular.data(), rank);
    result.vt = MatrixXd(rank, cols);
    for (int row = 0; row < rank; ++row) {
        for (int column = 0; column < cols; ++column) {
            result.vt(row, column) = right[static_cast<size_t>(row + column * rank)];
        }
    }
    return result;
#else
    Eigen::BDCSVD<MatrixXd> svd(input, Eigen::ComputeThinV);
    ThinSvd result;
    result.values = svd.singularValues();
    result.vt = svd.matrixV().transpose();
    return result;
#endif
}

MatrixXd lda_components(const MatrixXd& X, const std::vector<int>& labels, int n_components) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const int n_classes = *std::max_element(labels.begin(), labels.end()) + 1;
    MatrixXd means = MatrixXd::Zero(n_classes, n_features);
    VectorXd counts = VectorXd::Zero(n_classes);
    for (int row = 0; row < n_samples; ++row) {
        const int cls = labels[static_cast<size_t>(row)];
        means.row(cls) += X.row(row);
        counts(cls) += 1.0;
    }
    for (int cls = 0; cls < n_classes; ++cls) {
        means.row(cls) /= counts(cls);
    }
    const VectorXd priors = counts / static_cast<double>(n_samples);
    const VectorXd center = means.transpose() * priors;

    MatrixXd grouped = MatrixXd::Zero(n_samples, n_features);
    int write = 0;
    for (int cls = 0; cls < n_classes; ++cls) {
        for (int row = 0; row < n_samples; ++row) {
            if (labels[static_cast<size_t>(row)] != cls) {
                continue;
            }
            grouped.row(write++) = X.row(row) - means.row(cls);
        }
    }
    VectorXd deviation(n_features);
    for (int column = 0; column < n_features; ++column) {
        const double column_mean = grouped.col(column).mean();
        double variance = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            const double delta = grouped(row, column) - column_mean;
            variance += delta * delta;
        }
        variance /= static_cast<double>(n_samples);
        deviation(column) = std::sqrt(variance);
        if (deviation(column) == 0.0) {
            deviation(column) = 1.0;
        }
    }
    MatrixXd scaled = grouped;
    for (int column = 0; column < n_features; ++column) {
        scaled.col(column) /= deviation(column);
    }
    scaled *= std::sqrt(1.0 / static_cast<double>(n_samples));

    constexpr double tolerance = 1e-4;
    const ThinSvd within_svd = thin_svd(scaled);
    int within_rank = 0;
    for (int index = 0; index < within_svd.values.size(); ++index) {
        if (within_svd.values(index) > tolerance) {
            ++within_rank;
        }
    }
    if (within_rank == 0) {
        throw std::invalid_argument("LDA initialization is rank deficient");
    }
    MatrixXd within(n_features, within_rank);
    for (int component = 0; component < within_rank; ++component) {
        for (int feature = 0; feature < n_features; ++feature) {
            within(feature, component) =
                within_svd.vt(component, feature) / deviation(feature) / within_svd.values(component);
        }
    }

    const double between_scale = n_classes == 1 ? 1.0 : 1.0 / static_cast<double>(n_classes - 1);
    MatrixXd between(n_classes, within_rank);
    for (int cls = 0; cls < n_classes; ++cls) {
        const double weight = std::sqrt(static_cast<double>(n_samples) * priors(cls) * between_scale);
        const VectorXd shifted = means.row(cls).transpose() - center;
        between.row(cls) = (weight * shifted).transpose() * within;
    }
    const ThinSvd between_svd = thin_svd(between);
    const double cutoff = between_svd.values.size() == 0 ? 0.0 : tolerance * between_svd.values(0);
    int between_rank = 0;
    for (int index = 0; index < between_svd.values.size(); ++index) {
        if (between_svd.values(index) > cutoff) {
            ++between_rank;
        }
    }
    if (between_rank < n_components) {
        throw std::invalid_argument("LDA initialization has fewer components than requested");
    }
    MatrixXd directions(within_rank, between_rank);
    for (int component = 0; component < between_rank; ++component) {
        for (int axis = 0; axis < within_rank; ++axis) {
            directions(axis, component) = between_svd.vt(component, axis);
        }
    }
    const MatrixXd scalings = within * directions;
    return scalings.leftCols(n_components).transpose();
}

} // namespace

NeighborhoodComponentsAnalysis::NeighborhoodComponentsAnalysis(int n_components, std::string init, int max_iter, double tol,
                                                               bool warm_start, std::function<void(const MatrixXd&, int)> callback,
                                                               int verbose, int random_state)
    : n_components_(n_components), init_(std::move(init)), max_iter_(max_iter), tol_(tol), warm_start_(warm_start),
      callback_(std::move(callback)), verbose_(verbose), random_state_(random_state) {
    if (max_iter_ < 1) {
        throw std::invalid_argument("max_iter must be at least 1");
    }
    if (tol_ < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }
    if (init_ != "auto" && init_ != "identity" && init_ != "pca" && init_ != "lda" && init_ != "random") {
        throw std::invalid_argument("init must be auto, identity, pca, lda, or random");
    }
    (void)verbose_;
}

Estimator& NeighborhoodComponentsAnalysis::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if (X.rows() < 2) {
        throw std::invalid_argument("NeighborhoodComponentsAnalysis requires at least 2 samples");
    }
    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    const std::vector<int> labels = encode_labels(y);
    const int classes = *std::max_element(labels.begin(), labels.end()) + 1;
    int components = n_components_ < 0 ? features : n_components_;
    if (components < 1 || components > features) {
        throw std::invalid_argument("n_components must be between 1 and the number of features");
    }
    std::string initialization = init_;
    if (initialization == "auto") {
        if (components <= std::min(features, classes - 1)) {
            initialization = "lda";
        } else if (components < std::min(features, samples)) {
            initialization = "pca";
        } else {
            initialization = "identity";
        }
    }
    if (warm_start_ && fitted_ && components_.rows() == components && components_.cols() == features) {
        initialization = "warm";
    } else if (warm_start_ && fitted_ && components_.cols() != features) {
        throw std::invalid_argument("warm_start components do not match the number of features");
    }
    MatrixXd transformation = MatrixXd::Zero(components, features);
    if (initialization == "warm") {
        transformation = components_;
    } else if (initialization == "random") {
        std::array<uint32_t, 624> key{};
        uint32_t state = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : 0u;
        for (int index = 0; index < 624; ++index) {
            key[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
        int position = 624;
        auto next_uint = [&]() {
            if (position == 624) {
                for (int index = 0; index < 227; ++index) {
                    const uint32_t mixed = (key[static_cast<size_t>(index)] & 0x80000000u) |
                                           (key[static_cast<size_t>(index + 1)] & 0x7fffffffu);
                    key[static_cast<size_t>(index)] =
                        key[static_cast<size_t>(index + 397)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
                }
                for (int index = 227; index < 623; ++index) {
                    const uint32_t mixed = (key[static_cast<size_t>(index)] & 0x80000000u) |
                                           (key[static_cast<size_t>(index + 1)] & 0x7fffffffu);
                    key[static_cast<size_t>(index)] =
                        key[static_cast<size_t>(index - 227)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
                }
                const uint32_t mixed = (key[623] & 0x80000000u) | (key[0] & 0x7fffffffu);
                key[623] = key[396] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
                position = 0;
            }
            uint32_t value = key[static_cast<size_t>(position++)];
            value ^= value >> 11;
            value ^= (value << 7) & 0x9d2c5680u;
            value ^= (value << 15) & 0xefc60000u;
            value ^= value >> 18;
            return value;
        };
        auto standard_normal = [&]() {
            double radius = 0.0;
            double x1 = 0.0;
            double x2 = 0.0;
            do {
                auto random = [&]() {
                    const uint32_t high = next_uint() >> 5;
                    const uint32_t low = next_uint() >> 6;
                    return (static_cast<double>(high) * 67108864.0 + static_cast<double>(low)) / 9007199254740992.0;
                };
                x1 = 2.0 * random() - 1.0;
                x2 = 2.0 * random() - 1.0;
                radius = x1 * x1 + x2 * x2;
            } while (radius >= 1.0 || radius == 0.0);
            return std::sqrt(-2.0 * std::log(radius) / radius) * x2;
        };
        for (int row = 0; row < components; ++row) {
            for (int column = 0; column < features; ++column) {
                transformation(row, column) = standard_normal();
            }
        }
    } else if (initialization == "identity") {
        for (int index = 0; index < std::min(components, features); ++index) {
            transformation(index, index) = 1.0;
        }
    } else if (initialization == "pca") {
        transformation = pca_components(X, components);
    } else if (initialization == "lda") {
        transformation = lda_components(X, labels, components);
    } else {
        throw std::invalid_argument("init must be auto, identity, pca, lda, or random");
    }
    std::vector<double> theta(static_cast<size_t>(components * features), 0.0);
    for (int row = 0; row < components; ++row) {
        for (int column = 0; column < features; ++column) {
            theta[static_cast<size_t>(row * features + column)] = transformation(row, column);
        }
    }

    Objective current = nca_objective(X, labels, theta, components, -1.0);
    std::vector<std::vector<double>> steps;
    std::vector<std::vector<double>> changes;
    int iterations = 0;
    for (int iteration = 0; iteration < max_iter_; ++iteration) {
        if (inf_norm(current.gradient) <= tol_) {
            break;
        }
        std::vector<double> direction = lbfgs_direction(current.gradient, steps, changes);
        if (steps.empty()) {
            const double norm = euclidean_norm(current.gradient);
            if (norm == 0.0) {
                break;
            }
            direction = scaled(current.gradient, -1.0 / norm);
        }
        if (dot(current.gradient, direction) >= 0.0) {
            const double norm = euclidean_norm(current.gradient);
            direction = scaled(current.gradient, -1.0 / norm);
        }
        AcceptedStep accepted = more_thuente(X, labels, theta, current.value, current.gradient, direction, components);
        if (!accepted.accepted) {
            break;
        }
        const double relative = (current.value - accepted.value) /
                                std::max(std::abs(current.value), std::max(std::abs(accepted.value), 1.0));
        std::vector<double> step = difference(accepted.position, theta);
        std::vector<double> change = difference(accepted.gradient, current.gradient);
        theta = std::move(accepted.position);
        current.value = accepted.value;
        current.gradient = std::move(accepted.gradient);
        ++iterations;
        const double curvature = dot(change, step);
        if (curvature > 1e-16) {
            steps.push_back(std::move(step));
            changes.push_back(std::move(change));
            if (steps.size() > 10) {
                steps.erase(steps.begin());
                changes.erase(changes.begin());
            }
        }
        if (callback_) {
            MatrixXd current_components(components, features);
            for (int row = 0; row < components; ++row) {
                for (int column = 0; column < features; ++column) {
                    current_components(row, column) = theta[static_cast<size_t>(row * features + column)];
                }
            }
            callback_(current_components, iterations);
        }
        if (relative <= tol_) {
            break;
        }
    }

    components_ = MatrixXd::Zero(components, features);
    for (int row = 0; row < components; ++row) {
        for (int column = 0; column < features; ++column) {
            components_(row, column) = theta[static_cast<size_t>(row * features + column)];
        }
    }
    n_iter_ = iterations;
    fitted_ = true;
    return *this;
}

MatrixXd NeighborhoodComponentsAnalysis::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("NeighborhoodComponentsAnalysis must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != components_.cols()) {
        throw std::invalid_argument("transform received a different number of features");
    }
    return X * components_.transpose();
}

MatrixXd NeighborhoodComponentsAnalysis::inverse_transform(const MatrixXd&) const {
    throw std::invalid_argument("NeighborhoodComponentsAnalysis does not support inverse_transform");
}

MatrixXd NeighborhoodComponentsAnalysis::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params NeighborhoodComponentsAnalysis::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"init", init_},
            {"warm_start", warm_start_ ? "true" : "false"},
            {"random_state", std::to_string(random_state_)},
            {"max_iter", std::to_string(max_iter_)},
            {"tol", std::to_string(tol_)}};
}

Estimator& NeighborhoodComponentsAnalysis::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    init_ = utils::get_param_string(params, "init", init_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    warm_start_ = utils::get_param_bool(params, "warm_start", warm_start_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace neighbors
} // namespace ingenuityml
