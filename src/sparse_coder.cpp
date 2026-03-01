#include "ingenuityml/sparse_coder.hpp"
#include "ingenuityml/lapack_detail.hpp"

#include <Eigen/Cholesky>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace ingenuityml {
namespace decomposition {

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kTiny = std::numeric_limits<float>::min();

void require_algorithm(const std::string& algorithm) {
    if (algorithm != "lasso_lars" && algorithm != "lasso_cd" && algorithm != "lars" && algorithm != "omp" &&
        algorithm != "threshold") {
        throw std::invalid_argument(
            "algorithm must be lasso_lars, lasso_cd, lars, omp, or threshold");
    }
}

VectorXd omp_one(const MatrixXd& gram, const VectorXd& xy, int n_nonzero) {
    const int atoms = static_cast<int>(gram.rows());
    const int limit = std::min(std::max(n_nonzero, 0), atoms);
    std::vector<int> active;
    std::vector<char> used(static_cast<size_t>(atoms), 0);
    VectorXd coef = VectorXd::Zero(atoms);
    VectorXd correlation = xy;
    for (int step = 0; step < limit; ++step) {
        int chosen = -1;
        double best = -1.0;
        for (int atom = 0; atom < atoms; ++atom) {
            if (used[static_cast<size_t>(atom)]) {
                continue;
            }
            const double magnitude = std::abs(correlation(atom));
            if (magnitude > best) {
                best = magnitude;
                chosen = atom;
            }
        }
        if (chosen < 0 || best * best < kEps) {
            break;
        }
        used[static_cast<size_t>(chosen)] = 1;
        active.push_back(chosen);
        const int width = static_cast<int>(active.size());
        MatrixXd active_gram(width, width);
        VectorXd active_xy(width);
        for (int row = 0; row < width; ++row) {
            active_xy(row) = xy(active[static_cast<size_t>(row)]);
            for (int column = 0; column < width; ++column) {
                active_gram(row, column) = gram(active[static_cast<size_t>(row)], active[static_cast<size_t>(column)]);
            }
        }
        Eigen::LDLT<MatrixXd> factor(active_gram);
        if (factor.info() != Eigen::Success) {
            break;
        }
        const VectorXd gamma = factor.solve(active_xy);
        coef.setZero();
        for (int row = 0; row < width; ++row) {
            coef(active[static_cast<size_t>(row)]) = gamma(row);
        }
        correlation = xy - gram * coef;
    }
    return coef;
}

VectorXd lasso_cd_one(const MatrixXd& gram, const VectorXd& xy, double alpha, int n_samples, int max_iter,
                      bool positive, VectorXd weights) {
    const int features = static_cast<int>(gram.rows());
    if (weights.size() != features) {
        weights = VectorXd::Zero(features);
    }
    if (positive) {
        weights = weights.cwiseMax(0.0);
    }
    const double penalty = alpha * static_cast<double>(n_samples);
    for (int iteration = 0; iteration < max_iter; ++iteration) {
        double largest_change = 0.0;
        for (int feature = 0; feature < features; ++feature) {
            const double diagonal = gram(feature, feature);
            if (diagonal <= kEps) {
                continue;
            }
            const double rho = xy(feature) - gram.row(feature).dot(weights) + diagonal * weights(feature);
            double updated = 0.0;
            if (positive) {
                updated = std::max(rho - penalty, 0.0) / diagonal;
            } else {
                const double magnitude = std::abs(rho) - penalty;
                if (magnitude > 0.0) {
                    updated = std::copysign(magnitude, rho) / diagonal;
                }
            }
            largest_change = std::max(largest_change, std::abs(updated - weights(feature)));
            weights(feature) = updated;
        }
        if (largest_change <= 1e-8) {
            break;
        }
    }
    return weights;
}

VectorXd lars_one(const MatrixXd& gram, const VectorXd& xy, int n_samples, double alpha_min, int max_iter,
                  bool lasso, bool positive) {
    const int features = static_cast<int>(gram.rows());
    if (features == 0) {
        return VectorXd();
    }
    if (positive && !lasso) {
        throw std::invalid_argument("Positive constraint not supported for 'lars' coding method.");
    }
    VectorXd coef = VectorXd::Zero(features);
    VectorXd previous = coef;
    VectorXd correlation = xy;
    std::vector<int> active;
    std::vector<double> signs;
    std::vector<char> used(static_cast<size_t>(features), 0);
    double previous_alpha = std::numeric_limits<double>::infinity();
    bool have_previous = false;
    const int iterations = std::max(max_iter, 0);

    for (int iteration = 0; iteration < iterations; ++iteration) {
        int chosen = -1;
        double peak = -1.0;
        double signed_peak = 0.0;
        for (int feature = 0; feature < features; ++feature) {
            if (used[static_cast<size_t>(feature)]) {
                continue;
            }
            const double value = positive ? correlation(feature) : std::abs(correlation(feature));
            if (value > peak) {
                peak = value;
                signed_peak = correlation(feature);
                chosen = feature;
            }
        }
        const double alpha = chosen < 0 ? 0.0 : peak / static_cast<double>(n_samples);
        if (chosen < 0 || alpha <= alpha_min + 1e-12) {
            if (have_previous && std::abs(alpha - alpha_min) > 1e-12 && previous_alpha > alpha) {
                const double step = (previous_alpha - alpha_min) / (previous_alpha - alpha);
                coef = previous + step * (coef - previous);
            }
            break;
        }
        if (static_cast<int>(active.size()) >= features) {
            break;
        }

        const double sign = positive ? 1.0 : (signed_peak >= 0.0 ? 1.0 : -1.0);
        active.push_back(chosen);
        signs.push_back(sign);
        used[static_cast<size_t>(chosen)] = 1;

        const int width = static_cast<int>(active.size());
        MatrixXd active_gram(width, width);
        VectorXd sign_vector(width);
        for (int row = 0; row < width; ++row) {
            sign_vector(row) = signs[static_cast<size_t>(row)];
            for (int column = 0; column < width; ++column) {
                active_gram(row, column) =
                    gram(active[static_cast<size_t>(row)], active[static_cast<size_t>(column)]);
            }
        }
        Eigen::LLT<MatrixXd> factor(active_gram);
        if (factor.info() != Eigen::Success) {
            used[static_cast<size_t>(chosen)] = 0;
            active.pop_back();
            signs.pop_back();
            correlation(chosen) = 0.0;
            continue;
        }
        VectorXd least_squares = factor.solve(sign_vector);
        double alignment = least_squares.dot(sign_vector);
        if (!(alignment > kEps) || !std::isfinite(alignment)) {
            used[static_cast<size_t>(chosen)] = 0;
            active.pop_back();
            signs.pop_back();
            correlation(chosen) = 0.0;
            continue;
        }
        const double scale = 1.0 / std::sqrt(alignment);
        least_squares *= scale;

        double gamma = peak / scale;
        for (int feature = 0; feature < features; ++feature) {
            if (used[static_cast<size_t>(feature)]) {
                continue;
            }
            double equiangular = 0.0;
            for (int row = 0; row < width; ++row) {
                equiangular += gram(active[static_cast<size_t>(row)], feature) * least_squares(row);
            }
            const double toward = scale - equiangular;
            if (toward > kTiny) {
                gamma = std::min(gamma, (peak - correlation(feature)) / toward);
            }
            if (!positive) {
                const double away = scale + equiangular;
                if (away > kTiny) {
                    gamma = std::min(gamma, (peak + correlation(feature)) / away);
                }
            }
        }
        gamma = std::max(gamma, 0.0);

        std::vector<int> drop;
        if (lasso) {
            for (int row = 0; row < width; ++row) {
                const double direction = least_squares(row);
                if (std::abs(direction) <= kTiny) {
                    continue;
                }
                const double hit = -coef(active[static_cast<size_t>(row)]) / direction;
                if (hit > kTiny && hit < gamma) {
                    gamma = hit;
                    drop.clear();
                    drop.push_back(row);
                } else if (hit > kTiny && std::abs(hit - gamma) <= 1e-12) {
                    drop.push_back(row);
                }
            }
        }

        previous = coef;
        previous_alpha = alpha;
        have_previous = true;
        for (int row = 0; row < width; ++row) {
            coef(active[static_cast<size_t>(row)]) += gamma * least_squares(row);
        }
        if (lasso && !drop.empty()) {
            std::sort(drop.begin(), drop.end());
            for (int index = static_cast<int>(drop.size()) - 1; index >= 0; --index) {
                const int row = drop[static_cast<size_t>(index)];
                const int feature = active[static_cast<size_t>(row)];
                coef(feature) = 0.0;
                used[static_cast<size_t>(feature)] = 0;
                active.erase(active.begin() + row);
                signs.erase(signs.begin() + row);
            }
        }
        correlation = xy - gram * coef;
        if (positive) {
            for (int feature = 0; feature < features; ++feature) {
                if (coef(feature) < 0.0) {
                    coef(feature) = 0.0;
                }
            }
        }
    }
    return coef;
}

void svd_flip_u(MatrixXd& left, MatrixXd& right) {
    const int count = static_cast<int>(std::min(left.cols(), right.rows()));
    for (int column = 0; column < count; ++column) {
        int pivot = 0;
        double largest = 0.0;
        for (int row = 0; row < left.rows(); ++row) {
            const double magnitude = std::abs(left(row, column));
            if (magnitude > largest) {
                largest = magnitude;
                pivot = row;
            }
        }
        const double sign = left(pivot, column) < 0.0 ? -1.0 : 1.0;
        left.col(column) *= sign;
        right.row(column) *= sign;
    }
}

std::string coding_method(const std::string& method) {
    if (method == "lars" || method == "lasso_lars") {
        return "lasso_lars";
    }
    if (method == "cd" || method == "lasso_cd") {
        return "lasso_cd";
    }
    require_algorithm(method);
    return method;
}

void update_dictionary(MatrixXd& dictionary, const MatrixXd& data, MatrixXd& code, const MatrixXd* gram_stats,
                       const MatrixXd* cross_stats, lapack_detail::NumpyStream& stream, bool positive) {
    const int components = static_cast<int>(dictionary.rows());
    const int samples = static_cast<int>(data.rows());
    MatrixXd sufficient_a = gram_stats != nullptr ? *gram_stats : code.transpose() * code;
    MatrixXd sufficient_b = cross_stats != nullptr ? *cross_stats : data.transpose() * code;
    for (int atom = 0; atom < components; ++atom) {
        if (sufficient_a(atom, atom) > 1e-6) {
            VectorXd updated = dictionary.row(atom).transpose();
            updated += (sufficient_b.col(atom) - dictionary.transpose() * sufficient_a.col(atom)) /
                       sufficient_a(atom, atom);
            if (positive) {
                updated = updated.cwiseMax(0.0);
            }
            const double norm = updated.norm();
            if (norm > 1.0) {
                updated /= norm;
            }
            dictionary.row(atom) = updated.transpose();
        } else if (samples > 0) {
            const int sample = static_cast<int>(stream.random() * static_cast<double>(samples));
            const int picked = std::min(std::max(sample, 0), samples - 1);
            VectorXd replacement = data.row(picked).transpose();
            double variance = 0.0;
            const double center = replacement.mean();
            for (int feature = 0; feature < replacement.size(); ++feature) {
                const double delta = replacement(feature) - center;
                variance += delta * delta;
            }
            variance = replacement.size() > 0 ? variance / static_cast<double>(replacement.size()) : 1.0;
            const double noise = 0.01 * (variance > 0.0 ? std::sqrt(variance) : 1.0);
            for (int feature = 0; feature < replacement.size(); ++feature) {
                replacement(feature) += noise * stream.standard_normal();
            }
            if (positive) {
                replacement = replacement.cwiseMax(0.0);
            }
            const double norm = std::max(replacement.norm(), 1.0);
            dictionary.row(atom) = (replacement / norm).transpose();
            code.col(atom).setZero();
        }
    }
}

} // namespace

MatrixXd sparse_encode(const MatrixXd& X, const MatrixXd& dictionary, const SparseEncodeRequest& request) {
    require_algorithm(request.algorithm);
    if (X.cols() != dictionary.cols()) {
        throw std::invalid_argument("Dictionary and X have different numbers of features");
    }
    if (request.positive && (request.algorithm == "omp" || request.algorithm == "lars")) {
        throw std::invalid_argument("Positive constraint not supported for '" + request.algorithm +
                                    "' coding method.");
    }
    if (request.alpha < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    if (request.max_iter < 0) {
        throw std::invalid_argument("max_iter must be non-negative");
    }
    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    const int components = static_cast<int>(dictionary.rows());
    int nonzero = request.n_nonzero_coefs;
    if (nonzero < 0) {
        nonzero = static_cast<int>(std::min(std::max(static_cast<double>(features) / 10.0, 1.0),
                                            static_cast<double>(components)));
    }
    if ((request.algorithm == "omp" || request.algorithm == "lars") && nonzero > components) {
        throw std::invalid_argument("n_nonzero_coefs cannot exceed the number of dictionary atoms");
    }
    if ((request.algorithm == "omp" || request.algorithm == "lars") && nonzero <= 0) {
        throw std::invalid_argument("n_nonzero_coefs must be positive");
    }

    MatrixXd code(samples, components);
    if (request.algorithm == "threshold") {
        const MatrixXd covariance = dictionary * X.transpose();
        for (int sample = 0; sample < samples; ++sample) {
            for (int atom = 0; atom < components; ++atom) {
                const double value = covariance(atom, sample);
                const double magnitude = std::abs(value) - request.alpha;
                double encoded = magnitude > 0.0 ? std::copysign(magnitude, value) : 0.0;
                if (request.positive) {
                    encoded = std::max(encoded, 0.0);
                }
                code(sample, atom) = encoded;
            }
        }
        return code;
    }

    const MatrixXd gram = dictionary * dictionary.transpose();
    const double lasso_alpha = request.alpha / static_cast<double>(std::max(features, 1));
    for (int sample = 0; sample < samples; ++sample) {
        const VectorXd xy = dictionary * X.row(sample).transpose();
        VectorXd weights;
        if (request.algorithm == "omp") {
            weights = omp_one(gram, xy, nonzero);
        } else if (request.algorithm == "lars") {
            weights = lars_one(gram, xy, features, 0.0, nonzero, false, false);
        } else if (request.algorithm == "lasso_lars") {
            weights = lars_one(gram, xy, features, lasso_alpha, request.max_iter, true, request.positive);
        } else {
            VectorXd warm = VectorXd::Zero(components);
            if (request.init != nullptr && request.init->rows() == samples && request.init->cols() == components) {
                warm = request.init->row(sample).transpose();
            }
            weights = lasso_cd_one(gram, xy, lasso_alpha, features, request.max_iter, request.positive, warm);
        }
        code.row(sample) = weights.transpose();
    }
    return code;
}

DictLearningResult dict_learning(const MatrixXd& X, int n_components, double alpha, int max_iter, double tol,
                                 const std::string& method, int method_max_iter, int random_state,
                                 bool positive_code, bool positive_dict, const MatrixXd* code_init,
                                 const MatrixXd* dict_init) {
    validation::check_X(X);
    if (n_components <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }
    if (alpha < 0.0 || tol < 0.0 || max_iter < 0 || method_max_iter < 0) {
        throw std::invalid_argument("alpha, tol, max_iter, and method_max_iter must be non-negative");
    }
    const std::string algorithm = coding_method(method);
    if (positive_code && (algorithm == "lars" || algorithm == "omp")) {
        throw std::invalid_argument("Positive constraint not supported for '" + method + "' coding method.");
    }

    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    MatrixXd code;
    MatrixXd dictionary;
    const bool both_init = code_init != nullptr && dict_init != nullptr && code_init->size() > 0 &&
                           dict_init->size() > 0;
    if (both_init) {
        if (code_init->rows() != samples || code_init->cols() != n_components || dict_init->rows() != n_components ||
            dict_init->cols() != features) {
            throw std::invalid_argument("code_init and dict_init shapes do not match X and n_components");
        }
        code = *code_init;
        dictionary = *dict_init;
    } else {
        Eigen::BDCSVD<MatrixXd> svd(X, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const int rank = static_cast<int>(svd.singularValues().size());
        const int kept = std::min(n_components, rank);
        code = MatrixXd::Zero(samples, n_components);
        dictionary = MatrixXd::Zero(n_components, features);
        if (kept > 0) {
            MatrixXd left = svd.matrixU().leftCols(kept);
            MatrixXd right = svd.matrixV().leftCols(kept).transpose();
            svd_flip_u(left, right);
            code.leftCols(kept) = left;
            for (int component = 0; component < kept; ++component) {
                dictionary.row(component) = svd.singularValues()(component) * right.row(component);
            }
        }
    }

    uint32_t seed = 0;
    if (random_state >= 0) {
        seed = static_cast<uint32_t>(random_state);
    } else {
        seed = std::random_device{}();
    }
    lapack_detail::NumpyStream stream(seed);
    DictLearningResult result;
    result.error.reserve(static_cast<size_t>(std::max(max_iter, 0)));
    SparseEncodeRequest request;
    request.algorithm = algorithm;
    request.alpha = alpha;
    request.max_iter = method_max_iter;
    request.positive = positive_code;
    int iteration = -1;
    for (iteration = 0; iteration < max_iter; ++iteration) {
        request.init = &code;
        code = sparse_encode(X, dictionary, request);
        update_dictionary(dictionary, X, code, nullptr, nullptr, stream, positive_dict);
        const double cost = 0.5 * (X - code * dictionary).squaredNorm() + alpha * code.cwiseAbs().sum();
        result.error.push_back(cost);
        if (iteration > 0) {
            const double previous = result.error[static_cast<size_t>(iteration - 1)];
            const double improvement = previous - cost;
            if (improvement < tol * cost) {
                break;
            }
        }
    }
    result.code = code;
    result.dictionary = dictionary;
    result.n_iter = iteration < 0 ? 0 : iteration + 1;
    return result;
}

void update_dict_inplace(MatrixXd& dictionary, const MatrixXd& data, MatrixXd& code, const MatrixXd* gram_stats,
                         const MatrixXd* cross_stats, int random_state, bool positive) {
    uint32_t seed = 0;
    if (random_state >= 0) {
        seed = static_cast<uint32_t>(random_state);
    } else {
        seed = std::random_device{}();
    }
    lapack_detail::NumpyStream stream(seed);
    update_dictionary(dictionary, data, code, gram_stats, cross_stats, stream, positive);
}

SparseCoder::SparseCoder(MatrixXd dictionary, const std::string& algorithm, int n_nonzero, double alpha,
                         bool split_sign, bool positive_code, int transform_max_iter)
    : dictionary_(std::move(dictionary)), algorithm_(algorithm), n_nonzero_(n_nonzero), alpha_(alpha),
      split_sign_(split_sign), positive_code_(positive_code), transform_max_iter_(transform_max_iter) {
    if (dictionary_.rows() < 1 || dictionary_.cols() < 1) {
        throw std::invalid_argument("dictionary must be non-empty");
    }
    require_algorithm(algorithm_);
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    if (transform_max_iter_ < 0) {
        throw std::invalid_argument("transform_max_iter must be non-negative");
    }
    if (positive_code_ && (algorithm_ == "omp" || algorithm_ == "lars")) {
        throw std::invalid_argument("Positive constraint not supported for '" + algorithm_ + "' coding method.");
    }
}

Estimator& SparseCoder::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (X.cols() != dictionary_.cols()) {
        throw std::invalid_argument("X has a different number of features than the dictionary");
    }
    fitted_ = true;
    return *this;
}

MatrixXd SparseCoder::transform(const MatrixXd& X) const {
    validation::check_X(X);
    if (X.cols() != dictionary_.cols()) {
        throw std::invalid_argument("X has a different number of features than the dictionary");
    }
    SparseEncodeRequest request;
    request.algorithm = algorithm_;
    request.n_nonzero_coefs = n_nonzero_;
    request.alpha = alpha_;
    request.max_iter = transform_max_iter_;
    request.positive = positive_code_;
    MatrixXd code = sparse_encode(X, dictionary_, request);
    if (!split_sign_) {
        return code;
    }
    MatrixXd split(code.rows(), 2 * code.cols());
    split.leftCols(code.cols()) = code.cwiseMax(0.0);
    split.rightCols(code.cols()) = (-code).cwiseMax(0.0);
    return split;
}

MatrixXd SparseCoder::inverse_transform(const MatrixXd& code) const {
    validation::check_X(code);
    int components = static_cast<int>(dictionary_.rows());
    MatrixXd dense = code;
    if (split_sign_) {
        components *= 2;
        if (code.cols() != components) {
            throw std::invalid_argument("split code width does not match the dictionary");
        }
        const int half = code.cols() / 2;
        dense = code.leftCols(half) - code.rightCols(half);
    } else if (code.cols() != components) {
        throw std::invalid_argument("code width does not match the dictionary");
    }
    return dense * dictionary_;
}

MatrixXd SparseCoder::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SparseCoder::get_params() const {
    return {{"algorithm", algorithm_},
            {"n_nonzero", std::to_string(n_nonzero_)},
            {"alpha", std::to_string(alpha_)},
            {"split_sign", split_sign_ ? "true" : "false"},
            {"positive_code", positive_code_ ? "true" : "false"},
            {"transform_max_iter", std::to_string(transform_max_iter_)}};
}

Estimator& SparseCoder::set_params(const Params& params) {
    algorithm_ = utils::get_param_string(params, "algorithm", algorithm_);
    n_nonzero_ = utils::get_param_int(params, "n_nonzero", n_nonzero_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    split_sign_ = utils::get_param_bool(params, "split_sign", split_sign_);
    positive_code_ = utils::get_param_bool(params, "positive_code", positive_code_);
    transform_max_iter_ = utils::get_param_int(params, "transform_max_iter", transform_max_iter_);
    require_algorithm(algorithm_);
    return *this;
}

} // namespace decomposition
} // namespace ingenuityml
