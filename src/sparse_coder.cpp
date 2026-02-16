#include "ingenuityml/sparse_coder.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ingenuityml {
namespace decomposition {

namespace {

constexpr double kMachineEps = std::numeric_limits<double>::epsilon();

VectorXd gram_omp(MatrixXd gram, VectorXd correlation, int n_nonzero) {
    const int atoms = static_cast<int>(gram.rows());
    std::vector<int> indices(static_cast<size_t>(atoms));
    std::iota(indices.begin(), indices.end(), 0);
    VectorXd coef = VectorXd::Zero(atoms);
    VectorXd residual = correlation;
    int n_active = 0;
    const int max_features = std::min(n_nonzero, atoms);
    while (true) {
        int chosen = 0;
        double best = -1.0;
        for (int atom = 0; atom < atoms; ++atom) {
            double magnitude = std::abs(residual(atom));
            if (magnitude > best) {
                best = magnitude;
                chosen = atom;
            }
        }
        if (chosen < n_active || residual(chosen) * residual(chosen) < kMachineEps) {
            break;
        }
        if (n_active > 0) {
            VectorXd cross = gram.row(chosen).head(n_active).transpose();
            Eigen::LLT<MatrixXd> active(gram.topLeftCorner(n_active, n_active));
            double explained = cross.dot(active.solve(cross));
            if (gram(chosen, chosen) - explained <= kMachineEps) {
                break;
            }
        }
        gram.row(n_active).swap(gram.row(chosen));
        gram.col(n_active).swap(gram.col(chosen));
        std::swap(correlation(n_active), correlation(chosen));
        std::swap(indices[static_cast<size_t>(n_active)], indices[static_cast<size_t>(chosen)]);
        ++n_active;
        Eigen::LLT<MatrixXd> factor(gram.topLeftCorner(n_active, n_active));
        VectorXd gamma = factor.solve(correlation.head(n_active));
        residual = correlation - gram.leftCols(n_active) * gamma;
        for (int active = 0; active < n_active; ++active) {
            coef(indices[static_cast<size_t>(active)]) = gamma(active);
        }
        if (n_active == max_features) {
            break;
        }
    }
    return coef;
}

} // namespace

SparseCoder::SparseCoder(MatrixXd dictionary, const std::string& algorithm, int n_nonzero, double alpha, bool split_sign)
    : dictionary_(std::move(dictionary)), algorithm_(algorithm), n_nonzero_(n_nonzero), alpha_(alpha),
      split_sign_(split_sign) {
    if (dictionary_.rows() < 1 || dictionary_.cols() < 1) {
        throw std::invalid_argument("dictionary must be non-empty");
    }
    if (algorithm_ != "omp" && algorithm_ != "threshold") {
        throw std::invalid_argument("SparseCoder algorithm must be omp or threshold");
    }
    if (alpha_ < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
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

MatrixXd SparseCoder::encode(const MatrixXd& X) const {
    const int components = static_cast<int>(dictionary_.rows());
    int nonzero = n_nonzero_;
    if (nonzero < 0) {
        nonzero = static_cast<int>(std::min(std::max(static_cast<double>(X.cols()) / 10.0, 1.0),
                                            static_cast<double>(components)));
    }
    if (algorithm_ == "omp" && nonzero > components) {
        throw std::invalid_argument("n_nonzero cannot exceed the number of dictionary atoms");
    }
    MatrixXd code(X.rows(), components);
    if (algorithm_ == "threshold") {
        MatrixXd covariance = dictionary_ * X.transpose();
        for (int sample = 0; sample < X.rows(); ++sample) {
            for (int atom = 0; atom < components; ++atom) {
                double value = covariance(atom, sample);
                double magnitude = std::abs(value) - alpha_;
                code(sample, atom) = magnitude > 0.0 ? std::copysign(magnitude, value) : 0.0;
            }
        }
        return code;
    }
    MatrixXd gram = dictionary_ * dictionary_.transpose();
    for (int sample = 0; sample < X.rows(); ++sample) {
        code.row(sample) = gram_omp(gram, dictionary_ * X.row(sample).transpose(), nonzero).transpose();
    }
    return code;
}

MatrixXd SparseCoder::transform(const MatrixXd& X) const {
    validation::check_X(X);
    if (X.cols() != dictionary_.cols()) {
        throw std::invalid_argument("X has a different number of features than the dictionary");
    }
    MatrixXd code = encode(X);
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
        int half = code.cols() / 2;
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
            {"split_sign", split_sign_ ? "true" : "false"}};
}

Estimator& SparseCoder::set_params(const Params& params) {
    algorithm_ = utils::get_param_string(params, "algorithm", algorithm_);
    n_nonzero_ = utils::get_param_int(params, "n_nonzero", n_nonzero_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    split_sign_ = utils::get_param_bool(params, "split_sign", split_sign_);
    return *this;
}

} // namespace decomposition
} // namespace ingenuityml
