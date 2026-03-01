#include "ingenuityml/decomposition_extended.hpp"
#include "ingenuityml/base.hpp"
#include "ingenuityml/sparse_coder.hpp"
#include "ingenuityml/lapack_detail.hpp"
#include <Eigen/Dense>
#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <random>
#include <numeric>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ingenuityml {
namespace decomposition {

namespace {

void check_nonnegative(const MatrixXd& X, const std::string& name) {
    if (X.size() == 0) {
        throw std::invalid_argument(name + " cannot be empty");
    }
    if (X.minCoeff() < 0.0) {
        throw std::invalid_argument(name + " must be non-negative");
    }
}

MatrixXd soft_threshold(const MatrixXd& X, double alpha) {
    if (alpha <= 0.0) {
        return X;
    }
    MatrixXd out = X;
    for (int i = 0; i < out.rows(); ++i) {
        for (int j = 0; j < out.cols(); ++j) {
            double v = out(i, j);
            if (v > alpha) {
                out(i, j) = v - alpha;
            } else if (v < -alpha) {
                out(i, j) = v + alpha;
            } else {
                out(i, j) = 0.0;
            }
        }
    }
    return out;
}

void normalize_rows(MatrixXd& X) {
    for (int i = 0; i < X.rows(); ++i) {
        double norm = X.row(i).norm();
        if (norm > 0.0) {
            X.row(i) /= norm;
        }
    }
}

void compute_pca_components(const MatrixXd& X, int n_components,
                            VectorXd& mean, MatrixXd& components, VectorXd& explained_variance) {
    validation::check_X(X);
    int n_samples = X.rows();
    int n_features = X.cols();
    int k = n_components;
    if (k <= 0) {
        k = std::min(n_samples, n_features);
    }
    if (k > n_features || k > n_samples) {
        throw std::invalid_argument("n_components cannot be greater than n_samples or n_features");
    }

    mean = X.colwise().mean();
    MatrixXd Xc = X.rowwise() - mean.transpose();
    MatrixXd C = (Xc.transpose() * Xc) / static_cast<double>(n_samples);
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(C);
    VectorXd evals = es.eigenvalues();
    MatrixXd evecs = es.eigenvectors();

    std::vector<int> idx(n_features);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return evals(a) > evals(b); });

    explained_variance.resize(k);
    components.resize(k, n_features);
    for (int i = 0; i < k; ++i) {
        explained_variance(i) = evals(idx[i]);
        components.row(i) = evecs.col(idx[i]).transpose();
    }
}

} // namespace

IncrementalPCA::IncrementalPCA(int n_components, bool whiten, int batch_size)
    : n_components_(n_components),
      whiten_(whiten),
      batch_size_(batch_size),
      fitted_(false),
      n_samples_seen_(0),
      mean_(),
      components_(),
      explained_variance_(),
      buffer_() {}

Estimator& IncrementalPCA::fit(const MatrixXd& X, const VectorXd& y) {
    compute_pca_components(X, n_components_, mean_, components_, explained_variance_);
    if (n_components_ <= 0) {
        n_components_ = components_.rows();
    }
    fitted_ = true;
    n_samples_seen_ = static_cast<int>(X.rows());
    return *this;
}

Estimator& IncrementalPCA::partial_fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    if (buffer_.size() == 0) {
        buffer_ = X;
    } else {
        MatrixXd combined(buffer_.rows() + X.rows(), buffer_.cols());
        combined.topRows(buffer_.rows()) = buffer_;
        combined.bottomRows(X.rows()) = X;
        buffer_.swap(combined);
    }
    n_samples_seen_ += static_cast<int>(X.rows());
    return fit(buffer_, VectorXd());
}

MatrixXd IncrementalPCA::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("IncrementalPCA must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd Xc = X.rowwise() - mean_.transpose();
    MatrixXd T = Xc * components_.transpose();
    if (whiten_) {
        for (int i = 0; i < explained_variance_.size(); ++i) {
            double s = std::sqrt(std::max(explained_variance_(i), 1e-12));
            T.col(i) /= s;
        }
    }
    return T;
}

MatrixXd IncrementalPCA::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("IncrementalPCA must be fitted before inverse_transform");
    }
    MatrixXd R = X * components_;
    if (whiten_) {
        for (int i = 0; i < explained_variance_.size(); ++i) {
            double s = std::sqrt(std::max(explained_variance_(i), 1e-12));
            R.col(i) *= s;
        }
    }
    R = R.rowwise() + mean_.transpose();
    return R;
}

MatrixXd IncrementalPCA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params IncrementalPCA::get_params() const {
    return {
        {"n_components", std::to_string(n_components_)},
        {"whiten", whiten_ ? "true" : "false"},
        {"batch_size", std::to_string(batch_size_)}
    };
}

Estimator& IncrementalPCA::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    whiten_ = utils::get_param_bool(params, "whiten", whiten_);
    batch_size_ = utils::get_param_int(params, "batch_size", batch_size_);
    return *this;
}

const MatrixXd& IncrementalPCA::components() const {
    if (!fitted_) {
        throw std::runtime_error("IncrementalPCA must be fitted before accessing components");
    }
    return components_;
}

const VectorXd& IncrementalPCA::explained_variance() const {
    if (!fitted_) {
        throw std::runtime_error("IncrementalPCA must be fitted before accessing explained variance");
    }
    return explained_variance_;
}

VectorXd IncrementalPCA::explained_variance_ratio() const {
    if (!fitted_) {
        throw std::runtime_error("IncrementalPCA must be fitted before accessing explained variance ratio");
    }
    if (explained_variance_.size() == 0) {
        return VectorXd();
    }
    double sum = explained_variance_.sum();
    if (sum <= 0) {
        return VectorXd::Zero(explained_variance_.size());
    }
    return explained_variance_ / sum;
}

const VectorXd& IncrementalPCA::mean() const {
    if (!fitted_) {
        throw std::runtime_error("IncrementalPCA must be fitted before accessing mean");
    }
    return mean_;
}
namespace {

constexpr double kNmfEps = 1.1920928955078125e-7;

VectorXd column_mean(const MatrixXd& matrix) {
    VectorXd mean = VectorXd::Zero(matrix.cols());
    if (matrix.rows() == 0) {
        return mean;
    }
    for (int row = 0; row < matrix.rows(); ++row) {
        mean += matrix.row(row).transpose();
    }
    mean /= static_cast<double>(matrix.rows());
    return mean;
}

double matrix_mean(const MatrixXd& matrix) {
    if (matrix.size() == 0) {
        return 0.0;
    }
    return matrix.sum() / static_cast<double>(matrix.size());
}

lapack_detail::NumpyStream make_stream(int random_state) {
    uint32_t seed = 0;
    if (random_state >= 0) {
        seed = static_cast<uint32_t>(random_state);
    } else {
        seed = std::random_device{}();
    }
    return lapack_detail::NumpyStream(seed);
}

void numpy_shuffle(std::vector<int>& order, lapack_detail::NumpyStream& stream) {
    for (int index = static_cast<int>(order.size()) - 1; index > 0; --index) {
        const int swap_with = static_cast<int>(stream.randint(static_cast<uint32_t>(index + 1)));
        std::swap(order[static_cast<size_t>(index)], order[static_cast<size_t>(swap_with)]);
    }
}

MatrixXd center_rows(const MatrixXd& matrix, const VectorXd& mean) {
    MatrixXd centered(matrix.rows(), matrix.cols());
    for (int row = 0; row < matrix.rows(); ++row) {
        centered.row(row) = matrix.row(row) - mean.transpose();
    }
    return centered;
}

void normalize_component_rows(MatrixXd& components) {
    for (int row = 0; row < components.rows(); ++row) {
        double norm = components.row(row).norm();
        if (norm == 0.0) {
            norm = 1.0;
        }
        components.row(row) /= norm;
    }
}

void flip_left_signs(MatrixXd& left, MatrixXd& right) {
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
        if (left(pivot, column) < 0.0) {
            left.col(column) *= -1.0;
            right.row(column) *= -1.0;
        }
    }
}

MatrixXd ridge_codes(const MatrixXd& components, const MatrixXd& centered, double ridge_alpha) {
    MatrixXd gram = components * components.transpose();
    gram.diagonal().array() += ridge_alpha;
    const MatrixXd rhs = components * centered.transpose();
    Eigen::LLT<MatrixXd> factor(gram);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument("Sparse components are too ill-conditioned for the ridge transform");
    }
    return factor.solve(rhs).transpose();
}

std::string require_sparse_method(const std::string& method) {
    if (method != "lars" && method != "cd") {
        throw std::invalid_argument("method must be 'lars' or 'cd'");
    }
    return method;
}

double beta_loss_value(const std::string& name) {
    if (name == "frobenius") {
        return 2.0;
    }
    if (name == "kullback-leibler") {
        return 1.0;
    }
    if (name == "itakura-saito") {
        return 0.0;
    }
    try {
        return std::stod(name);
    } catch (const std::exception&) {
        throw std::invalid_argument(
            "beta_loss must be frobenius, kullback-leibler, itakura-saito, or a number");
    }
}

void regularization_terms(const MatrixXd& X, double alpha, double alpha_W, double alpha_H, double l1_ratio,
                          double& l1_w, double& l1_h, double& l2_w, double& l2_h) {
    if (l1_ratio < 0.0 || l1_ratio > 1.0) {
        throw std::invalid_argument("l1_ratio must be between 0 and 1");
    }
    if (alpha_W < 0.0 || alpha < 0.0 || (alpha_H >= 0.0 && alpha_H < 0.0)) {
        throw std::invalid_argument("alpha, alpha_W, and alpha_H must be non-negative");
    }
    const double alpha_w = alpha_W + alpha;
    const double alpha_h = alpha_H < 0.0 ? alpha_w : alpha_H;
    const double n_features = static_cast<double>(X.cols());
    const double n_samples = static_cast<double>(X.rows());
    l1_w = n_features * alpha_w * l1_ratio;
    l1_h = n_samples * alpha_h * l1_ratio;
    l2_w = n_features * alpha_w * (1.0 - l1_ratio);
    l2_h = n_samples * alpha_h * (1.0 - l1_ratio);
}

double nmf_gamma(double beta) {
    if (beta < 1.0) {
        return 1.0 / (2.0 - beta);
    }
    if (beta > 2.0) {
        return 1.0 / (beta - 1.0);
    }
    return 1.0;
}

std::pair<MatrixXd, MatrixXd> initialize_nmf(const MatrixXd& X, int n_components, const std::string& init,
                                             int random_state) {
    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    if (n_components > std::min(samples, features) && !init.empty() && init != "random") {
        throw std::invalid_argument("nndsvd initialization requires n_components <= min(n_samples, n_features)");
    }
    std::string method = init;
    if (method.empty()) {
        method = n_components <= std::min(samples, features) ? "nndsvda" : "random";
    }
    lapack_detail::NumpyStream stream = make_stream(random_state);
    const double average = std::sqrt(std::max(matrix_mean(X), 0.0) / static_cast<double>(n_components));
    if (method == "random") {
        MatrixXd W(samples, n_components);
        MatrixXd H(n_components, features);
        for (int row = 0; row < n_components; ++row) {
            for (int column = 0; column < features; ++column) {
                H(row, column) = std::abs(average * stream.standard_normal());
            }
        }
        for (int row = 0; row < samples; ++row) {
            for (int column = 0; column < n_components; ++column) {
                W(row, column) = std::abs(average * stream.standard_normal());
            }
        }
        return {W, H};
    }
    if (method != "nndsvd" && method != "nndsvda" && method != "nndsvdar") {
        throw std::invalid_argument("init must be random, nndsvd, nndsvda, nndsvdar, or empty");
    }
    Eigen::BDCSVD<MatrixXd> svd(X, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int rank = std::min(n_components, static_cast<int>(svd.singularValues().size()));
    MatrixXd W = MatrixXd::Zero(samples, n_components);
    MatrixXd H = MatrixXd::Zero(n_components, features);
    if (rank > 0) {
        W.col(0) = std::sqrt(svd.singularValues()(0)) * svd.matrixU().col(0).cwiseAbs();
        H.row(0) = std::sqrt(svd.singularValues()(0)) * svd.matrixV().col(0).cwiseAbs().transpose();
    }
    for (int component = 1; component < rank; ++component) {
        const VectorXd x = svd.matrixU().col(component);
        const VectorXd y = svd.matrixV().col(component);
        const VectorXd x_pos = x.cwiseMax(0.0);
        const VectorXd y_pos = y.cwiseMax(0.0);
        const VectorXd x_neg = (-x).cwiseMax(0.0);
        const VectorXd y_neg = (-y).cwiseMax(0.0);
        const double x_pos_norm = x_pos.norm();
        const double y_pos_norm = y_pos.norm();
        const double x_neg_norm = x_neg.norm();
        const double y_neg_norm = y_neg.norm();
        const double positive_mass = x_pos_norm * y_pos_norm;
        const double negative_mass = x_neg_norm * y_neg_norm;
        VectorXd u;
        VectorXd v;
        double sigma = 0.0;
        if (positive_mass > negative_mass && x_pos_norm > 0.0 && y_pos_norm > 0.0) {
            u = x_pos / x_pos_norm;
            v = y_pos / y_pos_norm;
            sigma = positive_mass;
        } else if (x_neg_norm > 0.0 && y_neg_norm > 0.0) {
            u = x_neg / x_neg_norm;
            v = y_neg / y_neg_norm;
            sigma = negative_mass;
        } else {
            continue;
        }
        const double scale = std::sqrt(std::max(svd.singularValues()(component) * sigma, 0.0));
        W.col(component) = scale * u;
        H.row(component) = (scale * v).transpose();
    }
    for (int row = 0; row < W.rows(); ++row) {
        for (int column = 0; column < W.cols(); ++column) {
            if (W(row, column) < 1e-6) {
                W(row, column) = 0.0;
            }
        }
    }
    for (int row = 0; row < H.rows(); ++row) {
        for (int column = 0; column < H.cols(); ++column) {
            if (H(row, column) < 1e-6) {
                H(row, column) = 0.0;
            }
        }
    }
    const double fill = matrix_mean(X);
    if (method == "nndsvda") {
        for (int row = 0; row < W.rows(); ++row) {
            for (int column = 0; column < W.cols(); ++column) {
                if (W(row, column) == 0.0) {
                    W(row, column) = fill;
                }
            }
        }
        for (int row = 0; row < H.rows(); ++row) {
            for (int column = 0; column < H.cols(); ++column) {
                if (H(row, column) == 0.0) {
                    H(row, column) = fill;
                }
            }
        }
    } else if (method == "nndsvdar") {
        for (int row = 0; row < W.rows(); ++row) {
            for (int column = 0; column < W.cols(); ++column) {
                if (W(row, column) == 0.0) {
                    W(row, column) = std::abs(fill * stream.standard_normal() / 100.0);
                }
            }
        }
        for (int row = 0; row < H.rows(); ++row) {
            for (int column = 0; column < H.cols(); ++column) {
                if (H(row, column) == 0.0) {
                    H(row, column) = std::abs(fill * stream.standard_normal() / 100.0);
                }
            }
        }
    }
    return {W, H};
}

double coordinate_violation(MatrixXd& factor, const MatrixXd& other, const MatrixXd& data, double l1, double l2,
                            bool shuffle, lapack_detail::NumpyStream& stream) {
    const int components = static_cast<int>(other.cols());
    MatrixXd gram = other.transpose() * other;
    if (l2 != 0.0) {
        gram.diagonal().array() += l2;
    }
    MatrixXd cross = data * other;
    if (l1 != 0.0) {
        cross.array() -= l1;
    }
    std::vector<int> order(static_cast<size_t>(components));
    std::iota(order.begin(), order.end(), 0);
    if (shuffle) {
        numpy_shuffle(order, stream);
    }
    double violation = 0.0;
    for (int row = 0; row < factor.rows(); ++row) {
        for (int slot = 0; slot < components; ++slot) {
            const int component = order[static_cast<size_t>(slot)];
            double gradient = -cross(row, component);
            for (int other_component = 0; other_component < components; ++other_component) {
                gradient += gram(component, other_component) * factor(row, other_component);
            }
            const double projected = factor(row, component) == 0.0 ? std::min(0.0, gradient) : gradient;
            violation += std::abs(projected);
            const double hessian = gram(component, component);
            if (projected != 0.0 && hessian != 0.0) {
                factor(row, component) = std::max(factor(row, component) - gradient / hessian, 0.0);
            }
        }
    }
    return violation;
}

MatrixXd safe_power(const MatrixXd& values, double exponent) {
    MatrixXd powered = values;
    for (int row = 0; row < powered.rows(); ++row) {
        for (int column = 0; column < powered.cols(); ++column) {
            double value = powered(row, column);
            if (exponent < 0.0) {
                value = std::max(value, kNmfEps);
            }
            powered(row, column) = std::pow(value, exponent);
        }
    }
    return powered;
}

void multiplicative_w(const MatrixXd& X, MatrixXd& W, const MatrixXd& H, double beta, double l1, double l2,
                      double gamma) {
    MatrixXd numerator;
    MatrixXd denominator;
    if (beta == 2.0) {
        numerator = X * H.transpose();
        denominator = W * (H * H.transpose());
    } else {
        MatrixXd product = W * H;
        MatrixXd weighted = product;
        if (beta - 2.0 < 0.0) {
            weighted = weighted.cwiseMax(kNmfEps);
        }
        if (beta == 1.0) {
            weighted = X.cwiseQuotient(weighted.cwiseMax(kNmfEps));
        } else if (beta == 0.0) {
            weighted = safe_power(weighted, -2.0).cwiseProduct(X);
        } else {
            weighted = safe_power(weighted, beta - 2.0).cwiseProduct(X);
        }
        numerator = weighted * H.transpose();
        if (beta == 1.0) {
            VectorXd sums = VectorXd::Zero(H.rows());
            for (int row = 0; row < H.rows(); ++row) {
                sums(row) = H.row(row).sum();
            }
            denominator = MatrixXd::Zero(W.rows(), W.cols());
            for (int row = 0; row < W.rows(); ++row) {
                denominator.row(row) = sums.transpose();
            }
        } else {
            MatrixXd powered = product;
            if (beta - 1.0 < 0.0) {
                powered = powered.cwiseMax(kNmfEps);
            }
            powered = safe_power(powered, beta - 1.0);
            denominator = powered * H.transpose();
        }
    }
    if (l1 > 0.0) {
        denominator.array() += l1;
    }
    if (l2 > 0.0) {
        denominator += l2 * W;
    }
    denominator = denominator.cwiseMax(kNmfEps);
    MatrixXd delta = numerator.cwiseQuotient(denominator);
    if (gamma != 1.0) {
        delta = safe_power(delta, gamma);
    }
    W = W.cwiseProduct(delta).cwiseMax(0.0);
}

void multiplicative_h(const MatrixXd& X, const MatrixXd& W, MatrixXd& H, double beta, double l1, double l2,
                      double gamma, MatrixXd* numerator_state, MatrixXd* denominator_state, double rho) {
    MatrixXd numerator;
    MatrixXd denominator;
    if (beta == 2.0) {
        numerator = W.transpose() * X;
        denominator = (W.transpose() * W) * H;
    } else {
        MatrixXd product = W * H;
        MatrixXd weighted = product;
        if (beta - 2.0 < 0.0) {
            weighted = weighted.cwiseMax(kNmfEps);
        }
        if (beta == 1.0) {
            weighted = X.cwiseQuotient(weighted.cwiseMax(kNmfEps));
        } else if (beta == 0.0) {
            weighted = safe_power(weighted, -2.0).cwiseProduct(X);
        } else {
            weighted = safe_power(weighted, beta - 2.0).cwiseProduct(X);
        }
        numerator = W.transpose() * weighted;
        if (beta == 1.0) {
            VectorXd sums = VectorXd::Zero(W.cols());
            for (int column = 0; column < W.cols(); ++column) {
                sums(column) = W.col(column).sum();
                if (sums(column) == 0.0) {
                    sums(column) = 1.0;
                }
            }
            denominator = MatrixXd::Zero(H.rows(), H.cols());
            for (int column = 0; column < H.cols(); ++column) {
                denominator.col(column) = sums;
            }
        } else {
            MatrixXd powered = product;
            if (beta - 1.0 < 0.0) {
                powered = powered.cwiseMax(kNmfEps);
            }
            powered = safe_power(powered, beta - 1.0);
            denominator = W.transpose() * powered;
        }
    }
    if (l1 > 0.0) {
        denominator.array() += l1;
    }
    if (l2 > 0.0) {
        denominator += l2 * H;
    }
    denominator = denominator.cwiseMax(kNmfEps);
    if (numerator_state != nullptr && denominator_state != nullptr) {
        MatrixXd scaled = H;
        if (gamma != 1.0) {
            scaled = safe_power(H, 1.0 / gamma);
        }
        numerator = numerator.cwiseProduct(scaled);
        *numerator_state *= rho;
        *denominator_state *= rho;
        *numerator_state += numerator;
        *denominator_state += denominator;
        H = numerator_state->cwiseQuotient(denominator_state->cwiseMax(kNmfEps));
        if (gamma != 1.0) {
            H = safe_power(H, gamma);
        }
    } else {
        MatrixXd delta = numerator.cwiseQuotient(denominator);
        if (gamma != 1.0) {
            delta = safe_power(delta, gamma);
        }
        H = H.cwiseProduct(delta);
    }
    H = H.cwiseMax(0.0);
}

double beta_divergence(const MatrixXd& X, const MatrixXd& W, const MatrixXd& H, double beta) {
    const MatrixXd product = (W * H).cwiseMax(kNmfEps);
    if (beta == 2.0) {
        return 0.5 * (X - product).squaredNorm();
    }
    double total = 0.0;
    for (int row = 0; row < X.rows(); ++row) {
        for (int column = 0; column < X.cols(); ++column) {
            const double observed = X(row, column);
            const double predicted = product(row, column);
            if (beta == 1.0) {
                if (observed > 0.0) {
                    total += observed * std::log(observed / predicted) - observed + predicted;
                } else {
                    total += predicted;
                }
            } else if (beta == 0.0) {
                total += observed / predicted - std::log(observed / predicted) - 1.0;
            } else {
                total += (std::pow(observed, beta) + (beta - 1.0) * std::pow(predicted, beta) -
                          beta * observed * std::pow(predicted, beta - 1.0)) /
                         (beta * (beta - 1.0));
            }
        }
    }
    return total;
}

struct NmfFit {
    MatrixXd W;
    MatrixXd H;
    int n_iter = 0;
};

NmfFit fit_nmf(const MatrixXd& X, MatrixXd W, MatrixXd H, double beta, double tol, int max_iter, double l1_w,
               double l1_h, double l2_w, double l2_h, bool update_h, const std::string& solver, bool shuffle,
               int random_state) {
    if (solver != "cd" && solver != "mu") {
        throw std::invalid_argument("solver must be 'cd' or 'mu'");
    }
    if (solver == "cd" && beta != 2.0) {
        throw std::invalid_argument("Coordinate descent supports only frobenius beta_loss");
    }
    lapack_detail::NumpyStream stream = make_stream(random_state);
    const double gamma = nmf_gamma(beta);
    int iteration = 0;
    if (solver == "cd") {
        MatrixXd hidden = H.transpose();
        double initial = 0.0;
        for (iteration = 1; iteration <= max_iter; ++iteration) {
            double violation = coordinate_violation(W, hidden, X, l1_w, l2_w, shuffle, stream);
            if (update_h) {
                violation += coordinate_violation(hidden, W, X.transpose(), l1_h, l2_h, shuffle, stream);
            }
            if (iteration == 1) {
                initial = violation;
            }
            if (initial == 0.0 || violation / initial <= tol) {
                break;
            }
        }
        H = hidden.transpose();
    } else {
        double previous = std::numeric_limits<double>::infinity();
        for (iteration = 1; iteration <= max_iter; ++iteration) {
            multiplicative_w(X, W, H, beta, l1_w, l2_w, gamma);
            if (update_h) {
                multiplicative_h(X, W, H, beta, l1_h, l2_h, gamma, nullptr, nullptr, 1.0);
            }
            if (tol > 0.0 && iteration % 10 == 0) {
                const double error = beta_divergence(X, W, H, beta);
                if (std::isfinite(previous) && (previous - error) / std::max(error, kNmfEps) <= tol) {
                    break;
                }
                previous = error;
            }
        }
    }
    return {W, H, iteration};
}

double digamma(double value) {
    if (value <= 1e-6) {
        return -0.5772156649015328606 - 1.0 / value;
    }
    double result = 0.0;
    while (value < 6.0) {
        result -= 1.0 / value;
        value += 1.0;
    }
    double remainder = 1.0 / value;
    result += std::log(value) - 0.5 * remainder;
    remainder *= remainder;
    result -= remainder * ((1.0 / 12.0) - remainder * ((1.0 / 120.0) - remainder * (1.0 / 252.0)));
    return result;
}

double gamma_draw(lapack_detail::NumpyStream& stream, double shape, double scale) {
    if (shape < 1.0) {
        return gamma_draw(stream, shape + 1.0, 1.0) * std::pow(stream.random(), 1.0 / shape) * scale;
    }
    const double d = shape - 1.0 / 3.0;
    const double c = 1.0 / std::sqrt(9.0 * d);
    while (true) {
        const double x = stream.standard_normal();
        double v = 1.0 + c * x;
        if (v <= 0.0) {
            continue;
        }
        v = v * v * v;
        const double uniform = stream.random();
        const double x2 = x * x;
        if (uniform < 1.0 - 0.0331 * x2 * x2 || std::log(uniform) < 0.5 * x2 + d * (1.0 - v + std::log(v))) {
            return d * v * scale;
        }
    }
}

MatrixXd dirichlet_expectation(const MatrixXd& concentration) {
    MatrixXd expectation(concentration.rows(), concentration.cols());
    for (int row = 0; row < concentration.rows(); ++row) {
        double total = 0.0;
        for (int column = 0; column < concentration.cols(); ++column) {
            total += concentration(row, column);
        }
        const double center = digamma(total);
        for (int column = 0; column < concentration.cols(); ++column) {
            expectation(row, column) = digamma(concentration(row, column)) - center;
        }
    }
    return expectation;
}

double mean_abs_change(const VectorXd& previous, const VectorXd& current) {
    if (previous.size() == 0) {
        return 0.0;
    }
    return (previous - current).cwiseAbs().sum() / static_cast<double>(previous.size());
}

} // namespace

SparsePCA::SparsePCA(int n_components, double alpha, int max_iter, double tol, double ridge_alpha,
                     const std::string& method, int random_state, bool has_U_init, const MatrixXd& U_init,
                     bool has_V_init, const MatrixXd& V_init)
    : n_components_(n_components), alpha_(alpha), max_iter_(max_iter), tol_(tol), ridge_alpha_(ridge_alpha),
      method_(method), random_state_(random_state), has_U_init_(has_U_init), U_init_(U_init),
      has_V_init_(has_V_init), V_init_(V_init), fitted_(false) {}

Estimator& SparsePCA::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    require_sparse_method(method_);
    if (alpha_ < 0.0 || ridge_alpha_ < 0.0 || tol_ < 0.0 || max_iter_ < 0) {
        throw std::invalid_argument("alpha, ridge_alpha, tol, and max_iter must be non-negative");
    }
    mean_ = column_mean(X);
    const MatrixXd centered = center_rows(X, mean_);
    int components = n_components_ > 0 ? n_components_ : static_cast<int>(X.cols());
    const MatrixXd* code_init = nullptr;
    const MatrixXd* dict_init = nullptr;
    MatrixXd code_storage;
    MatrixXd dict_storage;
    if (has_U_init_ && has_V_init_) {
        dict_storage = U_init_.transpose();
        code_storage = V_init_.transpose();
        dict_init = &dict_storage;
        code_init = &code_storage;
    }
    const DictLearningResult learned =
        dict_learning(centered.transpose(), components, alpha_, max_iter_, tol_, "lasso_" + method_, 1000,
                      random_state_, false, false, code_init, dict_init);
    MatrixXd code = learned.code;
    MatrixXd dictionary = learned.dictionary;
    flip_left_signs(code, dictionary);
    components_ = code.transpose();
    normalize_component_rows(components_);
    n_iter_ = learned.n_iter;
    fitted_ = true;
    return *this;
}

MatrixXd SparsePCA::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SparsePCA must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return ridge_codes(components_, center_rows(X, mean_), ridge_alpha_);
}

MatrixXd SparsePCA::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SparsePCA must be fitted before inverse_transform");
    }
    if (X.cols() != components_.rows()) {
        throw std::invalid_argument("X must have the same number of components as training data");
    }
    return (X * components_).rowwise() + mean_.transpose();
}

MatrixXd SparsePCA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SparsePCA::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"alpha", std::to_string(alpha_)},
            {"max_iter", std::to_string(max_iter_)},
            {"tol", std::to_string(tol_)},
            {"ridge_alpha", std::to_string(ridge_alpha_)},
            {"method", method_},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& SparsePCA::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    ridge_alpha_ = utils::get_param_double(params, "ridge_alpha", ridge_alpha_);
    method_ = utils::get_param_string(params, "method", method_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

const MatrixXd& SparsePCA::components() const {
    if (!fitted_) {
        throw std::runtime_error("SparsePCA must be fitted before accessing components");
    }
    return components_;
}

MiniBatchSparsePCA::MiniBatchSparsePCA(int n_components, double alpha, int max_iter, int batch_size, double tol,
                                       int random_state, double ridge_alpha, const std::string& method, bool shuffle,
                                       int max_no_improvement)
    : n_components_(n_components), alpha_(alpha), max_iter_(max_iter), batch_size_(batch_size), tol_(tol),
      random_state_(random_state), ridge_alpha_(ridge_alpha), method_(method), shuffle_(shuffle),
      max_no_improvement_(max_no_improvement), fitted_(false) {}

Estimator& MiniBatchSparsePCA::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    require_sparse_method(method_);
    mean_ = column_mean(X);
    const MatrixXd centered = center_rows(X, mean_);
    const int components = n_components_ > 0 ? n_components_ : static_cast<int>(X.cols());
    MiniBatchDictionaryLearning learner(components, alpha_, max_iter_, batch_size_, tol_, random_state_, method_,
                                        "lasso_" + method_, -1, alpha_, false, false, false, 1000, shuffle_,
                                        max_no_improvement_);
    learner.fit(centered.transpose(), VectorXd());
    components_ = learner.transform(centered.transpose()).transpose();
    normalize_component_rows(components_);
    n_iter_ = learner.n_iter();
    fitted_ = true;
    return *this;
}

MatrixXd MiniBatchSparsePCA::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchSparsePCA must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return ridge_codes(components_, center_rows(X, mean_), ridge_alpha_);
}

MatrixXd MiniBatchSparsePCA::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchSparsePCA must be fitted before inverse_transform");
    }
    if (X.cols() != components_.rows()) {
        throw std::invalid_argument("X must have the same number of components as training data");
    }
    return (X * components_).rowwise() + mean_.transpose();
}

MatrixXd MiniBatchSparsePCA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params MiniBatchSparsePCA::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"alpha", std::to_string(alpha_)},
            {"max_iter", std::to_string(max_iter_)},
            {"batch_size", std::to_string(batch_size_)},
            {"tol", std::to_string(tol_)},
            {"random_state", std::to_string(random_state_)},
            {"ridge_alpha", std::to_string(ridge_alpha_)},
            {"method", method_},
            {"shuffle", shuffle_ ? "true" : "false"},
            {"max_no_improvement", std::to_string(max_no_improvement_)}};
}

Estimator& MiniBatchSparsePCA::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    batch_size_ = utils::get_param_int(params, "batch_size", batch_size_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    ridge_alpha_ = utils::get_param_double(params, "ridge_alpha", ridge_alpha_);
    method_ = utils::get_param_string(params, "method", method_);
    shuffle_ = utils::get_param_bool(params, "shuffle", shuffle_);
    max_no_improvement_ = utils::get_param_int(params, "max_no_improvement", max_no_improvement_);
    return *this;
}

const MatrixXd& MiniBatchSparsePCA::components() const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchSparsePCA must be fitted before accessing components");
    }
    return components_;
}

NMF::NMF(int n_components, int max_iter, double tol, double alpha, int random_state, const std::string& init,
         const std::string& solver, const std::string& beta_loss, double alpha_W, double alpha_H, double l1_ratio,
         bool shuffle)
    : n_components_(n_components), max_iter_(max_iter), tol_(tol), alpha_(alpha), random_state_(random_state),
      init_(init), solver_(solver), beta_loss_(beta_loss), alpha_W_(alpha_W), alpha_H_(alpha_H), l1_ratio_(l1_ratio),
      shuffle_(shuffle), fitted_(false) {}

namespace {

void store_nmf_fit(MatrixXd& W_out, MatrixXd& H_out, int& n_iter_out, double& error_out, bool& fitted_out,
                   const MatrixXd& X, MatrixXd W, MatrixXd H, double beta, double tol, int max_iter, double l1_w,
                   double l1_h, double l2_w, double l2_h, const std::string& solver, bool shuffle, int random_state) {
    const NmfFit fitted = fit_nmf(X, std::move(W), std::move(H), beta, tol, max_iter, l1_w, l1_h, l2_w, l2_h, true,
                                  solver, shuffle, random_state);
    W_out = fitted.W;
    H_out = fitted.H;
    n_iter_out = fitted.n_iter;
    error_out = std::sqrt(std::max(2.0 * beta_divergence(X, W_out, H_out, beta), 0.0));
    fitted_out = true;
}

}  // namespace

Estimator& NMF::fit(const MatrixXd& X, const VectorXd&) {
    check_nonnegative(X, "X");
    if (init_ == "custom") {
        throw std::invalid_argument("init='custom' requires initial W and H");
    }
    if (n_components_ <= 0 || max_iter_ <= 0 || tol_ < 0.0) {
        throw std::invalid_argument("n_components and max_iter must be positive and tol must be non-negative");
    }
    const double beta = beta_loss_value(beta_loss_);
    double l1_w = 0.0, l1_h = 0.0, l2_w = 0.0, l2_h = 0.0;
    regularization_terms(X, alpha_, alpha_W_, alpha_H_, l1_ratio_, l1_w, l1_h, l2_w, l2_h);
    const auto initial = initialize_nmf(X, n_components_, init_, random_state_);
    store_nmf_fit(W_, components_, n_iter_, reconstruction_err_, fitted_, X, initial.first, initial.second, beta,
                  tol_, max_iter_, l1_w, l1_h, l2_w, l2_h, solver_, shuffle_, random_state_);
    return *this;
}

Estimator& NMF::fit(const MatrixXd& X, const VectorXd& y, const MatrixXd& W, const MatrixXd& H) {
    if (init_ != "custom") {
        return fit(X, y);
    }
    check_nonnegative(X, "X");
    check_nonnegative(W, "W");
    check_nonnegative(H, "H");
    if (n_components_ <= 0 || max_iter_ <= 0 || tol_ < 0.0) {
        throw std::invalid_argument("n_components and max_iter must be positive and tol must be non-negative");
    }
    if (W.rows() != X.rows() || W.cols() != n_components_ || H.rows() != n_components_ || H.cols() != X.cols()) {
        throw std::invalid_argument("W must have shape (n_samples, n_components) and H (n_components, n_features)");
    }
    const double beta = beta_loss_value(beta_loss_);
    double l1_w = 0.0, l1_h = 0.0, l2_w = 0.0, l2_h = 0.0;
    regularization_terms(X, alpha_, alpha_W_, alpha_H_, l1_ratio_, l1_w, l1_h, l2_w, l2_h);
    store_nmf_fit(W_, components_, n_iter_, reconstruction_err_, fitted_, X, W, H, beta, tol_, max_iter_, l1_w, l1_h,
                  l2_w, l2_h, solver_, shuffle_, random_state_);
    return *this;
}

MatrixXd NMF::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("NMF must be fitted before transform");
    }
    check_nonnegative(X, "X");
    if (X.cols() != components_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const double beta = beta_loss_value(beta_loss_);
    double l1_w = 0.0, l1_h = 0.0, l2_w = 0.0, l2_h = 0.0;
    regularization_terms(X, alpha_, alpha_W_, alpha_H_, l1_ratio_, l1_w, l1_h, l2_w, l2_h);
    const auto initial = initialize_nmf(X, static_cast<int>(components_.rows()), init_, random_state_);
    return fit_nmf(X, initial.first, components_, beta, tol_, max_iter_, l1_w, l1_h, l2_w, l2_h, false, solver_,
                   shuffle_, random_state_)
        .W;
}

MatrixXd NMF::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("NMF must be fitted before inverse_transform");
    }
    if (X.cols() != components_.rows()) {
        throw std::invalid_argument("X must have the same number of components as training data");
    }
    return X * components_;
}

MatrixXd NMF::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return W_;
}

Params NMF::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"max_iter", std::to_string(max_iter_)},
            {"tol", std::to_string(tol_)},
            {"alpha", std::to_string(alpha_)},
            {"random_state", std::to_string(random_state_)},
            {"init", init_},
            {"solver", solver_},
            {"beta_loss", beta_loss_},
            {"alpha_W", std::to_string(alpha_W_)},
            {"alpha_H", std::to_string(alpha_H_)},
            {"l1_ratio", std::to_string(l1_ratio_)},
            {"shuffle", shuffle_ ? "true" : "false"}};
}

Estimator& NMF::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    init_ = utils::get_param_string(params, "init", init_);
    solver_ = utils::get_param_string(params, "solver", solver_);
    beta_loss_ = utils::get_param_string(params, "beta_loss", beta_loss_);
    alpha_W_ = utils::get_param_double(params, "alpha_W", alpha_W_);
    alpha_H_ = utils::get_param_double(params, "alpha_H", alpha_H_);
    l1_ratio_ = utils::get_param_double(params, "l1_ratio", l1_ratio_);
    shuffle_ = utils::get_param_bool(params, "shuffle", shuffle_);
    return *this;
}

const MatrixXd& NMF::components() const {
    if (!fitted_) {
        throw std::runtime_error("NMF must be fitted before accessing components");
    }
    return components_;
}

MiniBatchNMF::MiniBatchNMF(int n_components, int max_iter, int batch_size, double tol, double alpha, int random_state,
                           const std::string& init, const std::string& beta_loss, double alpha_W, double alpha_H,
                           double l1_ratio, double forget_factor, bool fresh_restarts, int fresh_restarts_max_iter,
                           int max_no_improvement, int transform_max_iter)
    : n_components_(n_components), max_iter_(max_iter), batch_size_(batch_size), tol_(tol), alpha_(alpha),
      random_state_(random_state), init_(init), beta_loss_(beta_loss), alpha_W_(alpha_W), alpha_H_(alpha_H),
      l1_ratio_(l1_ratio), forget_factor_(forget_factor), fresh_restarts_(fresh_restarts),
      fresh_restarts_max_iter_(fresh_restarts_max_iter), max_no_improvement_(max_no_improvement),
      transform_max_iter_(transform_max_iter), fitted_(false), started_(false) {}

void MiniBatchNMF::initialize_factors(const MatrixXd& X, const MatrixXd* W, const MatrixXd* H) {
    if (init_ == "custom") {
        if (W == nullptr || H == nullptr) {
            throw std::invalid_argument("init='custom' requires initial W and H");
        }
        check_nonnegative(*W, "W");
        check_nonnegative(*H, "H");
        if (n_components_ <= 0) {
            throw std::invalid_argument("n_components must be positive");
        }
        if (W->rows() != X.rows() || W->cols() != n_components_ || H->rows() != n_components_ || H->cols() != X.cols()) {
            throw std::invalid_argument("W must have shape (n_samples, n_components) and H (n_components, n_features)");
        }
        components_ = *H;
        W_ = *W;
    } else {
        const auto initial = initialize_nmf(X, n_components_, init_, random_state_);
        components_ = initial.second;
        W_ = initial.first;
    }
    numerator_ = components_;
    denominator_ = MatrixXd::Ones(components_.rows(), components_.cols());
    n_steps_ = 0;
    started_ = true;
}

double MiniBatchNMF::minibatch_step(const MatrixXd& X, MatrixXd& W_batch, bool update_H) {
    const double beta = beta_loss_value(beta_loss_);
    double l1_w = 0.0, l1_h = 0.0, l2_w = 0.0, l2_h = 0.0;
    regularization_terms(X, alpha_, alpha_W_, alpha_H_, l1_ratio_, l1_w, l1_h, l2_w, l2_h);
    const double gamma = nmf_gamma(beta);
    if (fresh_restarts_ || W_batch.size() == 0) {
        const int passes = fresh_restarts_max_iter_;
        const double average = std::sqrt(std::max(matrix_mean(X), 0.0) / static_cast<double>(components_.rows()));
        W_batch = MatrixXd::Constant(X.rows(), components_.rows(), average);
        MatrixXd buffer = W_batch;
        for (int pass = 0; pass < passes; ++pass) {
            multiplicative_w(X, W_batch, components_, beta, l1_w, l2_w, gamma);
            const double change = (W_batch - buffer).norm() / std::max(W_batch.norm(), kNmfEps);
            buffer = W_batch;
            if (tol_ > 0.0 && change <= tol_) {
                break;
            }
        }
    } else {
        multiplicative_w(X, W_batch, components_, beta, l1_w, l2_w, gamma);
    }
    if (beta < 1.0) {
        for (int row = 0; row < W_batch.rows(); ++row) {
            for (int column = 0; column < W_batch.cols(); ++column) {
                if (W_batch(row, column) < std::numeric_limits<double>::epsilon()) {
                    W_batch(row, column) = 0.0;
                }
            }
        }
    }
    if (update_H) {
        multiplicative_h(X, W_batch, components_, beta, l1_h, l2_h, gamma, &numerator_, &denominator_, rho_);
        if (beta <= 1.0) {
            for (int row = 0; row < components_.rows(); ++row) {
                for (int column = 0; column < components_.cols(); ++column) {
                    if (components_(row, column) < std::numeric_limits<double>::epsilon()) {
                        components_(row, column) = 0.0;
                    }
                }
            }
        }
    }
    return beta_divergence(X, W_batch, components_, beta) / static_cast<double>(std::max<Eigen::Index>(X.rows(), 1));
}

Estimator& MiniBatchNMF::partial_fit(const MatrixXd& X, const VectorXd& y, const MatrixXd& W, const MatrixXd& H) {
    if (init_ != "custom" || started_) {
        return partial_fit(X, y);
    }
    check_nonnegative(X, "X");
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }
    initialize_factors(X, &W, &H);
    W_.resize(0, 0);
    const int nominal = std::min(batch_size_, static_cast<int>(X.rows()));
    rho_ = std::pow(forget_factor_, static_cast<double>(nominal) / static_cast<double>(std::max<Eigen::Index>(X.rows(), 1)));
    rho_ready_ = true;
    MatrixXd empty;
    minibatch_step(X, empty, true);
    ++n_steps_;
    fitted_ = true;
    return *this;
}

Estimator& MiniBatchNMF::partial_fit(const MatrixXd& X, const VectorXd&) {
    check_nonnegative(X, "X");
    if (!started_) {
        if (init_ == "custom") {
            throw std::invalid_argument("init='custom' requires initial W and H");
        }
        if (n_components_ <= 0) {
            throw std::invalid_argument("n_components must be positive");
        }
        initialize_factors(X);
        W_.resize(0, 0);
        const int nominal = std::min(batch_size_, static_cast<int>(X.rows()));
        rho_ = std::pow(forget_factor_, static_cast<double>(nominal) / static_cast<double>(std::max<Eigen::Index>(X.rows(), 1)));
        rho_ready_ = true;
    }
    if (X.cols() != components_.cols()) {
        throw std::invalid_argument("X must have the same number of features as the model");
    }
    MatrixXd empty;
    minibatch_step(X, empty, true);
    ++n_steps_;
    fitted_ = true;
    return *this;
}

Estimator& MiniBatchNMF::fit(const MatrixXd& X, const VectorXd&) {
    check_nonnegative(X, "X");
    if (n_components_ <= 0 || max_iter_ <= 0 || batch_size_ <= 0) {
        throw std::invalid_argument("n_components, max_iter, and batch_size must be positive");
    }
    if (init_ == "custom") {
        throw std::invalid_argument("init='custom' requires initial W and H");
    }
    initialize_factors(X);
    return finish_fit(X);
}

Estimator& MiniBatchNMF::fit(const MatrixXd& X, const VectorXd&, const MatrixXd& W, const MatrixXd& H) {
    if (init_ != "custom") {
        return fit(X, VectorXd());
    }
    check_nonnegative(X, "X");
    if (n_components_ <= 0 || max_iter_ <= 0 || batch_size_ <= 0) {
        throw std::invalid_argument("n_components, max_iter, and batch_size must be positive");
    }
    initialize_factors(X, &W, &H);
    return finish_fit(X);
}

Estimator& MiniBatchNMF::finish_fit(const MatrixXd& X) {
    const int samples = static_cast<int>(X.rows());
    const int batch = std::min(batch_size_, samples);
    const double rho = std::pow(forget_factor_, static_cast<double>(batch) / static_cast<double>(samples));
    rho_ = rho;
    rho_ready_ = true;
    const int steps_per_iter = (samples + batch - 1) / batch;
    const int step_budget = max_iter_ * steps_per_iter;
    MatrixXd previous_components = components_;
    double ewa_cost = std::numeric_limits<double>::quiet_NaN();
    double ewa_cost_min = std::numeric_limits<double>::quiet_NaN();
    int no_improvement = 0;
    n_steps_ = 0;
    bool stop = false;
    for (int step = 0; step < step_budget; ++step) {
        const int start = (step % steps_per_iter) * batch;
        const int width = std::min(batch, samples - start);
        MatrixXd batch_x = X.middleRows(start, width);
        MatrixXd batch_w = W_.middleRows(start, width);
        const double beta = beta_loss_value(beta_loss_);
        double l1_w = 0.0, l1_h = 0.0, l2_w = 0.0, l2_h = 0.0;
        regularization_terms(batch_x, alpha_, alpha_W_, alpha_H_, l1_ratio_, l1_w, l1_h, l2_w, l2_h);
        const double gamma = nmf_gamma(beta);
        if (fresh_restarts_) {
            batch_w = MatrixXd::Constant(width, components_.rows(),
                                         std::sqrt(std::max(matrix_mean(batch_x), 0.0) / components_.rows()));
            for (int pass = 0; pass < fresh_restarts_max_iter_; ++pass) {
                multiplicative_w(batch_x, batch_w, components_, beta, l1_w, l2_w, gamma);
            }
        } else {
            multiplicative_w(batch_x, batch_w, components_, beta, l1_w, l2_w, gamma);
        }
        const double batch_cost =
            (beta_divergence(batch_x, batch_w, components_, beta) + l1_w * batch_w.sum() + l1_h * components_.sum() +
             l2_w * batch_w.array().square().sum() + l2_h * components_.array().square().sum()) /
            static_cast<double>(width);
        multiplicative_h(batch_x, batch_w, components_, beta, l1_h, l2_h, gamma, &numerator_, &denominator_, rho);
        W_.middleRows(start, width) = batch_w;
        if (step > 0) {
            const double alpha = std::min(1.0, static_cast<double>(width) / (static_cast<double>(samples) + 1.0));
            if (!std::isfinite(ewa_cost)) {
                ewa_cost = batch_cost;
            } else {
                ewa_cost = ewa_cost * (1.0 - alpha) + batch_cost * alpha;
            }
            const double change =
                (components_ - previous_components).norm() / std::max(components_.norm(), kNmfEps);
            if (tol_ > 0.0 && change <= tol_) {
                stop = true;
            }
            if (!std::isfinite(ewa_cost_min) || ewa_cost < ewa_cost_min) {
                no_improvement = 0;
                ewa_cost_min = ewa_cost;
            } else if (max_no_improvement_ > 0) {
                ++no_improvement;
            }
            if (max_no_improvement_ > 0 && no_improvement >= max_no_improvement_) {
                stop = true;
            }
        }
        previous_components = components_;
        ++n_steps_;
        if (stop) {
            break;
        }
    }
    n_iter_ = static_cast<int>(std::ceil(static_cast<double>(std::max(n_steps_, 1)) / static_cast<double>(steps_per_iter)));
    if (fresh_restarts_) {
        const double beta = beta_loss_value(beta_loss_);
        double l1_w = 0.0, l1_h = 0.0, l2_w = 0.0, l2_h = 0.0;
        regularization_terms(X, alpha_, alpha_W_, alpha_H_, l1_ratio_, l1_w, l1_h, l2_w, l2_h);
        const double gamma = nmf_gamma(beta);
        const double average = std::sqrt(std::max(matrix_mean(X), 0.0) / static_cast<double>(components_.rows()));
        W_ = MatrixXd::Constant(X.rows(), components_.rows(), average);
        MatrixXd buffer = W_;
        const int passes = transform_max_iter_ < 0 ? std::max(max_iter_, 1) : transform_max_iter_;
        for (int pass = 0; pass < passes; ++pass) {
            multiplicative_w(X, W_, components_, beta, l1_w, l2_w, gamma);
            const double change = (W_ - buffer).norm() / std::max(W_.norm(), kNmfEps);
            buffer = W_;
            if (tol_ > 0.0 && change <= tol_) {
                break;
            }
        }
    }
    reconstruction_err_ = std::sqrt(std::max(2.0 * beta_divergence(X, W_, components_, beta_loss_value(beta_loss_)), 0.0));
    fitted_ = true;
    return *this;
}

MatrixXd MiniBatchNMF::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchNMF must be fitted before transform");
    }
    check_nonnegative(X, "X");
    const double beta = beta_loss_value(beta_loss_);
    double l1_w = 0.0, l1_h = 0.0, l2_w = 0.0, l2_h = 0.0;
    regularization_terms(X, alpha_, alpha_W_, alpha_H_, l1_ratio_, l1_w, l1_h, l2_w, l2_h);
    const double gamma = nmf_gamma(beta);
    const double average = std::sqrt(std::max(matrix_mean(X), 0.0) / static_cast<double>(components_.rows()));
    MatrixXd W = MatrixXd::Constant(X.rows(), components_.rows(), average);
    MatrixXd buffer = W;
    const int passes = transform_max_iter_ < 0 ? std::max(max_iter_, 1) : transform_max_iter_;
    for (int pass = 0; pass < passes; ++pass) {
        multiplicative_w(X, W, components_, beta, l1_w, l2_w, gamma);
        const double change = (W - buffer).norm() / std::max(W.norm(), kNmfEps);
        buffer = W;
        if (tol_ > 0.0 && change <= tol_) {
            break;
        }
    }
    return W;
}

MatrixXd MiniBatchNMF::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchNMF must be fitted before inverse_transform");
    }
    if (X.cols() != components_.rows()) {
        throw std::invalid_argument("X must have the same number of components as training data");
    }
    return X * components_;
}

MatrixXd MiniBatchNMF::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return W_;
}

MatrixXd MiniBatchNMF::fit_transform(const MatrixXd& X, const VectorXd& y, const MatrixXd& W, const MatrixXd& H) {
    fit(X, y, W, H);
    return W_;
}

Params MiniBatchNMF::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"max_iter", std::to_string(max_iter_)},
            {"batch_size", std::to_string(batch_size_)},
            {"tol", std::to_string(tol_)},
            {"alpha", std::to_string(alpha_)},
            {"random_state", std::to_string(random_state_)},
            {"init", init_},
            {"beta_loss", beta_loss_},
            {"alpha_W", std::to_string(alpha_W_)},
            {"alpha_H", std::to_string(alpha_H_)},
            {"l1_ratio", std::to_string(l1_ratio_)},
            {"forget_factor", std::to_string(forget_factor_)},
            {"fresh_restarts", fresh_restarts_ ? "true" : "false"},
            {"max_no_improvement", std::to_string(max_no_improvement_)}};
}

Estimator& MiniBatchNMF::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    batch_size_ = utils::get_param_int(params, "batch_size", batch_size_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    init_ = utils::get_param_string(params, "init", init_);
    beta_loss_ = utils::get_param_string(params, "beta_loss", beta_loss_);
    alpha_W_ = utils::get_param_double(params, "alpha_W", alpha_W_);
    alpha_H_ = utils::get_param_double(params, "alpha_H", alpha_H_);
    l1_ratio_ = utils::get_param_double(params, "l1_ratio", l1_ratio_);
    forget_factor_ = utils::get_param_double(params, "forget_factor", forget_factor_);
    fresh_restarts_ = utils::get_param_bool(params, "fresh_restarts", fresh_restarts_);
    max_no_improvement_ = utils::get_param_int(params, "max_no_improvement", max_no_improvement_);
    return *this;
}

const MatrixXd& MiniBatchNMF::components() const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchNMF must be fitted before accessing components");
    }
    return components_;
}

namespace {

MatrixXd split_code(const MatrixXd& code) {
    MatrixXd split(code.rows(), 2 * code.cols());
    split.leftCols(code.cols()) = code.cwiseMax(0.0);
    split.rightCols(code.cols()) = (-code).cwiseMax(0.0);
    return split;
}

MatrixXd initial_dictionary(const MatrixXd& X, int n_components, int random_state, bool has_init, const MatrixXd& dict_init) {
    if (has_init) {
        if (dict_init.rows() != n_components || dict_init.cols() != X.cols()) {
            throw std::invalid_argument("dict_init must have shape (n_components, n_features)");
        }
        return dict_init;
    }
    lapack_detail::NumpyStream stream = make_stream(random_state);
    const int components = std::min(n_components, static_cast<int>(std::min(X.rows(), X.cols())));
    const auto parts = lapack_detail::randomized_svd(X, std::max(components, 1), 4, 10, "auto", stream);
    MatrixXd dictionary = MatrixXd::Zero(n_components, X.cols());
    const int kept = std::min(n_components, static_cast<int>(parts.singular.size()));
    for (int row = 0; row < kept; ++row) {
        dictionary.row(row) = parts.singular(row) * parts.vt.row(row);
    }
    return dictionary;
}

double log_likelihood_terms(double prior, const MatrixXd& distribution, const MatrixXd& expectation, int size) {
    double score = 0.0;
    for (int row = 0; row < distribution.rows(); ++row) {
        double total = 0.0;
        for (int column = 0; column < distribution.cols(); ++column) {
            score += (prior - distribution(row, column)) * expectation(row, column);
            score += std::lgamma(distribution(row, column)) - std::lgamma(prior);
            total += distribution(row, column);
        }
        score += std::lgamma(prior * static_cast<double>(size)) - std::lgamma(total);
    }
    return score;
}

} // namespace

DictionaryLearning::DictionaryLearning(int n_components, double alpha, int max_iter, double tol, int random_state,
                                       const std::string& fit_algorithm, const std::string& transform_algorithm,
                                       int transform_n_nonzero_coefs, double transform_alpha, bool positive_code,
                                       bool positive_dict, bool split_sign, int transform_max_iter, bool has_code_init,
                                       const MatrixXd& code_init, bool has_dict_init, const MatrixXd& dict_init)
    : n_components_(n_components), alpha_(alpha), max_iter_(max_iter), tol_(tol), random_state_(random_state),
      fit_algorithm_(fit_algorithm), transform_algorithm_(transform_algorithm),
      transform_n_nonzero_coefs_(transform_n_nonzero_coefs), transform_alpha_(transform_alpha),
      positive_code_(positive_code), positive_dict_(positive_dict), split_sign_(split_sign),
      transform_max_iter_(transform_max_iter), has_code_init_(has_code_init), code_init_(code_init),
      has_dict_init_(has_dict_init), dict_init_(dict_init), fitted_(false) {}

MatrixXd DictionaryLearning::encode(const MatrixXd& X) const {
    SparseEncodeRequest request;
    request.algorithm = transform_algorithm_;
    request.n_nonzero_coefs = transform_n_nonzero_coefs_;
    request.alpha = transform_alpha_ < 0.0 ? alpha_ : transform_alpha_;
    request.max_iter = transform_max_iter_;
    request.positive = positive_code_;
    MatrixXd code = sparse_encode(X, components_, request);
    return split_sign_ ? split_code(code) : code;
}

Estimator& DictionaryLearning::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (fit_algorithm_ != "lars" && fit_algorithm_ != "cd") {
        throw std::invalid_argument("fit_algorithm must be 'lars' or 'cd'");
    }
    const MatrixXd* code_ptr = has_code_init_ ? &code_init_ : nullptr;
    const MatrixXd* dict_ptr = has_dict_init_ ? &dict_init_ : nullptr;
    const DictLearningResult learned =
        dict_learning(X, n_components_, alpha_, max_iter_, tol_, "lasso_" + fit_algorithm_, transform_max_iter_,
                      random_state_, positive_code_, positive_dict_, code_ptr, dict_ptr);
    components_ = learned.dictionary;
    codes_ = learned.code;
    n_iter_ = learned.n_iter;
    fitted_ = true;
    return *this;
}

MatrixXd DictionaryLearning::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("DictionaryLearning must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != components_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return encode(X);
}

MatrixXd DictionaryLearning::inverse_transform(const MatrixXd& code) const {
    if (!fitted_) {
        throw std::runtime_error("DictionaryLearning must be fitted before inverse_transform");
    }
    validation::check_X(code);
    MatrixXd dense = code;
    int expected = static_cast<int>(components_.rows());
    if (split_sign_) {
        expected *= 2;
        if (code.cols() != expected) {
            throw std::invalid_argument("split code width does not match the dictionary");
        }
        const int half = code.cols() / 2;
        dense = code.leftCols(half) - code.rightCols(half);
    } else if (code.cols() != expected) {
        throw std::invalid_argument("code width does not match the dictionary");
    }
    return dense * components_;
}

MatrixXd DictionaryLearning::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return split_sign_ ? split_code(codes_) : codes_;
}

Params DictionaryLearning::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"alpha", std::to_string(alpha_)},
            {"max_iter", std::to_string(max_iter_)},
            {"tol", std::to_string(tol_)},
            {"random_state", std::to_string(random_state_)},
            {"fit_algorithm", fit_algorithm_},
            {"transform_algorithm", transform_algorithm_},
            {"transform_n_nonzero_coefs", std::to_string(transform_n_nonzero_coefs_)},
            {"transform_alpha", std::to_string(transform_alpha_)},
            {"positive_code", positive_code_ ? "true" : "false"},
            {"positive_dict", positive_dict_ ? "true" : "false"},
            {"split_sign", split_sign_ ? "true" : "false"}};
}

Estimator& DictionaryLearning::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    fit_algorithm_ = utils::get_param_string(params, "fit_algorithm", fit_algorithm_);
    transform_algorithm_ = utils::get_param_string(params, "transform_algorithm", transform_algorithm_);
    transform_n_nonzero_coefs_ = utils::get_param_int(params, "transform_n_nonzero_coefs", transform_n_nonzero_coefs_);
    transform_alpha_ = utils::get_param_double(params, "transform_alpha", transform_alpha_);
    positive_code_ = utils::get_param_bool(params, "positive_code", positive_code_);
    positive_dict_ = utils::get_param_bool(params, "positive_dict", positive_dict_);
    split_sign_ = utils::get_param_bool(params, "split_sign", split_sign_);
    return *this;
}

const MatrixXd& DictionaryLearning::components() const {
    if (!fitted_) {
        throw std::runtime_error("DictionaryLearning must be fitted before accessing components");
    }
    return components_;
}

const MatrixXd& DictionaryLearning::codes() const {
    if (!fitted_) {
        throw std::runtime_error("DictionaryLearning must be fitted before accessing codes");
    }
    return codes_;
}

MiniBatchDictionaryLearning::MiniBatchDictionaryLearning(
    int n_components, double alpha, int max_iter, int batch_size, double tol, int random_state,
    const std::string& fit_algorithm, const std::string& transform_algorithm, int transform_n_nonzero_coefs,
    double transform_alpha, bool positive_code, bool positive_dict, bool split_sign, int transform_max_iter,
    bool shuffle, int max_no_improvement, bool has_dict_init, const MatrixXd& dict_init)
    : n_components_(n_components), alpha_(alpha), max_iter_(max_iter), batch_size_(batch_size), tol_(tol),
      random_state_(random_state), fit_algorithm_(fit_algorithm), transform_algorithm_(transform_algorithm),
      transform_n_nonzero_coefs_(transform_n_nonzero_coefs), transform_alpha_(transform_alpha),
      positive_code_(positive_code), positive_dict_(positive_dict), split_sign_(split_sign),
      transform_max_iter_(transform_max_iter), shuffle_(shuffle), max_no_improvement_(max_no_improvement),
      has_dict_init_(has_dict_init), dict_init_(dict_init), fitted_(false), started_(false) {}

MatrixXd MiniBatchDictionaryLearning::encode(const MatrixXd& X) const {
    SparseEncodeRequest request;
    request.algorithm = transform_algorithm_;
    request.n_nonzero_coefs = transform_n_nonzero_coefs_;
    request.alpha = transform_alpha_ < 0.0 ? alpha_ : transform_alpha_;
    request.max_iter = transform_max_iter_;
    request.positive = positive_code_;
    MatrixXd code = sparse_encode(X, components_, request);
    return split_sign_ ? split_code(code) : code;
}

void MiniBatchDictionaryLearning::ensure_started(const MatrixXd& X) {
    if (started_) {
        return;
    }
    if (fit_algorithm_ != "lars" && fit_algorithm_ != "cd") {
        throw std::invalid_argument("fit_algorithm must be 'lars' or 'cd'");
    }
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }
    components_ = initial_dictionary(X, n_components_, random_state_, has_dict_init_, dict_init_);
    stats_A_ = MatrixXd::Zero(n_components_, n_components_);
    stats_B_ = MatrixXd::Zero(X.cols(), n_components_);
    n_steps_ = 0;
    have_ewa_ = false;
    no_improvement_ = 0;
    started_ = true;
}

double MiniBatchDictionaryLearning::minibatch_step(const MatrixXd& batch) {
    SparseEncodeRequest request;
    request.algorithm = std::string("lasso_") + fit_algorithm_;
    request.alpha = alpha_;
    request.max_iter = transform_max_iter_;
    request.positive = positive_code_;
    MatrixXd code = sparse_encode(batch, components_, request);
    const double batch_size = static_cast<double>(batch.rows());
    const double cost = (0.5 * (batch - code * components_).squaredNorm() + alpha_ * code.cwiseAbs().sum()) / batch_size;
    double theta = 0.0;
    if (n_steps_ < batch.rows() - 1) {
        theta = static_cast<double>(n_steps_ + 1) * batch_size;
    } else {
        theta = batch_size * batch_size + static_cast<double>(n_steps_ + 1 - batch.rows());
    }
    const double beta = (theta + 1.0 - batch_size) / (theta + 1.0);
    stats_A_ *= beta;
    stats_A_ += (code.transpose() * code) / batch_size;
    stats_B_ *= beta;
    stats_B_ += (batch.transpose() * code) / batch_size;
    update_dict_inplace(components_, batch, code, &stats_A_, &stats_B_, random_state_ + n_steps_, positive_dict_);
    return cost;
}

Estimator& MiniBatchDictionaryLearning::partial_fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    ensure_started(X);
    if (X.cols() != components_.cols()) {
        throw std::invalid_argument("X must have the same number of features as the dictionary");
    }
    minibatch_step(X);
    ++n_steps_;
    fitted_ = true;
    return *this;
}

Estimator& MiniBatchDictionaryLearning::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    started_ = false;
    ensure_started(X);
    const int samples = static_cast<int>(X.rows());
    const int batch = std::max(1, std::min(batch_size_, samples));
    MatrixXd shuffled = X;
    if (shuffle_) {
        lapack_detail::NumpyStream stream = make_stream(random_state_);
        std::vector<int> order(static_cast<size_t>(samples));
        std::iota(order.begin(), order.end(), 0);
        numpy_shuffle(order, stream);
        for (int row = 0; row < samples; ++row) {
            shuffled.row(row) = X.row(order[static_cast<size_t>(row)]);
        }
    }
    const int steps_per_epoch = (samples + batch - 1) / batch;
    const int steps = max_iter_ * steps_per_epoch;
    MatrixXd previous = components_;
    n_steps_ = 0;
    have_ewa_ = false;
    no_improvement_ = 0;
    bool have_min = false;
    for (int step = 0; step < steps; ++step) {
        const int start = (step % steps_per_epoch) * batch;
        const int width = std::min(batch, samples - start);
        const MatrixXd slice = shuffled.middleRows(start, width);
        previous = components_;
        const double cost = minibatch_step(slice);
        ++n_steps_;
        const double warmup = std::min(100.0, static_cast<double>(samples) / static_cast<double>(width));
        if (static_cast<double>(n_steps_) <= warmup) {
            continue;
        }
        const double smooth = std::min(static_cast<double>(width) / static_cast<double>(samples + 1), 1.0);
        ewa_cost_ = have_ewa_ ? ewa_cost_ * (1.0 - smooth) + cost * smooth : cost;
        have_ewa_ = true;
        const double dict_diff = (components_ - previous).norm() / static_cast<double>(n_components_);
        if (tol_ > 0.0 && dict_diff <= tol_) {
            break;
        }
        if (!have_min || ewa_cost_ < ewa_cost_min_) {
            ewa_cost_min_ = ewa_cost_;
            no_improvement_ = 0;
            have_min = true;
        } else {
            ++no_improvement_;
        }
        if (max_no_improvement_ >= 0 && no_improvement_ >= max_no_improvement_) {
            break;
        }
    }
    n_iter_ = steps_per_epoch == 0 ? 0 : (n_steps_ + steps_per_epoch - 1) / steps_per_epoch;
    fitted_ = true;
    return *this;
}

MatrixXd MiniBatchDictionaryLearning::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchDictionaryLearning must be fitted before transform");
    }
    validation::check_X(X);
    return encode(X);
}

MatrixXd MiniBatchDictionaryLearning::inverse_transform(const MatrixXd& code) const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchDictionaryLearning must be fitted before inverse_transform");
    }
    MatrixXd dense = code;
    int expected = static_cast<int>(components_.rows());
    if (split_sign_) {
        expected *= 2;
        if (code.cols() != expected) {
            throw std::invalid_argument("split code width does not match the dictionary");
        }
        const int half = code.cols() / 2;
        dense = code.leftCols(half) - code.rightCols(half);
    } else if (code.cols() != expected) {
        throw std::invalid_argument("code width does not match the dictionary");
    }
    return dense * components_;
}

MatrixXd MiniBatchDictionaryLearning::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params MiniBatchDictionaryLearning::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"alpha", std::to_string(alpha_)},
            {"max_iter", std::to_string(max_iter_)},
            {"batch_size", std::to_string(batch_size_)},
            {"tol", std::to_string(tol_)},
            {"random_state", std::to_string(random_state_)},
            {"fit_algorithm", fit_algorithm_},
            {"transform_algorithm", transform_algorithm_},
            {"positive_code", positive_code_ ? "true" : "false"},
            {"positive_dict", positive_dict_ ? "true" : "false"},
            {"shuffle", shuffle_ ? "true" : "false"},
            {"max_no_improvement", std::to_string(max_no_improvement_)}};
}

Estimator& MiniBatchDictionaryLearning::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    batch_size_ = utils::get_param_int(params, "batch_size", batch_size_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    fit_algorithm_ = utils::get_param_string(params, "fit_algorithm", fit_algorithm_);
    transform_algorithm_ = utils::get_param_string(params, "transform_algorithm", transform_algorithm_);
    positive_code_ = utils::get_param_bool(params, "positive_code", positive_code_);
    positive_dict_ = utils::get_param_bool(params, "positive_dict", positive_dict_);
    shuffle_ = utils::get_param_bool(params, "shuffle", shuffle_);
    max_no_improvement_ = utils::get_param_int(params, "max_no_improvement", max_no_improvement_);
    return *this;
}

const MatrixXd& MiniBatchDictionaryLearning::components() const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchDictionaryLearning must be fitted before accessing components");
    }
    return components_;
}

LatentDirichletAllocation::LatentDirichletAllocation(
    int n_components, int max_iter, double doc_topic_prior, double topic_word_prior, int random_state,
    const std::string& learning_method, double learning_decay, double learning_offset, int batch_size,
    int evaluate_every, double total_samples, double perp_tol, double mean_change_tol, int max_doc_update_iter)
    : n_components_(n_components), max_iter_(max_iter), doc_topic_prior_(doc_topic_prior),
      topic_word_prior_(topic_word_prior), random_state_(random_state), learning_method_(learning_method),
      learning_decay_(learning_decay), learning_offset_(learning_offset), batch_size_(batch_size),
      evaluate_every_(evaluate_every), total_samples_(total_samples), perp_tol_(perp_tol),
      mean_change_tol_(mean_change_tol), max_doc_update_iter_(max_doc_update_iter), fitted_(false), started_(false) {}

void LatentDirichletAllocation::init_latent(int n_features) {
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }
    if (learning_method_ != "batch" && learning_method_ != "online") {
        throw std::invalid_argument("learning_method must be 'batch' or 'online'");
    }
    if (learning_offset_ < 1.0) {
        throw std::invalid_argument("learning_offset must be at least 1");
    }
    if (batch_size_ <= 0) {
        throw std::invalid_argument("batch_size must be positive");
    }
    n_batch_iter_ = 1;
    n_iter_ = 0;
    lapack_detail::NumpyStream stream = make_stream(random_state_);
    components_.resize(n_components_, n_features);
    for (int row = 0; row < n_components_; ++row) {
        for (int column = 0; column < n_features; ++column) {
            components_(row, column) = gamma_draw(stream, 100.0, 0.01);
        }
    }
    exp_dirichlet_component_ = dirichlet_expectation(components_).array().exp();
    started_ = true;
}

MatrixXd LatentDirichletAllocation::e_step(const MatrixXd& X, bool cal_sstats, bool random_init,
                                           MatrixXd* suff_stats) const {
    const int samples = static_cast<int>(X.rows());
    const int topics = n_components_;
    MatrixXd doc_topic(samples, topics);
    lapack_detail::NumpyStream stream = make_stream(random_state_ >= 0 ? random_state_ + n_batch_iter_ : random_state_);
    if (random_init) {
        for (int row = 0; row < samples; ++row) {
            for (int column = 0; column < topics; ++column) {
                doc_topic(row, column) = gamma_draw(stream, 100.0, 0.01);
            }
        }
    } else {
        doc_topic.setOnes();
    }
    MatrixXd exp_doc = dirichlet_expectation(doc_topic).array().exp();
    if (suff_stats != nullptr) {
        suff_stats->setZero(topics, X.cols());
    }
    const double eps = std::numeric_limits<double>::epsilon();
    for (int document = 0; document < samples; ++document) {
        std::vector<int> ids;
        std::vector<double> counts;
        for (int feature = 0; feature < X.cols(); ++feature) {
            if (X(document, feature) != 0.0) {
                ids.push_back(feature);
                counts.push_back(X(document, feature));
            }
        }
        VectorXd gamma = doc_topic.row(document).transpose();
        VectorXd exp_theta = exp_doc.row(document).transpose();
        MatrixXd exp_beta(topics, static_cast<int>(ids.size()));
        for (int column = 0; column < static_cast<int>(ids.size()); ++column) {
            exp_beta.col(column) = exp_dirichlet_component_.col(ids[static_cast<size_t>(column)]);
        }
        for (int pass = 0; pass < max_doc_update_iter_; ++pass) {
            const VectorXd previous = gamma;
            VectorXd norm_phi = exp_theta.transpose() * exp_beta;
            norm_phi.array() += eps;
            VectorXd weighted = VectorXd::Zero(topics);
            for (int column = 0; column < static_cast<int>(ids.size()); ++column) {
                weighted += (counts[static_cast<size_t>(column)] / norm_phi(column)) * exp_beta.col(column);
            }
            gamma = exp_theta.cwiseProduct(weighted);
            gamma.array() += doc_topic_prior_;
            const double center = digamma(gamma.sum());
            for (int topic = 0; topic < topics; ++topic) {
                exp_theta(topic) = std::exp(digamma(gamma(topic)) - center);
            }
            if (mean_abs_change(previous, gamma) < mean_change_tol_) {
                break;
            }
        }
        doc_topic.row(document) = gamma.transpose();
        if (cal_sstats && suff_stats != nullptr && !ids.empty()) {
            VectorXd norm_phi = exp_theta.transpose() * exp_beta;
            norm_phi.array() += eps;
            for (int column = 0; column < static_cast<int>(ids.size()); ++column) {
                suff_stats->col(ids[static_cast<size_t>(column)]) +=
                    exp_theta * (counts[static_cast<size_t>(column)] / norm_phi(column));
            }
        }
    }
    if (cal_sstats && suff_stats != nullptr) {
        *suff_stats = suff_stats->cwiseProduct(exp_dirichlet_component_);
    }
    return doc_topic;
}

void LatentDirichletAllocation::em_step(const MatrixXd& X, double total_samples, bool batch_update) {
    MatrixXd stats;
    e_step(X, true, true, &stats);
    if (batch_update) {
        components_.setConstant(topic_word_prior_);
        components_ += stats;
    } else {
        const double weight = std::pow(learning_offset_ + static_cast<double>(n_batch_iter_), -learning_decay_);
        const double ratio = total_samples / static_cast<double>(std::max<Eigen::Index>(X.rows(), 1));
        components_ *= 1.0 - weight;
        components_ += weight * (MatrixXd::Constant(components_.rows(), components_.cols(), topic_word_prior_) +
                                 ratio * stats);
    }
    exp_dirichlet_component_ = dirichlet_expectation(components_).array().exp();
    ++n_batch_iter_;
}

double LatentDirichletAllocation::perplexity(const MatrixXd& X, const MatrixXd& doc_topic) const {
    const MatrixXd doc_expectation = dirichlet_expectation(doc_topic);
    const MatrixXd word_expectation = dirichlet_expectation(components_);
    double score = 0.0;
    for (int document = 0; document < X.rows(); ++document) {
        for (int feature = 0; feature < X.cols(); ++feature) {
            if (X(document, feature) == 0.0) {
                continue;
            }
            double largest = -std::numeric_limits<double>::infinity();
            for (int topic = 0; topic < n_components_; ++topic) {
                largest = std::max(largest, doc_expectation(document, topic) + word_expectation(topic, feature));
            }
            double total = 0.0;
            for (int topic = 0; topic < n_components_; ++topic) {
                total += std::exp(doc_expectation(document, topic) + word_expectation(topic, feature) - largest);
            }
            score += X(document, feature) * (largest + std::log(total));
        }
    }
    score += log_likelihood_terms(doc_topic_prior_, doc_topic, doc_expectation, n_components_);
    score += log_likelihood_terms(topic_word_prior_, components_, word_expectation, static_cast<int>(X.cols()));
    const double words = std::max(X.sum(), 1.0);
    return std::exp(-score / words);
}

Estimator& LatentDirichletAllocation::partial_fit(const MatrixXd& X, const VectorXd&) {
    check_nonnegative(X, "LatentDirichletAllocation.partial_fit");
    if (!started_) {
        init_latent(static_cast<int>(X.cols()));
    }
    if (X.cols() != components_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    const int batch = std::max(1, std::min(batch_size_, static_cast<int>(X.rows())));
    for (int start = 0; start < X.rows(); start += batch) {
        const int width = std::min(batch, static_cast<int>(X.rows()) - start);
        em_step(X.middleRows(start, width), total_samples_, false);
    }
    doc_topic_ = e_step(X, false, false, nullptr);
    for (int row = 0; row < doc_topic_.rows(); ++row) {
        const double total = std::max(doc_topic_.row(row).sum(), std::numeric_limits<double>::epsilon());
        doc_topic_.row(row) /= total;
    }
    fitted_ = true;
    return *this;
}

Estimator& LatentDirichletAllocation::fit(const MatrixXd& X, const VectorXd&) {
    check_nonnegative(X, "LatentDirichletAllocation.fit");
    init_latent(static_cast<int>(X.cols()));
    double previous_bound = std::numeric_limits<double>::quiet_NaN();
    const int samples = static_cast<int>(X.rows());
    const int batch = std::max(1, std::min(batch_size_, samples));
    for (int iteration = 0; iteration < max_iter_; ++iteration) {
        if (learning_method_ == "online") {
            for (int start = 0; start < samples; start += batch) {
                const int width = std::min(batch, samples - start);
                em_step(X.middleRows(start, width), static_cast<double>(samples), false);
            }
        } else {
            em_step(X, static_cast<double>(samples), true);
        }
        if (evaluate_every_ > 0 && (iteration + 1) % evaluate_every_ == 0) {
            const MatrixXd topics = e_step(X, false, false, nullptr);
            const double bound = perplexity(X, topics);
            if (std::isfinite(previous_bound) && std::abs(previous_bound - bound) < perp_tol_) {
                break;
            }
            previous_bound = bound;
            bound_ = bound;
        }
        ++n_iter_;
    }
    doc_topic_ = e_step(X, false, false, nullptr);
    bound_ = perplexity(X, doc_topic_);
    for (int row = 0; row < doc_topic_.rows(); ++row) {
        const double total = std::max(doc_topic_.row(row).sum(), std::numeric_limits<double>::epsilon());
        doc_topic_.row(row) /= total;
    }
    fitted_ = true;
    return *this;
}

MatrixXd LatentDirichletAllocation::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LatentDirichletAllocation must be fitted before transform");
    }
    check_nonnegative(X, "LatentDirichletAllocation.transform");
    if (X.cols() != components_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd topics = e_step(X, false, false, nullptr);
    for (int row = 0; row < topics.rows(); ++row) {
        const double total = std::max(topics.row(row).sum(), std::numeric_limits<double>::epsilon());
        topics.row(row) /= total;
    }
    return topics;
}

MatrixXd LatentDirichletAllocation::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LatentDirichletAllocation must be fitted before inverse_transform");
    }
    if (X.cols() != components_.rows()) {
        throw std::invalid_argument("X must have one column per topic");
    }
    MatrixXd word = components_;
    for (int row = 0; row < word.rows(); ++row) {
        const double total = std::max(word.row(row).sum(), std::numeric_limits<double>::epsilon());
        word.row(row) /= total;
    }
    return X * word;
}

MatrixXd LatentDirichletAllocation::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return doc_topic_;
}

Params LatentDirichletAllocation::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"max_iter", std::to_string(max_iter_)},
            {"doc_topic_prior", std::to_string(doc_topic_prior_)},
            {"topic_word_prior", std::to_string(topic_word_prior_)},
            {"random_state", std::to_string(random_state_)},
            {"learning_method", learning_method_},
            {"learning_decay", std::to_string(learning_decay_)},
            {"learning_offset", std::to_string(learning_offset_)},
            {"batch_size", std::to_string(batch_size_)},
            {"evaluate_every", std::to_string(evaluate_every_)},
            {"total_samples", std::to_string(total_samples_)},
            {"perp_tol", std::to_string(perp_tol_)},
            {"mean_change_tol", std::to_string(mean_change_tol_)},
            {"max_doc_update_iter", std::to_string(max_doc_update_iter_)}};
}

Estimator& LatentDirichletAllocation::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    doc_topic_prior_ = utils::get_param_double(params, "doc_topic_prior", doc_topic_prior_);
    topic_word_prior_ = utils::get_param_double(params, "topic_word_prior", topic_word_prior_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    learning_method_ = utils::get_param_string(params, "learning_method", learning_method_);
    learning_decay_ = utils::get_param_double(params, "learning_decay", learning_decay_);
    learning_offset_ = utils::get_param_double(params, "learning_offset", learning_offset_);
    batch_size_ = utils::get_param_int(params, "batch_size", batch_size_);
    evaluate_every_ = utils::get_param_int(params, "evaluate_every", evaluate_every_);
    total_samples_ = utils::get_param_double(params, "total_samples", total_samples_);
    perp_tol_ = utils::get_param_double(params, "perp_tol", perp_tol_);
    mean_change_tol_ = utils::get_param_double(params, "mean_change_tol", mean_change_tol_);
    max_doc_update_iter_ = utils::get_param_int(params, "max_doc_update_iter", max_doc_update_iter_);
    return *this;
}

const MatrixXd& LatentDirichletAllocation::components() const {
    if (!fitted_) {
        throw std::runtime_error("LatentDirichletAllocation must be fitted before accessing components");
    }
    return components_;
}

const MatrixXd& LatentDirichletAllocation::doc_topic() const {
    if (!fitted_) {
        throw std::runtime_error("LatentDirichletAllocation must be fitted before accessing doc_topic");
    }
    return doc_topic_;
}

} // namespace decomposition
} // namespace ingenuityml
