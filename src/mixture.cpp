#include "ingenuityml/mixture.hpp"
#include "ingenuityml/kmeans.hpp"
#include "ingenuityml/lapack_detail.hpp"

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace ingenuityml {
namespace mixture {

namespace {

constexpr const char* kPrecisionError =
    "Fitting the mixture model failed because some components have ill-defined empirical covariance "
    "(for instance caused by singleton or collapsed samples). Try to decrease the number of components, "
    "increase reg_covar, or scale the input data.";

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

double logsumexp_row(const VectorXd& values) {
    const double largest = values.maxCoeff();
    if (!std::isfinite(largest)) {
        return largest;
    }
    double total = 0.0;
    for (int index = 0; index < values.size(); ++index) {
        total += std::exp(values(index) - largest);
    }
    return largest + std::log(total);
}

MatrixXd logsumexp_normalize(MatrixXd weighted, VectorXd& log_norm) {
    log_norm.resize(weighted.rows());
    for (int row = 0; row < weighted.rows(); ++row) {
        log_norm(row) = logsumexp_row(weighted.row(row).transpose());
        weighted.row(row).array() -= log_norm(row);
    }
    return weighted;
}

VectorXd column_mean(const MatrixXd& matrix) {
    VectorXd mean = VectorXd::Zero(matrix.cols());
    for (int row = 0; row < matrix.rows(); ++row) {
        mean += matrix.row(row).transpose();
    }
    if (matrix.rows() > 0) {
        mean /= static_cast<double>(matrix.rows());
    }
    return mean;
}

struct GaussianEstimate {
    VectorXd nk;
    MatrixXd means;
    std::vector<MatrixXd> full;
    MatrixXd tied;
    MatrixXd diag;
    VectorXd spherical;
};

GaussianEstimate estimate_gaussian(const MatrixXd& X, const MatrixXd& resp, double reg_covar, const std::string& type) {
    const int components = static_cast<int>(resp.cols());
    const int features = static_cast<int>(X.cols());
    const double eps = 10.0 * std::numeric_limits<double>::epsilon();
    GaussianEstimate estimate;
    estimate.nk = VectorXd::Constant(components, eps);
    for (int row = 0; row < resp.rows(); ++row) {
        estimate.nk += resp.row(row).transpose();
    }
    estimate.means = MatrixXd::Zero(components, features);
    for (int component = 0; component < components; ++component) {
        for (int row = 0; row < X.rows(); ++row) {
            estimate.means.row(component) += resp(row, component) * X.row(row);
        }
        estimate.means.row(component) /= estimate.nk(component);
    }
    if (type == "full") {
        estimate.full.resize(static_cast<size_t>(components));
        for (int component = 0; component < components; ++component) {
            MatrixXd covariance = MatrixXd::Zero(features, features);
            for (int row = 0; row < X.rows(); ++row) {
                const VectorXd diff = X.row(row).transpose() - estimate.means.row(component).transpose();
                covariance += resp(row, component) * (diff * diff.transpose());
            }
            covariance /= estimate.nk(component);
            covariance.diagonal().array() += reg_covar;
            estimate.full[static_cast<size_t>(component)] = covariance;
        }
    } else if (type == "tied") {
        MatrixXd covariance = X.transpose() * X;
        for (int component = 0; component < components; ++component) {
            const VectorXd mean = estimate.means.row(component).transpose();
            covariance -= estimate.nk(component) * (mean * mean.transpose());
        }
        covariance /= estimate.nk.sum();
        covariance.diagonal().array() += reg_covar;
        estimate.tied = covariance;
    } else if (type == "diag" || type == "spherical") {
        estimate.diag = MatrixXd::Zero(components, features);
        for (int component = 0; component < components; ++component) {
            for (int row = 0; row < X.rows(); ++row) {
                estimate.diag.row(component) += resp(row, component) * X.row(row).array().square().matrix();
            }
            estimate.diag.row(component) /= estimate.nk(component);
            estimate.diag.row(component) -= estimate.means.row(component).array().square().matrix();
            estimate.diag.row(component).array() += reg_covar;
        }
        if (type == "spherical") {
            estimate.spherical = VectorXd::Zero(components);
            for (int component = 0; component < components; ++component) {
                estimate.spherical(component) = estimate.diag.row(component).mean();
            }
        }
    } else {
        throw std::invalid_argument("covariance_type must be full, tied, diag, or spherical");
    }
    return estimate;
}

MatrixXd cholesky_of_precision(const MatrixXd& precision) {
    const int size = static_cast<int>(precision.rows());
    MatrixXd flipped(size, size);
    for (int row = 0; row < size; ++row) {
        for (int column = 0; column < size; ++column) {
            flipped(row, column) = precision(size - 1 - row, size - 1 - column);
        }
    }
    Eigen::LLT<MatrixXd> factor(flipped);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument(kPrecisionError);
    }
    const MatrixXd lower = factor.matrixL();
    MatrixXd upper(size, size);
    for (int row = 0; row < size; ++row) {
        for (int column = 0; column < size; ++column) {
            upper(row, column) = lower(size - 1 - row, size - 1 - column);
        }
    }
    return upper;
}

MatrixXd precision_from_covariance(const MatrixXd& covariance) {
    Eigen::LLT<MatrixXd> factor(covariance);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument(kPrecisionError);
    }
    const MatrixXd lower = factor.matrixL();
    const MatrixXd solved = lower.triangularView<Eigen::Lower>().solve(MatrixXd::Identity(covariance.rows(), covariance.cols()));
    return solved.transpose();
}

double log_det_upper(const MatrixXd& upper) {
    double total = 0.0;
    for (int index = 0; index < upper.rows(); ++index) {
        total += std::log(upper(index, index));
    }
    return total;
}

std::vector<int> sample_without_replacement(int population, int count, lapack_detail::NumpyStream& stream) {
    std::vector<int> values(static_cast<size_t>(population));
    std::iota(values.begin(), values.end(), 0);
    for (int index = 0; index < count; ++index) {
        const int swap = index + static_cast<int>(stream.random() * static_cast<double>(population - index));
        std::swap(values[static_cast<size_t>(index)], values[static_cast<size_t>(std::min(swap, population - 1))]);
    }
    values.resize(static_cast<size_t>(count));
    return values;
}

std::vector<int> kmeans_plus_plus(const MatrixXd& X, int components, lapack_detail::NumpyStream& stream) {
    const int samples = static_cast<int>(X.rows());
    std::vector<int> chosen;
    chosen.push_back(std::min(samples - 1, static_cast<int>(stream.random() * static_cast<double>(samples))));
    VectorXd closest = VectorXd::Constant(samples, std::numeric_limits<double>::infinity());
    while (static_cast<int>(chosen.size()) < components) {
        const int center = chosen.back();
        for (int row = 0; row < samples; ++row) {
            const double distance = (X.row(row) - X.row(center)).squaredNorm();
            closest(row) = std::min(closest(row), distance);
        }
        double total = closest.sum();
        if (total <= 0.0) {
            chosen.push_back(static_cast<int>(chosen.size()) % samples);
            continue;
        }
        double draw = stream.random() * total;
        int pick = samples - 1;
        for (int row = 0; row < samples; ++row) {
            draw -= closest(row);
            if (draw <= 0.0) {
                pick = row;
                break;
            }
        }
        chosen.push_back(pick);
    }
    return chosen;
}

MatrixXd responsibilities_from_init(const MatrixXd& X, int components, const std::string& init, int random_state) {
    const int samples = static_cast<int>(X.rows());
    MatrixXd resp = MatrixXd::Zero(samples, components);
    uint32_t seed = random_state >= 0 ? static_cast<uint32_t>(random_state) : std::random_device{}();
    lapack_detail::NumpyStream stream(seed);
    if (init == "kmeans") {
        cluster::KMeans model(components, 300, 1e-4, "k-means++", random_state, 1);
        model.fit(X, VectorXd());
        const VectorXi labels = model.labels();
        for (int row = 0; row < samples; ++row) {
            const int label = std::max(0, std::min(components - 1, labels(row)));
            resp(row, label) = 1.0;
        }
    } else if (init == "k-means++") {
        const std::vector<int> indices = kmeans_plus_plus(X, components, stream);
        for (int component = 0; component < components; ++component) {
            resp(indices[static_cast<size_t>(component)], component) = 1.0;
        }
    } else if (init == "random") {
        for (int row = 0; row < samples; ++row) {
            double total = 0.0;
            for (int component = 0; component < components; ++component) {
                resp(row, component) = stream.random();
                total += resp(row, component);
            }
            resp.row(row) /= total;
        }
    } else if (init == "random_from_data") {
        if (samples < components) {
            throw std::invalid_argument("n_samples must be at least n_components");
        }
        const std::vector<int> indices = sample_without_replacement(samples, components, stream);
        for (int component = 0; component < components; ++component) {
            resp(indices[static_cast<size_t>(component)], component) = 1.0;
        }
    } else {
        throw std::invalid_argument("init_params must be kmeans, k-means++, random, or random_from_data");
    }
    return resp;
}

std::vector<MatrixXd> expand_covariance(const std::string& type, int components, int features, const std::vector<MatrixXd>& full,
                                        const MatrixXd& tied, const MatrixXd& diag, const VectorXd& spherical) {
    std::vector<MatrixXd> expanded(static_cast<size_t>(components));
    for (int component = 0; component < components; ++component) {
        if (type == "full") {
            expanded[static_cast<size_t>(component)] = full[static_cast<size_t>(component)];
        } else if (type == "tied") {
            expanded[static_cast<size_t>(component)] = tied;
        } else if (type == "diag") {
            expanded[static_cast<size_t>(component)] = diag.row(component).asDiagonal();
        } else {
            expanded[static_cast<size_t>(component)] = MatrixXd::Identity(features, features) * spherical(component);
        }
    }
    return expanded;
}

MatrixXd covariance_from_precision(const MatrixXd& precision_chol) {
    const MatrixXd precision = precision_chol * precision_chol.transpose();
    Eigen::LLT<MatrixXd> factor(precision);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument(kPrecisionError);
    }
    return factor.solve(MatrixXd::Identity(precision.rows(), precision.cols()));
}

} // namespace

GaussianMixture::GaussianMixture(int n_components, int max_iter, double tol, int random_state, const std::string& covariance_type,
                                 double reg_covar, int n_init, const std::string& init_params, bool has_weights_init,
                                 const VectorXd& weights_init, bool has_means_init, const MatrixXd& means_init,
                                 bool has_precisions_init, const MatrixXd& precisions_init, bool warm_start)
    : n_components_(n_components), max_iter_(max_iter), tol_(tol), random_state_(random_state),
      covariance_type_(covariance_type), reg_covar_(reg_covar), n_init_(n_init), init_params_(init_params),
      has_weights_init_(has_weights_init), weights_init_(weights_init), has_means_init_(has_means_init),
      means_init_(means_init), has_precisions_init_(has_precisions_init), precisions_init_(precisions_init),
      warm_start_(warm_start), fitted_(false) {}

std::vector<VectorXd> GaussianMixture::mean_vectors() const {
    std::vector<VectorXd> rows(static_cast<size_t>(means_.rows()));
    for (int row = 0; row < means_.rows(); ++row) {
        rows[static_cast<size_t>(row)] = means_.row(row).transpose();
    }
    return rows;
}

void GaussianMixture::expand_covariances(const MatrixXd& tied, const MatrixXd& diag, const VectorXd& spherical) {
    covariances_ = expand_covariance(covariance_type_, n_components_, n_features_, precisions_full_.empty() ? std::vector<MatrixXd>() : covariances_,
                                     tied, diag, spherical);
}

void GaussianMixture::m_step(const MatrixXd& X, const MatrixXd& resp) {
    const GaussianEstimate estimate = estimate_gaussian(X, resp, reg_covar_, covariance_type_);
    weights_ = estimate.nk / static_cast<double>(X.rows());
    means_ = estimate.means;
    precisions_full_.clear();
    if (covariance_type_ == "full") {
        precisions_full_.resize(static_cast<size_t>(n_components_));
        covariances_ = estimate.full;
        for (int component = 0; component < n_components_; ++component) {
            precisions_full_[static_cast<size_t>(component)] = precision_from_covariance(estimate.full[static_cast<size_t>(component)]);
        }
    } else if (covariance_type_ == "tied") {
        precision_tied_ = precision_from_covariance(estimate.tied);
        covariances_ = expand_covariance(covariance_type_, n_components_, n_features_, {}, estimate.tied, MatrixXd(), VectorXd());
    } else if (covariance_type_ == "diag") {
        if ((estimate.diag.array() <= 0.0).any()) {
            throw std::invalid_argument(kPrecisionError);
        }
        precision_diag_ = estimate.diag.array().sqrt().inverse().matrix();
        covariances_ = expand_covariance(covariance_type_, n_components_, n_features_, {}, MatrixXd(), estimate.diag, VectorXd());
    } else {
        if ((estimate.spherical.array() <= 0.0).any()) {
            throw std::invalid_argument(kPrecisionError);
        }
        precision_spherical_ = estimate.spherical.array().sqrt().inverse().matrix();
        covariances_ = expand_covariance(covariance_type_, n_components_, n_features_, {}, MatrixXd(), MatrixXd(), estimate.spherical);
    }
}

MatrixXd GaussianMixture::estimate_log_prob(const MatrixXd& X) const {
    const int samples = static_cast<int>(X.rows());
    const double constant = static_cast<double>(n_features_) * std::log(2.0 * M_PI);
    MatrixXd log_prob(samples, n_components_);
    for (int component = 0; component < n_components_; ++component) {
        double log_det = 0.0;
        VectorXd mahalanobis = VectorXd::Zero(samples);
        if (covariance_type_ == "full") {
            const MatrixXd& chol = precisions_full_[static_cast<size_t>(component)];
            log_det = log_det_upper(chol);
            const VectorXd center = means_.row(component).transpose();
            for (int row = 0; row < samples; ++row) {
                const VectorXd y = chol.transpose() * (X.row(row).transpose() - center);
                mahalanobis(row) = y.squaredNorm();
            }
        } else if (covariance_type_ == "tied") {
            log_det = log_det_upper(precision_tied_);
            const VectorXd center = means_.row(component).transpose();
            for (int row = 0; row < samples; ++row) {
                const VectorXd y = precision_tied_.transpose() * (X.row(row).transpose() - center);
                mahalanobis(row) = y.squaredNorm();
            }
        } else if (covariance_type_ == "diag") {
            const VectorXd precision = precision_diag_.row(component).transpose();
            log_det = precision.array().log().sum();
            const VectorXd mean = means_.row(component).transpose();
            const VectorXd squared_precision = precision.array().square().matrix();
            for (int row = 0; row < samples; ++row) {
                const VectorXd data = X.row(row).transpose();
                mahalanobis(row) = mean.dot(mean.cwiseProduct(squared_precision)) - 2.0 * data.dot(mean.cwiseProduct(squared_precision)) +
                                   data.dot(data.cwiseProduct(squared_precision));
            }
        } else {
            const double precision = precision_spherical_(component);
            log_det = static_cast<double>(n_features_) * std::log(precision);
            const double precision_sq = precision * precision;
            const VectorXd mean = means_.row(component).transpose();
            for (int row = 0; row < samples; ++row) {
                const VectorXd data = X.row(row).transpose();
                mahalanobis(row) = precision_sq * (mean.squaredNorm() - 2.0 * data.dot(mean) + data.squaredNorm());
            }
        }
        log_prob.col(component) = -0.5 * (VectorXd::Constant(samples, constant) + mahalanobis).array() + log_det;
    }
    return log_prob;
}

void GaussianMixture::initialize_parameters(const MatrixXd& X, int random_state) {
    const bool have_all = has_weights_init_ && has_means_init_ && has_precisions_init_;
    MatrixXd resp;
    if (!have_all) {
        resp = responsibilities_from_init(X, n_components_, init_params_, random_state);
        m_step(X, resp);
    }
    if (has_weights_init_) {
        if (weights_init_.size() != n_components_) {
            throw std::invalid_argument("weights_init must have n_components entries");
        }
        weights_ = weights_init_;
    }
    if (has_means_init_) {
        if (means_init_.rows() != n_components_ || means_init_.cols() != n_features_) {
            throw std::invalid_argument("means_init must have shape (n_components, n_features)");
        }
        means_ = means_init_;
    }
    if (has_precisions_init_) {
        if (covariance_type_ == "full") {
            if (precisions_init_.rows() != n_components_ * n_features_ || precisions_init_.cols() != n_features_) {
                throw std::invalid_argument("full precisions_init must stack n_components matrices");
            }
            precisions_full_.resize(static_cast<size_t>(n_components_));
            covariances_.resize(static_cast<size_t>(n_components_));
            for (int component = 0; component < n_components_; ++component) {
                const MatrixXd precision = precisions_init_.middleRows(component * n_features_, n_features_);
                precisions_full_[static_cast<size_t>(component)] = cholesky_of_precision(precision);
                covariances_[static_cast<size_t>(component)] = covariance_from_precision(precisions_full_[static_cast<size_t>(component)]);
            }
        } else if (covariance_type_ == "tied") {
            precision_tied_ = cholesky_of_precision(precisions_init_);
            covariances_ = expand_covariance("tied", n_components_, n_features_, {}, covariance_from_precision(precision_tied_), MatrixXd(),
                                             VectorXd());
        } else if (covariance_type_ == "diag") {
            precision_diag_ = precisions_init_.array().sqrt().matrix();
            const MatrixXd variance = precisions_init_.array().inverse().matrix();
            covariances_ = expand_covariance("diag", n_components_, n_features_, {}, MatrixXd(), variance, VectorXd());
        } else {
            precision_spherical_ = precisions_init_.col(0).array().sqrt().matrix();
            const VectorXd variance = precisions_init_.col(0).array().inverse().matrix();
            covariances_ = expand_covariance("spherical", n_components_, n_features_, {}, MatrixXd(), MatrixXd(), variance);
        }
    }
}

Estimator& GaussianMixture::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (X.rows() < 2 || X.rows() < n_components_) {
        throw std::invalid_argument("Expected n_samples >= n_components and at least 2 samples");
    }
    if (reg_covar_ < 0.0 || tol_ < 0.0 || n_init_ < 1 || max_iter_ < 0) {
        throw std::invalid_argument("reg_covar and tol must be non-negative and n_init must be positive");
    }
    n_features_ = static_cast<int>(X.cols());
    const bool resume = warm_start_ && fitted_;
    const int restarts = resume ? 1 : n_init_;
    double best_bound = -std::numeric_limits<double>::infinity();
    VectorXd best_weights;
    MatrixXd best_means;
    std::vector<MatrixXd> best_cov;
    std::vector<MatrixXd> best_full;
    MatrixXd best_tied;
    MatrixXd best_diag;
    VectorXd best_spherical;
    int best_iter = 0;
    for (int restart = 0; restart < restarts; ++restart) {
        if (!resume) {
            initialize_parameters(X, random_state_ >= 0 ? random_state_ + restart : random_state_);
        }
        double lower = resume ? lower_bound_ : -std::numeric_limits<double>::infinity();
        int iteration = 0;
        for (int step = 1; step <= max_iter_; ++step) {
            const double previous = lower;
            MatrixXd weighted = estimate_log_prob(X);
            for (int component = 0; component < n_components_; ++component) {
                weighted.col(component).array() += std::log(std::max(weights_(component), std::numeric_limits<double>::min()));
            }
            VectorXd log_norm;
            const MatrixXd log_resp = logsumexp_normalize(weighted, log_norm);
            m_step(X, log_resp.array().exp().matrix());
            lower = log_norm.mean();
            iteration = step;
            if (std::abs(lower - previous) < tol_) {
                break;
            }
        }
        if (!std::isfinite(best_bound) || lower > best_bound) {
            best_bound = lower;
            best_weights = weights_;
            best_means = means_;
            best_cov = covariances_;
            best_full = precisions_full_;
            best_tied = precision_tied_;
            best_diag = precision_diag_;
            best_spherical = precision_spherical_;
            best_iter = iteration;
        }
    }
    weights_ = best_weights;
    means_ = best_means;
    covariances_ = best_cov;
    precisions_full_ = best_full;
    precision_tied_ = best_tied;
    precision_diag_ = best_diag;
    precision_spherical_ = best_spherical;
    lower_bound_ = best_bound;
    n_iter_ = best_iter;
    fitted_ = true;
    return *this;
}

VectorXd GaussianMixture::score_samples(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("GaussianMixture must be fitted before score_samples");
    }
    MatrixXd weighted = estimate_log_prob(X);
    for (int component = 0; component < n_components_; ++component) {
        weighted.col(component).array() += std::log(std::max(weights_(component), std::numeric_limits<double>::min()));
    }
    VectorXd scores(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        scores(row) = logsumexp_row(weighted.row(row).transpose());
    }
    return scores;
}

MatrixXd GaussianMixture::predict_proba(const MatrixXd& X) const {
    MatrixXd weighted = estimate_log_prob(X);
    for (int component = 0; component < n_components_; ++component) {
        weighted.col(component).array() += std::log(std::max(weights_(component), std::numeric_limits<double>::min()));
    }
    VectorXd log_norm;
    return logsumexp_normalize(weighted, log_norm).array().exp().matrix();
}

VectorXi GaussianMixture::predict(const MatrixXd& X) const {
    const MatrixXd probability = predict_proba(X);
    VectorXi labels(X.rows());
    for (int row = 0; row < probability.rows(); ++row) {
        int best = 0;
        probability.row(row).maxCoeff(&best);
        labels(row) = best;
    }
    return labels;
}

Params GaussianMixture::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"max_iter", std::to_string(max_iter_)},
            {"tol", std::to_string(tol_)},
            {"random_state", std::to_string(random_state_)},
            {"covariance_type", covariance_type_},
            {"reg_covar", std::to_string(reg_covar_)},
            {"n_init", std::to_string(n_init_)},
            {"init_params", init_params_},
            {"warm_start", warm_start_ ? "true" : "false"}};
}

Estimator& GaussianMixture::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    covariance_type_ = utils::get_param_string(params, "covariance_type", covariance_type_);
    reg_covar_ = utils::get_param_double(params, "reg_covar", reg_covar_);
    n_init_ = utils::get_param_int(params, "n_init", n_init_);
    init_params_ = utils::get_param_string(params, "init_params", init_params_);
    warm_start_ = utils::get_param_bool(params, "warm_start", warm_start_);
    return *this;
}

BayesianGaussianMixture::BayesianGaussianMixture(
    int n_components, int max_iter, double tol, double weight_concentration_prior, int random_state,
    const std::string& covariance_type, double reg_covar, int n_init, const std::string& init_params,
    const std::string& weight_concentration_prior_type, double mean_precision_prior, bool has_mean_prior,
    const VectorXd& mean_prior, double degrees_of_freedom_prior, bool has_covariance_prior,
    const MatrixXd& covariance_prior, double covariance_prior_scalar, bool warm_start)
    : n_components_(n_components), max_iter_(max_iter), tol_(tol), weight_concentration_prior_(weight_concentration_prior),
      random_state_(random_state), covariance_type_(covariance_type), reg_covar_(reg_covar), n_init_(n_init),
      init_params_(init_params), weight_concentration_prior_type_(weight_concentration_prior_type),
      mean_precision_prior_(mean_precision_prior), has_mean_prior_(has_mean_prior), mean_prior_(mean_prior),
      degrees_of_freedom_prior_(degrees_of_freedom_prior), has_covariance_prior_(has_covariance_prior),
      covariance_prior_(covariance_prior), covariance_prior_scalar_(covariance_prior_scalar), warm_start_(warm_start),
      fitted_(false) {}

std::vector<VectorXd> BayesianGaussianMixture::mean_vectors() const {
    std::vector<VectorXd> rows(static_cast<size_t>(means_.rows()));
    for (int row = 0; row < means_.rows(); ++row) {
        rows[static_cast<size_t>(row)] = means_.row(row).transpose();
    }
    return rows;
}

VectorXd BayesianGaussianMixture::estimate_log_weights() const {
    if (weight_concentration_prior_type_ == "dirichlet_process") {
        VectorXd log_weights(n_components_);
        double cumulative = 0.0;
        for (int component = 0; component < n_components_; ++component) {
            const double sum = digamma(weight_a_(component) + weight_b_(component));
            const double current = digamma(weight_a_(component)) - sum;
            log_weights(component) = current + cumulative;
            cumulative += digamma(weight_b_(component)) - sum;
        }
        return log_weights;
    }
    if (weight_concentration_prior_type_ != "dirichlet_distribution") {
        throw std::invalid_argument("weight_concentration_prior_type must be dirichlet_process or dirichlet_distribution");
    }
    const double center = digamma(weight_a_.sum());
    VectorXd log_weights(n_components_);
    for (int component = 0; component < n_components_; ++component) {
        log_weights(component) = digamma(weight_a_(component)) - center;
    }
    return log_weights;
}

MatrixXd BayesianGaussianMixture::estimate_log_prob(const MatrixXd& X) const {
    MatrixXd log_gauss(X.rows(), n_components_);
    const double constant = static_cast<double>(n_features_) * std::log(2.0 * M_PI);
    for (int component = 0; component < n_components_; ++component) {
        const double dof = covariance_type_ == "tied" ? degrees_of_freedom_(0) : degrees_of_freedom_(component);
        double log_det = 0.0;
        VectorXd mahalanobis = VectorXd::Zero(X.rows());
        if (covariance_type_ == "full") {
            const MatrixXd& chol = precisions_full_[static_cast<size_t>(component)];
            log_det = log_det_upper(chol);
            const VectorXd center = means_.row(component).transpose();
            for (int row = 0; row < X.rows(); ++row) {
                mahalanobis(row) = (chol.transpose() * (X.row(row).transpose() - center)).squaredNorm();
            }
        } else if (covariance_type_ == "tied") {
            log_det = log_det_upper(precision_tied_);
            const VectorXd center = means_.row(component).transpose();
            for (int row = 0; row < X.rows(); ++row) {
                mahalanobis(row) = (precision_tied_.transpose() * (X.row(row).transpose() - center)).squaredNorm();
            }
        } else if (covariance_type_ == "diag") {
            const VectorXd precision = precision_diag_.row(component).transpose();
            log_det = precision.array().log().sum();
            const VectorXd mean = means_.row(component).transpose();
            const VectorXd squared = precision.array().square().matrix();
            for (int row = 0; row < X.rows(); ++row) {
                const VectorXd data = X.row(row).transpose();
                mahalanobis(row) = squared.dot(mean.array().square().matrix()) - 2.0 * data.dot(mean.cwiseProduct(squared)) +
                                   squared.dot(data.array().square().matrix());
            }
        } else {
            const double precision = precision_spherical_(component);
            log_det = static_cast<double>(n_features_) * std::log(precision);
            const VectorXd mean = means_.row(component).transpose();
            for (int row = 0; row < X.rows(); ++row) {
                const VectorXd data = X.row(row).transpose();
                mahalanobis(row) = precision * precision * (mean - data).squaredNorm();
            }
        }
        double lambda_sum = static_cast<double>(n_features_) * std::log(2.0);
        for (int feature = 0; feature < n_features_; ++feature) {
            lambda_sum += digamma(0.5 * (dof - static_cast<double>(feature)));
        }
        log_gauss.col(component) = (-0.5 * (VectorXd::Constant(X.rows(), constant) + mahalanobis).array() + log_det) -
                                   0.5 * static_cast<double>(n_features_) * std::log(dof) +
                                   0.5 * (lambda_sum - static_cast<double>(n_features_) / mean_precision_(component));
    }
    return log_gauss;
}

double BayesianGaussianMixture::compute_lower_bound(const MatrixXd& log_resp) const {
    double entropy = 0.0;
    const MatrixXd resp = log_resp.array().exp().matrix();
    for (int row = 0; row < log_resp.rows(); ++row) {
        entropy += resp.row(row).dot(log_resp.row(row));
    }
    double wishart = 0.0;
    const int count = covariance_type_ == "tied" ? 1 : n_components_;
    for (int component = 0; component < count; ++component) {
        const double dof = degrees_of_freedom_(component);
        double log_det = 0.0;
        if (covariance_type_ == "full") {
            log_det = log_det_upper(precisions_full_[static_cast<size_t>(component)]);
        } else if (covariance_type_ == "tied") {
            log_det = log_det_upper(precision_tied_);
        } else if (covariance_type_ == "diag") {
            log_det = precision_diag_.row(component).array().log().sum();
        } else {
            log_det = static_cast<double>(n_features_) * std::log(precision_spherical_(component));
        }
        log_det -= 0.5 * static_cast<double>(n_features_) * std::log(dof);
        double gamma_sum = 0.0;
        for (int feature = 0; feature < n_features_; ++feature) {
            gamma_sum += std::lgamma(0.5 * (dof - static_cast<double>(feature)));
        }
        const double norm = -(dof * log_det + dof * static_cast<double>(n_features_) * 0.5 * std::log(2.0) + gamma_sum);
        wishart += covariance_type_ == "tied" ? static_cast<double>(n_components_) * norm : norm;
    }
    double weight_norm = 0.0;
    if (weight_concentration_prior_type_ == "dirichlet_process") {
        for (int component = 0; component < n_components_; ++component) {
            weight_norm -= std::lgamma(weight_a_(component)) + std::lgamma(weight_b_(component)) -
                           std::lgamma(weight_a_(component) + weight_b_(component));
        }
    } else {
        weight_norm = std::lgamma(weight_a_.sum()) - 0.0;
        for (int component = 0; component < n_components_; ++component) {
            weight_norm -= std::lgamma(weight_a_(component));
        }
    }
    return -entropy - wishart - weight_norm - 0.5 * static_cast<double>(n_features_) * mean_precision_.array().log().sum();
}

void BayesianGaussianMixture::m_step(const MatrixXd& X, const MatrixXd& log_resp) {
    const MatrixXd resp = log_resp.array().exp().matrix();
    const GaussianEstimate estimate = estimate_gaussian(X, resp, reg_covar_, covariance_type_);
    const double dof_prior = degrees_of_freedom_prior_ < 0.0 ? static_cast<double>(n_features_) : degrees_of_freedom_prior_;
    const double precision_prior = mean_precision_prior_ < 0.0 ? 1.0 : mean_precision_prior_;
    if (weight_concentration_prior_type_ == "dirichlet_process") {
        weight_a_ = estimate.nk.array() + 1.0;
        weight_b_ = VectorXd::Zero(n_components_);
        double suffix = 0.0;
        for (int component = n_components_ - 1; component >= 0; --component) {
            weight_b_(component) = weight_concentration_prior_ + suffix;
            suffix += estimate.nk(component);
        }
    } else {
        weight_a_ = estimate.nk.array() + weight_concentration_prior_;
        weight_b_.resize(0);
    }
    mean_precision_ = estimate.nk.array() + precision_prior;
    means_ = MatrixXd::Zero(n_components_, n_features_);
    for (int component = 0; component < n_components_; ++component) {
        means_.row(component) = (precision_prior * mean_prior_used_.transpose() +
                                 estimate.nk(component) * estimate.means.row(component)) /
                                mean_precision_(component);
    }
    if (covariance_type_ == "full") {
        degrees_of_freedom_ = estimate.nk.array() + dof_prior;
        precisions_full_.resize(static_cast<size_t>(n_components_));
        covariances_.resize(static_cast<size_t>(n_components_));
        for (int component = 0; component < n_components_; ++component) {
            const VectorXd diff = estimate.means.row(component).transpose() - mean_prior_used_;
            MatrixXd covariance = covariance_prior_used_ + estimate.nk(component) * estimate.full[static_cast<size_t>(component)];
            covariance += (estimate.nk(component) * precision_prior / mean_precision_(component)) * (diff * diff.transpose());
            covariance /= degrees_of_freedom_(component);
            covariances_[static_cast<size_t>(component)] = covariance;
            precisions_full_[static_cast<size_t>(component)] = precision_from_covariance(covariance);
        }
    } else if (covariance_type_ == "tied") {
        degrees_of_freedom_ = VectorXd::Constant(1, dof_prior + estimate.nk.sum() / static_cast<double>(n_components_));
        MatrixXd diff_term = MatrixXd::Zero(n_features_, n_features_);
        for (int component = 0; component < n_components_; ++component) {
            const VectorXd diff = estimate.means.row(component).transpose() - mean_prior_used_;
            diff_term += (estimate.nk(component) / mean_precision_(component)) * (diff * diff.transpose());
        }
        MatrixXd covariance = covariance_prior_used_;
        covariance += estimate.tied * (estimate.nk.sum() / static_cast<double>(n_components_));
        covariance += (precision_prior / static_cast<double>(n_components_)) * diff_term;
        covariance /= degrees_of_freedom_(0);
        precision_tied_ = precision_from_covariance(covariance);
        covariances_ = expand_covariance("tied", n_components_, n_features_, {}, covariance, MatrixXd(), VectorXd());
    } else if (covariance_type_ == "diag") {
        degrees_of_freedom_ = estimate.nk.array() + dof_prior;
        MatrixXd variance = MatrixXd::Zero(n_components_, n_features_);
        for (int component = 0; component < n_components_; ++component) {
            const VectorXd diff = estimate.means.row(component).transpose() - mean_prior_used_;
            variance.row(component) = covariance_prior_used_.row(0);
            variance.row(component) += estimate.nk(component) * (estimate.diag.row(component) +
                                                                  (precision_prior / mean_precision_(component)) * diff.array().square().matrix().transpose());
            variance.row(component) /= degrees_of_freedom_(component);
        }
        if ((variance.array() <= 0.0).any()) {
            throw std::invalid_argument(kPrecisionError);
        }
        precision_diag_ = variance.array().sqrt().inverse().matrix();
        covariances_ = expand_covariance("diag", n_components_, n_features_, {}, MatrixXd(), variance, VectorXd());
    } else {
        degrees_of_freedom_ = estimate.nk.array() + dof_prior;
        VectorXd variance = VectorXd::Zero(n_components_);
        for (int component = 0; component < n_components_; ++component) {
            const VectorXd diff = estimate.means.row(component).transpose() - mean_prior_used_;
            variance(component) = covariance_prior_scalar_used_ +
                                  estimate.nk(component) * (estimate.spherical(component) +
                                                            precision_prior / mean_precision_(component) * diff.array().square().mean());
            variance(component) /= degrees_of_freedom_(component);
        }
        if ((variance.array() <= 0.0).any()) {
            throw std::invalid_argument(kPrecisionError);
        }
        precision_spherical_ = variance.array().sqrt().inverse().matrix();
        covariances_ = expand_covariance("spherical", n_components_, n_features_, {}, MatrixXd(), MatrixXd(), variance);
    }
    if (weight_concentration_prior_type_ == "dirichlet_process") {
        const VectorXd sum = weight_a_ + weight_b_;
        const VectorXd remain = weight_b_.cwiseQuotient(sum);
        weights_ = VectorXd::Zero(n_components_);
        double product = 1.0;
        for (int component = 0; component < n_components_; ++component) {
            weights_(component) = weight_a_(component) / sum(component) * product;
            product *= remain(component);
        }
        weights_ /= weights_.sum();
    } else {
        weights_ = weight_a_ / weight_a_.sum();
    }
}

void BayesianGaussianMixture::initialize_parameters(const MatrixXd& X, int random_state) {
    mean_prior_used_ = has_mean_prior_ ? mean_prior_ : column_mean(X);
    if (mean_prior_used_.size() != n_features_) {
        throw std::invalid_argument("mean_prior must have n_features entries");
    }
    const MatrixXd centered = X.rowwise() - mean_prior_used_.transpose();
    MatrixXd scatter = MatrixXd::Zero(n_features_, n_features_);
    if (X.rows() > 1) {
        scatter = (centered.transpose() * centered) / static_cast<double>(X.rows() - 1);
    }
    if (has_covariance_prior_) {
        covariance_prior_used_ = covariance_prior_;
        if (covariance_type_ == "diag" && covariance_prior_used_.rows() == n_features_ && covariance_prior_used_.cols() == 1) {
            covariance_prior_used_ = covariance_prior_used_.transpose();
        }
        if (covariance_type_ == "spherical" && covariance_prior_scalar_ >= 0.0) {
            covariance_prior_scalar_used_ = covariance_prior_scalar_;
        } else if (covariance_prior_.size() == 1) {
            covariance_prior_scalar_used_ = covariance_prior_(0, 0);
        }
    } else if (covariance_type_ == "diag") {
        covariance_prior_used_ = scatter.diagonal().transpose();
    } else if (covariance_type_ == "spherical") {
        covariance_prior_scalar_used_ = covariance_prior_scalar_ >= 0.0 ? covariance_prior_scalar_ : scatter.diagonal().mean();
        covariance_prior_used_ = MatrixXd::Constant(1, 1, covariance_prior_scalar_used_);
    } else {
        covariance_prior_used_ = scatter;
    }
    const MatrixXd resp = responsibilities_from_init(X, n_components_, init_params_, random_state);
    MatrixXd log_resp = MatrixXd::Constant(X.rows(), n_components_, -1e3);
    for (int row = 0; row < resp.rows(); ++row) {
        for (int component = 0; component < n_components_; ++component) {
            if (resp(row, component) > 0.0) {
                log_resp(row, component) = std::log(resp(row, component));
            }
        }
    }
    m_step(X, log_resp);
}

Estimator& BayesianGaussianMixture::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (X.rows() < 2 || X.rows() < n_components_) {
        throw std::invalid_argument("Expected n_samples >= n_components and at least 2 samples");
    }
    if (weight_concentration_prior_type_ != "dirichlet_process" &&
        weight_concentration_prior_type_ != "dirichlet_distribution") {
        throw std::invalid_argument("weight_concentration_prior_type must be dirichlet_process or dirichlet_distribution");
    }
    n_features_ = static_cast<int>(X.cols());
    const bool resume = warm_start_ && fitted_;
    const int restarts = resume ? 1 : n_init_;
    double best_bound = -std::numeric_limits<double>::infinity();
    VectorXd best_weights;
    MatrixXd best_means;
    std::vector<MatrixXd> best_cov;
    std::vector<MatrixXd> best_full;
    MatrixXd best_tied;
    MatrixXd best_diag;
    VectorXd best_spherical;
    VectorXd best_precision;
    VectorXd best_dof;
    VectorXd best_a;
    VectorXd best_b;
    int best_iter = 0;
    for (int restart = 0; restart < restarts; ++restart) {
        if (!resume) {
            initialize_parameters(X, random_state_ >= 0 ? random_state_ + restart : random_state_);
        }
        double lower = resume ? lower_bound_ : -std::numeric_limits<double>::infinity();
        int iteration = 0;
        for (int step = 1; step <= max_iter_; ++step) {
            const double previous = lower;
            MatrixXd weighted = estimate_log_prob(X);
            const VectorXd component_logs = estimate_log_weights();
            for (int component = 0; component < n_components_; ++component) {
                weighted.col(component).array() += component_logs(component);
            }
            VectorXd log_norm;
            const MatrixXd log_resp = logsumexp_normalize(weighted, log_norm);
            m_step(X, log_resp);
            lower = compute_lower_bound(log_resp);
            iteration = step;
            if (std::abs(lower - previous) < tol_) {
                break;
            }
        }
        if (!std::isfinite(best_bound) || lower > best_bound) {
            best_bound = lower;
            best_weights = weights_;
            best_means = means_;
            best_cov = covariances_;
            best_full = precisions_full_;
            best_tied = precision_tied_;
            best_diag = precision_diag_;
            best_spherical = precision_spherical_;
            best_precision = mean_precision_;
            best_dof = degrees_of_freedom_;
            best_a = weight_a_;
            best_b = weight_b_;
            best_iter = iteration;
        }
    }
    weights_ = best_weights;
    means_ = best_means;
    covariances_ = best_cov;
    precisions_full_ = best_full;
    precision_tied_ = best_tied;
    precision_diag_ = best_diag;
    precision_spherical_ = best_spherical;
    mean_precision_ = best_precision;
    degrees_of_freedom_ = best_dof;
    weight_a_ = best_a;
    weight_b_ = best_b;
    lower_bound_ = best_bound;
    n_iter_ = best_iter;
    fitted_ = true;
    return *this;
}

VectorXd BayesianGaussianMixture::score_samples(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("BayesianGaussianMixture must be fitted before score_samples");
    }
    MatrixXd weighted = estimate_log_prob(X);
    const VectorXd logs = estimate_log_weights();
    for (int component = 0; component < n_components_; ++component) {
        weighted.col(component).array() += logs(component);
    }
    VectorXd scores(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        scores(row) = logsumexp_row(weighted.row(row).transpose());
    }
    return scores;
}

MatrixXd BayesianGaussianMixture::predict_proba(const MatrixXd& X) const {
    MatrixXd weighted = estimate_log_prob(X);
    const VectorXd logs = estimate_log_weights();
    for (int component = 0; component < n_components_; ++component) {
        weighted.col(component).array() += logs(component);
    }
    VectorXd log_norm;
    return logsumexp_normalize(weighted, log_norm).array().exp().matrix();
}

VectorXi BayesianGaussianMixture::predict(const MatrixXd& X) const {
    const MatrixXd probability = predict_proba(X);
    VectorXi labels(probability.rows());
    for (int row = 0; row < probability.rows(); ++row) {
        int best = 0;
        probability.row(row).maxCoeff(&best);
        labels(row) = best;
    }
    return labels;
}

Params BayesianGaussianMixture::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"max_iter", std::to_string(max_iter_)},
            {"tol", std::to_string(tol_)},
            {"weight_concentration_prior", std::to_string(weight_concentration_prior_)},
            {"random_state", std::to_string(random_state_)},
            {"covariance_type", covariance_type_},
            {"reg_covar", std::to_string(reg_covar_)},
            {"n_init", std::to_string(n_init_)},
            {"init_params", init_params_},
            {"weight_concentration_prior_type", weight_concentration_prior_type_},
            {"mean_precision_prior", std::to_string(mean_precision_prior_)},
            {"degrees_of_freedom_prior", std::to_string(degrees_of_freedom_prior_)},
            {"warm_start", warm_start_ ? "true" : "false"}};
}

Estimator& BayesianGaussianMixture::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    weight_concentration_prior_ = utils::get_param_double(params, "weight_concentration_prior", weight_concentration_prior_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    covariance_type_ = utils::get_param_string(params, "covariance_type", covariance_type_);
    reg_covar_ = utils::get_param_double(params, "reg_covar", reg_covar_);
    n_init_ = utils::get_param_int(params, "n_init", n_init_);
    init_params_ = utils::get_param_string(params, "init_params", init_params_);
    weight_concentration_prior_type_ =
        utils::get_param_string(params, "weight_concentration_prior_type", weight_concentration_prior_type_);
    mean_precision_prior_ = utils::get_param_double(params, "mean_precision_prior", mean_precision_prior_);
    degrees_of_freedom_prior_ = utils::get_param_double(params, "degrees_of_freedom_prior", degrees_of_freedom_prior_);
    warm_start_ = utils::get_param_bool(params, "warm_start", warm_start_);
    return *this;
}

} // namespace mixture
} // namespace ingenuityml
