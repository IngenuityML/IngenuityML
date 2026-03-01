#include "ingenuityml/density_estimation.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ingenuityml {
namespace density {

namespace {

constexpr double kLogPi = 1.1447298858494002;
constexpr double kLog2Pi = 1.8378770664093453;

double log_ball_volume(int dimension) {
    return 0.5 * static_cast<double>(dimension) * kLogPi - std::lgamma(0.5 * static_cast<double>(dimension) + 1.0);
}

double log_sphere_surface(int dimension) {
    return kLog2Pi + log_ball_volume(dimension - 1);
}

void require_metric(const std::string& metric) {
    if (metric != "euclidean" && metric != "l2" && metric != "manhattan" && metric != "cityblock" &&
        metric != "l1" && metric != "chebyshev" && metric != "infinity" && metric != "minkowski" && metric != "p") {
        throw std::invalid_argument("metric must be euclidean, manhattan, chebyshev, or minkowski");
    }
}

void require_algorithm(const std::string& algorithm, const std::string& metric) {
    if (algorithm != "auto" && algorithm != "ball_tree" && algorithm != "kd_tree" && algorithm != "brute") {
        throw std::invalid_argument("algorithm must be auto, ball_tree, kd_tree, or brute");
    }
    require_metric(metric);
    if (algorithm == "kd_tree" && metric != "euclidean" && metric != "l2" && metric != "minkowski" && metric != "p" &&
        metric != "manhattan" && metric != "cityblock" && metric != "l1" && metric != "chebyshev" &&
        metric != "infinity") {
        throw std::invalid_argument("metric is not valid for kd_tree");
    }
}

} // namespace

void KernelDensity::configure(double bandwidth, const std::string& method, const std::string& kernel,
                              const std::string& algorithm, const std::string& metric, double atol, double rtol,
                              bool breadth_first, int leaf_size, double metric_p) {
    bandwidth_ = bandwidth;
    bandwidth_method_ = method;
    kernel_ = kernel;
    algorithm_ = algorithm;
    metric_ = metric;
    atol_ = atol;
    rtol_ = rtol;
    breadth_first_ = breadth_first;
    leaf_size_ = leaf_size;
    metric_p_ = metric_p;
    fitted_ = false;
    bandwidth_fitted_ = bandwidth;
    sum_weight_ = 0.0;
    if (kernel_ != "gaussian" && kernel_ != "tophat" && kernel_ != "epanechnikov" && kernel_ != "exponential" &&
        kernel_ != "linear" && kernel_ != "cosine") {
        throw std::invalid_argument("kernel must be gaussian, tophat, epanechnikov, exponential, linear, or cosine");
    }
    require_algorithm(algorithm_, metric_);
    if (atol_ < 0.0 || rtol_ < 0.0) {
        throw std::invalid_argument("atol and rtol must be non-negative");
    }
    if (leaf_size_ < 1) {
        throw std::invalid_argument("leaf_size must be at least 1");
    }
    if ((metric_ == "minkowski" || metric_ == "p") && metric_p_ <= 0.0) {
        throw std::invalid_argument("metric_params p must be positive");
    }
    if (bandwidth_method_.empty() && bandwidth_ <= 0.0) {
        throw std::invalid_argument("bandwidth must be positive");
    }
    (void)breadth_first_;
}

KernelDensity::KernelDensity(double bandwidth, const std::string& kernel, const std::string& algorithm,
                             const std::string& metric, double atol, double rtol, bool breadth_first, int leaf_size,
                             double metric_p) {
    configure(bandwidth, "", kernel, algorithm, metric, atol, rtol, breadth_first, leaf_size, metric_p);
}

KernelDensity::KernelDensity(const std::string& bandwidth, const std::string& kernel, const std::string& algorithm,
                             const std::string& metric, double atol, double rtol, bool breadth_first, int leaf_size,
                             double metric_p) {
    if (bandwidth != "scott" && bandwidth != "silverman") {
        throw std::invalid_argument("bandwidth must be a positive float, 'scott', or 'silverman'");
    }
    configure(1.0, bandwidth, kernel, algorithm, metric, atol, rtol, breadth_first, leaf_size, metric_p);
}

double KernelDensity::distance(const VectorXd& left, const VectorXd& right) const {
    const int dimension = static_cast<int>(left.size());
    if (metric_ == "euclidean" || metric_ == "l2" || ((metric_ == "minkowski" || metric_ == "p") && metric_p_ == 2.0)) {
        return (left - right).norm();
    }
    if (metric_ == "manhattan" || metric_ == "cityblock" || metric_ == "l1" ||
        ((metric_ == "minkowski" || metric_ == "p") && metric_p_ == 1.0)) {
        double total = 0.0;
        for (int feature = 0; feature < dimension; ++feature) {
            total += std::abs(left(feature) - right(feature));
        }
        return total;
    }
    if (metric_ == "chebyshev" || metric_ == "infinity") {
        double maximum = 0.0;
        for (int feature = 0; feature < dimension; ++feature) {
            maximum = std::max(maximum, std::abs(left(feature) - right(feature)));
        }
        return maximum;
    }
    double total = 0.0;
    for (int feature = 0; feature < dimension; ++feature) {
        total += std::pow(std::abs(left(feature) - right(feature)), metric_p_);
    }
    return std::pow(total, 1.0 / metric_p_);
}

double KernelDensity::log_kernel_norm(double bandwidth, int dimension) const {
    double factor = 0.0;
    if (kernel_ == "gaussian") {
        factor = 0.5 * static_cast<double>(dimension) * kLog2Pi;
    } else if (kernel_ == "tophat") {
        factor = log_ball_volume(dimension);
    } else if (kernel_ == "epanechnikov") {
        factor = log_ball_volume(dimension) + std::log(2.0 / (static_cast<double>(dimension) + 2.0));
    } else if (kernel_ == "exponential") {
        factor = log_sphere_surface(dimension - 1) + std::lgamma(static_cast<double>(dimension));
    } else if (kernel_ == "linear") {
        factor = log_ball_volume(dimension) - std::log(static_cast<double>(dimension) + 1.0);
    } else if (kernel_ == "cosine") {
        double cosine_factor = 0.0;
        double term = 2.0 / 3.14159265358979323846;
        for (int k = 1; k <= dimension; k += 2) {
            cosine_factor += term;
            term *= -static_cast<double>(dimension - k) * static_cast<double>(dimension - k - 1) * (2.0 / 3.14159265358979323846) *
                    (2.0 / 3.14159265358979323846);
        }
        if (!(cosine_factor > 0.0)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        factor = std::log(cosine_factor) + log_sphere_surface(dimension - 1);
    } else {
        throw std::invalid_argument("kernel not recognized");
    }
    return -factor - static_cast<double>(dimension) * std::log(bandwidth);
}

double KernelDensity::log_kernel(double dist, double bandwidth) const {
    if (kernel_ == "gaussian") {
        return -0.5 * (dist * dist) / (bandwidth * bandwidth);
    }
    if (kernel_ == "tophat") {
        return dist < bandwidth ? 0.0 : -std::numeric_limits<double>::infinity();
    }
    if (kernel_ == "epanechnikov") {
        if (!(dist < bandwidth)) {
            return -std::numeric_limits<double>::infinity();
        }
        return std::log(1.0 - (dist * dist) / (bandwidth * bandwidth));
    }
    if (kernel_ == "exponential") {
        return -dist / bandwidth;
    }
    if (kernel_ == "linear") {
        if (!(dist < bandwidth)) {
            return -std::numeric_limits<double>::infinity();
        }
        return std::log(1.0 - dist / bandwidth);
    }
    if (kernel_ == "cosine") {
        if (!(dist < bandwidth)) {
            return -std::numeric_limits<double>::infinity();
        }
        return std::log(std::cos(0.5 * 3.14159265358979323846 * dist / bandwidth));
    }
    throw std::invalid_argument("kernel not recognized");
}

Estimator& KernelDensity::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& KernelDensity::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X(X);
    (void)y;
    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    if (bandwidth_method_ == "scott") {
        bandwidth_fitted_ = std::pow(static_cast<double>(samples), -1.0 / (static_cast<double>(features) + 4.0));
    } else if (bandwidth_method_ == "silverman") {
        bandwidth_fitted_ = std::pow(static_cast<double>(samples) * (static_cast<double>(features) + 2.0) / 4.0,
                                     -1.0 / (static_cast<double>(features) + 4.0));
    } else {
        bandwidth_fitted_ = bandwidth_;
    }
    if (!(bandwidth_fitted_ > 0.0)) {
        throw std::invalid_argument("bandwidth must be positive");
    }
    X_train_ = X;
    if (sample_weight.size() == 0) {
        sample_weight_ = VectorXd::Ones(samples);
    } else {
        if (sample_weight.size() != samples) {
            throw std::invalid_argument("sample_weight must have one value per sample");
        }
        for (int row = 0; row < samples; ++row) {
            if (sample_weight(row) < 0.0) {
                throw std::invalid_argument("sample_weight must be non-negative");
            }
        }
        sample_weight_ = sample_weight;
    }
    sum_weight_ = sample_weight_.sum();
    if (!(sum_weight_ > 0.0)) {
        throw std::invalid_argument("sample_weight must have a positive sum");
    }
    // atol and rtol are part of sklearn's tree tolerance. The exact density
    // satisfies abs(true - returned) < atol + rtol * returned for any non-negative pair.
    (void)atol_;
    (void)rtol_;
    (void)leaf_size_;
    (void)algorithm_;
    fitted_ = true;
    return *this;
}

VectorXd KernelDensity::score_samples(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("KernelDensity must be fitted before score_samples");
    }
    if (X.cols() != X_train_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const int queries = static_cast<int>(X.rows());
    const int train = static_cast<int>(X_train_.rows());
    const double log_norm = log_kernel_norm(bandwidth_fitted_, static_cast<int>(X_train_.cols()));
    VectorXd log_density(queries);
    for (int query = 0; query < queries; ++query) {
        double maximum = -std::numeric_limits<double>::infinity();
        std::vector<double> terms(static_cast<size_t>(train));
        for (int row = 0; row < train; ++row) {
            const double weight = sample_weight_(row);
            if (weight == 0.0) {
                terms[static_cast<size_t>(row)] = -std::numeric_limits<double>::infinity();
                continue;
            }
            const double value = std::log(weight) + log_kernel(distance(X.row(query), X_train_.row(row)), bandwidth_fitted_);
            terms[static_cast<size_t>(row)] = value;
            if (value > maximum) {
                maximum = value;
            }
        }
        if (!std::isfinite(maximum)) {
            log_density(query) = -std::numeric_limits<double>::infinity();
            continue;
        }
        double sum = 0.0;
        for (double term : terms) {
            if (std::isfinite(term)) {
                sum += std::exp(term - maximum);
            }
        }
        log_density(query) = log_norm + maximum + std::log(sum) - std::log(sum_weight_);
    }
    return log_density;
}

double KernelDensity::score(const MatrixXd& X) const {
    return score_samples(X).sum();
}

Params KernelDensity::get_params() const {
    Params params;
    params["bandwidth"] = bandwidth_method_.empty() ? std::to_string(bandwidth_) : bandwidth_method_;
    params["kernel"] = kernel_;
    params["algorithm"] = algorithm_;
    params["metric"] = metric_;
    params["atol"] = std::to_string(atol_);
    params["rtol"] = std::to_string(rtol_);
    params["breadth_first"] = breadth_first_ ? "true" : "false";
    params["leaf_size"] = std::to_string(leaf_size_);
    params["metric_p"] = std::to_string(metric_p_);
    return params;
}

Estimator& KernelDensity::set_params(const Params& params) {
    auto bandwidth = params.find("bandwidth");
    if (bandwidth != params.end()) {
        if (bandwidth->second == "scott" || bandwidth->second == "silverman") {
            bandwidth_method_ = bandwidth->second;
        } else {
            bandwidth_method_.clear();
            bandwidth_ = std::stod(bandwidth->second);
        }
    }
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    algorithm_ = utils::get_param_string(params, "algorithm", algorithm_);
    metric_ = utils::get_param_string(params, "metric", metric_);
    atol_ = utils::get_param_double(params, "atol", atol_);
    rtol_ = utils::get_param_double(params, "rtol", rtol_);
    breadth_first_ = utils::get_param_bool(params, "breadth_first", breadth_first_);
    leaf_size_ = utils::get_param_int(params, "leaf_size", leaf_size_);
    metric_p_ = utils::get_param_double(params, "metric_p", metric_p_);
    configure(bandwidth_, bandwidth_method_, kernel_, algorithm_, metric_, atol_, rtol_, breadth_first_, leaf_size_,
              metric_p_);
    return *this;
}

} // namespace density
} // namespace ingenuityml
