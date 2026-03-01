#include "ingenuityml/dbscan.hpp"
#include "ingenuityml/base.hpp"
#include <cmath>
#include <limits>
#include <vector>

namespace ingenuityml {
namespace cluster {

DBSCAN::DBSCAN(double eps, int min_samples, const std::string& metric, double p, const VectorXd& feature_weights,
               const std::string& algorithm, int leaf_size)
    : eps_(eps), min_samples_(min_samples), metric_(metric), p_(p), feature_weights_(feature_weights),
      algorithm_(algorithm), leaf_size_(leaf_size) {
    if (algorithm_ != "auto" && algorithm_ != "brute" && algorithm_ != "kd_tree" && algorithm_ != "ball_tree") {
        throw std::invalid_argument("algorithm must be 'auto', 'brute', 'kd_tree', or 'ball_tree'");
    }
    if (leaf_size_ < 1) {
        throw std::invalid_argument("leaf_size must be positive");
    }
    if (feature_weights_.size() != 0 && algorithm_ != "brute") {
        throw std::invalid_argument("metric_params w is only valid for algorithm='brute'");
    }
}

double DBSCAN::distance(const MatrixXd& X, int left, int right) const {
    if (left == right) {
        return 0.0;
    }
    const int features = static_cast<int>(X.cols());
    const bool weighted = feature_weights_.size() != 0;
    std::string effective = metric_;
    if (effective == "minkowski" && !weighted) {
        if (p_ == 1.0) {
            effective = "manhattan";
        } else if (p_ == 2.0) {
            effective = "euclidean";
        } else if (std::isinf(p_)) {
            effective = "chebyshev";
        }
    }
    if (effective == "euclidean" && !weighted) {
        return (X.row(left) - X.row(right)).norm();
    }
    if (effective == "manhattan" && !weighted) {
        return (X.row(left) - X.row(right)).cwiseAbs().sum();
    }
    if (effective == "chebyshev" && !weighted) {
        return (X.row(left) - X.row(right)).cwiseAbs().maxCoeff();
    }
    if (effective != "minkowski" && effective != "euclidean" && effective != "manhattan" && effective != "chebyshev") {
        throw std::invalid_argument("Unsupported metric: " + metric_);
    }
    if (!(p_ > 0.0) && !std::isinf(p_)) {
        throw std::invalid_argument("p must be positive");
    }
    if (std::isinf(p_)) {
        double value = 0.0;
        for (int feature = 0; feature < features; ++feature) {
            double term = std::abs(X(left, feature) - X(right, feature));
            if (weighted) {
                term *= feature_weights_(feature);
            }
            value = std::max(value, term);
        }
        return value;
    }
    double value = 0.0;
    for (int feature = 0; feature < features; ++feature) {
        double term = std::pow(std::abs(X(left, feature) - X(right, feature)), p_);
        if (weighted) {
            term *= feature_weights_(feature);
        }
        value += term;
    }
    return std::pow(value, 1.0 / p_);
}

std::vector<int> DBSCAN::region_query(const MatrixXd& X, int idx) const {
    std::vector<int> neighbors;
    const int n = static_cast<int>(X.rows());
    for (int other = 0; other < n; ++other) {
        if (distance(X, idx, other) <= eps_) {
            neighbors.push_back(other);
        }
    }
    return neighbors;
}

Estimator& DBSCAN::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& DBSCAN::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    (void)y;
    validation::check_X(X);
    if (eps_ <= 0.0) {
        throw std::invalid_argument("eps must be positive");
    }
    if (min_samples_ <= 0) {
        throw std::invalid_argument("min_samples must be positive");
    }
    if (metric_ != "euclidean" && metric_ != "minkowski" && metric_ != "manhattan" && metric_ != "chebyshev") {
        throw std::invalid_argument("Unsupported metric: " + metric_);
    }
    if (feature_weights_.size() != 0 && feature_weights_.size() != X.cols()) {
        throw std::invalid_argument("metric_params w must have one weight per feature");
    }
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }

    const int n = static_cast<int>(X.rows());
    std::vector<std::vector<int>> neighborhoods(static_cast<size_t>(n));
    std::vector<char> is_core(static_cast<size_t>(n), 0);
    for (int row = 0; row < n; ++row) {
        neighborhoods[static_cast<size_t>(row)] = region_query(X, row);
        double weight = 0.0;
        for (int neighbor : neighborhoods[static_cast<size_t>(row)]) {
            weight += sample_weight.size() == 0 ? 1.0 : sample_weight(neighbor);
        }
        is_core[static_cast<size_t>(row)] = weight >= static_cast<double>(min_samples_) ? 1 : 0;
    }

    labels_ = VectorXi::Constant(n, -1);
    std::vector<int> stack;
    int label_num = 0;
    for (int start = 0; start < n; ++start) {
        if (labels_(start) != -1 || !is_core[static_cast<size_t>(start)]) {
            continue;
        }
        int current = start;
        while (true) {
            if (labels_(current) == -1) {
                labels_(current) = label_num;
                if (is_core[static_cast<size_t>(current)]) {
                    for (int neighbor : neighborhoods[static_cast<size_t>(current)]) {
                        if (labels_(neighbor) == -1) {
                            stack.push_back(neighbor);
                        }
                    }
                }
            }
            if (stack.empty()) {
                break;
            }
            current = stack.back();
            stack.pop_back();
        }
        ++label_num;
    }

    fitted_ = true;
    return *this;
}

VectorXi DBSCAN::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return labels_;
}

Params DBSCAN::get_params() const {
    return {{"eps", std::to_string(eps_)},
            {"min_samples", std::to_string(min_samples_)},
            {"metric", metric_},
            {"p", std::to_string(p_)},
            {"algorithm", algorithm_},
            {"leaf_size", std::to_string(leaf_size_)}};
}

Estimator& DBSCAN::set_params(const Params& params) {
    eps_ = utils::get_param_double(params, "eps", eps_);
    min_samples_ = utils::get_param_int(params, "min_samples", min_samples_);
    if (params.count("metric")) metric_ = params.at("metric");
    p_ = utils::get_param_double(params, "p", p_);
    if (params.count("algorithm")) algorithm_ = params.at("algorithm");
    leaf_size_ = utils::get_param_int(params, "leaf_size", leaf_size_);
    return *this;
}

} // namespace cluster
} // namespace ingenuityml
