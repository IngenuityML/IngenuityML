#include "ingenuityml/outlier_detection.hpp"
#include "ingenuityml/base.hpp"
#include <random>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace ingenuityml {
namespace outlier_detection {

// IsolationForest implementation

IsolationForest::IsolationForest(
    int n_estimators,
    int max_samples,
    double contamination,
    int random_state,
    double max_features,
    bool bootstrap,
    bool warm_start
) : n_estimators_(n_estimators), max_samples_(max_samples),
    contamination_(contamination), random_state_(random_state), max_features_(max_features), bootstrap_(bootstrap),
    warm_start_(warm_start), fitted_(false), offset_(-0.5), max_samples_used_(0) {
    if (n_estimators_ < 1) {
        throw std::invalid_argument("n_estimators must be at least 1");
    }
    if (!(max_features_ > 0.0)) {
        throw std::invalid_argument("max_features must be positive");
    }
}

IsolationForest::IsolationForest(int n_estimators, double contamination, int random_state)
    : IsolationForest(n_estimators, -1, contamination, random_state) {}

std::unique_ptr<tree::TreeNode> IsolationForest::build_isolation_tree(
    const MatrixXd& X, const std::vector<int>& samples, const std::vector<int>& features, int depth, int max_depth,
    std::mt19937& rng) {
    
    if (samples.size() <= 1 || depth >= max_depth || features.empty()) {
        auto leaf = std::make_unique<tree::TreeNode>();
        leaf->is_leaf = true;
        leaf->value = static_cast<double>(depth);
        leaf->class_label = static_cast<int>(samples.size());
        return leaf;
    }
    
    std::uniform_int_distribution<int> feature_dist(0, static_cast<int>(features.size()) - 1);
    int feature = features[static_cast<size_t>(feature_dist(rng))];
    
    // Find min and max for this feature
    double min_val = X(samples[0], feature);
    double max_val = X(samples[0], feature);
    for (int idx : samples) {
        if (X(idx, feature) < min_val) min_val = X(idx, feature);
        if (X(idx, feature) > max_val) max_val = X(idx, feature);
    }
    
    if (min_val >= max_val) {
        auto leaf = std::make_unique<tree::TreeNode>();
        leaf->is_leaf = true;
        leaf->value = static_cast<double>(depth);
        leaf->class_label = static_cast<int>(samples.size());
        return leaf;
    }
    
    // Random threshold
    std::uniform_real_distribution<double> threshold_dist(min_val, max_val);
    double threshold = threshold_dist(rng);
    
    // Split samples
    std::vector<int> left_samples, right_samples;
    for (int idx : samples) {
        if (X(idx, feature) <= threshold) {
            left_samples.push_back(idx);
        } else {
            right_samples.push_back(idx);
        }
    }
    
    auto node = std::make_unique<tree::TreeNode>();
    node->is_leaf = false;
    node->feature_index = feature;
    node->threshold = threshold;
    
    node->left = build_isolation_tree(X, left_samples, features, depth + 1, max_depth, rng);
    node->right = build_isolation_tree(X, right_samples, features, depth + 1, max_depth, rng);
    
    return node;
}

double IsolationForest::path_length(const tree::TreeNode* node, const VectorXd& sample, int depth) const {
    if (node->is_leaf) {
        const int remaining = std::max(node->class_label, 1);
        if (remaining <= 1) {
            return static_cast<double>(depth);
        }
        const double size = static_cast<double>(remaining);
        const double correction = 2.0 * (std::log(size - 1.0) + 0.5772156649) - 2.0 * (size - 1.0) / size;
        return static_cast<double>(depth) + correction;
    }
    
    if (sample(node->feature_index) <= node->threshold) {
        return path_length(node->left.get(), sample, depth + 1);
    } else {
        return path_length(node->right.get(), sample, depth + 1);
    }
}

Estimator& IsolationForest::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& IsolationForest::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X(X);
    (void)y;
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    if (sample_weight.size() != 0 && sample_weight.size() != n_samples) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    int feature_count = max_features_ > 1.0 ? static_cast<int>(max_features_)
                                            : std::max(1, static_cast<int>(max_features_ * static_cast<double>(n_features)));
    feature_count = std::min(feature_count, n_features);
    int max_samples_actual = (max_samples_ > 0 && max_samples_ < n_samples) ? max_samples_ : n_samples;
    max_samples_used_ = max_samples_actual;
    const int max_depth = static_cast<int>(std::ceil(std::log2(std::max(2, max_samples_actual))));
    if (!warm_start_ || trees_.empty()) {
        trees_.clear();
        tree_features_.clear();
    }
    std::mt19937 rng;
    if (random_state_ >= 0) {
        rng.seed(static_cast<unsigned>(random_state_ + static_cast<int>(trees_.size())));
    } else {
        std::random_device rd;
        rng.seed(rd());
    }
    VectorXd weights = sample_weight.size() == 0 ? VectorXd::Ones(n_samples) : sample_weight;
    double weight_sum = 0.0;
    for (int row = 0; row < n_samples; ++row) {
        if (weights(row) < 0.0) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
        weight_sum += weights(row);
    }
    if (!(weight_sum > 0.0)) {
        throw std::invalid_argument("sample_weight must have a positive sum");
    }
    std::vector<double> cumulative(static_cast<size_t>(n_samples));
    double running = 0.0;
    for (int row = 0; row < n_samples; ++row) {
        running += weights(row) / weight_sum;
        cumulative[static_cast<size_t>(row)] = running;
    }
    auto draw_index = [&](std::mt19937& generator) {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double draw = uniform(generator);
        const auto found = std::upper_bound(cumulative.begin(), cumulative.end(), draw);
        int index = static_cast<int>(std::distance(cumulative.begin(), found));
        return std::min(index, n_samples - 1);
    };
    while (static_cast<int>(trees_.size()) < n_estimators_) {
        std::vector<int> sample_indices;
        sample_indices.reserve(static_cast<size_t>(max_samples_actual));
        if (bootstrap_ || sample_weight.size() != 0) {
            for (int draw = 0; draw < max_samples_actual; ++draw) {
                sample_indices.push_back(draw_index(rng));
            }
        } else {
            std::vector<int> all_indices(static_cast<size_t>(n_samples));
            std::iota(all_indices.begin(), all_indices.end(), 0);
            std::shuffle(all_indices.begin(), all_indices.end(), rng);
            sample_indices.assign(all_indices.begin(), all_indices.begin() + max_samples_actual);
        }
        std::vector<int> features(static_cast<size_t>(n_features));
        std::iota(features.begin(), features.end(), 0);
        std::shuffle(features.begin(), features.end(), rng);
        features.resize(static_cast<size_t>(feature_count));
        tree_features_.push_back(features);
        trees_.push_back(build_isolation_tree(X, sample_indices, features, 0, max_depth, rng));
    }
    if (static_cast<int>(trees_.size()) > n_estimators_) {
        trees_.resize(static_cast<size_t>(n_estimators_));
        tree_features_.resize(static_cast<size_t>(n_estimators_));
    }
    fitted_ = true;
    if (contamination_ < 0.0) {
        offset_ = -0.5;
    } else {
        VectorXd training_scores = score_samples(X);
        std::vector<double> sorted(static_cast<size_t>(training_scores.size()));
        for (int row = 0; row < training_scores.size(); ++row) {
            sorted[static_cast<size_t>(row)] = training_scores(row);
        }
        std::sort(sorted.begin(), sorted.end());
        const double position = contamination_ * static_cast<double>(sorted.size() - 1);
        const int lower = static_cast<int>(std::floor(position));
        const int upper = std::min(lower + 1, static_cast<int>(sorted.size()) - 1);
        const double fraction = position - static_cast<double>(lower);
        offset_ = sorted[static_cast<size_t>(lower)] * (1.0 - fraction) + sorted[static_cast<size_t>(upper)] * fraction;
    }
    return *this;
}

VectorXd IsolationForest::score_samples(const MatrixXd& X) const {
    if (!fitted_ && trees_.empty()) {
        throw std::runtime_error("IsolationForest must be fitted before score_samples");
    }
    const double size = static_cast<double>(std::max(max_samples_used_, 2));
    const double normalizer = 2.0 * (std::log(size - 1.0) + 0.5772156649) - 2.0 * (size - 1.0) / size;
    VectorXd scores(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        double average = 0.0;
        for (const auto& tree : trees_) {
            average += path_length(tree.get(), X.row(row), 0);
        }
        average /= static_cast<double>(std::max<size_t>(trees_.size(), 1));
        scores(row) = -std::pow(2.0, -average / normalizer);
    }
    return scores;
}

VectorXd IsolationForest::decision_function(const MatrixXd& X) const {
    return score_samples(X).array() - offset_;
}

VectorXi IsolationForest::predict(const MatrixXd& X) const {
    VectorXd scores = decision_function(X);
    VectorXi predictions(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        predictions(row) = scores(row) < 0.0 ? -1 : 1;
    }
    return predictions;
}

VectorXi IsolationForest::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return predict(X);
}

Params IsolationForest::get_params() const {
    Params params;
    params["n_estimators"] = std::to_string(n_estimators_);
    params["max_samples"] = std::to_string(max_samples_);
    params["contamination"] = std::to_string(contamination_);
    params["random_state"] = std::to_string(random_state_);
    params["max_features"] = std::to_string(max_features_);
    params["bootstrap"] = bootstrap_ ? "true" : "false";
    params["warm_start"] = warm_start_ ? "true" : "false";
    return params;
}

Estimator& IsolationForest::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    max_samples_ = utils::get_param_int(params, "max_samples", max_samples_);
    contamination_ = utils::get_param_double(params, "contamination", contamination_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    max_features_ = utils::get_param_double(params, "max_features", max_features_);
    bootstrap_ = utils::get_param_bool(params, "bootstrap", bootstrap_);
    warm_start_ = utils::get_param_bool(params, "warm_start", warm_start_);
    return *this;
}

namespace {

double lof_distance(
    const Eigen::VectorXd& left,
    const Eigen::VectorXd& right,
    const std::string& metric,
    int p,
    const std::vector<double>& weights
) {
    const bool weighted = !weights.empty();
    if (weighted && static_cast<int>(weights.size()) != left.size()) {
        throw std::invalid_argument("metric_params weight length must equal n_features");
    }
    if (metric == "euclidean" || (metric == "minkowski" && p == 2 && !weighted)) {
        return (left - right).norm();
    }
    if (metric == "manhattan" || (metric == "minkowski" && p == 1 && !weighted)) {
        return (left - right).lpNorm<1>();
    }
    if ((metric == "chebyshev" || metric == "infinity") && !weighted) {
        return (left - right).lpNorm<Eigen::Infinity>();
    }
    if (metric != "minkowski") {
        throw std::invalid_argument("metric must be minkowski, euclidean, manhattan, or chebyshev");
    }
    if (p < 1) {
        throw std::invalid_argument("p must be at least 1");
    }
    double total = 0.0;
    for (int feature = 0; feature < left.size(); ++feature) {
        const double weight = weighted ? weights[static_cast<size_t>(feature)] : 1.0;
        total += weight * std::pow(std::abs(left(feature) - right(feature)), p);
    }
    return std::pow(total, 1.0 / static_cast<double>(p));
}

double linear_percentile(std::vector<double> values, double percent) {
    if (values.empty()) {
        throw std::invalid_argument("percentile of an empty sample is undefined");
    }
    std::sort(values.begin(), values.end());
    if (values.size() == 1) {
        return values.front();
    }
    const double position = (static_cast<double>(values.size()) - 1.0) * percent / 100.0;
    const int lower = static_cast<int>(std::floor(position));
    const double fraction = position - static_cast<double>(lower);
    if (lower >= static_cast<int>(values.size()) - 1) {
        return values.back();
    }
    return values[static_cast<size_t>(lower)] * (1.0 - fraction)
        + values[static_cast<size_t>(lower + 1)] * fraction;
}

}

LocalOutlierFactor::LocalOutlierFactor(
    int n_neighbors,
    const std::string& metric,
    double contamination,
    bool novelty,
    int p,
    const std::vector<double>& feature_weights,
    const std::string& algorithm,
    int leaf_size,
    bool auto_contamination
) : n_neighbors_(n_neighbors), metric_(metric), contamination_(contamination),
    novelty_(novelty), p_(p), feature_weights_(feature_weights), algorithm_(algorithm),
    leaf_size_(leaf_size), auto_contamination_(auto_contamination), fitted_(false),
    offset_(-1.5), n_neighbors_used_(1) {
    if (n_neighbors_ < 1) {
        throw std::invalid_argument("n_neighbors must be at least 1");
    }
    if (algorithm_ != "auto" && algorithm_ != "brute" && algorithm_ != "kd_tree" && algorithm_ != "ball_tree") {
        throw std::invalid_argument("algorithm must be auto, brute, kd_tree, or ball_tree");
    }
    if (leaf_size_ < 1) {
        throw std::invalid_argument("leaf_size must be at least 1");
    }
    if (!feature_weights_.empty() && algorithm_ != "brute") {
        throw std::invalid_argument("metric_params weight is only valid for algorithm='brute'");
    }
    if (!auto_contamination_ && (contamination_ <= 0.0 || contamination_ > 0.5)) {
        throw std::invalid_argument("contamination must be in (0, 0.5]");
    }
}

void LocalOutlierFactor::require_novelty(const char* method) const {
    if (!novelty_) {
        throw std::runtime_error(
            std::string(method) + " is not available when novelty=False. "
            "Use fit_predict on training data, or novelty=True to score new data."
        );
    }
}

void LocalOutlierFactor::neighbors_of(
    const MatrixXd& queries,
    bool exclude_aligned_self,
    MatrixXd& distances,
    MatrixXi& indices
) const {
    const int queries_count = static_cast<int>(queries.rows());
    const int samples = static_cast<int>(X_fitted_.rows());
    distances.resize(queries_count, n_neighbors_used_);
    indices.resize(queries_count, n_neighbors_used_);
    std::vector<std::pair<double, int>> ranked;
    ranked.reserve(static_cast<size_t>(samples));
    for (int query = 0; query < queries_count; ++query) {
        ranked.clear();
        for (int sample = 0; sample < samples; ++sample) {
            if (exclude_aligned_self && sample == query) {
                continue;
            }
            ranked.emplace_back(
                lof_distance(queries.row(query), X_fitted_.row(sample), metric_, p_, feature_weights_),
                sample
            );
        }
        const int keep = std::min(n_neighbors_used_, static_cast<int>(ranked.size()));
        std::partial_sort(ranked.begin(), ranked.begin() + keep, ranked.end());
        for (int neighbor = 0; neighbor < n_neighbors_used_; ++neighbor) {
            distances(query, neighbor) = ranked[static_cast<size_t>(neighbor)].first;
            indices(query, neighbor) = ranked[static_cast<size_t>(neighbor)].second;
        }
    }
}

VectorXd LocalOutlierFactor::reachability_density(
    const MatrixXd& distances,
    const MatrixXi& indices
) const {
    VectorXd density(distances.rows());
    for (int query = 0; query < distances.rows(); ++query) {
        double total = 0.0;
        for (int neighbor = 0; neighbor < n_neighbors_used_; ++neighbor) {
            const int sample = indices(query, neighbor);
            const double k_distance = neighbor_distances_(sample, n_neighbors_used_ - 1);
            total += std::max(distances(query, neighbor), k_distance);
        }
        density(query) = 1.0 / (total / static_cast<double>(n_neighbors_used_) + 1e-10);
    }
    return density;
}

Estimator& LocalOutlierFactor::fit(const MatrixXd& X, const VectorXd& /*y*/) {
    validation::check_X(X);
    if (X.rows() < 2) {
        throw std::invalid_argument("LocalOutlierFactor requires at least two samples");
    }
    X_fitted_ = X;
    n_neighbors_used_ = std::max(1, std::min(n_neighbors_, static_cast<int>(X.rows()) - 1));
    MatrixXi neighbor_indices;
    neighbors_of(X_fitted_, true, neighbor_distances_, neighbor_indices);
    lrd_ = reachability_density(neighbor_distances_, neighbor_indices);
    negative_outlier_factor_ = VectorXd::Zero(X.rows());
    for (int sample = 0; sample < X.rows(); ++sample) {
        double total = 0.0;
        for (int neighbor = 0; neighbor < n_neighbors_used_; ++neighbor) {
            total += lrd_(neighbor_indices(sample, neighbor)) / lrd_(sample);
        }
        negative_outlier_factor_(sample) = -total / static_cast<double>(n_neighbors_used_);
    }
    if (auto_contamination_) {
        offset_ = -1.5;
    } else {
        std::vector<double> factors(
            negative_outlier_factor_.data(),
            negative_outlier_factor_.data() + negative_outlier_factor_.size()
        );
        offset_ = linear_percentile(std::move(factors), 100.0 * contamination_);
    }
    fitted_ = true;
    return *this;
}

VectorXd LocalOutlierFactor::score_samples(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LocalOutlierFactor must be fitted before score_samples");
    }
    require_novelty("score_samples");
    validation::check_X(X);
    MatrixXd distances;
    MatrixXi indices;
    neighbors_of(X, false, distances, indices);
    const VectorXd query_density = reachability_density(distances, indices);
    VectorXd scores(X.rows());
    for (int sample = 0; sample < X.rows(); ++sample) {
        double total = 0.0;
        for (int neighbor = 0; neighbor < n_neighbors_used_; ++neighbor) {
            total += lrd_(indices(sample, neighbor)) / query_density(sample);
        }
        scores(sample) = -total / static_cast<double>(n_neighbors_used_);
    }
    return scores;
}

VectorXd LocalOutlierFactor::decision_function(const MatrixXd& X) const {
    require_novelty("decision_function");
    return score_samples(X).array() - offset_;
}

VectorXi LocalOutlierFactor::predict(const MatrixXd& X) const {
    require_novelty("predict");
    const VectorXd scores = decision_function(X);
    VectorXi predictions = VectorXi::Ones(X.rows());
    for (int sample = 0; sample < X.rows(); ++sample) {
        if (scores(sample) < 0.0) {
            predictions(sample) = -1;
        }
    }
    return predictions;
}

VectorXi LocalOutlierFactor::fit_predict(const MatrixXd& X) {
    if (novelty_) {
        throw std::runtime_error(
            "fit_predict is not available when novelty=True. Use novelty=False to label the training set."
        );
    }
    fit(X, VectorXd());
    VectorXi predictions = VectorXi::Ones(X.rows());
    for (int sample = 0; sample < X.rows(); ++sample) {
        if (negative_outlier_factor_(sample) < offset_) {
            predictions(sample) = -1;
        }
    }
    return predictions;
}

Params LocalOutlierFactor::get_params() const {
    Params params;
    params["n_neighbors"] = std::to_string(n_neighbors_);
    params["metric"] = metric_;
    params["contamination"] = auto_contamination_ ? "auto" : std::to_string(contamination_);
    params["novelty"] = novelty_ ? "true" : "false";
    params["p"] = std::to_string(p_);
    params["algorithm"] = algorithm_;
    params["leaf_size"] = std::to_string(leaf_size_);
    return params;
}

Estimator& LocalOutlierFactor::set_params(const Params& params) {
    n_neighbors_ = utils::get_param_int(params, "n_neighbors", n_neighbors_);
    metric_ = utils::get_param_string(params, "metric", metric_);
    if (params.count("contamination") && params.at("contamination") == "auto") {
        auto_contamination_ = true;
    } else {
        contamination_ = utils::get_param_double(params, "contamination", contamination_);
    }
    if (params.count("novelty")) {
        novelty_ = params.at("novelty") == "true";
    }
    p_ = utils::get_param_int(params, "p", p_);
    algorithm_ = utils::get_param_string(params, "algorithm", algorithm_);
    leaf_size_ = utils::get_param_int(params, "leaf_size", leaf_size_);
    return *this;
}

} // namespace outlier_detection
} // namespace ingenuityml
