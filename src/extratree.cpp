#include "ingenuityml/extratree.hpp"
#include "ingenuityml/base.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <random>
#include <algorithm>

namespace {

constexpr uint32_t kRandMax = 2147483647u;
constexpr double kEpsilon = 2.2204460492503131e-16;
constexpr float kFeatureThreshold = 1e-7f;

class NumpyStream {
public:
    explicit NumpyStream(uint32_t seed) {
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

uint32_t our_rand_r(uint32_t& seed) {
    if (seed == 0) {
        seed = 1;
    }
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed % (kRandMax + 1u);
}

int rand_int(int low, int high, uint32_t& seed) {
    return low + static_cast<int>(our_rand_r(seed) % static_cast<uint32_t>(high - low));
}

double rand_uniform(double low, double high, uint32_t& seed) {
    return (high - low) * static_cast<double>(our_rand_r(seed)) / static_cast<double>(kRandMax) + low;
}

struct SplitSearch {
    bool found = false;
    int feature = -1;
    double threshold = 0.0;
    std::vector<int> left;
    std::vector<int> right;
    int n_constants = 0;
};

double gini_proxy(const std::vector<int>& left_counts, const std::vector<int>& right_counts) {
    const auto impurity = [](const std::vector<int>& counts) {
        double total = 0.0;
        double squares = 0.0;
        for (int count : counts) {
            const double value = static_cast<double>(count);
            total += value;
            squares += value * value;
        }
        return std::pair<double, double>{total, 1.0 - squares / (total * total)};
    };
    const auto left = impurity(left_counts);
    const auto right = impurity(right_counts);
    return -right.first * right.second - left.first * left.second;
}

template <typename Score>
SplitSearch random_split(const ingenuityml::MatrixXd& X, const std::vector<int>& samples, int max_features,
                         int min_samples_leaf, std::vector<int>& features, std::vector<int>& constant_features,
                         int n_constants, uint32_t& seed, Score score) {
    const int n_features = static_cast<int>(features.size());
    int frontier = n_features;
    int found_constants = 0;
    int drawn_constants = 0;
    int total_constants = n_constants;
    int visited = 0;
    SplitSearch best;
    best.n_constants = n_constants;
    double best_proxy = -std::numeric_limits<double>::infinity();
    while (frontier > total_constants &&
           (visited < max_features || visited <= found_constants + drawn_constants)) {
        ++visited;
        int draw = rand_int(drawn_constants, frontier - found_constants, seed);
        if (draw < n_constants) {
            std::swap(features[static_cast<size_t>(drawn_constants)], features[static_cast<size_t>(draw)]);
            ++drawn_constants;
            continue;
        }
        draw += found_constants;
        const int feature = features[static_cast<size_t>(draw)];
        float minimum = std::numeric_limits<float>::infinity();
        float maximum = -std::numeric_limits<float>::infinity();
        for (int sample : samples) {
            const float value = static_cast<float>(X(sample, feature));
            minimum = std::min(minimum, value);
            maximum = std::max(maximum, value);
        }
        if (maximum <= minimum + kFeatureThreshold) {
            std::swap(features[static_cast<size_t>(draw)], features[static_cast<size_t>(total_constants)]);
            ++found_constants;
            ++total_constants;
            continue;
        }
        --frontier;
        std::swap(features[static_cast<size_t>(frontier)], features[static_cast<size_t>(draw)]);
        double threshold = rand_uniform(static_cast<double>(minimum), static_cast<double>(maximum), seed);
        if (threshold == static_cast<double>(maximum)) {
            threshold = static_cast<double>(minimum);
        }
        std::vector<int> ordered = samples;
        int left_end = 0;
        int right_end = static_cast<int>(ordered.size());
        while (left_end < right_end) {
            if (static_cast<float>(X(ordered[static_cast<size_t>(left_end)], feature)) <= threshold) {
                ++left_end;
            } else {
                --right_end;
                std::swap(ordered[static_cast<size_t>(left_end)], ordered[static_cast<size_t>(right_end)]);
            }
        }
        std::vector<int> left(ordered.begin(), ordered.begin() + left_end);
        std::vector<int> right(ordered.begin() + left_end, ordered.end());
        if (static_cast<int>(left.size()) < min_samples_leaf || static_cast<int>(right.size()) < min_samples_leaf) {
            continue;
        }
        const double proxy = score(left, right);
        if (proxy > best_proxy) {
            best_proxy = proxy;
            best.found = true;
            best.feature = feature;
            best.threshold = threshold;
            best.left = std::move(left);
            best.right = std::move(right);
        }
    }
    for (int index = 0; index < n_constants; ++index) {
        features[static_cast<size_t>(index)] = constant_features[static_cast<size_t>(index)];
    }
    for (int index = 0; index < found_constants; ++index) {
        constant_features[static_cast<size_t>(n_constants + index)] = features[static_cast<size_t>(n_constants + index)];
    }
    best.n_constants = total_constants;
    return best;
}

double node_variance(const ingenuityml::VectorXd& target, const std::vector<int>& samples) {
    double sum = 0.0;
    double square_sum = 0.0;
    for (int sample : samples) {
        const double value = target(sample);
        sum += value;
        square_sum += value * value;
    }
    const double count = static_cast<double>(samples.size());
    const double mean = sum / count;
    return square_sum / count - mean * mean;
}

double weighted_variance(const ingenuityml::VectorXd& target, const std::vector<int>& samples, const double* weights) {
    double sum = 0.0;
    double square_sum = 0.0;
    double total = 0.0;
    for (int sample : samples) {
        const double weight = weights[sample];
        const double value = target(sample);
        const double weighted = weight * value;
        sum += weighted;
        square_sum += weighted * value;
        total += weight;
    }
    const double mean = sum / total;
    return square_sum / total - mean * mean;
}

double node_gini(const std::vector<int>& labels, const std::vector<int>& samples, int n_classes) {
    std::vector<double> counts(static_cast<size_t>(n_classes), 0.0);
    for (int sample : samples) {
        counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])] += 1.0;
    }
    double squares = 0.0;
    for (double count : counts) {
        squares += count * count;
    }
    const double total = static_cast<double>(samples.size());
    return 1.0 - squares / (total * total);
}

std::unique_ptr<ingenuityml::tree::TreeNode> make_leaf(const std::vector<int>& class_ids, const std::vector<int>& labels,
                                                       const std::vector<int>& samples) {
    auto leaf = std::make_unique<ingenuityml::tree::TreeNode>();
    leaf->is_leaf = true;
    std::vector<int> counts(class_ids.size(), 0);
    for (int sample : samples) {
        const int coded = labels[static_cast<size_t>(sample)];
        ++counts[static_cast<size_t>(coded)];
        leaf->class_counts[class_ids[static_cast<size_t>(coded)]] += 1;
    }
    int best_count = -1;
    int best_class = 0;
    for (int index = 0; index < static_cast<int>(counts.size()); ++index) {
        if (counts[static_cast<size_t>(index)] > best_count) {
            best_count = counts[static_cast<size_t>(index)];
            best_class = class_ids[static_cast<size_t>(index)];
        }
    }
    leaf->class_label = best_class;
    leaf->value = static_cast<double>(best_count) / static_cast<double>(samples.size());
    return leaf;
}

double gini_proxy_weighted(const std::vector<double>& left_counts, const std::vector<double>& right_counts) {
    const auto impurity = [](const std::vector<double>& counts) {
        double total = 0.0;
        double squares = 0.0;
        for (double value : counts) {
            total += value;
            squares += value * value;
        }
        return std::pair<double, double>{total, 1.0 - squares / (total * total)};
    };
    const auto left = impurity(left_counts);
    const auto right = impurity(right_counts);
    return -right.first * right.second - left.first * left.second;
}

double weighted_gini(const std::vector<int>& labels, const std::vector<int>& samples, int n_classes, const double* weights) {
    std::vector<double> counts(static_cast<size_t>(n_classes), 0.0);
    double total = 0.0;
    for (int sample : samples) {
        const double weight = weights[sample];
        counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])] += weight;
        total += weight;
    }
    double squares = 0.0;
    for (double count : counts) {
        squares += count * count;
    }
    return 1.0 - squares / (total * total);
}

std::unique_ptr<ingenuityml::tree::TreeNode> make_weighted_leaf(const std::vector<int>& class_ids, const std::vector<int>& labels,
                                                               const std::vector<int>& samples, const double* weights) {
    auto leaf = std::make_unique<ingenuityml::tree::TreeNode>();
    leaf->is_leaf = true;
    std::vector<double> counts(class_ids.size(), 0.0);
    double total = 0.0;
    for (int sample : samples) {
        const int coded = labels[static_cast<size_t>(sample)];
        const double weight = weights[sample];
        counts[static_cast<size_t>(coded)] += weight;
        total += weight;
        leaf->class_counts[class_ids[static_cast<size_t>(coded)]] += static_cast<int>(weight);
    }
    double best_count = -1.0;
    int best_class = class_ids.empty() ? 0 : class_ids.front();
    for (int index = 0; index < static_cast<int>(counts.size()); ++index) {
        if (counts[static_cast<size_t>(index)] > best_count) {
            best_count = counts[static_cast<size_t>(index)];
            best_class = class_ids[static_cast<size_t>(index)];
        }
    }
    leaf->class_label = best_class;
    leaf->value = best_count / total;
    return leaf;
}

}  // namespace

namespace ingenuityml {
namespace tree {

// ExtraTreeClassifier implementation

ExtraTreeClassifier::ExtraTreeClassifier(
    int max_depth,
    int min_samples_split,
    int min_samples_leaf,
    int max_features,
    int random_state,
    const std::string& criterion,
    const std::string& splitter,
    double min_weight_fraction_leaf,
    int max_leaf_nodes,
    double min_impurity_decrease,
    const std::string& class_weight,
    const std::vector<int>& class_weight_labels,
    const std::vector<double>& class_weight_values,
    double ccp_alpha,
    const std::vector<int>& monotonic_cst
) : max_depth_(max_depth), min_samples_split_(min_samples_split),
    min_samples_leaf_(min_samples_leaf), max_features_(max_features),
    random_state_(random_state), criterion_(criterion), splitter_(splitter),
    min_weight_fraction_leaf_(min_weight_fraction_leaf), max_leaf_nodes_(max_leaf_nodes),
    min_impurity_decrease_(min_impurity_decrease), class_weight_(class_weight),
    class_weight_labels_(class_weight_labels), class_weight_values_(class_weight_values),
    ccp_alpha_(ccp_alpha), monotonic_cst_(monotonic_cst), fitted_(false), n_features_(0), n_classes_(0) {
    if (criterion != "gini" && criterion != "entropy" && criterion != "log_loss") {
        throw std::invalid_argument("criterion must be 'gini', 'entropy', or 'log_loss'");
    }
    if (splitter != "random" && splitter != "best") {
        throw std::invalid_argument("splitter must be 'best' or 'random'");
    }
    if (min_weight_fraction_leaf < 0.0 || min_weight_fraction_leaf > 0.5) {
        throw std::invalid_argument("min_weight_fraction_leaf must be in [0, 0.5]");
    }
    if (max_leaf_nodes != -1 && max_leaf_nodes < 2) {
        throw std::invalid_argument("max_leaf_nodes must be None or at least 2");
    }
    if (ccp_alpha < 0.0) {
        throw std::invalid_argument("ccp_alpha must be non-negative");
    }
}

Estimator& ExtraTreeClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& ExtraTreeClassifier::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    VectorXd owned_weights;
    const double* weights = nullptr;
    if (sample_weight.size() != 0) {
        if (sample_weight.size() != X.rows()) {
            throw std::invalid_argument("sample_weight must have one entry per sample");
        }
        for (Eigen::Index row = 0; row < sample_weight.size(); ++row) {
            if (!(sample_weight(row) >= 0.0)) {
                throw std::invalid_argument("sample_weight must be non-negative");
            }
        }
        owned_weights = sample_weight;
        weights = owned_weights.data();
    }
    n_features_ = static_cast<int>(X.cols());
    std::set<int> unique_classes;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        unique_classes.insert(static_cast<int>(y(row)));
    }
    classes_.resize(static_cast<Eigen::Index>(unique_classes.size()));
    std::vector<int> class_ids;
    std::vector<int> labels(static_cast<size_t>(X.rows()), 0);
    int class_index = 0;
    for (int label : unique_classes) {
        classes_(class_index) = label;
        class_ids.push_back(label);
        ++class_index;
    }
    n_classes_ = static_cast<int>(class_ids.size());
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        labels[static_cast<size_t>(row)] =
            static_cast<int>(std::find(class_ids.begin(), class_ids.end(), static_cast<int>(y(row))) - class_ids.begin());
    }
    if (class_weight_ != "none") {
        if (owned_weights.size() == 0) {
            owned_weights = VectorXd::Ones(X.rows());
        }
        std::vector<double> multipliers(static_cast<size_t>(n_classes_), 1.0);
        if (class_weight_ == "balanced") {
            std::vector<int> counts(static_cast<size_t>(n_classes_), 0);
            for (int label : labels) {
                ++counts[static_cast<size_t>(label)];
            }
            for (int cls = 0; cls < n_classes_; ++cls) {
                multipliers[static_cast<size_t>(cls)] =
                    static_cast<double>(X.rows()) / (static_cast<double>(n_classes_) * static_cast<double>(counts[static_cast<size_t>(cls)]));
            }
        } else if (class_weight_ == "dict") {
            for (int cls = 0; cls < n_classes_; ++cls) {
                const auto found = std::find(class_weight_labels_.begin(), class_weight_labels_.end(), class_ids[static_cast<size_t>(cls)]);
                if (found == class_weight_labels_.end()) {
                    continue;
                }
                multipliers[static_cast<size_t>(cls)] =
                    class_weight_values_[static_cast<size_t>(std::distance(class_weight_labels_.begin(), found))];
            }
        } else {
            throw std::invalid_argument("class_weight must be None, 'balanced', or a dict");
        }
        for (Eigen::Index row = 0; row < owned_weights.size(); ++row) {
            owned_weights(row) *= multipliers[static_cast<size_t>(labels[static_cast<size_t>(row)])];
        }
        weights = owned_weights.data();
    }
    int max_features = max_features_;
    if (max_features <= 0 || max_features > n_features_) {
        max_features = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(n_features_))));
    }
    NumpyStream numpy(static_cast<uint32_t>(random_state_));
    uint32_t seed = numpy.randint(kRandMax);
    std::vector<int> features(static_cast<size_t>(n_features_));
    std::iota(features.begin(), features.end(), 0);
    std::vector<int> constant_features = features;
    struct Task {
        std::vector<int> samples;
        int depth;
        int n_constants;
    };
    std::vector<Task> stack;
    std::vector<int> root_samples;
    if (weights == nullptr) {
        root_samples.resize(static_cast<size_t>(X.rows()));
        std::iota(root_samples.begin(), root_samples.end(), 0);
    } else {
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            if (weights[row] != 0.0) {
                root_samples.push_back(static_cast<int>(row));
            }
        }
    }
    stack.push_back({std::move(root_samples), 0, 0});
    std::vector<std::unique_ptr<TreeNode>*> slots;
    slots.push_back(&root_);
    while (!stack.empty()) {
        Task task = std::move(stack.back());
        stack.pop_back();
        std::unique_ptr<TreeNode>* slot = slots.back();
        slots.pop_back();
        const int count = static_cast<int>(task.samples.size());
        const double impurity = weights == nullptr ? node_gini(labels, task.samples, n_classes_)
                                                    : weighted_gini(labels, task.samples, n_classes_, weights);
        const bool limited_depth = max_depth_ >= 0 && task.depth >= max_depth_;
        const bool too_small = count < min_samples_split_ || count < 2 * min_samples_leaf_;
        if (limited_depth || too_small || impurity <= kEpsilon) {
            *slot = weights == nullptr ? make_leaf(class_ids, labels, task.samples)
                                       : make_weighted_leaf(class_ids, labels, task.samples, weights);
            (*slot)->impurity = impurity;
            (*slot)->weighted_samples = static_cast<double>(count);
            (*slot)->sample_count = count;
            continue;
        }
        SplitSearch split = random_split(
            X, task.samples, max_features, min_samples_leaf_, features, constant_features, task.n_constants, seed,
            [&](const std::vector<int>& left, const std::vector<int>& right) {
                const double min_weight_leaf = min_weight_fraction_leaf_ * static_cast<double>(X.rows());
                if (min_weight_fraction_leaf_ > 0.0) {
                    double left_weight = weights == nullptr ? static_cast<double>(left.size()) : 0.0;
                    double right_weight = weights == nullptr ? static_cast<double>(right.size()) : 0.0;
                    if (weights != nullptr) {
                        for (int sample : left) {
                            left_weight += weights[sample];
                        }
                        for (int sample : right) {
                            right_weight += weights[sample];
                        }
                    }
                    if (left_weight < min_weight_leaf || right_weight < min_weight_leaf) {
                        return -std::numeric_limits<double>::infinity();
                    }
                }
                const bool entropy = criterion_ == "entropy" || criterion_ == "log_loss";
                if (weights == nullptr) {
                    std::vector<int> left_counts(static_cast<size_t>(n_classes_), 0);
                    std::vector<int> right_counts(static_cast<size_t>(n_classes_), 0);
                    for (int sample : left) {
                        ++left_counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])];
                    }
                    for (int sample : right) {
                        ++right_counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])];
                    }
                    if (!entropy) {
                        return gini_proxy(left_counts, right_counts);
                    }
                    double score = 0.0;
                    const auto accumulate = [&](const std::vector<int>& counts) {
                        double total = 0.0;
                        for (int count : counts) {
                            total += static_cast<double>(count);
                        }
                        double impurity = 0.0;
                        for (int count : counts) {
                            if (count <= 0) {
                                continue;
                            }
                            const double probability = static_cast<double>(count) / total;
                            impurity -= probability * std::log(probability);
                        }
                        return -total * impurity;
                    };
                    score += accumulate(left_counts);
                    score += accumulate(right_counts);
                    return score;
                }
                std::vector<double> left_counts(static_cast<size_t>(n_classes_), 0.0);
                std::vector<double> right_counts(static_cast<size_t>(n_classes_), 0.0);
                for (int sample : left) {
                    left_counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])] += weights[sample];
                }
                for (int sample : right) {
                    right_counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])] += weights[sample];
                }
                return gini_proxy_weighted(left_counts, right_counts);
            });
        if (!split.found || (min_impurity_decrease_ > 0.0 && impurity <= min_impurity_decrease_)) {
            *slot = weights == nullptr ? make_leaf(class_ids, labels, task.samples)
                                       : make_weighted_leaf(class_ids, labels, task.samples, weights);
            if (*slot) {
                (*slot)->impurity = impurity;
                (*slot)->weighted_samples = static_cast<double>(count);
                (*slot)->sample_count = count;
            }
            continue;
        }
        auto node = std::make_unique<TreeNode>();
        node->feature_index = split.feature;
        node->threshold = split.threshold;
        node->impurity = impurity;
        node->weighted_samples = static_cast<double>(count);
        node->sample_count = count;
        stack.push_back({std::move(split.right), task.depth + 1, split.n_constants});
        slots.push_back(&node->right);
        stack.push_back({std::move(split.left), task.depth + 1, split.n_constants});
        slots.push_back(&node->left);
        *slot = std::move(node);
    }
    if (max_leaf_nodes_ >= 2) {
        limit_leaf_nodes(root_.get(), max_leaf_nodes_);
    }
    if (ccp_alpha_ > 0.0) {
        cost_complexity_prune(root_.get(), ccp_alpha_);
    }
    n_nodes_ = assign_node_ids(root_.get(), 0);
    fitted_ = true;
    return *this;
}

VectorXi ExtraTreeClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreeClassifier must be fitted before predict");
    }
    
    VectorXi predictions = VectorXi::Zero(X.rows());
    
    for (int i = 0; i < X.rows(); ++i) {
        TreeNode* node = root_.get();
        while (!node->is_leaf) {
            if (static_cast<float>(X(i, node->feature_index)) <= node->threshold) {
                node = node->left.get();
            } else {
                node = node->right.get();
            }
        }
        predictions(i) = node->class_label;
    }
    
    return predictions;
}

MatrixXd ExtraTreeClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreeClassifier must be fitted before predict_proba");
    }
    
    MatrixXd proba = MatrixXd::Zero(X.rows(), n_classes_);
    
    for (int i = 0; i < X.rows(); ++i) {
        TreeNode* node = root_.get();
        while (!node->is_leaf) {
            if (static_cast<float>(X(i, node->feature_index)) <= node->threshold) {
                node = node->left.get();
            } else {
                node = node->right.get();
            }
        }
        
        // Convert class counts to probabilities
        int total = 0;
        for (const auto& [cls, count] : node->class_counts) {
            total += count;
        }
        
        for (int c = 0; c < n_classes_; ++c) {
            int class_label = classes_[c];
            auto it = node->class_counts.find(class_label);
            if (it != node->class_counts.end()) {
                proba(i, c) = static_cast<double>(it->second) / total;
            }
        }
    }
    
    return proba;
}

MatrixXd ExtraTreeClassifier::predict_log_proba(const MatrixXd& X) const {
    return predict_proba(X).array().log().matrix();
}

VectorXi ExtraTreeClassifier::apply(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreeClassifier must be fitted before apply");
    }
    VectorXi leaves(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        const TreeNode* node = root_.get();
        while (node != nullptr && !node->is_leaf) {
            node = static_cast<float>(X(row, node->feature_index)) <= node->threshold ? node->left.get() : node->right.get();
        }
        leaves(row) = node == nullptr ? -1 : node->node_id;
    }
    return leaves;
}

MatrixXi ExtraTreeClassifier::decision_path(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreeClassifier must be fitted before decision_path");
    }
    MatrixXi path = MatrixXi::Zero(X.rows(), std::max(n_nodes_, 1));
    for (int row = 0; row < X.rows(); ++row) {
        const TreeNode* node = root_.get();
        while (node != nullptr) {
            if (node->node_id >= 0 && node->node_id < path.cols()) {
                path(row, node->node_id) = 1;
            }
            if (node->is_leaf) {
                break;
            }
            node = static_cast<float>(X(row, node->feature_index)) <= node->threshold ? node->left.get() : node->right.get();
        }
    }
    return path;
}

VectorXd ExtraTreeClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreeClassifier must be fitted before decision_function");
    }
    
    MatrixXd proba = predict_proba(X);
    VectorXd decision = VectorXd::Zero(X.rows());
    
    for (int i = 0; i < X.rows(); ++i) {
        decision(i) = proba.row(i).maxCoeff();
    }
    
    return decision;
}

Params ExtraTreeClassifier::get_params() const {
    Params params;
    params["max_depth"] = std::to_string(max_depth_);
    params["min_samples_split"] = std::to_string(min_samples_split_);
    params["min_samples_leaf"] = std::to_string(min_samples_leaf_);
    params["max_features"] = std::to_string(max_features_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& ExtraTreeClassifier::set_params(const Params& params) {
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    min_samples_split_ = utils::get_param_int(params, "min_samples_split", min_samples_split_);
    min_samples_leaf_ = utils::get_param_int(params, "min_samples_leaf", min_samples_leaf_);
    max_features_ = utils::get_param_int(params, "max_features", max_features_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// ExtraTreeRegressor implementation

ExtraTreeRegressor::ExtraTreeRegressor(
    int max_depth,
    int min_samples_split,
    int min_samples_leaf,
    int max_features,
    int random_state,
    const std::string& criterion,
    const std::string& splitter,
    double min_weight_fraction_leaf,
    int max_leaf_nodes,
    double min_impurity_decrease,
    double ccp_alpha,
    const std::vector<int>& monotonic_cst
) : max_depth_(max_depth), min_samples_split_(min_samples_split),
    min_samples_leaf_(min_samples_leaf), max_features_(max_features),
    random_state_(random_state), criterion_(criterion), splitter_(splitter),
    min_weight_fraction_leaf_(min_weight_fraction_leaf), max_leaf_nodes_(max_leaf_nodes),
    min_impurity_decrease_(min_impurity_decrease), ccp_alpha_(ccp_alpha), monotonic_cst_(monotonic_cst),
    fitted_(false), n_features_(0) {
    if (criterion != "mse" && criterion != "squared_error" && criterion != "friedman_mse" &&
        criterion != "absolute_error" && criterion != "poisson") {
        throw std::invalid_argument(
            "criterion must be 'mse', 'squared_error', 'friedman_mse', 'absolute_error', or 'poisson'");
    }
    if (splitter != "random" && splitter != "best") {
        throw std::invalid_argument("splitter must be 'best' or 'random'");
    }
    if (min_weight_fraction_leaf < 0.0 || min_weight_fraction_leaf > 0.5) {
        throw std::invalid_argument("min_weight_fraction_leaf must be in [0, 0.5]");
    }
    if (max_leaf_nodes != -1 && max_leaf_nodes < 2) {
        throw std::invalid_argument("max_leaf_nodes must be None or at least 2");
    }
    if (ccp_alpha < 0.0) {
        throw std::invalid_argument("ccp_alpha must be non-negative");
    }
}

Estimator& ExtraTreeRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& ExtraTreeRegressor::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    const double* weights = nullptr;
    if (sample_weight.size() != 0) {
        if (sample_weight.size() != X.rows()) {
            throw std::invalid_argument("sample_weight must have one entry per sample");
        }
        weights = sample_weight.data();
    }
    n_features_ = static_cast<int>(X.cols());
    int max_features = max_features_;
    if (max_features <= 0 || max_features > n_features_) {
        max_features = n_features_;
    }
    NumpyStream numpy(static_cast<uint32_t>(random_state_));
    uint32_t seed = numpy.randint(kRandMax);
    std::vector<int> features(static_cast<size_t>(n_features_));
    std::iota(features.begin(), features.end(), 0);
    std::vector<int> constant_features = features;
    struct Task {
        std::vector<int> samples;
        int depth;
        int n_constants;
    };
    std::vector<Task> stack;
    std::vector<int> root_samples;
    if (weights == nullptr) {
        root_samples.resize(static_cast<size_t>(X.rows()));
        std::iota(root_samples.begin(), root_samples.end(), 0);
    } else {
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            if (weights[row] != 0.0) {
                root_samples.push_back(static_cast<int>(row));
            }
        }
    }
    stack.push_back({std::move(root_samples), 0, 0});
    std::vector<std::unique_ptr<TreeNode>*> slots;
    slots.push_back(&root_);
    const auto mean_of = [&](const std::vector<int>& samples) {
        if (weights == nullptr) {
            double sum = 0.0;
            for (int sample : samples) {
                sum += y(sample);
            }
            return sum / static_cast<double>(samples.size());
        }
        double weighted_sum = 0.0;
        double total = 0.0;
        for (int sample : samples) {
            const double weight = weights[sample];
            weighted_sum += weight * y(sample);
            total += weight;
        }
        return weighted_sum / total;
    };
    int next_node = 0;
    while (!stack.empty()) {
        Task task = std::move(stack.back());
        stack.pop_back();
        std::unique_ptr<TreeNode>* slot = slots.back();
        slots.pop_back();
        const int count = static_cast<int>(task.samples.size());
        const double impurity = weights == nullptr ? node_variance(y, task.samples) : weighted_variance(y, task.samples, weights);
        const bool limited_depth = max_depth_ >= 0 && task.depth >= max_depth_;
        const bool too_small = count < min_samples_split_ || count < 2 * min_samples_leaf_;
        if (limited_depth || too_small || impurity <= kEpsilon) {
            auto leaf = std::make_unique<TreeNode>();
            leaf->is_leaf = true;
            leaf->value = mean_of(task.samples);
            leaf->node_id = next_node++;
            *slot = std::move(leaf);
            continue;
        }
        SplitSearch split = random_split(
            X, task.samples, max_features, min_samples_leaf_, features, constant_features, task.n_constants, seed,
            [&](const std::vector<int>& left, const std::vector<int>& right) {
                if (weights == nullptr) {
                    double left_sum = 0.0;
                    double right_sum = 0.0;
                    for (int sample : left) {
                        left_sum += y(sample);
                    }
                    for (int sample : right) {
                        right_sum += y(sample);
                    }
                    return left_sum * left_sum / static_cast<double>(left.size()) +
                           right_sum * right_sum / static_cast<double>(right.size());
                }
                double total_sum = 0.0;
                double total_weight = 0.0;
                for (int sample : task.samples) {
                    const double weight = weights[sample];
                    total_sum += weight * y(sample);
                    total_weight += weight;
                }
                double left_sum = 0.0;
                double left_weight = 0.0;
                if (left.size() <= right.size()) {
                    for (int sample : left) {
                        const double weight = weights[sample];
                        left_sum += weight * y(sample);
                        left_weight += weight;
                    }
                } else {
                    left_sum = total_sum;
                    left_weight = total_weight;
                    for (int index = static_cast<int>(right.size()) - 1; index >= 0; --index) {
                        const int sample = right[static_cast<size_t>(index)];
                        const double weight = weights[sample];
                        left_sum -= weight * y(sample);
                        left_weight -= weight;
                    }
                }
                const double right_sum = total_sum - left_sum;
                const double right_weight = total_weight - left_weight;
                return left_sum * left_sum / left_weight + right_sum * right_sum / right_weight;
            });
        if (!split.found) {
            auto leaf = std::make_unique<TreeNode>();
            leaf->is_leaf = true;
            leaf->value = mean_of(task.samples);
            leaf->node_id = next_node++;
            *slot = std::move(leaf);
            continue;
        }
        auto node = std::make_unique<TreeNode>();
        node->node_id = next_node++;
        node->feature_index = split.feature;
        node->threshold = split.threshold;
        node->impurity = impurity;
        node->weighted_samples = static_cast<double>(count);
        node->sample_count = count;
        stack.push_back({std::move(split.right), task.depth + 1, split.n_constants});
        slots.push_back(&node->right);
        stack.push_back({std::move(split.left), task.depth + 1, split.n_constants});
        slots.push_back(&node->left);
        *slot = std::move(node);
    }
    if (max_leaf_nodes_ >= 2) {
        limit_leaf_nodes(root_.get(), max_leaf_nodes_);
    }
    if (ccp_alpha_ > 0.0) {
        cost_complexity_prune(root_.get(), ccp_alpha_);
    }
    n_nodes_ = assign_node_ids(root_.get(), 0);
    fitted_ = true;
    return *this;
}

VectorXd ExtraTreeRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreeRegressor must be fitted before predict");
    }
    
    VectorXd predictions = VectorXd::Zero(X.rows());
    
    for (int i = 0; i < X.rows(); ++i) {
        TreeNode* node = root_.get();
        while (!node->is_leaf) {
            if (static_cast<float>(X(i, node->feature_index)) <= node->threshold) {
                node = node->left.get();
            } else {
                node = node->right.get();
            }
        }
        predictions(i) = node->value;
    }
    
    return predictions;
}

VectorXi ExtraTreeRegressor::apply(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreeRegressor must be fitted before apply");
    }
    VectorXi leaves(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        TreeNode* node = root_.get();
        while (!node->is_leaf) {
            if (static_cast<float>(X(row, node->feature_index)) <= node->threshold) {
                node = node->left.get();
            } else {
                node = node->right.get();
            }
        }
        leaves(row) = node->node_id;
    }
    return leaves;
}

MatrixXi ExtraTreeRegressor::decision_path(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreeRegressor must be fitted before decision_path");
    }
    MatrixXi path = MatrixXi::Zero(X.rows(), std::max(n_nodes_, 1));
    for (int row = 0; row < X.rows(); ++row) {
        const TreeNode* node = root_.get();
        while (node != nullptr) {
            if (node->node_id >= 0 && node->node_id < path.cols()) {
                path(row, node->node_id) = 1;
            }
            if (node->is_leaf) {
                break;
            }
            node = static_cast<float>(X(row, node->feature_index)) <= node->threshold ? node->left.get() : node->right.get();
        }
    }
    return path;
}

Params ExtraTreeRegressor::get_params() const {
    Params params;
    params["max_depth"] = std::to_string(max_depth_);
    params["min_samples_split"] = std::to_string(min_samples_split_);
    params["min_samples_leaf"] = std::to_string(min_samples_leaf_);
    params["max_features"] = std::to_string(max_features_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& ExtraTreeRegressor::set_params(const Params& params) {
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    min_samples_split_ = utils::get_param_int(params, "min_samples_split", min_samples_split_);
    min_samples_leaf_ = utils::get_param_int(params, "min_samples_leaf", min_samples_leaf_);
    max_features_ = utils::get_param_int(params, "max_features", max_features_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace tree
} // namespace ingenuityml

