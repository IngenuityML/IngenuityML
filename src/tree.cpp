#include "ingenuityml/tree.hpp"
#include "ingenuityml/base.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <map>
#include <set>
#include <fstream>
#include <random>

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

struct BestSplit {
    bool found = false;
    int feature = -1;
    double threshold = 0.0;
    std::vector<int> left;
    std::vector<int> right;
    int n_constants = 0;
};

BestSplit find_best_gini_split(const ingenuityml::MatrixXd& X, const std::vector<int>& labels,
                               const std::vector<int>& samples, int n_classes, int min_samples_leaf,
                               std::vector<int>& features, std::vector<int>& constant_features, int n_constants,
                               uint32_t& seed, int max_features) {
    const int n_features = static_cast<int>(features.size());
    const int feature_limit = max_features > 0 ? max_features : n_features;
    int frontier = n_features;
    int found_constants = 0;
    int drawn_constants = 0;
    int total_constants = n_constants;
    int visited = 0;
    BestSplit best;
    best.n_constants = n_constants;
    double best_proxy = -std::numeric_limits<double>::infinity();
    while (frontier > total_constants &&
           (visited < feature_limit || visited <= found_constants + drawn_constants)) {
        ++visited;
        int draw = rand_int(drawn_constants, frontier - found_constants, seed);
        if (draw < n_constants) {
            std::swap(features[static_cast<size_t>(drawn_constants)], features[static_cast<size_t>(draw)]);
            ++drawn_constants;
            continue;
        }
        draw += found_constants;
        const int feature = features[static_cast<size_t>(draw)];
        std::vector<int> order = samples;
        std::sort(order.begin(), order.end(), [&](int left, int right) {
            return static_cast<float>(X(left, feature)) < static_cast<float>(X(right, feature));
        });
        const float minimum = static_cast<float>(X(order.front(), feature));
        const float maximum = static_cast<float>(X(order.back(), feature));
        if (maximum <= minimum + kFeatureThreshold) {
            std::swap(features[static_cast<size_t>(draw)], features[static_cast<size_t>(total_constants)]);
            ++found_constants;
            ++total_constants;
            continue;
        }
        --frontier;
        std::swap(features[static_cast<size_t>(frontier)], features[static_cast<size_t>(draw)]);
        std::vector<int> left_counts(static_cast<size_t>(n_classes), 0);
        std::vector<int> right_counts(static_cast<size_t>(n_classes), 0);
        for (int sample : order) {
            ++right_counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])];
        }
        const int count = static_cast<int>(order.size());
        for (int index = 0; index < count - 1; ++index) {
            const int sample = order[static_cast<size_t>(index)];
            const int coded = labels[static_cast<size_t>(sample)];
            ++left_counts[static_cast<size_t>(coded)];
            --right_counts[static_cast<size_t>(coded)];
            const float previous = static_cast<float>(X(sample, feature));
            const float next = static_cast<float>(X(order[static_cast<size_t>(index + 1)], feature));
            if (next <= previous + kFeatureThreshold) {
                continue;
            }
            const int n_left = index + 1;
            const int n_right = count - n_left;
            if (n_left < min_samples_leaf || n_right < min_samples_leaf) {
                continue;
            }
            const double proxy = gini_proxy(left_counts, right_counts);
            if (proxy > best_proxy) {
                best_proxy = proxy;
                best.found = true;
                best.feature = feature;
                best.threshold = static_cast<double>(previous) / 2.0 + static_cast<double>(next) / 2.0;
                best.left.assign(order.begin(), order.begin() + n_left);
                best.right.assign(order.begin() + n_left, order.end());
            }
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

double weighted_gini(const std::vector<double>& counts, double total) {
    double squares = 0.0;
    for (double count : counts) {
        squares += count * count;
    }
    return 1.0 - squares / (total * total);
}

double weighted_node_gini(const std::vector<int>& labels, const std::vector<int>& samples,
                          const ingenuityml::VectorXd& weights, int n_classes) {
    std::vector<double> counts(static_cast<size_t>(n_classes), 0.0);
    double total = 0.0;
    for (int sample : samples) {
        const double weight = weights(sample);
        counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])] += weight;
        total += weight;
    }
    return weighted_gini(counts, total);
}

void move_class_weights(std::vector<double>& left_counts, std::vector<double>& right_counts, double& weight_left,
                        const std::vector<double>& total_counts, double weight_total, const std::vector<int>& order,
                        const std::vector<int>& labels, const ingenuityml::VectorXd& weights, int& position, int new_position) {
    const int move = new_position - position;
    const int remaining = static_cast<int>(order.size()) - new_position;
    const auto transfer = [&](int index, double sign) {
        const int sample = order[static_cast<size_t>(index)];
        const double weight = weights(sample);
        const int coded = labels[static_cast<size_t>(sample)];
        left_counts[static_cast<size_t>(coded)] += sign * weight;
        right_counts[static_cast<size_t>(coded)] -= sign * weight;
        weight_left += sign * weight;
    };
    if (move <= remaining) {
        for (int index = position; index < new_position; ++index) {
            transfer(index, 1.0);
        }
    } else {
        left_counts = total_counts;
        std::fill(right_counts.begin(), right_counts.end(), 0.0);
        weight_left = weight_total;
        for (int index = static_cast<int>(order.size()) - 1; index >= new_position; --index) {
            transfer(index, -1.0);
        }
    }
    position = new_position;
}

BestSplit find_best_weighted_gini_split(const ingenuityml::MatrixXd& X, const std::vector<int>& labels,
                                        const std::vector<int>& samples, const ingenuityml::VectorXd& weights,
                                        int n_classes, int min_samples_leaf, std::vector<int>& features,
                                        std::vector<int>& constant_features, int n_constants, uint32_t& seed,
                                        int max_features) {
    const int n_features = static_cast<int>(features.size());
    const int feature_limit = max_features > 0 ? max_features : n_features;
    int frontier = n_features;
    int found_constants = 0;
    int drawn_constants = 0;
    int total_constants = n_constants;
    int visited = 0;
    BestSplit best;
    best.n_constants = n_constants;
    double best_proxy = -std::numeric_limits<double>::infinity();
    std::vector<double> total_counts(static_cast<size_t>(n_classes), 0.0);
    double weight_total = 0.0;
    for (int sample : samples) {
        const double weight = weights(sample);
        total_counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])] += weight;
        weight_total += weight;
    }
    while (frontier > total_constants &&
           (visited < feature_limit || visited <= found_constants + drawn_constants)) {
        ++visited;
        int draw = rand_int(drawn_constants, frontier - found_constants, seed);
        if (draw < n_constants) {
            std::swap(features[static_cast<size_t>(drawn_constants)], features[static_cast<size_t>(draw)]);
            ++drawn_constants;
            continue;
        }
        draw += found_constants;
        const int feature = features[static_cast<size_t>(draw)];
        std::vector<int> order = samples;
        std::sort(order.begin(), order.end(), [&](int left, int right) {
            return static_cast<float>(X(left, feature)) < static_cast<float>(X(right, feature));
        });
        const float minimum = static_cast<float>(X(order.front(), feature));
        const float maximum = static_cast<float>(X(order.back(), feature));
        if (maximum <= minimum + kFeatureThreshold) {
            std::swap(features[static_cast<size_t>(draw)], features[static_cast<size_t>(total_constants)]);
            ++found_constants;
            ++total_constants;
            continue;
        }
        --frontier;
        std::swap(features[static_cast<size_t>(frontier)], features[static_cast<size_t>(draw)]);
        std::vector<double> left_counts(static_cast<size_t>(n_classes), 0.0);
        std::vector<double> right_counts = total_counts;
        double weight_left = 0.0;
        int position = 0;
        const int count = static_cast<int>(order.size());
        for (int index = 0; index < count - 1; ++index) {
            const float previous = static_cast<float>(X(order[static_cast<size_t>(index)], feature));
            const float next = static_cast<float>(X(order[static_cast<size_t>(index + 1)], feature));
            if (next <= previous + kFeatureThreshold) {
                continue;
            }
            const int n_left = index + 1;
            const int n_right = count - n_left;
            if (n_left < min_samples_leaf || n_right < min_samples_leaf) {
                continue;
            }
            move_class_weights(left_counts, right_counts, weight_left, total_counts, weight_total, order, labels,
                               weights, position, n_left);
            const double weight_right = weight_total - weight_left;
            const double proxy = -weight_right * weighted_gini(right_counts, weight_right) -
                                 weight_left * weighted_gini(left_counts, weight_left);
            if (proxy > best_proxy) {
                best_proxy = proxy;
                best.found = true;
                best.feature = feature;
                best.threshold = static_cast<double>(previous) / 2.0 + static_cast<double>(next) / 2.0;
                best.left.assign(order.begin(), order.begin() + n_left);
                best.right.assign(order.begin() + n_left, order.end());
            }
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

std::unique_ptr<ingenuityml::tree::TreeNode> make_weighted_gini_leaf(const std::vector<int>& class_ids,
                                                                    const std::vector<int>& labels,
                                                                    const std::vector<int>& samples,
                                                                    const ingenuityml::VectorXd& weights) {
    auto leaf = std::make_unique<ingenuityml::tree::TreeNode>();
    leaf->is_leaf = true;
    std::vector<double> counts(class_ids.size(), 0.0);
    for (int sample : samples) {
        counts[static_cast<size_t>(labels[static_cast<size_t>(sample)])] += weights(sample);
    }
    int best_class = class_ids.empty() ? 0 : class_ids.front();
    double best_weight = -1.0;
    for (int index = 0; index < static_cast<int>(counts.size()); ++index) {
        if (counts[static_cast<size_t>(index)] > best_weight) {
            best_weight = counts[static_cast<size_t>(index)];
            best_class = class_ids[static_cast<size_t>(index)];
        }
    }
    leaf->class_label = best_class;
    leaf->value = static_cast<double>(best_class);
    leaf->class_counts[best_class] = 1;
    return leaf;
}

double node_sum(const ingenuityml::VectorXd& y, const std::vector<int>& samples) {
    double total = 0.0;
    for (int sample : samples) {
        total += y(sample);
    }
    return total;
}

double node_mse(const ingenuityml::VectorXd& y, const std::vector<int>& samples) {
    double total = 0.0;
    double squares = 0.0;
    for (int sample : samples) {
        const double value = y(sample);
        const double square = value * value;
        total += value;
        squares += square;
    }
    const double count = static_cast<double>(samples.size());
    const double mean = total / count;
    return squares / count - mean * mean;
}

void update_mse_sum(double& sum_left, double& weight_left, int& position, double sum_total, double weight_total,
                    const std::vector<int>& order, const ingenuityml::VectorXd& y, const ingenuityml::VectorXd* weights,
                    int new_position) {
    const int move = new_position - position;
    const int remaining = static_cast<int>(order.size()) - new_position;
    const auto add = [&](int index, double sign) {
        const int sample = order[static_cast<size_t>(index)];
        if (weights == nullptr) {
            if (sign > 0.0) {
                sum_left += y(sample);
            } else {
                sum_left -= y(sample);
            }
            weight_left += sign;
            return;
        }
        const double weight = (*weights)(sample);
        const double weighted_value = weight * y(sample);
        if (sign > 0.0) {
            sum_left += weighted_value;
            weight_left += weight;
        } else {
            sum_left -= weighted_value;
            weight_left -= weight;
        }
    };
    if (move <= remaining) {
        for (int index = position; index < new_position; ++index) {
            add(index, 1.0);
        }
    } else {
        sum_left = sum_total;
        weight_left = weight_total;
        for (int index = static_cast<int>(order.size()) - 1; index >= new_position; --index) {
            add(index, -1.0);
        }
    }
    position = new_position;
}

BestSplit find_best_mse_split(const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y,
                              const std::vector<int>& samples, int min_samples_leaf, std::vector<int>& features,
                              std::vector<int>& constant_features, int n_constants, uint32_t& seed, int max_features,
                              double sum_total, double weight_total, const ingenuityml::VectorXd* weights) {
    const int n_features = static_cast<int>(features.size());
    const int feature_limit = max_features > 0 ? max_features : n_features;
    int frontier = n_features;
    int found_constants = 0;
    int drawn_constants = 0;
    int total_constants = n_constants;
    int visited = 0;
    BestSplit best;
    best.n_constants = n_constants;
    double best_proxy = -std::numeric_limits<double>::infinity();
    while (frontier > total_constants &&
           (visited < feature_limit || visited <= found_constants + drawn_constants)) {
        ++visited;
        int draw = rand_int(drawn_constants, frontier - found_constants, seed);
        if (draw < n_constants) {
            std::swap(features[static_cast<size_t>(drawn_constants)], features[static_cast<size_t>(draw)]);
            ++drawn_constants;
            continue;
        }
        draw += found_constants;
        const int feature = features[static_cast<size_t>(draw)];
        std::vector<int> order = samples;
        std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
            return static_cast<float>(X(left, feature)) < static_cast<float>(X(right, feature));
        });
        const float minimum = static_cast<float>(X(order.front(), feature));
        const float maximum = static_cast<float>(X(order.back(), feature));
        if (maximum <= minimum + kFeatureThreshold) {
            std::swap(features[static_cast<size_t>(draw)], features[static_cast<size_t>(total_constants)]);
            ++found_constants;
            ++total_constants;
            continue;
        }
        --frontier;
        std::swap(features[static_cast<size_t>(frontier)], features[static_cast<size_t>(draw)]);
        double sum_left = 0.0;
        double weight_left = 0.0;
        int position = 0;
        const int count = static_cast<int>(order.size());
        for (int index = 0; index < count - 1; ++index) {
            const float previous = static_cast<float>(X(order[static_cast<size_t>(index)], feature));
            const float next = static_cast<float>(X(order[static_cast<size_t>(index + 1)], feature));
            if (next <= previous + kFeatureThreshold) {
                continue;
            }
            const int n_left = index + 1;
            const int n_right = count - n_left;
            if (n_left < min_samples_leaf || n_right < min_samples_leaf) {
                continue;
            }
            update_mse_sum(sum_left, weight_left, position, sum_total, weight_total, order, y, weights, n_left);
            const double sum_right = sum_total - sum_left;
            const double weight_right = weight_total - weight_left;
            const double left_weight = weights == nullptr ? static_cast<double>(n_left) : weight_left;
            const double right_weight = weights == nullptr ? static_cast<double>(n_right) : weight_right;
            const double proxy = (sum_left * sum_left) / left_weight + (sum_right * sum_right) / right_weight;
            if (proxy > best_proxy) {
                best_proxy = proxy;
                best.found = true;
                best.feature = feature;
                best.threshold = static_cast<double>(previous) / 2.0 + static_cast<double>(next) / 2.0;
                best.left.assign(order.begin(), order.begin() + n_left);
                best.right.assign(order.begin() + n_left, order.end());
            }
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

std::unique_ptr<ingenuityml::tree::TreeNode> make_gini_leaf(const std::vector<int>& class_ids, const std::vector<int>& labels,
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
    int best_class = class_ids.empty() ? 0 : class_ids.front();
    for (int index = 0; index < static_cast<int>(counts.size()); ++index) {
        if (counts[static_cast<size_t>(index)] > best_count) {
            best_count = counts[static_cast<size_t>(index)];
            best_class = class_ids[static_cast<size_t>(index)];
        }
    }
    leaf->class_label = best_class;
    leaf->value = static_cast<double>(best_class);
    return leaf;
}

}  // namespace

namespace ingenuityml {
namespace tree {

// DecisionTreeClassifier implementation
DecisionTreeClassifier::DecisionTreeClassifier(const std::string& criterion, int max_depth,
                                               int min_samples_split, int min_samples_leaf,
                                               double min_impurity_decrease, int random_state, int max_features)
    : root_(nullptr), fitted_(false), criterion_(criterion), max_depth_(max_depth),
      min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf),
      min_impurity_decrease_(min_impurity_decrease), random_state_(random_state), max_features_(max_features),
      n_classes_(0), n_features_(0) {
    if (criterion != "gini" && criterion != "entropy") {
        throw std::invalid_argument("Criterion must be 'gini' or 'entropy'");
    }
    if (min_samples_split < 2) {
        throw std::invalid_argument("min_samples_split must be at least 2");
    }
}

Estimator& DecisionTreeClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& DecisionTreeClassifier::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    const VectorXd* weights = sample_weight.size() == 0 ? nullptr : &sample_weight;
    if (weights != nullptr && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    
    n_features_ = X.cols();
    
    // Convert y to integer vector
    VectorXi y_int = y.cast<int>();
    
    // Find unique classes
    std::set<int> unique_classes;
    for (int i = 0; i < y_int.size(); ++i) {
        unique_classes.insert(y_int(i));
    }
    
    classes_ = std::vector<int>(unique_classes.begin(), unique_classes.end());
    n_classes_ = classes_.size();
    X_train_ = X;

    if (criterion_ == "gini") {
        std::vector<int> labels(static_cast<size_t>(X.rows()));
        for (Eigen::Index row = 0; row < y_int.size(); ++row) {
            labels[static_cast<size_t>(row)] = static_cast<int>(
                std::find(classes_.begin(), classes_.end(), y_int(row)) - classes_.begin());
        }
        const uint32_t forest_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
        NumpyStream numpy(forest_seed);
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
                if ((*weights)(row) != 0.0) {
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
                                                        : weighted_node_gini(labels, task.samples, *weights, n_classes_);
            const bool limited_depth = max_depth_ >= 0 && task.depth >= max_depth_;
            const bool too_small = count < min_samples_split_ || count < 2 * min_samples_leaf_;
            if (limited_depth || too_small || impurity <= kEpsilon) {
                *slot = weights == nullptr ? make_gini_leaf(classes_, labels, task.samples)
                                           : make_weighted_gini_leaf(classes_, labels, task.samples, *weights);
                continue;
            }
            BestSplit split = weights == nullptr
                                  ? find_best_gini_split(X, labels, task.samples, n_classes_, min_samples_leaf_, features,
                                                         constant_features, task.n_constants, seed, max_features_)
                                  : find_best_weighted_gini_split(X, labels, task.samples, *weights, n_classes_,
                                                                  min_samples_leaf_, features, constant_features,
                                                                  task.n_constants, seed, max_features_);
            if (!split.found) {
                *slot = weights == nullptr ? make_gini_leaf(classes_, labels, task.samples)
                                           : make_weighted_gini_leaf(classes_, labels, task.samples, *weights);
                continue;
            }
            auto node = std::make_unique<TreeNode>();
            node->feature_index = split.feature;
            node->threshold = split.threshold;
            stack.push_back({std::move(split.right), task.depth + 1, split.n_constants});
            slots.push_back(&node->right);
            stack.push_back({std::move(split.left), task.depth + 1, split.n_constants});
            slots.push_back(&node->left);
            *slot = std::move(node);
        }
    } else {
        build_tree(X, y_int);
    }
    
    fitted_ = true;
    return *this;
}

VectorXi DecisionTreeClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("DecisionTreeClassifier must be fitted before predict");
    }
    
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    VectorXi predictions(X.rows());
    for (int i = 0; i < X.rows(); ++i) {
        predictions(i) = predict_single(X.row(i));
    }
    
    return predictions;
}

MatrixXd DecisionTreeClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("DecisionTreeClassifier must be fitted before predict_proba");
    }
    
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    MatrixXd probabilities(X.rows(), n_classes_);
    for (int i = 0; i < X.rows(); ++i) {
        probabilities.row(i) = predict_proba_single(X.row(i));
    }
    
    return probabilities;
}

VectorXd DecisionTreeClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("DecisionTreeClassifier must be fitted before decision_function");
    }
    
    if (X.cols() != X_train_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    VectorXd decision_values(X.rows());
    for (int i = 0; i < X.rows(); ++i) {
        auto probs = predict_proba_single(X.row(i));
        // Simple decision function: probability of positive class
        decision_values(i) = probs(1);
    }
    
    return decision_values;
}

Params DecisionTreeClassifier::get_params() const {
    return {
        {"criterion", criterion_},
        {"max_depth", std::to_string(max_depth_)},
        {"min_samples_split", std::to_string(min_samples_split_)},
        {"min_samples_leaf", std::to_string(min_samples_leaf_)},
        {"min_impurity_decrease", std::to_string(min_impurity_decrease_)},
        {"random_state", std::to_string(random_state_)}
    };
}

Estimator& DecisionTreeClassifier::set_params(const Params& params) {
    criterion_ = utils::get_param_string(params, "criterion", criterion_);
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    min_samples_split_ = utils::get_param_int(params, "min_samples_split", min_samples_split_);
    min_samples_leaf_ = utils::get_param_int(params, "min_samples_leaf", min_samples_leaf_);
    min_impurity_decrease_ = utils::get_param_double(params, "min_impurity_decrease", min_impurity_decrease_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

bool DecisionTreeClassifier::is_fitted() const {
    return fitted_;
}

void DecisionTreeClassifier::build_tree(const MatrixXd& X, const VectorXi& y) {
    std::vector<int> samples(X.rows());
    std::iota(samples.begin(), samples.end(), 0);
    
    root_ = build_tree_recursive(X, y, samples, 0);
}

std::unique_ptr<TreeNode> DecisionTreeClassifier::build_tree_recursive(
    const MatrixXd& X, const VectorXi& y, const std::vector<int>& samples, int depth) {
    
    // Check stopping criteria
    if (samples.size() < min_samples_split_) {
        return create_leaf(y, samples);
    }
    
    if (max_depth_ > 0 && depth >= max_depth_) {
        return create_leaf(y, samples);
    }
    
    // Find best split
    auto [feature, threshold] = find_best_split(X, y, samples);
    
    if (feature == -1) {
        return create_leaf(y, samples);
    }
    
    // Split samples
    auto [left_samples, right_samples] = split_samples(X, samples, feature, threshold);
    
    if (left_samples.size() < min_samples_leaf_ || right_samples.size() < min_samples_leaf_) {
        return create_leaf(y, samples);
    }
    
    // Create internal node
    auto node = std::make_unique<TreeNode>();
    node->is_leaf = false;
    node->feature_index = feature;
    node->threshold = threshold;
    
    // Recursively build children
    node->left = build_tree_recursive(X, y, left_samples, depth + 1);
    node->right = build_tree_recursive(X, y, right_samples, depth + 1);
    
    return node;
}

std::pair<int, double> DecisionTreeClassifier::find_best_split(
    const MatrixXd& X, const VectorXi& y, const std::vector<int>& samples) {
    
    int best_feature = -1;
    double best_threshold = 0.0;
    double best_impurity = std::numeric_limits<double>::max();
    
    for (int feature = 0; feature < X.cols(); ++feature) {
        // Get unique values for this feature
        std::set<double> unique_values;
        for (int idx : samples) {
            unique_values.insert(X(idx, feature));
        }
        
        for (double value : unique_values) {
            auto [left_samples, right_samples] = split_samples(X, samples, feature, value);
            
            if (left_samples.empty() || right_samples.empty()) {
                continue;
            }
            
            double left_impurity = (criterion_ == "gini") ? 
                gini_impurity(y, left_samples) : entropy(y, left_samples);
            double right_impurity = (criterion_ == "gini") ? 
                gini_impurity(y, right_samples) : entropy(y, right_samples);
            
            double weighted_impurity = (left_samples.size() * left_impurity + 
                                      right_samples.size() * right_impurity) / samples.size();
            
            if (weighted_impurity < best_impurity) {
                best_impurity = weighted_impurity;
                best_feature = feature;
                best_threshold = value;
            }
        }
    }
    
    return {best_feature, best_threshold};
}

double DecisionTreeClassifier::gini_impurity(const VectorXi& y, const std::vector<int>& samples) {
    std::map<int, int> class_counts;
    for (int idx : samples) {
        class_counts[y(idx)]++;
    }
    
    double gini = 1.0;
    int total = samples.size();
    for (const auto& pair : class_counts) {
        double prob = static_cast<double>(pair.second) / total;
        gini -= prob * prob;
    }
    
    return gini;
}

double DecisionTreeClassifier::entropy(const VectorXi& y, const std::vector<int>& samples) {
    std::map<int, int> class_counts;
    for (int idx : samples) {
        class_counts[y(idx)]++;
    }
    
    double entropy = 0.0;
    int total = samples.size();
    for (const auto& pair : class_counts) {
        double prob = static_cast<double>(pair.second) / total;
        if (prob > 0) {
            entropy -= prob * std::log2(prob);
        }
    }
    
    return entropy;
}

std::pair<std::vector<int>, std::vector<int>> DecisionTreeClassifier::split_samples(
    const MatrixXd& X, const std::vector<int>& samples, int feature, double threshold) {
    
    std::vector<int> left_samples, right_samples;
    
    for (int idx : samples) {
        if (X(idx, feature) <= threshold) {
            left_samples.push_back(idx);
        } else {
            right_samples.push_back(idx);
        }
    }
    
    return {left_samples, right_samples};
}

std::unique_ptr<TreeNode> DecisionTreeClassifier::create_leaf(
    const VectorXi& y, const std::vector<int>& samples) {
    
    auto leaf = std::make_unique<TreeNode>();
    leaf->is_leaf = true;
    
    // Find most common class and store class counts
    std::unordered_map<int, int> class_counts;
    for (int idx : samples) {
        class_counts[y(idx)]++;
    }
    
    // Store class counts in the node
    for (const auto& pair : class_counts) {
        leaf->class_counts[pair.first] = pair.second;
    }
    
    int most_common_class = class_counts.begin()->first;
    int max_count = class_counts.begin()->second;
    
    for (const auto& pair : class_counts) {
        if (pair.second > max_count) {
            max_count = pair.second;
            most_common_class = pair.first;
        }
    }
    
    leaf->class_label = most_common_class;
    leaf->value = static_cast<double>(most_common_class);
    
    return leaf;
}

int DecisionTreeClassifier::predict_single(const VectorXd& x) const {
    TreeNode* current = root_.get();
    
    while (!current->is_leaf) {
        if (static_cast<float>(x(current->feature_index)) <= current->threshold) {
            current = current->left.get();
        } else {
            current = current->right.get();
        }
    }
    
    return current->class_label;
}

VectorXd DecisionTreeClassifier::predict_proba_single(const VectorXd& x) const {
    TreeNode* current = root_.get();
    
    while (!current->is_leaf) {
        if (static_cast<float>(x(current->feature_index)) <= current->threshold) {
            current = current->left.get();
        } else {
            current = current->right.get();
        }
    }
    
    // Return probability vector based on class distribution at leaf
    VectorXd probs = VectorXd::Zero(n_classes_);
    
    // Calculate total samples at this leaf
    int total_samples = 0;
    for (int cls : classes_) {
        auto it = current->class_counts.find(cls);
        if (it != current->class_counts.end()) {
            total_samples += it->second;
        }
    }
    
    // Set probabilities based on class distribution
    for (int i = 0; i < n_classes_; ++i) {
        int class_label = classes_[i];
        // Use find to check if class exists, default to 0 if not found
        auto it = current->class_counts.find(class_label);
        int count = (it != current->class_counts.end()) ? it->second : 0;
        probs(i) = static_cast<double>(count) / total_samples;
    }
    
    return probs;
}

// DecisionTreeRegressor implementation
DecisionTreeRegressor::DecisionTreeRegressor(const std::string& criterion, int max_depth,
                                           int min_samples_split, int min_samples_leaf,
                                           double min_impurity_decrease, int random_state, int max_features)
    : root_(nullptr), fitted_(false), criterion_(criterion), max_depth_(max_depth),
      min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf),
      min_impurity_decrease_(min_impurity_decrease), random_state_(random_state), max_features_(max_features),
      n_features_(0) {
    if (criterion != "mse") {
        throw std::invalid_argument("Criterion must be 'mse'");
    }
    if (min_samples_split < 2) {
        throw std::invalid_argument("min_samples_split must be at least 2");
    }
}

Estimator& DecisionTreeRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& DecisionTreeRegressor::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    const VectorXd* weights = sample_weight.size() == 0 ? nullptr : &sample_weight;
    if (weights != nullptr && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    
    n_features_ = X.cols();
    X_train_ = X;

    uint32_t seed = 0;
    if (splitter_seed_ >= 0) {
        seed = static_cast<uint32_t>(splitter_seed_);
    } else {
        const uint32_t tree_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
        NumpyStream numpy(tree_seed);
        seed = numpy.randint(kRandMax);
    }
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
        for (Eigen::Index row = 0; row < y.size(); ++row) {
            if ((*weights)(row) != 0.0) {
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
        const double impurity = node_mse(y, task.samples);
        const bool limited_depth = max_depth_ >= 0 && task.depth >= max_depth_;
        const bool too_small = count < min_samples_split_ || count < 2 * min_samples_leaf_;
        if (limited_depth || too_small || impurity <= kEpsilon) {
            auto leaf = std::make_unique<TreeNode>();
            leaf->is_leaf = true;
            if (weights == nullptr) {
                leaf->value = node_sum(y, task.samples) / static_cast<double>(count);
            } else {
                double weighted_sum = 0.0;
                double weight_total = 0.0;
                for (int sample : task.samples) {
                const double weight = (*weights)(sample);
                const double weighted_value = weight * y(sample);
                weighted_sum += weighted_value;
                weight_total += weight;
                }
                leaf->value = weighted_sum / weight_total;
            }
            *slot = std::move(leaf);
            continue;
        }
        double sum_total = 0.0;
        double weight_total = 0.0;
        if (weights == nullptr) {
            sum_total = node_sum(y, task.samples);
            weight_total = static_cast<double>(count);
        } else {
            for (int sample : task.samples) {
                const double weight = (*weights)(sample);
                const double weighted_value = weight * y(sample);
                sum_total += weighted_value;
                weight_total += weight;
            }
        }
        BestSplit split = find_best_mse_split(X, y, task.samples, min_samples_leaf_, features, constant_features,
                                              task.n_constants, seed, max_features_, sum_total, weight_total, weights);
        if (!split.found) {
            auto leaf = std::make_unique<TreeNode>();
            leaf->is_leaf = true;
            leaf->value = weights == nullptr ? sum_total / static_cast<double>(count) : sum_total / weight_total;
            *slot = std::move(leaf);
            continue;
        }
        auto node = std::make_unique<TreeNode>();
        node->feature_index = split.feature;
        node->threshold = split.threshold;
        stack.push_back({std::move(split.right), task.depth + 1, split.n_constants});
        slots.push_back(&node->right);
        stack.push_back({std::move(split.left), task.depth + 1, split.n_constants});
        slots.push_back(&node->left);
        *slot = std::move(node);
    }
    
    fitted_ = true;
    return *this;
}

VectorXd DecisionTreeRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("DecisionTreeRegressor must be fitted before predict");
    }
    
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    VectorXd predictions(X.rows());
    for (int i = 0; i < X.rows(); ++i) {
        predictions(i) = predict_single(X.row(i));
    }
    
    return predictions;
}

Params DecisionTreeRegressor::get_params() const {
    return {
        {"criterion", criterion_},
        {"max_depth", std::to_string(max_depth_)},
        {"min_samples_split", std::to_string(min_samples_split_)},
        {"min_samples_leaf", std::to_string(min_samples_leaf_)},
        {"min_impurity_decrease", std::to_string(min_impurity_decrease_)}
    };
}

Estimator& DecisionTreeRegressor::set_params(const Params& params) {
    criterion_ = utils::get_param_string(params, "criterion", criterion_);
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    min_samples_split_ = utils::get_param_int(params, "min_samples_split", min_samples_split_);
    min_samples_leaf_ = utils::get_param_int(params, "min_samples_leaf", min_samples_leaf_);
    min_impurity_decrease_ = utils::get_param_double(params, "min_impurity_decrease", min_impurity_decrease_);
    return *this;
}

bool DecisionTreeRegressor::is_fitted() const {
    return fitted_;
}

void DecisionTreeRegressor::build_tree(const MatrixXd& X, const VectorXd& y) {
    std::vector<int> samples(X.rows());
    std::iota(samples.begin(), samples.end(), 0);
    
    root_ = build_tree_recursive(X, y, samples, 0);
}

std::unique_ptr<TreeNode> DecisionTreeRegressor::build_tree_recursive(
    const MatrixXd& X, const VectorXd& y, const std::vector<int>& samples, int depth) {
    
    // Check stopping criteria
    if (samples.size() < min_samples_split_) {
        return create_leaf(y, samples);
    }
    
    if (max_depth_ > 0 && depth >= max_depth_) {
        return create_leaf(y, samples);
    }
    
    // Find best split
    auto [feature, threshold] = find_best_split(X, y, samples);
    
    if (feature == -1) {
        return create_leaf(y, samples);
    }
    
    // Split samples
    auto [left_samples, right_samples] = split_samples(X, samples, feature, threshold);
    
    if (left_samples.size() < min_samples_leaf_ || right_samples.size() < min_samples_leaf_) {
        return create_leaf(y, samples);
    }
    
    // Create internal node
    auto node = std::make_unique<TreeNode>();
    node->is_leaf = false;
    node->feature_index = feature;
    node->threshold = threshold;
    
    // Recursively build children
    node->left = build_tree_recursive(X, y, left_samples, depth + 1);
    node->right = build_tree_recursive(X, y, right_samples, depth + 1);
    
    return node;
}

std::pair<int, double> DecisionTreeRegressor::find_best_split(
    const MatrixXd& X, const VectorXd& y, const std::vector<int>& samples) {
    
    int best_feature = -1;
    double best_threshold = 0.0;
    double best_mse = std::numeric_limits<double>::max();
    
    for (int feature = 0; feature < X.cols(); ++feature) {
        // Get unique values for this feature
        std::set<double> unique_values;
        for (int idx : samples) {
            unique_values.insert(X(idx, feature));
        }
        
        for (double value : unique_values) {
            auto [left_samples, right_samples] = split_samples(X, samples, feature, value);
            
            if (left_samples.empty() || right_samples.empty()) {
                continue;
            }
            
            double left_mse = calculate_mse(y, left_samples);
            double right_mse = calculate_mse(y, right_samples);
            
            double weighted_mse = (left_samples.size() * left_mse + 
                                 right_samples.size() * right_mse) / samples.size();
            
            if (weighted_mse < best_mse) {
                best_mse = weighted_mse;
                best_feature = feature;
                best_threshold = value;
            }
        }
    }
    
    return {best_feature, best_threshold};
}

double DecisionTreeRegressor::calculate_mse(const VectorXd& y, const std::vector<int>& samples) {
    if (samples.empty()) return 0.0;
    
    double mean = 0.0;
    for (int idx : samples) {
        mean += y(idx);
    }
    mean /= samples.size();
    
    double mse = 0.0;
    for (int idx : samples) {
        double diff = y(idx) - mean;
        mse += diff * diff;
    }
    
    return mse / samples.size();
}

std::pair<std::vector<int>, std::vector<int>> DecisionTreeRegressor::split_samples(
    const MatrixXd& X, const std::vector<int>& samples, int feature, double threshold) {
    
    std::vector<int> left_samples, right_samples;
    
    for (int idx : samples) {
        if (X(idx, feature) <= threshold) {
            left_samples.push_back(idx);
        } else {
            right_samples.push_back(idx);
        }
    }
    
    return {left_samples, right_samples};
}

std::unique_ptr<TreeNode> DecisionTreeRegressor::create_leaf(
    const VectorXd& y, const std::vector<int>& samples) {
    
    auto leaf = std::make_unique<TreeNode>();
    leaf->is_leaf = true;
    
    // Calculate mean value
    double mean = 0.0;
    for (int idx : samples) {
        mean += y(idx);
    }
    mean /= samples.size();
    
    leaf->value = mean;
    
    return leaf;
}

double DecisionTreeRegressor::predict_single(const VectorXd& x) const {
    TreeNode* current = root_.get();
    
    while (!current->is_leaf) {
        if (static_cast<float>(x(current->feature_index)) <= current->threshold) {
            current = current->left.get();
        } else {
            current = current->right.get();
        }
    }
    
    return current->value;
}

void DecisionTreeRegressor::replace_terminal_values(
    const MatrixXd& X, const std::function<double(const std::vector<int>&)>& value_of) {
    std::map<TreeNode*, std::vector<int>> groups;
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        TreeNode* node = root_.get();
        while (node != nullptr && !node->is_leaf) {
            if (static_cast<float>(X(row, node->feature_index)) <= node->threshold) {
                node = node->left.get();
            } else {
                node = node->right.get();
            }
        }
        if (node != nullptr) {
            groups[node].push_back(static_cast<int>(row));
        }
    }
    for (auto& group : groups) {
        group.first->value = value_of(group.second);
    }
}

// Helper functions for tree serialization
void save_tree_recursive(TreeNode* node, std::ofstream& ofs) {
    if (!node) {
        bool is_null = true;
        ofs.write(reinterpret_cast<const char*>(&is_null), sizeof(is_null));
        return;
    }
    
    bool is_null = false;
    ofs.write(reinterpret_cast<const char*>(&is_null), sizeof(is_null));
    
    // Save node data
    ofs.write(reinterpret_cast<const char*>(&node->is_leaf), sizeof(node->is_leaf));
    ofs.write(reinterpret_cast<const char*>(&node->feature_index), sizeof(node->feature_index));
    ofs.write(reinterpret_cast<const char*>(&node->threshold), sizeof(node->threshold));
    ofs.write(reinterpret_cast<const char*>(&node->value), sizeof(node->value));
    ofs.write(reinterpret_cast<const char*>(&node->class_label), sizeof(node->class_label));
    
    // Save class_counts
    int class_counts_size = node->class_counts.size();
    ofs.write(reinterpret_cast<const char*>(&class_counts_size), sizeof(class_counts_size));
    for (const auto& pair : node->class_counts) {
        ofs.write(reinterpret_cast<const char*>(&pair.first), sizeof(pair.first));
        ofs.write(reinterpret_cast<const char*>(&pair.second), sizeof(pair.second));
    }
    
    // Recursively save children
    save_tree_recursive(node->left.get(), ofs);
    save_tree_recursive(node->right.get(), ofs);
}

std::unique_ptr<TreeNode> load_tree_recursive(std::ifstream& ifs) {
    bool is_null;
    ifs.read(reinterpret_cast<char*>(&is_null), sizeof(is_null));
    if (is_null) {
        return nullptr;
    }
    
    auto node = std::make_unique<TreeNode>();
    
    // Load node data
    ifs.read(reinterpret_cast<char*>(&node->is_leaf), sizeof(node->is_leaf));
    ifs.read(reinterpret_cast<char*>(&node->feature_index), sizeof(node->feature_index));
    ifs.read(reinterpret_cast<char*>(&node->threshold), sizeof(node->threshold));
    ifs.read(reinterpret_cast<char*>(&node->value), sizeof(node->value));
    ifs.read(reinterpret_cast<char*>(&node->class_label), sizeof(node->class_label));
    
    // Load class_counts
    int class_counts_size;
    ifs.read(reinterpret_cast<char*>(&class_counts_size), sizeof(class_counts_size));
    for (int i = 0; i < class_counts_size; ++i) {
        int key, value;
        ifs.read(reinterpret_cast<char*>(&key), sizeof(key));
        ifs.read(reinterpret_cast<char*>(&value), sizeof(value));
        node->class_counts[key] = value;
    }
    
    // Recursively load children
    node->left = load_tree_recursive(ifs);
    node->right = load_tree_recursive(ifs);
    
    return node;
}

// DecisionTreeClassifier save/load implementation
void DecisionTreeClassifier::save(const std::string& filepath) const {
    if (!fitted_) {
        throw std::runtime_error("DecisionTreeClassifier must be fitted before saving");
    }
    
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    
    // Save basic parameters
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&n_classes_), sizeof(n_classes_));
    ofs.write(reinterpret_cast<const char*>(&n_features_), sizeof(n_features_));
    ofs.write(reinterpret_cast<const char*>(&max_depth_), sizeof(max_depth_));
    ofs.write(reinterpret_cast<const char*>(&min_samples_split_), sizeof(min_samples_split_));
    ofs.write(reinterpret_cast<const char*>(&min_samples_leaf_), sizeof(min_samples_leaf_));
    ofs.write(reinterpret_cast<const char*>(&min_impurity_decrease_), sizeof(min_impurity_decrease_));
    
    // Save criterion string
    size_t criterion_len = criterion_.length();
    ofs.write(reinterpret_cast<const char*>(&criterion_len), sizeof(criterion_len));
    ofs.write(criterion_.c_str(), criterion_len);
    
    // Save classes
    int classes_size = classes_.size();
    ofs.write(reinterpret_cast<const char*>(&classes_size), sizeof(classes_size));
    if (classes_size > 0) {
        ofs.write(reinterpret_cast<const char*>(classes_.data()), classes_size * sizeof(int));
    }
    
    // Save tree structure recursively
    save_tree_recursive(root_.get(), ofs);
    
    ofs.close();
}

void DecisionTreeClassifier::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    
    // Load basic parameters
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&n_classes_), sizeof(n_classes_));
    ifs.read(reinterpret_cast<char*>(&n_features_), sizeof(n_features_));
    ifs.read(reinterpret_cast<char*>(&max_depth_), sizeof(max_depth_));
    ifs.read(reinterpret_cast<char*>(&min_samples_split_), sizeof(min_samples_split_));
    ifs.read(reinterpret_cast<char*>(&min_samples_leaf_), sizeof(min_samples_leaf_));
    ifs.read(reinterpret_cast<char*>(&min_impurity_decrease_), sizeof(min_impurity_decrease_));
    
    // Load criterion string
    size_t criterion_len;
    ifs.read(reinterpret_cast<char*>(&criterion_len), sizeof(criterion_len));
    criterion_.resize(criterion_len);
    ifs.read(&criterion_[0], criterion_len);
    
    // Load classes
    int classes_size;
    ifs.read(reinterpret_cast<char*>(&classes_size), sizeof(classes_size));
    classes_.resize(classes_size);
    if (classes_size > 0) {
        ifs.read(reinterpret_cast<char*>(classes_.data()), classes_size * sizeof(int));
    }
    
    // Load tree structure recursively
    root_ = load_tree_recursive(ifs);
    
    ifs.close();
}

// DecisionTreeRegressor save/load implementation
void DecisionTreeRegressor::save(const std::string& filepath) const {
    if (!fitted_) {
        throw std::runtime_error("DecisionTreeRegressor must be fitted before saving");
    }
    
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    
    // Save basic parameters
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&n_features_), sizeof(n_features_));
    ofs.write(reinterpret_cast<const char*>(&max_depth_), sizeof(max_depth_));
    ofs.write(reinterpret_cast<const char*>(&min_samples_split_), sizeof(min_samples_split_));
    ofs.write(reinterpret_cast<const char*>(&min_samples_leaf_), sizeof(min_samples_leaf_));
    ofs.write(reinterpret_cast<const char*>(&min_impurity_decrease_), sizeof(min_impurity_decrease_));
    
    // Save criterion string
    size_t criterion_len = criterion_.length();
    ofs.write(reinterpret_cast<const char*>(&criterion_len), sizeof(criterion_len));
    ofs.write(criterion_.c_str(), criterion_len);
    
    // Save tree structure recursively
    save_tree_recursive(root_.get(), ofs);
    
    ofs.close();
}

void DecisionTreeRegressor::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    
    // Load basic parameters
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&n_features_), sizeof(n_features_));
    ifs.read(reinterpret_cast<char*>(&max_depth_), sizeof(max_depth_));
    ifs.read(reinterpret_cast<char*>(&min_samples_split_), sizeof(min_samples_split_));
    ifs.read(reinterpret_cast<char*>(&min_samples_leaf_), sizeof(min_samples_leaf_));
    ifs.read(reinterpret_cast<char*>(&min_impurity_decrease_), sizeof(min_impurity_decrease_));
    
    // Load criterion string
    size_t criterion_len;
    ifs.read(reinterpret_cast<char*>(&criterion_len), sizeof(criterion_len));
    criterion_.resize(criterion_len);
    ifs.read(&criterion_[0], criterion_len);
    
    // Load tree structure recursively
    root_ = load_tree_recursive(ifs);
    
    ifs.close();
}

} // namespace tree
} // namespace ingenuityml