#include "ingenuityml/gradient_boosting.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <vector>

namespace ingenuityml {
namespace ensemble {
namespace {

constexpr float kAlmostInf = 3.4e38f;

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

void numpy_shuffle(std::vector<int>& values, NumpyStream& rng) {
    for (int index = static_cast<int>(values.size()) - 1; index > 0; --index) {
        const int swap_with = static_cast<int>(rng.randint(static_cast<uint32_t>(index + 1)));
        std::swap(values[static_cast<size_t>(index)], values[static_cast<size_t>(swap_with)]);
    }
}

uint32_t hist_random_seed(int random_state) {
    const uint32_t seed = random_state >= 0 ? static_cast<uint32_t>(random_state) : 0u;
    NumpyStream rng(seed);
    return rng.randint(4294967295u);
}

bool early_stopping_requested(int mode, int n_samples) {
    if (mode == 1) {
        return true;
    }
    if (mode == 0) {
        return false;
    }
    if (mode != -1) {
        throw std::invalid_argument("early_stopping must be auto, true, or false");
    }
    return n_samples > 10000;
}

std::vector<int> approximate_mode(const std::vector<int>& class_counts, int n_draws, NumpyStream& rng) {
    const int n_classes = static_cast<int>(class_counts.size());
    int population = 0;
    for (int count : class_counts) {
        population += count;
    }
    std::vector<double> remainder(static_cast<size_t>(n_classes));
    std::vector<double> floored(static_cast<size_t>(n_classes));
    double floored_sum = 0.0;
    for (int cls = 0; cls < n_classes; ++cls) {
        const double continuous = static_cast<double>(class_counts[static_cast<size_t>(cls)]) /
                                  static_cast<double>(population) * static_cast<double>(n_draws);
        floored[static_cast<size_t>(cls)] = std::floor(continuous);
        remainder[static_cast<size_t>(cls)] = continuous - floored[static_cast<size_t>(cls)];
        floored_sum += floored[static_cast<size_t>(cls)];
    }
    int need = n_draws - static_cast<int>(floored_sum);
    if (need > 0) {
        std::vector<double> unique = remainder;
        std::sort(unique.begin(), unique.end());
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
        std::reverse(unique.begin(), unique.end());
        for (double value : unique) {
            std::vector<int> inds;
            for (int cls = 0; cls < n_classes; ++cls) {
                if (remainder[static_cast<size_t>(cls)] == value) {
                    inds.push_back(cls);
                }
            }
            const int add_now = std::min(static_cast<int>(inds.size()), need);
            std::vector<int> order(inds.size());
            std::iota(order.begin(), order.end(), 0);
            numpy_shuffle(order, rng);
            for (int pick = 0; pick < add_now; ++pick) {
                floored[static_cast<size_t>(inds[static_cast<size_t>(order[static_cast<size_t>(pick)])])] += 1.0;
            }
            need -= add_now;
            if (need == 0) {
                break;
            }
        }
    }
    std::vector<int> sampled(static_cast<size_t>(n_classes));
    for (int cls = 0; cls < n_classes; ++cls) {
        sampled[static_cast<size_t>(cls)] = static_cast<int>(floored[static_cast<size_t>(cls)]);
    }
    return sampled;
}

struct RowSplit {
    std::vector<int> train;
    std::vector<int> validation;
};

RowSplit regression_validation_split(int n_samples, double validation_fraction, int random_state) {
    const int n_validation = static_cast<int>(std::ceil(validation_fraction * static_cast<double>(n_samples)));
    if (n_validation <= 0 || n_validation >= n_samples) {
        throw std::invalid_argument("validation_fraction leaves an empty train or validation set");
    }
    NumpyStream rng(hist_random_seed(random_state));
    std::vector<int> permutation(static_cast<size_t>(n_samples));
    std::iota(permutation.begin(), permutation.end(), 0);
    numpy_shuffle(permutation, rng);
    RowSplit split;
    split.validation.assign(permutation.begin(), permutation.begin() + n_validation);
    split.train.assign(permutation.begin() + n_validation, permutation.end());
    return split;
}

RowSplit stratified_validation_split(const std::vector<int>& encoded, int n_classes, double validation_fraction,
                                     int random_state) {
    const int n_samples = static_cast<int>(encoded.size());
    const int n_validation = static_cast<int>(std::ceil(validation_fraction * static_cast<double>(n_samples)));
    const int n_train = n_samples - n_validation;
    if (n_validation < n_classes || n_train < n_classes) {
        throw std::invalid_argument("validation split is smaller than the number of classes");
    }
    std::vector<int> class_counts(static_cast<size_t>(n_classes), 0);
    for (int label : encoded) {
        ++class_counts[static_cast<size_t>(label)];
    }
    for (int count : class_counts) {
        if (count < 2) {
            throw std::invalid_argument("early stopping needs at least two samples in every class");
        }
    }
    std::vector<std::vector<int>> class_indices(static_cast<size_t>(n_classes));
    std::vector<int> order(static_cast<size_t>(n_samples));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        return encoded[static_cast<size_t>(left)] < encoded[static_cast<size_t>(right)];
    });
    for (int index : order) {
        class_indices[static_cast<size_t>(encoded[static_cast<size_t>(index)])].push_back(index);
    }
    NumpyStream rng(hist_random_seed(random_state));
    const std::vector<int> train_counts = approximate_mode(class_counts, n_train, rng);
    std::vector<int> remaining(static_cast<size_t>(n_classes));
    for (int cls = 0; cls < n_classes; ++cls) {
        remaining[static_cast<size_t>(cls)] = class_counts[static_cast<size_t>(cls)] - train_counts[static_cast<size_t>(cls)];
    }
    const std::vector<int> validation_counts = approximate_mode(remaining, n_validation, rng);
    RowSplit split;
    for (int cls = 0; cls < n_classes; ++cls) {
        std::vector<int> permutation(static_cast<size_t>(class_counts[static_cast<size_t>(cls)]));
        std::iota(permutation.begin(), permutation.end(), 0);
        numpy_shuffle(permutation, rng);
        const std::vector<int>& pool = class_indices[static_cast<size_t>(cls)];
        const int n_take = train_counts[static_cast<size_t>(cls)];
        const int n_hold = validation_counts[static_cast<size_t>(cls)];
        for (int index = 0; index < n_take; ++index) {
            split.train.push_back(pool[static_cast<size_t>(permutation[static_cast<size_t>(index)])]);
        }
        for (int index = 0; index < n_hold; ++index) {
            split.validation.push_back(pool[static_cast<size_t>(permutation[static_cast<size_t>(n_take + index)])]);
        }
    }
    numpy_shuffle(split.train, rng);
    numpy_shuffle(split.validation, rng);
    return split;
}

MatrixXd rows_at(const MatrixXd& X, const std::vector<int>& indices) {
    MatrixXd taken(static_cast<Eigen::Index>(indices.size()), X.cols());
    for (size_t row = 0; row < indices.size(); ++row) {
        taken.row(static_cast<Eigen::Index>(row)) = X.row(indices[row]);
    }
    return taken;
}

std::vector<int> labels_at(const std::vector<int>& labels, const std::vector<int>& indices) {
    std::vector<int> taken(indices.size());
    for (size_t row = 0; row < indices.size(); ++row) {
        taken[row] = labels[static_cast<size_t>(indices[row])];
    }
    return taken;
}

VectorXd values_at(const VectorXd& values, const std::vector<int>& indices) {
    VectorXd taken(static_cast<Eigen::Index>(indices.size()));
    for (size_t row = 0; row < indices.size(); ++row) {
        taken(static_cast<Eigen::Index>(row)) = values(indices[row]);
    }
    return taken;
}

bool stop_for_scores(const std::vector<double>& scores, int n_iter_no_change, double tol) {
    const int reference_position = n_iter_no_change + 1;
    if (static_cast<int>(scores.size()) < reference_position) {
        return false;
    }
    const double reference = scores[scores.size() - static_cast<size_t>(reference_position)] + tol;
    for (size_t index = scores.size() - static_cast<size_t>(reference_position) + 1; index < scores.size(); ++index) {
        if (scores[index] > reference) {
            return false;
        }
    }
    return true;
}

double mean_half_squared(const VectorXd& y, const std::vector<double>& prediction) {
    double total = 0.0;
    for (int row = 0; row < y.size(); ++row) {
        const double residual = y(row) - prediction[static_cast<size_t>(row)];
        total += 0.5 * residual * residual;
    }
    return total / static_cast<double>(y.size());
}

double mean_half_binomial(const std::vector<int>& y, const std::vector<double>& raw) {
    double total = 0.0;
    for (size_t row = 0; row < y.size(); ++row) {
        const double value = raw[row];
        const double softplus = value > 0.0 ? value + std::log1p(std::exp(-value)) : std::log1p(std::exp(value));
        total += softplus - static_cast<double>(y[row]) * value;
    }
    return total / static_cast<double>(y.size());
}

double mean_half_multinomial(const std::vector<int>& y, const std::vector<double>& raw, int n_classes) {
    double total = 0.0;
    const int n_samples = static_cast<int>(y.size());
    for (int row = 0; row < n_samples; ++row) {
        double maximum = raw[static_cast<size_t>(row * n_classes)];
        for (int cls = 1; cls < n_classes; ++cls) {
            maximum = std::max(maximum, raw[static_cast<size_t>(row * n_classes + cls)]);
        }
        double normalizer = 0.0;
        for (int cls = 0; cls < n_classes; ++cls) {
            normalizer += std::exp(raw[static_cast<size_t>(row * n_classes + cls)] - maximum);
        }
        total += maximum + std::log(normalizer) - raw[static_cast<size_t>(row * n_classes + y[static_cast<size_t>(row)])];
    }
    return total / static_cast<double>(n_samples);
}

void check_early_stopping_settings(double validation_fraction, int n_iter_no_change) {
    if (!(validation_fraction > 0.0 && validation_fraction < 1.0)) {
        throw std::invalid_argument("validation_fraction must be in (0, 1)");
    }
    if (n_iter_no_change < 1) {
        throw std::invalid_argument("n_iter_no_change must be positive");
    }
}

double averaged_inverted_cdf(const std::vector<double>& sorted, double percent) {
    // NumPy's averaged_inverted_cdf: virtual index is n*q - 1. An exact integer
    // averages the two neighbouring order statistics. Any other index takes the next one.
    const double n = static_cast<double>(sorted.size());
    const double virtual_index = n * (percent / 100.0) - 1.0;
    if (virtual_index >= n - 1.0) {
        return sorted.back();
    }
    if (virtual_index < 0.0) {
        return sorted.front();
    }
    const double previous = std::floor(virtual_index);
    const int previous_index = static_cast<int>(previous);
    const int next_index = previous_index + 1;
    if (virtual_index == previous) {
        return 0.5 * (sorted[static_cast<size_t>(previous_index)] + sorted[static_cast<size_t>(next_index)]);
    }
    return sorted[static_cast<size_t>(next_index)];
}

std::vector<float> bin_thresholds(const VectorXd& column, int max_bins) {
    std::vector<double> values;
    values.reserve(static_cast<size_t>(column.size()));
    for (int i = 0; i < column.size(); ++i) {
        if (!std::isnan(column(i))) {
            values.push_back(column(i));
        }
    }
    if (values.size() <= 1) {
        return {};
    }
    std::sort(values.begin(), values.end());
    std::vector<double> distinct;
    distinct.push_back(values.front());
    for (size_t i = 1; i < values.size(); ++i) {
        if (values[i] != distinct.back()) {
            distinct.push_back(values[i]);
        }
    }
    std::vector<float> thresholds;
    if (distinct.size() == 1) {
        return {};
    }
    if (static_cast<int>(distinct.size()) <= max_bins) {
        thresholds.reserve(distinct.size() - 1);
        for (size_t i = 0; i + 1 < distinct.size(); ++i) {
            const float left = static_cast<float>(distinct[i]);
            const float right = static_cast<float>(distinct[i + 1]);
            thresholds.push_back(0.5f * (left + right));
        }
    } else {
        const int edge_count = max_bins + 1;
        for (int edge = 1; edge < edge_count - 1; ++edge) {
            const double percent = 100.0 * static_cast<double>(edge) / static_cast<double>(edge_count - 1);
            thresholds.push_back(static_cast<float>(averaged_inverted_cdf(values, percent)));
        }
    }
    std::sort(thresholds.begin(), thresholds.end());
    thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
    for (float& threshold : thresholds) {
        if (threshold > kAlmostInf) {
            threshold = kAlmostInf;
        }
    }
    return thresholds;
}

int bin_of(float value, const float* thresholds, int count) {
    int left = 0;
    int right = count;
    while (left < right) {
        const int middle = left + (right - left - 1) / 2;
        if (value <= thresholds[middle]) {
            right = middle;
        } else {
            left = middle + 1;
        }
    }
    return left;
}

double node_value(double sum_gradient, double sum_hessian, double l2) {
    return -sum_gradient / (sum_hessian + l2 + 1e-15);
}

struct GrowNode {
    std::vector<int> samples;
    double sum_gradient = 0.0;
    double sum_hessian = 0.0;
    double value = 0.0;
    int depth = 0;
    int feature = -1;
    int bin = -1;
    int left = -1;
    int right = -1;
    bool leaf = false;
    double gain = -1.0;
    double split_left_gradient = 0.0;
    double split_left_hessian = 0.0;
};

struct HeapItem {
    double gain = 0.0;
    int order = 0;
    int node = 0;
    bool operator<(const HeapItem& other) const {
        if (gain != other.gain) {
            return gain < other.gain;
        }
        return order > other.order;
    }
};

std::vector<HistGradientBoostingRegressor::Node> grow_and_update(
    const std::vector<uint8_t>& binned, int n_samples, int n_features, const std::vector<float>& gradient,
    const std::vector<float>* hessian, const std::vector<int>& bins_per_feature, int min_samples_leaf,
    double min_gain, int max_depth, int max_leaf_nodes, double l2, double learning_rate,
    std::vector<double>& prediction) {
    std::vector<GrowNode> nodes(1);
    nodes[0].samples.resize(static_cast<size_t>(n_samples));
    std::iota(nodes[0].samples.begin(), nodes[0].samples.end(), 0);
    if (hessian == nullptr) {
        nodes[0].sum_hessian = static_cast<double>(n_samples);
    } else {
        for (float value : *hessian) {
            nodes[0].sum_hessian += static_cast<double>(value);
        }
    }
    for (float value : gradient) {
        nodes[0].sum_gradient += static_cast<double>(value);
    }

    auto consider = [&](int node_index) {
        GrowNode& node = nodes[static_cast<size_t>(node_index)];
        node.gain = -1.0;
        if (static_cast<int>(node.samples.size()) < 2 * min_samples_leaf) {
            node.leaf = true;
            return;
        }
        if (node.sum_hessian < 1e-3) {
            node.leaf = true;
            return;
        }
        const double parent_loss = node.value * node.sum_gradient;
        for (int feature = 0; feature < n_features; ++feature) {
            const int bin_count = bins_per_feature[static_cast<size_t>(feature)];
            std::vector<double> gradient_sum(static_cast<size_t>(bin_count), 0.0);
            std::vector<double> hessian_sum(static_cast<size_t>(bin_count), 0.0);
            std::vector<int> counts(static_cast<size_t>(bin_count), 0);
            for (int sample : node.samples) {
                const int bin = binned[static_cast<size_t>(sample * n_features + feature)];
                gradient_sum[static_cast<size_t>(bin)] += static_cast<double>(gradient[static_cast<size_t>(sample)]);
                if (hessian != nullptr) {
                    hessian_sum[static_cast<size_t>(bin)] += static_cast<double>((*hessian)[static_cast<size_t>(sample)]);
                }
                ++counts[static_cast<size_t>(bin)];
            }
            double left_gradient = 0.0;
            double left_hessian_sum = 0.0;
            int left_count = 0;
            const int last = bin_count - 1;
            for (int bin = 0; bin < last; ++bin) {
                left_gradient += gradient_sum[static_cast<size_t>(bin)];
                left_hessian_sum += hessian_sum[static_cast<size_t>(bin)];
                left_count += counts[static_cast<size_t>(bin)];
                const int right_count = static_cast<int>(node.samples.size()) - left_count;
                if (left_count < min_samples_leaf) {
                    continue;
                }
                if (right_count < min_samples_leaf) {
                    break;
                }
                const double left_hessian = hessian == nullptr ? static_cast<double>(left_count) : left_hessian_sum;
                const double right_hessian = node.sum_hessian - left_hessian;
                if (left_hessian < 1e-3) {
                    continue;
                }
                if (right_hessian < 1e-3) {
                    break;
                }
                const double right_gradient = node.sum_gradient - left_gradient;
                const double left_value = node_value(left_gradient, left_hessian, l2);
                const double right_value = node_value(right_gradient, right_hessian, l2);
                const double gain = parent_loss - left_value * left_gradient - right_value * right_gradient;
                if (gain > node.gain && gain > min_gain) {
                    node.gain = gain;
                    node.feature = feature;
                    node.bin = bin;
                    node.split_left_gradient = left_gradient;
                    node.split_left_hessian = left_hessian;
                }
            }
        }
        node.leaf = node.gain <= 0.0;
    };

    consider(0);
    std::priority_queue<HeapItem> heap;
    int order = 0;
    int finalized = 0;
    const int leaf_limit = max_leaf_nodes > 0 ? max_leaf_nodes : std::numeric_limits<int>::max();
    if (!nodes[0].leaf) {
        heap.push(HeapItem{nodes[0].gain, order++, 0});
    } else {
        ++finalized;
    }

    while (!heap.empty()) {
        const int parent_index = heap.top().node;
        heap.pop();
        const int feature = nodes[static_cast<size_t>(parent_index)].feature;
        const int split_bin = nodes[static_cast<size_t>(parent_index)].bin;
        const double parent_gradient = nodes[static_cast<size_t>(parent_index)].sum_gradient;
        const double parent_hessian = nodes[static_cast<size_t>(parent_index)].sum_hessian;
        const double split_left_gradient = nodes[static_cast<size_t>(parent_index)].split_left_gradient;
        const double split_left_hessian = nodes[static_cast<size_t>(parent_index)].split_left_hessian;
        const int parent_depth = nodes[static_cast<size_t>(parent_index)].depth;
        std::vector<int> left_samples;
        std::vector<int> right_samples;
        left_samples.reserve(nodes[static_cast<size_t>(parent_index)].samples.size());
        for (int sample : nodes[static_cast<size_t>(parent_index)].samples) {
            const int bin = binned[static_cast<size_t>(sample * n_features + feature)];
            if (bin <= split_bin) {
                left_samples.push_back(sample);
            } else {
                right_samples.push_back(sample);
            }
        }
        const int left_index = static_cast<int>(nodes.size());
        nodes.push_back(GrowNode{});
        nodes.push_back(GrowNode{});
        nodes[static_cast<size_t>(parent_index)].left = left_index;
        nodes[static_cast<size_t>(parent_index)].right = left_index + 1;
        nodes[static_cast<size_t>(parent_index)].leaf = false;
        GrowNode& left = nodes[static_cast<size_t>(left_index)];
        GrowNode& right = nodes[static_cast<size_t>(left_index + 1)];
        left.samples = std::move(left_samples);
        right.samples = std::move(right_samples);
        left.depth = parent_depth + 1;
        right.depth = parent_depth + 1;
        if (hessian == nullptr) {
            left.sum_hessian = static_cast<double>(left.samples.size());
            right.sum_hessian = static_cast<double>(right.samples.size());
            for (int sample : left.samples) {
                left.sum_gradient += static_cast<double>(gradient[static_cast<size_t>(sample)]);
            }
            right.sum_gradient = parent_gradient - left.sum_gradient;
        } else {
            left.sum_gradient = split_left_gradient;
            left.sum_hessian = split_left_hessian;
            right.sum_gradient = parent_gradient - split_left_gradient;
            right.sum_hessian = parent_hessian - split_left_hessian;
        }
        left.value = node_value(left.sum_gradient, left.sum_hessian, l2);
        right.value = node_value(right.sum_gradient, right.sum_hessian, l2);

        const int potential_leaves = finalized + static_cast<int>(heap.size()) + 2;
        const bool depth_limit = max_depth >= 0 && left.depth == max_depth;
        if (potential_leaves >= leaf_limit) {
            left.leaf = true;
            right.leaf = true;
            finalized += 2;
            while (!heap.empty()) {
                nodes[static_cast<size_t>(heap.top().node)].leaf = true;
                heap.pop();
                ++finalized;
            }
            break;
        }
        if (depth_limit) {
            left.leaf = true;
            right.leaf = true;
            finalized += 2;
            continue;
        }
        if (static_cast<int>(left.samples.size()) >= 2 * min_samples_leaf) {
            consider(left_index);
        } else {
            left.leaf = true;
        }
        if (static_cast<int>(right.samples.size()) >= 2 * min_samples_leaf) {
            consider(left_index + 1);
        } else {
            right.leaf = true;
        }
        if (left.leaf) {
            ++finalized;
        } else {
            heap.push(HeapItem{left.gain, order++, left_index});
        }
        if (right.leaf) {
            ++finalized;
        } else {
            heap.push(HeapItem{right.gain, order++, left_index + 1});
        }
    }

    std::vector<HistGradientBoostingRegressor::Node> tree(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        tree[i].feature = nodes[i].feature;
        tree[i].bin = nodes[i].bin;
        tree[i].left = nodes[i].left;
        tree[i].right = nodes[i].right;
        tree[i].leaf = nodes[i].leaf || nodes[i].left < 0;
        tree[i].value = tree[i].leaf ? nodes[i].value * learning_rate : 0.0;
        if (!tree[i].leaf) {
            continue;
        }
        for (int sample : nodes[i].samples) {
            prediction[static_cast<size_t>(sample)] += tree[i].value;
        }
    }
    return tree;
}

double stable_logit(double probability) {
    const double eps = 10.0 * std::numeric_limits<double>::epsilon();
    const double clipped = std::min(1.0 - eps, std::max(eps, probability));
    return std::log(clipped / (1.0 - clipped));
}

double stable_expit(double value) {
    if (value >= 0.0) {
        const double tail = std::exp(-value);
        return 1.0 / (1.0 + tail);
    }
    const double tail = std::exp(value);
    return tail / (1.0 + tail);
}

struct BinnedColumns {
    std::vector<float> thresholds;
    std::vector<int> threshold_starts;
    std::vector<int> bins_per_feature;
    std::vector<uint8_t> binned;
};

BinnedColumns bin_columns(const MatrixXd& X, int max_bins) {
    BinnedColumns columns;
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    columns.threshold_starts.assign(static_cast<size_t>(n_features + 1), 0);
    columns.bins_per_feature.assign(static_cast<size_t>(n_features), 1);
    for (int feature = 0; feature < n_features; ++feature) {
        const std::vector<float> edges = bin_thresholds(X.col(feature), max_bins);
        columns.threshold_starts[static_cast<size_t>(feature)] = static_cast<int>(columns.thresholds.size());
        columns.thresholds.insert(columns.thresholds.end(), edges.begin(), edges.end());
        columns.bins_per_feature[static_cast<size_t>(feature)] = static_cast<int>(edges.size()) + 1;
    }
    columns.threshold_starts[static_cast<size_t>(n_features)] = static_cast<int>(columns.thresholds.size());
    columns.binned.assign(static_cast<size_t>(n_samples * n_features), 0);
    for (int feature = 0; feature < n_features; ++feature) {
        const int start = columns.threshold_starts[static_cast<size_t>(feature)];
        const int count = columns.threshold_starts[static_cast<size_t>(feature + 1)] - start;
        const float* edges = columns.thresholds.data() + start;
        for (int row = 0; row < n_samples; ++row) {
            columns.binned[static_cast<size_t>(row * n_features + feature)] =
                static_cast<uint8_t>(bin_of(static_cast<float>(X(row, feature)), edges, count));
        }
    }
    return columns;
}

void half_binomial_gradient_hessian(double y_true, double raw, float& gradient, float& hessian) {
    if (raw > -37.0) {
        const double tail = std::exp(-raw);
        const double denominator = 1.0 + tail;
        gradient = static_cast<float>(((1.0 - y_true) - y_true * tail) / denominator);
        hessian = static_cast<float>(tail / (denominator * denominator));
        return;
    }
    const double tail = std::exp(raw);
    gradient = static_cast<float>(tail - y_true);
    hessian = static_cast<float>(tail);
}

std::vector<HistGradientBoostingClassifier::Node> adopt_tree(
    const std::vector<HistGradientBoostingRegressor::Node>& source) {
    std::vector<HistGradientBoostingClassifier::Node> tree(source.size());
    for (size_t i = 0; i < source.size(); ++i) {
        tree[i].feature = source[i].feature;
        tree[i].bin = source[i].bin;
        tree[i].left = source[i].left;
        tree[i].right = source[i].right;
        tree[i].value = source[i].value;
        tree[i].leaf = source[i].leaf;
    }
    return tree;
}

double score_tree(const std::vector<HistGradientBoostingClassifier::Node>& tree, const MatrixXd& X, int row,
                   const std::vector<float>& thresholds, const std::vector<int>& threshold_starts) {
    int node = 0;
    while (!tree[static_cast<size_t>(node)].leaf) {
        const HistGradientBoostingClassifier::Node& current = tree[static_cast<size_t>(node)];
        const int start = threshold_starts[static_cast<size_t>(current.feature)];
        const int count = threshold_starts[static_cast<size_t>(current.feature + 1)] - start;
        const int bin = bin_of(static_cast<float>(X(row, current.feature)), thresholds.data() + start, count);
        node = bin <= current.bin ? current.left : current.right;
    }
    return tree[static_cast<size_t>(node)].value;
}

double score_regressor_tree(const std::vector<HistGradientBoostingRegressor::Node>& tree, const MatrixXd& X, int row,
                            const std::vector<float>& thresholds, const std::vector<int>& threshold_starts) {
    int node = 0;
    while (!tree[static_cast<size_t>(node)].leaf) {
        const HistGradientBoostingRegressor::Node& current = tree[static_cast<size_t>(node)];
        const int start = threshold_starts[static_cast<size_t>(current.feature)];
        const int count = threshold_starts[static_cast<size_t>(current.feature + 1)] - start;
        const int bin = bin_of(static_cast<float>(X(row, current.feature)), thresholds.data() + start, count);
        node = bin <= current.bin ? current.left : current.right;
    }
    return tree[static_cast<size_t>(node)].value;
}

double negative_mean_squared(const VectorXd& y, const std::vector<double>& prediction) {
    double total = 0.0;
    for (int row = 0; row < y.size(); ++row) {
        const double residual = y(row) - prediction[static_cast<size_t>(row)];
        total += residual * residual;
    }
    return -total / static_cast<double>(y.size());
}

double classification_accuracy(const std::vector<int>& labels, const std::vector<double>& raw, int n_outputs) {
    const int n_samples = static_cast<int>(labels.size());
    int correct = 0;
    for (int row = 0; row < n_samples; ++row) {
        int predicted = 0;
        if (n_outputs == 1) {
            predicted = raw[static_cast<size_t>(row)] > 0.0 ? 1 : 0;
        } else {
            double best = raw[static_cast<size_t>(row * n_outputs)];
            for (int cls = 1; cls < n_outputs; ++cls) {
                const double value = raw[static_cast<size_t>(row * n_outputs + cls)];
                if (value > best) {
                    best = value;
                    predicted = cls;
                }
            }
        }
        if (predicted == labels[static_cast<size_t>(row)]) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(n_samples);
}

double regressor_validation_score(const std::string& scoring, const VectorXd& y, const std::vector<double>& prediction) {
    if (scoring == "neg_mean_squared_error") {
        return negative_mean_squared(y, prediction);
    }
    return -mean_half_squared(y, prediction);
}

}  // namespace

HistGradientBoostingRegressor::HistGradientBoostingRegressor(
    int max_iter, double learning_rate, int max_depth, int min_samples_split, int min_samples_leaf,
    double min_impurity_decrease, int random_state, int max_leaf_nodes, int max_bins, double l2_regularization,
    int early_stopping_mode, double validation_fraction, int n_iter_no_change, double tol, const std::string& scoring)
    : max_iter_(max_iter),
      learning_rate_(learning_rate),
      max_depth_(max_depth),
      min_samples_split_(min_samples_split),
      min_samples_leaf_(min_samples_leaf),
      min_gain_to_split_(min_impurity_decrease),
      random_state_(random_state),
      max_leaf_nodes_(max_leaf_nodes),
      max_bins_(max_bins),
      l2_regularization_(l2_regularization),
      early_stopping_mode_(early_stopping_mode),
      validation_fraction_(validation_fraction),
      n_iter_no_change_(n_iter_no_change),
      tol_(tol),
      scoring_(scoring) {}

Estimator& HistGradientBoostingRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if (max_iter_ <= 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (learning_rate_ <= 0.0) {
        throw std::invalid_argument("learning_rate must be positive");
    }
    if (min_samples_leaf_ < 1) {
        throw std::invalid_argument("min_samples_leaf must be positive");
    }
    if (max_bins_ < 2 || max_bins_ > 255) {
        throw std::invalid_argument("max_bins must be in [2, 255]");
    }
    if (l2_regularization_ < 0.0) {
        throw std::invalid_argument("l2_regularization must be non-negative");
    }
    if (scoring_ != "loss" && scoring_ != "neg_mean_squared_error") {
        throw std::invalid_argument("scoring must be 'loss' or 'neg_mean_squared_error'");
    }
    (void)min_samples_split_;

    const bool do_early = early_stopping_requested(early_stopping_mode_, static_cast<int>(X.rows()));
    MatrixXd X_train = X;
    VectorXd y_train = y;
    MatrixXd X_val;
    VectorXd y_val;
    if (do_early) {
        check_early_stopping_settings(validation_fraction_, n_iter_no_change_);
        const RowSplit split = regression_validation_split(static_cast<int>(X.rows()), validation_fraction_, random_state_);
        X_train = rows_at(X, split.train);
        y_train = values_at(y, split.train);
        X_val = rows_at(X, split.validation);
        y_val = values_at(y, split.validation);
    }

    const int n_samples = static_cast<int>(X_train.rows());
    const int n_features = static_cast<int>(X_train.cols());
    const BinnedColumns columns = bin_columns(X_train, max_bins_);
    thresholds_ = columns.thresholds;
    threshold_starts_ = columns.threshold_starts;
    bins_per_feature_ = columns.bins_per_feature;
    const std::vector<uint8_t>& binned = columns.binned;

    baseline_ = y_train.mean();
    std::vector<double> prediction(static_cast<size_t>(n_samples), baseline_);
    std::vector<double> validation_prediction;
    std::vector<double> validation_scores;
    if (do_early) {
        validation_prediction.assign(static_cast<size_t>(X_val.rows()), baseline_);
        validation_scores.push_back(regressor_validation_score(scoring_, y_val, validation_prediction));
    }
    trees_.clear();
    trees_.reserve(static_cast<size_t>(max_iter_));

    for (int iteration = 0; iteration < max_iter_; ++iteration) {
        std::vector<float> gradient(static_cast<size_t>(n_samples));
        for (int row = 0; row < n_samples; ++row) {
            gradient[static_cast<size_t>(row)] = static_cast<float>(prediction[static_cast<size_t>(row)] - y_train(row));
        }
        trees_.push_back(grow_and_update(binned, n_samples, n_features, gradient, nullptr, bins_per_feature_,
                                         min_samples_leaf_, min_gain_to_split_, max_depth_, max_leaf_nodes_,
                                         l2_regularization_, learning_rate_, prediction));
        if (!do_early) {
            continue;
        }
        for (int row = 0; row < X_val.rows(); ++row) {
            validation_prediction[static_cast<size_t>(row)] +=
                score_regressor_tree(trees_.back(), X_val, row, thresholds_, threshold_starts_);
        }
        validation_scores.push_back(regressor_validation_score(scoring_, y_val, validation_prediction));
        if (stop_for_scores(validation_scores, n_iter_no_change_, tol_)) {
            break;
        }
    }

    n_iter_ = static_cast<int>(trees_.size());
    fitted_ = true;
    return *this;
}

int HistGradientBoostingRegressor::n_iter() const {
    if (!fitted_) {
        throw std::runtime_error("HistGradientBoostingRegressor must be fitted before n_iter");
    }
    return n_iter_;
}

VectorXd HistGradientBoostingRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("HistGradientBoostingRegressor must be fitted before predict");
    }
    validation::check_X(X);
    if (X.cols() != static_cast<Eigen::Index>(bins_per_feature_.size())) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    VectorXd predictions = VectorXd::Constant(X.rows(), baseline_);
    const int n_features = static_cast<int>(bins_per_feature_.size());
    for (int row = 0; row < X.rows(); ++row) {
        for (const std::vector<Node>& tree : trees_) {
            int node = 0;
            while (!tree[static_cast<size_t>(node)].leaf) {
                const Node& current = tree[static_cast<size_t>(node)];
                const int start = threshold_starts_[static_cast<size_t>(current.feature)];
                const int count = threshold_starts_[static_cast<size_t>(current.feature + 1)] - start;
                const int bin = bin_of(static_cast<float>(X(row, current.feature)), thresholds_.data() + start, count);
                node = bin <= current.bin ? current.left : current.right;
            }
            predictions(row) += tree[static_cast<size_t>(node)].value;
        }
    }
    (void)n_features;
    return predictions;
}

Params HistGradientBoostingRegressor::get_params() const {
    return {
        {"max_iter", std::to_string(max_iter_)},
        {"learning_rate", std::to_string(learning_rate_)},
        {"max_depth", std::to_string(max_depth_)},
        {"min_samples_split", std::to_string(min_samples_split_)},
        {"min_samples_leaf", std::to_string(min_samples_leaf_)},
        {"min_impurity_decrease", std::to_string(min_gain_to_split_)},
        {"random_state", std::to_string(random_state_)},
        {"max_leaf_nodes", std::to_string(max_leaf_nodes_)},
        {"max_bins", std::to_string(max_bins_)},
        {"l2_regularization", std::to_string(l2_regularization_)},
        {"early_stopping", early_stopping_mode_ < 0 ? "auto" : (early_stopping_mode_ > 0 ? "true" : "false")},
        {"validation_fraction", std::to_string(validation_fraction_)},
        {"n_iter_no_change", std::to_string(n_iter_no_change_)},
        {"tol", std::to_string(tol_)},
        {"scoring", scoring_}
    };
}

Estimator& HistGradientBoostingRegressor::set_params(const Params& params) {
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    learning_rate_ = utils::get_param_double(params, "learning_rate", learning_rate_);
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    min_samples_split_ = utils::get_param_int(params, "min_samples_split", min_samples_split_);
    min_samples_leaf_ = utils::get_param_int(params, "min_samples_leaf", min_samples_leaf_);
    min_gain_to_split_ = utils::get_param_double(params, "min_impurity_decrease", min_gain_to_split_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    max_leaf_nodes_ = utils::get_param_int(params, "max_leaf_nodes", max_leaf_nodes_);
    max_bins_ = utils::get_param_int(params, "max_bins", max_bins_);
    l2_regularization_ = utils::get_param_double(params, "l2_regularization", l2_regularization_);
    const std::string early = utils::get_param_string(params, "early_stopping", early_stopping_mode_ < 0 ? "auto" : (early_stopping_mode_ > 0 ? "true" : "false"));
    if (early == "auto") {
        early_stopping_mode_ = -1;
    } else if (early == "true") {
        early_stopping_mode_ = 1;
    } else if (early == "false") {
        early_stopping_mode_ = 0;
    }
    validation_fraction_ = utils::get_param_double(params, "validation_fraction", validation_fraction_);
    n_iter_no_change_ = utils::get_param_int(params, "n_iter_no_change", n_iter_no_change_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    scoring_ = utils::get_param_string(params, "scoring", scoring_);
    return *this;
}

void HistGradientBoostingRegressor::save(const std::string& filepath) const {
    std::ofstream out(filepath);
    if (!out) {
        throw std::runtime_error("Unable to save HistGradientBoostingRegressor");
    }
    out << baseline_ << " " << trees_.size() << " " << bins_per_feature_.size() << "\n";
}

void HistGradientBoostingRegressor::load(const std::string& filepath) {
    std::ifstream in(filepath);
    if (!in) {
        throw std::runtime_error("Unable to load HistGradientBoostingRegressor");
    }
    in >> baseline_;
    fitted_ = true;
}

HistGradientBoostingClassifier::HistGradientBoostingClassifier(
    int max_iter, double learning_rate, int max_depth, int min_samples_split, int min_samples_leaf,
    double min_impurity_decrease, int random_state, int max_leaf_nodes, int max_bins, double l2_regularization,
    int early_stopping_mode, double validation_fraction, int n_iter_no_change, double tol, const std::string& scoring)
    : max_iter_(max_iter),
      learning_rate_(learning_rate),
      max_depth_(max_depth),
      min_samples_split_(min_samples_split),
      min_samples_leaf_(min_samples_leaf),
      min_gain_to_split_(min_impurity_decrease),
      random_state_(random_state),
      max_leaf_nodes_(max_leaf_nodes),
      max_bins_(max_bins),
      l2_regularization_(l2_regularization),
      early_stopping_mode_(early_stopping_mode),
      validation_fraction_(validation_fraction),
      n_iter_no_change_(n_iter_no_change),
      tol_(tol),
      scoring_(scoring) {}

int HistGradientBoostingClassifier::n_iter() const {
    if (!fitted_) {
        throw std::runtime_error("HistGradientBoostingClassifier must be fitted before n_iter");
    }
    return n_iter_;
}

const std::vector<int>& HistGradientBoostingClassifier::classes() const {
    if (!fitted_) {
        throw std::runtime_error("HistGradientBoostingClassifier must be fitted before accessing classes");
    }
    return classes_;
}

Estimator& HistGradientBoostingClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if (max_iter_ <= 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (learning_rate_ <= 0.0) {
        throw std::invalid_argument("learning_rate must be positive");
    }
    if (min_samples_leaf_ < 1) {
        throw std::invalid_argument("min_samples_leaf must be positive");
    }
    if (max_bins_ < 2 || max_bins_ > 255) {
        throw std::invalid_argument("max_bins must be in [2, 255]");
    }
    if (l2_regularization_ < 0.0) {
        throw std::invalid_argument("l2_regularization must be non-negative");
    }
    if (scoring_ != "loss" && scoring_ != "accuracy") {
        throw std::invalid_argument("scoring must be 'loss' or 'accuracy'");
    }
    (void)min_samples_split_;

    const int n_samples = static_cast<int>(X.rows());
    std::vector<int> encoded(static_cast<size_t>(n_samples));
    classes_.clear();
    for (int row = 0; row < n_samples; ++row) {
        const double rounded = std::round(y(row));
        if (std::abs(y(row) - rounded) > 1e-6 || rounded < static_cast<double>(std::numeric_limits<int>::min()) ||
            rounded > static_cast<double>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("HistGradientBoostingClassifier requires discrete class labels");
        }
        const int label = static_cast<int>(rounded);
        encoded[static_cast<size_t>(row)] = label;
        classes_.push_back(label);
    }
    std::sort(classes_.begin(), classes_.end());
    classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
    if (classes_.size() < 2) {
        throw std::invalid_argument("HistGradientBoostingClassifier requires at least two classes");
    }
    for (int& label : encoded) {
        label = static_cast<int>(std::lower_bound(classes_.begin(), classes_.end(), label) - classes_.begin());
    }

    const int n_classes = static_cast<int>(classes_.size());
    n_trees_per_iteration_ = n_classes == 2 ? 1 : n_classes;
    const bool do_early = early_stopping_requested(early_stopping_mode_, n_samples);
    MatrixXd X_train = X;
    std::vector<int> y_train = encoded;
    MatrixXd X_val;
    std::vector<int> y_val;
    if (do_early) {
        check_early_stopping_settings(validation_fraction_, n_iter_no_change_);
        const RowSplit split = stratified_validation_split(encoded, n_classes, validation_fraction_, random_state_);
        X_train = rows_at(X, split.train);
        y_train = labels_at(encoded, split.train);
        X_val = rows_at(X, split.validation);
        y_val = labels_at(encoded, split.validation);
    }

    const int n_fit = static_cast<int>(X_train.rows());
    const int n_features = static_cast<int>(X_train.cols());
    const BinnedColumns columns = bin_columns(X_train, max_bins_);
    thresholds_ = columns.thresholds;
    threshold_starts_ = columns.threshold_starts;
    bins_per_feature_ = columns.bins_per_feature;
    const std::vector<uint8_t>& binned = columns.binned;

    baseline_.assign(static_cast<size_t>(n_trees_per_iteration_), 0.0);
    if (n_trees_per_iteration_ == 1) {
        double positive = 0.0;
        for (int label : y_train) {
            positive += static_cast<double>(label);
        }
        baseline_[0] = stable_logit(positive / static_cast<double>(n_fit));
    } else {
        const double eps = std::numeric_limits<double>::epsilon();
        std::vector<double> log_prior(static_cast<size_t>(n_classes), 0.0);
        double mean_log = 0.0;
        for (int cls = 0; cls < n_classes; ++cls) {
            int count = 0;
            for (int label : y_train) {
                count += label == cls ? 1 : 0;
            }
            const double probability = std::min(1.0 - eps, std::max(eps, static_cast<double>(count) / n_fit));
            log_prior[static_cast<size_t>(cls)] = std::log(probability);
            mean_log += log_prior[static_cast<size_t>(cls)];
        }
        mean_log /= static_cast<double>(n_classes);
        for (int cls = 0; cls < n_classes; ++cls) {
            baseline_[static_cast<size_t>(cls)] = log_prior[static_cast<size_t>(cls)] - mean_log;
        }
    }

    std::vector<double> raw(static_cast<size_t>(n_fit * n_trees_per_iteration_));
    for (int row = 0; row < n_fit; ++row) {
        for (int cls = 0; cls < n_trees_per_iteration_; ++cls) {
            raw[static_cast<size_t>(row * n_trees_per_iteration_ + cls)] = baseline_[static_cast<size_t>(cls)];
        }
    }
    const int n_validation = do_early ? static_cast<int>(X_val.rows()) : 0;
    std::vector<double> raw_validation(static_cast<size_t>(n_validation * n_trees_per_iteration_));
    std::vector<double> validation_scores;
    if (do_early) {
        for (int row = 0; row < n_validation; ++row) {
            for (int cls = 0; cls < n_trees_per_iteration_; ++cls) {
                raw_validation[static_cast<size_t>(row * n_trees_per_iteration_ + cls)] = baseline_[static_cast<size_t>(cls)];
            }
        }
        const double loss = n_trees_per_iteration_ == 1 ? mean_half_binomial(y_val, raw_validation)
                                                        : mean_half_multinomial(y_val, raw_validation, n_classes);
        validation_scores.push_back(scoring_ == "accuracy"
                                        ? classification_accuracy(y_val, raw_validation, n_trees_per_iteration_)
                                        : -loss);
    }
    trees_.clear();
    trees_.reserve(static_cast<size_t>(max_iter_ * n_trees_per_iteration_));

    for (int iteration = 0; iteration < max_iter_; ++iteration) {
        const size_t trees_before = trees_.size();
        if (n_trees_per_iteration_ == 1) {
            std::vector<float> gradient(static_cast<size_t>(n_fit));
            std::vector<float> hessian(static_cast<size_t>(n_fit));
            for (int row = 0; row < n_fit; ++row) {
                half_binomial_gradient_hessian(static_cast<double>(y_train[static_cast<size_t>(row)]),
                                               raw[static_cast<size_t>(row)], gradient[static_cast<size_t>(row)],
                                               hessian[static_cast<size_t>(row)]);
            }
            trees_.push_back(adopt_tree(grow_and_update(
                binned, n_fit, n_features, gradient, &hessian, bins_per_feature_, min_samples_leaf_,
                min_gain_to_split_, max_depth_, max_leaf_nodes_, l2_regularization_, learning_rate_, raw)));
        } else {
            std::vector<std::vector<float>> gradient(static_cast<size_t>(n_classes), std::vector<float>(static_cast<size_t>(n_fit)));
            std::vector<std::vector<float>> hessian(static_cast<size_t>(n_classes), std::vector<float>(static_cast<size_t>(n_fit)));
            for (int row = 0; row < n_fit; ++row) {
                double maximum = raw[static_cast<size_t>(row * n_classes)];
                for (int cls = 1; cls < n_classes; ++cls) {
                    maximum = std::max(maximum, raw[static_cast<size_t>(row * n_classes + cls)]);
                }
                double normalizer = 0.0;
                std::vector<double> probability(static_cast<size_t>(n_classes));
                for (int cls = 0; cls < n_classes; ++cls) {
                    probability[static_cast<size_t>(cls)] = std::exp(raw[static_cast<size_t>(row * n_classes + cls)] - maximum);
                    normalizer += probability[static_cast<size_t>(cls)];
                }
                for (int cls = 0; cls < n_classes; ++cls) {
                    const double p = probability[static_cast<size_t>(cls)] / normalizer;
                    gradient[static_cast<size_t>(cls)][static_cast<size_t>(row)] =
                        static_cast<float>(p - (y_train[static_cast<size_t>(row)] == cls ? 1.0 : 0.0));
                    hessian[static_cast<size_t>(cls)][static_cast<size_t>(row)] = static_cast<float>(p * (1.0 - p));
                }
            }
            for (int cls = 0; cls < n_classes; ++cls) {
                std::vector<double> column(static_cast<size_t>(n_fit));
                for (int row = 0; row < n_fit; ++row) {
                    column[static_cast<size_t>(row)] = raw[static_cast<size_t>(row * n_classes + cls)];
                }
                trees_.push_back(adopt_tree(grow_and_update(
                    binned, n_fit, n_features, gradient[static_cast<size_t>(cls)], &hessian[static_cast<size_t>(cls)],
                    bins_per_feature_, min_samples_leaf_, min_gain_to_split_, max_depth_, max_leaf_nodes_,
                    l2_regularization_, learning_rate_, column)));
                for (int row = 0; row < n_fit; ++row) {
                    raw[static_cast<size_t>(row * n_classes + cls)] = column[static_cast<size_t>(row)];
                }
            }
        }
        if (!do_early) {
            continue;
        }
        for (size_t tree_index = trees_before; tree_index < trees_.size(); ++tree_index) {
            const int cls = static_cast<int>((tree_index - trees_before) % static_cast<size_t>(n_trees_per_iteration_));
            for (int row = 0; row < n_validation; ++row) {
                raw_validation[static_cast<size_t>(row * n_trees_per_iteration_ + cls)] +=
                    score_tree(trees_[tree_index], X_val, row, thresholds_, threshold_starts_);
            }
        }
        const double loss = n_trees_per_iteration_ == 1 ? mean_half_binomial(y_val, raw_validation)
                                                        : mean_half_multinomial(y_val, raw_validation, n_classes);
        validation_scores.push_back(scoring_ == "accuracy"
                                        ? classification_accuracy(y_val, raw_validation, n_trees_per_iteration_)
                                        : -loss);
        if (stop_for_scores(validation_scores, n_iter_no_change_, tol_)) {
            break;
        }
    }

    n_iter_ = static_cast<int>(trees_.size()) / n_trees_per_iteration_;
    fitted_ = true;
    return *this;
}

MatrixXd HistGradientBoostingClassifier::raw_scores(const MatrixXd& X) const {
    const int n_samples = static_cast<int>(X.rows());
    MatrixXd scores(n_samples, n_trees_per_iteration_);
    for (int row = 0; row < n_samples; ++row) {
        for (int cls = 0; cls < n_trees_per_iteration_; ++cls) {
            scores(row, cls) = baseline_[static_cast<size_t>(cls)];
        }
        for (size_t tree_index = 0; tree_index < trees_.size(); ++tree_index) {
            const int cls = static_cast<int>(tree_index % static_cast<size_t>(n_trees_per_iteration_));
            scores(row, cls) += score_tree(trees_[tree_index], X, row, thresholds_, threshold_starts_);
        }
    }
    return scores;
}

VectorXi HistGradientBoostingClassifier::predict_classes(const MatrixXd& X) const {
    const MatrixXd probabilities = predict_proba(X);
    VectorXi labels(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        int best = 0;
        for (int cls = 1; cls < probabilities.cols(); ++cls) {
            if (probabilities(row, cls) > probabilities(row, best)) {
                best = cls;
            }
        }
        labels(row) = classes_[static_cast<size_t>(best)];
    }
    return labels;
}

MatrixXd HistGradientBoostingClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("HistGradientBoostingClassifier must be fitted before predict");
    }
    validation::check_X(X);
    if (X.cols() != static_cast<Eigen::Index>(bins_per_feature_.size())) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const MatrixXd scores = raw_scores(X);
    const int n_classes = static_cast<int>(classes_.size());
    MatrixXd probabilities(X.rows(), n_classes);
    if (n_trees_per_iteration_ == 1) {
        for (int row = 0; row < X.rows(); ++row) {
            const double positive = stable_expit(scores(row, 0));
            probabilities(row, 1) = positive;
            probabilities(row, 0) = 1.0 - positive;
        }
        return probabilities;
    }
    for (int row = 0; row < X.rows(); ++row) {
        double maximum = scores(row, 0);
        for (int cls = 1; cls < n_classes; ++cls) {
            maximum = std::max(maximum, scores(row, cls));
        }
        double normalizer = 0.0;
        for (int cls = 0; cls < n_classes; ++cls) {
            probabilities(row, cls) = std::exp(scores(row, cls) - maximum);
            normalizer += probabilities(row, cls);
        }
        probabilities.row(row) /= normalizer;
    }
    return probabilities;
}

VectorXd HistGradientBoostingClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("HistGradientBoostingClassifier must be fitted before decision_function");
    }
    validation::check_X(X);
    if (X.cols() != static_cast<Eigen::Index>(bins_per_feature_.size())) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const MatrixXd scores = raw_scores(X);
    if (n_trees_per_iteration_ == 1) {
        return scores.col(0);
    }
    VectorXd decisions(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        decisions(row) = scores.row(row).maxCoeff();
    }
    return decisions;
}

Params HistGradientBoostingClassifier::get_params() const {
    return {
        {"max_iter", std::to_string(max_iter_)},
        {"learning_rate", std::to_string(learning_rate_)},
        {"max_depth", std::to_string(max_depth_)},
        {"min_samples_split", std::to_string(min_samples_split_)},
        {"min_samples_leaf", std::to_string(min_samples_leaf_)},
        {"min_impurity_decrease", std::to_string(min_gain_to_split_)},
        {"random_state", std::to_string(random_state_)},
        {"max_leaf_nodes", std::to_string(max_leaf_nodes_)},
        {"max_bins", std::to_string(max_bins_)},
        {"l2_regularization", std::to_string(l2_regularization_)},
        {"early_stopping", early_stopping_mode_ < 0 ? "auto" : (early_stopping_mode_ > 0 ? "true" : "false")},
        {"validation_fraction", std::to_string(validation_fraction_)},
        {"n_iter_no_change", std::to_string(n_iter_no_change_)},
        {"tol", std::to_string(tol_)},
        {"scoring", scoring_}
    };
}

Estimator& HistGradientBoostingClassifier::set_params(const Params& params) {
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    learning_rate_ = utils::get_param_double(params, "learning_rate", learning_rate_);
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    min_samples_split_ = utils::get_param_int(params, "min_samples_split", min_samples_split_);
    min_samples_leaf_ = utils::get_param_int(params, "min_samples_leaf", min_samples_leaf_);
    min_gain_to_split_ = utils::get_param_double(params, "min_impurity_decrease", min_gain_to_split_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    max_leaf_nodes_ = utils::get_param_int(params, "max_leaf_nodes", max_leaf_nodes_);
    max_bins_ = utils::get_param_int(params, "max_bins", max_bins_);
    l2_regularization_ = utils::get_param_double(params, "l2_regularization", l2_regularization_);
    const std::string early = utils::get_param_string(params, "early_stopping", early_stopping_mode_ < 0 ? "auto" : (early_stopping_mode_ > 0 ? "true" : "false"));
    if (early == "auto") {
        early_stopping_mode_ = -1;
    } else if (early == "true") {
        early_stopping_mode_ = 1;
    } else if (early == "false") {
        early_stopping_mode_ = 0;
    }
    validation_fraction_ = utils::get_param_double(params, "validation_fraction", validation_fraction_);
    n_iter_no_change_ = utils::get_param_int(params, "n_iter_no_change", n_iter_no_change_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    scoring_ = utils::get_param_string(params, "scoring", scoring_);
    return *this;
}

void HistGradientBoostingClassifier::save(const std::string& filepath) const {
    std::ofstream out(filepath);
    if (!out) {
        throw std::runtime_error("Unable to save HistGradientBoostingClassifier");
    }
    out << baseline_.size() << " " << trees_.size() << " " << bins_per_feature_.size() << "\n";
}

void HistGradientBoostingClassifier::load(const std::string& filepath) {
    std::ifstream in(filepath);
    if (!in) {
        throw std::runtime_error("Unable to load HistGradientBoostingClassifier");
    }
    int baseline_size = 0;
    in >> baseline_size;
    baseline_.assign(static_cast<size_t>(std::max(0, baseline_size)), 0.0);
    fitted_ = true;
}

}  // namespace ensemble
}  // namespace ingenuityml
