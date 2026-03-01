#include "ingenuityml/model_selection.hpp"
#include "ingenuityml/base.hpp"
#include "ingenuityml/metrics.hpp"
#include "ingenuityml/density_estimation.hpp"
#include "ingenuityml/pipeline.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <numeric>
#include <map>
#include <set>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace ingenuityml {
namespace model_selection {

namespace {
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

std::vector<int> sample_without_replacement(int population, int samples, int random_state) {
    if (population < 0 || samples < 0 || samples > population) {
        throw std::invalid_argument("sample_without_replacement received an inconsistent population");
    }
    const uint32_t seed = random_state >= 0 ? static_cast<uint32_t>(random_state) : std::random_device{}();
    NumpyStream generator(seed);
    const double ratio = population == 0 ? 1.0 : static_cast<double>(samples) / static_cast<double>(population);
    if (ratio > 0.01 && ratio < 0.99) {
        std::vector<int> order(static_cast<size_t>(population));
        std::iota(order.begin(), order.end(), 0);
        numpy_shuffle(order, generator);
        order.resize(static_cast<size_t>(samples));
        return order;
    }
    if (ratio < 0.2) {
        std::unordered_set<int> selected;
        std::vector<int> chosen;
        chosen.reserve(static_cast<size_t>(samples));
        while (static_cast<int>(chosen.size()) < samples) {
            const int draw = static_cast<int>(generator.randint(static_cast<uint32_t>(population)));
            if (selected.insert(draw).second) {
                chosen.push_back(draw);
            }
        }
        return chosen;
    }
    std::vector<int> chosen(static_cast<size_t>(samples));
    std::iota(chosen.begin(), chosen.end(), 0);
    for (int index = samples; index < population; ++index) {
        const uint32_t slot = generator.randint(static_cast<uint32_t>(index + 1));
        if (slot < static_cast<uint32_t>(samples)) {
            chosen[slot] = index;
        }
    }
    return chosen;
}

int compute_test_size(int n_samples, double test_size, double train_size) {
    if (n_samples <= 1) {
        throw std::runtime_error("Need at least 2 samples to split");
    }
    int n_test = static_cast<int>(std::round(n_samples * test_size));
    if (train_size > 0.0) {
        int n_train = static_cast<int>(std::round(n_samples * train_size));
        n_test = n_samples - n_train;
    }
    if (n_test <= 0 || n_test >= n_samples) {
        throw std::invalid_argument("Invalid train/test split sizes");
    }
    return n_test;
}

} // namespace

// train_test_split implementation
std::tuple<MatrixXd, MatrixXd, VectorXd, VectorXd> train_test_split(
    const MatrixXd& X, const VectorXd& y, double test_size, double train_size,
    int random_state, bool shuffle, const VectorXd& stratify) {
    
    if (X.rows() != y.size()) {
        throw std::invalid_argument("X and y must have the same number of samples");
    }
    
    int n_samples = X.rows();
    int n_test_samples = static_cast<int>(n_samples * test_size);
    int n_train_samples = n_samples - n_test_samples;
    
    if (train_size > 0) {
        n_train_samples = static_cast<int>(n_samples * train_size);
        n_test_samples = n_samples - n_train_samples;
    }
    
    std::vector<int> indices(n_samples);
    std::iota(indices.begin(), indices.end(), 0);
    
    if (shuffle) {
        std::mt19937 rng(random_state >= 0 ? random_state : std::random_device{}());
        std::shuffle(indices.begin(), indices.end(), rng);
    }
    
    std::vector<int> train_indices(indices.begin(), indices.begin() + n_train_samples);
    std::vector<int> test_indices(indices.begin() + n_train_samples, indices.end());
    
    // Create train and test sets
    MatrixXd X_train(n_train_samples, X.cols());
    MatrixXd X_test(n_test_samples, X.cols());
    VectorXd y_train(n_train_samples);
    VectorXd y_test(n_test_samples);
    
    for (int i = 0; i < n_train_samples; ++i) {
        X_train.row(i) = X.row(train_indices[i]);
        y_train(i) = y(train_indices[i]);
    }
    
    for (int i = 0; i < n_test_samples; ++i) {
        X_test.row(i) = X.row(test_indices[i]);
        y_test(i) = y(test_indices[i]);
    }
    
    return std::make_tuple(X_train, X_test, y_train, y_test);
}

// ParameterGrid implementation
ParameterGrid::ParameterGrid(const std::map<std::string, std::vector<std::string>>& param_grid) {
    if (param_grid.empty()) {
        throw std::invalid_argument("param_grid cannot be empty");
    }

    grid_.clear();
    grid_.push_back(Params{});

    for (const auto& [key, values] : param_grid) {
        if (values.empty()) {
            throw std::invalid_argument("param_grid values cannot be empty");
        }
        std::vector<Params> next_grid;
        next_grid.reserve(grid_.size() * values.size());
        for (const auto& params : grid_) {
            for (const auto& value : values) {
                Params updated = params;
                updated[key] = value;
                next_grid.push_back(updated);
            }
        }
        grid_.swap(next_grid);
    }
}

// ParameterSampler implementation
ParameterSampler::ParameterSampler(const std::map<std::string, std::vector<std::string>>& param_distributions,
                                   int n_iter, int random_state) {
    if (param_distributions.empty()) {
        throw std::invalid_argument("param_distributions cannot be empty");
    }
    if (n_iter <= 0) {
        throw std::invalid_argument("n_iter must be positive");
    }
    ParameterGrid grid(param_distributions);
    const int grid_size = static_cast<int>(grid.size());
    const int draws = std::min(n_iter, grid_size);
    const std::vector<int> indices = sample_without_replacement(grid_size, draws, random_state);
    samples_.reserve(indices.size());
    for (int index : indices) {
        samples_.push_back(grid.grid()[static_cast<size_t>(index)]);
    }
}

// KFold implementation
KFold::KFold(int n_splits, bool shuffle, int random_state)
    : n_splits_(n_splits), shuffle_(shuffle), random_state_(random_state) {
    if (n_splits < 1) {
        throw std::invalid_argument("n_splits must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> KFold::split(const MatrixXd& X, const VectorXd& y) const {
    int n_samples = X.rows();
    if (n_splits_ > n_samples) {
        throw std::runtime_error("n_splits cannot be greater than the number of samples");
    }
    int fold_size = n_samples / n_splits_;
    
    std::vector<int> indices(n_samples);
    std::iota(indices.begin(), indices.end(), 0);
    
    if (shuffle_) {
        const uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
        NumpyStream rng(seed);
        numpy_shuffle(indices, rng);
    }
    
    std::vector<int> fold_sizes(static_cast<size_t>(n_splits_), fold_size);
    for (int i = 0; i < n_samples % n_splits_; ++i) {
        fold_sizes[static_cast<size_t>(i)] += 1;
    }

    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    int current = 0;
    for (int fold = 0; fold < n_splits_; ++fold) {
        int stop = current + fold_sizes[static_cast<size_t>(fold)];
        std::vector<int> test_indices(indices.begin() + current, indices.begin() + stop);
        std::sort(test_indices.begin(), test_indices.end());
        std::set<int> held_out(test_indices.begin(), test_indices.end());
        std::vector<int> train_indices;
        train_indices.reserve(static_cast<size_t>(n_samples - static_cast<int>(test_indices.size())));
        for (int sample = 0; sample < n_samples; ++sample) {
            if (held_out.find(sample) == held_out.end()) {
                train_indices.push_back(sample);
            }
        }
        splits.emplace_back(std::move(train_indices), std::move(test_indices));
        current = stop;
    }

    return splits;
}

// RepeatedKFold implementation
RepeatedKFold::RepeatedKFold(int n_splits, int n_repeats, int random_state)
    : n_splits_(n_splits), n_repeats_(n_repeats), random_state_(random_state) {
    if (n_splits_ < 1) {
        throw std::invalid_argument("n_splits must be at least 1");
    }
    if (n_repeats_ < 1) {
        throw std::invalid_argument("n_repeats must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> RepeatedKFold::split(const MatrixXd& X, const VectorXd& y) const {
    if (n_splits_ > X.rows()) {
        throw std::runtime_error("n_splits cannot be greater than the number of samples");
    }

    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    splits.reserve(static_cast<size_t>(n_splits_) * n_repeats_);

    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());

    for (int repeat = 0; repeat < n_repeats_; ++repeat) {
        int seed = random_state_ >= 0 ? (random_state_ + repeat) : static_cast<int>(rng());
        KFold kfold(n_splits_, true, seed);
        auto repeat_splits = kfold.split(X, y);
        splits.insert(splits.end(), repeat_splits.begin(), repeat_splits.end());
    }

    return splits;
}

// StratifiedKFold implementation
StratifiedKFold::StratifiedKFold(int n_splits, bool shuffle, int random_state)
    : n_splits_(n_splits), shuffle_(shuffle), random_state_(random_state) {
    if (n_splits < 1) {
        throw std::invalid_argument("n_splits must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> StratifiedKFold::split(
    const MatrixXd& X, const VectorXd& y) const {
    
    if (X.rows() != y.size()) {
        throw std::invalid_argument("X and y must have the same number of samples");
    }
    if (n_splits_ > X.rows()) {
        throw std::runtime_error("n_splits cannot be greater than the number of samples");
    }
    
    const int n_samples = static_cast<int>(y.size());
    std::map<int, int> code_of_label;
    std::vector<int> encoded(static_cast<size_t>(n_samples));
    int n_classes = 0;
    for (int row = 0; row < n_samples; ++row) {
        int label = static_cast<int>(y(row));
        auto found = code_of_label.find(label);
        if (found == code_of_label.end()) {
            found = code_of_label.emplace(label, n_classes).first;
            ++n_classes;
        }
        encoded[static_cast<size_t>(row)] = found->second;
    }
    std::vector<int> ordered = encoded;
    std::sort(ordered.begin(), ordered.end());
    std::vector<std::vector<int>> allocation(static_cast<size_t>(n_splits_), std::vector<int>(static_cast<size_t>(n_classes), 0));
    for (int fold = 0; fold < n_splits_; ++fold) {
        for (int row = fold; row < n_samples; row += n_splits_) {
            ++allocation[static_cast<size_t>(fold)][static_cast<size_t>(ordered[static_cast<size_t>(row)])];
        }
    }
    std::vector<std::vector<int>> fold_ids(static_cast<size_t>(n_classes));
    for (int cls = 0; cls < n_classes; ++cls) {
        for (int fold = 0; fold < n_splits_; ++fold) {
            fold_ids[static_cast<size_t>(cls)].insert(
                fold_ids[static_cast<size_t>(cls)].end(),
                static_cast<size_t>(allocation[static_cast<size_t>(fold)][static_cast<size_t>(cls)]), fold);
        }
    }
    if (shuffle_) {
        std::mt19937 rng(random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}());
        for (auto& ids : fold_ids) {
            std::shuffle(ids.begin(), ids.end(), rng);
        }
    }
    std::vector<int> cursor(static_cast<size_t>(n_classes), 0);
    std::vector<int> test_fold(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        int cls = encoded[static_cast<size_t>(row)];
        test_fold[static_cast<size_t>(row)] = fold_ids[static_cast<size_t>(cls)][static_cast<size_t>(cursor[static_cast<size_t>(cls)]++)];
    }
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits(static_cast<size_t>(n_splits_));
    for (int row = 0; row < n_samples; ++row) {
        for (int fold = 0; fold < n_splits_; ++fold) {
            if (test_fold[static_cast<size_t>(row)] == fold) {
                splits[static_cast<size_t>(fold)].second.push_back(row);
            } else {
                splits[static_cast<size_t>(fold)].first.push_back(row);
            }
        }
    }
    return splits;
}

// RepeatedStratifiedKFold implementation
RepeatedStratifiedKFold::RepeatedStratifiedKFold(int n_splits, int n_repeats, int random_state)
    : n_splits_(n_splits), n_repeats_(n_repeats), random_state_(random_state) {
    if (n_splits_ < 1) {
        throw std::invalid_argument("n_splits must be at least 1");
    }
    if (n_repeats_ < 1) {
        throw std::invalid_argument("n_repeats must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> RepeatedStratifiedKFold::split(
    const MatrixXd& X, const VectorXd& y) const {

    if (n_splits_ > X.rows()) {
        throw std::runtime_error("n_splits cannot be greater than the number of samples");
    }

    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    splits.reserve(static_cast<size_t>(n_splits_) * n_repeats_);

    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());

    for (int repeat = 0; repeat < n_repeats_; ++repeat) {
        int seed = random_state_ >= 0 ? (random_state_ + repeat) : static_cast<int>(rng());
        StratifiedKFold skfold(n_splits_, true, seed);
        auto repeat_splits = skfold.split(X, y);
        splits.insert(splits.end(), repeat_splits.begin(), repeat_splits.end());
    }

    return splits;
}

// GroupKFold implementation
GroupKFold::GroupKFold(int n_splits) : n_splits_(n_splits) {
    if (n_splits < 1) {
        throw std::invalid_argument("n_splits must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> GroupKFold::split(
    const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const {
    
    if (X.rows() == 0) {
        throw std::runtime_error("X cannot be empty");
    }
    if (X.rows() != y.size() || X.rows() != groups.size()) {
        throw std::invalid_argument("X, y, and groups must have the same number of samples");
    }
    
    // Group indices by group ID
    std::map<int, std::vector<int>> group_indices;
    for (int i = 0; i < groups.size(); ++i) {
        int group_id = static_cast<int>(groups(i));
        group_indices[group_id].push_back(i);
    }
    
    int n_groups = group_indices.size();
    if (n_splits_ > n_groups) {
        throw std::runtime_error("n_splits cannot be greater than the number of groups");
    }
    
    std::vector<int> group_ids;
    for (const auto& pair : group_indices) {
        group_ids.push_back(pair.first);
    }
    
    int groups_per_fold = n_groups / n_splits_;
    int remainder = n_groups % n_splits_;
    
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits(n_splits_);
    
    // Initialize splits
    for (int i = 0; i < n_splits_; ++i) {
        splits[i] = std::make_pair(std::vector<int>(), std::vector<int>());
    }
    
    // Distribute groups across folds
    int current_group = 0;
    for (int fold = 0; fold < n_splits_; ++fold) {
        int fold_groups = groups_per_fold + (fold < remainder ? 1 : 0);
        
        for (int g = 0; g < fold_groups; ++g) {
            int group_id = group_ids[current_group];
            const std::vector<int>& group_indices_vec = group_indices[group_id];
            
            splits[fold].second.insert(splits[fold].second.end(),
                                     group_indices_vec.begin(), group_indices_vec.end());
            current_group++;
        }
    }
    
    // Build training sets (all groups not in test set)
    for (int fold = 0; fold < n_splits_; ++fold) {
        std::set<int> test_groups;
        for (int idx : splits[fold].second) {
            int group_id = static_cast<int>(groups(idx));
            test_groups.insert(group_id);
        }
        
        for (int i = 0; i < groups.size(); ++i) {
            int group_id = static_cast<int>(groups(i));
            if (test_groups.find(group_id) == test_groups.end()) {
                splits[fold].first.push_back(i);
            }
        }
    }
    
    return splits;
}

namespace {

double population_std(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    double mean = 0.0;
    for (double value : values) {
        mean += value;
    }
    mean /= static_cast<double>(values.size());
    double variance = 0.0;
    for (double value : values) {
        double delta = value - mean;
        variance += delta * delta;
    }
    variance /= static_cast<double>(values.size());
    return std::sqrt(variance);
}

bool almost_equal(double left, double right) {
    return std::abs(left - right) <= (1e-8 + 1e-5 * std::abs(right));
}

std::vector<int> sorted_unique_ids(const VectorXd& values) {
    std::set<int> ids;
    for (int i = 0; i < values.size(); ++i) {
        ids.insert(static_cast<int>(values(i)));
    }
    return std::vector<int>(ids.begin(), ids.end());
}

long long combinations_count(int n, int k) {
    if (k < 0 || k > n) {
        return 0;
    }
    k = std::min(k, n - k);
    long long result = 1;
    for (int i = 1; i <= k; ++i) {
        result = result * (n - k + i) / i;
    }
    return result;
}

} // namespace

StratifiedGroupKFold::StratifiedGroupKFold(int n_splits, bool shuffle, int random_state)
    : n_splits_(n_splits), shuffle_(shuffle), random_state_(random_state) {
    if (n_splits_ < 2) {
        throw std::invalid_argument("n_splits must be at least 2");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> StratifiedGroupKFold::split(
    const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const {
    if (X.rows() == 0) {
        throw std::runtime_error("X cannot be empty");
    }
    if (X.rows() != y.size() || X.rows() != groups.size()) {
        throw std::invalid_argument("X, y, and groups must have the same number of samples");
    }
    std::vector<int> classes = sorted_unique_ids(y);
    std::vector<int> group_ids = sorted_unique_ids(groups);
    const int n_classes = static_cast<int>(classes.size());
    const int n_groups = static_cast<int>(group_ids.size());
    if (n_splits_ > n_groups) {
        throw std::invalid_argument("n_splits cannot be greater than the number of groups");
    }

    std::map<int, int> class_index;
    std::map<int, int> group_index;
    for (int i = 0; i < n_classes; ++i) {
        class_index[classes[static_cast<size_t>(i)]] = i;
    }
    for (int i = 0; i < n_groups; ++i) {
        group_index[group_ids[static_cast<size_t>(i)]] = i;
    }

    std::vector<int> y_cnt(static_cast<size_t>(n_classes), 0);
    std::vector<std::vector<double>> y_counts_per_group(
        static_cast<size_t>(n_groups), std::vector<double>(static_cast<size_t>(n_classes), 0.0));
    for (int i = 0; i < y.size(); ++i) {
        int cls = class_index.at(static_cast<int>(y(i)));
        int grp = group_index.at(static_cast<int>(groups(i)));
        y_cnt[static_cast<size_t>(cls)] += 1;
        y_counts_per_group[static_cast<size_t>(grp)][static_cast<size_t>(cls)] += 1.0;
    }
    bool every_class_smaller = true;
    int smallest = y_cnt.empty() ? 0 : y_cnt[0];
    for (int count : y_cnt) {
        every_class_smaller = every_class_smaller && n_splits_ > count;
        smallest = std::min(smallest, count);
    }
    if (every_class_smaller) {
        throw std::invalid_argument("n_splits cannot be greater than the number of members in each class");
    }
    (void)smallest;

    if (shuffle_) {
        std::vector<int> permutation(static_cast<size_t>(n_groups));
        std::iota(permutation.begin(), permutation.end(), 0);
        const uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
        NumpyStream rng(seed);
        numpy_shuffle(permutation, rng);
        std::vector<std::vector<double>> shuffled_counts(static_cast<size_t>(n_groups));
        std::vector<int> inverse(static_cast<size_t>(n_groups));
        for (int index = 0; index < n_groups; ++index) {
            shuffled_counts[static_cast<size_t>(index)] = y_counts_per_group[static_cast<size_t>(permutation[static_cast<size_t>(index)])];
            inverse[static_cast<size_t>(permutation[static_cast<size_t>(index)])] = index;
        }
        y_counts_per_group = std::move(shuffled_counts);
        for (auto& entry : group_index) {
            entry.second = inverse[static_cast<size_t>(entry.second)];
        }
    }

    std::vector<double> group_std(static_cast<size_t>(n_groups));
    for (int g = 0; g < n_groups; ++g) {
        group_std[static_cast<size_t>(g)] = population_std(y_counts_per_group[static_cast<size_t>(g)]);
    }
    std::vector<int> sorted_groups(static_cast<size_t>(n_groups));
    std::iota(sorted_groups.begin(), sorted_groups.end(), 0);
    std::stable_sort(sorted_groups.begin(), sorted_groups.end(), [&](int left, int right) {
        return group_std[static_cast<size_t>(left)] > group_std[static_cast<size_t>(right)];
    });

    std::vector<std::vector<double>> y_counts_per_fold(
        static_cast<size_t>(n_splits_), std::vector<double>(static_cast<size_t>(n_classes), 0.0));
    std::vector<std::set<int>> groups_per_fold(static_cast<size_t>(n_splits_));

    for (int group_idx : sorted_groups) {
        const std::vector<double>& group_y_counts = y_counts_per_group[static_cast<size_t>(group_idx)];
        int best_fold = 0;
        double min_eval = std::numeric_limits<double>::infinity();
        double min_samples = std::numeric_limits<double>::infinity();
        for (int fold = 0; fold < n_splits_; ++fold) {
            for (int cls = 0; cls < n_classes; ++cls) {
                y_counts_per_fold[static_cast<size_t>(fold)][static_cast<size_t>(cls)] +=
                    group_y_counts[static_cast<size_t>(cls)];
            }
            std::vector<double> std_per_class(static_cast<size_t>(n_classes), 0.0);
            for (int cls = 0; cls < n_classes; ++cls) {
                std::vector<double> proportions(static_cast<size_t>(n_splits_));
                for (int candidate = 0; candidate < n_splits_; ++candidate) {
                    proportions[static_cast<size_t>(candidate)] =
                        y_counts_per_fold[static_cast<size_t>(candidate)][static_cast<size_t>(cls)] /
                        static_cast<double>(y_cnt[static_cast<size_t>(cls)]);
                }
                std_per_class[static_cast<size_t>(cls)] = population_std(proportions);
            }
            for (int cls = 0; cls < n_classes; ++cls) {
                y_counts_per_fold[static_cast<size_t>(fold)][static_cast<size_t>(cls)] -=
                    group_y_counts[static_cast<size_t>(cls)];
            }
            double fold_eval = 0.0;
            for (double value : std_per_class) {
                fold_eval += value;
            }
            fold_eval /= static_cast<double>(n_classes);
            double samples_in_fold = 0.0;
            for (double value : y_counts_per_fold[static_cast<size_t>(fold)]) {
                samples_in_fold += value;
            }
            if (fold_eval < min_eval || (almost_equal(fold_eval, min_eval) && samples_in_fold < min_samples)) {
                min_eval = fold_eval;
                min_samples = samples_in_fold;
                best_fold = fold;
            }
        }
        for (int cls = 0; cls < n_classes; ++cls) {
            y_counts_per_fold[static_cast<size_t>(best_fold)][static_cast<size_t>(cls)] +=
                group_y_counts[static_cast<size_t>(cls)];
        }
        groups_per_fold[static_cast<size_t>(best_fold)].insert(group_idx);
    }

    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits(static_cast<size_t>(n_splits_));
    for (int fold = 0; fold < n_splits_; ++fold) {
        for (int i = 0; i < groups.size(); ++i) {
            int grp = group_index.at(static_cast<int>(groups(i)));
            if (groups_per_fold[static_cast<size_t>(fold)].count(grp) != 0) {
                splits[static_cast<size_t>(fold)].second.push_back(i);
            } else {
                splits[static_cast<size_t>(fold)].first.push_back(i);
            }
        }
    }
    return splits;
}

Params StratifiedGroupKFold::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)},
            {"shuffle", shuffle_ ? "true" : "false"},
            {"random_state", std::to_string(random_state_)}};
}

void StratifiedGroupKFold::set_params(const Params& params) {
    n_splits_ = utils::get_param_int(params, "n_splits", n_splits_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    auto shuffle = params.find("shuffle");
    if (shuffle != params.end()) {
        shuffle_ = shuffle->second == "true" || shuffle->second == "1";
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> LeaveOneGroupOut::split(
    const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const {
    (void)y;
    if (X.rows() != groups.size()) {
        throw std::invalid_argument("X and groups must have the same number of samples");
    }
    std::vector<int> group_ids = sorted_unique_ids(groups);
    if (group_ids.size() < 2) {
        throw std::invalid_argument("LeaveOneGroupOut expects at least 2 unique groups");
    }
    n_splits_ = static_cast<int>(group_ids.size());
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits(group_ids.size());
    for (size_t fold = 0; fold < group_ids.size(); ++fold) {
        int held_out = group_ids[fold];
        for (int i = 0; i < groups.size(); ++i) {
            if (static_cast<int>(groups(i)) == held_out) {
                splits[fold].second.push_back(i);
            } else {
                splits[fold].first.push_back(i);
            }
        }
    }
    return splits;
}

int LeaveOneGroupOut::get_n_splits(const VectorXd& groups) const {
    return static_cast<int>(sorted_unique_ids(groups).size());
}

LeavePGroupsOut::LeavePGroupsOut(int n_groups) : n_groups_(n_groups) {
    if (n_groups_ < 1) {
        throw std::invalid_argument("n_groups must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> LeavePGroupsOut::split(
    const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const {
    (void)y;
    if (X.rows() != groups.size()) {
        throw std::invalid_argument("X and groups must have the same number of samples");
    }
    std::vector<int> group_ids = sorted_unique_ids(groups);
    if (n_groups_ >= static_cast<int>(group_ids.size())) {
        throw std::invalid_argument("LeavePGroupsOut expects at least n_groups + 1 unique groups");
    }
    std::vector<int> choice(static_cast<size_t>(n_groups_));
    std::iota(choice.begin(), choice.end(), 0);
    const int n_unique = static_cast<int>(group_ids.size());
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    while (true) {
        std::set<int> held_out;
        for (int index : choice) {
            held_out.insert(group_ids[static_cast<size_t>(index)]);
        }
        std::vector<int> train;
        std::vector<int> test;
        for (int i = 0; i < groups.size(); ++i) {
            if (held_out.count(static_cast<int>(groups(i))) != 0) {
                test.push_back(i);
            } else {
                train.push_back(i);
            }
        }
        splits.emplace_back(std::move(train), std::move(test));

        int cursor = n_groups_ - 1;
        while (cursor >= 0 && choice[static_cast<size_t>(cursor)] == n_unique - n_groups_ + cursor) {
            --cursor;
        }
        if (cursor < 0) {
            break;
        }
        ++choice[static_cast<size_t>(cursor)];
        for (int next = cursor + 1; next < n_groups_; ++next) {
            choice[static_cast<size_t>(next)] = choice[static_cast<size_t>(next - 1)] + 1;
        }
    }
    n_splits_ = static_cast<int>(splits.size());
    return splits;
}

int LeavePGroupsOut::get_n_splits(const VectorXd& groups) const {
    return static_cast<int>(combinations_count(static_cast<int>(sorted_unique_ids(groups).size()), n_groups_));
}

Params LeavePGroupsOut::get_params() const {
    return {{"n_groups", std::to_string(n_groups_)}};
}

// ShuffleSplit implementation
ShuffleSplit::ShuffleSplit(int n_splits, double test_size, double train_size, int random_state)
    : n_splits_(n_splits), test_size_(test_size), train_size_(train_size), random_state_(random_state) {
    if (n_splits_ < 1) {
        throw std::invalid_argument("n_splits must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> ShuffleSplit::split(const MatrixXd& X, const VectorXd& y) const {
    int n_samples = X.rows();
    int n_test = compute_test_size(n_samples, test_size_, train_size_);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    splits.reserve(n_splits_);

    std::vector<int> indices(n_samples);
    std::iota(indices.begin(), indices.end(), 0);

    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());

    for (int i = 0; i < n_splits_; ++i) {
        std::shuffle(indices.begin(), indices.end(), rng);
        std::vector<int> test_indices(indices.begin(), indices.begin() + n_test);
        std::vector<int> train_indices(indices.begin() + n_test, indices.end());
        splits.emplace_back(train_indices, test_indices);
    }

    return splits;
}

// StratifiedShuffleSplit implementation
StratifiedShuffleSplit::StratifiedShuffleSplit(int n_splits, double test_size, double train_size, int random_state)
    : n_splits_(n_splits), test_size_(test_size), train_size_(train_size), random_state_(random_state) {
    if (n_splits_ < 1) {
        throw std::invalid_argument("n_splits must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> StratifiedShuffleSplit::split(
    const MatrixXd& X, const VectorXd& y) const {

    if (X.rows() != y.size()) {
        throw std::invalid_argument("X and y must have the same number of samples");
    }
    int n_samples = X.rows();
    int n_test = compute_test_size(n_samples, test_size_, train_size_);

    std::map<int, std::vector<int>> class_indices;
    for (int i = 0; i < y.size(); ++i) {
        class_indices[static_cast<int>(y(i))].push_back(i);
    }

    if (class_indices.empty()) {
        throw std::runtime_error("y must contain at least one class");
    }

    for (const auto& entry : class_indices) {
        if (entry.second.size() < 2) {
            throw std::runtime_error("Each class must contain at least 2 samples for stratified shuffle split");
        }
    }

    std::vector<int> class_labels;
    std::vector<int> class_counts;
    std::vector<double> class_fracs;
    int n_classes = class_indices.size();
    class_labels.reserve(n_classes);
    class_counts.reserve(n_classes);
    class_fracs.reserve(n_classes);

    for (const auto& entry : class_indices) {
        class_labels.push_back(entry.first);
        class_counts.push_back(static_cast<int>(entry.second.size()));
        class_fracs.push_back(static_cast<double>(entry.second.size()) / n_samples);
    }

    std::vector<int> base_test_counts(n_classes, 0);
    std::vector<double> remainders(n_classes, 0.0);
    int assigned = 0;

    for (int i = 0; i < n_classes; ++i) {
        double exact = class_fracs[i] * n_test;
        int count = static_cast<int>(std::floor(exact));
        base_test_counts[i] = count;
        remainders[i] = exact - count;
        assigned += count;
    }

    int remaining = n_test - assigned;
    std::vector<int> order(n_classes);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return remainders[a] > remainders[b];
    });
    for (int i = 0; i < remaining; ++i) {
        base_test_counts[order[i % n_classes]]++;
    }

    for (int i = 0; i < n_classes; ++i) {
        if (base_test_counts[i] >= class_counts[i]) {
            base_test_counts[i] = class_counts[i] - 1;
        }
    }

    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    splits.reserve(n_splits_);

    for (int split_idx = 0; split_idx < n_splits_; ++split_idx) {
        std::vector<int> train_indices;
        std::vector<int> test_indices;
        train_indices.reserve(n_samples - n_test);
        test_indices.reserve(n_test);

        for (int i = 0; i < n_classes; ++i) {
            int label = class_labels[i];
            std::vector<int> indices = class_indices[label];
            std::shuffle(indices.begin(), indices.end(), rng);

            int n_test_class = base_test_counts[i];
            test_indices.insert(test_indices.end(), indices.begin(), indices.begin() + n_test_class);
            train_indices.insert(train_indices.end(), indices.begin() + n_test_class, indices.end());
        }

        splits.emplace_back(train_indices, test_indices);
    }

    return splits;
}

// GroupShuffleSplit implementation
GroupShuffleSplit::GroupShuffleSplit(int n_splits, double test_size, double train_size, int random_state)
    : n_splits_(n_splits), test_size_(test_size), train_size_(train_size), random_state_(random_state) {
    if (n_splits_ < 1) {
        throw std::invalid_argument("n_splits must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> GroupShuffleSplit::split(
    const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const {

    if (X.rows() == 0) {
        throw std::runtime_error("X cannot be empty");
    }
    if (X.rows() != y.size() || X.rows() != groups.size()) {
        throw std::invalid_argument("X, y, and groups must have the same number of samples");
    }

    std::map<int, std::vector<int>> group_indices;
    for (int i = 0; i < groups.size(); ++i) {
        int group_id = static_cast<int>(groups(i));
        group_indices[group_id].push_back(i);
    }

    int n_groups = group_indices.size();
    if (n_groups < 2) {
        throw std::runtime_error("Need at least 2 groups to split");
    }

    int n_test_groups = compute_test_size(n_groups, test_size_, train_size_);

    std::vector<int> group_ids;
    group_ids.reserve(n_groups);
    for (const auto& entry : group_indices) {
        group_ids.push_back(entry.first);
    }

    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    splits.reserve(n_splits_);

    for (int split_idx = 0; split_idx < n_splits_; ++split_idx) {
        std::shuffle(group_ids.begin(), group_ids.end(), rng);

        std::set<int> test_groups(group_ids.begin(), group_ids.begin() + n_test_groups);

        std::vector<int> train_indices;
        std::vector<int> test_indices;

        for (const auto& entry : group_indices) {
            const std::vector<int>& indices = entry.second;
            if (test_groups.count(entry.first)) {
                test_indices.insert(test_indices.end(), indices.begin(), indices.end());
            } else {
                train_indices.insert(train_indices.end(), indices.begin(), indices.end());
            }
        }

        splits.emplace_back(train_indices, test_indices);
    }

    return splits;
}

// PredefinedSplit implementation
PredefinedSplit::PredefinedSplit(const std::vector<int>& test_fold)
    : test_fold_(test_fold) {
    std::set<int> fold_ids;
    for (int fold : test_fold_) {
        if (fold >= 0) {
            fold_ids.insert(fold);
        }
    }
    n_splits_ = static_cast<int>(fold_ids.size());
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> PredefinedSplit::split(
    const MatrixXd& X, const VectorXd& y) const {

    if (static_cast<int>(test_fold_.size()) != X.rows()) {
        throw std::invalid_argument("test_fold must have the same number of samples as X");
    }

    std::set<int> fold_ids;
    for (int fold : test_fold_) {
        if (fold >= 0) {
            fold_ids.insert(fold);
        }
    }

    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    splits.reserve(fold_ids.size());

    for (int fold_id : fold_ids) {
        std::vector<int> train_indices;
        std::vector<int> test_indices;
        for (int i = 0; i < static_cast<int>(test_fold_.size()); ++i) {
            if (test_fold_[i] == fold_id) {
                test_indices.push_back(i);
            } else {
                train_indices.push_back(i);
            }
        }
        splits.emplace_back(train_indices, test_indices);
    }

    return splits;
}

// LeaveOneOut implementation
std::vector<std::pair<std::vector<int>, std::vector<int>>> LeaveOneOut::split(
    const MatrixXd& X, const VectorXd& y) const {

    int n_samples = X.rows();
    if (n_samples < 1) {
        throw std::runtime_error("X cannot be empty");
    }

    n_splits_ = n_samples;
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    splits.reserve(n_samples);

    for (int i = 0; i < n_samples; ++i) {
        std::vector<int> train_indices;
        std::vector<int> test_indices = {i};
        train_indices.reserve(n_samples - 1);

        for (int j = 0; j < n_samples; ++j) {
            if (j != i) {
                train_indices.push_back(j);
            }
        }
        splits.emplace_back(train_indices, test_indices);
    }

    return splits;
}

// LeavePOut implementation
LeavePOut::LeavePOut(int p) : p_(p) {
    if (p_ < 1) {
        throw std::invalid_argument("p must be at least 1");
    }
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> LeavePOut::split(
    const MatrixXd& X, const VectorXd& y) const {

    int n_samples = X.rows();
    if (n_samples == 0) {
        throw std::runtime_error("X cannot be empty");
    }
    if (p_ > n_samples) {
        throw std::invalid_argument("p cannot be greater than number of samples");
    }

    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;

    std::vector<int> comb(p_);
    std::iota(comb.begin(), comb.end(), 0);

    while (true) {
        std::vector<int> test_indices = comb;
        std::vector<int> train_indices;
        train_indices.reserve(n_samples - p_);

        int comb_idx = 0;
        for (int i = 0; i < n_samples; ++i) {
            if (comb_idx < p_ && comb[comb_idx] == i) {
                ++comb_idx;
            } else {
                train_indices.push_back(i);
            }
        }
        splits.emplace_back(train_indices, test_indices);

        int i = p_ - 1;
        while (i >= 0 && comb[i] == n_samples - p_ + i) {
            --i;
        }
        if (i < 0) {
            break;
        }
        comb[i]++;
        for (int j = i + 1; j < p_; ++j) {
            comb[j] = comb[j - 1] + 1;
        }
    }

    n_splits_ = static_cast<int>(splits.size());
    return splits;
}

// cross_val_score implementation
VectorXd cross_val_score(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                        const BaseCrossValidator& cv, const std::string& scoring) {
    
    auto splits = cv.split(X, y);
    int n_splits = splits.size();
    VectorXd scores(n_splits);
    
    for (int i = 0; i < n_splits; ++i) {
        const auto& train_indices = splits[i].first;
        const auto& test_indices = splits[i].second;
        
        // Create train and test sets
        MatrixXd X_train(train_indices.size(), X.cols());
        VectorXd y_train(train_indices.size());
        MatrixXd X_test(test_indices.size(), X.cols());
        VectorXd y_test(test_indices.size());
        
        for (size_t j = 0; j < train_indices.size(); ++j) {
            X_train.row(j) = X.row(train_indices[j]);
            y_train(j) = y(train_indices[j]);
        }
        
        for (size_t j = 0; j < test_indices.size(); ++j) {
            X_test.row(j) = X.row(test_indices[j]);
            y_test(j) = y(test_indices[j]);
        }
        
        // Train estimator
        estimator.fit(X_train, y_train);
        
        // Make predictions
        VectorXd y_pred;
        if (auto* predictor = dynamic_cast<const Predictor*>(&estimator)) {
            y_pred = predictor->predict(X_test);
        } else {
            throw std::runtime_error("Estimator must be a Predictor to make predictions");
        }
        
        scores(i) = metrics::score_predictions(scoring, y_test, y_pred);
    }
    
    return scores;
}

namespace {

void copy_rows(const MatrixXd& X, const VectorXd& y, const std::vector<int>& indices,
               MatrixXd& X_out, VectorXd& y_out) {
    X_out.resize(static_cast<int>(indices.size()), X.cols());
    y_out.resize(static_cast<int>(indices.size()));
    for (size_t row = 0; row < indices.size(); ++row) {
        X_out.row(static_cast<int>(row)) = X.row(indices[row]);
        y_out(static_cast<int>(row)) = y(indices[row]);
    }
}

VectorXd predict_rows(const Estimator& estimator, const MatrixXd& X) {
    const auto* predictor = dynamic_cast<const Predictor*>(&estimator);
    if (predictor == nullptr) {
        throw std::runtime_error("Estimator must be a Predictor to make predictions");
    }
    return predictor->predict(X);
}

std::vector<int> absolute_train_sizes(const VectorXd& train_sizes, int n_max, bool fractions) {
    std::vector<int> sizes;
    sizes.reserve(static_cast<size_t>(train_sizes.size()));
    for (int i = 0; i < train_sizes.size(); ++i) {
        double requested = train_sizes(i);
        int absolute = 0;
        if (fractions) {
            if (requested <= 0.0 || requested > 1.0) {
                throw std::invalid_argument("fractional train_sizes must lie in (0, 1]");
            }
            absolute = static_cast<int>(requested * static_cast<double>(n_max));
            absolute = std::max(1, std::min(n_max, absolute));
        } else {
            absolute = static_cast<int>(requested);
            if (absolute <= 0 || absolute > n_max) {
                throw std::invalid_argument("absolute train_sizes must lie in (0, n_max_training_samples]");
            }
        }
        sizes.push_back(absolute);
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
}

std::string format_param(double value) {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

} // namespace

CrossValidateResult cross_validate(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                                   const BaseCrossValidator& cv, const std::string& scoring,
                                   bool return_train_score) {
    auto splits = cv.split(X, y);
    const int n_splits = static_cast<int>(splits.size());
    CrossValidateResult result;
    result.test_score.resize(n_splits);
    result.fit_time.resize(n_splits);
    result.score_time.resize(n_splits);
    if (return_train_score) {
        result.train_score.resize(n_splits);
    }

    for (int fold = 0; fold < n_splits; ++fold) {
        MatrixXd X_train;
        VectorXd y_train;
        MatrixXd X_test;
        VectorXd y_test;
        copy_rows(X, y, splits[static_cast<size_t>(fold)].first, X_train, y_train);
        copy_rows(X, y, splits[static_cast<size_t>(fold)].second, X_test, y_test);

        auto fit_start = std::chrono::steady_clock::now();
        estimator.fit(X_train, y_train);
        result.fit_time(fold) = std::chrono::duration<double>(std::chrono::steady_clock::now() - fit_start).count();

        auto score_start = std::chrono::steady_clock::now();
        result.test_score(fold) = metrics::score_predictions(scoring, y_test, predict_rows(estimator, X_test));
        if (return_train_score) {
            result.train_score(fold) = metrics::score_predictions(scoring, y_train, predict_rows(estimator, X_train));
        }
        result.score_time(fold) = std::chrono::duration<double>(std::chrono::steady_clock::now() - score_start).count();
    }
    return result;
}

VectorXd cross_val_predict(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                           const BaseCrossValidator& cv) {
    auto splits = cv.split(X, y);
    VectorXd predictions = VectorXd::Constant(X.rows(), std::numeric_limits<double>::quiet_NaN());
    std::vector<int> seen(static_cast<size_t>(X.rows()), 0);
    for (const auto& split : splits) {
        MatrixXd X_train;
        VectorXd y_train;
        MatrixXd X_test;
        VectorXd y_test;
        copy_rows(X, y, split.first, X_train, y_train);
        copy_rows(X, y, split.second, X_test, y_test);
        estimator.fit(X_train, y_train);
        VectorXd predicted = predict_rows(estimator, X_test);
        for (size_t row = 0; row < split.second.size(); ++row) {
            int index = split.second[row];
            if (seen[static_cast<size_t>(index)] != 0) {
                throw std::invalid_argument("cross_val_predict requires each sample in exactly one test fold");
            }
            seen[static_cast<size_t>(index)] = 1;
            predictions(index) = predicted(static_cast<int>(row));
        }
    }
    for (int flag : seen) {
        if (flag == 0) {
            throw std::invalid_argument("cross_val_predict requires each sample in exactly one test fold");
        }
    }
    return predictions;
}

LearningCurveResult learning_curve(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                                   const BaseCrossValidator& cv, const VectorXd& train_sizes,
                                   const std::string& scoring, bool fractions) {
    auto splits = cv.split(X, y);
    if (splits.empty()) {
        throw std::invalid_argument("learning_curve received no splits");
    }
    std::vector<int> sizes = absolute_train_sizes(train_sizes, static_cast<int>(splits[0].first.size()), fractions);
    const int n_ticks = static_cast<int>(sizes.size());
    const int n_splits = static_cast<int>(splits.size());
    LearningCurveResult result;
    result.train_sizes.resize(n_ticks);
    for (int tick = 0; tick < n_ticks; ++tick) {
        result.train_sizes(tick) = static_cast<double>(sizes[static_cast<size_t>(tick)]);
    }
    result.train_scores = MatrixXd::Zero(n_ticks, n_splits);
    result.test_scores = MatrixXd::Zero(n_ticks, n_splits);

    for (int fold = 0; fold < n_splits; ++fold) {
        const std::vector<int>& train_index = splits[static_cast<size_t>(fold)].first;
        MatrixXd X_test;
        VectorXd y_test;
        copy_rows(X, y, splits[static_cast<size_t>(fold)].second, X_test, y_test);
        for (int tick = 0; tick < n_ticks; ++tick) {
            int n_train = sizes[static_cast<size_t>(tick)];
            if (n_train > static_cast<int>(train_index.size())) {
                throw std::invalid_argument("train size exceeds this fold's training set");
            }
            std::vector<int> subset(train_index.begin(), train_index.begin() + n_train);
            MatrixXd X_train;
            VectorXd y_train;
            copy_rows(X, y, subset, X_train, y_train);
            estimator.fit(X_train, y_train);
            result.train_scores(tick, fold) = metrics::score_predictions(scoring, y_train, predict_rows(estimator, X_train));
            result.test_scores(tick, fold) = metrics::score_predictions(scoring, y_test, predict_rows(estimator, X_test));
        }
    }
    return result;
}

ValidationCurveResult validation_curve(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                                       const std::string& param_name, const VectorXd& param_range,
                                       const BaseCrossValidator& cv, const std::string& scoring) {
    if (param_range.size() == 0) {
        throw std::invalid_argument("param_range cannot be empty");
    }
    Params original = estimator.get_params();
    auto splits = cv.split(X, y);
    const int n_values = static_cast<int>(param_range.size());
    const int n_splits = static_cast<int>(splits.size());
    ValidationCurveResult result;
    result.train_scores = MatrixXd::Zero(n_values, n_splits);
    result.test_scores = MatrixXd::Zero(n_values, n_splits);

    for (int value_index = 0; value_index < n_values; ++value_index) {
        Params update = original;
        update[param_name] = format_param(param_range(value_index));
        estimator.set_params(update);
        for (int fold = 0; fold < n_splits; ++fold) {
            MatrixXd X_train;
            VectorXd y_train;
            MatrixXd X_test;
            VectorXd y_test;
            copy_rows(X, y, splits[static_cast<size_t>(fold)].first, X_train, y_train);
            copy_rows(X, y, splits[static_cast<size_t>(fold)].second, X_test, y_test);
            estimator.fit(X_train, y_train);
            result.train_scores(value_index, fold) =
                metrics::score_predictions(scoring, y_train, predict_rows(estimator, X_train));
            result.test_scores(value_index, fold) =
                metrics::score_predictions(scoring, y_test, predict_rows(estimator, X_test));
        }
    }
    estimator.set_params(original);
    return result;
}

namespace {

const Predictor& as_predictor(const Estimator& estimator, const char* method) {
    const auto* predictor = dynamic_cast<const Predictor*>(&estimator);
    if (predictor == nullptr) {
        throw std::runtime_error(std::string("Estimator does not implement ") + method);
    }
    return *predictor;
}

const Classifier& as_classifier(const Estimator& estimator, const char* method) {
    const auto* classifier = dynamic_cast<const Classifier*>(&estimator);
    if (classifier == nullptr) {
        throw std::runtime_error(std::string("Estimator does not implement ") + method);
    }
    return *classifier;
}

const Transformer& as_transformer(const Estimator& estimator, const char* method) {
    const auto* transformer = dynamic_cast<const Transformer*>(&estimator);
    if (transformer == nullptr) {
        throw std::runtime_error(std::string("Estimator does not implement ") + method);
    }
    return *transformer;
}

VectorXd delegated_score_samples(const Estimator& estimator, const MatrixXd& X) {
    if (const auto* density = dynamic_cast<const density::KernelDensity*>(&estimator)) {
        return density->score_samples(X);
    }
    if (const auto* pipe = dynamic_cast<const pipeline::Pipeline*>(&estimator)) {
        return pipe->score_samples(X);
    }
    throw std::runtime_error("Estimator does not implement score_samples");
}

double mean_ignoring_non_finite(const VectorXd& scores) {
    double total = 0.0;
    int counted = 0;
    for (int index = 0; index < scores.size(); ++index) {
        if (std::isfinite(scores(index))) {
            total += scores(index);
            ++counted;
        }
    }
    if (counted == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return total / static_cast<double>(counted);
}

bool better_score(double candidate, double incumbent) {
    if (!std::isfinite(candidate)) {
        return false;
    }
    if (!std::isfinite(incumbent)) {
        return true;
    }
    return candidate > incumbent;
}

} // namespace

double GridSearchCV::evaluate_candidate(const Params& params, const MatrixXd& X, const VectorXd& y, int candidate) {
    estimator_.set_params(params);
    const auto splits = cv_.split(X, y);
    for (int fold = 0; fold < static_cast<int>(splits.size()); ++fold) {
        MatrixXd X_train;
        VectorXd y_train;
        MatrixXd X_test;
        VectorXd y_test;
        copy_rows(X, y, splits[static_cast<size_t>(fold)].first, X_train, y_train);
        copy_rows(X, y, splits[static_cast<size_t>(fold)].second, X_test, y_test);
        try {
            estimator_.fit(X_train, y_train);
            cv_results_.split_test_score(candidate, fold) =
                metrics::score_predictions(scoring_, y_test, predict_rows(estimator_, X_test));
            if (return_train_score_) {
                cv_results_.split_train_score(candidate, fold) =
                    metrics::score_predictions(scoring_, y_train, predict_rows(estimator_, X_train));
            }
        } catch (const std::exception&) {
            if (raise_on_error_) {
                throw;
            }
            cv_results_.split_test_score(candidate, fold) = error_score_;
            if (return_train_score_) {
                cv_results_.split_train_score(candidate, fold) = error_score_;
            }
        }
    }
    const double mean = mean_ignoring_non_finite(cv_results_.split_test_score.row(candidate));
    cv_results_.mean_test_score(candidate) = mean;
    if (return_train_score_) {
        cv_results_.mean_train_score(candidate) = mean_ignoring_non_finite(cv_results_.split_train_score.row(candidate));
    }
    (void)verbose_;
    (void)n_jobs_;
    return mean;
}

void GridSearchCV::require_refit(const char* method) const {
    if (!refit_) {
        throw std::runtime_error(std::string(method) + " is available only when refit=true");
    }
    if (!searched_) {
        throw std::runtime_error(std::string(method) + " is available only after fit");
    }
}

// GridSearchCV implementation
GridSearchCV::GridSearchCV(Estimator& estimator, const std::vector<Params>& param_grid,
                          const BaseCrossValidator& cv, const std::string& scoring,
                          int n_jobs, bool verbose, bool refit, double error_score,
                          bool return_train_score, bool raise_on_error)
    : estimator_(estimator), param_grid_(param_grid), cv_(cv), scoring_(scoring),
      n_jobs_(n_jobs), verbose_(verbose), refit_(refit), error_score_(error_score),
      return_train_score_(return_train_score), raise_on_error_(raise_on_error) {
    if (param_grid.empty()) {
        throw std::invalid_argument("param_grid cannot be empty");
    }
    if (n_jobs < 1) {
        throw std::invalid_argument("n_jobs must be at least 1");
    }
}

Estimator& GridSearchCV::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    const auto splits = cv_.split(X, y);
    const int n_candidates = static_cast<int>(param_grid_.size());
    const int n_splits = static_cast<int>(splits.size());
    cv_results_.params = param_grid_;
    cv_results_.split_test_score = MatrixXd::Constant(n_candidates, n_splits, error_score_);
    cv_results_.mean_test_score = VectorXd::Constant(n_candidates, error_score_);
    if (return_train_score_) {
        cv_results_.split_train_score = MatrixXd::Constant(n_candidates, n_splits, error_score_);
        cv_results_.mean_train_score = VectorXd::Constant(n_candidates, error_score_);
    }
    best_score_ = -std::numeric_limits<double>::infinity();
    best_params_.clear();
    for (int candidate = 0; candidate < n_candidates; ++candidate) {
        const double mean = evaluate_candidate(param_grid_[static_cast<size_t>(candidate)], X, y, candidate);
        if (best_params_.empty() || better_score(mean, best_score_)) {
            best_score_ = mean;
            best_params_ = param_grid_[static_cast<size_t>(candidate)];
        }
    }
    searched_ = true;
    estimator_.set_params(best_params_);
    if (refit_) {
        estimator_.fit(X, y);
    }
    return estimator_;
}

VectorXd GridSearchCV::predict(const MatrixXd& X) const {
    require_refit("predict");
    return as_predictor(estimator_, "predict").predict(X);
}

VectorXd GridSearchCV::decision_function(const MatrixXd& X) const {
    require_refit("decision_function");
    return as_classifier(estimator_, "decision_function").decision_function(X);
}

MatrixXd GridSearchCV::predict_proba(const MatrixXd& X) const {
    require_refit("predict_proba");
    return as_classifier(estimator_, "predict_proba").predict_proba(X);
}

MatrixXd GridSearchCV::predict_log_proba(const MatrixXd& X) const {
    MatrixXd probabilities = predict_proba(X);
    for (int row = 0; row < probabilities.rows(); ++row) {
        for (int column = 0; column < probabilities.cols(); ++column) {
            probabilities(row, column) = std::log(std::max(probabilities(row, column), 1e-300));
        }
    }
    return probabilities;
}

MatrixXd GridSearchCV::transform(const MatrixXd& X) const {
    require_refit("transform");
    return as_transformer(estimator_, "transform").transform(X);
}

MatrixXd GridSearchCV::inverse_transform(const MatrixXd& X) const {
    require_refit("inverse_transform");
    return as_transformer(estimator_, "inverse_transform").inverse_transform(X);
}

VectorXd GridSearchCV::score_samples(const MatrixXd& X) const {
    require_refit("score_samples");
    return delegated_score_samples(estimator_, X);
}

Params GridSearchCV::best_params() const {
    if (!searched_) {
        throw std::runtime_error("best_params is available only after fit");
    }
    return best_params_;
}

double GridSearchCV::best_score() const {
    if (!searched_) {
        throw std::runtime_error("best_score is available only after fit");
    }
    return best_score_;
}

std::vector<Params> RandomizedSearchCV::draw_candidates() const {
    std::vector<Params> pool = param_distributions_;
    if (lists_mode_) {
        pool = ParameterGrid(distribution_lists_).grid();
    }
    if (pool.empty()) {
        throw std::invalid_argument("param_distributions cannot be empty");
    }
    const int draws = std::min(n_iter_, static_cast<int>(pool.size()));
    const std::vector<int> indices = sample_without_replacement(static_cast<int>(pool.size()), draws, random_state_);
    std::vector<Params> chosen;
    chosen.reserve(indices.size());
    for (int index : indices) {
        chosen.push_back(pool[static_cast<size_t>(index)]);
    }
    return chosen;
}

void RandomizedSearchCV::require_refit(const char* method) const {
    if (!refit_) {
        throw std::runtime_error(std::string(method) + " is available only when refit=true");
    }
    if (!searched_) {
        throw std::runtime_error(std::string(method) + " is available only after fit");
    }
}

// RandomizedSearchCV implementation
RandomizedSearchCV::RandomizedSearchCV(Estimator& estimator, const std::vector<Params>& param_distributions,
                                     const BaseCrossValidator& cv, const std::string& scoring,
                                     int n_iter, int n_jobs, bool verbose, int random_state, bool refit,
                                     double error_score, bool return_train_score, bool raise_on_error)
    : estimator_(estimator), param_distributions_(param_distributions), lists_mode_(false), cv_(cv),
      scoring_(scoring), n_iter_(n_iter), n_jobs_(n_jobs), verbose_(verbose), random_state_(random_state),
      refit_(refit), error_score_(error_score), return_train_score_(return_train_score),
      raise_on_error_(raise_on_error) {
    if (param_distributions.empty()) {
        throw std::invalid_argument("param_distributions cannot be empty");
    }
    if (n_iter <= 0) {
        throw std::invalid_argument("n_iter must be positive");
    }
    if (n_jobs < 1) {
        throw std::invalid_argument("n_jobs must be at least 1");
    }
}

RandomizedSearchCV::RandomizedSearchCV(Estimator& estimator,
                                     const std::map<std::string, std::vector<std::string>>& param_distributions,
                                     const BaseCrossValidator& cv, const std::string& scoring, int n_iter, int n_jobs,
                                     bool verbose, int random_state, bool refit, double error_score,
                                     bool return_train_score, bool raise_on_error)
    : estimator_(estimator), distribution_lists_(param_distributions), lists_mode_(true), cv_(cv), scoring_(scoring),
      n_iter_(n_iter), n_jobs_(n_jobs), verbose_(verbose), random_state_(random_state), refit_(refit),
      error_score_(error_score), return_train_score_(return_train_score), raise_on_error_(raise_on_error) {
    if (param_distributions.empty()) {
        throw std::invalid_argument("param_distributions cannot be empty");
    }
    if (n_iter <= 0) {
        throw std::invalid_argument("n_iter must be positive");
    }
    if (n_jobs < 1) {
        throw std::invalid_argument("n_jobs must be at least 1");
    }
}

Estimator& RandomizedSearchCV::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    sampled_ = draw_candidates();
    const auto splits = cv_.split(X, y);
    const int n_candidates = static_cast<int>(sampled_.size());
    const int n_splits = static_cast<int>(splits.size());
    cv_results_.params = sampled_;
    cv_results_.split_test_score = MatrixXd::Constant(n_candidates, n_splits, error_score_);
    cv_results_.mean_test_score = VectorXd::Constant(n_candidates, error_score_);
    if (return_train_score_) {
        cv_results_.split_train_score = MatrixXd::Constant(n_candidates, n_splits, error_score_);
        cv_results_.mean_train_score = VectorXd::Constant(n_candidates, error_score_);
    }
    best_score_ = -std::numeric_limits<double>::infinity();
    best_params_.clear();
    for (int candidate = 0; candidate < n_candidates; ++candidate) {
        estimator_.set_params(sampled_[static_cast<size_t>(candidate)]);
        for (int fold = 0; fold < n_splits; ++fold) {
            MatrixXd X_train;
            VectorXd y_train;
            MatrixXd X_test;
            VectorXd y_test;
            copy_rows(X, y, splits[static_cast<size_t>(fold)].first, X_train, y_train);
            copy_rows(X, y, splits[static_cast<size_t>(fold)].second, X_test, y_test);
            try {
                estimator_.fit(X_train, y_train);
                cv_results_.split_test_score(candidate, fold) =
                    metrics::score_predictions(scoring_, y_test, predict_rows(estimator_, X_test));
                if (return_train_score_) {
                    cv_results_.split_train_score(candidate, fold) =
                        metrics::score_predictions(scoring_, y_train, predict_rows(estimator_, X_train));
                }
            } catch (const std::exception&) {
                if (raise_on_error_) {
                    throw;
                }
                cv_results_.split_test_score(candidate, fold) = error_score_;
                if (return_train_score_) {
                    cv_results_.split_train_score(candidate, fold) = error_score_;
                }
            }
        }
        const double mean = mean_ignoring_non_finite(cv_results_.split_test_score.row(candidate));
        cv_results_.mean_test_score(candidate) = mean;
        if (return_train_score_) {
            cv_results_.mean_train_score(candidate) =
                mean_ignoring_non_finite(cv_results_.split_train_score.row(candidate));
        }
        if (best_params_.empty() || better_score(mean, best_score_)) {
            best_score_ = mean;
            best_params_ = sampled_[static_cast<size_t>(candidate)];
        }
    }
    searched_ = true;
    estimator_.set_params(best_params_);
    if (refit_) {
        estimator_.fit(X, y);
    }
    (void)verbose_;
    (void)n_jobs_;
    return estimator_;
}

VectorXd RandomizedSearchCV::predict(const MatrixXd& X) const {
    require_refit("predict");
    return as_predictor(estimator_, "predict").predict(X);
}

VectorXd RandomizedSearchCV::decision_function(const MatrixXd& X) const {
    require_refit("decision_function");
    return as_classifier(estimator_, "decision_function").decision_function(X);
}

MatrixXd RandomizedSearchCV::predict_proba(const MatrixXd& X) const {
    require_refit("predict_proba");
    return as_classifier(estimator_, "predict_proba").predict_proba(X);
}

MatrixXd RandomizedSearchCV::predict_log_proba(const MatrixXd& X) const {
    MatrixXd probabilities = predict_proba(X);
    for (int row = 0; row < probabilities.rows(); ++row) {
        for (int column = 0; column < probabilities.cols(); ++column) {
            probabilities(row, column) = std::log(std::max(probabilities(row, column), 1e-300));
        }
    }
    return probabilities;
}

MatrixXd RandomizedSearchCV::transform(const MatrixXd& X) const {
    require_refit("transform");
    return as_transformer(estimator_, "transform").transform(X);
}

MatrixXd RandomizedSearchCV::inverse_transform(const MatrixXd& X) const {
    require_refit("inverse_transform");
    return as_transformer(estimator_, "inverse_transform").inverse_transform(X);
}

VectorXd RandomizedSearchCV::score_samples(const MatrixXd& X) const {
    require_refit("score_samples");
    return delegated_score_samples(estimator_, X);
}

Params RandomizedSearchCV::best_params() const {
    if (!searched_) {
        throw std::runtime_error("best_params is available only after fit");
    }
    return best_params_;
}

double RandomizedSearchCV::best_score() const {
    if (!searched_) {
        throw std::runtime_error("best_score is available only after fit");
    }
    return best_score_;
}

// Parameter management implementations for KFold
Params KFold::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)},
            {"shuffle", shuffle_ ? "1" : "0"},
            {"random_state", std::to_string(random_state_)}};
}

void KFold::set_params(const Params& params) {
    if (params.find("n_splits") != params.end()) {
        n_splits_ = std::stoi(params.at("n_splits"));
    }
    if (params.find("shuffle") != params.end()) {
        shuffle_ = (params.at("shuffle") == "1");
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
}

// Parameter management implementations for StratifiedKFold
Params StratifiedKFold::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)},
            {"shuffle", shuffle_ ? "1" : "0"},
            {"random_state", std::to_string(random_state_)}};
}

void StratifiedKFold::set_params(const Params& params) {
    if (params.find("n_splits") != params.end()) {
        n_splits_ = std::stoi(params.at("n_splits"));
    }
    if (params.find("shuffle") != params.end()) {
        shuffle_ = (params.at("shuffle") == "1");
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
}

// Parameter management implementations for GroupKFold
Params GroupKFold::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)}};
}

void GroupKFold::set_params(const Params& params) {
    if (params.find("n_splits") != params.end()) {
        n_splits_ = std::stoi(params.at("n_splits"));
    }
}

// Parameter management implementations for RepeatedKFold
Params RepeatedKFold::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)},
            {"n_repeats", std::to_string(n_repeats_)},
            {"random_state", std::to_string(random_state_)}};
}

void RepeatedKFold::set_params(const Params& params) {
    if (params.find("n_splits") != params.end()) {
        n_splits_ = std::stoi(params.at("n_splits"));
    }
    if (params.find("n_repeats") != params.end()) {
        n_repeats_ = std::stoi(params.at("n_repeats"));
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
}

// Parameter management implementations for RepeatedStratifiedKFold
Params RepeatedStratifiedKFold::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)},
            {"n_repeats", std::to_string(n_repeats_)},
            {"random_state", std::to_string(random_state_)}};
}

void RepeatedStratifiedKFold::set_params(const Params& params) {
    if (params.find("n_splits") != params.end()) {
        n_splits_ = std::stoi(params.at("n_splits"));
    }
    if (params.find("n_repeats") != params.end()) {
        n_repeats_ = std::stoi(params.at("n_repeats"));
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
}

// Parameter management implementations for ShuffleSplit
Params ShuffleSplit::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)},
            {"test_size", std::to_string(test_size_)},
            {"train_size", std::to_string(train_size_)},
            {"random_state", std::to_string(random_state_)}};
}

void ShuffleSplit::set_params(const Params& params) {
    if (params.find("n_splits") != params.end()) {
        n_splits_ = std::stoi(params.at("n_splits"));
    }
    if (params.find("test_size") != params.end()) {
        test_size_ = std::stod(params.at("test_size"));
    }
    if (params.find("train_size") != params.end()) {
        train_size_ = std::stod(params.at("train_size"));
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
}

// Parameter management implementations for StratifiedShuffleSplit
Params StratifiedShuffleSplit::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)},
            {"test_size", std::to_string(test_size_)},
            {"train_size", std::to_string(train_size_)},
            {"random_state", std::to_string(random_state_)}};
}

void StratifiedShuffleSplit::set_params(const Params& params) {
    if (params.find("n_splits") != params.end()) {
        n_splits_ = std::stoi(params.at("n_splits"));
    }
    if (params.find("test_size") != params.end()) {
        test_size_ = std::stod(params.at("test_size"));
    }
    if (params.find("train_size") != params.end()) {
        train_size_ = std::stod(params.at("train_size"));
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
}

// Parameter management implementations for GroupShuffleSplit
Params GroupShuffleSplit::get_params() const {
    return {{"n_splits", std::to_string(n_splits_)},
            {"test_size", std::to_string(test_size_)},
            {"train_size", std::to_string(train_size_)},
            {"random_state", std::to_string(random_state_)}};
}

void GroupShuffleSplit::set_params(const Params& params) {
    if (params.find("n_splits") != params.end()) {
        n_splits_ = std::stoi(params.at("n_splits"));
    }
    if (params.find("test_size") != params.end()) {
        test_size_ = std::stod(params.at("test_size"));
    }
    if (params.find("train_size") != params.end()) {
        train_size_ = std::stod(params.at("train_size"));
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
}

// Parameter management implementations for LeavePOut
Params LeavePOut::get_params() const {
    return {{"p", std::to_string(p_)}};
}

void LeavePOut::set_params(const Params& params) {
    if (params.find("p") != params.end()) {
        p_ = std::stoi(params.at("p"));
    }
}

// Parameter management implementations for GridSearchCV
Params GridSearchCV::get_params() const {
    return {{"scoring", scoring_},
            {"n_jobs", std::to_string(n_jobs_)},
            {"verbose", verbose_ ? "1" : "0"},
            {"refit", refit_ ? "true" : "false"},
            {"error_score", std::to_string(error_score_)},
            {"return_train_score", return_train_score_ ? "true" : "false"}};
}

void GridSearchCV::set_params(const Params& params) {
    if (params.find("scoring") != params.end()) {
        scoring_ = params.at("scoring");
    }
    if (params.find("n_jobs") != params.end()) {
        n_jobs_ = std::stoi(params.at("n_jobs"));
    }
    if (params.find("verbose") != params.end()) {
        verbose_ = (params.at("verbose") == "1" || params.at("verbose") == "true");
    }
    if (params.find("refit") != params.end()) {
        refit_ = params.at("refit") == "1" || params.at("refit") == "true";
    }
    if (params.find("error_score") != params.end()) {
        if (params.at("error_score") == "raise") {
            raise_on_error_ = true;
        } else {
            raise_on_error_ = false;
            error_score_ = std::stod(params.at("error_score"));
        }
    }
    if (params.find("return_train_score") != params.end()) {
        return_train_score_ = params.at("return_train_score") == "1" || params.at("return_train_score") == "true";
    }
}

int GridSearchCV::get_n_splits() const {
    return cv_.get_n_splits();
}

// Parameter management implementations for RandomizedSearchCV
Params RandomizedSearchCV::get_params() const {
    return {{"scoring", scoring_},
            {"n_iter", std::to_string(n_iter_)},
            {"n_jobs", std::to_string(n_jobs_)},
            {"verbose", verbose_ ? "1" : "0"},
            {"random_state", std::to_string(random_state_)},
            {"refit", refit_ ? "true" : "false"},
            {"return_train_score", return_train_score_ ? "true" : "false"}};
}

void RandomizedSearchCV::set_params(const Params& params) {
    if (params.find("scoring") != params.end()) {
        scoring_ = params.at("scoring");
    }
    if (params.find("n_iter") != params.end()) {
        n_iter_ = std::stoi(params.at("n_iter"));
    }
    if (params.find("n_jobs") != params.end()) {
        n_jobs_ = std::stoi(params.at("n_jobs"));
    }
    if (params.find("verbose") != params.end()) {
        verbose_ = (params.at("verbose") == "1" || params.at("verbose") == "true");
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
    if (params.find("refit") != params.end()) {
        refit_ = params.at("refit") == "1" || params.at("refit") == "true";
    }
    if (params.find("error_score") != params.end()) {
        if (params.at("error_score") == "raise") {
            raise_on_error_ = true;
        } else {
            raise_on_error_ = false;
            error_score_ = std::stod(params.at("error_score"));
        }
    }
    if (params.find("return_train_score") != params.end()) {
        return_train_score_ = params.at("return_train_score") == "1" || params.at("return_train_score") == "true";
    }
}

int RandomizedSearchCV::get_n_splits() const {
    return cv_.get_n_splits();
}

// TimeSeriesSplit implementation
TimeSeriesSplit::TimeSeriesSplit(int n_splits, int max_train_size, int test_size, int gap)
    : n_splits_(n_splits), max_train_size_(max_train_size), test_size_(test_size), gap_(gap) {}

std::vector<std::pair<std::vector<int>, std::vector<int>>> TimeSeriesSplit::split(const MatrixXd& X, const VectorXd& y) const {
    (void)y;
    const int n_samples = static_cast<int>(X.rows());
    const int n_folds = n_splits_ + 1;
    if (n_folds > n_samples) {
        throw std::invalid_argument("Cannot have number of folds=" + std::to_string(n_folds) +
                                    " greater than the number of samples=" + std::to_string(n_samples) + ".");
    }
    const int test_size = test_size_ > 0 ? test_size_ : n_samples / n_folds;
    if (n_samples - gap_ - test_size * n_splits_ <= 0) {
        throw std::invalid_argument("Too many splits=" + std::to_string(n_splits_) + " for number of samples=" +
                                    std::to_string(n_samples) + " with test_size=" + std::to_string(test_size) +
                                    " and gap=" + std::to_string(gap_) + ".");
    }
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    for (int test_start = n_samples - n_splits_ * test_size; test_start < n_samples; test_start += test_size) {
        const int train_end = test_start - gap_;
        const int train_start = max_train_size_ > 0 && max_train_size_ < train_end ? train_end - max_train_size_ : 0;
        std::vector<int> train_indices;
        std::vector<int> test_indices;
        train_indices.reserve(static_cast<size_t>(train_end - train_start));
        test_indices.reserve(static_cast<size_t>(test_size));
        for (int index = train_start; index < train_end; ++index) {
            train_indices.push_back(index);
        }
        for (int index = test_start; index < test_start + test_size; ++index) {
            test_indices.push_back(index);
        }
        splits.emplace_back(std::move(train_indices), std::move(test_indices));
    }
    return splits;
}

Params TimeSeriesSplit::get_params() const {
    return {
        {"n_splits", std::to_string(n_splits_)},
        {"max_train_size", std::to_string(max_train_size_)},
        {"test_size", std::to_string(test_size_)},
        {"gap", std::to_string(gap_)}
    };
}

void TimeSeriesSplit::set_params(const Params& params) {
    if (params.count("n_splits")) n_splits_ = std::stoi(params.at("n_splits"));
    if (params.count("max_train_size")) max_train_size_ = std::stoi(params.at("max_train_size"));
    if (params.count("test_size")) test_size_ = std::stoi(params.at("test_size"));
    if (params.count("gap")) gap_ = std::stoi(params.at("gap"));
}

// HalvingGridSearchCV implementation
HalvingGridSearchCV::HalvingGridSearchCV(Estimator& estimator, const std::vector<Params>& param_grid,
                                         BaseCrossValidator& cv, const std::string& scoring,
                                         int factor, int min_resources, bool aggressive_elimination,
                                         int n_jobs, bool verbose)
    : estimator_(estimator), param_grid_(param_grid), cv_(cv), scoring_(scoring),
      factor_(factor), min_resources_(min_resources), aggressive_elimination_(aggressive_elimination),
      n_jobs_(n_jobs), verbose_(verbose), best_score_(-std::numeric_limits<double>::infinity()), fitted_(false) {
    if (param_grid_.empty()) {
        throw std::invalid_argument("param_grid cannot be empty");
    }
    if (factor_ < 2) {
        throw std::invalid_argument("factor must be at least 2");
    }
    if (min_resources_ < 1) {
        throw std::invalid_argument("min_resources must be at least 1");
    }
}

Estimator& HalvingGridSearchCV::fit(const MatrixXd& X, const VectorXd& y) {
    int n_samples = X.rows();
    int resources = std::min(min_resources_, n_samples);

    std::vector<Params> candidates = param_grid_;
    std::vector<std::pair<Params, double>> scored;

    while (candidates.size() > 1 && resources <= n_samples) {
        scored = evaluate_candidates(candidates, X, y, resources);

        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });

        int n_keep = std::max(1, static_cast<int>(std::ceil(scored.size() / static_cast<double>(factor_))));
        candidates.clear();
        for (int i = 0; i < n_keep; ++i) {
            candidates.push_back(scored[i].first);
        }

        resources = std::min(n_samples, resources * factor_);
        if (aggressive_elimination_ && candidates.size() <= 1) {
            break;
        }
    }

    scored = evaluate_candidates(candidates, X, y, n_samples);
    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    best_params_ = scored.front().first;
    best_score_ = scored.front().second;

    estimator_.set_params(best_params_);
    estimator_.fit(X, y);
    fitted_ = true;
    return estimator_;
}

VectorXd HalvingGridSearchCV::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("HalvingGridSearchCV must be fitted before predict");
    }
    if (auto* predictor = dynamic_cast<const Predictor*>(&estimator_)) {
        return predictor->predict(X);
    }
    throw std::runtime_error("Estimator must be a Predictor to make predictions");
}

Params HalvingGridSearchCV::best_params() const {
    return best_params_;
}

double HalvingGridSearchCV::best_score() const {
    return best_score_;
}

Params HalvingGridSearchCV::get_params() const {
    return {{"scoring", scoring_},
            {"factor", std::to_string(factor_)},
            {"min_resources", std::to_string(min_resources_)},
            {"aggressive_elimination", aggressive_elimination_ ? "1" : "0"},
            {"n_jobs", std::to_string(n_jobs_)},
            {"verbose", verbose_ ? "1" : "0"}};
}

Estimator& HalvingGridSearchCV::set_params(const Params& params) {
    if (params.count("scoring")) scoring_ = params.at("scoring");
    if (params.count("factor")) factor_ = std::stoi(params.at("factor"));
    if (params.count("min_resources")) min_resources_ = std::stoi(params.at("min_resources"));
    if (params.count("aggressive_elimination")) aggressive_elimination_ = (params.at("aggressive_elimination") == "1");
    if (params.count("n_jobs")) n_jobs_ = std::stoi(params.at("n_jobs"));
    if (params.count("verbose")) verbose_ = (params.at("verbose") == "1");
    return *this;
}

int HalvingGridSearchCV::get_n_splits() const {
    return cv_.get_n_splits();
}

std::vector<std::pair<Params, double>> HalvingGridSearchCV::evaluate_candidates(
    const std::vector<Params>& candidates, const MatrixXd& X, const VectorXd& y, int n_resources) {

    int n_samples = X.rows();
    int resources = std::min(n_resources, n_samples);
    int min_cv = cv_.get_n_splits();
    if (resources < min_cv) {
        resources = std::min(n_samples, min_cv);
    }
    if (resources < 1) {
        throw std::runtime_error("Insufficient resources for evaluation");
    }

    MatrixXd X_sub = X.topRows(resources);
    VectorXd y_sub = y.head(resources);

    std::vector<std::pair<Params, double>> results;
    results.reserve(candidates.size());

    for (const auto& params : candidates) {
        estimator_.set_params(params);
        VectorXd scores = cross_val_score(estimator_, X_sub, y_sub, cv_, scoring_);
        results.emplace_back(params, scores.mean());
    }

    return results;
}

// HalvingRandomSearchCV implementation
HalvingRandomSearchCV::HalvingRandomSearchCV(Estimator& estimator, const std::map<std::string, std::vector<std::string>>& param_distributions,
                                             BaseCrossValidator& cv, const std::string& scoring,
                                             int n_candidates, int factor, int min_resources,
                                             bool aggressive_elimination, int random_state,
                                             int n_jobs, bool verbose)
    : estimator_(estimator), param_distributions_(param_distributions), cv_(cv), scoring_(scoring),
      n_candidates_(n_candidates), factor_(factor), min_resources_(min_resources),
      aggressive_elimination_(aggressive_elimination), random_state_(random_state),
      n_jobs_(n_jobs), verbose_(verbose), best_score_(-std::numeric_limits<double>::infinity()), fitted_(false) {
    if (param_distributions_.empty()) {
        throw std::invalid_argument("param_distributions cannot be empty");
    }
    if (n_candidates_ < 1) {
        throw std::invalid_argument("n_candidates must be at least 1");
    }
    if (factor_ < 2) {
        throw std::invalid_argument("factor must be at least 2");
    }
    if (min_resources_ < 1) {
        throw std::invalid_argument("min_resources must be at least 1");
    }
}

Estimator& HalvingRandomSearchCV::fit(const MatrixXd& X, const VectorXd& y) {
    int n_samples = X.rows();
    int resources = std::min(min_resources_, n_samples);

    ParameterSampler sampler(param_distributions_, n_candidates_, random_state_);
    std::vector<Params> candidates = sampler.samples();
    std::vector<std::pair<Params, double>> scored;

    while (candidates.size() > 1 && resources <= n_samples) {
        scored = evaluate_candidates(candidates, X, y, resources);

        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });

        int n_keep = std::max(1, static_cast<int>(std::ceil(scored.size() / static_cast<double>(factor_))));
        candidates.clear();
        for (int i = 0; i < n_keep; ++i) {
            candidates.push_back(scored[i].first);
        }

        resources = std::min(n_samples, resources * factor_);
        if (aggressive_elimination_ && candidates.size() <= 1) {
            break;
        }
    }

    scored = evaluate_candidates(candidates, X, y, n_samples);
    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    best_params_ = scored.front().first;
    best_score_ = scored.front().second;

    estimator_.set_params(best_params_);
    estimator_.fit(X, y);
    fitted_ = true;
    return estimator_;
}

VectorXd HalvingRandomSearchCV::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("HalvingRandomSearchCV must be fitted before predict");
    }
    if (auto* predictor = dynamic_cast<const Predictor*>(&estimator_)) {
        return predictor->predict(X);
    }
    throw std::runtime_error("Estimator must be a Predictor to make predictions");
}

Params HalvingRandomSearchCV::best_params() const {
    return best_params_;
}

double HalvingRandomSearchCV::best_score() const {
    return best_score_;
}

Params HalvingRandomSearchCV::get_params() const {
    return {{"scoring", scoring_},
            {"n_candidates", std::to_string(n_candidates_)},
            {"factor", std::to_string(factor_)},
            {"min_resources", std::to_string(min_resources_)},
            {"aggressive_elimination", aggressive_elimination_ ? "1" : "0"},
            {"random_state", std::to_string(random_state_)},
            {"n_jobs", std::to_string(n_jobs_)},
            {"verbose", verbose_ ? "1" : "0"}};
}

Estimator& HalvingRandomSearchCV::set_params(const Params& params) {
    if (params.count("scoring")) scoring_ = params.at("scoring");
    if (params.count("n_candidates")) n_candidates_ = std::stoi(params.at("n_candidates"));
    if (params.count("factor")) factor_ = std::stoi(params.at("factor"));
    if (params.count("min_resources")) min_resources_ = std::stoi(params.at("min_resources"));
    if (params.count("aggressive_elimination")) aggressive_elimination_ = (params.at("aggressive_elimination") == "1");
    if (params.count("random_state")) random_state_ = std::stoi(params.at("random_state"));
    if (params.count("n_jobs")) n_jobs_ = std::stoi(params.at("n_jobs"));
    if (params.count("verbose")) verbose_ = (params.at("verbose") == "1");
    return *this;
}

int HalvingRandomSearchCV::get_n_splits() const {
    return cv_.get_n_splits();
}

std::vector<std::pair<Params, double>> HalvingRandomSearchCV::evaluate_candidates(
    const std::vector<Params>& candidates, const MatrixXd& X, const VectorXd& y, int n_resources) {

    int n_samples = X.rows();
    int resources = std::min(n_resources, n_samples);
    int min_cv = cv_.get_n_splits();
    if (resources < min_cv) {
        resources = std::min(n_samples, min_cv);
    }
    if (resources < 1) {
        throw std::runtime_error("Insufficient resources for evaluation");
    }

    MatrixXd X_sub = X.topRows(resources);
    VectorXd y_sub = y.head(resources);

    std::vector<std::pair<Params, double>> results;
    results.reserve(candidates.size());

    for (const auto& params : candidates) {
        estimator_.set_params(params);
        VectorXd scores = cross_val_score(estimator_, X_sub, y_sub, cv_, scoring_);
        results.emplace_back(params, scores.mean());
    }

    return results;
}

} // namespace model_selection
} // namespace ingenuityml
