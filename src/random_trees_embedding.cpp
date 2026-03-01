#include "ingenuityml/random_trees_embedding.hpp"
#include "ingenuityml/base.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <set>

namespace {

constexpr uint32_t kInt32Max = 2147483647u;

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

    double random() {
        const double high = static_cast<double>(next() >> 5) * 67108864.0;
        const double low = static_cast<double>(next() >> 6);
        return (high + low) / 9007199254740992.0;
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

}  // namespace

namespace ingenuityml {
namespace ensemble {

Estimator& RandomTreesEmbedding::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    (void)y;

    n_features_ = static_cast<int>(X.cols());
    int already = 0;
    if (!warm_start_ || !fitted_) {
        trees_.clear();
        categories_.clear();
    } else {
        already = static_cast<int>(trees_.size());
        if (n_estimators_ < already) {
            throw std::invalid_argument("n_estimators must be larger or equal to the number of fitted trees when warm_start is true");
        }
    }
    trees_.reserve(static_cast<size_t>(n_estimators_));
    categories_.reserve(static_cast<size_t>(n_estimators_));

    const uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    NumpyStream target_rng(seed);
    NumpyStream tree_rng(seed);
    const int n_samples = static_cast<int>(X.rows());
    VectorXd targets(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        targets(row) = target_rng.random();
    }
    const int features_per_split = max_features_ <= 0 ? 1 : max_features_;

    for (int tree_index = 0; tree_index < n_estimators_; ++tree_index) {
        const int tree_seed = static_cast<int>(tree_rng.randint(kInt32Max));
        if (tree_index < already) {
            if (bootstrap_) {
                for (int row = 0; row < n_samples; ++row) {
                    (void)tree_rng.randint(static_cast<uint32_t>(n_samples));
                    (void)target_rng.random();
                }
            }
            continue;
        }
        tree::ExtraTreeRegressor tree(max_depth_, min_samples_split_, min_samples_leaf_, features_per_split, tree_seed,
                                      "mse", "random", min_weight_fraction_leaf_, max_leaf_nodes_,
                                      min_impurity_decrease_, 0.0, {});
        MatrixXd fitted_x = X;
        VectorXd fitted_y = targets;
        if (bootstrap_) {
            fitted_x.resize(n_samples, X.cols());
            fitted_y.resize(n_samples);
            for (int row = 0; row < n_samples; ++row) {
                const int draw = static_cast<int>(tree_rng.randint(static_cast<uint32_t>(n_samples)));
                fitted_x.row(row) = X.row(draw);
                fitted_y(row) = target_rng.random();
            }
        }
        tree.fit(fitted_x, fitted_y);
        const VectorXi leaves = tree.apply(fitted_x);
        std::set<int> seen;
        for (int row = 0; row < leaves.size(); ++row) {
            seen.insert(leaves(row));
        }
        categories_.emplace_back(seen.begin(), seen.end());
        trees_.push_back(std::move(tree));
    }

    fitted_ = true;
    return *this;
}

MatrixXd RandomTreesEmbedding::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("RandomTreesEmbedding must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    int width = 0;
    for (const std::vector<int>& categories : categories_) {
        width += static_cast<int>(categories.size());
    }
    MatrixXd embedding = MatrixXd::Zero(X.rows(), width);
    int column = 0;
    for (size_t tree_index = 0; tree_index < trees_.size(); ++tree_index) {
        const VectorXi leaves = trees_[tree_index].apply(X);
        const std::vector<int>& categories = categories_[tree_index];
        for (int row = 0; row < leaves.size(); ++row) {
            const auto found = std::lower_bound(categories.begin(), categories.end(), leaves(row));
            if (found != categories.end() && *found == leaves(row)) {
                embedding(row, column + static_cast<int>(found - categories.begin())) = 1.0;
            }
        }
        column += static_cast<int>(categories.size());
    }
    return embedding;
}

MatrixXd RandomTreesEmbedding::inverse_transform(const MatrixXd& X) const {
    return X;
}

MatrixXd RandomTreesEmbedding::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params RandomTreesEmbedding::get_params() const {
    Params params;
    params["n_estimators"] = std::to_string(n_estimators_);
    params["max_depth"] = std::to_string(max_depth_);
    params["min_samples_split"] = std::to_string(min_samples_split_);
    params["min_samples_leaf"] = std::to_string(min_samples_leaf_);
    params["max_features"] = std::to_string(max_features_);
    params["bootstrap"] = bootstrap_ ? "true" : "false";
    params["random_state"] = std::to_string(random_state_);
    params["min_weight_fraction_leaf"] = std::to_string(min_weight_fraction_leaf_);
    params["max_leaf_nodes"] = std::to_string(max_leaf_nodes_);
    params["min_impurity_decrease"] = std::to_string(min_impurity_decrease_);
    params["warm_start"] = warm_start_ ? "true" : "false";
    params["sparse_output"] = sparse_output_ ? "true" : "false";
    return params;
}

Estimator& RandomTreesEmbedding::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    min_samples_split_ = utils::get_param_int(params, "min_samples_split", min_samples_split_);
    min_samples_leaf_ = utils::get_param_int(params, "min_samples_leaf", min_samples_leaf_);
    max_features_ = utils::get_param_int(params, "max_features", max_features_);
    bootstrap_ = utils::get_param_bool(params, "bootstrap", bootstrap_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace ensemble
} // namespace ingenuityml
