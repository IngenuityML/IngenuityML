#include "ingenuityml/extra_trees.hpp"
#include "ingenuityml/base.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <random>
#include <set>

namespace {

constexpr uint32_t kRandMax = 2147483647u;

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

NumpyStream forest_stream(int random_state) {
    if (random_state >= 0) {
        return NumpyStream(static_cast<uint32_t>(random_state));
    }
    return NumpyStream(std::random_device{}());
}

ingenuityml::VectorXd bootstrap_weights(int n_samples, int tree_seed) {
    NumpyStream stream(static_cast<uint32_t>(tree_seed));
    ingenuityml::VectorXd weights = ingenuityml::VectorXd::Zero(n_samples);
    for (int index = 0; index < n_samples; ++index) {
        weights(static_cast<Eigen::Index>(stream.randint(static_cast<uint32_t>(n_samples)))) += 1.0;
    }
    return weights;
}

}  // namespace

namespace ingenuityml {
namespace ensemble {

Estimator& ExtraTreesClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    n_features_ = X.cols();

    std::set<int> unique_classes;
    for (int i = 0; i < y.size(); ++i) {
        unique_classes.insert(static_cast<int>(y(i)));
    }
    classes_.resize(unique_classes.size());
    int class_idx = 0;
    for (int cls : unique_classes) {
        classes_(class_idx++) = cls;
    }

    trees_.clear();
    trees_.reserve(n_estimators_);
    NumpyStream rng = forest_stream(random_state_);
    const int n_samples = static_cast<int>(X.rows());

    for (int t = 0; t < n_estimators_; ++t) {
        const int tree_seed = static_cast<int>(rng.randint(kRandMax));
        tree::ExtraTreeClassifier tree(max_depth_, min_samples_split_, min_samples_leaf_, max_features_, tree_seed);
        if (bootstrap_) {
            tree.fit(X, y, bootstrap_weights(n_samples, tree_seed));
        } else {
            tree.fit(X, y);
        }
        trees_.push_back(std::move(tree));
    }

    fitted_ = true;
    return *this;
}

VectorXi ExtraTreesClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreesClassifier not fitted");
    }
    if (X.cols() != n_features_) {
        std::string msg = "X must have the same number of features as training data. Expected: " +
                         std::to_string(n_features_) + ", got: " + std::to_string(X.cols());
        throw std::runtime_error(msg);
    }
    const MatrixXd proba = predict_proba(X);
    VectorXi pred(X.rows());
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        Eigen::Index best = 0;
        proba.row(row).maxCoeff(&best);
        pred(row) = classes_(best);
    }
    return pred;
}

MatrixXd ExtraTreesClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreesClassifier not fitted");
    }
    if (X.cols() != n_features_) {
        std::string msg = "X must have the same number of features as training data. Expected: " +
                         std::to_string(n_features_) + ", got: " + std::to_string(X.cols());
        throw std::runtime_error(msg);
    }

    MatrixXd proba = MatrixXd::Zero(X.rows(), classes_.size());
    if (trees_.empty()) {
        return proba;
    }
    for (const auto& tree : trees_) {
        proba += tree.predict_proba(X);
    }
    proba /= static_cast<double>(trees_.size());
    return proba;
}

VectorXd ExtraTreesClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreesClassifier not fitted");
    }
    VectorXi cls = predict_classes(X);
    return cls.cast<double>();
}

Params ExtraTreesClassifier::get_params() const {
    Params params;
    params["n_estimators"] = std::to_string(n_estimators_);
    params["max_depth"] = std::to_string(max_depth_);
    params["min_samples_split"] = std::to_string(min_samples_split_);
    params["min_samples_leaf"] = std::to_string(min_samples_leaf_);
    params["max_features"] = std::to_string(max_features_);
    params["bootstrap"] = bootstrap_ ? "true" : "false";
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& ExtraTreesClassifier::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    min_samples_split_ = utils::get_param_int(params, "min_samples_split", min_samples_split_);
    min_samples_leaf_ = utils::get_param_int(params, "min_samples_leaf", min_samples_leaf_);
    max_features_ = utils::get_param_int(params, "max_features", max_features_);
    bootstrap_ = utils::get_param_bool(params, "bootstrap", bootstrap_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

Estimator& ExtraTreesRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    n_features_ = X.cols();

    trees_.clear();
    trees_.reserve(n_estimators_);
    NumpyStream rng = forest_stream(random_state_);
    const int n_samples = static_cast<int>(X.rows());

    for (int t = 0; t < n_estimators_; ++t) {
        const int tree_seed = static_cast<int>(rng.randint(kRandMax));
        tree::ExtraTreeRegressor tree(max_depth_, min_samples_split_, min_samples_leaf_, max_features_, tree_seed);
        if (bootstrap_) {
            tree.fit(X, y, bootstrap_weights(n_samples, tree_seed));
        } else {
            tree.fit(X, y);
        }
        trees_.push_back(std::move(tree));
    }

    fitted_ = true;
    return *this;
}

VectorXd ExtraTreesRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ExtraTreesRegressor not fitted");
    }
    if (X.cols() != n_features_) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    VectorXd y = VectorXd::Zero(X.rows());
    for (const auto& tree : trees_) {
        y += tree.predict(X);
    }
    if (!trees_.empty()) {
        y /= static_cast<double>(trees_.size());
    }
    return y;
}

Params ExtraTreesRegressor::get_params() const {
    Params params;
    params["n_estimators"] = std::to_string(n_estimators_);
    params["max_depth"] = std::to_string(max_depth_);
    params["min_samples_split"] = std::to_string(min_samples_split_);
    params["min_samples_leaf"] = std::to_string(min_samples_leaf_);
    params["max_features"] = std::to_string(max_features_);
    params["bootstrap"] = bootstrap_ ? "true" : "false";
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& ExtraTreesRegressor::set_params(const Params& params) {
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
