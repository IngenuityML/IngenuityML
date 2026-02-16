#include "ingenuityml/random_forest.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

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

static std::vector<int> bootstrap_indices(int n, std::mt19937& rng) {
    std::uniform_int_distribution<int> uni(0, n - 1);
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = uni(rng);
    return idx;
}

}  // namespace

namespace ingenuityml {
namespace ensemble {

Estimator& RandomForestClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    n_features_ = static_cast<int>(X.cols());
    std::set<int> labels;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        labels.insert(static_cast<int>(y(row)));
    }
    classes_.assign(labels.begin(), labels.end());
    const int feature_limit = max_features_ > 0
                                  ? max_features_
                                  : std::max(1, static_cast<int>(std::sqrt(static_cast<double>(n_features_))));
    const uint32_t forest_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    NumpyStream forest(forest_seed);
    trees_.clear();
    trees_.reserve(static_cast<size_t>(n_estimators_));
    const int n_samples = static_cast<int>(X.rows());
    for (int tree_index = 0; tree_index < n_estimators_; ++tree_index) {
        const int tree_seed = static_cast<int>(forest.randint(kRandMax));
        NumpyStream bootstrap(static_cast<uint32_t>(tree_seed));
        MatrixXd sampled(n_samples, X.cols());
        VectorXd sampled_target(n_samples);
        for (int row = 0; row < n_samples; ++row) {
            const Eigen::Index source = static_cast<Eigen::Index>(bootstrap.randint(static_cast<uint32_t>(n_samples)));
            sampled.row(row) = X.row(source);
            sampled_target(row) = y(source);
        }
        tree::DecisionTreeClassifier tree("gini", max_depth_, 2, 1, 0.0, tree_seed, feature_limit);
        tree.fit(sampled, sampled_target);
        trees_.push_back(std::move(tree));
    }
    fitted_ = true;
    return *this;
}

VectorXi RandomForestClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("RandomForestClassifier not fitted");
    if (X.cols() != n_features_) {
        std::string msg = "X must have the same number of features as training data. Expected: " + 
                         std::to_string(n_features_) + ", got: " + std::to_string(X.cols());
        throw std::runtime_error(msg);
    }
    const MatrixXd probabilities = predict_proba(X);
    VectorXi predictions(X.rows());
    for (Eigen::Index row = 0; row < probabilities.rows(); ++row) {
        Eigen::Index best = 0;
        probabilities.row(row).maxCoeff(&best);
        predictions(row) = classes_[static_cast<size_t>(best)];
    }
    return predictions;
}

MatrixXd RandomForestClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("RandomForestClassifier not fitted");
    MatrixXd probabilities = MatrixXd::Zero(X.rows(), static_cast<Eigen::Index>(classes_.size()));
    for (const auto& tree : trees_) {
        const MatrixXd tree_probabilities = tree.predict_proba(X);
        const std::vector<int>& tree_classes = tree.classes();
        for (int column = 0; column < static_cast<int>(tree_classes.size()); ++column) {
            const auto found = std::find(classes_.begin(), classes_.end(), tree_classes[static_cast<size_t>(column)]);
            if (found == classes_.end()) {
                continue;
            }
            const Eigen::Index destination = static_cast<Eigen::Index>(std::distance(classes_.begin(), found));
            probabilities.col(destination) += tree_probabilities.col(column);
        }
    }
    probabilities /= static_cast<double>(trees_.size());
    return probabilities;
}

VectorXd RandomForestClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("RandomForestClassifier not fitted");
    VectorXi cls = predict_classes(X);
    return cls.cast<double>();
}

Params RandomForestClassifier::get_params() const {
    return {{"n_estimators", std::to_string(n_estimators_)}, {"max_depth", std::to_string(max_depth_)}, {"max_features", std::to_string(max_features_)}, {"random_state", std::to_string(random_state_)}};
}

Estimator& RandomForestClassifier::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    max_features_ = utils::get_param_int(params, "max_features", max_features_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

Estimator& RandomForestRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    n_features_ = static_cast<int>(X.cols());
    const int feature_limit = max_features_ > 0 ? max_features_ : n_features_;
    const uint32_t forest_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    NumpyStream forest(forest_seed);
    trees_.clear();
    trees_.reserve(static_cast<size_t>(n_estimators_));
    const int n_samples = static_cast<int>(X.rows());
    for (int tree_index = 0; tree_index < n_estimators_; ++tree_index) {
        const int tree_seed = static_cast<int>(forest.randint(kRandMax));
        NumpyStream bootstrap(static_cast<uint32_t>(tree_seed));
        VectorXd weights = VectorXd::Zero(n_samples);
        for (int row = 0; row < n_samples; ++row) {
            const Eigen::Index source = static_cast<Eigen::Index>(bootstrap.randint(static_cast<uint32_t>(n_samples)));
            weights(source) += 1.0;
        }
        tree::DecisionTreeRegressor tree("mse", max_depth_, 2, 1, 0.0, tree_seed, feature_limit);
        tree.fit(X, y, weights);
        trees_.push_back(std::move(tree));
    }
    fitted_ = true;
    return *this;
}

VectorXd RandomForestRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("RandomForestRegressor not fitted");
    if (X.cols() != n_features_) throw std::runtime_error("X must have the same number of features as training data");
    VectorXd y = VectorXd::Zero(X.rows());
    for (const auto& dt : trees_) y += dt.predict(X);
    y /= static_cast<double>(trees_.size());
    return y;
}

Params RandomForestRegressor::get_params() const {
    return {{"n_estimators", std::to_string(n_estimators_)}, {"max_depth", std::to_string(max_depth_)}, {"max_features", std::to_string(max_features_)}, {"random_state", std::to_string(random_state_)}};
}

Estimator& RandomForestRegressor::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    max_depth_ = utils::get_param_int(params, "max_depth", max_depth_);
    max_features_ = utils::get_param_int(params, "max_features", max_features_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// RandomForestClassifier save/load implementation
void RandomForestClassifier::save(const std::string& filepath) const {
    if (!fitted_) {
        throw std::runtime_error("RandomForestClassifier must be fitted before saving");
    }
    
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    
    // Save basic parameters
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&n_estimators_), sizeof(n_estimators_));
    ofs.write(reinterpret_cast<const char*>(&max_depth_), sizeof(max_depth_));
    ofs.write(reinterpret_cast<const char*>(&max_features_), sizeof(max_features_));
    ofs.write(reinterpret_cast<const char*>(&random_state_), sizeof(random_state_));
    ofs.write(reinterpret_cast<const char*>(&n_features_), sizeof(n_features_));
    
    // Save number of trees
    int trees_size = trees_.size();
    ofs.write(reinterpret_cast<const char*>(&trees_size), sizeof(trees_size));
    
    ofs.close();
    
    // Save each tree to temporary files
    for (int i = 0; i < trees_size; ++i) {
        std::string temp_file = filepath + ".tree_" + std::to_string(i);
        trees_[i].save(temp_file);
    }
}

void RandomForestClassifier::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    
    // Load basic parameters
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&n_estimators_), sizeof(n_estimators_));
    ifs.read(reinterpret_cast<char*>(&max_depth_), sizeof(max_depth_));
    ifs.read(reinterpret_cast<char*>(&max_features_), sizeof(max_features_));
    ifs.read(reinterpret_cast<char*>(&random_state_), sizeof(random_state_));
    ifs.read(reinterpret_cast<char*>(&n_features_), sizeof(n_features_));
    
    // Load number of trees
    int trees_size;
    ifs.read(reinterpret_cast<char*>(&trees_size), sizeof(trees_size));
    
    ifs.close();
    
    // Load each tree from temporary files
    trees_.clear();
    trees_.reserve(trees_size);
    for (int i = 0; i < trees_size; ++i) {
        std::string temp_file = filepath + ".tree_" + std::to_string(i);
        tree::DecisionTreeClassifier tree("gini", max_depth_);
        tree.load(temp_file);
        trees_.push_back(std::move(tree));
        // Clean up temporary file
        std::remove(temp_file.c_str());
    }
}

// RandomForestRegressor save/load implementation
void RandomForestRegressor::save(const std::string& filepath) const {
    if (!fitted_) {
        throw std::runtime_error("RandomForestRegressor must be fitted before saving");
    }
    
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    
    // Save basic parameters
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&n_estimators_), sizeof(n_estimators_));
    ofs.write(reinterpret_cast<const char*>(&max_depth_), sizeof(max_depth_));
    ofs.write(reinterpret_cast<const char*>(&max_features_), sizeof(max_features_));
    ofs.write(reinterpret_cast<const char*>(&random_state_), sizeof(random_state_));
    ofs.write(reinterpret_cast<const char*>(&n_features_), sizeof(n_features_));
    
    // Save number of trees
    int trees_size = trees_.size();
    ofs.write(reinterpret_cast<const char*>(&trees_size), sizeof(trees_size));
    
    ofs.close();
    
    // Save each tree to temporary files
    for (int i = 0; i < trees_size; ++i) {
        std::string temp_file = filepath + ".tree_" + std::to_string(i);
        trees_[i].save(temp_file);
    }
}

void RandomForestRegressor::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    
    // Load basic parameters
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&n_estimators_), sizeof(n_estimators_));
    ifs.read(reinterpret_cast<char*>(&max_depth_), sizeof(max_depth_));
    ifs.read(reinterpret_cast<char*>(&max_features_), sizeof(max_features_));
    ifs.read(reinterpret_cast<char*>(&random_state_), sizeof(random_state_));
    ifs.read(reinterpret_cast<char*>(&n_features_), sizeof(n_features_));
    
    // Load number of trees
    int trees_size;
    ifs.read(reinterpret_cast<char*>(&trees_size), sizeof(trees_size));
    
    ifs.close();
    
    // Load each tree from temporary files
    trees_.clear();
    trees_.reserve(trees_size);
    for (int i = 0; i < trees_size; ++i) {
        std::string temp_file = filepath + ".tree_" + std::to_string(i);
        tree::DecisionTreeRegressor tree("mse", max_depth_);
        tree.load(temp_file);
        trees_.push_back(std::move(tree));
        // Clean up temporary file
        std::remove(temp_file.c_str());
    }
}

} // namespace ensemble
} // namespace ingenuityml


