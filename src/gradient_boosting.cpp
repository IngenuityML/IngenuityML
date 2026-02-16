#include "ingenuityml/gradient_boosting.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include "ingenuityml/base.hpp"
#include "ingenuityml/tree.hpp"
#include <Eigen/Dense>
#include <vector>
#include <random>
#include <set>
#include <algorithm>

namespace {

constexpr uint32_t kRandMax = 2147483647u;
constexpr double kProbabilityEpsilon = 2.2204460492503131e-16;

double clip_probability(double value) {
    return std::min(1.0 - kProbabilityEpsilon, std::max(kProbabilityEpsilon, value));
}

double binomial_gradient(double y_true, double raw) {
    if (raw > -37.0) {
        const double exp_tmp = std::exp(-raw);
        return ((1.0 - y_true) - y_true * exp_tmp) / (1.0 + exp_tmp);
    }
    return std::exp(raw) - y_true;
}

double expit(double raw) {
    if (raw >= 0.0) {
        const double z = std::exp(-raw);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(raw);
    return z / (1.0 + z);
}

double newton_leaf(const std::vector<int>& indices, const ingenuityml::VectorXd& negative_gradient,
                   const ingenuityml::VectorXd& probability, double scale) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (int index : indices) {
        numerator += negative_gradient(index);
        const double hessian = probability(index) * (1.0 - probability(index));
        denominator += hessian;
    }
    if (std::abs(denominator) < 1e-150) {
        return 0.0;
    }
    return scale * numerator / denominator;
}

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

}  // namespace

namespace ingenuityml {
namespace ensemble {

// Gradient Boosting Classifier Implementation
Estimator& GradientBoostingClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    n_features_ = static_cast<int>(X.cols());
    const int n_samples = static_cast<int>(X.rows());
    std::set<int> unique_classes;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        unique_classes.insert(static_cast<int>(y(row)));
    }
    classes_.assign(unique_classes.begin(), unique_classes.end());
    const int n_classes = static_cast<int>(classes_.size());
    if (n_classes < 2) {
        throw std::invalid_argument("GradientBoostingClassifier requires at least 2 classes");
    }
    const uint32_t ensemble_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    NumpyStream rng(ensemble_seed);
    estimators_.clear();
    if (n_classes == 2) {
        VectorXd encoded(n_samples);
        int positive = 0;
        for (int row = 0; row < n_samples; ++row) {
            encoded(row) = static_cast<int>(y(row)) == classes_[1] ? 1.0 : 0.0;
            positive += static_cast<int>(encoded(row));
        }
        const double prior = clip_probability(static_cast<double>(positive) / static_cast<double>(n_samples));
        init_prediction_ = VectorXd::Constant(1, std::log(prior / (1.0 - prior)));
        VectorXd raw = VectorXd::Constant(n_samples, init_prediction_(0));
        estimators_.reserve(static_cast<size_t>(n_estimators_));
        for (int stage = 0; stage < n_estimators_; ++stage) {
            VectorXd negative(n_samples);
            VectorXd probability(n_samples);
            for (int row = 0; row < n_samples; ++row) {
                const double gradient = binomial_gradient(encoded(row), raw(row));
                negative(row) = -gradient;
                probability(row) = encoded(row) - negative(row);
            }
            tree::DecisionTreeRegressor tree("mse", max_depth_, min_samples_split_, min_samples_leaf_, min_impurity_decrease_);
            tree.set_splitter_seed(static_cast<int>(rng.randint(kRandMax)));
            tree.fit(X, negative);
            tree.replace_terminal_values(X, [&](const std::vector<int>& indices) {
                return newton_leaf(indices, negative, probability, 1.0);
            });
            raw += learning_rate_ * tree.predict(X);
            estimators_.push_back(std::move(tree));
        }
    } else {
        std::vector<int> counts(static_cast<size_t>(n_classes), 0);
        std::vector<int> coded(static_cast<size_t>(n_samples));
        for (int row = 0; row < n_samples; ++row) {
            const int code = static_cast<int>(std::find(classes_.begin(), classes_.end(), static_cast<int>(y(row))) - classes_.begin());
            coded[static_cast<size_t>(row)] = code;
            ++counts[static_cast<size_t>(code)];
        }
        init_prediction_ = VectorXd::Zero(n_classes);
        double mean_log = 0.0;
        for (int cls = 0; cls < n_classes; ++cls) {
            const double prior = clip_probability(static_cast<double>(counts[static_cast<size_t>(cls)]) / static_cast<double>(n_samples));
            init_prediction_(cls) = std::log(prior);
            mean_log += init_prediction_(cls);
        }
        mean_log /= static_cast<double>(n_classes);
        init_prediction_.array() -= mean_log;
        MatrixXd raw(n_samples, n_classes);
        for (int row = 0; row < n_samples; ++row) {
            raw.row(row) = init_prediction_.transpose();
        }
        const double scale = static_cast<double>(n_classes - 1) / static_cast<double>(n_classes);
        estimators_.reserve(static_cast<size_t>(n_estimators_ * n_classes));
        for (int stage = 0; stage < n_estimators_; ++stage) {
            MatrixXd probability(n_samples, n_classes);
            for (int row = 0; row < n_samples; ++row) {
                double maximum = raw(row, 0);
                for (int cls = 1; cls < n_classes; ++cls) {
                    maximum = std::max(maximum, raw(row, cls));
                }
                double sum = 0.0;
                for (int cls = 0; cls < n_classes; ++cls) {
                    probability(row, cls) = std::exp(raw(row, cls) - maximum);
                    sum += probability(row, cls);
                }
                probability.row(row) /= sum;
            }
            for (int cls = 0; cls < n_classes; ++cls) {
                VectorXd negative(n_samples);
                VectorXd class_probability(n_samples);
                for (int row = 0; row < n_samples; ++row) {
                    const double indicator = coded[static_cast<size_t>(row)] == cls ? 1.0 : 0.0;
                    class_probability(row) = probability(row, cls);
                    negative(row) = indicator - class_probability(row);
                }
                tree::DecisionTreeRegressor tree("mse", max_depth_, min_samples_split_, min_samples_leaf_, min_impurity_decrease_);
                tree.set_splitter_seed(static_cast<int>(rng.randint(kRandMax)));
                tree.fit(X, negative);
                tree.replace_terminal_values(X, [&](const std::vector<int>& indices) {
                    return newton_leaf(indices, negative, class_probability, scale);
                });
                raw.col(cls) += learning_rate_ * tree.predict(X);
                estimators_.push_back(std::move(tree));
            }
        }
    }
    fitted_ = true;
    return static_cast<Estimator&>(*this);
}

MatrixXd GradientBoostingClassifier::raw_decision(const MatrixXd& X) const {
    const int n_samples = static_cast<int>(X.rows());
    const int n_classes = static_cast<int>(classes_.size());
    if (n_classes == 2) {
        VectorXd raw = VectorXd::Constant(n_samples, init_prediction_(0));
        for (const auto& tree : estimators_) {
            raw += learning_rate_ * tree.predict(X);
        }
        MatrixXd scores(n_samples, 1);
        scores.col(0) = raw;
        return scores;
    }
    MatrixXd raw(n_samples, n_classes);
    for (int row = 0; row < n_samples; ++row) {
        raw.row(row) = init_prediction_.transpose();
    }
    int estimator_index = 0;
    for (int stage = 0; stage < n_estimators_; ++stage) {
        for (int cls = 0; cls < n_classes; ++cls) {
            raw.col(cls) += learning_rate_ * estimators_[static_cast<size_t>(estimator_index)].predict(X);
            ++estimator_index;
        }
    }
    return raw;
}

VectorXi GradientBoostingClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("GradientBoostingClassifier must be fitted before predict");
    validation::check_X(X);
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const MatrixXd raw = raw_decision(X);
    VectorXi predictions(raw.rows());
    if (classes_.size() == 2) {
        for (Eigen::Index row = 0; row < raw.rows(); ++row) {
            predictions(row) = raw(row, 0) >= 0.0 ? classes_[1] : classes_[0];
        }
        return predictions;
    }
    for (Eigen::Index row = 0; row < raw.rows(); ++row) {
        Eigen::Index best = 0;
        raw.row(row).maxCoeff(&best);
        predictions(row) = classes_[static_cast<size_t>(best)];
    }
    return predictions;
}

MatrixXd GradientBoostingClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("GradientBoostingClassifier must be fitted before predict_proba");
    validation::check_X(X);
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const MatrixXd raw = raw_decision(X);
    if (classes_.size() == 2) {
        MatrixXd probabilities(raw.rows(), 2);
        for (Eigen::Index row = 0; row < raw.rows(); ++row) {
            const double positive = expit(raw(row, 0));
            probabilities(row, 1) = positive;
            probabilities(row, 0) = 1.0 - positive;
        }
        return probabilities;
    }
    MatrixXd probabilities(raw.rows(), raw.cols());
    for (Eigen::Index row = 0; row < raw.rows(); ++row) {
        double maximum = raw(row, 0);
        for (Eigen::Index column = 1; column < raw.cols(); ++column) {
            maximum = std::max(maximum, raw(row, column));
        }
        double sum = 0.0;
        for (Eigen::Index column = 0; column < raw.cols(); ++column) {
            probabilities(row, column) = std::exp(raw(row, column) - maximum);
            sum += probabilities(row, column);
        }
        probabilities.row(row) /= sum;
    }
    return probabilities;
}

VectorXd GradientBoostingClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("GradientBoostingClassifier must be fitted before decision_function");
    validation::check_X(X);
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    const MatrixXd raw = raw_decision(X);
    if (classes_.size() == 2) {
        return raw.col(0);
    }
    VectorXd strongest(raw.rows());
    for (Eigen::Index row = 0; row < raw.rows(); ++row) {
        strongest(row) = raw.row(row).maxCoeff();
    }
    return strongest;
}

Params GradientBoostingClassifier::get_params() const {
    return {{"n_estimators", std::to_string(n_estimators_)},
            {"learning_rate", std::to_string(learning_rate_)},
            {"max_depth", std::to_string(max_depth_)},
            {"min_samples_split", std::to_string(min_samples_split_)},
            {"min_samples_leaf", std::to_string(min_samples_leaf_)},
            {"min_impurity_decrease", std::to_string(min_impurity_decrease_)},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& GradientBoostingClassifier::set_params(const Params& params) {
    if (params.find("n_estimators") != params.end()) {
        n_estimators_ = std::stoi(params.at("n_estimators"));
    }
    if (params.find("learning_rate") != params.end()) {
        learning_rate_ = std::stod(params.at("learning_rate"));
    }
    if (params.find("max_depth") != params.end()) {
        max_depth_ = std::stoi(params.at("max_depth"));
    }
    if (params.find("min_samples_split") != params.end()) {
        min_samples_split_ = std::stoi(params.at("min_samples_split"));
    }
    if (params.find("min_samples_leaf") != params.end()) {
        min_samples_leaf_ = std::stoi(params.at("min_samples_leaf"));
    }
    if (params.find("min_impurity_decrease") != params.end()) {
        min_impurity_decrease_ = std::stod(params.at("min_impurity_decrease"));
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
    return static_cast<Estimator&>(*this);
}

// Gradient Boosting Regressor Implementation
Estimator& GradientBoostingRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    
    n_features_ = X.cols();
    int n_samples = X.rows();
    
    double total = 0.0;
    for (int row = 0; row < n_samples; ++row) {
        total += y(row);
    }
    init_prediction_ = total / static_cast<double>(n_samples);
    
    estimators_.clear();
    estimators_.reserve(n_estimators_);
    
    // Initialize predictions
    VectorXd predictions = VectorXd::Constant(n_samples, init_prediction_);
    const uint32_t ensemble_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    NumpyStream rng(ensemble_seed);
    
    for (int t = 0; t < n_estimators_; ++t) {
        // Negative gradient of half squared error is the residual.
        VectorXd gradients = y - predictions;
        
        tree::DecisionTreeRegressor tree("mse", max_depth_, min_samples_split_, 
                                       min_samples_leaf_, min_impurity_decrease_);
        tree.set_splitter_seed(static_cast<int>(rng.randint(kRandMax)));
        tree.fit(X, gradients);
        
        // Update predictions
        VectorXd tree_pred = tree.predict(X);
        predictions += learning_rate_ * tree_pred;
        
        estimators_.push_back(std::move(tree));
    }
    
    fitted_ = true;
    return static_cast<Estimator&>(*this);
}

VectorXd GradientBoostingRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("GradientBoostingRegressor must be fitted before predict");
    validation::check_X(X);
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    int n_samples = X.rows();
    
    // Initialize predictions
    VectorXd predictions = VectorXd::Constant(n_samples, init_prediction_);
    
    // Apply all estimators
    for (const auto& estimator : estimators_) {
        VectorXd tree_pred = estimator.predict(X);
        predictions += learning_rate_ * tree_pred;
    }
    
    return predictions;
}

Params GradientBoostingRegressor::get_params() const {
    return {{"n_estimators", std::to_string(n_estimators_)},
            {"learning_rate", std::to_string(learning_rate_)},
            {"max_depth", std::to_string(max_depth_)},
            {"min_samples_split", std::to_string(min_samples_split_)},
            {"min_samples_leaf", std::to_string(min_samples_leaf_)},
            {"min_impurity_decrease", std::to_string(min_impurity_decrease_)},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& GradientBoostingRegressor::set_params(const Params& params) {
    if (params.find("n_estimators") != params.end()) {
        n_estimators_ = std::stoi(params.at("n_estimators"));
    }
    if (params.find("learning_rate") != params.end()) {
        learning_rate_ = std::stod(params.at("learning_rate"));
    }
    if (params.find("max_depth") != params.end()) {
        max_depth_ = std::stoi(params.at("max_depth"));
    }
    if (params.find("min_samples_split") != params.end()) {
        min_samples_split_ = std::stoi(params.at("min_samples_split"));
    }
    if (params.find("min_samples_leaf") != params.end()) {
        min_samples_leaf_ = std::stoi(params.at("min_samples_leaf"));
    }
    if (params.find("min_impurity_decrease") != params.end()) {
        min_impurity_decrease_ = std::stod(params.at("min_impurity_decrease"));
    }
    if (params.find("random_state") != params.end()) {
        random_state_ = std::stoi(params.at("random_state"));
    }
    return static_cast<Estimator&>(*this);
}

// GradientBoostingClassifier save/load implementation
void GradientBoostingClassifier::save(const std::string& filepath) const {
    if (!fitted_) {
        throw std::runtime_error("GradientBoostingClassifier must be fitted before saving");
    }
    
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    
    // Save basic parameters
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&n_estimators_), sizeof(n_estimators_));
    ofs.write(reinterpret_cast<const char*>(&learning_rate_), sizeof(learning_rate_));
    ofs.write(reinterpret_cast<const char*>(&max_depth_), sizeof(max_depth_));
    ofs.write(reinterpret_cast<const char*>(&min_samples_split_), sizeof(min_samples_split_));
    ofs.write(reinterpret_cast<const char*>(&min_samples_leaf_), sizeof(min_samples_leaf_));
    ofs.write(reinterpret_cast<const char*>(&min_impurity_decrease_), sizeof(min_impurity_decrease_));
    ofs.write(reinterpret_cast<const char*>(&random_state_), sizeof(random_state_));
    ofs.write(reinterpret_cast<const char*>(&n_features_), sizeof(n_features_));
    
    // Save classes
    int classes_size = classes_.size();
    ofs.write(reinterpret_cast<const char*>(&classes_size), sizeof(classes_size));
    if (classes_size > 0) {
        ofs.write(reinterpret_cast<const char*>(classes_.data()), classes_size * sizeof(int));
    }
    
    // Save initial predictions
    int init_pred_size = init_prediction_.size();
    ofs.write(reinterpret_cast<const char*>(&init_pred_size), sizeof(init_pred_size));
    if (init_pred_size > 0) {
        ofs.write(reinterpret_cast<const char*>(init_prediction_.data()), init_pred_size * sizeof(double));
    }
    
    // Save number of estimators
    int estimators_size = estimators_.size();
    ofs.write(reinterpret_cast<const char*>(&estimators_size), sizeof(estimators_size));
    
    ofs.close();
    
    // Save each estimator to temporary files
    for (int i = 0; i < estimators_size; ++i) {
        std::string temp_file = filepath + ".estimator_" + std::to_string(i);
        estimators_[i].save(temp_file);
    }
}

void GradientBoostingClassifier::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    
    // Load basic parameters
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&n_estimators_), sizeof(n_estimators_));
    ifs.read(reinterpret_cast<char*>(&learning_rate_), sizeof(learning_rate_));
    ifs.read(reinterpret_cast<char*>(&max_depth_), sizeof(max_depth_));
    ifs.read(reinterpret_cast<char*>(&min_samples_split_), sizeof(min_samples_split_));
    ifs.read(reinterpret_cast<char*>(&min_samples_leaf_), sizeof(min_samples_leaf_));
    ifs.read(reinterpret_cast<char*>(&min_impurity_decrease_), sizeof(min_impurity_decrease_));
    ifs.read(reinterpret_cast<char*>(&random_state_), sizeof(random_state_));
    ifs.read(reinterpret_cast<char*>(&n_features_), sizeof(n_features_));
    
    // Load classes
    int classes_size;
    ifs.read(reinterpret_cast<char*>(&classes_size), sizeof(classes_size));
    classes_.resize(classes_size);
    if (classes_size > 0) {
        ifs.read(reinterpret_cast<char*>(classes_.data()), classes_size * sizeof(int));
    }
    
    // Load initial predictions
    int init_pred_size;
    ifs.read(reinterpret_cast<char*>(&init_pred_size), sizeof(init_pred_size));
    init_prediction_.resize(init_pred_size);
    if (init_pred_size > 0) {
        ifs.read(reinterpret_cast<char*>(init_prediction_.data()), init_pred_size * sizeof(double));
    }
    
    // Load number of estimators
    int estimators_size;
    ifs.read(reinterpret_cast<char*>(&estimators_size), sizeof(estimators_size));
    
    ifs.close();
    
    // Load each estimator from temporary files
    estimators_.clear();
    estimators_.reserve(estimators_size);
    for (int i = 0; i < estimators_size; ++i) {
        std::string temp_file = filepath + ".estimator_" + std::to_string(i);
        tree::DecisionTreeRegressor estimator("mse", max_depth_, min_samples_split_, min_samples_leaf_, min_impurity_decrease_);
        estimator.load(temp_file);
        estimators_.push_back(std::move(estimator));
        // Clean up temporary file
        std::remove(temp_file.c_str());
    }
}

// GradientBoostingRegressor save/load implementation
void GradientBoostingRegressor::save(const std::string& filepath) const {
    if (!fitted_) {
        throw std::runtime_error("GradientBoostingRegressor must be fitted before saving");
    }
    
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    
    // Save basic parameters
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&n_estimators_), sizeof(n_estimators_));
    ofs.write(reinterpret_cast<const char*>(&learning_rate_), sizeof(learning_rate_));
    ofs.write(reinterpret_cast<const char*>(&max_depth_), sizeof(max_depth_));
    ofs.write(reinterpret_cast<const char*>(&min_samples_split_), sizeof(min_samples_split_));
    ofs.write(reinterpret_cast<const char*>(&min_samples_leaf_), sizeof(min_samples_leaf_));
    ofs.write(reinterpret_cast<const char*>(&min_impurity_decrease_), sizeof(min_impurity_decrease_));
    ofs.write(reinterpret_cast<const char*>(&random_state_), sizeof(random_state_));
    ofs.write(reinterpret_cast<const char*>(&n_features_), sizeof(n_features_));
    
    // Save initial prediction
    ofs.write(reinterpret_cast<const char*>(&init_prediction_), sizeof(init_prediction_));
    
    // Save number of estimators
    int estimators_size = estimators_.size();
    ofs.write(reinterpret_cast<const char*>(&estimators_size), sizeof(estimators_size));
    
    ofs.close();
    
    // Save each estimator to temporary files
    for (int i = 0; i < estimators_size; ++i) {
        std::string temp_file = filepath + ".estimator_" + std::to_string(i);
        estimators_[i].save(temp_file);
    }
}

void GradientBoostingRegressor::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    
    // Load basic parameters
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&n_estimators_), sizeof(n_estimators_));
    ifs.read(reinterpret_cast<char*>(&learning_rate_), sizeof(learning_rate_));
    ifs.read(reinterpret_cast<char*>(&max_depth_), sizeof(max_depth_));
    ifs.read(reinterpret_cast<char*>(&min_samples_split_), sizeof(min_samples_split_));
    ifs.read(reinterpret_cast<char*>(&min_samples_leaf_), sizeof(min_samples_leaf_));
    ifs.read(reinterpret_cast<char*>(&min_impurity_decrease_), sizeof(min_impurity_decrease_));
    ifs.read(reinterpret_cast<char*>(&random_state_), sizeof(random_state_));
    ifs.read(reinterpret_cast<char*>(&n_features_), sizeof(n_features_));
    
    // Load initial prediction
    ifs.read(reinterpret_cast<char*>(&init_prediction_), sizeof(init_prediction_));
    
    // Load number of estimators
    int estimators_size;
    ifs.read(reinterpret_cast<char*>(&estimators_size), sizeof(estimators_size));
    
    ifs.close();
    
    // Load each estimator from temporary files
    estimators_.clear();
    estimators_.reserve(estimators_size);
    for (int i = 0; i < estimators_size; ++i) {
        std::string temp_file = filepath + ".estimator_" + std::to_string(i);
        tree::DecisionTreeRegressor estimator("mse", max_depth_, min_samples_split_, min_samples_leaf_, min_impurity_decrease_);
        estimator.load(temp_file);
        estimators_.push_back(std::move(estimator));
        // Clean up temporary file
        std::remove(temp_file.c_str());
    }
}

} // namespace ensemble
} // namespace ingenuityml
