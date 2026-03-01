#include "ingenuityml/adaboost.hpp"
#include "ingenuityml/base.hpp"
#include "ingenuityml/tree.hpp"
#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <vector>
#include <random>
#include <set>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

constexpr uint32_t kRandMax = 2147483647u;
constexpr double kWeightEpsilon = 2.2204460492503131e-16;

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
        const uint32_t upper = next() >> 5;
        const uint32_t lower = next() >> 6;
        return (static_cast<double>(upper) * 67108864.0 + static_cast<double>(lower)) / 9007199254740992.0;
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

std::vector<int> weighted_choice(const ingenuityml::VectorXd& weights, int count, NumpyStream& stream) {
    std::vector<double> cdf(static_cast<size_t>(weights.size()));
    double running = 0.0;
    for (Eigen::Index row = 0; row < weights.size(); ++row) {
        running += weights(row);
        cdf[static_cast<size_t>(row)] = running;
    }
    const double total = cdf.back();
    for (double& value : cdf) {
        value /= total;
    }
    std::vector<int> chosen(static_cast<size_t>(count));
    for (int draw = 0; draw < count; ++draw) {
        const double uniform = stream.random();
        const auto found = std::upper_bound(cdf.begin(), cdf.end(), uniform);
        int index = static_cast<int>(std::distance(cdf.begin(), found));
        if (index >= static_cast<int>(cdf.size())) {
            index = static_cast<int>(cdf.size()) - 1;
        }
        chosen[static_cast<size_t>(draw)] = index;
    }
    return chosen;
}

ingenuityml::VectorXd binary_decision(const ingenuityml::MatrixXd& scores) {
    ingenuityml::VectorXd decision(scores.rows());
    for (Eigen::Index row = 0; row < scores.rows(); ++row) {
        decision(row) = -scores(row, 0) + scores(row, 1);
    }
    return decision;
}

}  // namespace

namespace ingenuityml {
namespace ensemble {

// AdaBoost Classifier Implementation
Estimator& AdaBoostClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& AdaBoostClassifier::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    
    n_features_ = X.cols();
    int n_samples = X.rows();
    
    // Find unique classes
    std::set<int> unique_classes_set;
    for (int i = 0; i < y.size(); ++i) {
        unique_classes_set.insert(static_cast<int>(y(i)));
    }
    classes_.assign(unique_classes_set.begin(), unique_classes_set.end());
    n_classes_ = classes_.size();
    
    if (n_classes_ < 2) {
        throw std::invalid_argument("AdaBoostClassifier requires at least 2 classes");
    }
    
    VectorXd sample_weights(n_samples);
    if (sample_weight.size() == 0) {
        sample_weights.setConstant(1.0 / static_cast<double>(n_samples));
    } else {
        double total = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            if (sample_weight(row) < 0.0) {
                throw std::invalid_argument("sample_weight must be non-negative");
            }
            total += sample_weight(row);
        }
        if (!(total > 0.0)) {
            throw std::invalid_argument("sample_weight must have a positive sum");
        }
        for (int row = 0; row < n_samples; ++row) {
            sample_weights(row) = sample_weight(row) / total;
        }
    }
    estimators_.clear();
    estimator_weights_.clear();
    estimators_.reserve(static_cast<size_t>(n_estimators_));
    estimator_weights_.reserve(static_cast<size_t>(n_estimators_));
    const uint32_t ensemble_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    NumpyStream rng(ensemble_seed);
    const double random_guess = 1.0 - 1.0 / static_cast<double>(n_classes_);
    for (int stage = 0; stage < n_estimators_; ++stage) {
        for (int row = 0; row < n_samples; ++row) {
            if (sample_weights(row) != 0.0 && sample_weights(row) < kWeightEpsilon) {
                sample_weights(row) = kWeightEpsilon;
            }
        }
        const int tree_seed = static_cast<int>(rng.randint(kRandMax));
        tree::DecisionTreeClassifier stump("gini", 1, 2, 1, 0.0, tree_seed);
        stump.fit(X, y, sample_weights);
        const VectorXi predictions = stump.predict_classes(X);
        double weighted_error = 0.0;
        double weight_total = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            weight_total += sample_weights(row);
            if (predictions(row) != static_cast<int>(y(row))) {
                weighted_error += sample_weights(row);
            }
        }
        weighted_error /= weight_total;
        if (weighted_error <= 0.0) {
            estimators_.push_back(std::move(stump));
            estimator_weights_.push_back(1.0);
            break;
        }
        if (weighted_error >= random_guess) {
            if (estimators_.empty()) {
                throw std::invalid_argument("AdaBoostClassifier base estimator is worse than random");
            }
            break;
        }
        const double alpha = learning_rate_ * (std::log((1.0 - weighted_error) / weighted_error) + std::log(static_cast<double>(n_classes_ - 1)));
        estimators_.push_back(std::move(stump));
        estimator_weights_.push_back(alpha);
        if (stage != n_estimators_ - 1) {
            for (int row = 0; row < n_samples; ++row) {
                if (sample_weights(row) > 0.0 && predictions(row) != static_cast<int>(y(row))) {
                    sample_weights(row) = std::exp(std::log(sample_weights(row)) + alpha);
                }
            }
        }
    }
    
    fitted_ = true;
    return static_cast<Estimator&>(*this);
}

MatrixXd AdaBoostClassifier::class_scores(const MatrixXd& X) const {
    MatrixXd scores = MatrixXd::Zero(X.rows(), n_classes_);
    double weight_sum = 0.0;
    const double miss_scale = -1.0 / static_cast<double>(n_classes_ - 1);
    for (size_t estimator = 0; estimator < estimators_.size(); ++estimator) {
        const double weight = estimator_weights_[estimator];
        weight_sum += weight;
        const VectorXi predictions = estimators_[estimator].predict_classes(X);
        for (Eigen::Index row = 0; row < predictions.size(); ++row) {
            for (int cls = 0; cls < n_classes_; ++cls) {
                scores(row, cls) += predictions(row) == classes_[static_cast<size_t>(cls)] ? weight : weight * miss_scale;
            }
        }
    }
    if (weight_sum != 0.0) {
        scores /= weight_sum;
    }
    return scores;
}

std::vector<VectorXi> AdaBoostClassifier::staged_predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("AdaBoostClassifier must be fitted before staged_predict");
    }
    std::vector<VectorXi> stages;
    MatrixXd scores = MatrixXd::Zero(X.rows(), n_classes_);
    double weight_sum = 0.0;
    const double miss_scale = -1.0 / static_cast<double>(n_classes_ - 1);
    for (size_t estimator = 0; estimator < estimators_.size(); ++estimator) {
        const double weight = estimator_weights_[estimator];
        weight_sum += weight;
        const VectorXi predictions = estimators_[estimator].predict_classes(X);
        for (Eigen::Index row = 0; row < predictions.size(); ++row) {
            for (int cls = 0; cls < n_classes_; ++cls) {
                scores(row, cls) += predictions(row) == classes_[static_cast<size_t>(cls)] ? weight : weight * miss_scale;
            }
        }
        MatrixXd normalized = scores / weight_sum;
        VectorXi stage(X.rows());
        if (n_classes_ == 2) {
            const VectorXd decision = binary_decision(normalized);
            for (Eigen::Index row = 0; row < stage.size(); ++row) {
                stage(row) = decision(row) > 0.0 ? classes_[1] : classes_[0];
            }
        } else {
            for (Eigen::Index row = 0; row < stage.size(); ++row) {
                Eigen::Index best = 0;
                normalized.row(row).maxCoeff(&best);
                stage(row) = classes_[static_cast<size_t>(best)];
            }
        }
        stages.push_back(std::move(stage));
    }
    return stages;
}

VectorXi AdaBoostClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("AdaBoostClassifier must be fitted before predict");
    }
    validation::check_X(X);
    
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    const MatrixXd scores = class_scores(X);
    VectorXi final_predictions(scores.rows());
    if (n_classes_ == 2) {
        const VectorXd decision = binary_decision(scores);
        for (Eigen::Index row = 0; row < scores.rows(); ++row) {
            final_predictions(row) = decision(row) > 0.0 ? classes_[1] : classes_[0];
        }
        return final_predictions;
    }
    for (Eigen::Index row = 0; row < scores.rows(); ++row) {
        Eigen::Index best = 0;
        scores.row(row).maxCoeff(&best);
        final_predictions(row) = classes_[static_cast<size_t>(best)];
    }
    return final_predictions;
}

MatrixXd AdaBoostClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("AdaBoostClassifier must be fitted before predict_proba");
    }
    
    MatrixXd scores = class_scores(X);
    if (n_classes_ == 2) {
        const VectorXd decision = binary_decision(scores);
        scores.resize(decision.size(), 2);
        for (Eigen::Index row = 0; row < decision.size(); ++row) {
            scores(row, 0) = -decision(row) / 2.0;
            scores(row, 1) = decision(row) / 2.0;
        }
    } else {
        scores /= static_cast<double>(n_classes_ - 1);
    }
    MatrixXd probabilities(scores.rows(), scores.cols());
    for (Eigen::Index row = 0; row < scores.rows(); ++row) {
        double maximum = scores.row(row).maxCoeff();
        double sum = 0.0;
        for (Eigen::Index column = 0; column < scores.cols(); ++column) {
            probabilities(row, column) = std::exp(scores(row, column) - maximum);
            sum += probabilities(row, column);
        }
        probabilities.row(row) /= sum;
    }
    return probabilities;
}

VectorXd AdaBoostClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("AdaBoostClassifier must be fitted before decision_function");
    }
    
    const MatrixXd scores = class_scores(X);
    if (n_classes_ == 2) {
        return binary_decision(scores);
    }
    VectorXd strongest(scores.rows());
    for (Eigen::Index row = 0; row < scores.rows(); ++row) {
        strongest(row) = scores.row(row).maxCoeff();
    }
    return strongest;
}

Params AdaBoostClassifier::get_params() const {
    return {
        {"n_estimators", std::to_string(n_estimators_)},
        {"learning_rate", std::to_string(learning_rate_)},
        {"random_state", std::to_string(random_state_)}
    };
}

Estimator& AdaBoostClassifier::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    learning_rate_ = utils::get_param_double(params, "learning_rate", learning_rate_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// AdaBoost Regressor Implementation (AdaBoost.R2 algorithm)
Estimator& AdaBoostRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& AdaBoostRegressor::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    n_features_ = static_cast<int>(X.cols());
    const int n_samples = static_cast<int>(X.rows());
    VectorXd sample_weights(n_samples);
    if (sample_weight.size() == 0) {
        sample_weights.setConstant(1.0 / static_cast<double>(n_samples));
    } else {
        double total = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            if (sample_weight(row) < 0.0) {
                throw std::invalid_argument("sample_weight must be non-negative");
            }
            total += sample_weight(row);
        }
        if (!(total > 0.0)) {
            throw std::invalid_argument("sample_weight must have a positive sum");
        }
        for (int row = 0; row < n_samples; ++row) {
            sample_weights(row) = sample_weight(row) / total;
        }
    }
    estimators_.clear();
    estimator_weights_.clear();
    estimators_.reserve(static_cast<size_t>(n_estimators_));
    estimator_weights_.reserve(static_cast<size_t>(n_estimators_));
    const uint32_t ensemble_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    NumpyStream rng(ensemble_seed);
    for (int stage = 0; stage < n_estimators_; ++stage) {
        for (int row = 0; row < n_samples; ++row) {
            if (sample_weights(row) != 0.0 && sample_weights(row) < kWeightEpsilon) {
                sample_weights(row) = kWeightEpsilon;
            }
        }
        const int tree_seed = static_cast<int>(rng.randint(kRandMax));
        const std::vector<int> bootstrap = weighted_choice(sample_weights, n_samples, rng);
        MatrixXd sampled(n_samples, X.cols());
        VectorXd sampled_target(n_samples);
        for (int row = 0; row < n_samples; ++row) {
            sampled.row(row) = X.row(bootstrap[static_cast<size_t>(row)]);
            sampled_target(row) = y(bootstrap[static_cast<size_t>(row)]);
        }
        tree::DecisionTreeRegressor tree("mse", 3, 2, 1, 0.0, tree_seed);
        tree.fit(sampled, sampled_target);
        const VectorXd prediction = tree.predict(X);
        std::vector<int> positive;
        double max_error = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            if (sample_weights(row) > 0.0) {
                positive.push_back(row);
                max_error = std::max(max_error, std::abs(prediction(row) - y(row)));
            }
        }
        VectorXd scaled_error = VectorXd::Zero(n_samples);
        double estimator_error = 0.0;
        for (int row : positive) {
            double scaled = max_error == 0.0 ? 0.0 : std::abs(prediction(row) - y(row)) / max_error;
            if (loss_ == "square") {
                scaled *= scaled;
            } else if (loss_ == "exponential") {
                scaled = 1.0 - std::exp(-scaled);
            }
            scaled_error(row) = scaled;
            estimator_error += sample_weights(row) * scaled;
        }
        if (estimator_error <= 0.0) {
            estimators_.push_back(std::move(tree));
            estimator_weights_.push_back(1.0);
            break;
        }
        if (estimator_error >= 0.5) {
            if (estimators_.empty()) {
                estimators_.push_back(std::move(tree));
            }
            break;
        }
        const double beta = estimator_error / (1.0 - estimator_error);
        const double alpha = learning_rate_ * std::log(1.0 / beta);
        estimators_.push_back(std::move(tree));
        estimator_weights_.push_back(alpha);
        if (stage != n_estimators_ - 1) {
            for (int row : positive) {
                sample_weights(row) *= std::pow(beta, (1.0 - scaled_error(row)) * learning_rate_);
            }
            double weight_sum = sample_weights.sum();
            if (!std::isfinite(weight_sum) || weight_sum <= 0.0) {
                break;
            }
            sample_weights /= weight_sum;
        }
    }
    fitted_ = true;
    return *this;
}

std::vector<VectorXd> AdaBoostRegressor::staged_predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("AdaBoostRegressor must be fitted before staged_predict");
    }
    const int n_trees = static_cast<int>(estimators_.size());
    MatrixXd all_predictions(X.rows(), n_trees);
    for (int tree = 0; tree < n_trees; ++tree) {
        all_predictions.col(tree) = estimators_[static_cast<size_t>(tree)].predict(X);
    }
    std::vector<VectorXd> stages;
    for (int used = 1; used <= n_trees; ++used) {
        VectorXd stage(X.rows());
        double weight_total = 0.0;
        for (int tree = 0; tree < used; ++tree) {
            weight_total += estimator_weights_[static_cast<size_t>(tree)];
        }
        for (int row = 0; row < X.rows(); ++row) {
            std::vector<int> order(static_cast<size_t>(used));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
                return all_predictions(row, left) < all_predictions(row, right);
            });
            double cumulative = 0.0;
            int chosen = order.front();
            for (int index : order) {
                cumulative += estimator_weights_[static_cast<size_t>(index)];
                if (cumulative >= 0.5 * weight_total) {
                    chosen = index;
                    break;
                }
            }
            stage(row) = all_predictions(row, chosen);
        }
        stages.push_back(std::move(stage));
    }
    return stages;
}

VectorXd AdaBoostRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("AdaBoostRegressor must be fitted before predict");
    }
    validation::check_X(X);
    
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    const int n_samples = static_cast<int>(X.rows());
    const int n_trees = static_cast<int>(estimators_.size());
    MatrixXd all_predictions(n_samples, n_trees);
    for (int tree = 0; tree < n_trees; ++tree) {
        all_predictions.col(tree) = estimators_[static_cast<size_t>(tree)].predict(X);
    }
    VectorXd predictions(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        std::vector<int> order(static_cast<size_t>(n_trees));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
            return all_predictions(row, left) < all_predictions(row, right);
        });
        double weight_total = 0.0;
        for (double weight : estimator_weights_) {
            weight_total += weight;
        }
        double cumulative = 0.0;
        int chosen = order.front();
        for (int index : order) {
            if (index < static_cast<int>(estimator_weights_.size())) {
                cumulative += estimator_weights_[static_cast<size_t>(index)];
            }
            if (cumulative >= 0.5 * weight_total) {
                chosen = index;
                break;
            }
        }
        predictions(row) = all_predictions(row, chosen);
    }
    return predictions;
}

Params AdaBoostRegressor::get_params() const {
    return {
        {"n_estimators", std::to_string(n_estimators_)},
        {"learning_rate", std::to_string(learning_rate_)},
        {"loss", loss_},
        {"random_state", std::to_string(random_state_)}
    };
}

Estimator& AdaBoostRegressor::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    learning_rate_ = utils::get_param_double(params, "learning_rate", learning_rate_);
    loss_ = utils::get_param_string(params, "loss", loss_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace ensemble
} // namespace ingenuityml

