#include "ingenuityml/ensemble_wrappers.hpp"
#include "ingenuityml/base.hpp"
#include "ingenuityml/dummy.hpp"
#include "ingenuityml/linear_model.hpp"
#include "ingenuityml/naive_bayes.hpp"
#include <cmath>
#include "ingenuityml/extratree.hpp"
#include "ingenuityml/model_selection.hpp"
#include <random>
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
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

std::vector<int> sample_without_replacement(int n_population, int n_samples, NumpyStream& rng) {
    if (n_samples == n_population) {
        std::vector<int> identity(static_cast<size_t>(n_population));
        std::iota(identity.begin(), identity.end(), 0);
        return identity;
    }
    const double ratio = static_cast<double>(n_samples) / static_cast<double>(n_population);
    if (ratio > 0.01 && ratio < 0.99) {
        std::vector<int> values(static_cast<size_t>(n_population));
        std::iota(values.begin(), values.end(), 0);
        for (int index = n_population - 1; index > 0; --index) {
            const int other = static_cast<int>(rng.randint(static_cast<uint32_t>(index + 1)));
            std::swap(values[static_cast<size_t>(index)], values[static_cast<size_t>(other)]);
        }
        values.resize(static_cast<size_t>(n_samples));
        return values;
    }
    if (ratio < 0.2) {
        std::vector<int> out(static_cast<size_t>(n_samples));
        std::unordered_set<int> selected;
        for (int index = 0; index < n_samples; ++index) {
            int draw = static_cast<int>(rng.randint(static_cast<uint32_t>(n_population)));
            while (selected.count(draw) != 0) {
                draw = static_cast<int>(rng.randint(static_cast<uint32_t>(n_population)));
            }
            selected.insert(draw);
            out[static_cast<size_t>(index)] = draw;
        }
        return out;
    }
    std::vector<int> out(static_cast<size_t>(n_samples));
    std::iota(out.begin(), out.end(), 0);
    for (int index = n_samples; index < n_population; ++index) {
        const int draw = static_cast<int>(rng.randint(static_cast<uint32_t>(index + 1)));
        if (draw < n_samples) {
            out[static_cast<size_t>(draw)] = index;
        }
    }
    return out;
}

std::vector<int> draw_indices(NumpyStream& rng, bool bootstrap, int n_population, int n_draws) {
    if (bootstrap) {
        std::vector<int> indices(static_cast<size_t>(n_draws));
        for (int index = 0; index < n_draws; ++index) {
            indices[static_cast<size_t>(index)] = static_cast<int>(rng.randint(static_cast<uint32_t>(n_population)));
        }
        return indices;
    }
    return sample_without_replacement(n_population, n_draws, rng);
}

ingenuityml::MatrixXd take_rows(const ingenuityml::MatrixXd& source, const std::vector<int>& rows) {
    ingenuityml::MatrixXd out(static_cast<Eigen::Index>(rows.size()), source.cols());
    for (size_t index = 0; index < rows.size(); ++index) {
        out.row(static_cast<Eigen::Index>(index)) = source.row(rows[index]);
    }
    return out;
}

ingenuityml::VectorXd take_targets(const ingenuityml::VectorXd& source, const std::vector<int>& rows) {
    ingenuityml::VectorXd out(static_cast<Eigen::Index>(rows.size()));
    for (size_t index = 0; index < rows.size(); ++index) {
        out(static_cast<Eigen::Index>(index)) = source(rows[index]);
    }
    return out;
}

ingenuityml::MatrixXd take_columns(const ingenuityml::MatrixXd& X, const std::vector<int>& columns) {
    ingenuityml::MatrixXd sliced(X.rows(), static_cast<Eigen::Index>(columns.size()));
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        for (size_t column = 0; column < columns.size(); ++column) {
            sliced(row, static_cast<Eigen::Index>(column)) = X(row, columns[column]);
        }
    }
    return sliced;
}

void assign_estimator_seed(ingenuityml::Estimator& estimator, int seed) {
    ingenuityml::Params params = estimator.get_params();
    if (params.find("random_state") == params.end()) {
        return;
    }
    NumpyStream stream(static_cast<uint32_t>(seed));
    params["random_state"] = std::to_string(static_cast<int>(stream.randint(kRandMax)));
    estimator.set_params(params);
}

}  // namespace

namespace ingenuityml {
namespace ensemble {

// BaggingClassifier implementation

BaggingClassifier::BaggingClassifier(
    ClassifierFactory base_estimator,
    int n_estimators,
    int max_samples,
    int max_features,
    int random_state,
    bool bootstrap
) : base_estimator_(std::move(base_estimator)), n_estimators_(n_estimators),
    max_samples_(max_samples), max_features_(max_features),
    random_state_(random_state), bootstrap_(bootstrap), fitted_(false) {
    if (!base_estimator_) {
        throw std::invalid_argument("Base estimator must not be null");
    }
}

Estimator& BaggingClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    
    int n_samples = X.rows();
    int n_features = X.cols();
    
    // Find unique classes
    std::set<int> unique_classes_set;
    for (int i = 0; i < y.size(); ++i) {
        unique_classes_set.insert(static_cast<int>(y(i)));
    }
    classes_.resize(unique_classes_set.size());
    int idx = 0;
    for (int cls : unique_classes_set) {
        classes_(idx++) = cls;
    }
    
    estimators_.clear();
    estimator_features_.clear();
    estimators_.reserve(n_estimators_);
    const int sample_draws = max_samples_ <= 0 ? n_samples : max_samples_;
    const int feature_draws = max_features_ <= 0 ? n_features : max_features_;
    NumpyStream forest(random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}());
    for (int estimator_index = 0; estimator_index < n_estimators_; ++estimator_index) {
        const int seed = static_cast<int>(forest.randint(kRandMax));
        auto estimator = base_estimator_();
        Estimator* fitted = dynamic_cast<Estimator*>(estimator.get());
        if (fitted == nullptr) {
            throw std::runtime_error("Base estimator must inherit from both Estimator and Classifier");
        }
        assign_estimator_seed(*fitted, seed);
        NumpyStream index_rng(static_cast<uint32_t>(seed));
        std::vector<int> feature_indices = draw_indices(index_rng, false, n_features, feature_draws);
        std::vector<int> sample_indices = draw_indices(index_rng, bootstrap_, n_samples, sample_draws);
        if (auto* tree = dynamic_cast<tree::ExtraTreeClassifier*>(estimator.get())) {
            VectorXd weights = VectorXd::Zero(n_samples);
            for (int sample : sample_indices) {
                weights(sample) += 1.0;
            }
            const MatrixXd features = take_columns(X, feature_indices);
            tree->fit(features, y, weights);
        } else {
            MatrixXd X_bootstrap(static_cast<Eigen::Index>(sample_indices.size()), static_cast<Eigen::Index>(feature_indices.size()));
            VectorXd y_bootstrap(static_cast<Eigen::Index>(sample_indices.size()));
            for (size_t row = 0; row < sample_indices.size(); ++row) {
                for (size_t column = 0; column < feature_indices.size(); ++column) {
                    X_bootstrap(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        X(sample_indices[row], feature_indices[column]);
                }
                y_bootstrap(static_cast<Eigen::Index>(row)) = y(sample_indices[row]);
            }
            fitted->fit(X_bootstrap, y_bootstrap);
        }
        estimators_.push_back(std::move(estimator));
        estimator_features_.push_back(std::move(feature_indices));
    }
    
    fitted_ = true;
    return *this;
}

VectorXi BaggingClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("BaggingClassifier must be fitted before predict");
    }
    
    const MatrixXd proba = predict_proba(X);
    VectorXi predictions(X.rows());
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
        Eigen::Index best = 0;
        proba.row(row).maxCoeff(&best);
        predictions(row) = classes_(best);
    }
    return predictions;
}

MatrixXd BaggingClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("BaggingClassifier must be fitted before predict_proba");
    }
    
    MatrixXd proba = MatrixXd::Zero(X.rows(), classes_.size());
    for (size_t index = 0; index < estimators_.size(); ++index) {
        proba += estimators_[index]->predict_proba(take_columns(X, estimator_features_[index]));
    }
    
    proba /= estimators_.size();
    return proba;
}

VectorXd BaggingClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("BaggingClassifier must be fitted before decision_function");
    }
    
    VectorXd decision = VectorXd::Zero(X.rows());
    
    for (const auto& estimator : estimators_) {
        decision += estimator->decision_function(X);
    }
    
    decision /= estimators_.size();
    return decision;
}

Params BaggingClassifier::get_params() const {
    Params params;
    params["n_estimators"] = std::to_string(n_estimators_);
    params["max_samples"] = std::to_string(max_samples_);
    params["max_features"] = std::to_string(max_features_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& BaggingClassifier::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    max_samples_ = utils::get_param_int(params, "max_samples", max_samples_);
    max_features_ = utils::get_param_int(params, "max_features", max_features_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// BaggingRegressor implementation

BaggingRegressor::BaggingRegressor(
    RegressorFactory base_estimator,
    int n_estimators,
    int max_samples,
    int max_features,
    int random_state,
    bool bootstrap
) : base_estimator_(std::move(base_estimator)), n_estimators_(n_estimators),
    max_samples_(max_samples), max_features_(max_features),
    random_state_(random_state), bootstrap_(bootstrap), fitted_(false) {
    if (!base_estimator_) {
        throw std::invalid_argument("Base estimator must not be null");
    }
}

Estimator& BaggingRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    
    int n_samples = X.rows();
    int n_features = X.cols();
    
    estimators_.clear();
    estimator_features_.clear();
    estimators_.reserve(n_estimators_);
    const int sample_draws = max_samples_ <= 0 ? n_samples : max_samples_;
    const int feature_draws = max_features_ <= 0 ? n_features : max_features_;
    NumpyStream forest(random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}());
    for (int estimator_index = 0; estimator_index < n_estimators_; ++estimator_index) {
        const int seed = static_cast<int>(forest.randint(kRandMax));
        auto estimator = base_estimator_();
        Estimator* fitted = dynamic_cast<Estimator*>(estimator.get());
        if (fitted == nullptr) {
            throw std::runtime_error("Base estimator must inherit from both Estimator and Regressor");
        }
        assign_estimator_seed(*fitted, seed);
        NumpyStream index_rng(static_cast<uint32_t>(seed));
        std::vector<int> feature_indices = draw_indices(index_rng, false, n_features, feature_draws);
        std::vector<int> sample_indices = draw_indices(index_rng, bootstrap_, n_samples, sample_draws);
        if (auto* tree = dynamic_cast<tree::ExtraTreeRegressor*>(estimator.get())) {
            VectorXd weights = VectorXd::Zero(n_samples);
            for (int sample : sample_indices) {
                weights(sample) += 1.0;
            }
            tree->fit(take_columns(X, feature_indices), y, weights);
        } else {
            MatrixXd X_bootstrap(static_cast<Eigen::Index>(sample_indices.size()), static_cast<Eigen::Index>(feature_indices.size()));
            VectorXd y_bootstrap(static_cast<Eigen::Index>(sample_indices.size()));
            for (size_t row = 0; row < sample_indices.size(); ++row) {
                for (size_t column = 0; column < feature_indices.size(); ++column) {
                    X_bootstrap(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        X(sample_indices[row], feature_indices[column]);
                }
                y_bootstrap(static_cast<Eigen::Index>(row)) = y(sample_indices[row]);
            }
            fitted->fit(X_bootstrap, y_bootstrap);
        }
        estimators_.push_back(std::move(estimator));
        estimator_features_.push_back(std::move(feature_indices));
    }
    
    fitted_ = true;
    return *this;
}

VectorXd BaggingRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("BaggingRegressor must be fitted before predict");
    }
    
    VectorXd predictions = VectorXd::Zero(X.rows());
    for (size_t index = 0; index < estimators_.size(); ++index) {
        predictions += estimators_[index]->predict(take_columns(X, estimator_features_[index]));
    }
    
    predictions /= estimators_.size();
    return predictions;
}

Params BaggingRegressor::get_params() const {
    Params params;
    params["n_estimators"] = std::to_string(n_estimators_);
    params["max_samples"] = std::to_string(max_samples_);
    params["max_features"] = std::to_string(max_features_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& BaggingRegressor::set_params(const Params& params) {
    n_estimators_ = utils::get_param_int(params, "n_estimators", n_estimators_);
    max_samples_ = utils::get_param_int(params, "max_samples", max_samples_);
    max_features_ = utils::get_param_int(params, "max_features", max_features_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// VotingClassifier implementation

VotingClassifier::VotingClassifier(
    const std::vector<std::pair<std::string, std::shared_ptr<Classifier>>>& estimators,
    const std::string& voting,
    const VectorXd& weights,
    bool flatten_transform
) : estimators_(estimators), voting_(voting), weights_(weights), flatten_transform_(flatten_transform), fitted_(false) {
    if (estimators_.empty()) {
        throw std::invalid_argument("VotingClassifier must have at least one estimator");
    }
    if (voting_ != "hard" && voting_ != "soft") {
        throw std::invalid_argument("voting must be 'hard' or 'soft'");
    }
    if (weights_.size() != 0 && weights_.size() != static_cast<Eigen::Index>(estimators_.size())) {
        throw std::invalid_argument("Number of weights must match number of estimators");
    }
}

VectorXd VotingClassifier::estimator_weights() const {
    if (weights_.size() == 0) {
        return VectorXd::Ones(static_cast<Eigen::Index>(estimators_.size()));
    }
    return weights_;
}

Estimator& VotingClassifier::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }

    std::set<int> unique_classes_set;
    for (int i = 0; i < y.size(); ++i) {
        unique_classes_set.insert(static_cast<int>(std::lround(y(i))));
    }
    classes_.resize(static_cast<Eigen::Index>(unique_classes_set.size()));
    std::unordered_map<int, int> encoded_index;
    int idx = 0;
    for (int cls : unique_classes_set) {
        classes_(idx) = cls;
        encoded_index[cls] = idx;
        ++idx;
    }
    VectorXd encoded(y.size());
    for (int i = 0; i < y.size(); ++i) {
        encoded(i) = static_cast<double>(encoded_index[static_cast<int>(std::lround(y(i)))]);
    }

    for (auto& [name, estimator] : estimators_) {
        if (sample_weight.size() != 0) {
            if (auto* gaussian = dynamic_cast<naive_bayes::GaussianNB*>(estimator.get())) {
                gaussian->fit(X, encoded, sample_weight);
                continue;
            }
            if (auto* dummy = dynamic_cast<DummyClassifier*>(estimator.get())) {
                dummy->fit(X, encoded, sample_weight);
                continue;
            }
            throw std::invalid_argument("sample_weight is not supported for this classifier");
        }
        Estimator* est = dynamic_cast<Estimator*>(estimator.get());
        if (est == nullptr) {
            throw std::runtime_error("Estimator must inherit from both Estimator and Classifier");
        }
        est->fit(X, encoded);
    }

    fitted_ = true;
    return *this;
}

Estimator& VotingClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

std::vector<MatrixXd> VotingClassifier::collected_probabilities(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("VotingClassifier must be fitted before transform");
    }
    std::vector<MatrixXd> probabilities;
    probabilities.reserve(estimators_.size());
    for (const auto& [name, estimator] : estimators_) {
        probabilities.push_back(estimator->predict_proba(X));
    }
    return probabilities;
}

MatrixXd VotingClassifier::transform(const MatrixXd& X) const {
    if (voting_ == "soft") {
        const std::vector<MatrixXd> probabilities = collected_probabilities(X);
        Eigen::Index columns = 0;
        for (const MatrixXd& probability : probabilities) {
            columns += probability.cols();
        }
        MatrixXd stacked(X.rows(), columns);
        Eigen::Index offset = 0;
        for (const MatrixXd& probability : probabilities) {
            stacked.middleCols(offset, probability.cols()) = probability;
            offset += probability.cols();
        }
        return stacked;
    }
    if (!fitted_) {
        throw std::runtime_error("VotingClassifier must be fitted before transform");
    }
    MatrixXd labels(X.rows(), static_cast<Eigen::Index>(estimators_.size()));
    for (Eigen::Index index = 0; index < labels.cols(); ++index) {
        labels.col(index) = estimators_[static_cast<size_t>(index)].second->predict_classes(X).cast<double>();
    }
    return labels;
}

MatrixXd VotingClassifier::fit_transform(const MatrixXd& X, const VectorXd& y) {
    return fit_transform(X, y, VectorXd());
}

MatrixXd VotingClassifier::fit_transform(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    fit(X, y, sample_weight);
    return transform(X);
}

VectorXi VotingClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("VotingClassifier must be fitted before predict");
    }

    VectorXi predictions(X.rows());
    if (voting_ == "hard") {
        const MatrixXd votes = transform(X);
        const VectorXd weights = estimator_weights();
        for (int i = 0; i < votes.rows(); ++i) {
            std::vector<double> bins(static_cast<size_t>(classes_.size()), 0.0);
            for (int j = 0; j < votes.cols(); ++j) {
                const int label = static_cast<int>(std::lround(votes(i, j)));
                if (label < 0 || label >= static_cast<int>(bins.size())) {
                    throw std::runtime_error("VotingClassifier estimator predicted a class outside the training labels");
                }
                bins[static_cast<size_t>(label)] += weights(j);
            }
            int best = 0;
            for (int label = 1; label < static_cast<int>(bins.size()); ++label) {
                if (bins[static_cast<size_t>(label)] > bins[static_cast<size_t>(best)]) {
                    best = label;
                }
            }
            predictions(i) = classes_(best);
        }
        return predictions;
    }

    const MatrixXd proba = predict_proba(X);
    for (int i = 0; i < proba.rows(); ++i) {
        int max_idx = 0;
        for (int j = 1; j < proba.cols(); ++j) {
            if (proba(i, j) > proba(i, max_idx)) {
                max_idx = j;
            }
        }
        predictions(i) = classes_(max_idx);
    }
    return predictions;
}

MatrixXd VotingClassifier::predict_proba(const MatrixXd& X) const {
    const std::vector<MatrixXd> probabilities = collected_probabilities(X);
    const VectorXd weights = estimator_weights();
    const double total = weights.sum();
    if (!(total > 0.0)) {
        throw std::invalid_argument("weights must sum to a positive number");
    }
    MatrixXd proba = MatrixXd::Zero(X.rows(), classes_.size());
    for (size_t index = 0; index < probabilities.size(); ++index) {
        proba += probabilities[index] * weights(static_cast<Eigen::Index>(index));
    }
    return proba / total;
}

VectorXd VotingClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("VotingClassifier must be fitted before decision_function");
    }
    
    VectorXd decision = VectorXd::Zero(X.rows());
    
    for (const auto& [name, estimator] : estimators_) {
        decision += estimator->decision_function(X);
    }
    
    decision /= estimators_.size();
    return decision;
}

Params VotingClassifier::get_params() const {
    Params params;
    params["voting"] = voting_;
    params["n_estimators"] = std::to_string(estimators_.size());
    return params;
}

Estimator& VotingClassifier::set_params(const Params& params) {
    voting_ = utils::get_param_string(params, "voting", voting_);
    return *this;
}

// classes() is defined inline in the header

// VotingRegressor implementation

VotingRegressor::VotingRegressor(
    const std::vector<std::pair<std::string, std::shared_ptr<Regressor>>>& estimators,
    const VectorXd& weights
) : estimators_(estimators), weights_(weights), fitted_(false) {
    if (estimators_.empty()) {
        throw std::invalid_argument("VotingRegressor must have at least one estimator");
    }
    if (weights_.size() != 0 && weights_.size() != static_cast<Eigen::Index>(estimators_.size())) {
        throw std::invalid_argument("Number of weights must match number of estimators");
    }
}

Estimator& VotingRegressor::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    for (auto& [name, estimator] : estimators_) {
        if (sample_weight.size() != 0) {
            if (auto* ridge = dynamic_cast<linear_model::Ridge*>(estimator.get())) {
                ridge->fit(X, y, sample_weight);
                continue;
            }
            if (auto* linear = dynamic_cast<linear_model::LinearRegression*>(estimator.get())) {
                linear->fit(X, y, sample_weight);
                continue;
            }
            if (auto* dummy = dynamic_cast<DummyRegressor*>(estimator.get())) {
                dummy->fit(X, y, sample_weight);
                continue;
            }
            throw std::invalid_argument("sample_weight is not supported for this regressor");
        }
        Estimator* est = dynamic_cast<Estimator*>(estimator.get());
        if (est == nullptr) {
            throw std::runtime_error("Estimator must inherit from both Estimator and Regressor");
        }
        est->fit(X, y);
    }
    fitted_ = true;
    return *this;
}

Estimator& VotingRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

MatrixXd VotingRegressor::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("VotingRegressor must be fitted before transform");
    }
    MatrixXd columns(X.rows(), static_cast<Eigen::Index>(estimators_.size()));
    for (Eigen::Index index = 0; index < columns.cols(); ++index) {
        columns.col(index) = estimators_[static_cast<size_t>(index)].second->predict(X);
    }
    return columns;
}

MatrixXd VotingRegressor::fit_transform(const MatrixXd& X, const VectorXd& y) {
    return fit_transform(X, y, VectorXd());
}

MatrixXd VotingRegressor::fit_transform(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    fit(X, y, sample_weight);
    return transform(X);
}

VectorXd VotingRegressor::predict(const MatrixXd& X) const {
    const MatrixXd columns = transform(X);
    VectorXd weights = weights_.size() == 0 ? VectorXd::Ones(columns.cols()) : weights_;
    const double total = weights.sum();
    if (!(total > 0.0)) {
        throw std::invalid_argument("weights must sum to a positive number");
    }
    VectorXd predictions = VectorXd::Zero(columns.rows());
    for (Eigen::Index index = 0; index < columns.cols(); ++index) {
        predictions += columns.col(index) * weights(index);
    }
    return predictions / total;
}

Params VotingRegressor::get_params() const {
    Params params;
    params["n_estimators"] = std::to_string(estimators_.size());
    return params;
}

Estimator& VotingRegressor::set_params(const Params& params) {
    return *this;
}

namespace {

int stacking_probability_width(int n_classes) {
    return n_classes == 2 ? 1 : n_classes;
}

int stacking_probability_start(int n_classes) {
    return n_classes == 2 ? 1 : 0;
}

ingenuityml::MatrixXd stacked_probabilities(
    const std::vector<std::pair<std::string, std::shared_ptr<ingenuityml::Classifier>>>& estimators,
    const ingenuityml::MatrixXd& features, int n_classes) {
    const int width = stacking_probability_width(n_classes);
    const int start = stacking_probability_start(n_classes);
    ingenuityml::MatrixXd meta(features.rows(), static_cast<Eigen::Index>(width * static_cast<int>(estimators.size())));
    int block = 0;
    for (const auto& item : estimators) {
        ingenuityml::MatrixXd probabilities = item.second->predict_proba(features);
        if (probabilities.cols() < start + width) {
            throw std::runtime_error("Base classifier probabilities do not cover every class");
        }
        for (int column = 0; column < width; ++column) {
            meta.col(block + column) = probabilities.col(start + column);
        }
        block += width;
    }
    return meta;
}

}  // namespace

// StackingClassifier implementation

StackingClassifier::StackingClassifier(
    const std::vector<std::pair<std::string, std::shared_ptr<Classifier>>>& base_estimators,
    std::shared_ptr<Classifier> meta_classifier
) : base_estimators_(base_estimators), meta_classifier_(meta_classifier), fitted_(false) {
    if (base_estimators_.empty()) {
        throw std::invalid_argument("StackingClassifier must have at least one base estimator");
    }
    if (!meta_classifier_) {
        throw std::invalid_argument("Meta classifier must not be null");
    }
}

Estimator& StackingClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    std::set<int> unique_classes;
    for (Eigen::Index row = 0; row < y.size(); ++row) {
        unique_classes.insert(static_cast<int>(y(row)));
    }
    classes_.resize(static_cast<Eigen::Index>(unique_classes.size()));
    int class_index = 0;
    for (int label : unique_classes) {
        classes_(class_index++) = label;
    }
    const int n_classes = static_cast<int>(classes_.size());
    const int width = stacking_probability_width(n_classes);
    const int start = stacking_probability_start(n_classes);
    MatrixXd meta_features = MatrixXd::Zero(X.rows(), static_cast<Eigen::Index>(width * static_cast<int>(base_estimators_.size())));
    const auto folds = model_selection::StratifiedKFold(5, false, -1).split(X, y);
    int block = 0;
    for (auto& item : base_estimators_) {
        Estimator* estimator = dynamic_cast<Estimator*>(item.second.get());
        if (estimator == nullptr) {
            throw std::runtime_error("Base estimator must inherit from both Estimator and Classifier");
        }
        for (const auto& fold : folds) {
            estimator->fit(take_rows(X, fold.first), take_targets(y, fold.first));
            MatrixXd probabilities = item.second->predict_proba(take_rows(X, fold.second));
            if (probabilities.cols() < start + width) {
                throw std::runtime_error("A cross-validation fold did not contain every class");
            }
            for (size_t row = 0; row < fold.second.size(); ++row) {
                for (int column = 0; column < width; ++column) {
                    meta_features(fold.second[row], block + column) = probabilities(static_cast<Eigen::Index>(row), start + column);
                }
            }
        }
        estimator->fit(X, y);
        block += width;
    }
    Estimator* meta_estimator = dynamic_cast<Estimator*>(meta_classifier_.get());
    if (meta_estimator == nullptr) {
        throw std::runtime_error("Meta classifier must inherit from both Estimator and Classifier");
    }
    meta_estimator->fit(meta_features, y);
    fitted_ = true;
    return *this;
}

VectorXi StackingClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("StackingClassifier must be fitted before predict");
    }
    
    return meta_classifier_->predict_classes(stacked_probabilities(base_estimators_, X, static_cast<int>(classes_.size())));
}

MatrixXd StackingClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("StackingClassifier must be fitted before predict_proba");
    }
    
    return meta_classifier_->predict_proba(stacked_probabilities(base_estimators_, X, static_cast<int>(classes_.size())));
}

VectorXd StackingClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("StackingClassifier must be fitted before decision_function");
    }
    
    return meta_classifier_->decision_function(stacked_probabilities(base_estimators_, X, static_cast<int>(classes_.size())));
}

Params StackingClassifier::get_params() const {
    Params params;
    params["n_base_estimators"] = std::to_string(base_estimators_.size());
    return params;
}

Estimator& StackingClassifier::set_params(const Params& params) {
    return *this;
}

// classes() is defined inline in the header

// StackingRegressor implementation

StackingRegressor::StackingRegressor(
    const std::vector<std::pair<std::string, std::shared_ptr<Regressor>>>& base_estimators,
    std::shared_ptr<Regressor> meta_regressor
) : base_estimators_(base_estimators), meta_regressor_(meta_regressor), fitted_(false) {
    if (base_estimators_.empty()) {
        throw std::invalid_argument("StackingRegressor must have at least one base estimator");
    }
    if (!meta_regressor_) {
        throw std::invalid_argument("Meta regressor must not be null");
    }
}

Estimator& StackingRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    MatrixXd meta_features = MatrixXd::Zero(X.rows(), static_cast<Eigen::Index>(base_estimators_.size()));
    const auto folds = model_selection::KFold(5, false, -1).split(X, y);
    int column = 0;
    for (auto& item : base_estimators_) {
        Estimator* estimator = dynamic_cast<Estimator*>(item.second.get());
        if (estimator == nullptr) {
            throw std::runtime_error("Base estimator must inherit from both Estimator and Regressor");
        }
        for (const auto& fold : folds) {
            estimator->fit(take_rows(X, fold.first), take_targets(y, fold.first));
            VectorXd prediction = item.second->predict(take_rows(X, fold.second));
            for (size_t row = 0; row < fold.second.size(); ++row) {
                meta_features(fold.second[row], column) = prediction(static_cast<Eigen::Index>(row));
            }
        }
        estimator->fit(X, y);
        ++column;
    }
    Estimator* meta_estimator = dynamic_cast<Estimator*>(meta_regressor_.get());
    if (meta_estimator == nullptr) {
        throw std::runtime_error("Meta regressor must inherit from both Estimator and Regressor");
    }
    meta_estimator->fit(meta_features, y);
    fitted_ = true;
    return *this;
}

VectorXd StackingRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("StackingRegressor must be fitted before predict");
    }
    
    // Get meta features
    MatrixXd meta_features = MatrixXd::Zero(X.rows(), base_estimators_.size());
    int col_idx = 0;
    for (const auto& [name, estimator] : base_estimators_) {
        VectorXd pred = estimator->predict(X);
        meta_features.col(col_idx++) = pred;
    }
    
    return meta_regressor_->predict(meta_features);
}

Params StackingRegressor::get_params() const {
    Params params;
    params["n_base_estimators"] = std::to_string(base_estimators_.size());
    return params;
}

Estimator& StackingRegressor::set_params(const Params& params) {
    return *this;
}

} // namespace ensemble
} // namespace ingenuityml

