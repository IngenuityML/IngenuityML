#include "ingenuityml/dummy.hpp"
#include "ingenuityml/utils.hpp"
#include "ingenuityml/base.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <limits>

namespace ingenuityml {
namespace ensemble {

namespace {

bool supported_strategy(const std::string& strategy) {
    return strategy == "most_frequent" || strategy == "prior" || strategy == "stratified" || strategy == "uniform" ||
           strategy == "constant";
}

class DummyNumpyStream {
private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;

    void twist() {
        for (int index = 0; index < 227; ++index) {
            uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                             (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index + 397)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        for (int index = 227; index < 623; ++index) {
            uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                             (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index - 227)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        uint32_t mixed = (key_[623] & 0x80000000u) | (key_[0] & 0x7fffffffu);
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

public:
    explicit DummyNumpyStream(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    double random() {
        const uint32_t high = next() >> 5;
        const uint32_t low = next() >> 6;
        return (static_cast<double>(high) * 67108864.0 + static_cast<double>(low)) / 9007199254740992.0;
    }

    uint32_t randint(uint32_t high) {
        if (high <= 1) {
            return 0;
        }
        uint32_t limit = high - 1;
        uint32_t mask = limit;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        uint32_t draw;
        do {
            draw = next() & mask;
        } while (draw > limit);
        return draw;
    }

    int binomial(int trials, double probability) {
        if (trials <= 0 || probability <= 0.0) {
            return 0;
        }
        if (probability >= 1.0) {
            return trials;
        }
        const bool flipped = probability > 0.5;
        const double p = flipped ? 1.0 - probability : probability;
        const double q = 1.0 - p;
        const double qn = std::exp(static_cast<double>(trials) * std::log(q));
        const double mean = static_cast<double>(trials) * p;
        const int bound = std::min(trials, static_cast<int>(mean + 10.0 * std::sqrt(mean * q + 1.0)));
        int draw = 0;
        double px = qn;
        double uniform = random();
        while (uniform > px) {
            ++draw;
            if (draw > bound) {
                draw = 0;
                px = qn;
                uniform = random();
            } else {
                uniform -= px;
                px = ((static_cast<double>(trials - draw + 1) * p * px) / (static_cast<double>(draw) * q));
            }
        }
        return flipped ? trials - draw : draw;
    }

    std::vector<int> multinomial_one(const VectorXd& probabilities) {
        std::vector<int> counts(static_cast<size_t>(probabilities.size()), 0);
        int remaining = 1;
        double remaining_probability = 1.0;
        for (int index = 0; index < probabilities.size() - 1 && remaining > 0; ++index) {
            const int draw = binomial(remaining, probabilities(index) / remaining_probability);
            counts[static_cast<size_t>(index)] = draw;
            remaining -= draw;
            remaining_probability -= probabilities(index);
        }
        if (remaining > 0) {
            counts.back() = remaining;
        }
        return counts;
    }
};

} // namespace

DummyClassifier::DummyClassifier(const std::string& strategy, int random_state, bool has_constant, double constant)
    : strategy_(strategy),
      random_state_(random_state),
      has_constant_(has_constant),
      constant_(constant),
      fitted_(false),
      classes_(),
      class_prior_(),
      most_frequent_class_(0),
      n_features_(0) {
    if (!supported_strategy(strategy_)) {
        throw std::invalid_argument("Unsupported strategy: " + strategy_);
    }
    if (strategy_ == "constant" && !has_constant_) {
        throw std::invalid_argument("constant must be set when strategy is constant");
    }
}

Estimator& DummyClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& DummyClassifier::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (!supported_strategy(strategy_)) {
        throw std::invalid_argument("Unsupported strategy: " + strategy_);
    }
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    n_features_ = static_cast<int>(X.cols());
    std::map<int, double> weight_by_class;
    double total = 0.0;
    for (int row = 0; row < y.size(); ++row) {
        const double weight = sample_weight.size() == 0 ? 1.0 : sample_weight(row);
        if (weight < 0.0) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
        const int label = static_cast<int>(y(row));
        weight_by_class[label] += weight;
        total += weight;
    }
    if (!(total > 0.0) || weight_by_class.empty()) {
        throw std::invalid_argument("sample_weight must contain a positive value");
    }
    classes_ = VectorXi(static_cast<int>(weight_by_class.size()));
    class_prior_ = VectorXd(classes_.size());
    int index = 0;
    int best_index = 0;
    for (const auto& entry : weight_by_class) {
        classes_(index) = entry.first;
        class_prior_(index) = entry.second / total;
        if (class_prior_(index) > class_prior_(best_index)) {
            best_index = index;
        }
        ++index;
    }
    most_frequent_class_ = classes_(best_index);
    if (strategy_ == "constant") {
        if (!has_constant_) {
            throw std::invalid_argument("constant must be set when strategy is constant");
        }
        const int constant_label = static_cast<int>(std::lround(constant_));
        if (std::abs(constant_ - static_cast<double>(constant_label)) > 1e-8 ||
            std::find(classes_.data(), classes_.data() + classes_.size(), constant_label) ==
                classes_.data() + classes_.size()) {
            throw std::invalid_argument("constant must be one of the training labels");
        }
    }
    fitted_ = true;
    return *this;
}

VectorXi DummyClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("DummyClassifier not fitted");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    VectorXi predictions = VectorXi::Zero(X.rows());
    if (strategy_ == "most_frequent" || strategy_ == "prior") {
        predictions.array() = most_frequent_class_;
    } else if (strategy_ == "uniform") {
        DummyNumpyStream stream(static_cast<uint32_t>(std::max(random_state_, 0)));
        for (int row = 0; row < predictions.size(); ++row) {
            predictions(row) = classes_(static_cast<int>(stream.randint(static_cast<uint32_t>(classes_.size()))));
        }
    } else if (strategy_ == "stratified") {
        const MatrixXd proba = predict_proba(X);
        for (int row = 0; row < predictions.size(); ++row) {
            int chosen = 0;
            for (int column = 1; column < proba.cols(); ++column) {
                if (proba(row, column) > proba(row, chosen)) {
                    chosen = column;
                }
            }
            predictions(row) = classes_(chosen);
        }
    } else if (strategy_ == "constant") {
        predictions.array() = static_cast<int>(std::lround(constant_));
    } else {
        throw std::invalid_argument("Unsupported strategy: " + strategy_);
    }

    return predictions;
}

MatrixXd DummyClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("DummyClassifier not fitted");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    MatrixXd proba = MatrixXd::Zero(X.rows(), classes_.size());
    if (strategy_ == "most_frequent" || strategy_ == "constant") {
        const int label = strategy_ == "constant" ? static_cast<int>(std::lround(constant_)) : most_frequent_class_;
        int column = 0;
        for (int index = 0; index < classes_.size(); ++index) {
            if (classes_(index) == label) {
                column = index;
                break;
            }
        }
        proba.col(column).setOnes();
    } else if (strategy_ == "prior") {
        for (int row = 0; row < proba.rows(); ++row) {
            proba.row(row) = class_prior_.transpose();
        }
    } else if (strategy_ == "uniform") {
        proba.setConstant(1.0 / static_cast<double>(classes_.size()));
    } else if (strategy_ == "stratified") {
        DummyNumpyStream stream(static_cast<uint32_t>(std::max(random_state_, 0)));
        for (int row = 0; row < proba.rows(); ++row) {
            const std::vector<int> draw = stream.multinomial_one(class_prior_);
            for (int column = 0; column < proba.cols(); ++column) {
                proba(row, column) = static_cast<double>(draw[static_cast<size_t>(column)]);
            }
        }
    } else {
        throw std::invalid_argument("Unsupported strategy: " + strategy_);
    }

    return proba;
}

MatrixXd DummyClassifier::predict_log_proba(const MatrixXd& X) const {
    return predict_proba(X).array().log().matrix();
}

VectorXd DummyClassifier::decision_function(const MatrixXd& X) const {
    MatrixXd proba = predict_proba(X);
    return proba.rowwise().sum();
}

Params DummyClassifier::get_params() const {
    Params p;
    p["strategy"] = strategy_;
    p["random_state"] = std::to_string(random_state_);
    p["constant"] = has_constant_ ? std::to_string(constant_) : "none";
    return p;
}

Estimator& DummyClassifier::set_params(const Params& params) {
    std::string strategy = utils::get_param_string(params, "strategy", strategy_);
    if (!supported_strategy(strategy)) {
        throw std::invalid_argument("Unsupported strategy: " + strategy);
    }
    strategy_ = strategy;
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    if (params.count("constant") && params.at("constant") != "none") {
        has_constant_ = true;
        constant_ = std::stod(params.at("constant"));
    }
    return *this;
}

DummyRegressor::DummyRegressor(const std::string& strategy, double quantile, double constant)
    : strategy_(strategy),
      quantile_(quantile),
      constant_(constant),
      statistic_(0.0),
      fitted_(false),
      n_features_(0) {
    if (strategy_ != "mean" && strategy_ != "median" && strategy_ != "quantile" && strategy_ != "constant") {
        throw std::invalid_argument("Unsupported strategy: " + strategy_);
    }
}

double weighted_percentile(const VectorXd& values, const VectorXd& weights, double percentile_rank) {
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(static_cast<size_t>(values.size()));
    double total = 0.0;
    for (int row = 0; row < values.size(); ++row) {
        if (weights(row) < 0.0) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
        pairs.emplace_back(values(row), weights(row));
        total += weights(row);
    }
    if (!(total > 0.0)) {
        throw std::invalid_argument("sample_weight must contain a positive value");
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& left, const auto& right) {
        return left.first < right.first;
    });
    double rank = percentile_rank / 100.0 * total;
    if (rank == 0.0) {
        rank = std::nextafter(0.0, 1.0);
    }
    double cumulative = 0.0;
    for (const auto& pair : pairs) {
        cumulative += pair.second;
        if (cumulative >= rank) {
            return pair.first;
        }
    }
    return pairs.back().first;
}

Estimator& DummyRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& DummyRegressor::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    if (strategy_ != "mean" && strategy_ != "median" && strategy_ != "quantile" && strategy_ != "constant") {
        throw std::invalid_argument("Unsupported strategy: " + strategy_);
    }
    n_features_ = static_cast<int>(X.cols());

    std::vector<double> values(y.data(), y.data() + y.size());
    if (values.empty()) {
        throw std::runtime_error("y cannot be empty");
    }

    if (strategy_ == "mean") {
        if (sample_weight.size() == 0) {
            statistic_ = y.mean();
        } else {
            double total = sample_weight.sum();
            if (!(total > 0.0)) {
                throw std::invalid_argument("sample_weight must contain a positive value");
            }
            statistic_ = sample_weight.dot(y) / total;
        }
    } else if (strategy_ == "median") {
        std::sort(values.begin(), values.end());
        size_t mid = values.size() / 2;
        if (sample_weight.size() != 0) {
            statistic_ = weighted_percentile(y, sample_weight, 50.0);
        } else if (values.size() % 2 == 0) {
            statistic_ = 0.5 * (values[mid - 1] + values[mid]);
        } else {
            statistic_ = values[mid];
        }
    } else if (strategy_ == "quantile") {
        if (quantile_ < 0.0 || quantile_ > 1.0) {
            throw std::invalid_argument("quantile must be between 0 and 1");
        }
        std::sort(values.begin(), values.end());
        double pos = quantile_ * (values.size() - 1);
        size_t idx = static_cast<size_t>(std::floor(pos));
        size_t idx_hi = std::min(idx + 1, values.size() - 1);
        double frac = pos - static_cast<double>(idx);
        statistic_ = sample_weight.size() == 0
            ? values[idx] + frac * (values[idx_hi] - values[idx])
            : weighted_percentile(y, sample_weight, quantile_ * 100.0);
    } else if (strategy_ == "constant") {
        statistic_ = constant_;
    }

    fitted_ = true;
    return *this;
}

VectorXd DummyRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("DummyRegressor not fitted");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    return VectorXd::Constant(X.rows(), statistic_);
}

Params DummyRegressor::get_params() const {
    Params p;
    p["strategy"] = strategy_;
    p["quantile"] = std::to_string(quantile_);
    p["constant"] = std::to_string(constant_);
    return p;
}

Estimator& DummyRegressor::set_params(const Params& params) {
    std::string strategy = utils::get_param_string(params, "strategy", strategy_);
    if (strategy != "mean" && strategy != "median" && strategy != "quantile" && strategy != "constant") {
        throw std::invalid_argument("Unsupported strategy: " + strategy);
    }
    strategy_ = strategy;
    quantile_ = utils::get_param_double(params, "quantile", quantile_);
    constant_ = utils::get_param_double(params, "constant", constant_);
    return *this;
}

} // namespace ensemble
} // namespace ingenuityml
