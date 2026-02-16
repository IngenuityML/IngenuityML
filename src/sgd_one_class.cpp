#include "ingenuityml/sgd_one_class.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ingenuityml {
namespace linear_model {

namespace {

class NumpyRandomState {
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
    explicit NumpyRandomState(uint32_t seed) {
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
        uint32_t max_value = high - 1;
        uint32_t mask = max_value;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        uint32_t draw;
        do {
            draw = next() & mask;
        } while (draw > max_value);
        return draw;
    }
};

uint32_t xor_shift(uint32_t& seed) {
    if (seed == 0) {
        seed = 1;
    }
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed % 2147483648u;
}

struct ScaledWeights {
    VectorXd values;
    double scale = 1.0;
    double squared_norm = 0.0;

    explicit ScaledWeights(int features) : values(VectorXd::Zero(features)) {}

    double dot(const Eigen::RowVectorXd& row) const { return values.dot(row) * scale; }

    void rescale(double factor) {
        scale *= factor;
        squared_norm *= factor * factor;
        if (scale < 1e-9) {
            values *= scale;
            scale = 1.0;
        }
    }

    void add(const Eigen::RowVectorXd& row, double step) {
        values += row.transpose() * (step / scale);
        squared_norm = values.squaredNorm() * scale * scale;
    }

    void materialize() {
        values *= scale;
        scale = 1.0;
    }
};

} // namespace

SGDOneClassSVM::SGDOneClassSVM(double nu, bool fit_intercept, int max_iter, double tol, bool use_tol, bool shuffle,
                               int random_state, std::string learning_rate, double eta0, double power_t)
    : nu_(nu), fit_intercept_(fit_intercept), max_iter_(max_iter), tol_(tol), use_tol_(use_tol), shuffle_(shuffle),
      random_state_(random_state), learning_rate_(std::move(learning_rate)), eta0_(eta0), power_t_(power_t) {
    if (!(nu_ > 0.0 && nu_ <= 1.0)) {
        throw std::invalid_argument("nu must be in the interval (0, 1]");
    }
    if (max_iter_ < 1) {
        throw std::invalid_argument("max_iter must be at least 1");
    }
    if (learning_rate_ != "constant" && learning_rate_ != "optimal" && learning_rate_ != "invscaling" &&
        learning_rate_ != "adaptive") {
        throw std::invalid_argument("learning_rate must be constant, optimal, invscaling, or adaptive");
    }
}

Estimator& SGDOneClassSVM::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    const double alpha = nu_;
    ScaledWeights weights(features);
    double intercept = 1.0;
    double t = 1.0;
    double eta = eta0_;
    double optimal_init = 0.0;
    if (learning_rate_ == "optimal") {
        const double typical = std::sqrt(1.0 / std::sqrt(alpha));
        const double initial_eta = typical / std::max(1.0, -1.0);
        optimal_init = 1.0 / (initial_eta * alpha);
    }
    std::vector<int> order(static_cast<size_t>(samples));
    std::iota(order.begin(), order.end(), 0);
    uint32_t shuffle_seed = 1;
    if (shuffle_) {
        uint32_t numpy_seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
        shuffle_seed = NumpyRandomState(numpy_seed).randint(2147483647u);
    }

    const double infinity = std::numeric_limits<double>::infinity();
    double best_objective = infinity;
    int stagnant_epochs = 0;
    int epochs_run = 0;
    constexpr int patience = 5;
    for (int epoch = 0; epoch < max_iter_; ++epoch) {
        if (shuffle_) {
            // The shuffle seed is passed by value, so every epoch replays the same swaps.
            uint32_t epoch_seed = shuffle_seed;
            for (int index = 0; index < samples - 1; ++index) {
                uint32_t slot = static_cast<uint32_t>(index) + xor_shift(epoch_seed) % static_cast<uint32_t>(samples - index);
                std::swap(order[static_cast<size_t>(index)], order[static_cast<size_t>(slot)]);
            }
        }
        double objective = 0.0;
        for (int index = 0; index < samples; ++index) {
            const Eigen::RowVectorXd row = X.row(order[static_cast<size_t>(index)]);
            const double prediction = weights.dot(row) + intercept;
            if (learning_rate_ == "optimal") {
                eta = 1.0 / (alpha * (optimal_init + t - 1.0));
            } else if (learning_rate_ == "invscaling") {
                eta = eta0_ / std::pow(t, power_t_);
            }
            const double loss = prediction <= 1.0 ? 1.0 - prediction : 0.0;
            objective += loss;
            objective += alpha * (0.5 * weights.squared_norm);
            objective += intercept * alpha;
            const double derivative = prediction <= 1.0 ? -1.0 : 0.0;
            const double step = -eta * derivative;
            weights.rescale(std::max(0.0, 1.0 - eta * alpha));
            if (step != 0.0) {
                weights.add(row, step);
            }
            if (fit_intercept_) {
                const double intercept_step = step - eta * alpha;
                if (intercept_step != 0.0) {
                    intercept += intercept_step;
                }
            }
            t += 1.0;
        }
        epochs_run = epoch + 1;
        if (!std::isfinite(intercept) || !weights.values.allFinite()) {
            throw std::runtime_error("SGDOneClassSVM encountered a non-finite coefficient");
        }
        const double average_objective = objective / static_cast<double>(samples);
        if (use_tol_ && average_objective > best_objective - tol_) {
            ++stagnant_epochs;
        } else {
            stagnant_epochs = 0;
        }
        if (average_objective < best_objective) {
            best_objective = average_objective;
        }
        if (stagnant_epochs >= patience) {
            if (learning_rate_ == "adaptive" && eta > 1e-6) {
                eta /= 5.0;
                stagnant_epochs = 0;
            } else {
                break;
            }
        }
    }
    weights.materialize();
    coef_ = weights.values;
    offset_ = 1.0 - intercept;
    n_iter_ = epochs_run;
    fitted_ = true;
    return *this;
}

VectorXd SGDOneClassSVM::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SGDOneClassSVM must be fitted before decision_function");
    }
    validation::check_X(X);
    return (X * coef_).array() - offset_;
}

VectorXd SGDOneClassSVM::predict(const MatrixXd& X) const {
    VectorXd scores = decision_function(X);
    VectorXd labels(scores.size());
    for (Eigen::Index row = 0; row < scores.size(); ++row) {
        labels(row) = scores(row) >= 0.0 ? 1.0 : -1.0;
    }
    return labels;
}

Params SGDOneClassSVM::get_params() const {
    return {{"nu", std::to_string(nu_)},
            {"fit_intercept", fit_intercept_ ? "true" : "false"},
            {"max_iter", std::to_string(max_iter_)},
            {"tol", std::to_string(tol_)},
            {"shuffle", shuffle_ ? "true" : "false"},
            {"random_state", std::to_string(random_state_)},
            {"learning_rate", learning_rate_},
            {"eta0", std::to_string(eta0_)},
            {"power_t", std::to_string(power_t_)}};
}

Estimator& SGDOneClassSVM::set_params(const Params& params) {
    nu_ = utils::get_param_double(params, "nu", nu_);
    fit_intercept_ = utils::get_param_bool(params, "fit_intercept", fit_intercept_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    shuffle_ = utils::get_param_bool(params, "shuffle", shuffle_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    learning_rate_ = utils::get_param_string(params, "learning_rate", learning_rate_);
    eta0_ = utils::get_param_double(params, "eta0", eta0_);
    power_t_ = utils::get_param_double(params, "power_t", power_t_);
    return *this;
}

} // namespace linear_model
} // namespace ingenuityml
