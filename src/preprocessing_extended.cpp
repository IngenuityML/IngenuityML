#include "ingenuityml/preprocessing_extended.hpp"
#include "ingenuityml/base.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <vector>

namespace ingenuityml {
namespace preprocessing {

namespace {

constexpr double kEps = 1e-12;

class QuantileStream {
public:
    explicit QuantileStream(uint32_t seed) {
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

void numpy_shuffle(std::vector<int>& values, QuantileStream& rng) {
    for (int index = static_cast<int>(values.size()) - 1; index > 0; --index) {
        const int swap_with = static_cast<int>(rng.randint(static_cast<uint32_t>(index + 1)));
        std::swap(values[static_cast<size_t>(index)], values[static_cast<size_t>(swap_with)]);
    }
}

double compute_quantile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) {
        return 0.0;
    }
    if (q <= 0.0) {
        return sorted.front();
    }
    if (q >= 1.0) {
        return sorted.back();
    }
    double pos = q * static_cast<double>(sorted.size() - 1);
    size_t idx = static_cast<size_t>(std::floor(pos));
    size_t idx_next = std::min(idx + 1, sorted.size() - 1);
    double frac = pos - static_cast<double>(idx);
    return sorted[idx] * (1.0 - frac) + sorted[idx_next] * frac;
}

double normal_cdf(double x) {
    return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

double inverse_normal_cdf(double p) {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();

    static const double a1 = -39.69683028665376;
    static const double a2 = 220.9460984245205;
    static const double a3 = -275.9285104469687;
    static const double a4 = 138.3577518672690;
    static const double a5 = -30.66479806614716;
    static const double a6 = 2.506628277459239;

    static const double b1 = -54.47609879822406;
    static const double b2 = 161.5858368580409;
    static const double b3 = -155.6989798598866;
    static const double b4 = 66.80131188771972;
    static const double b5 = -13.28068155288572;

    static const double c1 = -0.007784894002430293;
    static const double c2 = -0.3223964580411365;
    static const double c3 = -2.400758277161838;
    static const double c4 = -2.549732539343734;
    static const double c5 = 4.374664141464968;
    static const double c6 = 2.938163982698783;

    static const double d1 = 0.007784695709041462;
    static const double d2 = 0.3224671290700398;
    static const double d3 = 2.445134137142996;
    static const double d4 = 3.754408661907416;

    double q = p - 0.5;
    if (std::fabs(q) <= 0.425) {
        double r = 0.180625 - q * q;
        double num = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6);
        double den = (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
        return q * num / den;
    }

    double r = (q > 0.0) ? 1.0 - p : p;
    r = std::sqrt(-std::log(r));
    double num = (((((c1 * r + c2) * r + c3) * r + c4) * r + c5) * r + c6);
    double den = ((((d1 * r + d2) * r + d3) * r + d4) * r + 1.0);
    double result = num / den;
    return (q < 0.0) ? -result : result;
}

double yeo_johnson_transform(double x, double lambda) {
    if (x >= 0.0) {
        if (std::abs(lambda) < kEps) {
            return std::log(x + 1.0);
        }
        return (std::pow(x + 1.0, lambda) - 1.0) / lambda;
    }
    if (std::abs(lambda - 2.0) < kEps) {
        return -std::log(-x + 1.0);
    }
    return -(std::pow(-x + 1.0, 2.0 - lambda) - 1.0) / (2.0 - lambda);
}

double yeo_johnson_inverse(double y, double lambda) {
    if (y >= 0.0) {
        if (std::abs(lambda) < kEps) {
            return std::exp(y) - 1.0;
        }
        return std::pow(lambda * y + 1.0, 1.0 / lambda) - 1.0;
    }
    double z = -y;
    if (std::abs(lambda - 2.0) < kEps) {
        return 1.0 - std::exp(z);
    }
    return 1.0 - std::pow((2.0 - lambda) * z + 1.0, 1.0 / (2.0 - lambda));
}

double box_cox_transform(double x, double lambda) {
    if (std::abs(lambda) < kEps) {
        return std::log(x);
    }
    return (std::pow(x, lambda) - 1.0) / lambda;
}

double box_cox_inverse(double y, double lambda) {
    if (std::abs(lambda) < kEps) {
        return std::exp(y);
    }
    return std::pow(lambda * y + 1.0, 1.0 / lambda);
}

MatrixXd apply_function(const MatrixXd& X, const std::string& name) {
    if (name == "identity") {
        return X;
    }
    MatrixXd out = X;
    if (name == "log1p") {
        for (int i = 0; i < X.rows(); ++i) {
            for (int j = 0; j < X.cols(); ++j) {
                if (X(i, j) <= -1.0) {
                    throw std::invalid_argument("log1p requires all entries > -1");
                }
                out(i, j) = std::log1p(X(i, j));
            }
        }
        return out;
    }
    if (name == "expm1") {
        return X.array().exp().matrix() - MatrixXd::Ones(X.rows(), X.cols());
    }
    if (name == "log") {
        for (int i = 0; i < X.rows(); ++i) {
            for (int j = 0; j < X.cols(); ++j) {
                if (X(i, j) <= 0.0) {
                    throw std::invalid_argument("log requires all entries > 0");
                }
                out(i, j) = std::log(X(i, j));
            }
        }
        return out;
    }
    if (name == "exp") {
        return X.array().exp().matrix();
    }
    if (name == "sqrt") {
        for (int i = 0; i < X.rows(); ++i) {
            for (int j = 0; j < X.cols(); ++j) {
                if (X(i, j) < 0.0) {
                    throw std::invalid_argument("sqrt requires all entries >= 0");
                }
                out(i, j) = std::sqrt(X(i, j));
            }
        }
        return out;
    }
    if (name == "square") {
        return X.array().square().matrix();
    }
    if (name == "abs") {
        return X.cwiseAbs();
    }
    if (name == "negative") {
        return -X;
    }
    throw std::invalid_argument("Unsupported function: " + name);
}

} // namespace

// MaxAbsScaler implementation

MaxAbsScaler::MaxAbsScaler(bool clip) : fitted_(false), clip_(clip) {
}

Estimator& MaxAbsScaler::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    fitted_ = false;
    return partial_fit(X, y);
}

Estimator& MaxAbsScaler::partial_fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    VectorXd batch(X.cols());
    for (Eigen::Index j = 0; j < X.cols(); ++j) {
        batch(j) = X.col(j).cwiseAbs().maxCoeff();
    }
    if (!fitted_) {
        max_abs_ = batch;
    } else {
        if (X.cols() != max_abs_.size()) {
            throw std::invalid_argument("X must have the same number of features as training data");
        }
        max_abs_ = max_abs_.cwiseMax(batch);
    }
    fitted_ = true;
    return *this;
}

MatrixXd MaxAbsScaler::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MaxAbsScaler must be fitted before transform");
    }
    
    MatrixXd X_scaled = X;
    for (int j = 0; j < X.cols(); ++j) {
        double scale = max_abs_(j) == 0.0 ? 1.0 : max_abs_(j);
        X_scaled.col(j) /= scale;
        if (clip_) {
            for (int i = 0; i < X_scaled.rows(); ++i) {
                X_scaled(i, j) = std::min(1.0, std::max(-1.0, X_scaled(i, j)));
            }
        }
    }
    
    return X_scaled;
}

MatrixXd MaxAbsScaler::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MaxAbsScaler must be fitted before inverse_transform");
    }
    
    MatrixXd X_original = X;
    for (int j = 0; j < X.cols(); ++j) {
        double scale = max_abs_(j) == 0.0 ? 1.0 : max_abs_(j);
        X_original.col(j) *= scale;
    }
    
    return X_original;
}

MatrixXd MaxAbsScaler::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params MaxAbsScaler::get_params() const {
    return Params();
}

Estimator& MaxAbsScaler::set_params(const Params& params) {
    return *this;
}

// Binarizer implementation

Binarizer::Binarizer(double threshold) : threshold_(threshold), fitted_(false) {
}

Estimator& Binarizer::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    fitted_ = true;
    return *this;
}

MatrixXd Binarizer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Binarizer must be fitted before transform");
    }
    
    MatrixXd X_binary = X;
    for (int i = 0; i < X.rows(); ++i) {
        for (int j = 0; j < X.cols(); ++j) {
            X_binary(i, j) = (X(i, j) > threshold_) ? 1.0 : 0.0;
        }
    }
    
    return X_binary;
}

MatrixXd Binarizer::inverse_transform(const MatrixXd& X) const {
    // Inverse transform not meaningful for binarizer
    return X;
}

MatrixXd Binarizer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params Binarizer::get_params() const {
    Params params;
    params["threshold"] = std::to_string(threshold_);
    return params;
}

Estimator& Binarizer::set_params(const Params& params) {
    threshold_ = utils::get_param_double(params, "threshold", threshold_);
    return *this;
}

// LabelBinarizer implementation

LabelBinarizer::LabelBinarizer(int neg_label, int pos_label, bool sparse_output)
    : neg_label_(neg_label), pos_label_(pos_label), sparse_output_(sparse_output), fitted_(false) {}

Estimator& LabelBinarizer::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    std::set<double> unique_labels;
    for (int i = 0; i < y.size(); ++i) {
        unique_labels.insert(y(i));
    }
    if (unique_labels.empty()) {
        throw std::invalid_argument("LabelBinarizer requires at least one label");
    }
    classes_.resize(unique_labels.size());
    class_to_index_.clear();
    int idx = 0;
    for (double label : unique_labels) {
        classes_(idx) = label;
        class_to_index_[label] = idx;
        idx++;
    }
    fitted_ = true;
    return *this;
}

MatrixXd LabelBinarizer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LabelBinarizer must be fitted before transform");
    }
    if (X.cols() < 1) {
        throw std::invalid_argument("X must have at least one column");
    }
    VectorXd labels = X.col(0);
    int n_samples = labels.size();
    int n_classes = classes_.size();

    if (n_classes == 2) {
        MatrixXd out = MatrixXd::Constant(n_samples, 1, static_cast<double>(neg_label_));
        for (int i = 0; i < n_samples; ++i) {
            auto it = class_to_index_.find(labels(i));
            if (it == class_to_index_.end()) {
                throw std::invalid_argument("Unknown label");
            }
            if (it->second == 1) {
                out(i, 0) = static_cast<double>(pos_label_);
            }
        }
        return out;
    }

    MatrixXd out = MatrixXd::Constant(n_samples, n_classes, static_cast<double>(neg_label_));
    for (int i = 0; i < n_samples; ++i) {
        auto it = class_to_index_.find(labels(i));
        if (it == class_to_index_.end()) {
            throw std::invalid_argument("Unknown label");
        }
        out(i, it->second) = static_cast<double>(pos_label_);
    }
    return out;
}

MatrixXd LabelBinarizer::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LabelBinarizer must be fitted before inverse_transform");
    }
    int n_samples = X.rows();
    int n_classes = classes_.size();
    MatrixXd labels(n_samples, 1);

    if (n_classes == 2) {
        double threshold = (static_cast<double>(pos_label_) + static_cast<double>(neg_label_)) / 2.0;
        for (int i = 0; i < n_samples; ++i) {
            labels(i, 0) = (X(i, 0) >= threshold) ? classes_(1) : classes_(0);
        }
        return labels;
    }

    if (X.cols() != n_classes) {
        throw std::invalid_argument("X must have the same number of columns as classes");
    }
    for (int i = 0; i < n_samples; ++i) {
        Eigen::Index max_idx = 0;
        X.row(i).maxCoeff(&max_idx);
        labels(i, 0) = classes_(static_cast<int>(max_idx));
    }
    return labels;
}

MatrixXd LabelBinarizer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    MatrixXd y_mat(y.size(), 1);
    y_mat.col(0) = y;
    return transform(y_mat);
}

Params LabelBinarizer::get_params() const {
    Params params;
    params["neg_label"] = std::to_string(neg_label_);
    params["pos_label"] = std::to_string(pos_label_);
    return params;
}

Estimator& LabelBinarizer::set_params(const Params& params) {
    neg_label_ = utils::get_param_int(params, "neg_label", neg_label_);
    pos_label_ = utils::get_param_int(params, "pos_label", pos_label_);
    return *this;
}

// MultiLabelBinarizer implementation

MultiLabelBinarizer::MultiLabelBinarizer(const std::vector<double>& classes, bool sparse_output)
    : fitted_(false), sparse_output_(sparse_output), classes_supplied_(!classes.empty()),
      supplied_classes_(classes) {
    std::set<double> seen;
    for (double label : supplied_classes_) {
        if (!seen.insert(label).second) {
            throw std::invalid_argument("classes contains duplicate labels");
        }
    }
}

Estimator& MultiLabelBinarizer::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    (void)y;

    std::vector<double> labels;
    if (classes_supplied_) {
        labels = supplied_classes_;
    } else {
        std::set<double> unique_labels;
        for (int i = 0; i < X.rows(); ++i) {
            for (int j = 0; j < X.cols(); ++j) {
                double label = X(i, j);
                if (std::isnan(label)) {
                    continue;
                }
                unique_labels.insert(label);
            }
        }
        if (unique_labels.empty()) {
            throw std::invalid_argument("MultiLabelBinarizer requires at least one label");
        }
        labels.assign(unique_labels.begin(), unique_labels.end());
    }
    classes_.resize(static_cast<int>(labels.size()));
    class_to_index_.clear();
    for (int idx = 0; idx < static_cast<int>(labels.size()); ++idx) {
        classes_(idx) = labels[static_cast<size_t>(idx)];
        class_to_index_[labels[static_cast<size_t>(idx)]] = idx;
    }
    fitted_ = true;
    return *this;
}

MatrixXd MultiLabelBinarizer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MultiLabelBinarizer must be fitted before transform");
    }
    if (X.cols() == 0) {
        throw std::invalid_argument("X must have at least one column");
    }
    int n_samples = X.rows();
    int n_classes = classes_.size();
    MatrixXd out = MatrixXd::Zero(n_samples, n_classes);

    for (int i = 0; i < n_samples; ++i) {
        for (int j = 0; j < X.cols(); ++j) {
            double label = X(i, j);
            if (std::isnan(label)) {
                continue;
            }
            auto it = class_to_index_.find(label);
            if (it == class_to_index_.end()) {
                throw std::invalid_argument("Unknown label");
            }
            out(i, it->second) = 1.0;
        }
    }
    return out;
}

MatrixXd MultiLabelBinarizer::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MultiLabelBinarizer must be fitted before inverse_transform");
    }
    if (X.cols() != classes_.size()) {
        throw std::invalid_argument("X must have the same number of columns as classes");
    }

    std::vector<std::vector<double>> labels;
    labels.reserve(X.rows());
    size_t max_count = 0;
    for (int i = 0; i < X.rows(); ++i) {
        std::vector<double> row_labels;
        for (int c = 0; c < X.cols(); ++c) {
            if (X(i, c) > 0.5) {
                row_labels.push_back(classes_(c));
            }
        }
        max_count = std::max(max_count, row_labels.size());
        labels.push_back(std::move(row_labels));
    }

    int out_cols = static_cast<int>(std::max<size_t>(1, max_count));
    MatrixXd out = MatrixXd::Constant(X.rows(), out_cols, -1.0);
    for (int i = 0; i < static_cast<int>(labels.size()); ++i) {
        for (int j = 0; j < static_cast<int>(labels[i].size()); ++j) {
            out(i, j) = labels[i][j];
        }
    }
    return out;
}

MatrixXd MultiLabelBinarizer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params MultiLabelBinarizer::get_params() const {
    return Params();
}

Estimator& MultiLabelBinarizer::set_params(const Params& params) {
    (void)params;
    return *this;
}

// KBinsDiscretizer implementation

namespace {

bool valid_quantile_method(const std::string& method) {
    static const std::vector<std::string> methods = {
        "inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf",
        "hazen", "weibull", "linear", "median_unbiased", "normal_unbiased"};
    return std::find(methods.begin(), methods.end(), method) != methods.end();
}

double lerp_numpy(double left, double right, double weight) {
    const double difference = right - left;
    double result = left + difference * weight;
    if (weight >= 0.5) {
        result = right - difference * (1.0 - weight);
    }
    return result;
}

double unweighted_percentile(const std::vector<double>& sorted, double percent, const std::string& method) {
    const int count = static_cast<int>(sorted.size());
    const double quantile = percent / 100.0;
    const double size = static_cast<double>(count);
    if (method == "inverted_cdf" || method == "closest_observation") {
        const double virtual_index = method == "inverted_cdf" ? size * quantile - 1.0 : size * quantile - 1.5;
        const double previous = std::floor(virtual_index);
        const double gamma = virtual_index - previous;
        const int floored = static_cast<int>(previous);
        int index = floored + 1;
        if (method == "inverted_cdf") {
            if (gamma == 0.0) {
                index = floored;
            }
        } else {
            const int parity = floored % 2;
            const bool odd = ((parity % 2) + 2) % 2 == 1;
            if (gamma == 0.0 && odd) {
                index = floored;
            }
        }
        if (index < 0) {
            index = 0;
        }
        if (index >= count) {
            index = count - 1;
        }
        return sorted[static_cast<size_t>(index)];
    }
    double virtual_index = 0.0;
    if (method == "averaged_inverted_cdf") {
        virtual_index = size * quantile - 1.0;
    } else if (method == "linear") {
        virtual_index = (size - 1.0) * quantile;
    } else if (method == "interpolated_inverted_cdf") {
        virtual_index = size * quantile - 1.0;
    } else if (method == "hazen") {
        virtual_index = size * quantile + (0.5 + quantile * (1.0 - 0.5 - 0.5)) - 1.0;
    } else if (method == "weibull") {
        virtual_index = size * quantile + (0.0 + quantile * (1.0 - 0.0 - 0.0)) - 1.0;
    } else if (method == "median_unbiased") {
        virtual_index = size * quantile + (1.0 / 3.0 + quantile * (1.0 - 1.0 / 3.0 - 1.0 / 3.0)) - 1.0;
    } else if (method == "normal_unbiased") {
        virtual_index = size * quantile + (3.0 / 8.0 + quantile * (1.0 - 3.0 / 8.0 - 3.0 / 8.0)) - 1.0;
    } else {
        throw std::invalid_argument("quantile_method is not supported");
    }
    if (virtual_index >= size - 1.0) {
        return sorted.back();
    }
    if (virtual_index < 0.0) {
        return sorted.front();
    }
    const int previous = static_cast<int>(std::floor(virtual_index));
    double gamma = virtual_index - static_cast<double>(previous);
    if (method == "averaged_inverted_cdf") {
        gamma = gamma == 0.0 ? 0.5 : 1.0;
    }
    const int next = std::min(previous + 1, count - 1);
    return lerp_numpy(sorted[static_cast<size_t>(previous)], sorted[static_cast<size_t>(next)], gamma);
}

double weighted_percentile(std::vector<double> values, std::vector<double> weights, double percent, bool average) {
    std::vector<int> order(values.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int left, int right) { return values[static_cast<size_t>(left)] < values[static_cast<size_t>(right)]; });
    std::vector<double> sorted_values(values.size());
    std::vector<double> sorted_weights(values.size());
    double total = 0.0;
    for (size_t index = 0; index < order.size(); ++index) {
        sorted_values[index] = values[static_cast<size_t>(order[index])];
        sorted_weights[index] = weights[static_cast<size_t>(order[index])];
        total += sorted_weights[index];
    }
    if (total == 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::vector<double> cdf(values.size());
    double running = 0.0;
    for (size_t index = 0; index < values.size(); ++index) {
        running += sorted_weights[index];
        cdf[index] = running;
    }
    double target = percent / 100.0 * total;
    if (target == 0.0) {
        target = std::nextafter(0.0, 1.0);
    }
    auto position = std::lower_bound(cdf.begin(), cdf.end(), target);
    int index = static_cast<int>(position - cdf.begin());
    const int last = static_cast<int>(values.size()) - 1;
    if (index > last) {
        index = last;
    }
    if (!average) {
        return sorted_values[static_cast<size_t>(index)];
    }
    const double fraction = cdf[static_cast<size_t>(index)] - target;
    if (fraction > std::numeric_limits<double>::epsilon()) {
        return sorted_values[static_cast<size_t>(index)];
    }
    int next = std::min(index + 1, last);
    if (sorted_weights[static_cast<size_t>(next)] == 0.0) {
        auto next_position = std::upper_bound(cdf.begin(), cdf.end(), cdf[static_cast<size_t>(index)]);
        next = static_cast<int>(next_position - cdf.begin());
        if (next > last) {
            next = index;
        }
    }
    return 0.5 * (sorted_values[static_cast<size_t>(index)] + sorted_values[static_cast<size_t>(next)]);
}

MatrixXd subsample_rows(const MatrixXd& X, const VectorXd& sample_weight, bool weighted, int subsample, int random_state) {
    QuantileStream stream(static_cast<uint32_t>(std::max(random_state, 0)));
    std::vector<int> indices(static_cast<size_t>(subsample));
    if (!weighted) {
        for (int row = 0; row < subsample; ++row) {
            indices[static_cast<size_t>(row)] = static_cast<int>(stream.randint(static_cast<uint32_t>(X.rows())));
        }
    } else {
        std::vector<double> cdf(static_cast<size_t>(X.rows()));
        double total = 0.0;
        for (int row = 0; row < X.rows(); ++row) {
            total += sample_weight(row);
            cdf[static_cast<size_t>(row)] = total;
        }
        for (double& value : cdf) {
            value /= total;
        }
        for (int row = 0; row < subsample; ++row) {
            const double draw = stream.random();
            auto position = std::upper_bound(cdf.begin(), cdf.end(), draw);
            int index = static_cast<int>(position - cdf.begin());
            if (index >= X.rows()) {
                index = static_cast<int>(X.rows()) - 1;
            }
            indices[static_cast<size_t>(row)] = index;
        }
    }
    MatrixXd sampled(subsample, X.cols());
    for (int row = 0; row < subsample; ++row) {
        sampled.row(row) = X.row(indices[static_cast<size_t>(row)]);
    }
    return sampled;
}

VectorXd kmeans_edges(const VectorXd& column, const std::vector<double>& weights, bool weighted, int bins, double lower, double upper) {
    std::vector<double> centers(static_cast<size_t>(bins));
    for (int bin = 0; bin < bins; ++bin) {
        const double left = lower + (upper - lower) * static_cast<double>(bin) / static_cast<double>(bins);
        const double right = lower + (upper - lower) * static_cast<double>(bin + 1) / static_cast<double>(bins);
        centers[static_cast<size_t>(bin)] = 0.5 * (left + right);
    }
    std::vector<int> labels(static_cast<size_t>(column.size()));
    for (int iteration = 0; iteration < 300; ++iteration) {
        for (int row = 0; row < column.size(); ++row) {
            int best = 0;
            double best_distance = std::abs(column(row) - centers[0]);
            for (int bin = 1; bin < bins; ++bin) {
                const double distance = std::abs(column(row) - centers[static_cast<size_t>(bin)]);
                if (distance < best_distance) {
                    best = bin;
                    best_distance = distance;
                }
            }
            labels[static_cast<size_t>(row)] = best;
        }
        std::vector<double> next = centers;
        double shift = 0.0;
        for (int bin = 0; bin < bins; ++bin) {
            double weight_sum = 0.0;
            double value_sum = 0.0;
            for (int row = 0; row < column.size(); ++row) {
                if (labels[static_cast<size_t>(row)] != bin) {
                    continue;
                }
                const double weight = weighted ? weights[static_cast<size_t>(row)] : 1.0;
                weight_sum += weight;
                value_sum += weight * column(row);
            }
            if (weight_sum > 0.0) {
                next[static_cast<size_t>(bin)] = value_sum / weight_sum;
            }
            const double delta = next[static_cast<size_t>(bin)] - centers[static_cast<size_t>(bin)];
            shift += delta * delta;
        }
        centers.swap(next);
        if (shift <= 1e-4) {
            break;
        }
    }
    std::sort(centers.begin(), centers.end());
    VectorXd edges(bins + 1);
    edges(0) = lower;
    edges(bins) = upper;
    for (int bin = 0; bin < bins - 1; ++bin) {
        edges(bin + 1) = 0.5 * (centers[static_cast<size_t>(bin)] + centers[static_cast<size_t>(bin + 1)]);
    }
    return edges;
}

VectorXd drop_narrow_bins(const VectorXd& edges) {
    std::vector<double> kept;
    kept.push_back(edges(0));
    for (int index = 1; index < edges.size(); ++index) {
        if (edges(index) - edges(index - 1) > 1e-8) {
            kept.push_back(edges(index));
        }
    }
    VectorXd result(static_cast<int>(kept.size()));
    for (size_t index = 0; index < kept.size(); ++index) {
        result(static_cast<int>(index)) = kept[index];
    }
    return result;
}

int bin_index(const VectorXd& edges, double value, int bins) {
    if (edges.size() <= 2) {
        return 0;
    }
    const double* interior = edges.data() + 1;
    const int interior_count = static_cast<int>(edges.size()) - 2;
    const double* end = interior + interior_count;
    const double* position = std::upper_bound(interior, end, value);
    int index = static_cast<int>(position - interior);
    if (index < 0) {
        index = 0;
    }
    if (index >= bins) {
        index = bins - 1;
    }
    return index;
}

}

KBinsDiscretizer::KBinsDiscretizer(int n_bins, const std::string& encode, const std::string& strategy,
                                   const std::string& quantile_method, int subsample, int random_state,
                                   const std::vector<int>& n_bins_per_feature)
    : n_bins_(n_bins), n_bins_requested_(n_bins_per_feature), encode_(encode), strategy_(strategy),
      quantile_method_(quantile_method), subsample_(subsample), random_state_(random_state), fitted_(false),
      n_features_(0), output_dim_(0) {}

Estimator& KBinsDiscretizer::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd(), false);
}

Estimator& KBinsDiscretizer::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool weighted) {
    validation::check_X(X);
    (void)y;
    if (encode_ != "ordinal" && encode_ != "onehot" && encode_ != "onehot-dense") {
        throw std::invalid_argument("encode must be 'ordinal', 'onehot', or 'onehot-dense'");
    }
    if (strategy_ != "uniform" && strategy_ != "quantile" && strategy_ != "kmeans") {
        throw std::invalid_argument("strategy must be 'uniform', 'quantile', or 'kmeans'");
    }
    if (!valid_quantile_method(quantile_method_)) {
        throw std::invalid_argument("quantile_method is not supported");
    }
    if (subsample_ == 0 || subsample_ < -1) {
        throw std::invalid_argument("subsample must be a positive integer or None");
    }
    if (weighted && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    if (weighted && (sample_weight.array() < 0.0).any()) {
        throw std::invalid_argument("sample_weight must be non-negative");
    }
    MatrixXd data = X;
    bool use_weights = weighted;
    VectorXd weights = sample_weight;
    if (subsample_ > 0 && X.rows() > subsample_) {
        data = subsample_rows(X, sample_weight, weighted, subsample_, random_state_);
        use_weights = false;
    }
    if (strategy_ == "quantile" && use_weights && quantile_method_ != "inverted_cdf" &&
        quantile_method_ != "averaged_inverted_cdf") {
        throw std::invalid_argument("quantile_method must be inverted_cdf or averaged_inverted_cdf when sample_weight is set");
    }
    n_features_ = static_cast<int>(data.cols());
    std::vector<int> requested(static_cast<size_t>(n_features_), n_bins_);
    if (!n_bins_requested_.empty()) {
        if (static_cast<int>(n_bins_requested_.size()) != n_features_) {
            throw std::invalid_argument("n_bins must be a scalar or array of shape (n_features,)");
        }
        requested = n_bins_requested_;
    }
    for (int bins : requested) {
        if (bins < 2) {
            throw std::invalid_argument("n_bins must be at least 2");
        }
    }
    bin_edges_.assign(static_cast<size_t>(n_features_), VectorXd());
    n_bins_per_feature_.assign(static_cast<size_t>(n_features_), 0);
    std::vector<double> weight_values;
    if (use_weights) {
        weight_values.assign(weights.data(), weights.data() + weights.size());
    }
    for (int feature = 0; feature < n_features_; ++feature) {
        std::vector<int> active;
        for (int row = 0; row < data.rows(); ++row) {
            if (!use_weights || weights(row) != 0.0 || strategy_ == "quantile") {
                if (strategy_ == "quantile" || !use_weights || weights(row) != 0.0) {
                    active.push_back(row);
                }
            }
        }
        if (active.empty()) {
            throw std::invalid_argument("sample_weight leaves no observations");
        }
        double lower = data(active.front(), feature);
        double upper = lower;
        for (int row : active) {
            lower = std::min(lower, data(row, feature));
            upper = std::max(upper, data(row, feature));
        }
        const int bins = requested[static_cast<size_t>(feature)];
        if (lower == upper) {
            n_bins_per_feature_[static_cast<size_t>(feature)] = 1;
            VectorXd edges(2);
            edges(0) = -std::numeric_limits<double>::infinity();
            edges(1) = std::numeric_limits<double>::infinity();
            bin_edges_[static_cast<size_t>(feature)] = edges;
            continue;
        }
        VectorXd edges(bins + 1);
        if (strategy_ == "uniform") {
            for (int edge = 0; edge <= bins; ++edge) {
                edges(edge) = lower + (upper - lower) * static_cast<double>(edge) / static_cast<double>(bins);
            }
        } else if (strategy_ == "quantile") {
            std::vector<double> column;
            std::vector<double> column_weights;
            column.reserve(static_cast<size_t>(data.rows()));
            for (int row = 0; row < data.rows(); ++row) {
                column.push_back(data(row, feature));
                if (use_weights) {
                    column_weights.push_back(weights(row));
                }
            }
            if (!use_weights) {
                std::sort(column.begin(), column.end());
            }
            for (int edge = 0; edge <= bins; ++edge) {
                const double percent = 100.0 * static_cast<double>(edge) / static_cast<double>(bins);
                if (use_weights) {
                    edges(edge) = weighted_percentile(column, column_weights, percent, quantile_method_ == "averaged_inverted_cdf");
                } else {
                    edges(edge) = unweighted_percentile(column, percent, quantile_method_);
                }
            }
            edges = drop_narrow_bins(edges);
        } else {
            std::vector<double> column_weights;
            if (use_weights) {
                column_weights.assign(weights.data(), weights.data() + weights.size());
            }
            edges = kmeans_edges(data.col(feature), column_weights, use_weights, bins, lower, upper);
            edges = drop_narrow_bins(edges);
        }
        n_bins_per_feature_[static_cast<size_t>(feature)] = static_cast<int>(edges.size()) - 1;
        bin_edges_[static_cast<size_t>(feature)] = edges;
    }
    output_dim_ = 0;
    if (encode_ == "ordinal") {
        output_dim_ = n_features_;
    } else {
        for (int bins : n_bins_per_feature_) {
            output_dim_ += bins;
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd KBinsDiscretizer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("KBinsDiscretizer must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    int n_samples = X.rows();
    if (encode_ == "ordinal") {
        MatrixXd out(n_samples, n_features_);
        for (int i = 0; i < n_samples; ++i) {
            for (int j = 0; j < n_features_; ++j) {
                out(i, j) = static_cast<double>(bin_index(bin_edges_[static_cast<size_t>(j)], X(i, j), n_bins_per_feature_[static_cast<size_t>(j)]));
            }
        }
        return out;
    }

    MatrixXd out = MatrixXd::Zero(n_samples, output_dim_);
    for (int i = 0; i < n_samples; ++i) {
        int offset = 0;
        for (int j = 0; j < n_features_; ++j) {
            const int bins = n_bins_per_feature_[static_cast<size_t>(j)];
            const int bin = bin_index(bin_edges_[static_cast<size_t>(j)], X(i, j), bins);
            out(i, offset + bin) = 1.0;
            offset += bins;
        }
    }
    return out;
}

MatrixXd KBinsDiscretizer::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("KBinsDiscretizer must be fitted before inverse_transform");
    }

    int n_samples = X.rows();
    MatrixXd out(n_samples, n_features_);

    if (encode_ == "ordinal") {
        if (X.cols() != n_features_) {
            throw std::invalid_argument("X must have the same number of features as training data");
        }
        for (int i = 0; i < n_samples; ++i) {
            for (int j = 0; j < n_features_; ++j) {
                const VectorXd& edges = bin_edges_[static_cast<size_t>(j)];
                const int bins = n_bins_per_feature_[static_cast<size_t>(j)];
                int bin = static_cast<int>(std::round(X(i, j)));
                bin = std::max(0, std::min(bins - 1, bin));
                if (edges.size() > bin + 1) {
                    out(i, j) = 0.5 * (edges(bin) + edges(bin + 1));
                } else {
                    out(i, j) = edges(0);
                }
            }
        }
        return out;
    }

    if (X.cols() != output_dim_) {
        throw std::invalid_argument("X must have the same number of features as transformed data");
    }
    for (int i = 0; i < n_samples; ++i) {
        int offset = 0;
        for (int j = 0; j < n_features_; ++j) {
            const int bins = n_bins_per_feature_[static_cast<size_t>(j)];
            Eigen::Index max_idx = 0;
            X.row(i).segment(offset, bins).maxCoeff(&max_idx);
            int bin = static_cast<int>(max_idx);
            const VectorXd& edges = bin_edges_[static_cast<size_t>(j)];
            if (edges.size() > bin + 1) {
                out(i, j) = 0.5 * (edges(bin) + edges(bin + 1));
            } else {
                out(i, j) = edges(0);
            }
            offset += bins;
        }
    }
    return out;
}

MatrixXd KBinsDiscretizer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params KBinsDiscretizer::get_params() const {
    Params params;
    params["n_bins"] = std::to_string(n_bins_);
    params["encode"] = encode_;
    params["strategy"] = strategy_;
    return params;
}

Estimator& KBinsDiscretizer::set_params(const Params& params) {
    n_bins_ = utils::get_param_int(params, "n_bins", n_bins_);
    encode_ = utils::get_param_string(params, "encode", encode_);
    strategy_ = utils::get_param_string(params, "strategy", strategy_);
    return *this;
}

// QuantileTransformer implementation

QuantileTransformer::QuantileTransformer(int n_quantiles, const std::string& output_distribution,
                                           int random_state, int subsample, bool ignore_implicit_zeros)
    : n_quantiles_(n_quantiles),
      requested_quantiles_(n_quantiles),
      output_distribution_(output_distribution),
      random_state_(random_state),
      subsample_(subsample),
      ignore_implicit_zeros_(ignore_implicit_zeros),
      fitted_(false),
      n_features_(0) {}

Estimator& QuantileTransformer::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    (void)y;
    if (requested_quantiles_ <= 0) {
        throw std::invalid_argument("n_quantiles must be positive");
    }
    if (output_distribution_ != "uniform" && output_distribution_ != "normal") {
        throw std::invalid_argument("output_distribution must be 'uniform' or 'normal'");
    }
    if (subsample_ > 0 && requested_quantiles_ > subsample_) {
        throw std::invalid_argument("n_quantiles cannot be greater than subsample");
    }

    n_features_ = X.cols();
    int n_samples = X.rows();
    n_quantiles_ = std::max(1, std::min(requested_quantiles_, n_samples));
    std::vector<int> rows(static_cast<size_t>(n_samples));
    std::iota(rows.begin(), rows.end(), 0);
    if (subsample_ > 0 && subsample_ < n_samples) {
        uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
        QuantileStream rng(seed);
        numpy_shuffle(rows, rng);
        rows.resize(static_cast<size_t>(subsample_));
    }

    quantiles_.clear();
    quantiles_.resize(n_features_);

    for (int j = 0; j < n_features_; ++j) {
        std::vector<double> values(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            values[i] = X(rows[i], j);
        }
        std::sort(values.begin(), values.end());
        VectorXd qvals(n_quantiles_);
        for (int k = 0; k < n_quantiles_; ++k) {
            double q = (n_quantiles_ == 1) ? 0.0 : static_cast<double>(k) / (n_quantiles_ - 1);
            qvals(k) = compute_quantile(values, q);
        }
        quantiles_[j] = qvals;
    }

    fitted_ = true;
    return *this;
}

MatrixXd QuantileTransformer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("QuantileTransformer must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    MatrixXd out(X.rows(), X.cols());
    for (int i = 0; i < X.rows(); ++i) {
        for (int j = 0; j < n_features_; ++j) {
            const VectorXd& qvals = quantiles_[j];
            int n_q = qvals.size();
            double value = X(i, j);
            double position = 0.0;

            if (n_q == 1) {
                position = 0.0;
            } else if (value <= qvals(0)) {
                position = 0.0;
            } else if (value >= qvals(n_q - 1)) {
                position = 1.0;
            } else {
                const double* data = qvals.data();
                auto it = std::upper_bound(data, data + n_q, value);
                int idx = static_cast<int>(it - data) - 1;
                idx = std::max(0, std::min(n_q - 2, idx));
                double left = qvals(idx);
                double right = qvals(idx + 1);
                double t = (right - left) > kEps ? (value - left) / (right - left) : 0.0;
                position = (static_cast<double>(idx) + t) / (n_q - 1);
            }

            if (output_distribution_ == "uniform") {
                out(i, j) = position;
            } else {
                double clipped = std::min(1.0 - 1e-6, std::max(1e-6, position));
                out(i, j) = inverse_normal_cdf(clipped);
            }
        }
    }
    return out;
}

MatrixXd QuantileTransformer::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("QuantileTransformer must be fitted before inverse_transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    MatrixXd out(X.rows(), X.cols());
    for (int i = 0; i < X.rows(); ++i) {
        for (int j = 0; j < n_features_; ++j) {
            const VectorXd& qvals = quantiles_[j];
            int n_q = qvals.size();
            double u = X(i, j);
            if (output_distribution_ == "normal") {
                u = normal_cdf(u);
            }
            u = std::min(1.0, std::max(0.0, u));

            if (n_q == 1) {
                out(i, j) = qvals(0);
            } else {
                double pos = u * (n_q - 1);
                int idx = static_cast<int>(std::floor(pos));
                idx = std::max(0, std::min(n_q - 2, idx));
                double t = pos - idx;
                out(i, j) = qvals(idx) * (1.0 - t) + qvals(idx + 1) * t;
            }
        }
    }
    return out;
}

MatrixXd QuantileTransformer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params QuantileTransformer::get_params() const {
    Params params;
    params["n_quantiles"] = std::to_string(requested_quantiles_);
    params["output_distribution"] = output_distribution_;
    params["subsample"] = std::to_string(subsample_);
    params["random_state"] = std::to_string(random_state_);
    params["ignore_implicit_zeros"] = ignore_implicit_zeros_ ? "true" : "false";
    return params;
}

Estimator& QuantileTransformer::set_params(const Params& params) {
    requested_quantiles_ = utils::get_param_int(params, "n_quantiles", requested_quantiles_);
    n_quantiles_ = requested_quantiles_;
    output_distribution_ = utils::get_param_string(params, "output_distribution", output_distribution_);
    subsample_ = utils::get_param_int(params, "subsample", subsample_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    ignore_implicit_zeros_ = utils::get_param_bool(params, "ignore_implicit_zeros", ignore_implicit_zeros_);
    return *this;
}

// PowerTransformer implementation

PowerTransformer::PowerTransformer(const std::string& method, bool standardize)
    : method_(method),
      standardize_(standardize),
      fitted_(false) {}

Estimator& PowerTransformer::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    (void)y;
    if (method_ != "yeo-johnson" && method_ != "box-cox") {
        throw std::invalid_argument("method must be 'yeo-johnson' or 'box-cox'");
    }

    int n_features = X.cols();
    lambdas_.resize(n_features);
    mean_.resize(n_features);
    scale_.resize(n_features);

    for (int j = 0; j < n_features; ++j) {
        VectorXd col = X.col(j);
        if (method_ == "box-cox") {
            for (int i = 0; i < col.size(); ++i) {
                if (col(i) <= 0.0) {
                    throw std::invalid_argument("Box-Cox requires all features to be positive");
                }
            }
        }

        double best_lambda = 1.0;
        double best_ll = -std::numeric_limits<double>::infinity();
        for (int step = 0; step <= 40; ++step) {
            double lambda = -2.0 + 0.1 * step;
            double sum_log = 0.0;
            VectorXd transformed(col.size());
            for (int i = 0; i < col.size(); ++i) {
                double x = col(i);
                if (method_ == "yeo-johnson") {
                    transformed(i) = yeo_johnson_transform(x, lambda);
                    sum_log += (x >= 0.0 ? 1.0 : -1.0) * std::log(std::abs(x) + 1.0);
                } else {
                    transformed(i) = box_cox_transform(x, lambda);
                    sum_log += std::log(x);
                }
            }
            double mean = transformed.mean();
            double var = (transformed.array() - mean).square().sum() / transformed.size();
            if (var < kEps) {
                var = kEps;
            }
            double loglik = -0.5 * transformed.size() * std::log(var) + (lambda - 1.0) * sum_log;
            if (loglik > best_ll) {
                best_ll = loglik;
                best_lambda = lambda;
            }
        }

        lambdas_(j) = best_lambda;

        VectorXd transformed(col.size());
        for (int i = 0; i < col.size(); ++i) {
            double x = col(i);
            transformed(i) = (method_ == "yeo-johnson")
                ? yeo_johnson_transform(x, best_lambda)
                : box_cox_transform(x, best_lambda);
        }
        mean_(j) = transformed.mean();
        double var = (transformed.array() - mean_(j)).square().sum() / transformed.size();
        scale_(j) = std::sqrt(std::max(var, kEps));
        if (!standardize_) {
            mean_(j) = 0.0;
            scale_(j) = 1.0;
        }
    }

    fitted_ = true;
    return *this;
}

MatrixXd PowerTransformer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PowerTransformer must be fitted before transform");
    }
    if (X.cols() != lambdas_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    MatrixXd out(X.rows(), X.cols());
    for (int i = 0; i < X.rows(); ++i) {
        for (int j = 0; j < X.cols(); ++j) {
            double x = X(i, j);
            if (method_ == "box-cox" && x <= 0.0) {
                throw std::invalid_argument("Box-Cox requires all features to be positive");
            }
            double y = (method_ == "yeo-johnson")
                ? yeo_johnson_transform(x, lambdas_(j))
                : box_cox_transform(x, lambdas_(j));
            out(i, j) = (y - mean_(j)) / scale_(j);
        }
    }
    return out;
}

MatrixXd PowerTransformer::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PowerTransformer must be fitted before inverse_transform");
    }
    if (X.cols() != lambdas_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    MatrixXd out(X.rows(), X.cols());
    for (int i = 0; i < X.rows(); ++i) {
        for (int j = 0; j < X.cols(); ++j) {
            double y = X(i, j) * scale_(j) + mean_(j);
            double x = (method_ == "yeo-johnson")
                ? yeo_johnson_inverse(y, lambdas_(j))
                : box_cox_inverse(y, lambdas_(j));
            out(i, j) = x;
        }
    }
    return out;
}

MatrixXd PowerTransformer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params PowerTransformer::get_params() const {
    Params params;
    params["method"] = method_;
    params["standardize"] = standardize_ ? "true" : "false";
    return params;
}

Estimator& PowerTransformer::set_params(const Params& params) {
    method_ = utils::get_param_string(params, "method", method_);
    standardize_ = utils::get_param_bool(params, "standardize", standardize_);
    return *this;
}

namespace {

bool matrices_close(const MatrixXd& left, const MatrixXd& right) {
    if (left.rows() != right.rows() || left.cols() != right.cols()) {
        return false;
    }
    for (int row = 0; row < left.rows(); ++row) {
        for (int column = 0; column < left.cols(); ++column) {
            const double a = left(row, column);
            const double b = right(row, column);
            if (std::isnan(a) || std::isnan(b)) {
                return false;
            }
            if (std::abs(a - b) > 1e-9 + 1e-7 * std::abs(b)) {
                return false;
            }
        }
    }
    return true;
}

bool matrix_has_nan(const MatrixXd& X) {
    for (int row = 0; row < X.rows(); ++row) {
        for (int column = 0; column < X.cols(); ++column) {
            if (std::isnan(X(row, column))) {
                return true;
            }
        }
    }
    return false;
}

void throw_spline_nan() {
    throw std::invalid_argument(
        "Input X contains NaN values and `SplineTransformer` is configured to error in this case "
        "(handle_missing='error'). To avoid this error, set handle_missing='zeros' to encode missing "
        "values as splines with value 0 or ensure no missing values in X.");
}

int bspline_span(const VectorXd& knots, int degree, double x, bool extrapolate, bool left_side, bool& out_of_bounds) {
    const int n_basis = static_cast<int>(knots.size()) - degree - 1;
    const double left_edge = knots(degree);
    const double right_edge = knots(n_basis);
    out_of_bounds = false;
    if (x < left_edge) {
        out_of_bounds = !extrapolate;
        return degree;
    }
    if (x > right_edge) {
        out_of_bounds = !extrapolate;
        return n_basis - 1;
    }
    if (left_side && x > left_edge) {
        int low = degree;
        int high = n_basis - 1;
        while (low < high) {
            const int mid = (low + high + 1) / 2;
            if (knots(mid) < x) {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        return low;
    }
    if (x == right_edge) {
        return n_basis - 1;
    }
    int low = degree;
    int high = n_basis - 1;
    while (low < high) {
        const int mid = (low + high + 1) / 2;
        if (knots(mid) <= x) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    return low;
}

std::vector<double> bspline_values(const VectorXd& knots, int degree, double x, bool extrapolate, bool left_side) {
    const int n_basis = static_cast<int>(knots.size()) - degree - 1;
    std::vector<double> basis(static_cast<size_t>(std::max(n_basis, 0)), 0.0);
    if (n_basis <= 0) {
        return basis;
    }
    if (std::isnan(x)) {
        std::fill(basis.begin(), basis.end(), std::numeric_limits<double>::quiet_NaN());
        return basis;
    }
    bool out_of_bounds = false;
    int span = bspline_span(knots, degree, x, extrapolate, left_side, out_of_bounds);
    if (out_of_bounds) {
        std::fill(basis.begin(), basis.end(), std::numeric_limits<double>::quiet_NaN());
        return basis;
    }
    span = std::max(degree, std::min(span, n_basis - 1));
    std::vector<double> values(static_cast<size_t>(degree + 1), 0.0);
    std::vector<double> left(static_cast<size_t>(degree + 1), 0.0);
    std::vector<double> right(static_cast<size_t>(degree + 1), 0.0);
    values[0] = 1.0;
    for (int j = 1; j <= degree; ++j) {
        left[static_cast<size_t>(j)] = x - knots(span + 1 - j);
        right[static_cast<size_t>(j)] = knots(span + j) - x;
        double saved = 0.0;
        for (int r = 0; r < j; ++r) {
            const double denom = right[static_cast<size_t>(r + 1)] + left[static_cast<size_t>(j - r)];
            const double temp = denom != 0.0 ? values[static_cast<size_t>(r)] / denom : 0.0;
            values[static_cast<size_t>(r)] = saved + right[static_cast<size_t>(r + 1)] * temp;
            saved = left[static_cast<size_t>(j - r)] * temp;
        }
        values[static_cast<size_t>(j)] = saved;
    }
    const int first = span - degree;
    for (int j = 0; j <= degree; ++j) {
        const int index = first + j;
        if (index >= 0 && index < n_basis) {
            basis[static_cast<size_t>(index)] = values[static_cast<size_t>(j)];
        }
    }
    return basis;
}

std::vector<double> bspline_derivative(const VectorXd& knots, int degree, double x, bool left_side) {
    const int n_basis = static_cast<int>(knots.size()) - degree - 1;
    std::vector<double> derivative(static_cast<size_t>(std::max(n_basis, 0)), 0.0);
    if (degree <= 0 || n_basis <= 0) {
        return derivative;
    }
    const std::vector<double> lower = bspline_values(knots, degree - 1, x, true, left_side);
    for (int index = 0; index < n_basis; ++index) {
        const double left_gap = knots(index + degree) - knots(index);
        const double right_gap = knots(index + degree + 1) - knots(index + 1);
        const double left_term = left_gap != 0.0 ? lower[static_cast<size_t>(index)] / left_gap : 0.0;
        const double right_term = right_gap != 0.0 ? lower[static_cast<size_t>(index + 1)] / right_gap : 0.0;
        derivative[static_cast<size_t>(index)] = static_cast<double>(degree) * (left_term - right_term);
    }
    return derivative;
}

double positive_modulo(double value, double period) {
    double wrapped = std::fmod(value, period);
    if (wrapped < 0.0) {
        wrapped += period;
    }
    return wrapped;
}

std::vector<double> periodic_basis(const VectorXd& knots, int degree, int n_splines, double x) {
    const int n_basis = static_cast<int>(knots.size()) - degree - 1;
    const double left = knots(degree);
    const double right = knots(n_basis);
    double position = x;
    bool extrapolate = false;
    if (right - left > 0.0) {
        position = left + positive_modulo(x - left, right - left);
    } else {
        position = 0.0;
        extrapolate = true;
    }
    const std::vector<double> full = bspline_values(knots, degree, position, extrapolate, false);
    std::vector<double> combined(static_cast<size_t>(n_splines), 0.0);
    for (int index = 0; index < n_splines; ++index) {
        combined[static_cast<size_t>(index)] = full[static_cast<size_t>(index)];
        if (index < degree) {
            combined[static_cast<size_t>(index)] += full[static_cast<size_t>(n_splines + index)];
        }
    }
    return combined;
}

VectorXd extend_knots(const VectorXd& base, int degree, bool periodic) {
    const int n_base = static_cast<int>(base.size());
    VectorXd knots(n_base + 2 * degree);
    if (periodic) {
        const double period = base(n_base - 1) - base(0);
        for (int index = 0; index < degree; ++index) {
            const int source = n_base - (degree + 1) + index;
            knots(index) = base(source) - period;
        }
        for (int index = 0; index < n_base; ++index) {
            knots(degree + index) = base(index);
        }
        for (int index = 0; index < degree; ++index) {
            knots(degree + n_base + index) = base(1 + index) + period;
        }
        return knots;
    }
    const double dist_min = base(1) - base(0);
    const double dist_max = base(n_base - 1) - base(n_base - 2);
    for (int index = 0; index < degree; ++index) {
        knots(index) = base(0) - static_cast<double>(degree - index) * dist_min;
    }
    for (int index = 0; index < n_base; ++index) {
        knots(degree + index) = base(index);
    }
    for (int index = 0; index < degree; ++index) {
        knots(degree + n_base + index) = base(n_base - 1) + static_cast<double>(index + 1) * dist_max;
    }
    return knots;
}

double weighted_percentile(const std::vector<double>& values, const std::vector<double>& weights, double percentile) {
    const int n_values = static_cast<int>(values.size());
    if (n_values == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::vector<int> order(static_cast<size_t>(n_values));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int left, int right) {
        const bool left_nan = std::isnan(values[static_cast<size_t>(left)]);
        const bool right_nan = std::isnan(values[static_cast<size_t>(right)]);
        if (left_nan != right_nan) {
            return !left_nan && right_nan;
        }
        if (left_nan) {
            return false;
        }
        return values[static_cast<size_t>(left)] < values[static_cast<size_t>(right)];
    });
    std::vector<double> cdf(static_cast<size_t>(n_values), 0.0);
    double accumulated = 0.0;
    for (int index = 0; index < n_values; ++index) {
        const int source = order[static_cast<size_t>(index)];
        double weight = weights[static_cast<size_t>(source)];
        if (std::isnan(values[static_cast<size_t>(source)])) {
            weight = 0.0;
        }
        accumulated += weight;
        cdf[static_cast<size_t>(index)] = accumulated;
    }
    double adjusted = percentile / 100.0 * cdf.back();
    if (adjusted == 0.0) {
        adjusted = std::nextafter(0.0, 1.0);
    }
    const auto it = std::lower_bound(cdf.begin(), cdf.end(), adjusted);
    int index = static_cast<int>(it - cdf.begin());
    if (index >= n_values) {
        index = n_values - 1;
    }
    return values[static_cast<size_t>(order[static_cast<size_t>(index)])];
}

} // namespace

// FunctionTransformer implementation

FunctionTransformer::FunctionTransformer(const std::string& func, const std::string& inverse_func, bool validate,
                                         bool accept_sparse, bool check_inverse, const std::string& feature_names_out,
                                         const KwArgs& kw_args, const KwArgs& inv_kw_args)
    : func_(func),
      inverse_func_(inverse_func),
      validate_(validate),
      accept_sparse_(accept_sparse),
      check_inverse_(check_inverse),
      feature_names_out_(feature_names_out),
      kw_args_(kw_args),
      inv_kw_args_(inv_kw_args),
      fitted_(false) {
    if (feature_names_out_ == "none" || feature_names_out_ == "None") {
        feature_names_out_.clear();
    }
    validate_parameters();
}

void FunctionTransformer::validate_parameters() const {
    if (!feature_names_out_.empty() && feature_names_out_ != "one-to-one" && feature_names_out_ != "callable") {
        throw std::invalid_argument(
            "feature_names_out must be '', 'one-to-one', or a callable");
    }
    if (feature_names_out_ == "callable" && !feature_names_fn_) {
        throw std::invalid_argument("feature_names_out callable is not set");
    }
}

void FunctionTransformer::set_func(TransformFn func) {
    if (!func) {
        throw std::invalid_argument("func callable is empty");
    }
    func_fn_ = std::move(func);
    use_func_fn_ = true;
}

void FunctionTransformer::set_inverse_func(TransformFn inverse_func) {
    if (!inverse_func) {
        throw std::invalid_argument("inverse_func callable is empty");
    }
    inverse_fn_ = std::move(inverse_func);
    use_inverse_fn_ = true;
}

void FunctionTransformer::set_feature_names_out_fn(FeatureNamesFn feature_names_out) {
    if (!feature_names_out) {
        throw std::invalid_argument("feature_names_out callable is empty");
    }
    feature_names_fn_ = std::move(feature_names_out);
    feature_names_out_ = "callable";
}

void FunctionTransformer::set_kw_args(const KwArgs& kw_args) { kw_args_ = kw_args; }

void FunctionTransformer::set_inv_kw_args(const KwArgs& inv_kw_args) { inv_kw_args_ = inv_kw_args; }

void FunctionTransformer::set_feature_names_in(const std::vector<std::string>& names) { feature_names_in_ = names; }

MatrixXd FunctionTransformer::apply_forward(const MatrixXd& X) const {
    if (use_func_fn_) {
        return func_fn_(X, kw_args_);
    }
    if (!kw_args_.empty()) {
        throw std::runtime_error("builtin FunctionTransformer func does not accept kw_args");
    }
    return apply_function(X, func_);
}

MatrixXd FunctionTransformer::apply_inverse(const MatrixXd& X) const {
    if (!use_inverse_fn_ && (inverse_func_.empty() || inverse_func_ == "none")) {
        throw std::runtime_error("FunctionTransformer inverse_func is None");
    }
    if (use_inverse_fn_) {
        return inverse_fn_(X, inv_kw_args_);
    }
    if (!inv_kw_args_.empty()) {
        throw std::runtime_error("builtin FunctionTransformer inverse_func does not accept inv_kw_args");
    }
    return apply_function(X, inverse_func_);
}

Estimator& FunctionTransformer::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validate_parameters();
    if (validate_) {
        validation::check_X(X);
    }
    n_features_in_ = static_cast<int>(X.cols());
    if (check_inverse_) {
        const int step = std::max(1, static_cast<int>(X.rows()) / 100);
        const int n_rows = X.rows() == 0 ? 0 : (static_cast<int>(X.rows()) - 1) / step + 1;
        MatrixXd subset(n_rows, X.cols());
        int slot = 0;
        for (int row = 0; row < X.rows(); row += step) {
            subset.row(slot++) = X.row(row);
        }
        const MatrixXd round_trip = apply_inverse(apply_forward(subset));
        if (!matrices_close(subset, round_trip)) {
            throw std::runtime_error(
                "The provided functions are not strictly inverse of each other. If you are sure you want to "
                "proceed regardless, set 'check_inverse=False'.");
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd FunctionTransformer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FunctionTransformer must be fitted before transform");
    }
    if (validate_) {
        validation::check_X(X);
        if (X.cols() != n_features_in_) {
            throw std::invalid_argument(
                "X has " + std::to_string(X.cols()) + " features, but FunctionTransformer is expecting " +
                std::to_string(n_features_in_) + " features as input.");
        }
    }
    return apply_forward(X);
}

MatrixXd FunctionTransformer::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FunctionTransformer must be fitted before inverse_transform");
    }
    if (validate_) {
        validation::check_X(X);
    }
    return apply_inverse(X);
}

MatrixXd FunctionTransformer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params FunctionTransformer::get_params() const {
    Params params;
    params["func"] = use_func_fn_ ? "callable" : func_;
    params["inverse_func"] = use_inverse_fn_ ? "callable" : inverse_func_;
    params["validate"] = validate_ ? "true" : "false";
    params["accept_sparse"] = accept_sparse_ ? "true" : "false";
    params["check_inverse"] = check_inverse_ ? "true" : "false";
    params["feature_names_out"] = feature_names_out_.empty() ? "none" : feature_names_out_;
    params["kw_args"] = std::to_string(kw_args_.size());
    params["inv_kw_args"] = std::to_string(inv_kw_args_.size());
    return params;
}

Estimator& FunctionTransformer::set_params(const Params& params) {
    if (params.count("func")) {
        func_ = params.at("func");
        use_func_fn_ = false;
        func_fn_ = nullptr;
    }
    if (params.count("inverse_func")) {
        inverse_func_ = params.at("inverse_func");
        use_inverse_fn_ = false;
        inverse_fn_ = nullptr;
    }
    validate_ = utils::get_param_bool(params, "validate", validate_);
    accept_sparse_ = utils::get_param_bool(params, "accept_sparse", accept_sparse_);
    check_inverse_ = utils::get_param_bool(params, "check_inverse", check_inverse_);
    if (params.count("feature_names_out")) {
        feature_names_out_ = params.at("feature_names_out");
        if (feature_names_out_ == "none" || feature_names_out_ == "None") {
            feature_names_out_.clear();
        }
        if (feature_names_out_ != "callable") {
            feature_names_fn_ = nullptr;
        }
    }
    validate_parameters();
    return *this;
}

std::vector<std::string> FunctionTransformer::get_feature_names_out(
    const std::vector<std::string>& input_features) const {
    if (feature_names_out_.empty()) {
        throw std::runtime_error("get_feature_names_out is not available when feature_names_out is None");
    }
    std::vector<std::string> names = input_features;
    if (names.empty()) {
        if (!feature_names_in_.empty()) {
            names = feature_names_in_;
        } else {
            if (n_features_in_ <= 0) {
                throw std::runtime_error("FunctionTransformer has no feature names yet");
            }
            names.resize(static_cast<size_t>(n_features_in_));
            for (int column = 0; column < n_features_in_; ++column) {
                names[static_cast<size_t>(column)] = "x" + std::to_string(column);
            }
        }
    } else if (!feature_names_in_.empty() && names != feature_names_in_) {
        throw std::invalid_argument("input_features is not equal to feature_names_in_");
    }
    if (feature_names_out_ == "one-to-one") {
        return names;
    }
    if (!feature_names_fn_) {
        throw std::invalid_argument("feature_names_out callable is not set");
    }
    return feature_names_fn_(names);
}

// SplineTransformer implementation

void SplineTransformer::configure(int n_knots, int degree, bool include_bias, const std::string& knots,
                                  const std::string& extrapolation, const std::string& order,
                                  const std::string& handle_missing, bool sparse_output, bool knots_are_array,
                                  const MatrixXd& knot_positions) {
    n_knots_ = n_knots;
    degree_ = degree;
    include_bias_ = include_bias;
    knots_ = knots;
    extrapolation_ = extrapolation;
    order_ = order;
    handle_missing_ = handle_missing;
    sparse_output_ = sparse_output;
    knots_are_array_ = knots_are_array;
    knot_positions_ = knot_positions;
    fitted_ = false;
    n_features_ = 0;
    n_base_knots_ = 0;
    n_splines_ = 0;
    output_dim_ = 0;
    validate_parameters();
}

void SplineTransformer::validate_parameters() const {
    if (n_knots_ < 2) {
        throw std::invalid_argument(
            "The 'n_knots' parameter of SplineTransformer must be an int in the range [2, inf).");
    }
    if (degree_ < 0) {
        throw std::invalid_argument(
            "The 'degree' parameter of SplineTransformer must be an int in the range [0, inf).");
    }
    if (!knots_are_array_ && knots_ != "uniform" && knots_ != "quantile") {
        throw std::invalid_argument("knots must be 'uniform', 'quantile', or an array of knot positions");
    }
    if (extrapolation_ != "error" && extrapolation_ != "constant" && extrapolation_ != "linear" &&
        extrapolation_ != "continue" && extrapolation_ != "periodic") {
        throw std::invalid_argument(
            "extrapolation must be one of 'error', 'constant', 'linear', 'continue', 'periodic'");
    }
    if (order_ != "C" && order_ != "F") {
        throw std::invalid_argument("order must be 'C' or 'F'");
    }
    if (handle_missing_ != "error" && handle_missing_ != "zeros") {
        throw std::invalid_argument("handle_missing must be 'error' or 'zeros'");
    }
}

SplineTransformer::SplineTransformer(int n_knots, int degree, bool include_bias, const std::string& knots,
                                     const std::string& extrapolation, const std::string& order,
                                     const std::string& handle_missing, bool sparse_output) {
    configure(n_knots, degree, include_bias, knots, extrapolation, order, handle_missing, sparse_output, false,
              MatrixXd());
}

SplineTransformer::SplineTransformer(int n_knots, int degree, bool include_bias, const MatrixXd& knot_positions,
                                     const std::string& extrapolation, const std::string& order,
                                     const std::string& handle_missing, bool sparse_output) {
    configure(n_knots, degree, include_bias, "array", extrapolation, order, handle_missing, sparse_output, true,
              knot_positions);
}

void SplineTransformer::set_knot_positions(const MatrixXd& knot_positions) {
    knot_positions_ = knot_positions;
    knots_are_array_ = true;
    knots_ = "array";
    fitted_ = false;
}

Estimator& SplineTransformer::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& SplineTransformer::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    (void)y;
    validate_parameters();
    if (X.rows() < 2) {
        throw std::invalid_argument(
            "Found array with " + std::to_string(X.rows()) + " sample(s) (shape=(" + std::to_string(X.rows()) +
            ", " + std::to_string(X.cols()) + ")) while a minimum of 2 is required.");
    }
    if (handle_missing_ == "error" && matrix_has_nan(X)) {
        throw_spline_nan();
    }
    const bool weighted = sample_weight.size() != 0;
    if (weighted) {
        if (sample_weight.size() != X.rows()) {
            throw std::invalid_argument(
                "sample_weight.shape == (" + std::to_string(sample_weight.size()) + ",), expected (" +
                std::to_string(X.rows()) + ",)!");
        }
        bool any_nonzero = false;
        for (int row = 0; row < sample_weight.size(); ++row) {
            if (!std::isfinite(sample_weight(row))) {
                throw std::invalid_argument("sample_weight must be finite");
            }
            if (sample_weight(row) != 0.0) {
                any_nonzero = true;
            }
        }
        if (!any_nonzero) {
            throw std::invalid_argument("Sample weights must contain at least one non-zero number.");
        }
    }

    n_features_ = static_cast<int>(X.cols());
    MatrixXd base;
    if (knots_are_array_) {
        if (knot_positions_.rows() < 2) {
            throw std::invalid_argument("Number of knots, knots.shape[0], must be >= 2.");
        }
        if (knot_positions_.cols() != n_features_) {
            throw std::invalid_argument("knots.shape[1] == n_features is violated.");
        }
        for (int column = 0; column < knot_positions_.cols(); ++column) {
            for (int row = 1; row < knot_positions_.rows(); ++row) {
                if (!(knot_positions_(row, column) > knot_positions_(row - 1, column))) {
                    throw std::invalid_argument("knots must be sorted without duplicates.");
                }
            }
        }
        base = knot_positions_;
    } else {
        base = MatrixXd::Zero(n_knots_, n_features_);
        if (knots_ == "quantile") {
            for (int column = 0; column < n_features_; ++column) {
                if (weighted) {
                    std::vector<double> values(static_cast<size_t>(X.rows()));
                    std::vector<double> weights(static_cast<size_t>(X.rows()));
                    for (int row = 0; row < X.rows(); ++row) {
                        values[static_cast<size_t>(row)] = X(row, column);
                        weights[static_cast<size_t>(row)] = sample_weight(row);
                    }
                    for (int knot = 0; knot < n_knots_; ++knot) {
                        const double percentile = 100.0 * static_cast<double>(knot) / static_cast<double>(n_knots_ - 1);
                        base(knot, column) = weighted_percentile(values, weights, percentile);
                    }
                } else {
                    std::vector<double> finite;
                    finite.reserve(static_cast<size_t>(X.rows()));
                    for (int row = 0; row < X.rows(); ++row) {
                        if (!std::isnan(X(row, column))) {
                            finite.push_back(X(row, column));
                        }
                    }
                    std::sort(finite.begin(), finite.end());
                    for (int knot = 0; knot < n_knots_; ++knot) {
                        const double quantile = static_cast<double>(knot) / static_cast<double>(n_knots_ - 1);
                        base(knot, column) = finite.empty()
                                                 ? std::numeric_limits<double>::quiet_NaN()
                                                 : compute_quantile(finite, quantile);
                    }
                }
            }
        } else {
            for (int column = 0; column < n_features_; ++column) {
                bool any = false;
                double lowest = 0.0;
                double highest = 0.0;
                for (int row = 0; row < X.rows(); ++row) {
                    if (weighted && !(sample_weight(row) > 0.0)) {
                        continue;
                    }
                    const double value = X(row, column);
                    if (std::isnan(value)) {
                        continue;
                    }
                    if (!any) {
                        lowest = highest = value;
                        any = true;
                    } else {
                        lowest = std::min(lowest, value);
                        highest = std::max(highest, value);
                    }
                }
                if (any) {
                    for (int knot = 0; knot < n_knots_; ++knot) {
                        base(knot, column) =
                            lowest + (highest - lowest) * static_cast<double>(knot) / static_cast<double>(n_knots_ - 1);
                    }
                }
            }
        }
    }

    n_base_knots_ = static_cast<int>(base.rows());
    const bool periodic = extrapolation_ == "periodic";
    if (periodic && n_base_knots_ <= degree_) {
        throw std::invalid_argument(
            "Periodic splines require degree < n_knots. Got n_knots=" + std::to_string(n_base_knots_) +
            " and degree=" + std::to_string(degree_) + ".");
    }
    n_splines_ = periodic ? n_base_knots_ - 1 : n_base_knots_ + degree_ - 1;
    const int kept = include_bias_ ? n_splines_ : std::max(n_splines_ - 1, 0);
    output_dim_ = n_features_ * kept;
    knot_vectors_.assign(static_cast<size_t>(n_features_), VectorXd());
    greville_.assign(static_cast<size_t>(n_features_), VectorXd());
    for (int column = 0; column < n_features_; ++column) {
        VectorXd column_knots(n_base_knots_);
        for (int knot = 0; knot < n_base_knots_; ++knot) {
            column_knots(knot) = base(knot, column);
        }
        const VectorXd extended = extend_knots(column_knots, degree_, periodic);
        knot_vectors_[static_cast<size_t>(column)] = extended;
        VectorXd greville(kept);
        for (int basis = 0; basis < kept; ++basis) {
            if (degree_ == 0) {
                greville(basis) = extended(basis);
                continue;
            }
            double sum = 0.0;
            for (int offset = 1; offset <= degree_; ++offset) {
                sum += extended(basis + offset);
            }
            greville(basis) = sum / static_cast<double>(degree_);
        }
        greville_[static_cast<size_t>(column)] = greville;
    }
    fitted_ = true;
    return *this;
}

MatrixXd SplineTransformer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SplineTransformer must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    if (handle_missing_ == "error" && matrix_has_nan(X)) {
        throw_spline_nan();
    }
    const int kept = include_bias_ ? n_splines_ : std::max(n_splines_ - 1, 0);
    MatrixXd out = MatrixXd::Zero(X.rows(), output_dim_);
    const bool periodic = extrapolation_ == "periodic";
    const bool constant = extrapolation_ == "constant";
    const bool linear = extrapolation_ == "linear";
    const bool continue_outside = extrapolation_ == "continue";
    const bool error_outside = extrapolation_ == "error";
    int linear_degree = degree_;
    if (linear && linear_degree <= 1) {
        ++linear_degree;
    }
    for (int column = 0; column < n_features_; ++column) {
        const VectorXd& knots = knot_vectors_[static_cast<size_t>(column)];
        const int n_basis = static_cast<int>(knots.size()) - degree_ - 1;
        const double xmin = knots(degree_);
        const double xmax = knots(n_basis);
        std::vector<double> value_min;
        std::vector<double> value_max;
        std::vector<double> slope_min;
        std::vector<double> slope_max;
        if (constant || linear) {
            value_min = bspline_values(knots, degree_, xmin, false, false);
            value_max = bspline_values(knots, degree_, xmax, false, true);
            if (linear) {
                slope_min = bspline_derivative(knots, degree_, xmin, false);
                slope_max = bspline_derivative(knots, degree_, xmax, true);
            }
        }
        for (int row = 0; row < X.rows(); ++row) {
            const double x = X(row, column);
            std::vector<double> basis(static_cast<size_t>(std::max(n_splines_, 0)), 0.0);
            if (!std::isnan(x)) {
                if (periodic) {
                    basis = periodic_basis(knots, degree_, n_splines_, x);
                } else if (continue_outside || error_outside) {
                    basis = bspline_values(knots, degree_, x, continue_outside, false);
                    if (error_outside) {
                        for (double value : basis) {
                            if (std::isnan(value)) {
                                throw std::invalid_argument("`X` contains values beyond the limits of the knots.");
                            }
                        }
                    }
                } else if (x >= xmin && x <= xmax) {
                    basis = bspline_values(knots, degree_, x, false, false);
                } else if (constant) {
                    if (x < xmin) {
                        for (int index = 0; index < degree_ && index < n_splines_; ++index) {
                            basis[static_cast<size_t>(index)] = value_min[static_cast<size_t>(index)];
                        }
                    } else {
                        for (int index = 0; index < degree_ && index < n_splines_; ++index) {
                            const int slot = n_splines_ - 1 - index;
                            basis[static_cast<size_t>(slot)] = value_max[static_cast<size_t>(slot)];
                        }
                    }
                } else if (x < xmin) {
                    for (int index = 0; index < linear_degree && index < n_splines_; ++index) {
                        basis[static_cast<size_t>(index)] =
                            value_min[static_cast<size_t>(index)] + (x - xmin) * slope_min[static_cast<size_t>(index)];
                    }
                } else {
                    for (int index = 0; index < linear_degree && index < n_splines_; ++index) {
                        const int slot = n_splines_ - 1 - index;
                        basis[static_cast<size_t>(slot)] =
                            value_max[static_cast<size_t>(slot)] + (x - xmax) * slope_max[static_cast<size_t>(slot)];
                    }
                }
            }
            const int offset = column * kept;
            for (int index = 0; index < kept; ++index) {
                out(row, offset + index) = basis[static_cast<size_t>(index)];
            }
        }
    }
    return out;
}

MatrixXd SplineTransformer::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SplineTransformer must be fitted before inverse_transform");
    }
    const int kept = include_bias_ ? n_splines_ : std::max(n_splines_ - 1, 0);
    if (X.cols() != output_dim_) {
        throw std::invalid_argument("X must have the same number of features as transformed data");
    }
    MatrixXd out = MatrixXd::Zero(X.rows(), n_features_);
    if (kept == 0) {
        return out;
    }
    for (int row = 0; row < X.rows(); ++row) {
        for (int column = 0; column < n_features_; ++column) {
            const VectorXd& greville = greville_[static_cast<size_t>(column)];
            const int offset = column * kept;
            double weight_sum = 0.0;
            double value_sum = 0.0;
            double greville_sum = 0.0;
            for (int basis = 0; basis < kept; ++basis) {
                const double weight = X(row, offset + basis);
                weight_sum += weight;
                value_sum += weight * greville(basis);
                greville_sum += greville(basis);
            }
            if (weight_sum <= kEps) {
                out(row, column) = greville_sum / static_cast<double>(kept);
            } else {
                out(row, column) = value_sum / weight_sum;
            }
        }
    }
    return out;
}

MatrixXd SplineTransformer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    return fit_transform(X, y, VectorXd());
}

MatrixXd SplineTransformer::fit_transform(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    fit(X, y, sample_weight);
    return transform(X);
}

Params SplineTransformer::get_params() const {
    Params params;
    params["n_knots"] = std::to_string(n_knots_);
    params["degree"] = std::to_string(degree_);
    params["knots"] = knots_;
    params["extrapolation"] = extrapolation_;
    params["include_bias"] = include_bias_ ? "true" : "false";
    params["order"] = order_;
    params["handle_missing"] = handle_missing_;
    params["sparse_output"] = sparse_output_ ? "true" : "false";
    return params;
}

Estimator& SplineTransformer::set_params(const Params& params) {
    n_knots_ = utils::get_param_int(params, "n_knots", n_knots_);
    degree_ = utils::get_param_int(params, "degree", degree_);
    include_bias_ = utils::get_param_bool(params, "include_bias", include_bias_);
    if (params.count("knots")) {
        knots_ = params.at("knots");
        if (knots_ != "array") {
            knots_are_array_ = false;
        }
    }
    extrapolation_ = utils::get_param_string(params, "extrapolation", extrapolation_);
    order_ = utils::get_param_string(params, "order", order_);
    handle_missing_ = utils::get_param_string(params, "handle_missing", handle_missing_);
    sparse_output_ = utils::get_param_bool(params, "sparse_output", sparse_output_);
    validate_parameters();
    return *this;
}


} // namespace preprocessing
} // namespace ingenuityml
