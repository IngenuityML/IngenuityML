#include "ingenuityml/preprocessing.hpp"
#include "ingenuityml/base.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cmath>
#include <map>
#include <set>
#include <limits>
#include <functional>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <optional>

namespace ingenuityml {
namespace preprocessing {

// StandardScaler implementation
StandardScaler::StandardScaler(bool with_mean, bool with_std)
    : mean_(), scale_(), center_(), var_(), n_samples_seen_(0), fitted_(false),
      with_mean_(with_mean), with_std_(with_std) {}

Estimator& StandardScaler::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& StandardScaler::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    fitted_ = false;
    n_samples_seen_ = 0;
    return partial_fit(X, y, sample_weight);
}

Estimator& StandardScaler::partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    (void)y;
    validation::check_X(X);
    const Eigen::Index n = X.rows();
    const Eigen::Index p = X.cols();
    if (sample_weight.size() != 0 && sample_weight.size() != n) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    VectorXd batch_mean(p);
    VectorXd batch_var = VectorXd::Zero(p);
    double batch_count = static_cast<double>(n);
    if (sample_weight.size() == 0) {
        for (Eigen::Index j = 0; j < p; ++j) {
            batch_mean(j) = X.col(j).mean();
        }
        if (with_std_) {
            for (Eigen::Index i = 0; i < n; ++i) {
                for (Eigen::Index j = 0; j < p; ++j) {
                    double diff = X(i, j) - batch_mean(j);
                    batch_var(j) += diff * diff;
                }
            }
            batch_var /= batch_count;
        }
    } else {
        batch_count = 0.0;
        VectorXd weighted_sum = VectorXd::Zero(p);
        for (Eigen::Index i = 0; i < n; ++i) {
            double weight = sample_weight(i);
            if (weight < 0.0) {
                throw std::invalid_argument("sample_weight must be non-negative");
            }
            batch_count += weight;
            weighted_sum += weight * X.row(i).transpose();
        }
        if (!(batch_count > 0.0)) {
            throw std::invalid_argument("sample_weight must contain a positive value");
        }
        batch_mean = weighted_sum / batch_count;
        if (with_std_) {
            VectorXd correction = VectorXd::Zero(p);
            for (Eigen::Index i = 0; i < n; ++i) {
                double weight = sample_weight(i);
                VectorXd diff = X.row(i).transpose() - batch_mean;
                correction += weight * diff;
                batch_var += weight * diff.array().square().matrix();
            }
            batch_var -= correction.array().square().matrix() / batch_count;
            batch_var /= batch_count;
        }
    }
    if (!fitted_ || n_samples_seen_ == 0) {
        center_ = batch_mean;
        var_ = batch_var;
        n_samples_seen_ = batch_count;
    } else {
        if (p != center_.size()) {
            throw std::invalid_argument("X must have the same number of features as training data");
        }
        double seen = n_samples_seen_;
        double batch = batch_count;
        double total = seen + batch;
        VectorXd mean_diff = center_ - batch_mean;
        if (with_std_) {
            var_ = ((seen * var_ + batch * batch_var
                    + (seen * batch / total) * mean_diff.array().square().matrix()) / total).eval();
        }
        center_ = ((seen * center_ + batch * batch_mean) / total).eval();
        n_samples_seen_ += batch_count;
    }
    mean_ = with_mean_ ? center_ : VectorXd::Zero(p);
    scale_ = VectorXd::Ones(p);
    if (with_std_) {
        for (Eigen::Index j = 0; j < p; ++j) {
            scale_(j) = std::sqrt(std::max(0.0, var_(j)));
            if (scale_(j) == 0.0) {
                scale_(j) = 1.0;
            }
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd StandardScaler::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("StandardScaler must be fitted before transform");
    }
    
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    MatrixXd X_scaled = X;
    
    if (with_mean_) {
        X_scaled.rowwise() -= mean_.transpose();
    }
    
    if (with_std_) {
        X_scaled.array().rowwise() /= scale_.transpose().array();
    }
    
    return X_scaled;
}

MatrixXd StandardScaler::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("StandardScaler must be fitted before inverse_transform");
    }
    
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    MatrixXd X_original = X;
    
    if (with_std_) {
        X_original.array().rowwise() *= scale_.transpose().array();
    }
    
    if (with_mean_) {
        X_original.rowwise() += mean_.transpose();
    }
    
    return X_original;
}

MatrixXd StandardScaler::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params StandardScaler::get_params() const {
    return {
        {"with_mean", with_mean_ ? "true" : "false"},
        {"with_std", with_std_ ? "true" : "false"}
    };
}

Estimator& StandardScaler::set_params(const Params& params) {
    with_mean_ = utils::get_param_bool(params, "with_mean", with_mean_);
    with_std_ = utils::get_param_bool(params, "with_std", with_std_);
    return *this;
}

bool StandardScaler::is_fitted() const {
    return fitted_;
}

void StandardScaler::save(const std::string& filepath) const {
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&with_mean_), sizeof(with_mean_));
    ofs.write(reinterpret_cast<const char*>(&with_std_), sizeof(with_std_));
    int mean_size = mean_.size();
    ofs.write(reinterpret_cast<const char*>(&mean_size), sizeof(mean_size));
    if (mean_size > 0) {
        ofs.write(reinterpret_cast<const char*>(mean_.data()), mean_size * sizeof(double));
    }
    int scale_size = scale_.size();
    ofs.write(reinterpret_cast<const char*>(&scale_size), sizeof(scale_size));
    if (scale_size > 0) {
        ofs.write(reinterpret_cast<const char*>(scale_.data()), scale_size * sizeof(double));
    }
    ofs.write(reinterpret_cast<const char*>(&n_samples_seen_), sizeof(n_samples_seen_));
    int center_size = static_cast<int>(center_.size());
    ofs.write(reinterpret_cast<const char*>(&center_size), sizeof(center_size));
    if (center_size > 0) {
        ofs.write(reinterpret_cast<const char*>(center_.data()), center_size * sizeof(double));
    }
    int var_size = static_cast<int>(var_.size());
    ofs.write(reinterpret_cast<const char*>(&var_size), sizeof(var_size));
    if (var_size > 0) {
        ofs.write(reinterpret_cast<const char*>(var_.data()), var_size * sizeof(double));
    }
}

void StandardScaler::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&with_mean_), sizeof(with_mean_));
    ifs.read(reinterpret_cast<char*>(&with_std_), sizeof(with_std_));
    int mean_size = 0;
    ifs.read(reinterpret_cast<char*>(&mean_size), sizeof(mean_size));
    if (mean_size > 0) {
        mean_.resize(mean_size);
        ifs.read(reinterpret_cast<char*>(mean_.data()), mean_size * sizeof(double));
    } else {
        mean_.resize(0);
    }
    int scale_size = 0;
    ifs.read(reinterpret_cast<char*>(&scale_size), sizeof(scale_size));
    if (scale_size > 0) {
        scale_.resize(scale_size);
        ifs.read(reinterpret_cast<char*>(scale_.data()), scale_size * sizeof(double));
    } else {
        scale_.resize(0);
    }
    if (ifs.peek() == EOF) {
        n_samples_seen_ = fitted_ ? std::max(mean_size, 1) : 0;
        center_ = with_mean_ ? mean_ : mean_;
        var_ = scale_.array().square();
        return;
    }
    ifs.read(reinterpret_cast<char*>(&n_samples_seen_), sizeof(n_samples_seen_));
    int center_size = 0;
    ifs.read(reinterpret_cast<char*>(&center_size), sizeof(center_size));
    if (center_size > 0) {
        center_.resize(center_size);
        ifs.read(reinterpret_cast<char*>(center_.data()), center_size * sizeof(double));
    }
    int var_size = 0;
    ifs.read(reinterpret_cast<char*>(&var_size), sizeof(var_size));
    if (var_size > 0) {
        var_.resize(var_size);
        ifs.read(reinterpret_cast<char*>(var_.data()), var_size * sizeof(double));
    }
}

// MinMaxScaler implementation
MinMaxScaler::MinMaxScaler(double feature_range_min, double feature_range_max, bool clip)
    : data_min_(), data_max_(), scale_(), min_(), fitted_(false),
      feature_range_min_(feature_range_min), feature_range_max_(feature_range_max), clip_(clip) {}

Estimator& MinMaxScaler::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    fitted_ = false;
    return partial_fit(X, y);
}

Estimator& MinMaxScaler::partial_fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    const Eigen::Index p = X.cols();
    VectorXd batch_min(p);
    VectorXd batch_max(p);
    for (Eigen::Index j = 0; j < p; ++j) {
        batch_min(j) = X.col(j).minCoeff();
        batch_max(j) = X.col(j).maxCoeff();
    }
    if (!fitted_) {
        data_min_ = batch_min;
        data_max_ = batch_max;
    } else {
        if (p != data_min_.size()) {
            throw std::invalid_argument("X must have the same number of features as training data");
        }
        data_min_ = data_min_.cwiseMin(batch_min);
        data_max_ = data_max_.cwiseMax(batch_max);
    }
    const int n_features = static_cast<int>(X.cols());
    scale_ = VectorXd::Ones(n_features);
    min_ = VectorXd::Zero(n_features);
    for (int j = 0; j < n_features; ++j) {
        double data_range = data_max_(j) - data_min_(j);
        if (data_range > 0) {
            scale_(j) = (feature_range_max_ - feature_range_min_) / data_range;
            min_(j) = feature_range_min_ - data_min_(j) * scale_(j);
        } else {
            scale_(j) = 1.0;
            min_(j) = feature_range_min_;
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd MinMaxScaler::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MinMaxScaler must be fitted before transform");
    }
    
    if (X.cols() != data_min_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    MatrixXd X_scaled = X;
    X_scaled.array().rowwise() *= scale_.transpose().array();
    X_scaled.rowwise() += min_.transpose();
    if (clip_) {
        X_scaled = X_scaled.cwiseMax(feature_range_min_).cwiseMin(feature_range_max_);
    }
    return X_scaled;
}

MatrixXd MinMaxScaler::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MinMaxScaler must be fitted before inverse_transform");
    }
    
    if (X.cols() != data_min_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    
    MatrixXd X_original = X;
    X_original.rowwise() -= min_.transpose();
    X_original.array().rowwise() /= scale_.transpose().array();
    
    return X_original;
}

MatrixXd MinMaxScaler::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params MinMaxScaler::get_params() const {
    return {
        {"feature_range_min", std::to_string(feature_range_min_)},
        {"feature_range_max", std::to_string(feature_range_max_)}
    };
}

Estimator& MinMaxScaler::set_params(const Params& params) {
    feature_range_min_ = utils::get_param_double(params, "feature_range_min", feature_range_min_);
    feature_range_max_ = utils::get_param_double(params, "feature_range_max", feature_range_max_);
    return *this;
}

bool MinMaxScaler::is_fitted() const {
    return fitted_;
}

// LabelEncoder implementation
LabelEncoder::LabelEncoder() : fitted_(false), n_classes_(0) {}

Estimator& LabelEncoder::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    
    std::set<double> unique_labels;
    for (int i = 0; i < y.size(); ++i) {
        unique_labels.insert(y(i));
    }
    
    n_classes_ = unique_labels.size();
    label_to_index_.clear();
    index_to_label_.clear();
    
    int index = 0;
    for (double label : unique_labels) {
        label_to_index_[label] = index;
        index_to_label_[index] = label;
        index++;
    }
    
    fitted_ = true;
    return *this;
}

VectorXi LabelEncoder::transform(const VectorXd& y) const {
    if (!fitted_) {
        throw std::runtime_error("LabelEncoder must be fitted before transform");
    }
    
    VectorXi encoded(y.size());
    for (int i = 0; i < y.size(); ++i) {
        auto it = label_to_index_.find(y(i));
        if (it != label_to_index_.end()) {
            encoded(i) = it->second;
        } else {
            throw std::invalid_argument("Unknown label: " + std::to_string(y(i)));
        }
    }
    
    return encoded;
}

VectorXd LabelEncoder::inverse_transform(const VectorXi& y) const {
    if (!fitted_) {
        throw std::runtime_error("LabelEncoder must be fitted before inverse_transform");
    }
    
    VectorXd decoded(y.size());
    for (int i = 0; i < y.size(); ++i) {
        auto it = index_to_label_.find(y(i));
        if (it != index_to_label_.end()) {
            decoded(i) = it->second;
        } else {
            throw std::invalid_argument("Unknown index: " + std::to_string(y(i)));
        }
    }
    
    return decoded;
}

MatrixXd LabelEncoder::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LabelEncoder must be fitted before transform");
    }
    
    // For matrix input, assume we want to transform the first column
    VectorXd first_col = X.col(0);
    VectorXi encoded = transform(first_col);
    
    MatrixXd result(X.rows(), X.cols());
    result.col(0) = encoded.cast<double>();
    result.rightCols(X.cols() - 1) = X.rightCols(X.cols() - 1);
    
    return result;
}

MatrixXd LabelEncoder::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("LabelEncoder must be fitted before inverse_transform");
    }
    
    // For matrix input, assume we want to inverse transform the first column
    VectorXi first_col = X.col(0).cast<int>();
    VectorXd decoded = inverse_transform(first_col);
    
    MatrixXd result(X.rows(), X.cols());
    result.col(0) = decoded;
    result.rightCols(X.cols() - 1) = X.rightCols(X.cols() - 1);
    
    return result;
}

MatrixXd LabelEncoder::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    VectorXi encoded = transform(y);
    MatrixXd result(encoded.size(), 1);
    result.col(0) = encoded.cast<double>();
    return result;
}

Params LabelEncoder::get_params() const {
    return {};
}

Estimator& LabelEncoder::set_params(const Params& params) {
    return *this;
}

bool LabelEncoder::is_fitted() const {
    return fitted_;
}

} // namespace preprocessing
} // namespace ingenuityml

// ---- RobustScaler implementation (in ingenuityml::preprocessing)
namespace ingenuityml {
namespace preprocessing {

static double _median(VectorXd v) {
    std::vector<double> s(v.data(), v.data() + v.size());
    std::nth_element(s.begin(), s.begin() + s.size()/2, s.end());
    if (s.size() % 2 == 1) return s[s.size()/2];
    auto max_it = std::max_element(s.begin(), s.begin() + s.size()/2);
    return (*max_it + s[s.size()/2]) / 2.0;
}

static double _norm_ppf(double probability) {
    const double a1 = -39.69683028665376;
    const double a2 = 220.9460984245205;
    const double a3 = -275.9285104469687;
    const double a4 = 138.3577518672690;
    const double a5 = -30.66479806614716;
    const double a6 = 2.506628277459239;
    const double b1 = -54.47609879822406;
    const double b2 = 161.5858368580409;
    const double b3 = -155.6989798598866;
    const double b4 = 66.80131188771972;
    const double b5 = -13.28068155288572;
    const double c1 = -0.007784894002430293;
    const double c2 = -0.3223964580411365;
    const double c3 = -2.400758277161838;
    const double c4 = -2.549732539343734;
    const double c5 = 4.374664141464968;
    const double c6 = 2.938163982698783;
    const double d1 = 0.007784695709041462;
    const double d2 = 0.3224671290700398;
    const double d3 = 2.445134137142996;
    const double d4 = 3.754408661907416;
    const double plow = 0.02425;
    if (probability < plow) {
        double q = std::sqrt(-2.0 * std::log(probability));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    if (probability > 1.0 - plow) {
        double q = std::sqrt(-2.0 * std::log(1.0 - probability));
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    double q = probability - 0.5;
    double r = q * q;
    return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
           (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
}

static double _quantile(VectorXd v, double q) {
    std::vector<double> s(v.data(), v.data() + v.size());
    std::sort(s.begin(), s.end());
    double pos = q * (s.size() - 1);
    size_t idx = static_cast<size_t>(pos);
    double frac = pos - idx;
    if (idx + 1 < s.size()) return s[idx] * (1 - frac) + s[idx + 1] * frac;
    return s[idx];
}

Estimator& RobustScaler::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    int n_features = X.cols();
    center_.resize(n_features);
    scale_.resize(n_features);
    for (int j = 0; j < n_features; ++j) {
        VectorXd col = X.col(j);
        if (quantile_min_ >= quantile_max_ || quantile_min_ <= 0.0 || quantile_max_ >= 100.0) {
            throw std::invalid_argument("quantile_range must lie inside (0, 100) with the lower end first");
        }
        double med = _median(col);
        double q1 = _quantile(col, quantile_min_ / 100.0);
        double q3 = _quantile(col, quantile_max_ / 100.0);
        double iqr = q3 - q1;
        if (iqr < 1e-12) iqr = 1.0;
        if (unit_variance_) {
            double adjust = _norm_ppf(quantile_max_ / 100.0) - _norm_ppf(quantile_min_ / 100.0);
            if (adjust != 0.0) iqr /= adjust;
        }
        center_(j) = med;
        scale_(j) = iqr;
    }
    fitted_ = true;
    return *this;
}

MatrixXd RobustScaler::transform(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("RobustScaler must be fitted before transform");
    if (X.cols() != center_.size()) throw std::invalid_argument("X must have same features as fit");
    MatrixXd Y = X;
    if (with_centering_) Y = Y.rowwise() - center_.transpose();
    if (with_scaling_) {
        for (int j = 0; j < Y.cols(); ++j) Y.col(j) = Y.col(j).array() / scale_(j);
    }
    return Y;
}

MatrixXd RobustScaler::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("RobustScaler must be fitted before inverse_transform");
    if (X.cols() != center_.size()) throw std::invalid_argument("X must have same features as fit");
    MatrixXd Y = X;
    if (with_scaling_) {
        for (int j = 0; j < Y.cols(); ++j) Y.col(j) = Y.col(j).array() * scale_(j);
    }
    if (with_centering_) Y = Y.rowwise() + center_.transpose();
    return Y;
}

MatrixXd RobustScaler::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params RobustScaler::get_params() const {
    return {
        {"with_centering", with_centering_ ? "true" : "false"},
        {"with_scaling", with_scaling_ ? "true" : "false"}
    };
}

Estimator& RobustScaler::set_params(const Params& params) {
    with_centering_ = utils::get_param_bool(params, "with_centering", with_centering_);
    with_scaling_ = utils::get_param_bool(params, "with_scaling", with_scaling_);
    return *this;
}

} // namespace preprocessing
} // namespace ingenuityml

// ---- OneHotEncoder and OrdinalEncoder implementation
namespace ingenuityml {
namespace preprocessing {
namespace {

bool category_less(double left, double right) {
    const bool left_nan = std::isnan(left);
    const bool right_nan = std::isnan(right);
    if (left_nan || right_nan) {
        return !left_nan && right_nan;
    }
    return left < right;
}

bool category_equal(double left, double right) {
    if (std::isnan(left) && std::isnan(right)) {
        return true;
    }
    return left == right;
}

std::string format_number(double value) {
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value > 0.0 ? "inf" : "-inf";
    }
    std::ostringstream stream;
    stream.setf(std::ios::fmtflags(0), std::ios::floatfield);
    stream << std::setprecision(16) << value;
    std::string text = stream.str();
    if (text.find('.') == std::string::npos && text.find('e') == std::string::npos &&
        text.find('E') == std::string::npos) {
        text += ".0";
    }
    return text;
}

std::string format_unknowns(std::vector<double> values) {
    std::sort(values.begin(), values.end(), category_less);
    values.erase(std::unique(values.begin(), values.end(), category_equal), values.end());
    std::ostringstream stream;
    stream << "[";
    for (size_t index = 0; index < values.size(); ++index) {
        if (index > 0) {
            stream << ", ";
        }
        stream << format_number(values[index]);
    }
    stream << "]";
    return stream.str();
}

int find_category(const std::vector<double>& categories, double value) {
    if (categories.empty()) {
        return -1;
    }
    if (std::isnan(value)) {
        return std::isnan(categories.back()) ? static_cast<int>(categories.size()) - 1 : -1;
    }
    const auto it = std::lower_bound(categories.begin(), categories.end(), value, category_less);
    if (it == categories.end() || std::isnan(*it) || *it != value) {
        return -1;
    }
    return static_cast<int>(it - categories.begin());
}

void validate_user_categories(const std::vector<double>& categories, int column) {
    for (size_t index = 0; index + 1 < categories.size(); ++index) {
        if (std::isnan(categories[index])) {
            throw std::invalid_argument(
                "Nan should be the last element in user provided categories, see categories in column #" +
                std::to_string(column));
        }
    }
    for (size_t index = 1; index < categories.size(); ++index) {
        if (std::isnan(categories[index])) {
            continue;
        }
        if (category_equal(categories[index], categories[index - 1])) {
            throw std::invalid_argument(
                "In column " + std::to_string(column) +
                ", the predefined categories contain duplicate elements.");
        }
        if (category_less(categories[index], categories[index - 1])) {
            throw std::invalid_argument("Unsorted categories are not supported for numerical categories");
        }
    }
}

void validate_min_frequency(double min_frequency, const std::string& name) {
    if (std::isnan(min_frequency)) {
        return;
    }
    const bool whole = std::isfinite(min_frequency) && min_frequency == std::trunc(min_frequency);
    if (whole && min_frequency >= 1.0) {
        return;
    }
    if (min_frequency > 0.0 && min_frequency < 1.0) {
        return;
    }
    throw std::invalid_argument(
        "The 'min_frequency' parameter of " + name +
        " must be an int in the range [1, inf) or a float in the range (0, 1) or None.");
}

void validate_max_categories(int max_categories, const std::string& name) {
    if (max_categories < 0 || max_categories >= 1) {
        return;
    }
    throw std::invalid_argument(
        "The 'max_categories' parameter of " + name +
        " must be an int in the range [1, inf) or None.");
}

bool infrequent_requested(double min_frequency, int max_categories) {
    return (max_categories >= 1) || !std::isnan(min_frequency);
}

struct InfrequentGroup {
    std::optional<std::vector<int>> indices;
    std::optional<std::vector<int>> mapping;
};

InfrequentGroup group_infrequent(const std::vector<int>& counts, int n_samples, double min_frequency,
                                 int max_categories) {
    const int n_categories = static_cast<int>(counts.size());
    std::vector<char> mask(static_cast<size_t>(n_categories), 0);
    if (!std::isnan(min_frequency)) {
        if (min_frequency >= 1.0) {
            for (int index = 0; index < n_categories; ++index) {
                if (static_cast<double>(counts[static_cast<size_t>(index)]) < min_frequency) {
                    mask[static_cast<size_t>(index)] = 1;
                }
            }
        } else {
            const double threshold = static_cast<double>(n_samples) * min_frequency;
            for (int index = 0; index < n_categories; ++index) {
                if (static_cast<double>(counts[static_cast<size_t>(index)]) < threshold) {
                    mask[static_cast<size_t>(index)] = 1;
                }
            }
        }
    }
    int n_infrequent = 0;
    for (char bit : mask) {
        n_infrequent += bit ? 1 : 0;
    }
    const int n_current = n_categories - n_infrequent + 1;
    if (max_categories >= 1 && max_categories < n_current) {
        const int frequent_keep = max_categories - 1;
        if (frequent_keep <= 0) {
            std::fill(mask.begin(), mask.end(), 1);
        } else {
            std::vector<int> order(static_cast<size_t>(n_categories));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
                const int left_count = counts[static_cast<size_t>(left)];
                const int right_count = counts[static_cast<size_t>(right)];
                if (left_count != right_count) {
                    return left_count < right_count;
                }
                return left < right;
            });
            const int n_small = n_categories - frequent_keep;
            for (int index = 0; index < n_small; ++index) {
                mask[static_cast<size_t>(order[static_cast<size_t>(index)])] = 1;
            }
        }
    }
    std::vector<int> indices;
    for (int index = 0; index < n_categories; ++index) {
        if (mask[static_cast<size_t>(index)]) {
            indices.push_back(index);
        }
    }
    if (indices.empty()) {
        return {};
    }
    const int n_frequent = n_categories - static_cast<int>(indices.size());
    std::vector<int> mapping(static_cast<size_t>(n_categories), 0);
    for (int index : indices) {
        mapping[static_cast<size_t>(index)] = n_frequent;
    }
    int frequent_code = 0;
    for (int index = 0; index < n_categories; ++index) {
        if (!mask[static_cast<size_t>(index)]) {
            mapping[static_cast<size_t>(index)] = frequent_code++;
        }
    }
    InfrequentGroup group;
    group.indices = std::move(indices);
    group.mapping = std::move(mapping);
    return group;
}

struct ColumnFit {
    std::vector<double> categories;
    std::vector<int> counts;
};

ColumnFit fit_column(const MatrixXd& X, int column, const std::vector<double>* user_categories,
                     bool error_on_unknown, const std::string& stage) {
    const int n_samples = static_cast<int>(X.rows());
    ColumnFit fitted;
    if (user_categories == nullptr) {
        std::vector<double> finite;
        finite.reserve(static_cast<size_t>(n_samples));
        int nan_count = 0;
        for (int row = 0; row < n_samples; ++row) {
            const double value = X(row, column);
            if (std::isnan(value)) {
                ++nan_count;
            } else {
                finite.push_back(value);
            }
        }
        std::sort(finite.begin(), finite.end());
        for (size_t index = 0; index < finite.size();) {
            const double value = finite[index];
            int count = 0;
            while (index < finite.size() && finite[index] == value) {
                ++count;
                ++index;
            }
            fitted.categories.push_back(value);
            fitted.counts.push_back(count);
        }
        if (nan_count > 0) {
            fitted.categories.push_back(std::numeric_limits<double>::quiet_NaN());
            fitted.counts.push_back(nan_count);
        }
        return fitted;
    }

    validate_user_categories(*user_categories, column);
    fitted.categories = *user_categories;
    fitted.counts.assign(user_categories->size(), 0);
    std::vector<double> unknown;
    for (int row = 0; row < n_samples; ++row) {
        const double value = X(row, column);
        const int code = find_category(fitted.categories, value);
        if (code >= 0) {
            ++fitted.counts[static_cast<size_t>(code)];
        } else {
            unknown.push_back(value);
        }
    }
    if (error_on_unknown && !unknown.empty()) {
        throw std::invalid_argument(
            "Found unknown categories " + format_unknowns(unknown) + " in column " +
            std::to_string(column) + " during " + stage);
    }
    return fitted;
}

std::string format_index_list(const std::vector<int>& indices) {
    std::ostringstream stream;
    stream << "[";
    for (size_t index = 0; index < indices.size(); ++index) {
        if (index > 0) {
            stream << ", ";
        }
        stream << indices[index];
    }
    stream << "]";
    return stream.str();
}

} // namespace

struct OneHotLabel {
    double value = 0.0;
    bool numeric = true;
};

OneHotEncoder::OneHotEncoder(const std::vector<std::vector<double>>& categories, const std::string& drop,
                             bool sparse_output, const std::string& handle_unknown, double min_frequency,
                             int max_categories, const std::string& feature_name_combiner,
                             const std::vector<double>& drop_values)
    : categories_param_(categories),
      categories_auto_(categories.empty()),
      sparse_output_(sparse_output),
      handle_unknown_(handle_unknown),
      min_frequency_(min_frequency),
      max_categories_(max_categories),
      feature_name_combiner_(feature_name_combiner),
      drop_values_(drop_values) {
    if (!drop_values_.empty()) {
        if (!drop.empty() && drop != "array") {
            throw std::invalid_argument(
                "drop array-like values were provided together with drop='" + drop + "'");
        }
        drop_ = "array";
    } else if (drop.empty() || drop == "none") {
        drop_.clear();
    } else {
        drop_ = drop;
    }
    validate_parameters();
}

void OneHotEncoder::validate_parameters() const {
    if (handle_unknown_ != "error" && handle_unknown_ != "ignore" &&
        handle_unknown_ != "infrequent_if_exist" && handle_unknown_ != "warn") {
        throw std::invalid_argument(
            "The 'handle_unknown' parameter of OneHotEncoder must be a str among "
            "{'error', 'ignore', 'infrequent_if_exist', 'warn'}.");
    }
    if (!drop_.empty() && drop_ != "first" && drop_ != "if_binary" && drop_ != "array") {
        throw std::invalid_argument("drop must be '', 'first', 'if_binary', or an array of categories");
    }
    if (drop_ == "array" && drop_values_.empty()) {
        throw std::invalid_argument("drop='array' requires drop_values with one category per feature");
    }
    if (feature_name_combiner_ != "concat" && feature_name_combiner_ != "callable") {
        throw std::invalid_argument("feature_name_combiner must be 'concat' or a callable");
    }
    if (feature_name_combiner_ == "callable" && !feature_name_combiner_fn_) {
        throw std::invalid_argument("feature_name_combiner callable is not set");
    }
    validate_min_frequency(min_frequency_, "OneHotEncoder");
    validate_max_categories(max_categories_, "OneHotEncoder");
}

void OneHotEncoder::set_feature_name_combiner(FeatureNameCombiner combiner) {
    if (!combiner) {
        throw std::invalid_argument("feature_name_combiner callable is empty");
    }
    feature_name_combiner_fn_ = std::move(combiner);
    feature_name_combiner_ = "callable";
}

void OneHotEncoder::set_feature_names_in(const std::vector<std::string>& names) {
    feature_names_in_ = names;
}

std::string OneHotEncoder::combine_feature_name(const std::string& feature, const std::string& category) const {
    if (feature_name_combiner_fn_) {
        return feature_name_combiner_fn_(feature, category);
    }
    return feature + "_" + category;
}

namespace {

std::vector<OneHotLabel> one_hot_transformed_labels(
    const std::vector<double>& categories, const std::optional<std::vector<int>>& mapping, bool has_drop,
    int drop_index, bool remove_dropped) {
    std::vector<OneHotLabel> labels;
    labels.reserve(categories.size() + 1);
    if (mapping) {
        int max_code = 0;
        for (int code : *mapping) {
            max_code = std::max(max_code, code);
        }
        for (size_t index = 0; index < categories.size(); ++index) {
            if ((*mapping)[index] < max_code) {
                labels.push_back(OneHotLabel{categories[index], true});
            }
        }
        labels.push_back(OneHotLabel{std::numeric_limits<double>::quiet_NaN(), false});
    } else {
        for (double value : categories) {
            labels.push_back(OneHotLabel{value, true});
        }
    }
    if (remove_dropped && has_drop && drop_index >= 0) {
        if (drop_index >= static_cast<int>(labels.size())) {
            throw std::runtime_error("drop index is outside the transformed categories");
        }
        labels.erase(labels.begin() + drop_index);
    }
    return labels;
}

} // namespace

Estimator& OneHotEncoder::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validate_parameters();
    validation::check_X(X);
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    if (!categories_auto_ && static_cast<int>(categories_param_.size()) != n_features) {
        throw std::invalid_argument(
            "Shape mismatch: if categories is an array, it has to be of shape (n_features,).");
    }
    n_features_in_ = n_features;
    categories_.assign(static_cast<size_t>(n_features), {});
    infrequent_enabled_ = infrequent_requested(min_frequency_, max_categories_);
    infrequent_indices_.assign(static_cast<size_t>(n_features), std::nullopt);
    infrequent_mapping_.assign(static_cast<size_t>(n_features), std::nullopt);
    std::vector<std::vector<int>> counts(static_cast<size_t>(n_features));
    const bool error_on_unknown = handle_unknown_ == "error";
    for (int column = 0; column < n_features; ++column) {
        const std::vector<double>* user =
            categories_auto_ ? nullptr : &categories_param_[static_cast<size_t>(column)];
        ColumnFit fitted = fit_column(X, column, user, error_on_unknown, "fit");
        categories_[static_cast<size_t>(column)] = std::move(fitted.categories);
        counts[static_cast<size_t>(column)] = std::move(fitted.counts);
        if (!infrequent_enabled_) {
            continue;
        }
        InfrequentGroup group = group_infrequent(counts[static_cast<size_t>(column)], n_samples, min_frequency_,
                                                  max_categories_);
        infrequent_indices_[static_cast<size_t>(column)] = std::move(group.indices);
        infrequent_mapping_[static_cast<size_t>(column)] = std::move(group.mapping);
    }

    has_drop_idx_ = !drop_.empty();
    drop_idx_.assign(static_cast<size_t>(n_features), -1);
    drop_idx_after_grouping_.assign(static_cast<size_t>(n_features), -1);
    if (!has_drop_idx_) {
        drop_idx_.clear();
        drop_idx_after_grouping_.clear();
    } else if (drop_ == "first") {
        std::fill(drop_idx_after_grouping_.begin(), drop_idx_after_grouping_.end(), 0);
    } else if (drop_ == "if_binary") {
        for (int column = 0; column < n_features; ++column) {
            int grouped = static_cast<int>(categories_[static_cast<size_t>(column)].size());
            if (infrequent_indices_[static_cast<size_t>(column)]) {
                grouped -= static_cast<int>(infrequent_indices_[static_cast<size_t>(column)]->size()) - 1;
            }
            drop_idx_after_grouping_[static_cast<size_t>(column)] = grouped == 2 ? 0 : -1;
        }
    } else {
        if (static_cast<int>(drop_values_.size()) != n_features) {
            throw std::invalid_argument(
                "`drop` should have length equal to the number of features (" + std::to_string(n_features) +
                "), got " + std::to_string(drop_values_.size()));
        }
        std::ostringstream missing;
        bool any_missing = false;
        for (int column = 0; column < n_features; ++column) {
            const auto& cats = categories_[static_cast<size_t>(column)];
            const int found = find_category(cats, drop_values_[static_cast<size_t>(column)]);
            if (found < 0) {
                if (any_missing) {
                    missing << "\n";
                }
                any_missing = true;
                missing << "Category: " << column << ", Feature: "
                        << format_number(drop_values_[static_cast<size_t>(column)]);
                continue;
            }
            int grouped = found;
            if (infrequent_enabled_ && infrequent_mapping_[static_cast<size_t>(column)]) {
                const auto& indices = infrequent_indices_[static_cast<size_t>(column)];
                if (indices && std::find(indices->begin(), indices->end(), found) != indices->end()) {
                    throw std::invalid_argument(
                        "Unable to drop category " + format_number(cats[static_cast<size_t>(found)]) +
                        " from feature " + std::to_string(column) + " because it is infrequent");
                }
                grouped = (*infrequent_mapping_[static_cast<size_t>(column)])[static_cast<size_t>(found)];
            }
            drop_idx_after_grouping_[static_cast<size_t>(column)] = grouped;
        }
        if (any_missing) {
            throw std::invalid_argument(
                "The following categories were supposed to be dropped, but were not found in the training "
                "data.\n" +
                missing.str());
        }
    }
    if (has_drop_idx_) {
        for (int column = 0; column < n_features; ++column) {
            const int grouped = drop_idx_after_grouping_[static_cast<size_t>(column)];
            const auto& mapping = infrequent_mapping_[static_cast<size_t>(column)];
            if (!infrequent_enabled_ || grouped < 0 || !mapping) {
                drop_idx_[static_cast<size_t>(column)] = grouped;
                continue;
            }
            int original = -1;
            for (size_t index = 0; index < mapping->size(); ++index) {
                if ((*mapping)[index] == grouped) {
                    original = static_cast<int>(index);
                    break;
                }
            }
            drop_idx_[static_cast<size_t>(column)] = original;
        }
    }

    n_features_outs_.assign(static_cast<size_t>(n_features), 0);
    for (int column = 0; column < n_features; ++column) {
        int width = static_cast<int>(categories_[static_cast<size_t>(column)].size());
        if (has_drop_idx_ && drop_idx_after_grouping_[static_cast<size_t>(column)] >= 0) {
            --width;
        }
        if (infrequent_enabled_ && infrequent_indices_[static_cast<size_t>(column)]) {
            width -= static_cast<int>(infrequent_indices_[static_cast<size_t>(column)]->size()) - 1;
        }
        n_features_outs_[static_cast<size_t>(column)] = std::max(width, 0);
    }
    col_offsets_.assign(static_cast<size_t>(n_features), 0);
    output_dim_ = 0;
    for (int column = 0; column < n_features; ++column) {
        col_offsets_[static_cast<size_t>(column)] = output_dim_;
        output_dim_ += n_features_outs_[static_cast<size_t>(column)];
    }
    fitted_ = true;
    return *this;
}

MatrixXd OneHotEncoder::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneHotEncoder must be fitted before transform");
    }
    validation::check_X(X);
    const int n_features = static_cast<int>(categories_.size());
    if (X.cols() != n_features) {
        throw std::invalid_argument(
            "X has " + std::to_string(X.cols()) + " features, but OneHotEncoder is expecting " +
            std::to_string(n_features) + " features as input.");
    }
    const int n_samples = static_cast<int>(X.rows());
    const bool map_unknown = handle_unknown_ == "infrequent_if_exist" || handle_unknown_ == "warn";
    MatrixXd encoded = MatrixXd::Zero(n_samples, output_dim_);
    for (int column = 0; column < n_features; ++column) {
        const auto& cats = categories_[static_cast<size_t>(column)];
        std::vector<int> codes(static_cast<size_t>(n_samples), 0);
        std::vector<char> valid(static_cast<size_t>(n_samples), 0);
        std::vector<double> unknown;
        for (int row = 0; row < n_samples; ++row) {
            const int code = find_category(cats, X(row, column));
            codes[static_cast<size_t>(row)] = code;
            valid[static_cast<size_t>(row)] = code >= 0 ? 1 : 0;
            if (code < 0) {
                unknown.push_back(X(row, column));
            }
        }
        if (handle_unknown_ == "error" && !unknown.empty()) {
            throw std::invalid_argument(
                "Found unknown categories " + format_unknowns(unknown) + " in column " +
                std::to_string(column) + " during transform");
        }
        if (map_unknown && infrequent_indices_[static_cast<size_t>(column)]) {
            const int infrequent_code = infrequent_indices_[static_cast<size_t>(column)]->front();
            for (int row = 0; row < n_samples; ++row) {
                if (!valid[static_cast<size_t>(row)]) {
                    codes[static_cast<size_t>(row)] = infrequent_code;
                    valid[static_cast<size_t>(row)] = 1;
                }
            }
        }
        if (infrequent_mapping_[static_cast<size_t>(column)]) {
            const auto& mapping = *infrequent_mapping_[static_cast<size_t>(column)];
            for (int row = 0; row < n_samples; ++row) {
                if (valid[static_cast<size_t>(row)]) {
                    codes[static_cast<size_t>(row)] = mapping[static_cast<size_t>(codes[static_cast<size_t>(row)])];
                }
            }
        }
        if (has_drop_idx_) {
            const int drop_index = drop_idx_after_grouping_[static_cast<size_t>(column)];
            if (drop_index >= 0) {
                for (int row = 0; row < n_samples; ++row) {
                    if (!valid[static_cast<size_t>(row)]) {
                        continue;
                    }
                    if (codes[static_cast<size_t>(row)] == drop_index) {
                        valid[static_cast<size_t>(row)] = 0;
                    } else if (codes[static_cast<size_t>(row)] > drop_index) {
                        --codes[static_cast<size_t>(row)];
                    }
                }
            }
        }
        const int offset = col_offsets_[static_cast<size_t>(column)];
        const int width = n_features_outs_[static_cast<size_t>(column)];
        // sparse_output selects CSR storage in sklearn. Dense values match that matrix.
        for (int row = 0; row < n_samples; ++row) {
            if (!valid[static_cast<size_t>(row)]) {
                continue;
            }
            const int code = codes[static_cast<size_t>(row)];
            if (code < 0 || code >= width) {
                throw std::runtime_error("OneHotEncoder produced an encoding outside the output columns");
            }
            encoded(row, offset + code) = 1.0;
        }
    }
    return encoded;
}

MatrixXd OneHotEncoder::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneHotEncoder must be fitted before inverse_transform");
    }
    if (X.cols() != output_dim_) {
        throw std::invalid_argument(
            "Shape of the passed X data is not correct. Expected " + std::to_string(output_dim_) +
            " columns, got " + std::to_string(X.cols()) + ".");
    }
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(categories_.size());
    MatrixXd decoded(n_samples, n_features);
    int cursor = 0;
    for (int column = 0; column < n_features; ++column) {
        const bool has_infrequent =
            infrequent_enabled_ && infrequent_indices_[static_cast<size_t>(column)].has_value();
        const int drop_index = has_drop_idx_ ? drop_idx_after_grouping_[static_cast<size_t>(column)] : -1;
        const std::vector<OneHotLabel> full = one_hot_transformed_labels(
            categories_[static_cast<size_t>(column)], infrequent_mapping_[static_cast<size_t>(column)], has_drop_idx_,
            drop_index, false);
        std::vector<OneHotLabel> kept = full;
        if (has_drop_idx_ && drop_index >= 0) {
            if (drop_index >= static_cast<int>(kept.size())) {
                throw std::runtime_error("drop index is outside the transformed categories");
            }
            kept.erase(kept.begin() + drop_index);
        }
        const int width = static_cast<int>(kept.size());
        if (width == 0) {
            const auto& dropped_from = categories_[static_cast<size_t>(column)];
            if (drop_index < 0 || drop_index >= static_cast<int>(dropped_from.size())) {
                throw std::runtime_error("OneHotEncoder inverse of an empty column has no dropped category");
            }
            const double fill = dropped_from[static_cast<size_t>(drop_index)];
            for (int row = 0; row < n_samples; ++row) {
                decoded(row, column) = fill;
            }
            continue;
        }
        const bool treat_unknown =
            handle_unknown_ == "ignore" ||
            ((handle_unknown_ == "infrequent_if_exist" || handle_unknown_ == "warn") && !has_infrequent);
        std::vector<int> all_zero_rows;
        for (int row = 0; row < n_samples; ++row) {
            int best = 0;
            double best_value = X(row, cursor);
            double sum = 0.0;
            for (int offset = 0; offset < width; ++offset) {
                const double value = X(row, cursor + offset);
                sum += value;
                if (value > best_value) {
                    best_value = value;
                    best = offset;
                }
            }
            if (sum == 0.0) {
                if (treat_unknown) {
                    if (!has_drop_idx_ || drop_index < 0) {
                        decoded(row, column) = std::numeric_limits<double>::quiet_NaN();
                    } else {
                        decoded(row, column) =
                            categories_[static_cast<size_t>(column)][static_cast<size_t>(drop_index)];
                    }
                } else if (!has_drop_idx_ || drop_index < 0) {
                    all_zero_rows.push_back(row);
                } else if (full[static_cast<size_t>(drop_index)].numeric) {
                    decoded(row, column) = full[static_cast<size_t>(drop_index)].value;
                } else {
                    decoded(row, column) = std::numeric_limits<double>::quiet_NaN();
                }
            } else if (kept[static_cast<size_t>(best)].numeric) {
                decoded(row, column) = kept[static_cast<size_t>(best)].value;
            } else {
                decoded(row, column) = std::numeric_limits<double>::quiet_NaN();
            }
        }
        if (!all_zero_rows.empty()) {
            throw std::invalid_argument(
                "Samples " + format_index_list(all_zero_rows) +
                " can not be inverted when drop=None and handle_unknown='error' because they contain all zeros");
        }
        cursor += width;
    }
    return decoded;
}

MatrixXd OneHotEncoder::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params OneHotEncoder::get_params() const {
    Params params;
    params["categories"] = categories_auto_ ? "auto" : "user";
    params["drop"] = drop_.empty() ? "none" : drop_;
    params["sparse_output"] = sparse_output_ ? "true" : "false";
    params["handle_unknown"] = handle_unknown_;
    params["min_frequency"] = std::isnan(min_frequency_) ? "none" : format_number(min_frequency_);
    params["max_categories"] = max_categories_ < 0 ? "none" : std::to_string(max_categories_);
    params["feature_name_combiner"] = feature_name_combiner_;
    return params;
}

Estimator& OneHotEncoder::set_params(const Params& params) {
    if (params.count("categories")) {
        if (params.at("categories") == "auto") {
            categories_param_.clear();
            categories_auto_ = true;
        } else {
            throw std::invalid_argument(
                "set_params categories only accepts 'auto'; pass category lists to the constructor");
        }
    }
    if (params.count("drop")) {
        const std::string& drop = params.at("drop");
        if (drop == "none" || drop.empty()) {
            drop_.clear();
            drop_values_.clear();
        } else if (drop == "first" || drop == "if_binary") {
            drop_ = drop;
            drop_values_.clear();
        } else {
            throw std::invalid_argument("set_params drop must be 'none', 'first', 'if_binary', or 'array'");
        }
    }
    sparse_output_ = utils::get_param_bool(params, "sparse_output", sparse_output_);
    handle_unknown_ = utils::get_param_string(params, "handle_unknown", handle_unknown_);
    if (params.count("min_frequency")) {
        const std::string& value = params.at("min_frequency");
        if (value == "none" || value == "None") {
            min_frequency_ = std::numeric_limits<double>::quiet_NaN();
        } else {
            min_frequency_ = std::stod(value);
        }
    }
    if (params.count("max_categories")) {
        const std::string& value = params.at("max_categories");
        max_categories_ = (value == "none" || value == "None") ? -1 : std::stoi(value);
    }
    if (params.count("feature_name_combiner")) {
        const std::string& value = params.at("feature_name_combiner");
        if (value == "concat") {
            feature_name_combiner_ = "concat";
            feature_name_combiner_fn_ = nullptr;
        } else if (value == "callable") {
            feature_name_combiner_ = "callable";
        } else {
            throw std::invalid_argument("feature_name_combiner must be 'concat' or a callable");
        }
    }
    validate_parameters();
    return *this;
}

std::vector<std::optional<std::vector<double>>> OneHotEncoder::infrequent_categories() const {
    if (!fitted_) {
        throw std::runtime_error("OneHotEncoder must be fitted before infrequent_categories");
    }
    if (!infrequent_enabled_) {
        throw std::runtime_error(
            "infrequent_categories_ is available only when min_frequency or max_categories is set");
    }
    std::vector<std::optional<std::vector<double>>> result(categories_.size());
    for (size_t column = 0; column < categories_.size(); ++column) {
        if (!infrequent_indices_[column]) {
            continue;
        }
        std::vector<double> values;
        for (int index : *infrequent_indices_[column]) {
            values.push_back(categories_[column][static_cast<size_t>(index)]);
        }
        result[column] = std::move(values);
    }
    return result;
}

std::vector<std::string> OneHotEncoder::get_feature_names_out(const std::vector<std::string>& input_features) const {
    if (!fitted_) {
        throw std::runtime_error("OneHotEncoder must be fitted before get_feature_names_out");
    }
    std::vector<std::string> names = input_features;
    if (names.empty()) {
        if (!feature_names_in_.empty()) {
            names = feature_names_in_;
        } else {
            names.resize(static_cast<size_t>(n_features_in_));
            for (int column = 0; column < n_features_in_; ++column) {
                names[static_cast<size_t>(column)] = "x" + std::to_string(column);
            }
        }
    } else if (!feature_names_in_.empty() && names != feature_names_in_) {
        throw std::invalid_argument("input_features is not equal to feature_names_in_");
    }
    if (static_cast<int>(names.size()) != n_features_in_) {
        throw std::invalid_argument("input_features should have length equal to the number of features");
    }
    std::vector<std::string> output;
    for (int column = 0; column < n_features_in_; ++column) {
        const int drop_index = has_drop_idx_ ? drop_idx_after_grouping_[static_cast<size_t>(column)] : -1;
        const std::vector<OneHotLabel> labels = one_hot_transformed_labels(
            categories_[static_cast<size_t>(column)], infrequent_mapping_[static_cast<size_t>(column)], has_drop_idx_,
            drop_index, true);
        for (const OneHotLabel& label : labels) {
            const std::string category = label.numeric ? format_number(label.value) : "infrequent_sklearn";
            output.push_back(combine_feature_name(names[static_cast<size_t>(column)], category));
        }
    }
    return output;
}

OrdinalEncoder::OrdinalEncoder(const std::vector<std::vector<double>>& categories, const std::string& handle_unknown,
                               std::optional<double> unknown_value, double encoded_missing_value, double min_frequency,
                               int max_categories)
    : categories_param_(categories),
      categories_auto_(categories.empty()),
      handle_unknown_(handle_unknown),
      unknown_value_(unknown_value),
      encoded_missing_value_(encoded_missing_value),
      min_frequency_(min_frequency),
      max_categories_(max_categories) {
    validate_parameters();
}

void OrdinalEncoder::validate_parameters() const {
    if (handle_unknown_ != "error" && handle_unknown_ != "use_encoded_value") {
        throw std::invalid_argument(
            "The 'handle_unknown' parameter of OrdinalEncoder must be a str among {'error', 'use_encoded_value'}.");
    }
    validate_min_frequency(min_frequency_, "OrdinalEncoder");
    validate_max_categories(max_categories_, "OrdinalEncoder");
    if (!std::isnan(encoded_missing_value_) &&
        (!std::isfinite(encoded_missing_value_) || encoded_missing_value_ != std::trunc(encoded_missing_value_))) {
        throw std::invalid_argument("encoded_missing_value must be an integer or NaN");
    }
    if (handle_unknown_ == "use_encoded_value") {
        if (!unknown_value_) {
            throw std::runtime_error(
                "unknown_value should be an integer or np.nan when handle_unknown is 'use_encoded_value', got None.");
        }
        const double value = *unknown_value_;
        if (!std::isnan(value) && (!std::isfinite(value) || value != std::trunc(value))) {
            throw std::runtime_error(
                "unknown_value should be an integer or np.nan when handle_unknown is 'use_encoded_value', got " +
                format_number(value) + ".");
        }
    } else if (unknown_value_) {
        const double value = *unknown_value_;
        throw std::runtime_error(
            "unknown_value should only be set when handle_unknown is 'use_encoded_value', got " +
            (std::isnan(value) ? std::string("nan") : format_number(value)) + ".");
    }
}

Estimator& OrdinalEncoder::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validate_parameters();
    validation::check_X(X);
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    if (!categories_auto_ && static_cast<int>(categories_param_.size()) != n_features) {
        throw std::invalid_argument(
            "Shape mismatch: if categories is an array, it has to be of shape (n_features,).");
    }
    categories_.assign(static_cast<size_t>(n_features), {});
    missing_indices_.assign(static_cast<size_t>(n_features), -1);
    infrequent_enabled_ = infrequent_requested(min_frequency_, max_categories_);
    infrequent_indices_.assign(static_cast<size_t>(n_features), std::nullopt);
    infrequent_mapping_.assign(static_cast<size_t>(n_features), std::nullopt);
    std::vector<int> cardinalities(static_cast<size_t>(n_features), 0);
    const bool error_on_unknown = handle_unknown_ == "error";
    for (int column = 0; column < n_features; ++column) {
        const std::vector<double>* user =
            categories_auto_ ? nullptr : &categories_param_[static_cast<size_t>(column)];
        ColumnFit fitted = fit_column(X, column, user, error_on_unknown, "fit");
        categories_[static_cast<size_t>(column)] = std::move(fitted.categories);
        std::vector<int> counts = std::move(fitted.counts);
        const auto& cats = categories_[static_cast<size_t>(column)];
        if (!cats.empty() && std::isnan(cats.back())) {
            missing_indices_[static_cast<size_t>(column)] = static_cast<int>(cats.size()) - 1;
            counts.pop_back();
        }
        cardinalities[static_cast<size_t>(column)] = static_cast<int>(cats.size());
        if (!infrequent_enabled_) {
            continue;
        }
        InfrequentGroup group = group_infrequent(counts, n_samples, min_frequency_, max_categories_);
        if (group.indices) {
            cardinalities[static_cast<size_t>(column)] -= static_cast<int>(group.indices->size());
        }
        infrequent_indices_[static_cast<size_t>(column)] = std::move(group.indices);
        infrequent_mapping_[static_cast<size_t>(column)] = std::move(group.mapping);
    }
    for (int column = 0; column < n_features; ++column) {
        const auto& cats = categories_[static_cast<size_t>(column)];
        if (!cats.empty() && std::isnan(cats.back())) {
            --cardinalities[static_cast<size_t>(column)];
        }
    }
    if (handle_unknown_ == "use_encoded_value" && unknown_value_ && !std::isnan(*unknown_value_)) {
        for (int cardinality : cardinalities) {
            if (0.0 <= *unknown_value_ && *unknown_value_ < static_cast<double>(cardinality)) {
                throw std::invalid_argument(
                    "The used value for unknown_value " + format_number(*unknown_value_) +
                    " is one of the values already used for encoding the seen categories.");
            }
        }
    }
    if (!std::isnan(encoded_missing_value_)) {
        std::vector<int> invalid;
        for (int column = 0; column < n_features; ++column) {
            if (missing_indices_[static_cast<size_t>(column)] < 0) {
                continue;
            }
            const int cardinality = cardinalities[static_cast<size_t>(column)];
            if (0.0 <= encoded_missing_value_ && encoded_missing_value_ < static_cast<double>(cardinality)) {
                invalid.push_back(column);
            }
        }
        if (!invalid.empty()) {
            throw std::invalid_argument(
                "encoded_missing_value (" + format_number(encoded_missing_value_) +
                ") is already used to encode a known category in features: " + format_index_list(invalid));
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd OrdinalEncoder::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OrdinalEncoder must be fitted before transform");
    }
    validation::check_X(X);
    const int n_features = static_cast<int>(categories_.size());
    if (X.cols() != n_features) {
        throw std::invalid_argument("Number of features in X must match number of features seen during fit");
    }
    const int n_samples = static_cast<int>(X.rows());
    MatrixXd encoded(n_samples, n_features);
    for (int column = 0; column < n_features; ++column) {
        const auto& cats = categories_[static_cast<size_t>(column)];
        const int missing = missing_indices_[static_cast<size_t>(column)];
        std::vector<double> unknown;
        std::vector<int> codes(static_cast<size_t>(n_samples), 0);
        std::vector<char> valid(static_cast<size_t>(n_samples), 0);
        for (int row = 0; row < n_samples; ++row) {
            const int code = find_category(cats, X(row, column));
            codes[static_cast<size_t>(row)] = code;
            valid[static_cast<size_t>(row)] = code >= 0 ? 1 : 0;
            if (code < 0) {
                unknown.push_back(X(row, column));
            }
        }
        if (handle_unknown_ == "error" && !unknown.empty()) {
            throw std::invalid_argument(
                "Found unknown categories " + format_unknowns(unknown) + " in column " +
                std::to_string(column) + " during transform");
        }
        if (infrequent_mapping_[static_cast<size_t>(column)]) {
            const auto& mapping = *infrequent_mapping_[static_cast<size_t>(column)];
            for (int row = 0; row < n_samples; ++row) {
                if (!valid[static_cast<size_t>(row)]) {
                    continue;
                }
                if (missing >= 0 && codes[static_cast<size_t>(row)] == missing) {
                    continue;
                }
                codes[static_cast<size_t>(row)] = mapping[static_cast<size_t>(codes[static_cast<size_t>(row)])];
            }
        }
        for (int row = 0; row < n_samples; ++row) {
            if (valid[static_cast<size_t>(row)] && missing >= 0 && codes[static_cast<size_t>(row)] == missing) {
                encoded(row, column) = encoded_missing_value_;
            } else if (!valid[static_cast<size_t>(row)]) {
                encoded(row, column) = *unknown_value_;
            } else {
                encoded(row, column) = static_cast<double>(codes[static_cast<size_t>(row)]);
            }
        }
    }
    return encoded;
}

MatrixXd OrdinalEncoder::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OrdinalEncoder must be fitted before inverse_transform");
    }
    validation::check_X(X);
    const int n_features = static_cast<int>(categories_.size());
    if (X.cols() != n_features) {
        throw std::invalid_argument(
            "Shape of the passed X data is not correct. Expected " + std::to_string(n_features) +
            " columns, got " + std::to_string(X.cols()) + ".");
    }
    MatrixXd decoded(X.rows(), n_features);
    for (int column = 0; column < n_features; ++column) {
        const int missing = missing_indices_[static_cast<size_t>(column)];
        const bool has_infrequent = infrequent_indices_[static_cast<size_t>(column)].has_value();
        std::vector<double> labels(static_cast<size_t>(X.rows()));
        for (int row = 0; row < X.rows(); ++row) {
            labels[static_cast<size_t>(row)] = X(row, column);
        }
        if (missing >= 0) {
            for (double& label : labels) {
                if (category_equal(label, encoded_missing_value_)) {
                    label = static_cast<double>(missing);
                }
            }
        }
        std::vector<char> infrequent_row(labels.size(), 0);
        std::vector<double> lookup = categories_[static_cast<size_t>(column)];
        if (has_infrequent) {
            const int infrequent_code = static_cast<int>(categories_[static_cast<size_t>(column)].size()) -
                                        static_cast<int>(infrequent_indices_[static_cast<size_t>(column)]->size());
            std::vector<char> keep(lookup.size(), 1);
            for (int index : *infrequent_indices_[static_cast<size_t>(column)]) {
                if (index >= 0 && index < static_cast<int>(keep.size())) {
                    keep[static_cast<size_t>(index)] = 0;
                }
            }
            std::vector<double> frequent;
            for (size_t index = 0; index < lookup.size(); ++index) {
                if (keep[index]) {
                    frequent.push_back(lookup[index]);
                }
            }
            lookup.swap(frequent);
            for (size_t row = 0; row < labels.size(); ++row) {
                if (category_equal(labels[row], static_cast<double>(infrequent_code))) {
                    infrequent_row[row] = 1;
                }
            }
        }
        std::vector<char> unknown_row(labels.size(), 0);
        if (handle_unknown_ == "use_encoded_value") {
            for (size_t row = 0; row < labels.size(); ++row) {
                if (category_equal(labels[row], *unknown_value_)) {
                    unknown_row[row] = 1;
                }
            }
        }
        for (int row = 0; row < X.rows(); ++row) {
            if (infrequent_row[static_cast<size_t>(row)] || unknown_row[static_cast<size_t>(row)]) {
                decoded(row, column) = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            if (missing >= 0 && category_equal(labels[static_cast<size_t>(row)], static_cast<double>(missing))) {
                decoded(row, column) = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            const double label = labels[static_cast<size_t>(row)];
            if (!std::isfinite(label) || label != std::trunc(label)) {
                throw std::runtime_error("OrdinalEncoder inverse_transform received a non-integer code");
            }
            const int code = static_cast<int>(label);
            if (code < 0 || code >= static_cast<int>(lookup.size())) {
                throw std::runtime_error("OrdinalEncoder inverse_transform code is out of range");
            }
            decoded(row, column) = lookup[static_cast<size_t>(code)];
        }
    }
    return decoded;
}

MatrixXd OrdinalEncoder::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params OrdinalEncoder::get_params() const {
    Params params;
    params["categories"] = categories_auto_ ? "auto" : "user";
    params["handle_unknown"] = handle_unknown_;
    params["unknown_value"] = unknown_value_ ? format_number(*unknown_value_) : "none";
    params["encoded_missing_value"] = format_number(encoded_missing_value_);
    params["min_frequency"] = std::isnan(min_frequency_) ? "none" : format_number(min_frequency_);
    params["max_categories"] = max_categories_ < 0 ? "none" : std::to_string(max_categories_);
    return params;
}

Estimator& OrdinalEncoder::set_params(const Params& params) {
    if (params.count("categories")) {
        if (params.at("categories") == "auto") {
            categories_param_.clear();
            categories_auto_ = true;
        } else {
            throw std::invalid_argument(
                "set_params categories only accepts 'auto'; pass category lists to the constructor");
        }
    }
    handle_unknown_ = utils::get_param_string(params, "handle_unknown", handle_unknown_);
    if (params.count("unknown_value")) {
        const std::string& value = params.at("unknown_value");
        if (value == "none" || value == "None") {
            unknown_value_.reset();
        } else if (value == "nan" || value == "NaN") {
            unknown_value_ = std::numeric_limits<double>::quiet_NaN();
        } else {
            unknown_value_ = std::stod(value);
        }
    }
    if (params.count("encoded_missing_value")) {
        const std::string& value = params.at("encoded_missing_value");
        encoded_missing_value_ = (value == "nan" || value == "NaN")
                                     ? std::numeric_limits<double>::quiet_NaN()
                                     : std::stod(value);
    }
    if (params.count("min_frequency")) {
        const std::string& value = params.at("min_frequency");
        min_frequency_ = (value == "none" || value == "None") ? std::numeric_limits<double>::quiet_NaN()
                                                              : std::stod(value);
    }
    if (params.count("max_categories")) {
        const std::string& value = params.at("max_categories");
        max_categories_ = (value == "none" || value == "None") ? -1 : std::stoi(value);
    }
    validate_parameters();
    return *this;
}

std::vector<std::optional<std::vector<double>>> OrdinalEncoder::infrequent_categories() const {
    if (!fitted_) {
        throw std::runtime_error("OrdinalEncoder must be fitted before infrequent_categories");
    }
    if (!infrequent_enabled_) {
        throw std::runtime_error(
            "infrequent_categories_ is available only when min_frequency or max_categories is set");
    }
    std::vector<std::optional<std::vector<double>>> result(categories_.size());
    for (size_t column = 0; column < categories_.size(); ++column) {
        if (!infrequent_indices_[column]) {
            continue;
        }
        std::vector<double> values;
        for (int index : *infrequent_indices_[column]) {
            values.push_back(categories_[column][static_cast<size_t>(index)]);
        }
        result[column] = std::move(values);
    }
    return result;
}

// Normalizer implementation
Normalizer::Normalizer(const std::string& norm) : norm_(norm), fitted_(false) {
    if (norm != "l1" && norm != "l2" && norm != "max") {
        throw std::invalid_argument("Normalizer norm must be 'l1', 'l2', or 'max'");
    }
}

Estimator& Normalizer::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    fitted_ = true;
    return *this;
}

MatrixXd Normalizer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Normalizer must be fitted before transform");
    }
    validation::check_X(X);
    
    MatrixXd X_normalized = X;
    
    if (norm_ == "l2") {
        for (int i = 0; i < X.rows(); ++i) {
            double sum_of_squares = 0.0;
            for (int j = 0; j < X.cols(); ++j) {
                const double value = X(i, j);
                sum_of_squares += value * value;
            }
            if (sum_of_squares != 0.0) {
                const double norm = std::sqrt(sum_of_squares);
                for (int j = 0; j < X.cols(); ++j) {
                    X_normalized(i, j) = X(i, j) / norm;
                }
            }
        }
    } else if (norm_ == "l1") {
        for (int i = 0; i < X.rows(); ++i) {
            const double norm = X.row(i).cwiseAbs().sum();
            if (norm != 0.0) {
                X_normalized.row(i) /= norm;
            }
        }
    } else if (norm_ == "max") {
        for (int i = 0; i < X.rows(); ++i) {
            const double max_val = X.row(i).cwiseAbs().maxCoeff();
            if (max_val != 0.0) {
                X_normalized.row(i) /= max_val;
            }
        }
    }
    
    return X_normalized;
}

MatrixXd Normalizer::inverse_transform(const MatrixXd& X) const {
    // Inverse transform is not well-defined for normalization
    // Return the input as-is
    return X;
}

MatrixXd Normalizer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params Normalizer::get_params() const {
    return {{"norm", norm_}};
}

Estimator& Normalizer::set_params(const Params& params) {
    norm_ = utils::get_param_string(params, "norm", norm_);
    if (norm_ != "l1" && norm_ != "l2" && norm_ != "max") {
        throw std::invalid_argument("Normalizer norm must be 'l1', 'l2', or 'max'");
    }
    return *this;
}

// PolynomialFeatures implementation
PolynomialFeatures::PolynomialFeatures(int degree, bool interaction_only, bool include_bias, const std::string& order)
    : degree_(degree), interaction_only_(interaction_only), include_bias_(include_bias), order_(order),
      fitted_(false), n_features_(0), n_output_features_(0) {
    if (degree < 1) {
        throw std::invalid_argument("PolynomialFeatures degree must be >= 1");
    }
    if (order_ != "C" && order_ != "F") {
        throw std::invalid_argument("order must be 'C' or 'F'");
    }
}

namespace {

// sklearn order: bias, then combinations(_with_replacement) for degree 1..d.
std::vector<std::vector<int>> polynomial_combinations(int n_features, int degree,
                                                      bool interaction_only, bool include_bias) {
    std::vector<std::vector<int>> combos;
    if (include_bias) {
        combos.emplace_back();
    }
    std::function<void(int, int, std::vector<int>&)> rec =
        [&](int start, int left, std::vector<int>& current) {
            if (left == 0) {
                combos.push_back(current);
                return;
            }
            for (int i = start; i < n_features; ++i) {
                current.push_back(i);
                rec(interaction_only ? i + 1 : i, left - 1, current);
                current.pop_back();
            }
        };
    for (int d = 1; d <= degree; ++d) {
        if (interaction_only && d > n_features) {
            break;
        }
        std::vector<int> current;
        rec(0, d, current);
    }
    return combos;
}

} // namespace

Estimator& PolynomialFeatures::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    n_features_ = X.cols();
    n_output_features_ = static_cast<int>(
        polynomial_combinations(n_features_, degree_, interaction_only_, include_bias_).size());
    fitted_ = true;
    return *this;
}

MatrixXd PolynomialFeatures::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PolynomialFeatures must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != n_features_) {
        throw std::invalid_argument("Number of features in X must match number of features seen during fit");
    }

    const auto combos = polynomial_combinations(n_features_, degree_, interaction_only_, include_bias_);
    MatrixXd result(X.rows(), static_cast<int>(combos.size()));
    for (int col = 0; col < static_cast<int>(combos.size()); ++col) {
        const auto& combo = combos[static_cast<size_t>(col)];
        if (combo.empty()) {
            result.col(col).setOnes();
            continue;
        }
        result.col(col) = X.col(combo[0]);
        for (size_t k = 1; k < combo.size(); ++k) {
            result.col(col) = result.col(col).cwiseProduct(X.col(combo[k]));
        }
    }
    return result;
}

MatrixXd PolynomialFeatures::inverse_transform(const MatrixXd& X) const {
    // Inverse transform is not well-defined for polynomial features
    // Return first n_features columns (original features if bias was included)
    if (!fitted_) {
        throw std::runtime_error("PolynomialFeatures must be fitted before inverse_transform");
    }
    
    int start_col = include_bias_ ? 1 : 0;
    return X.block(0, start_col, X.rows(), n_features_);
}

MatrixXd PolynomialFeatures::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params PolynomialFeatures::get_params() const {
    return {
        {"degree", std::to_string(degree_)},
        {"interaction_only", interaction_only_ ? "true" : "false"},
        {"include_bias", include_bias_ ? "true" : "false"}
    };
}

Estimator& PolynomialFeatures::set_params(const Params& params) {
    degree_ = utils::get_param_int(params, "degree", degree_);
    interaction_only_ = utils::get_param_bool(params, "interaction_only", interaction_only_);
    include_bias_ = utils::get_param_bool(params, "include_bias", include_bias_);
    if (degree_ < 1) {
        throw std::invalid_argument("PolynomialFeatures degree must be >= 1");
    }
    return *this;
}

// SimpleImputer implementation
SimpleImputer::SimpleImputer(const std::string& strategy, double fill_value, double missing_values,
                             bool add_indicator, bool keep_empty_features)
    : strategy_(strategy), fill_value_(fill_value), missing_value_(missing_values),
      add_indicator_(add_indicator), keep_empty_features_(keep_empty_features), fitted_(false) {
    if (strategy != "mean" && strategy != "median" && strategy != "constant") {
        throw std::invalid_argument("SimpleImputer strategy must be 'mean', 'median', or 'constant'");
    }
}

bool SimpleImputer::is_missing(double value) const {
    if (std::isnan(missing_value_)) {
        return std::isnan(value);
    }
    return value == missing_value_;
}

Estimator& SimpleImputer::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    
    int n_features = X.cols();
    statistics_ = VectorXd(n_features);
    indicator_features_.clear();
    
    for (int j = 0; j < n_features; ++j) {
        std::vector<double> values;
        values.reserve(static_cast<size_t>(X.rows()));
        bool saw_missing = false;
        for (int i = 0; i < X.rows(); ++i) {
            double val = X(i, j);
            if (is_missing(val)) {
                saw_missing = true;
            } else {
                values.push_back(val);
            }
        }
        if (saw_missing) {
            indicator_features_.push_back(j);
        }
        if (strategy_ == "constant") {
            statistics_(j) = values.empty() && !keep_empty_features_ ? std::numeric_limits<double>::quiet_NaN() : fill_value_;
        } else if (values.empty()) {
            statistics_(j) = keep_empty_features_ ? 0.0 : std::numeric_limits<double>::quiet_NaN();
        } else if (strategy_ == "mean") {
            double sum = std::accumulate(values.begin(), values.end(), 0.0);
            statistics_(j) = sum / static_cast<double>(values.size());
        } else {
            std::sort(values.begin(), values.end());
            size_t mid = values.size() / 2;
            if (values.size() % 2 == 0) {
                statistics_(j) = (values[mid - 1] + values[mid]) / 2.0;
            } else {
                statistics_(j) = values[mid];
            }
        }
    }
    
    fitted_ = true;
    return *this;
}

MatrixXd SimpleImputer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SimpleImputer must be fitted before transform");
    }
    validation::check_X(X);
    
    if (X.cols() != statistics_.size()) {
        throw std::invalid_argument("Number of features in X must match number of features seen during fit");
    }
    
    std::vector<int> kept;
    for (int column = 0; column < X.cols(); ++column) {
        if (keep_empty_features_ || std::isfinite(statistics_(column))) {
            kept.push_back(column);
        }
    }
    const int indicator_width = add_indicator_ ? static_cast<int>(indicator_features_.size()) : 0;
    MatrixXd X_imputed(X.rows(), static_cast<int>(kept.size()) + indicator_width);
    for (int row = 0; row < X.rows(); ++row) {
        for (int column = 0; column < static_cast<int>(kept.size()); ++column) {
            const int source = kept[static_cast<size_t>(column)];
            double value = X(row, source);
            if (is_missing(value)) {
                value = statistics_(source);
            }
            X_imputed(row, column) = value;
        }
        for (int column = 0; column < indicator_width; ++column) {
            const int source = indicator_features_[static_cast<size_t>(column)];
            X_imputed(row, static_cast<int>(kept.size()) + column) = is_missing(X(row, source)) ? 1.0 : 0.0;
        }
    }
    
    return X_imputed;
}

MatrixXd SimpleImputer::inverse_transform(const MatrixXd& X) const {
    // Inverse transform is not well-defined for imputation
    // Return as-is
    return X;
}

MatrixXd SimpleImputer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SimpleImputer::get_params() const {
    return {
        {"strategy", strategy_},
        {"fill_value", std::to_string(fill_value_)},
        {"missing_values", std::isnan(missing_value_) ? "nan" : std::to_string(missing_value_)},
        {"add_indicator", add_indicator_ ? "true" : "false"},
        {"keep_empty_features", keep_empty_features_ ? "true" : "false"}
    };
}

Estimator& SimpleImputer::set_params(const Params& params) {
    strategy_ = utils::get_param_string(params, "strategy", strategy_);
    fill_value_ = utils::get_param_double(params, "fill_value", fill_value_);
    add_indicator_ = utils::get_param_bool(params, "add_indicator", add_indicator_);
    keep_empty_features_ = utils::get_param_bool(params, "keep_empty_features", keep_empty_features_);
    auto missing = params.find("missing_values");
    if (missing != params.end()) {
        missing_value_ = missing->second == "nan" ? std::numeric_limits<double>::quiet_NaN() : std::stod(missing->second);
    }
    if (strategy_ != "mean" && strategy_ != "median" && strategy_ != "constant") {
        throw std::invalid_argument("SimpleImputer strategy must be 'mean', 'median', or 'constant'");
    }
    return *this;
}

} // namespace preprocessing
} // namespace ingenuityml
