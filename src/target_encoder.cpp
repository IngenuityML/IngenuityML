#include "ingenuityml/target_encoder.hpp"
#include "ingenuityml/model_selection.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace ingenuityml {
namespace preprocessing {

namespace {

std::vector<double> sorted_categories(const VectorXd& column) {
    std::set<double> unique;
    for (int row = 0; row < column.size(); ++row) {
        unique.insert(column(row));
    }
    return std::vector<double>(unique.begin(), unique.end());
}

int category_index(const std::vector<double>& categories, double value) {
    auto found = std::lower_bound(categories.begin(), categories.end(), value);
    if (found == categories.end() || *found != value) {
        return -1;
    }
    return static_cast<int>(found - categories.begin());
}

double population_variance(const VectorXd& y, double mean) {
    double variance = 0.0;
    for (int row = 0; row < y.size(); ++row) {
        double delta = y(row) - mean;
        variance += delta * delta;
    }
    return y.size() == 0 ? 0.0 : variance / static_cast<double>(y.size());
}

VectorXd gather(const VectorXd& values, const std::vector<int>& rows) {
    VectorXd out(static_cast<int>(rows.size()));
    for (size_t row = 0; row < rows.size(); ++row) {
        out(static_cast<int>(row)) = values(rows[row]);
    }
    return out;
}

bool integer_valued(const VectorXd& values) {
    for (int row = 0; row < values.size(); ++row) {
        if (std::abs(values(row) - std::round(values(row))) > 1e-8) {
            return false;
        }
    }
    return true;
}

VectorXd label_codes(const VectorXd& y, const std::vector<double>& classes) {
    VectorXd codes(y.size());
    for (int row = 0; row < y.size(); ++row) {
        int index = category_index(classes, y(row));
        if (index < 0) {
            throw std::invalid_argument("y contains a label outside the fitted classes");
        }
        codes(row) = static_cast<double>(index);
    }
    return codes;
}

std::vector<double> feature_categories(const VectorXd& column, const std::vector<double>& supplied) {
    if (supplied.empty()) {
        return sorted_categories(column);
    }
    for (size_t index = 1; index < supplied.size(); ++index) {
        if (!(supplied[index] > supplied[index - 1])) {
            throw std::invalid_argument("Unsorted categories are not supported for numerical categories");
        }
    }
    return supplied;
}

} // namespace

TargetEncoder::TargetEncoder(double smooth, int cv, bool auto_smooth, bool shuffle, int random_state,
                             const std::vector<std::vector<double>>& categories, const std::string& target_type)
    : smooth_(smooth), auto_smooth_(auto_smooth), cv_(cv), shuffle_(shuffle), random_state_(random_state),
      target_type_(target_type), supplied_categories_(categories) {
    if (smooth_ < 0.0) {
        throw std::invalid_argument("smooth must be non-negative");
    }
    if (cv_ < 2) {
        throw std::invalid_argument("cv must be at least 2");
    }
    if (target_type_ != "auto" && target_type_ != "continuous" && target_type_ != "binary" && target_type_ != "multiclass") {
        throw std::invalid_argument("target_type must be 'auto', 'continuous', 'binary', or 'multiclass'");
    }
}

std::vector<double> TargetEncoder::encode_feature(const VectorXd& column, const VectorXd& y, double y_mean,
                                                  double y_variance, const std::vector<double>& categories) const {
    const int n_categories = static_cast<int>(categories.size());
    std::vector<double> sums(static_cast<size_t>(n_categories), 0.0);
    std::vector<double> counts(static_cast<size_t>(n_categories), 0.0);
    for (int row = 0; row < column.size(); ++row) {
        int index = category_index(categories, column(row));
        if (index < 0) {
            continue;
        }
        sums[static_cast<size_t>(index)] += y(row);
        counts[static_cast<size_t>(index)] += 1.0;
    }

    std::vector<double> encoding(static_cast<size_t>(n_categories), y_mean);
    if (auto_smooth_) {
        for (int category = 0; category < n_categories; ++category) {
            double count = counts[static_cast<size_t>(category)];
            if (count == 0.0) {
                continue;
            }
            double mean = sums[static_cast<size_t>(category)] / count;
            double sum_of_squares = 0.0;
            for (int row = 0; row < column.size(); ++row) {
                if (category_index(categories, column(row)) != category) {
                    continue;
                }
                double delta = y(row) - mean;
                sum_of_squares += delta * delta;
            }
            double denominator = y_variance * count + sum_of_squares / count;
            if (!(denominator > 0.0) || !std::isfinite(denominator)) {
                continue;
            }
            double lambda = (y_variance * count) / denominator;
            encoding[static_cast<size_t>(category)] = lambda * mean + (1.0 - lambda) * y_mean;
        }
        return encoding;
    }

    for (int category = 0; category < n_categories; ++category) {
        double sum = sums[static_cast<size_t>(category)] + smooth_ * y_mean;
        double count = counts[static_cast<size_t>(category)] + smooth_;
        encoding[static_cast<size_t>(category)] = count == 0.0 ? y_mean : sum / count;
    }
    return encoding;
}

Estimator& TargetEncoder::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if (!supplied_categories_.empty() && static_cast<int>(supplied_categories_.size()) != X.cols()) {
        throw std::invalid_argument("categories must contain one list per feature");
    }
    const bool labels_are_integral = integer_valued(y);
    const std::vector<double> labels = sorted_categories(y);
    if (target_type_ == "auto") {
        if (!labels_are_integral || labels.size() < 2) {
            resolved_target_type_ = "continuous";
        } else if (labels.size() == 2) {
            resolved_target_type_ = "binary";
        } else {
            resolved_target_type_ = "multiclass";
        }
    } else {
        resolved_target_type_ = target_type_;
    }

    classes_ = labels;
    VectorXd encoded_target = y;
    if (resolved_target_type_ == "binary") {
        encoded_target = label_codes(y, classes_);
    }
    target_mean_ = resolved_target_type_ == "multiclass" ? 0.0 : encoded_target.mean();
    double variance = population_variance(encoded_target, target_mean_);

    categories_.assign(static_cast<size_t>(X.cols()), {});
    for (int feature = 0; feature < X.cols(); ++feature) {
        const std::vector<double> supplied = supplied_categories_.empty()
            ? std::vector<double>()
            : supplied_categories_[static_cast<size_t>(feature)];
        categories_[static_cast<size_t>(feature)] = feature_categories(X.col(feature), supplied);
    }

    encodings_.clear();
    class_means_.clear();
    if (resolved_target_type_ == "multiclass") {
        if (classes_.size() < 2) {
            throw std::invalid_argument("multiclass target_type requires at least two classes");
        }
        class_means_.assign(classes_.size(), 0.0);
        for (size_t cls = 0; cls < classes_.size(); ++cls) {
            VectorXd indicator(y.size());
            for (int row = 0; row < y.size(); ++row) {
                indicator(row) = y(row) == classes_[cls] ? 1.0 : 0.0;
            }
            class_means_[cls] = indicator.mean();
            double class_variance = population_variance(indicator, class_means_[cls]);
            for (int feature = 0; feature < X.cols(); ++feature) {
                encodings_.push_back(encode_feature(
                    X.col(feature), indicator, class_means_[cls], class_variance, categories_[static_cast<size_t>(feature)]));
            }
        }
        std::vector<std::vector<double>> feature_major;
        const int n_features = static_cast<int>(X.cols());
        const int n_classes = static_cast<int>(classes_.size());
        feature_major.reserve(static_cast<size_t>(n_features * n_classes));
        for (int feature = 0; feature < n_features; ++feature) {
            for (int cls = 0; cls < n_classes; ++cls) {
                feature_major.push_back(encodings_[static_cast<size_t>(cls * n_features + feature)]);
            }
        }
        encodings_ = std::move(feature_major);
    } else {
        for (int feature = 0; feature < X.cols(); ++feature) {
            encodings_.push_back(encode_feature(
                X.col(feature), encoded_target, target_mean_, variance, categories_[static_cast<size_t>(feature)]));
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd TargetEncoder::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TargetEncoder must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != static_cast<int>(categories_.size())) {
        throw std::invalid_argument("X has a different number of features than the fitted encoder");
    }
    const int n_features = static_cast<int>(categories_.size());
    const int n_classes = resolved_target_type_ == "multiclass" ? static_cast<int>(classes_.size()) : 1;
    MatrixXd encoded(X.rows(), n_features * n_classes);
    for (int feature = 0; feature < n_features; ++feature) {
        const auto& categories = categories_[static_cast<size_t>(feature)];
        for (int cls = 0; cls < n_classes; ++cls) {
            const int column = feature * n_classes + cls;
            const auto& encoding = encodings_[static_cast<size_t>(column)];
            const double fallback = n_classes == 1 ? target_mean_ : class_means_[static_cast<size_t>(cls)];
            for (int row = 0; row < X.rows(); ++row) {
                int index = category_index(categories, X(row, feature));
                encoded(row, column) = index < 0 ? fallback : encoding[static_cast<size_t>(index)];
            }
        }
    }
    return encoded;
}

MatrixXd TargetEncoder::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("TargetEncoder does not support inverse_transform");
}

MatrixXd TargetEncoder::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    if (resolved_target_type_ == "multiclass") {
        return transform(X);
    }
    VectorXd encoded_target = resolved_target_type_ == "binary" ? label_codes(y, classes_) : y;
    model_selection::KFold splitter(cv_, shuffle_, random_state_);
    auto splits = splitter.split(X, encoded_target);
    MatrixXd encoded(X.rows(), X.cols());
    for (const auto& split : splits) {
        VectorXd y_train = gather(encoded_target, split.first);
        double train_mean = y_train.mean();
        double train_variance = population_variance(y_train, train_mean);
        for (int feature = 0; feature < X.cols(); ++feature) {
            VectorXd column_train = gather(X.col(feature), split.first);
            std::vector<double> fold_encoding = encode_feature(
                column_train, y_train, train_mean, train_variance, categories_[static_cast<size_t>(feature)]);
            for (int row : split.second) {
                int index = category_index(categories_[static_cast<size_t>(feature)], X(row, feature));
                encoded(row, feature) = index < 0 ? train_mean : fold_encoding[static_cast<size_t>(index)];
            }
        }
    }
    return encoded;
}

Params TargetEncoder::get_params() const {
    return {{"smooth", std::to_string(smooth_)},
            {"cv", std::to_string(cv_)},
            {"auto_smooth", auto_smooth_ ? "true" : "false"},
            {"shuffle", shuffle_ ? "true" : "false"},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& TargetEncoder::set_params(const Params& params) {
    smooth_ = utils::get_param_double(params, "smooth", smooth_);
    cv_ = utils::get_param_int(params, "cv", cv_);
    auto_smooth_ = utils::get_param_bool(params, "auto_smooth", auto_smooth_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    auto shuffle = params.find("shuffle");
    if (shuffle != params.end()) {
        shuffle_ = shuffle->second == "true" || shuffle->second == "1";
    }
    return *this;
}

} // namespace preprocessing
} // namespace ingenuityml
