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

} // namespace

TargetEncoder::TargetEncoder(double smooth, int cv, bool auto_smooth, bool shuffle, int random_state)
    : smooth_(smooth), auto_smooth_(auto_smooth), cv_(cv), shuffle_(shuffle), random_state_(random_state) {
    if (smooth_ < 0.0) {
        throw std::invalid_argument("smooth must be non-negative");
    }
    if (cv_ < 2) {
        throw std::invalid_argument("cv must be at least 2");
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
    target_mean_ = y.mean();
    double variance = population_variance(y, target_mean_);
    categories_.assign(static_cast<size_t>(X.cols()), {});
    encodings_.assign(static_cast<size_t>(X.cols()), {});
    for (int feature = 0; feature < X.cols(); ++feature) {
        categories_[static_cast<size_t>(feature)] = sorted_categories(X.col(feature));
        encodings_[static_cast<size_t>(feature)] = encode_feature(
            X.col(feature), y, target_mean_, variance, categories_[static_cast<size_t>(feature)]);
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
    MatrixXd encoded(X.rows(), X.cols());
    for (int feature = 0; feature < X.cols(); ++feature) {
        const auto& categories = categories_[static_cast<size_t>(feature)];
        const auto& encoding = encodings_[static_cast<size_t>(feature)];
        for (int row = 0; row < X.rows(); ++row) {
            int index = category_index(categories, X(row, feature));
            encoded(row, feature) = index < 0 ? target_mean_ : encoding[static_cast<size_t>(index)];
        }
    }
    return encoded;
}

MatrixXd TargetEncoder::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("TargetEncoder does not support inverse_transform");
}

MatrixXd TargetEncoder::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    model_selection::KFold splitter(cv_, shuffle_, random_state_);
    auto splits = splitter.split(X, y);
    MatrixXd encoded(X.rows(), X.cols());
    for (const auto& split : splits) {
        VectorXd y_train = gather(y, split.first);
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
