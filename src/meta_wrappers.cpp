#include "ingenuityml/meta_wrappers.hpp"
#include "ingenuityml/model_selection.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace ingenuityml {
namespace meta {

FixedThresholdClassifier::FixedThresholdClassifier(std::shared_ptr<Estimator> estimator, double threshold, int pos_label,
                                                   const std::string& response_method)
    : estimator_(std::move(estimator)), threshold_(threshold), pos_label_(pos_label), response_method_(response_method) {
    if (!estimator_ || dynamic_cast<Classifier*>(estimator_.get()) == nullptr) {
        throw std::invalid_argument("FixedThresholdClassifier requires a classifier");
    }
    if (response_method_ != "auto" && response_method_ != "predict_proba" && response_method_ != "decision_function") {
        throw std::invalid_argument("response_method must be auto, predict_proba, or decision_function");
    }
}

std::string FixedThresholdClassifier::resolved_response() const {
    if (response_method_ == "auto") {
        return "predict_proba";
    }
    return response_method_;
}

VectorXd FixedThresholdClassifier::positive_scores(const MatrixXd& X) const {
    const auto* classifier = dynamic_cast<const Classifier*>(estimator_.get());
    const int positive = positive_index();
    if (resolved_response() == "decision_function") {
        VectorXd scores = classifier->decision_function(X);
        if (scores.size() != X.rows()) {
            throw std::runtime_error("decision_function size does not match the number of samples");
        }
        if (positive == 0 && classes_.size() == 2) {
            scores *= -1.0;
        }
        return scores;
    }
    MatrixXd probabilities = classifier->predict_proba(X);
    if (probabilities.cols() < positive + 1) {
        throw std::runtime_error("predict_proba columns do not match the number of classes");
    }
    return probabilities.col(positive);
}

int FixedThresholdClassifier::positive_index() const {
    if (pos_label_ < 0) {
        return static_cast<int>(classes_.size()) - 1;
    }
    for (int index = 0; index < static_cast<int>(classes_.size()); ++index) {
        if (classes_[static_cast<size_t>(index)] == pos_label_) {
            return index;
        }
    }
    throw std::invalid_argument("pos_label is not one of the fitted classes");
}

Estimator& FixedThresholdClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    std::set<int> labels;
    for (int i = 0; i < y.size(); ++i) {
        labels.insert(static_cast<int>(y(i)));
    }
    if (labels.size() != 2) {
        throw std::invalid_argument("FixedThresholdClassifier supports binary classification");
    }
    classes_.assign(labels.begin(), labels.end());
    estimator_->fit(X, y);
    fitted_ = true;
    return *this;
}

VectorXi FixedThresholdClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FixedThresholdClassifier must be fitted before predict");
    }
    const VectorXd scores = positive_scores(X);
    const int positive = positive_index();
    const int negative = positive == 0 ? 1 : 0;
    const double cutoff = resolved_response() == "decision_function" && threshold_ == 0.5 ? 0.0 : threshold_;
    VectorXi labels(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        labels(row) = scores(row) >= cutoff ? classes_[static_cast<size_t>(positive)] : classes_[static_cast<size_t>(negative)];
    }
    return labels;
}

MatrixXd FixedThresholdClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FixedThresholdClassifier must be fitted before predict_proba");
    }
    return dynamic_cast<const Classifier*>(estimator_.get())->predict_proba(X);
}

MatrixXd FixedThresholdClassifier::predict_log_proba(const MatrixXd& X) const {
    MatrixXd probabilities = predict_proba(X);
    for (int row = 0; row < probabilities.rows(); ++row) {
        for (int column = 0; column < probabilities.cols(); ++column) {
            probabilities(row, column) = std::log(std::max(probabilities(row, column), 1e-300));
        }
    }
    return probabilities;
}

VectorXd FixedThresholdClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FixedThresholdClassifier must be fitted before decision_function");
    }
    return dynamic_cast<const Classifier*>(estimator_.get())->decision_function(X);
}

Params FixedThresholdClassifier::get_params() const {
    return {{"threshold", std::to_string(threshold_)},
            {"pos_label", std::to_string(pos_label_)},
            {"response_method", response_method_}};
}

Estimator& FixedThresholdClassifier::set_params(const Params& params) {
    threshold_ = utils::get_param_double(params, "threshold", threshold_);
    pos_label_ = utils::get_param_int(params, "pos_label", pos_label_);
    response_method_ = utils::get_param_string(params, "response_method", response_method_);
    return *this;
}

FrozenEstimator::FrozenEstimator(std::shared_ptr<Estimator> estimator) : estimator_(std::move(estimator)) {
    if (!estimator_) {
        throw std::invalid_argument("FrozenEstimator requires an estimator");
    }
}

Estimator& FrozenEstimator::fit(const MatrixXd&, const VectorXd&) {
    if (!estimator_->is_fitted()) {
        throw std::runtime_error("FrozenEstimator requires an already fitted estimator");
    }
    return *this;
}

Estimator& FrozenEstimator::fit(const MatrixXd& X, const VectorXd& y, const Params&) {
    return fit(X, y);
}

VectorXd FrozenEstimator::predict(const MatrixXd& X) const {
    const auto* predictor = dynamic_cast<const Predictor*>(estimator_.get());
    if (predictor == nullptr) {
        throw std::runtime_error("Frozen estimator does not implement predict");
    }
    return predictor->predict(X);
}

MatrixXd FrozenEstimator::transform(const MatrixXd& X) const {
    const auto* transformer = dynamic_cast<const Transformer*>(estimator_.get());
    if (transformer == nullptr) {
        throw std::runtime_error("Frozen estimator does not implement transform");
    }
    return transformer->transform(X);
}

Params FrozenEstimator::get_params() const {
    return estimator_->get_params();
}

Estimator& FrozenEstimator::set_params(const Params& params) {
    estimator_->set_params(params);
    return *this;
}

bool FrozenEstimator::is_fitted() const {
    return estimator_->is_fitted();
}

namespace {

MatrixXd rows_of(const MatrixXd& X, const std::vector<int>& rows) {
    MatrixXd out(static_cast<int>(rows.size()), X.cols());
    for (size_t row = 0; row < rows.size(); ++row) {
        out.row(static_cast<int>(row)) = X.row(rows[row]);
    }
    return out;
}

VectorXd values_of(const VectorXd& y, const std::vector<int>& rows) {
    VectorXd out(static_cast<int>(rows.size()));
    for (size_t row = 0; row < rows.size(); ++row) {
        out(static_cast<int>(row)) = y(rows[row]);
    }
    return out;
}

std::vector<double> linspace(double start, double stop, int count) {
    std::vector<double> grid(static_cast<size_t>(count));
    if (count == 1) {
        grid[0] = start;
        return grid;
    }
    for (int index = 0; index < count; ++index) {
        grid[static_cast<size_t>(index)] =
            start + (stop - start) * static_cast<double>(index) / static_cast<double>(count - 1);
    }
    return grid;
}

bool almost_equal(double left, double right) {
    return std::abs(left - right) <= 1e-8 + 1e-5 * std::abs(right);
}

double interpolate(double x, const std::vector<double>& positions, const std::vector<double>& values) {
    if (x <= positions.front()) {
        return values.front();
    }
    if (x >= positions.back()) {
        return values.back();
    }
    auto upper = std::upper_bound(positions.begin(), positions.end(), x);
    int high = static_cast<int>(upper - positions.begin());
    int low = high - 1;
    double span = positions[static_cast<size_t>(high)] - positions[static_cast<size_t>(low)];
    double weight = span == 0.0 ? 0.0 : (x - positions[static_cast<size_t>(low)]) / span;
    return values[static_cast<size_t>(low)] * (1.0 - weight) + values[static_cast<size_t>(high)] * weight;
}

double classification_score(const std::string& scoring, const VectorXd& y_true, const VectorXi& y_pred, int negative,
                            int positive) {
    if (scoring == "accuracy") {
        int correct = 0;
        for (int row = 0; row < y_true.size(); ++row) {
            correct += static_cast<int>(y_true(row)) == y_pred(row);
        }
        return static_cast<double>(correct) / static_cast<double>(y_true.size());
    }
    int true_positive = 0;
    int false_negative = 0;
    int true_negative = 0;
    int false_positive = 0;
    for (int row = 0; row < y_true.size(); ++row) {
        int truth = static_cast<int>(y_true(row));
        int predicted = y_pred(row);
        if (truth == positive && predicted == positive) {
            ++true_positive;
        } else if (truth == positive) {
            ++false_negative;
        } else if (truth == negative && predicted == negative) {
            ++true_negative;
        } else if (truth == negative) {
            ++false_positive;
        }
    }
    double total = 0.0;
    int counted = 0;
    if (true_positive + false_negative > 0) {
        total += static_cast<double>(true_positive) / static_cast<double>(true_positive + false_negative);
        ++counted;
    }
    if (true_negative + false_positive > 0) {
        total += static_cast<double>(true_negative) / static_cast<double>(true_negative + false_positive);
        ++counted;
    }
    return counted == 0 ? 0.0 : total / static_cast<double>(counted);
}

} // namespace

TunedThresholdClassifierCV::TunedThresholdClassifierCV(std::shared_ptr<Estimator> estimator, const std::string& scoring,
                                                       int thresholds, int cv, const std::string& response_method)
    : estimator_(std::move(estimator)), scoring_(scoring), response_method_(response_method), thresholds_(thresholds),
      cv_(cv) {
    if (!estimator_ || dynamic_cast<Classifier*>(estimator_.get()) == nullptr) {
        throw std::invalid_argument("TunedThresholdClassifierCV requires a classifier");
    }
    if (response_method_ != "auto" && response_method_ != "predict_proba" && response_method_ != "decision_function") {
        throw std::invalid_argument("response_method must be auto, predict_proba, or decision_function");
    }
    if (scoring_ != "balanced_accuracy" && scoring_ != "accuracy") {
        throw std::invalid_argument("scoring must be balanced_accuracy or accuracy");
    }
    if (thresholds_ < 2) {
        throw std::invalid_argument("thresholds must be at least 2");
    }
    if (cv_ < 2) {
        throw std::invalid_argument("cv must be at least 2");
    }
}

Estimator& TunedThresholdClassifierCV::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    std::set<int> labels;
    for (int row = 0; row < y.size(); ++row) {
        labels.insert(static_cast<int>(y(row)));
    }
    if (labels.size() != 2) {
        throw std::invalid_argument("TunedThresholdClassifierCV supports binary classification");
    }
    classes_.assign(labels.begin(), labels.end());
    const int positive = classes_.back();
    const int negative = classes_.front();
    auto* classifier = dynamic_cast<Classifier*>(estimator_.get());

    model_selection::StratifiedKFold splitter(cv_, false, -1);
    auto splits = splitter.split(X, y);
    std::vector<std::vector<double>> fold_thresholds;
    std::vector<std::vector<double>> fold_scores;
    fold_thresholds.reserve(splits.size());
    fold_scores.reserve(splits.size());
    for (const auto& split : splits) {
        estimator_->fit(rows_of(X, split.first), values_of(y, split.first));
        const MatrixXd X_validation = rows_of(X, split.second);
        VectorXd scores;
        if (response_method_ == "decision_function") {
            scores = classifier->decision_function(X_validation);
        } else {
            MatrixXd probabilities = classifier->predict_proba(X_validation);
            scores = probabilities.col(probabilities.cols() - 1);
        }
        VectorXd y_validation = values_of(y, split.second);
        std::vector<double> thresholds = linspace(scores.minCoeff(), scores.maxCoeff(), thresholds_);
        if (almost_equal(thresholds.front(), thresholds.back())) {
            throw std::runtime_error("The classifier makes constant predictions, so the threshold cannot be tuned");
        }
        std::vector<double> metric(thresholds.size());
        for (size_t index = 0; index < thresholds.size(); ++index) {
            VectorXi predicted(y_validation.size());
            for (int row = 0; row < y_validation.size(); ++row) {
                predicted(row) = scores(row) >= thresholds[index] ? positive : negative;
            }
            metric[index] = classification_score(scoring_, y_validation, predicted, negative, positive);
        }
        fold_thresholds.push_back(std::move(thresholds));
        fold_scores.push_back(std::move(metric));
    }

    double lowest = fold_thresholds.front().front();
    double highest = fold_thresholds.front().back();
    for (const auto& thresholds : fold_thresholds) {
        lowest = std::min(lowest, thresholds.front());
        highest = std::max(highest, thresholds.back());
    }
    std::vector<double> grid = linspace(lowest, highest, thresholds_);
    best_score_ = -std::numeric_limits<double>::infinity();
    best_threshold_ = grid.front();
    for (size_t index = 0; index < grid.size(); ++index) {
        double mean = 0.0;
        for (size_t fold = 0; fold < fold_scores.size(); ++fold) {
            mean += interpolate(grid[index], fold_thresholds[fold], fold_scores[fold]);
        }
        mean /= static_cast<double>(fold_scores.size());
        if (mean > best_score_) {
            best_score_ = mean;
            best_threshold_ = grid[index];
        }
    }
    estimator_->fit(X, y);
    fitted_ = true;
    return *this;
}

VectorXi TunedThresholdClassifierCV::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TunedThresholdClassifierCV must be fitted before predict");
    }
    const auto* classifier = dynamic_cast<const Classifier*>(estimator_.get());
    VectorXd scores;
    if (response_method_ == "decision_function") {
        scores = classifier->decision_function(X);
    } else {
        MatrixXd probabilities = classifier->predict_proba(X);
        scores = probabilities.col(probabilities.cols() - 1);
    }
    const int positive = classes_.back();
    const int negative = classes_.front();
    VectorXi labels(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        labels(row) = scores(row) >= best_threshold_ ? positive : negative;
    }
    return labels;
}

MatrixXd TunedThresholdClassifierCV::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TunedThresholdClassifierCV must be fitted before predict_proba");
    }
    return dynamic_cast<const Classifier*>(estimator_.get())->predict_proba(X);
}

MatrixXd TunedThresholdClassifierCV::predict_log_proba(const MatrixXd& X) const {
    MatrixXd probabilities = predict_proba(X);
    for (int row = 0; row < probabilities.rows(); ++row) {
        for (int column = 0; column < probabilities.cols(); ++column) {
            probabilities(row, column) = std::log(std::max(probabilities(row, column), 1e-300));
        }
    }
    return probabilities;
}

VectorXd TunedThresholdClassifierCV::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TunedThresholdClassifierCV must be fitted before decision_function");
    }
    return dynamic_cast<const Classifier*>(estimator_.get())->decision_function(X);
}

Params TunedThresholdClassifierCV::get_params() const {
    return {{"scoring", scoring_},
            {"response_method", response_method_},
            {"thresholds", std::to_string(thresholds_)},
            {"cv", std::to_string(cv_)}};
}

Estimator& TunedThresholdClassifierCV::set_params(const Params& params) {
    scoring_ = utils::get_param_string(params, "scoring", scoring_);
    response_method_ = utils::get_param_string(params, "response_method", response_method_);
    thresholds_ = utils::get_param_int(params, "thresholds", thresholds_);
    cv_ = utils::get_param_int(params, "cv", cv_);
    return *this;
}

} // namespace meta
} // namespace ingenuityml
