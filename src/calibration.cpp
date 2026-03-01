#include "ingenuityml/calibration.hpp"
#include "ingenuityml/model_selection.hpp"
#include "ingenuityml/neural_network.hpp"
#include "ingenuityml/tree.hpp"
#include <algorithm>
#include <cmath>
#include <set>

namespace {
double stable_expit(double value) {
    if (value >= 0.0) {
        const double tail = std::exp(-value);
        return 1.0 / (1.0 + tail);
    }
    const double tail = std::exp(value);
    return tail / (1.0 + tail);
}

std::pair<double, double> fit_platt(const ingenuityml::VectorXd& scores, const ingenuityml::VectorXd& labels,
                                    const ingenuityml::VectorXd& sample_weight = ingenuityml::VectorXd()) {
    const int n_samples = static_cast<int>(scores.size());
    double negative = 0.0;
    double positive = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        const double weight = sample_weight.size() == n_samples ? sample_weight(i) : 1.0;
        if (labels(i) > 0.0) {
            positive += weight;
        } else {
            negative += weight;
        }
    }
    ingenuityml::VectorXd target(n_samples);
    ingenuityml::VectorXd features = scores;
    double scale = 1.0;
    const double max_abs = features.cwiseAbs().maxCoeff();
    if (max_abs >= 30.0) {
        scale = max_abs;
        features /= scale;
    }
    for (int i = 0; i < n_samples; ++i) {
        target(i) = labels(i) > 0.0 ? (positive + 1.0) / (positive + 2.0) : 1.0 / (negative + 2.0);
    }
    double slope = 0.0;
    double offset = std::log((negative + 1.0) / (positive + 1.0));
    for (int iter = 0; iter < 100; ++iter) {
        double grad_slope = 0.0;
        double grad_offset = 0.0;
        double hess_slope = 0.0;
        double hess_cross = 0.0;
        double hess_offset = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            const double row_weight = sample_weight.size() == n_samples ? sample_weight(i) : 1.0;
            const double probability = stable_expit(-(slope * features(i) + offset));
            const double residual = probability - target(i);
            const double weight = std::max(probability * (1.0 - probability), 1e-12) * row_weight;
            grad_slope += row_weight * residual * (-features(i));
            grad_offset += row_weight * -residual;
            hess_slope += weight * features(i) * features(i);
            hess_cross += weight * features(i);
            hess_offset += weight;
        }
        if (std::hypot(grad_slope, grad_offset) < 1e-10) {
            break;
        }
        const double determinant = hess_slope * hess_offset - hess_cross * hess_cross;
        if (std::abs(determinant) < 1e-18) {
            break;
        }
        const double step_slope = (-hess_offset * grad_slope + hess_cross * grad_offset) / determinant;
        const double step_offset = (hess_cross * grad_slope - hess_slope * grad_offset) / determinant;
        slope += step_slope;
        offset += step_offset;
    }
    return {slope / scale, offset};
}

ingenuityml::MatrixXd rows_at(const ingenuityml::MatrixXd& source, const std::vector<int>& indices) {
    ingenuityml::MatrixXd result(static_cast<int>(indices.size()), source.cols());
    for (size_t i = 0; i < indices.size(); ++i) {
        result.row(static_cast<int>(i)) = source.row(indices[i]);
    }
    return result;
}

ingenuityml::VectorXd values_at(const ingenuityml::VectorXd& source, const std::vector<int>& indices) {
    ingenuityml::VectorXd result(static_cast<int>(indices.size()));
    for (size_t i = 0; i < indices.size(); ++i) {
        result(static_cast<int>(i)) = source(indices[i]);
    }
    return result;
}
}  // namespace

namespace ingenuityml {
namespace calibration {

CalibratedClassifierCV::CalibratedClassifierCV(
    std::shared_ptr<Classifier> base_estimator,
    const std::string& method,
    int cv,
    bool ensemble,
    ClassifierFactory clone
) : base_estimator_(base_estimator), method_(method), cv_(cv), ensemble_(ensemble), clone_(std::move(clone)), fitted_(false) {
    if (!base_estimator_) {
        throw std::invalid_argument("Base estimator must not be null");
    }
    if (method_ != "sigmoid" && method_ != "isotonic") {
        throw std::invalid_argument("Method must be 'sigmoid' or 'isotonic'");
    }
}

namespace {
void fit_base(ingenuityml::Classifier& classifier, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y,
              const ingenuityml::Params& fit_params, const ingenuityml::VectorXd& sample_weight) {
    auto* estimator = dynamic_cast<ingenuityml::Estimator*>(&classifier);
    if (estimator == nullptr) {
        throw std::runtime_error("Base estimator must inherit from both Estimator and Classifier");
    }
    if (!fit_params.empty()) {
        estimator->set_params(fit_params);
    }
    if (sample_weight.size() == y.size()) {
        if (auto* tree = dynamic_cast<ingenuityml::tree::DecisionTreeClassifier*>(&classifier)) {
            tree->fit(X, y, sample_weight);
            return;
        }
        if (auto* network = dynamic_cast<ingenuityml::neural_network::MLPClassifier*>(&classifier)) {
            network->fit(X, y, sample_weight);
            return;
        }
    }
    estimator->fit(X, y);
}
}  // namespace

Estimator& CalibratedClassifierCV::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, y);
}

Estimator& CalibratedClassifierCV::fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params) {
    fit_params_ = fit_params;
    return fit(X, y);
}

Estimator& CalibratedClassifierCV::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if (cv_ < 2) {
        throw std::invalid_argument("cv must be at least 2");
    }
    Estimator* estimator = dynamic_cast<Estimator*>(base_estimator_.get());
    if (estimator == nullptr) {
        throw std::runtime_error("Base estimator must inherit from both Estimator and Classifier");
    }

    std::set<int> unique_classes;
    for (int i = 0; i < y.size(); ++i) {
        unique_classes.insert(static_cast<int>(std::lround(y(i))));
    }
    classes_.resize(static_cast<int>(unique_classes.size()));
    int class_index = 0;
    for (int label : unique_classes) {
        classes_(class_index++) = label;
    }
    if (classes_.size() < 2) {
        throw std::invalid_argument("Calibration requires at least two classes");
    }
    binary_scores_ = classes_.size() == 2;
    const int n_maps = binary_scores_ ? 1 : static_cast<int>(classes_.size());
    folds_.clear();
    if (ensemble_) {
        if (!clone_) {
            throw std::invalid_argument("ensemble=True requires a cloneable base estimator");
        }
        model_selection::StratifiedKFold splitter(cv_, false, -1);
        for (const auto& split : splitter.split(X, y)) {
            FoldModel fold;
            fold.estimator = clone_();
            Estimator* fold_estimator = dynamic_cast<Estimator*>(fold.estimator.get());
            if (fold_estimator == nullptr) {
                throw std::runtime_error("Base estimator must inherit from both Estimator and Classifier");
            }
            fit_base(*fold.estimator, rows_at(X, split.first), values_at(y, split.first), fit_params_,
                     sample_weight_.size() == y.size() ? values_at(sample_weight_, split.first) : VectorXd());
            const MatrixXd X_test = rows_at(X, split.second);
            const VectorXd y_test = values_at(y, split.second);
            MatrixXd held_out(y_test.size(), n_maps);
            if (binary_scores_) {
                const VectorXd scores = fold.estimator->decision_function(X_test);
                for (int row = 0; row < scores.size(); ++row) {
                    held_out(row, 0) = scores(row);
                }
            } else {
                held_out = fold.estimator->predict_proba(X_test);
            }
            fold.slope.assign(static_cast<size_t>(n_maps), 0.0);
            fold.offset.assign(static_cast<size_t>(n_maps), 0.0);
            fold.isotonic.assign(static_cast<size_t>(n_maps), isotonic::IsotonicRegression(true));
            for (int map = 0; map < n_maps; ++map) {
                const int positive_label = binary_scores_ ? classes_(1) : classes_(map);
                VectorXd indicators(y_test.size());
                for (int row = 0; row < y_test.size(); ++row) {
                    indicators(row) = std::lround(y_test(row)) == positive_label ? 1.0 : 0.0;
                }
                const VectorXd fold_weight = sample_weight_.size() == y.size() ? values_at(sample_weight_, split.second) : VectorXd();
                if (method_ == "sigmoid") {
                    const auto coefficients = fit_platt(held_out.col(map), indicators, fold_weight);
                    fold.slope[static_cast<size_t>(map)] = coefficients.first;
                    fold.offset[static_cast<size_t>(map)] = coefficients.second;
                } else {
                    MatrixXd column = held_out.col(map);
                    if (fold_weight.size() == indicators.size()) {
                        fold.isotonic[static_cast<size_t>(map)].fit(column, indicators, fold_weight);
                    } else {
                        fold.isotonic[static_cast<size_t>(map)].fit(column, indicators);
                    }
                }
            }
            folds_.push_back(std::move(fold));
        }
        fitted_ = true;
        return *this;
    }
    slope_.assign(static_cast<size_t>(n_maps), 0.0);
    offset_.assign(static_cast<size_t>(n_maps), 0.0);
    isotonic_.assign(static_cast<size_t>(n_maps), isotonic::IsotonicRegression(true));

    model_selection::StratifiedKFold splitter(cv_, false, -1);
    const auto splits = splitter.split(X, y);
    MatrixXd held_out = MatrixXd::Zero(y.size(), n_maps);
    for (const auto& split : splits) {
        fit_base(*base_estimator_, rows_at(X, split.first), values_at(y, split.first), fit_params_,
                 sample_weight_.size() == y.size() ? values_at(sample_weight_, split.first) : VectorXd());
        const MatrixXd X_test = rows_at(X, split.second);
        if (binary_scores_) {
            const VectorXd scores = base_estimator_->decision_function(X_test);
            for (size_t i = 0; i < split.second.size(); ++i) {
                held_out(split.second[i], 0) = scores(static_cast<int>(i));
            }
        } else {
            const MatrixXd probabilities = base_estimator_->predict_proba(X_test);
            for (size_t i = 0; i < split.second.size(); ++i) {
                held_out.row(split.second[i]) = probabilities.row(static_cast<int>(i));
            }
        }
    }
    fit_base(*base_estimator_, X, y, fit_params_, sample_weight_);

    for (int map = 0; map < n_maps; ++map) {
        const int positive_label = binary_scores_ ? classes_(1) : classes_(map);
        VectorXd indicators(y.size());
        for (int i = 0; i < y.size(); ++i) {
            indicators(i) = std::lround(y(i)) == positive_label ? 1.0 : 0.0;
        }
        if (method_ == "sigmoid") {
            const auto coefficients = fit_platt(held_out.col(map), indicators, sample_weight_);
            slope_[static_cast<size_t>(map)] = coefficients.first;
            offset_[static_cast<size_t>(map)] = coefficients.second;
        } else {
            MatrixXd column = held_out.col(map);
            if (sample_weight_.size() == indicators.size()) {
                isotonic_[static_cast<size_t>(map)].fit(column, indicators, sample_weight_);
            } else {
                isotonic_[static_cast<size_t>(map)].fit(column, indicators);
            }
        }
    }
    fitted_ = true;
    return *this;
}

VectorXi CalibratedClassifierCV::predict_classes(const MatrixXd& X) const {
    const MatrixXd probabilities = predict_proba(X);
    VectorXi predictions(X.rows());
    for (int i = 0; i < probabilities.rows(); ++i) {
        Eigen::Index best = 0;
        probabilities.row(i).maxCoeff(&best);
        predictions(i) = classes_(static_cast<int>(best));
    }
    return predictions;
}

MatrixXd CalibratedClassifierCV::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("CalibratedClassifierCV must be fitted before predict_proba");
    }
    validation::check_X(X);
    const int n_samples = static_cast<int>(X.rows());
    const int n_classes = static_cast<int>(classes_.size());
    if (ensemble_) {
        MatrixXd mean = MatrixXd::Zero(n_samples, n_classes);
        for (const FoldModel& fold : folds_) {
            MatrixXd probabilities = MatrixXd::Zero(n_samples, n_classes);
            auto apply_map = [&](int map, double score) {
                if (method_ == "sigmoid") {
                    return stable_expit(-(fold.slope[static_cast<size_t>(map)] * score + fold.offset[static_cast<size_t>(map)]));
                }
                MatrixXd column(1, 1);
                column(0, 0) = score;
                return fold.isotonic[static_cast<size_t>(map)].predict(column)(0);
            };
            if (binary_scores_) {
                const VectorXd scores = fold.estimator->decision_function(X);
                for (int row = 0; row < n_samples; ++row) {
                    const double positive = std::min(1.0, std::max(0.0, apply_map(0, scores(row))));
                    probabilities(row, 1) = positive;
                    probabilities(row, 0) = 1.0 - positive;
                }
            } else {
                const MatrixXd raw = fold.estimator->predict_proba(X);
                for (int row = 0; row < n_samples; ++row) {
                    for (int cls = 0; cls < n_classes; ++cls) {
                        probabilities(row, cls) = std::min(1.0, std::max(0.0, apply_map(cls, raw(row, cls))));
                    }
                    const double total = probabilities.row(row).sum();
                    if (total > 0.0) {
                        probabilities.row(row) /= total;
                    } else {
                        probabilities.row(row).setConstant(1.0 / static_cast<double>(n_classes));
                    }
                }
            }
            mean += probabilities;
        }
        mean /= static_cast<double>(folds_.size());
        return mean;
    }
    MatrixXd probabilities = MatrixXd::Zero(n_samples, n_classes);
    auto apply_map = [&](int map, double score) {
        if (method_ == "sigmoid") {
            return stable_expit(-(slope_[static_cast<size_t>(map)] * score + offset_[static_cast<size_t>(map)]));
        }
        MatrixXd column(1, 1);
        column(0, 0) = score;
        return isotonic_[static_cast<size_t>(map)].predict(column)(0);
    };
    if (binary_scores_) {
        const VectorXd scores = base_estimator_->decision_function(X);
        for (int i = 0; i < n_samples; ++i) {
            double positive = apply_map(0, scores(i));
            positive = std::min(1.0, std::max(0.0, positive));
            probabilities(i, 1) = positive;
            probabilities(i, 0) = 1.0 - positive;
        }
        return probabilities;
    }
    const MatrixXd raw = base_estimator_->predict_proba(X);
    for (int i = 0; i < n_samples; ++i) {
        for (int cls = 0; cls < n_classes; ++cls) {
            probabilities(i, cls) = std::min(1.0, std::max(0.0, apply_map(cls, raw(i, cls))));
        }
        const double total = probabilities.row(i).sum();
        if (total > 0.0) {
            probabilities.row(i) /= total;
        } else {
            probabilities.row(i).setConstant(1.0 / static_cast<double>(n_classes));
        }
    }
    return probabilities;
}

VectorXd CalibratedClassifierCV::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("CalibratedClassifierCV must be fitted before decision_function");
    }
    return base_estimator_->decision_function(X);
}

Params CalibratedClassifierCV::get_params() const {
    Params params;
    params["method"] = method_;
    params["cv"] = std::to_string(cv_);
    return params;
}

Estimator& CalibratedClassifierCV::set_params(const Params& params) {
    method_ = utils::get_param_string(params, "method", method_);
    cv_ = utils::get_param_int(params, "cv", cv_);
    return *this;
}

} // namespace calibration
} // namespace ingenuityml

