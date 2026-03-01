#include "ingenuityml/feature_selection.hpp"
#include "ingenuityml/base.hpp"
#include "ingenuityml/metrics.hpp"
#include "ingenuityml/model_selection.hpp"
#include "ingenuityml/linear_model.hpp"
#include "ingenuityml/svm.hpp"
#include <array>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <map>
#include <set>
#include <limits>

namespace ingenuityml {
namespace feature_selection {

namespace {
std::vector<double> compute_scores(const MatrixXd& X, const VectorXd& y,
                                   const std::function<double(const VectorXd&, const VectorXd&)>& score_func) {
    std::vector<double> scores;
    scores.reserve(X.cols());
    for (int col = 0; col < X.cols(); ++col) {
        double score = score_func(X.col(col), y);
        if (std::isnan(score) || std::isinf(score)) {
            score = 0.0;
        }
        scores.push_back(score);
    }
    return scores;
}

std::vector<double> scores_to_pvalues(const std::vector<double>& scores) {
    if (scores.empty()) {
        return {};
    }
    double min_score = *std::min_element(scores.begin(), scores.end());
    double max_score = *std::max_element(scores.begin(), scores.end());
    std::vector<double> pvals(scores.size(), 1.0);
    if (max_score == min_score) {
        return pvals;
    }
    for (size_t i = 0; i < scores.size(); ++i) {
        double norm = (scores[i] - min_score) / (max_score - min_score);
        double p = 1.0 - norm;
        pvals[i] = std::min(1.0, std::max(0.0, p));
    }
    return pvals;
}

std::vector<int> select_top_k(const std::vector<double>& scores, int k) {
    std::vector<int> indices(scores.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](int a, int b) {
        return scores[a] > scores[b];
    });

    int keep = std::min(k, static_cast<int>(indices.size()));
    indices.resize(keep);
    std::sort(indices.begin(), indices.end());
    return indices;
}

std::vector<int> select_by_percentile(const std::vector<double>& scores, double percentile) {
    int n_features = static_cast<int>(scores.size());
    int k = std::max(1, static_cast<int>(std::ceil(n_features * percentile / 100.0)));
    return select_top_k(scores, k);
}

std::vector<int> select_by_threshold(const std::vector<double>& pvals, double threshold) {
    std::vector<int> selected;
    for (size_t i = 0; i < pvals.size(); ++i) {
        if (pvals[i] <= threshold) {
            selected.push_back(static_cast<int>(i));
        }
    }
    if (selected.empty() && !pvals.empty()) {
        int best = static_cast<int>(std::min_element(pvals.begin(), pvals.end()) - pvals.begin());
        selected.push_back(best);
    }
    return selected;
}

std::vector<int> select_fdr(const std::vector<double>& pvals, double alpha) {
    std::vector<std::pair<double, int>> ranked;
    ranked.reserve(pvals.size());
    for (size_t i = 0; i < pvals.size(); ++i) {
        ranked.emplace_back(pvals[i], static_cast<int>(i));
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    double threshold = -1.0;
    for (size_t i = 0; i < ranked.size(); ++i) {
        double bound = (static_cast<double>(i + 1) / ranked.size()) * alpha;
        if (ranked[i].first <= bound) {
            threshold = ranked[i].first;
        }
    }

    if (threshold < 0.0) {
        return select_by_threshold(pvals, *std::min_element(pvals.begin(), pvals.end()));
    }
    return select_by_threshold(pvals, threshold);
}

MatrixXd select_columns(const MatrixXd& X, const std::vector<int>& columns) {
    MatrixXd result(X.rows(), columns.size());
    for (size_t i = 0; i < columns.size(); ++i) {
        result.col(i) = X.col(columns[i]);
    }
    return result;
}

std::vector<double> importances_from_coef(const VectorXd& coef) {
    std::vector<double> importances(coef.size());
    for (int i = 0; i < coef.size(); ++i) {
        importances[i] = std::abs(coef(i));
    }
    return importances;
}

std::vector<double> estimator_importances(const Estimator& estimator) {
    if (auto* model = dynamic_cast<const linear_model::LinearRegression*>(&estimator)) {
        return importances_from_coef(model->coef());
    }
    if (auto* model = dynamic_cast<const linear_model::Ridge*>(&estimator)) {
        return importances_from_coef(model->coef());
    }
    if (auto* model = dynamic_cast<const linear_model::Lasso*>(&estimator)) {
        return importances_from_coef(model->coef());
    }
    if (auto* model = dynamic_cast<const linear_model::ElasticNet*>(&estimator)) {
        return importances_from_coef(model->coef());
    }
    if (auto* model = dynamic_cast<const linear_model::LogisticRegression*>(&estimator)) {
        return importances_from_coef(model->coef());
    }
    if (auto* model = dynamic_cast<const svm::SVR*>(&estimator)) {
        return importances_from_coef(model->coef());
    }
    if (auto* model = dynamic_cast<const svm::LinearSVR*>(&estimator)) {
        return importances_from_coef(model->coef());
    }
    if (auto* model = dynamic_cast<const svm::NuSVR*>(&estimator)) {
        return importances_from_coef(model->coef());
    }

    throw std::runtime_error("Estimator does not expose coefficients for feature selection");
}
} // namespace

// VarianceThreshold implementation

VarianceThreshold::VarianceThreshold(double threshold)
    : threshold_(threshold), fitted_(false) {
}

Estimator& VarianceThreshold::fit(const MatrixXd& X, const VectorXd& y) {
    if (X.rows() == 0 || X.cols() == 0) {
        throw std::invalid_argument("X cannot be empty");
    }
    selected_features_.clear();
    
    // Calculate variance for each feature
    for (int col = 0; col < X.cols(); ++col) {
        VectorXd feature = X.col(col);
        double mean = feature.mean();
        double variance = (feature.array() - mean).square().mean();
        
        if (variance > threshold_) {
            selected_features_.push_back(col);
        }
    }
    
    fitted_ = true;
    return *this;
}

MatrixXd VarianceThreshold::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("VarianceThreshold must be fitted before transform");
    }
    
    MatrixXd result(X.rows(), selected_features_.size());
    for (size_t i = 0; i < selected_features_.size(); ++i) {
        result.col(i) = X.col(selected_features_[i]);
    }
    
    return result;
}

MatrixXd VarianceThreshold::inverse_transform(const MatrixXd& X) const {
    // Not meaningful for feature selection, return original shape
    throw std::runtime_error("inverse_transform not supported for VarianceThreshold");
}

MatrixXd VarianceThreshold::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params VarianceThreshold::get_params() const {
    Params params;
    params["threshold"] = std::to_string(threshold_);
    return params;
}

Estimator& VarianceThreshold::set_params(const Params& params) {
    threshold_ = utils::get_param_double(params, "threshold", 0.0);
    return *this;
}

std::vector<int> VarianceThreshold::get_support() const {
    return selected_features_;
}

// SelectKBest implementation

SelectKBest::SelectKBest(std::function<double(const VectorXd&, const VectorXd&)> score_func, int k)
    : k_(k), score_func_(score_func), fitted_(false) {
    if (k <= 0) {
        throw std::invalid_argument("k must be positive");
    }
}

Estimator& SelectKBest::fit(const MatrixXd& X, const VectorXd& y) {
    if (k_ > X.cols()) {
        throw std::invalid_argument("k cannot be greater than number of features");
    }

    selected_features_.clear();
    scores_.clear();
    
    // Calculate scores for each feature
    std::vector<std::pair<double, int>> feature_scores;
    for (int col = 0; col < X.cols(); ++col) {
        VectorXd feature = X.col(col);
        double score = score_func_(feature, y);
        scores_.push_back(score);
        feature_scores.push_back({score, col});
    }
    
    // Sort by score (descending)
    std::sort(feature_scores.begin(), feature_scores.end(),
              [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                  return a.first > b.first;
              });
    
    // Select top k features
    int k_selected = std::min(k_, static_cast<int>(feature_scores.size()));
    for (int i = 0; i < k_selected; ++i) {
        selected_features_.push_back(feature_scores[i].second);
    }
    
    fitted_ = true;
    return *this;
}

MatrixXd SelectKBest::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SelectKBest must be fitted before transform");
    }
    
    MatrixXd result(X.rows(), selected_features_.size());
    for (size_t i = 0; i < selected_features_.size(); ++i) {
        result.col(i) = X.col(selected_features_[i]);
    }
    
    return result;
}

MatrixXd SelectKBest::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for SelectKBest");
}

MatrixXd SelectKBest::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SelectKBest::get_params() const {
    Params params;
    params["k"] = std::to_string(k_);
    return params;
}

Estimator& SelectKBest::set_params(const Params& params) {
    k_ = utils::get_param_int(params, "k", 10);
    return *this;
}

std::vector<int> SelectKBest::get_support() const {
    return selected_features_;
}

// SelectPercentile implementation

SelectPercentile::SelectPercentile(std::function<double(const VectorXd&, const VectorXd&)> score_func, int percentile)
    : percentile_(percentile), score_func_(score_func), fitted_(false) {
    if (percentile < 0 || percentile > 100) {
        throw std::invalid_argument("percentile must be between 0 and 100");
    }
}

Estimator& SelectPercentile::fit(const MatrixXd& X, const VectorXd& y) {
    selected_features_.clear();
    scores_.clear();
    
    // Calculate scores for each feature
    std::vector<std::pair<double, int>> feature_scores;
    for (int col = 0; col < X.cols(); ++col) {
        VectorXd feature = X.col(col);
        double score = score_func_(feature, y);
        scores_.push_back(score);
        feature_scores.push_back({score, col});
    }
    
    // Sort by score (descending)
    std::sort(feature_scores.begin(), feature_scores.end(),
              [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                  return a.first > b.first;
              });
    
    // Calculate number of features to keep based on percentile
    int n_features = feature_scores.size();
    int k_keep = std::max(1, static_cast<int>(std::ceil(n_features * percentile_ / 100.0)));
    
    // Select top features
    for (int i = 0; i < k_keep && i < n_features; ++i) {
        selected_features_.push_back(feature_scores[i].second);
    }
    
    fitted_ = true;
    return *this;
}

MatrixXd SelectPercentile::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SelectPercentile must be fitted before transform");
    }
    
    MatrixXd result(X.rows(), selected_features_.size());
    for (size_t i = 0; i < selected_features_.size(); ++i) {
        result.col(i) = X.col(selected_features_[i]);
    }
    
    return result;
}

MatrixXd SelectPercentile::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for SelectPercentile");
}

MatrixXd SelectPercentile::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SelectPercentile::get_params() const {
    Params params;
    params["percentile"] = std::to_string(percentile_);
    return params;
}

Estimator& SelectPercentile::set_params(const Params& params) {
    percentile_ = utils::get_param_int(params, "percentile", 10);
    return *this;
}

std::vector<int> SelectPercentile::get_support() const {
    return selected_features_;
}

// SelectFpr implementation

SelectFpr::SelectFpr(std::function<double(const VectorXd&, const VectorXd&)> score_func, double alpha)
    : alpha_(alpha), score_func_(score_func), fitted_(false) {
    if (alpha_ <= 0.0 || alpha_ >= 1.0) {
        throw std::invalid_argument("alpha must be in (0, 1)");
    }
}

Estimator& SelectFpr::fit(const MatrixXd& X, const VectorXd& y) {
    scores_ = compute_scores(X, y, score_func_);
    auto pvals = scores_to_pvalues(scores_);
    selected_features_ = select_by_threshold(pvals, alpha_);
    fitted_ = true;
    return *this;
}

MatrixXd SelectFpr::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SelectFpr must be fitted before transform");
    }
    return select_columns(X, selected_features_);
}

MatrixXd SelectFpr::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for SelectFpr");
}

MatrixXd SelectFpr::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SelectFpr::get_params() const {
    Params params;
    params["alpha"] = std::to_string(alpha_);
    return params;
}

Estimator& SelectFpr::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    return *this;
}

std::vector<int> SelectFpr::get_support() const {
    return selected_features_;
}

// SelectFdr implementation

SelectFdr::SelectFdr(std::function<double(const VectorXd&, const VectorXd&)> score_func, double alpha)
    : alpha_(alpha), score_func_(score_func), fitted_(false) {
    if (alpha_ <= 0.0 || alpha_ >= 1.0) {
        throw std::invalid_argument("alpha must be in (0, 1)");
    }
}

Estimator& SelectFdr::fit(const MatrixXd& X, const VectorXd& y) {
    scores_ = compute_scores(X, y, score_func_);
    auto pvals = scores_to_pvalues(scores_);
    selected_features_ = select_fdr(pvals, alpha_);
    fitted_ = true;
    return *this;
}

MatrixXd SelectFdr::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SelectFdr must be fitted before transform");
    }
    return select_columns(X, selected_features_);
}

MatrixXd SelectFdr::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for SelectFdr");
}

MatrixXd SelectFdr::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SelectFdr::get_params() const {
    Params params;
    params["alpha"] = std::to_string(alpha_);
    return params;
}

Estimator& SelectFdr::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    return *this;
}

std::vector<int> SelectFdr::get_support() const {
    return selected_features_;
}

// SelectFwe implementation

SelectFwe::SelectFwe(std::function<double(const VectorXd&, const VectorXd&)> score_func, double alpha)
    : alpha_(alpha), score_func_(score_func), fitted_(false) {
    if (alpha_ <= 0.0 || alpha_ >= 1.0) {
        throw std::invalid_argument("alpha must be in (0, 1)");
    }
}

Estimator& SelectFwe::fit(const MatrixXd& X, const VectorXd& y) {
    scores_ = compute_scores(X, y, score_func_);
    auto pvals = scores_to_pvalues(scores_);
    double threshold = alpha_ / std::max(1, static_cast<int>(pvals.size()));
    selected_features_ = select_by_threshold(pvals, threshold);
    fitted_ = true;
    return *this;
}

MatrixXd SelectFwe::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SelectFwe must be fitted before transform");
    }
    return select_columns(X, selected_features_);
}

MatrixXd SelectFwe::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for SelectFwe");
}

MatrixXd SelectFwe::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SelectFwe::get_params() const {
    Params params;
    params["alpha"] = std::to_string(alpha_);
    return params;
}

Estimator& SelectFwe::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    return *this;
}

std::vector<int> SelectFwe::get_support() const {
    return selected_features_;
}

// GenericUnivariateSelect implementation

GenericUnivariateSelect::GenericUnivariateSelect(std::function<double(const VectorXd&, const VectorXd&)> score_func,
                                                 const std::string& mode, double param)
    : mode_(mode), param_(param), score_func_(score_func), fitted_(false) {
}

Estimator& GenericUnivariateSelect::fit(const MatrixXd& X, const VectorXd& y) {
    scores_ = compute_scores(X, y, score_func_);

    if (mode_ == "k_best") {
        int k = static_cast<int>(param_);
        if (k <= 0) {
            throw std::invalid_argument("k must be positive for k_best mode");
        }
        selected_features_ = select_top_k(scores_, k);
    } else if (mode_ == "percentile") {
        if (param_ < 0.0 || param_ > 100.0) {
            throw std::invalid_argument("percentile must be between 0 and 100");
        }
        selected_features_ = select_by_percentile(scores_, param_);
    } else if (mode_ == "fpr") {
        auto pvals = scores_to_pvalues(scores_);
        selected_features_ = select_by_threshold(pvals, param_);
    } else if (mode_ == "fdr") {
        auto pvals = scores_to_pvalues(scores_);
        selected_features_ = select_fdr(pvals, param_);
    } else if (mode_ == "fwe") {
        auto pvals = scores_to_pvalues(scores_);
        double threshold = param_ / std::max(1, static_cast<int>(pvals.size()));
        selected_features_ = select_by_threshold(pvals, threshold);
    } else {
        throw std::invalid_argument("Unsupported mode for GenericUnivariateSelect");
    }

    fitted_ = true;
    return *this;
}

MatrixXd GenericUnivariateSelect::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("GenericUnivariateSelect must be fitted before transform");
    }
    return select_columns(X, selected_features_);
}

MatrixXd GenericUnivariateSelect::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for GenericUnivariateSelect");
}

MatrixXd GenericUnivariateSelect::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params GenericUnivariateSelect::get_params() const {
    Params params;
    params["mode"] = mode_;
    params["param"] = std::to_string(param_);
    return params;
}

Estimator& GenericUnivariateSelect::set_params(const Params& params) {
    if (params.find("mode") != params.end()) {
        mode_ = params.at("mode");
    }
    if (params.find("param") != params.end()) {
        param_ = std::stod(params.at("param"));
    }
    return *this;
}

std::vector<int> GenericUnivariateSelect::get_support() const {
    return selected_features_;
}

// SelectFromModel implementation

SelectFromModel::SelectFromModel(Estimator& estimator, double threshold, int max_features, bool prefit, int norm_order)
    : estimator_(estimator), threshold_(threshold), max_features_(max_features), prefit_(prefit), norm_order_(norm_order),
      fitted_(false) {
    if (norm_order_ < 1) {
        throw std::invalid_argument("norm_order must be at least 1");
    }
}

Estimator& SelectFromModel::fit(const MatrixXd& X, const VectorXd& y) {
    if (!prefit_) {
        estimator_.fit(X, y);
    }
    importances_ = estimator_importances(estimator_);
    if (norm_order_ != 1) {
        for (double& importance : importances_) {
            importance = std::pow(std::abs(importance), static_cast<double>(norm_order_));
        }
    }

    if (static_cast<int>(importances_.size()) != X.cols()) {
        throw std::runtime_error("Estimator importances size does not match number of features");
    }

    double threshold = threshold_;
    if (threshold <= 0.0) {
        double sum = std::accumulate(importances_.begin(), importances_.end(), 0.0);
        threshold = sum / importances_.size();
    }

    std::vector<std::pair<double, int>> ranked;
    ranked.reserve(importances_.size());
    for (size_t i = 0; i < importances_.size(); ++i) {
        ranked.emplace_back(importances_[i], static_cast<int>(i));
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    selected_features_.clear();
    for (const auto& item : ranked) {
        if (item.first >= threshold) {
            selected_features_.push_back(item.second);
        }
    }

    if (selected_features_.empty() && !ranked.empty()) {
        selected_features_.push_back(ranked.front().second);
    }

    if (max_features_ > 0 && static_cast<int>(selected_features_.size()) > max_features_) {
        selected_features_.assign(selected_features_.begin(), selected_features_.begin() + max_features_);
    }

    std::sort(selected_features_.begin(), selected_features_.end());
    fitted_ = true;
    return *this;
}

MatrixXd SelectFromModel::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SelectFromModel must be fitted before transform");
    }
    return select_columns(X, selected_features_);
}

MatrixXd SelectFromModel::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for SelectFromModel");
}

MatrixXd SelectFromModel::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SelectFromModel::get_params() const {
    Params params;
    params["threshold"] = std::to_string(threshold_);
    params["max_features"] = std::to_string(max_features_);
    return params;
}

Estimator& SelectFromModel::set_params(const Params& params) {
    if (params.find("threshold") != params.end()) {
        threshold_ = std::stod(params.at("threshold"));
    }
    if (params.find("max_features") != params.end()) {
        max_features_ = std::stoi(params.at("max_features"));
    }
    return *this;
}

std::vector<int> SelectFromModel::get_support() const {
    return selected_features_;
}

// RFE implementation

RFE::RFE(Estimator& estimator, int n_features_to_select, int step)
    : estimator_(estimator), n_features_to_select_(n_features_to_select), step_(step), fitted_(false) {
    if (step_ < 1) {
        throw std::invalid_argument("step must be at least 1");
    }
}

Estimator& RFE::fit(const MatrixXd& X, const VectorXd& y) {
    int n_features = X.cols();
    int target = n_features_to_select_ > 0 ? n_features_to_select_ : std::max(1, n_features / 2);
    if (target > n_features) {
        throw std::invalid_argument("n_features_to_select cannot be greater than number of features");
    }

    std::vector<int> features(n_features);
    std::iota(features.begin(), features.end(), 0);

    while (static_cast<int>(features.size()) > target) {
        MatrixXd X_sub = select_columns(X, features);
        estimator_.fit(X_sub, y);

        std::vector<double> importances = estimator_importances(estimator_);
        if (importances.size() != features.size()) {
            throw std::runtime_error("Estimator importances size does not match number of features");
        }

        std::vector<int> order(features.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return importances[a] < importances[b];
        });

        int remove_count = std::min(step_, static_cast<int>(features.size()) - target);
        std::set<int> remove_indices(order.begin(), order.begin() + remove_count);
        std::vector<int> next_features;
        for (size_t i = 0; i < features.size(); ++i) {
            if (!remove_indices.count(static_cast<int>(i))) {
                next_features.push_back(features[i]);
            }
        }
        features.swap(next_features);
    }

    selected_features_ = features;
    estimator_.fit(select_columns(X, selected_features_), y);
    fitted_ = true;
    return *this;
}

VectorXd RFE::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("RFE must be fitted before predict");
    }
    const auto* predictor = dynamic_cast<const Predictor*>(&estimator_);
    if (predictor == nullptr) {
        throw std::runtime_error("RFE estimator does not implement predict");
    }
    return predictor->predict(transform(X));
}

VectorXi RFE::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("RFE must be fitted before predict_classes");
    }
    const auto* classifier = dynamic_cast<const Classifier*>(&estimator_);
    if (classifier == nullptr) {
        throw std::runtime_error("RFE estimator does not implement predict_classes");
    }
    return classifier->predict_classes(transform(X));
}

MatrixXd RFE::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("RFE must be fitted before transform");
    }
    return select_columns(X, selected_features_);
}

MatrixXd RFE::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for RFE");
}

MatrixXd RFE::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params RFE::get_params() const {
    Params params;
    params["n_features_to_select"] = std::to_string(n_features_to_select_);
    params["step"] = std::to_string(step_);
    return params;
}

Estimator& RFE::set_params(const Params& params) {
    if (params.find("n_features_to_select") != params.end()) {
        n_features_to_select_ = std::stoi(params.at("n_features_to_select"));
    }
    if (params.find("step") != params.end()) {
        step_ = std::stoi(params.at("step"));
    }
    return *this;
}

std::vector<int> RFE::get_support() const {
    return selected_features_;
}

// RFECV implementation

RFECV::RFECV(Estimator& estimator, model_selection::BaseCrossValidator& cv,
             int step, const std::string& scoring, int min_features_to_select)
    : estimator_(estimator), cv_(cv), scoring_(scoring), step_(step),
      min_features_to_select_(min_features_to_select), fitted_(false) {
    if (step_ < 1) {
        throw std::invalid_argument("step must be at least 1");
    }
}

Estimator& RFECV::fit(const MatrixXd& X, const VectorXd& y) {
    int n_features = X.cols();
    int min_features = std::max(1, min_features_to_select_);
    if (min_features > n_features) {
        throw std::invalid_argument("min_features_to_select cannot be greater than number of features");
    }

    std::vector<int> features(n_features);
    std::iota(features.begin(), features.end(), 0);

    double best_score = -std::numeric_limits<double>::infinity();
    std::vector<int> best_features = features;

    while (static_cast<int>(features.size()) >= min_features) {
        MatrixXd X_sub = select_columns(X, features);
        VectorXd scores = model_selection::cross_val_score(estimator_, X_sub, y, cv_, scoring_);
        double mean_score = scores.mean();

        if (mean_score > best_score) {
            best_score = mean_score;
            best_features = features;
        }

        if (static_cast<int>(features.size()) == min_features) {
            break;
        }

        estimator_.fit(X_sub, y);
        std::vector<double> importances = estimator_importances(estimator_);

        std::vector<int> order(features.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return importances[a] < importances[b];
        });

        int remove_count = std::min(step_, static_cast<int>(features.size()) - min_features);
        std::set<int> remove_indices(order.begin(), order.begin() + remove_count);
        std::vector<int> next_features;
        for (size_t i = 0; i < features.size(); ++i) {
            if (!remove_indices.count(static_cast<int>(i))) {
                next_features.push_back(features[i]);
            }
        }
        features.swap(next_features);
    }

    selected_features_ = best_features;
    estimator_.fit(select_columns(X, selected_features_), y);
    fitted_ = true;
    return *this;
}

VectorXd RFECV::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("RFECV must be fitted before predict");
    }
    const auto* predictor = dynamic_cast<const Predictor*>(&estimator_);
    if (predictor == nullptr) {
        throw std::runtime_error("RFECV estimator does not implement predict");
    }
    return predictor->predict(transform(X));
}

MatrixXd RFECV::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("RFECV must be fitted before transform");
    }
    return select_columns(X, selected_features_);
}

MatrixXd RFECV::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for RFECV");
}

MatrixXd RFECV::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params RFECV::get_params() const {
    Params params;
    params["scoring"] = scoring_;
    params["step"] = std::to_string(step_);
    params["min_features_to_select"] = std::to_string(min_features_to_select_);
    return params;
}

Estimator& RFECV::set_params(const Params& params) {
    if (params.find("scoring") != params.end()) {
        scoring_ = params.at("scoring");
    }
    if (params.find("step") != params.end()) {
        step_ = std::stoi(params.at("step"));
    }
    if (params.find("min_features_to_select") != params.end()) {
        min_features_to_select_ = std::stoi(params.at("min_features_to_select"));
    }
    return *this;
}

std::vector<int> RFECV::get_support() const {
    return selected_features_;
}

// SequentialFeatureSelector implementation

SequentialFeatureSelector::SequentialFeatureSelector(Estimator& estimator, model_selection::BaseCrossValidator& cv,
                                                     int n_features_to_select, const std::string& direction,
                                                     const std::string& scoring, double tol)
    : estimator_(estimator), cv_(cv), scoring_(scoring), n_features_to_select_(n_features_to_select),
      direction_(direction), tol_(tol), fitted_(false) {
}

Estimator& SequentialFeatureSelector::fit(const MatrixXd& X, const VectorXd& y) {
    int n_features = X.cols();
    const bool auto_select = n_features_to_select_ <= 0;
    const bool use_tol = auto_select && std::isfinite(tol_);
    if (use_tol && tol_ < 0.0 && direction_ == "forward") {
        throw std::invalid_argument("tol must be strictly positive when doing forward selection");
    }
    int target = 0;
    if (!auto_select) {
        target = n_features_to_select_;
    } else if (use_tol) {
        target = std::max(n_features - 1, 0);
    } else {
        target = std::max(1, n_features / 2);
    }
    if (!auto_select && target >= n_features) {
        throw std::invalid_argument("n_features_to_select must be < n_features");
    }

    std::vector<int> selected;
    std::vector<int> remaining(n_features);
    std::iota(remaining.begin(), remaining.end(), 0);

    if (direction_ == "forward") {
        double previous_score = -std::numeric_limits<double>::infinity();
        while (static_cast<int>(selected.size()) < target) {
            double best_score = -std::numeric_limits<double>::infinity();
            int best_feature = -1;
            for (int feature : remaining) {
                std::vector<int> candidate = selected;
                candidate.push_back(feature);
                MatrixXd X_sub = select_columns(X, candidate);
                VectorXd scores = model_selection::cross_val_score(estimator_, X_sub, y, cv_, scoring_);
                double mean_score = scores.mean();
                if (mean_score > best_score) {
                    best_score = mean_score;
                    best_feature = feature;
                }
            }
            if (best_feature < 0) {
                break;
            }
            if (use_tol && std::isfinite(previous_score) && best_score < previous_score + tol_) {
                break;
            }
            previous_score = best_score;
            selected.push_back(best_feature);
            remaining.erase(std::remove(remaining.begin(), remaining.end(), best_feature), remaining.end());
        }
    } else if (direction_ == "backward") {
        selected = remaining;
        double previous_score = -std::numeric_limits<double>::infinity();
        const int keep = use_tol ? 1 : target;
        while (static_cast<int>(selected.size()) > keep) {
            double best_score = -std::numeric_limits<double>::infinity();
            int worst_feature = -1;
            for (int feature : selected) {
                std::vector<int> candidate = selected;
                candidate.erase(std::remove(candidate.begin(), candidate.end(), feature), candidate.end());
                MatrixXd X_sub = select_columns(X, candidate);
                VectorXd scores = model_selection::cross_val_score(estimator_, X_sub, y, cv_, scoring_);
                double mean_score = scores.mean();
                if (mean_score > best_score) {
                    best_score = mean_score;
                    worst_feature = feature;
                }
            }
            if (worst_feature < 0) {
                break;
            }
            if (use_tol && std::isfinite(previous_score) && best_score < previous_score + tol_) {
                break;
            }
            previous_score = best_score;
            selected.erase(std::remove(selected.begin(), selected.end(), worst_feature), selected.end());
        }
    } else {
        throw std::invalid_argument("direction must be 'forward' or 'backward'");
    }

    selected_features_ = selected;
    std::sort(selected_features_.begin(), selected_features_.end());
    fitted_ = true;
    return *this;
}

MatrixXd SequentialFeatureSelector::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SequentialFeatureSelector must be fitted before transform");
    }
    return select_columns(X, selected_features_);
}

MatrixXd SequentialFeatureSelector::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("inverse_transform not supported for SequentialFeatureSelector");
}

MatrixXd SequentialFeatureSelector::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SequentialFeatureSelector::get_params() const {
    Params params;
    params["scoring"] = scoring_;
    params["n_features_to_select"] = std::to_string(n_features_to_select_);
    params["direction"] = direction_;
    params["tol"] = std::to_string(tol_);
    return params;
}

Estimator& SequentialFeatureSelector::set_params(const Params& params) {
    if (params.find("scoring") != params.end()) {
        scoring_ = params.at("scoring");
    }
    if (params.find("n_features_to_select") != params.end()) {
        n_features_to_select_ = std::stoi(params.at("n_features_to_select"));
    }
    if (params.find("direction") != params.end()) {
        direction_ = params.at("direction");
    }
    if (params.find("tol") != params.end()) {
        tol_ = std::stod(params.at("tol"));
    }
    return *this;
}

std::vector<int> SequentialFeatureSelector::get_support() const {
    return selected_features_;
}

// Scoring functions implementation

namespace scores {

double f_classif(const VectorXd& X_feature, const VectorXd& y) {
    // One-way ANOVA F, the same statistic as sklearn.feature_selection.f_classif.
    VectorXi y_int = y.cast<int>();
    
    // Calculate between-group and within-group variance
    std::unordered_map<int, std::vector<double>> groups;
    for (int i = 0; i < X_feature.size(); ++i) {
        groups[y_int(i)].push_back(X_feature(i));
    }
    
    if (groups.size() < 2) {
        return 0.0;
    }
    
    // Calculate group means
    double overall_mean = X_feature.mean();
    double between_var = 0.0;
    double within_var = 0.0;
    
    for (const auto& [label, values] : groups) {
        double group_mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
        between_var += values.size() * (group_mean - overall_mean) * (group_mean - overall_mean);
        
        for (double val : values) {
            within_var += (val - group_mean) * (val - group_mean);
        }
    }
    
    between_var /= (groups.size() - 1);
    if (X_feature.size() > groups.size()) {
        within_var /= (X_feature.size() - groups.size());
    }
    
    if (within_var == 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    
    return between_var / within_var;
}

double f_regression(const VectorXd& X_feature, const VectorXd& y) {
    // sklearn f_regression: F = r^2 * (n - 2) / (1 - r^2), centered Pearson r.
    const int n = static_cast<int>(X_feature.size());
    if (n < 3) {
        return 0.0;
    }
    double x_mean = X_feature.mean();
    double y_mean = y.mean();
    double numerator = 0.0;
    double x_var = 0.0;
    double y_var = 0.0;
    for (int i = 0; i < n; ++i) {
        double x_diff = X_feature(i) - x_mean;
        double y_diff = y(i) - y_mean;
        numerator += x_diff * y_diff;
        x_var += x_diff * x_diff;
        y_var += y_diff * y_diff;
    }
    if (x_var <= 0.0 || y_var <= 0.0) {
        return 0.0;
    }
    double r = numerator / std::sqrt(x_var * y_var);
    double r2 = std::min(1.0, r * r);
    if (r2 >= 1.0 - 1e-15) {
        return std::numeric_limits<double>::infinity();
    }
    return r2 * static_cast<double>(n - 2) / (1.0 - r2);
}

namespace {

bool nearly_integer(double value) {
    return std::abs(value - std::round(value)) < 1e-8;
}

double discrete_mutual_info(const std::vector<int>& x_labels, const std::vector<int>& y_labels) {
    const double n = static_cast<double>(x_labels.size());
    if (n <= 0.0) {
        return 0.0;
    }
    std::map<std::pair<int, int>, double> joint;
    std::map<int, double> px;
    std::map<int, double> py;
    for (size_t i = 0; i < x_labels.size(); ++i) {
        joint[{x_labels[i], y_labels[i]}] += 1.0;
        px[x_labels[i]] += 1.0;
        py[y_labels[i]] += 1.0;
    }
    double mi = 0.0;
    for (const auto& [key, count] : joint) {
        double pxy = count / n;
        double p_x = px[key.first] / n;
        double p_y = py[key.second] / n;
        mi += pxy * std::log(pxy / (p_x * p_y));
    }
    return mi;
}

std::vector<int> labels_for_mi(const VectorXd& values) {
    std::vector<int> labels(static_cast<size_t>(values.size()));
    bool discrete = true;
    for (int i = 0; i < values.size(); ++i) {
        if (!nearly_integer(values(i))) {
            discrete = false;
            break;
        }
    }
    if (discrete) {
        for (int i = 0; i < values.size(); ++i) {
            labels[static_cast<size_t>(i)] = static_cast<int>(std::llround(values(i)));
        }
        return labels;
    }
    const int n_bins = std::max(2, static_cast<int>(std::sqrt(static_cast<double>(values.size()))));
    double min_val = values.minCoeff();
    double max_val = values.maxCoeff();
    double width = (max_val - min_val) / static_cast<double>(n_bins);
    if (width <= 0.0) {
        std::fill(labels.begin(), labels.end(), 0);
        return labels;
    }
    for (int i = 0; i < values.size(); ++i) {
        int bin = static_cast<int>((values(i) - min_val) / width);
        labels[static_cast<size_t>(i)] = std::min(n_bins - 1, std::max(0, bin));
    }
    return labels;
}

class NumpyStream {
public:
    explicit NumpyStream(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    double random() {
        const double high = static_cast<double>(next() >> 5) * 67108864.0;
        const double low = static_cast<double>(next() >> 6);
        return (high + low) / 9007199254740992.0;
    }

    double standard_normal() {
        if (has_gauss_) {
            has_gauss_ = false;
            return cached_gauss_;
        }
        double x1 = 0.0;
        double x2 = 0.0;
        double radius = 0.0;
        do {
            x1 = 2.0 * random() - 1.0;
            x2 = 2.0 * random() - 1.0;
            radius = x1 * x1 + x2 * x2;
        } while (radius >= 1.0 || radius == 0.0);
        const double factor = std::sqrt(-2.0 * std::log(radius) / radius);
        cached_gauss_ = factor * x1;
        has_gauss_ = true;
        return factor * x2;
    }

private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;
    bool has_gauss_ = false;
    double cached_gauss_ = 0.0;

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

double population_scale(double sum_of_squares, double sum, int count) {
    const double mean = sum / static_cast<double>(count);
    double variance = sum_of_squares / static_cast<double>(count) - mean * mean;
    if (variance < 0.0) {
        variance = 0.0;
    }
    const double deviation = std::sqrt(variance);
    return deviation == 0.0 ? 1.0 : deviation;
}

double digamma_positive(int value) {
    constexpr double euler = 0.5772156649015328606;
    double result = -euler;
    for (int term = 1; term < value; ++term) {
        result += 1.0 / static_cast<double>(term);
    }
    return result;
}

} // namespace

double mutual_info_classif(const VectorXd& X_feature, const VectorXd& y) {
    // Discrete mutual information in nats. Integer features match
    // sklearn mutual_info_classif(..., discrete_features=True).
    return discrete_mutual_info(labels_for_mi(X_feature), labels_for_mi(y));
}

double mutual_info_regression(const VectorXd& X_feature, const VectorXd& y, int n_neighbors, int random_state) {
    if (X_feature.size() != y.size()) {
        throw std::invalid_argument("X_feature and y must have the same number of samples");
    }
    if (n_neighbors < 1) {
        throw std::invalid_argument("n_neighbors must be at least 1");
    }
    const int n_samples = static_cast<int>(X_feature.size());
    if (n_samples <= n_neighbors) {
        throw std::invalid_argument("n_neighbors must be smaller than the number of samples");
    }
    double feature_sum = 0.0;
    double feature_square = 0.0;
    double target_sum = 0.0;
    double target_square = 0.0;
    for (int row = 0; row < n_samples; ++row) {
        feature_sum += X_feature(row);
        feature_square += X_feature(row) * X_feature(row);
        target_sum += y(row);
        target_square += y(row) * y(row);
    }
    const double feature_scale = population_scale(feature_square, feature_sum, n_samples);
    const double target_scale = population_scale(target_square, target_sum, n_samples);
    std::vector<double> feature(static_cast<size_t>(n_samples));
    std::vector<double> target(static_cast<size_t>(n_samples));
    double feature_abs = 0.0;
    double target_abs = 0.0;
    for (int row = 0; row < n_samples; ++row) {
        feature[static_cast<size_t>(row)] = X_feature(row) / feature_scale;
        target[static_cast<size_t>(row)] = y(row) / target_scale;
        feature_abs += std::abs(feature[static_cast<size_t>(row)]);
        target_abs += std::abs(target[static_cast<size_t>(row)]);
    }
    const double feature_noise = 1e-10 * std::max(1.0, feature_abs / static_cast<double>(n_samples));
    const double target_noise = 1e-10 * std::max(1.0, target_abs / static_cast<double>(n_samples));
    NumpyStream rng(static_cast<uint32_t>(random_state < 0 ? 0 : random_state));
    for (int row = 0; row < n_samples; ++row) {
        feature[static_cast<size_t>(row)] += feature_noise * rng.standard_normal();
    }
    for (int row = 0; row < n_samples; ++row) {
        target[static_cast<size_t>(row)] += target_noise * rng.standard_normal();
    }

    double neighbor_x = 0.0;
    double neighbor_y = 0.0;
    std::vector<double> distances(static_cast<size_t>(n_samples - 1));
    for (int row = 0; row < n_samples; ++row) {
        int cursor = 0;
        for (int other = 0; other < n_samples; ++other) {
            if (other == row) {
                continue;
            }
            const double dx = std::abs(feature[static_cast<size_t>(row)] - feature[static_cast<size_t>(other)]);
            const double dy = std::abs(target[static_cast<size_t>(row)] - target[static_cast<size_t>(other)]);
            distances[static_cast<size_t>(cursor++)] = std::max(dx, dy);
        }
        std::nth_element(distances.begin(), distances.begin() + (n_neighbors - 1), distances.end());
        const double radius = std::nextafter(distances[static_cast<size_t>(n_neighbors - 1)], 0.0);
        int count_x = 0;
        int count_y = 0;
        for (int other = 0; other < n_samples; ++other) {
            if (other == row) {
                continue;
            }
            if (std::abs(feature[static_cast<size_t>(row)] - feature[static_cast<size_t>(other)]) <= radius) {
                ++count_x;
            }
            if (std::abs(target[static_cast<size_t>(row)] - target[static_cast<size_t>(other)]) <= radius) {
                ++count_y;
            }
        }
        neighbor_x += digamma_positive(count_x + 1);
        neighbor_y += digamma_positive(count_y + 1);
    }
    const double mi = digamma_positive(n_samples) + digamma_positive(n_neighbors) -
                      neighbor_x / static_cast<double>(n_samples) - neighbor_y / static_cast<double>(n_samples);
    return std::max(0.0, mi);
}

double chi2(const VectorXd& X_feature, const VectorXi& y) {
    // sklearn chi2: observed class sums of a non-negative feature versus
    // expected sums under class-frequency independence.
    const int n = static_cast<int>(X_feature.size());
    if (n == 0) {
        return 0.0;
    }
    std::map<int, double> observed;
    std::map<int, double> class_count;
    double feature_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (X_feature(i) < 0.0) {
            throw std::invalid_argument("chi2 requires non-negative features");
        }
        int label = y(i);
        observed[label] += X_feature(i);
        class_count[label] += 1.0;
        feature_sum += X_feature(i);
    }
    if (feature_sum <= 0.0) {
        return 0.0;
    }
    double chi2_stat = 0.0;
    const double n_d = static_cast<double>(n);
    for (const auto& [label, obs] : observed) {
        double expected = (class_count[label] / n_d) * feature_sum;
        if (expected > 0.0) {
            double diff = obs - expected;
            chi2_stat += (diff * diff) / expected;
        }
    }
    return chi2_stat;
}

} // namespace scores

} // namespace feature_selection
} // namespace ingenuityml
