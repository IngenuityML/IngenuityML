#include "ingenuityml/naive_bayes_variants.hpp"
#include "ingenuityml/base.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace ingenuityml {
namespace naive_bayes {

namespace {

VectorXi sorted_classes(const VectorXd& y) {
    std::set<int> labels;
    for (int row = 0; row < y.size(); ++row) {
        labels.insert(static_cast<int>(y(row)));
    }
    VectorXi classes(static_cast<int>(labels.size()));
    int index = 0;
    for (int label : labels) {
        classes(index++) = label;
    }
    return classes;
}

int class_index(const VectorXi& classes, int label) {
    for (int index = 0; index < classes.size(); ++index) {
        if (classes(index) == label) {
            return index;
        }
    }
    return -1;
}

MatrixXd class_indicators(const VectorXd& y, const VectorXi& classes, const VectorXd& sample_weight, bool weighted) {
    if (weighted && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    MatrixXd indicators = MatrixXd::Zero(y.size(), classes.size());
    for (int row = 0; row < y.size(); ++row) {
        const int index = class_index(classes, static_cast<int>(y(row)));
        if (index < 0) {
            throw std::invalid_argument("y contains a class that was not provided");
        }
        indicators(row, index) = weighted ? sample_weight(row) : 1.0;
    }
    return indicators;
}

void require_nonnegative(const MatrixXd& X, const char* name) {
    if ((X.array() < 0.0).any()) {
        throw std::invalid_argument(std::string(name) + " input X must be non-negative");
    }
}

double resolved_smoothing(double alpha, bool force_alpha) {
    if (alpha < 0.0) {
        throw std::invalid_argument("alpha must be non-negative");
    }
    if (alpha < 1e-10 && !force_alpha) {
        return 1e-10;
    }
    return alpha;
}

VectorXd class_log_prior(const VectorXd& class_count, bool fit_prior, bool has_class_prior, const VectorXd& class_prior) {
    const int n_classes = static_cast<int>(class_count.size());
    if (has_class_prior) {
        if (class_prior.size() != n_classes) {
            throw std::invalid_argument("Number of priors must match number of classes.");
        }
        return class_prior.array().log().matrix();
    }
    if (!fit_prior) {
        return VectorXd::Constant(n_classes, -std::log(static_cast<double>(n_classes)));
    }
    const double total = class_count.sum();
    VectorXd prior(n_classes);
    for (int index = 0; index < n_classes; ++index) {
        prior(index) = std::log(class_count(index)) - std::log(total);
    }
    return prior;
}

MatrixXd log_probabilities(const MatrixXd& joint) {
    MatrixXd log_proba(joint.rows(), joint.cols());
    for (int row = 0; row < joint.rows(); ++row) {
        const double maximum = joint.row(row).maxCoeff();
        double sum = 0.0;
        for (int column = 0; column < joint.cols(); ++column) {
            sum += std::exp(joint(row, column) - maximum);
        }
        const double normalizer = maximum + std::log(sum);
        for (int column = 0; column < joint.cols(); ++column) {
            log_proba(row, column) = joint(row, column) - normalizer;
        }
    }
    return log_proba;
}

MatrixXd probabilities_from_log(const MatrixXd& log_proba) {
    return log_proba.array().exp().matrix();
}

VectorXi predict_from_joint(const MatrixXd& joint, const VectorXi& classes) {
    VectorXi predictions(joint.rows());
    for (int row = 0; row < joint.rows(); ++row) {
        int best = 0;
        for (int column = 1; column < joint.cols(); ++column) {
            if (joint(row, column) > joint(row, best)) {
                best = column;
            }
        }
        predictions(row) = classes(best);
    }
    return predictions;
}

VectorXd decision_from_joint(const MatrixXd& joint) {
    VectorXd decision(joint.rows());
    for (int row = 0; row < joint.rows(); ++row) {
        decision(row) = joint.row(row).maxCoeff();
    }
    return decision;
}

}

MultinomialNB::MultinomialNB(double alpha, bool fit_prior, bool force_alpha, const VectorXd& class_prior, bool has_class_prior)
    : alpha_(alpha), fit_prior_(fit_prior), force_alpha_(force_alpha), has_class_prior_(has_class_prior),
      class_prior_(class_prior), fitted_(false) {}

double MultinomialNB::resolved_alpha() const { return resolved_smoothing(alpha_, force_alpha_); }

Estimator& MultinomialNB::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd(), false);
}

Estimator& MultinomialNB::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool has_sample_weight) {
    validation::check_X_y(X, y);
    require_nonnegative(X, "MultinomialNB");
    classes_ = sorted_classes(y);
    class_count_ = VectorXd::Zero(classes_.size());
    feature_count_ = MatrixXd::Zero(classes_.size(), X.cols());
    fitted_ = true;
    return partial_fit(X, y, classes_, true, sample_weight, has_sample_weight);
}

Estimator& MultinomialNB::partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXi& classes, bool has_classes,
                                      const VectorXd& sample_weight, bool has_sample_weight) {
    validation::check_X_y(X, y);
    require_nonnegative(X, "MultinomialNB");
    if (!fitted_) {
        if (!has_classes) {
            throw std::invalid_argument("classes must be provided on the first partial_fit");
        }
        classes_ = classes;
        class_count_ = VectorXd::Zero(classes_.size());
        feature_count_ = MatrixXd::Zero(classes_.size(), X.cols());
        fitted_ = true;
    }
    if (X.cols() != feature_count_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    const MatrixXd indicators = class_indicators(y, classes_, sample_weight, has_sample_weight);
    class_count_ += indicators.colwise().sum().transpose();
    feature_count_ += indicators.transpose() * X;
    update_probabilities();
    return *this;
}

void MultinomialNB::update_probabilities() {
    const double alpha = resolved_alpha();
    const MatrixXd smoothed = feature_count_.array() + alpha;
    class_log_prior_ = class_log_prior(class_count_, fit_prior_, has_class_prior_, class_prior_);
    feature_log_prob_ = MatrixXd(smoothed.rows(), smoothed.cols());
    for (int row = 0; row < smoothed.rows(); ++row) {
        const double denominator = smoothed.row(row).sum();
        for (int column = 0; column < smoothed.cols(); ++column) {
            feature_log_prob_(row, column) = std::log(smoothed(row, column)) - std::log(denominator);
        }
    }
}

MatrixXd MultinomialNB::joint_log_likelihood(const MatrixXd& X) const {
    if (X.cols() != feature_log_prob_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    MatrixXd joint = X * feature_log_prob_.transpose();
    joint.rowwise() += class_log_prior_.transpose();
    return joint;
}

VectorXi MultinomialNB::predict_classes(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("MultinomialNB must be fitted before predict");
    validation::check_X(X);
    return predict_from_joint(joint_log_likelihood(X), classes_);
}

MatrixXd MultinomialNB::predict_log_proba(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("MultinomialNB must be fitted before predict_log_proba");
    validation::check_X(X);
    return log_probabilities(joint_log_likelihood(X));
}

MatrixXd MultinomialNB::predict_proba(const MatrixXd& X) const {
    return probabilities_from_log(predict_log_proba(X));
}

VectorXd MultinomialNB::decision_function(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("MultinomialNB must be fitted before decision_function");
    validation::check_X(X);
    return decision_from_joint(joint_log_likelihood(X));
}

Params MultinomialNB::get_params() const {
    Params params;
    params["alpha"] = std::to_string(alpha_);
    params["fit_prior"] = fit_prior_ ? "true" : "false";
    params["force_alpha"] = force_alpha_ ? "true" : "false";
    return params;
}

Estimator& MultinomialNB::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    fit_prior_ = utils::get_param_bool(params, "fit_prior", fit_prior_);
    force_alpha_ = utils::get_param_bool(params, "force_alpha", force_alpha_);
    return *this;
}

BernoulliNB::BernoulliNB(double alpha, double binarize, bool fit_prior, bool force_alpha, bool binarize_enabled,
                         const VectorXd& class_prior, bool has_class_prior)
    : alpha_(alpha), binarize_threshold_(binarize), binarize_(binarize_enabled), fit_prior_(fit_prior),
      force_alpha_(force_alpha), has_class_prior_(has_class_prior), class_prior_(class_prior), fitted_(false) {}

double BernoulliNB::resolved_alpha() const { return resolved_smoothing(alpha_, force_alpha_); }

MatrixXd BernoulliNB::prepare(const MatrixXd& X) const {
    if (!binarize_) {
        return X;
    }
    return (X.array() > binarize_threshold_).cast<double>().matrix();
}

Estimator& BernoulliNB::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd(), false);
}

Estimator& BernoulliNB::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool has_sample_weight) {
    validation::check_X_y(X, y);
    classes_ = sorted_classes(y);
    class_count_ = VectorXd::Zero(classes_.size());
    feature_count_ = MatrixXd::Zero(classes_.size(), X.cols());
    fitted_ = true;
    return partial_fit(X, y, classes_, true, sample_weight, has_sample_weight);
}

Estimator& BernoulliNB::partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXi& classes, bool has_classes,
                                    const VectorXd& sample_weight, bool has_sample_weight) {
    validation::check_X_y(X, y);
    if (!fitted_) {
        if (!has_classes) {
            throw std::invalid_argument("classes must be provided on the first partial_fit");
        }
        classes_ = classes;
        class_count_ = VectorXd::Zero(classes_.size());
        feature_count_ = MatrixXd::Zero(classes_.size(), X.cols());
        fitted_ = true;
    }
    const MatrixXd binary = prepare(X);
    if (binary.cols() != feature_count_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    const MatrixXd indicators = class_indicators(y, classes_, sample_weight, has_sample_weight);
    class_count_ += indicators.colwise().sum().transpose();
    feature_count_ += indicators.transpose() * binary;
    update_probabilities();
    return *this;
}

void BernoulliNB::update_probabilities() {
    const double alpha = resolved_alpha();
    const MatrixXd smoothed = feature_count_.array() + alpha;
    class_log_prior_ = class_log_prior(class_count_, fit_prior_, has_class_prior_, class_prior_);
    feature_log_prob_ = MatrixXd(smoothed.rows(), smoothed.cols());
    for (int row = 0; row < smoothed.rows(); ++row) {
        const double denominator = class_count_(row) + alpha * 2.0;
        for (int column = 0; column < smoothed.cols(); ++column) {
            feature_log_prob_(row, column) = std::log(smoothed(row, column)) - std::log(denominator);
        }
    }
}

MatrixXd BernoulliNB::joint_log_likelihood(const MatrixXd& X) const {
    const MatrixXd binary = prepare(X);
    if (binary.cols() != feature_log_prob_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    const MatrixXd negative = (1.0 - feature_log_prob_.array().exp()).log().matrix();
    MatrixXd joint = binary * (feature_log_prob_ - negative).transpose();
    joint.rowwise() += (class_log_prior_ + negative.rowwise().sum()).transpose();
    return joint;
}

VectorXi BernoulliNB::predict_classes(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("BernoulliNB must be fitted before predict");
    validation::check_X(X);
    return predict_from_joint(joint_log_likelihood(X), classes_);
}

MatrixXd BernoulliNB::predict_log_proba(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("BernoulliNB must be fitted before predict_log_proba");
    validation::check_X(X);
    return log_probabilities(joint_log_likelihood(X));
}

MatrixXd BernoulliNB::predict_proba(const MatrixXd& X) const {
    return probabilities_from_log(predict_log_proba(X));
}

VectorXd BernoulliNB::decision_function(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("BernoulliNB must be fitted before decision_function");
    validation::check_X(X);
    return decision_from_joint(joint_log_likelihood(X));
}

Params BernoulliNB::get_params() const {
    Params params;
    params["alpha"] = std::to_string(alpha_);
    params["binarize"] = binarize_ ? std::to_string(binarize_threshold_) : "None";
    params["fit_prior"] = fit_prior_ ? "true" : "false";
    params["force_alpha"] = force_alpha_ ? "true" : "false";
    return params;
}

Estimator& BernoulliNB::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    fit_prior_ = utils::get_param_bool(params, "fit_prior", fit_prior_);
    force_alpha_ = utils::get_param_bool(params, "force_alpha", force_alpha_);
    if (params.count("binarize")) {
        if (params.at("binarize") == "None") {
            binarize_ = false;
        } else {
            binarize_ = true;
            binarize_threshold_ = utils::get_param_double(params, "binarize", binarize_threshold_);
        }
    }
    return *this;
}

ComplementNB::ComplementNB(double alpha, bool fit_prior, bool force_alpha, bool norm, const VectorXd& class_prior,
                           bool has_class_prior)
    : alpha_(alpha), fit_prior_(fit_prior), force_alpha_(force_alpha), norm_(norm), has_class_prior_(has_class_prior),
      class_prior_(class_prior), fitted_(false) {}

double ComplementNB::resolved_alpha() const { return resolved_smoothing(alpha_, force_alpha_); }

Estimator& ComplementNB::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd(), false);
}

Estimator& ComplementNB::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool has_sample_weight) {
    validation::check_X_y(X, y);
    require_nonnegative(X, "ComplementNB");
    classes_ = sorted_classes(y);
    class_count_ = VectorXd::Zero(classes_.size());
    feature_count_ = MatrixXd::Zero(classes_.size(), X.cols());
    fitted_ = true;
    return partial_fit(X, y, classes_, true, sample_weight, has_sample_weight);
}

Estimator& ComplementNB::partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXi& classes, bool has_classes,
                                    const VectorXd& sample_weight, bool has_sample_weight) {
    validation::check_X_y(X, y);
    require_nonnegative(X, "ComplementNB");
    if (!fitted_) {
        if (!has_classes) {
            throw std::invalid_argument("classes must be provided on the first partial_fit");
        }
        classes_ = classes;
        class_count_ = VectorXd::Zero(classes_.size());
        feature_count_ = MatrixXd::Zero(classes_.size(), X.cols());
        fitted_ = true;
    }
    if (X.cols() != feature_count_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    const MatrixXd indicators = class_indicators(y, classes_, sample_weight, has_sample_weight);
    class_count_ += indicators.colwise().sum().transpose();
    feature_count_ += indicators.transpose() * X;
    update_probabilities();
    return *this;
}

void ComplementNB::update_probabilities() {
    const double alpha = resolved_alpha();
    const VectorXd feature_all = feature_count_.colwise().sum().transpose();
    MatrixXd complement(feature_count_.rows(), feature_count_.cols());
    for (int row = 0; row < complement.rows(); ++row) {
        for (int column = 0; column < complement.cols(); ++column) {
            complement(row, column) = feature_all(column) + alpha - feature_count_(row, column);
        }
    }
    class_log_prior_ = class_log_prior(class_count_, fit_prior_, has_class_prior_, class_prior_);
    feature_log_prob_ = MatrixXd(complement.rows(), complement.cols());
    for (int row = 0; row < complement.rows(); ++row) {
        const double denominator = complement.row(row).sum();
        double logged_sum = 0.0;
        for (int column = 0; column < complement.cols(); ++column) {
            feature_log_prob_(row, column) = std::log(complement(row, column) / denominator);
            logged_sum += feature_log_prob_(row, column);
        }
        if (norm_) {
            feature_log_prob_.row(row) /= logged_sum;
        } else {
            feature_log_prob_.row(row) *= -1.0;
        }
    }
}

MatrixXd ComplementNB::joint_log_likelihood(const MatrixXd& X) const {
    if (X.cols() != feature_log_prob_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    MatrixXd joint = X * feature_log_prob_.transpose();
    if (classes_.size() == 1) {
        joint.rowwise() += class_log_prior_.transpose();
    }
    return joint;
}

VectorXi ComplementNB::predict_classes(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("ComplementNB must be fitted before predict");
    validation::check_X(X);
    return predict_from_joint(joint_log_likelihood(X), classes_);
}

MatrixXd ComplementNB::predict_log_proba(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("ComplementNB must be fitted before predict_log_proba");
    validation::check_X(X);
    return log_probabilities(joint_log_likelihood(X));
}

MatrixXd ComplementNB::predict_proba(const MatrixXd& X) const {
    return probabilities_from_log(predict_log_proba(X));
}

VectorXd ComplementNB::decision_function(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("ComplementNB must be fitted before decision_function");
    validation::check_X(X);
    return decision_from_joint(joint_log_likelihood(X));
}

Params ComplementNB::get_params() const {
    Params params;
    params["alpha"] = std::to_string(alpha_);
    params["fit_prior"] = fit_prior_ ? "true" : "false";
    params["force_alpha"] = force_alpha_ ? "true" : "false";
    params["norm"] = norm_ ? "true" : "false";
    return params;
}

Estimator& ComplementNB::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    fit_prior_ = utils::get_param_bool(params, "fit_prior", fit_prior_);
    force_alpha_ = utils::get_param_bool(params, "force_alpha", force_alpha_);
    norm_ = utils::get_param_bool(params, "norm", norm_);
    return *this;
}

CategoricalNB::CategoricalNB(double alpha, bool fit_prior, bool force_alpha, int min_categories,
                             const std::vector<int>& min_categories_per_feature, const VectorXd& class_prior,
                             bool has_class_prior)
    : alpha_(alpha), fit_prior_(fit_prior), force_alpha_(force_alpha), has_class_prior_(has_class_prior),
      class_prior_(class_prior), min_categories_(min_categories), min_categories_per_feature_(min_categories_per_feature),
      fitted_(false) {}

double CategoricalNB::resolved_alpha() const { return resolved_smoothing(alpha_, force_alpha_); }

Estimator& CategoricalNB::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd(), false);
}

Estimator& CategoricalNB::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool has_sample_weight) {
    validation::check_X_y(X, y);
    require_nonnegative(X, "CategoricalNB");
    classes_ = sorted_classes(y);
    class_count_ = VectorXd::Zero(classes_.size());
    category_count_.assign(static_cast<size_t>(X.cols()), MatrixXd::Zero(classes_.size(), 0));
    n_categories_.assign(static_cast<size_t>(X.cols()), 0);
    fitted_ = true;
    return partial_fit(X, y, classes_, true, sample_weight, has_sample_weight);
}

Estimator& CategoricalNB::partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXi& classes, bool has_classes,
                                      const VectorXd& sample_weight, bool has_sample_weight) {
    validation::check_X_y(X, y);
    require_nonnegative(X, "CategoricalNB");
    if (!fitted_) {
        if (!has_classes) {
            throw std::invalid_argument("classes must be provided on the first partial_fit");
        }
        classes_ = classes;
        class_count_ = VectorXd::Zero(classes_.size());
        category_count_.assign(static_cast<size_t>(X.cols()), MatrixXd::Zero(classes_.size(), 0));
        n_categories_.assign(static_cast<size_t>(X.cols()), 0);
        fitted_ = true;
    }
    if (static_cast<int>(category_count_.size()) != X.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    const MatrixXd indicators = class_indicators(y, classes_, sample_weight, has_sample_weight);
    class_count_ += indicators.colwise().sum().transpose();
    count_categories(X, indicators);
    update_probabilities();
    return *this;
}

void CategoricalNB::count_categories(const MatrixXd& X, const MatrixXd& indicators) {
    for (int feature = 0; feature < X.cols(); ++feature) {
        int highest = 0;
        for (int row = 0; row < X.rows(); ++row) {
            highest = std::max(highest, static_cast<int>(X(row, feature)));
        }
        int categories = highest + 1;
        if (!min_categories_per_feature_.empty()) {
            if (static_cast<int>(min_categories_per_feature_.size()) != X.cols()) {
                throw std::invalid_argument("min_categories must have one value per feature");
            }
            categories = std::max(categories, min_categories_per_feature_[static_cast<size_t>(feature)]);
        } else if (min_categories_ > 0) {
            categories = std::max(categories, min_categories_);
        }
        n_categories_[static_cast<size_t>(feature)] = std::max(n_categories_[static_cast<size_t>(feature)], categories);
        MatrixXd& counts = category_count_[static_cast<size_t>(feature)];
        if (counts.cols() < n_categories_[static_cast<size_t>(feature)]) {
            MatrixXd grown = MatrixXd::Zero(classes_.size(), n_categories_[static_cast<size_t>(feature)]);
            if (counts.cols() > 0) {
                grown.leftCols(counts.cols()) = counts;
            }
            counts = grown;
        }
        for (int row = 0; row < X.rows(); ++row) {
            const int category = static_cast<int>(X(row, feature));
            if (category >= counts.cols()) {
                throw std::invalid_argument("category index exceeds n_categories");
            }
            for (int label = 0; label < classes_.size(); ++label) {
                counts(label, category) += indicators(row, label);
            }
        }
    }
}

void CategoricalNB::update_probabilities() {
    const double alpha = resolved_alpha();
    class_log_prior_ = class_log_prior(class_count_, fit_prior_, has_class_prior_, class_prior_);
    feature_log_prob_.resize(category_count_.size());
    for (size_t feature = 0; feature < category_count_.size(); ++feature) {
        const MatrixXd smoothed = category_count_[feature].array() + alpha;
        MatrixXd logged(smoothed.rows(), smoothed.cols());
        for (int row = 0; row < smoothed.rows(); ++row) {
            const double denominator = smoothed.row(row).sum();
            for (int column = 0; column < smoothed.cols(); ++column) {
                logged(row, column) = std::log(smoothed(row, column)) - std::log(denominator);
            }
        }
        feature_log_prob_[feature] = logged;
    }
}

MatrixXd CategoricalNB::joint_log_likelihood(const MatrixXd& X) const {
    if (X.cols() != static_cast<int>(feature_log_prob_.size())) {
        throw std::invalid_argument("X has a different number of features than the fitted model");
    }
    MatrixXd joint = MatrixXd::Zero(X.rows(), classes_.size());
    for (int feature = 0; feature < X.cols(); ++feature) {
        const MatrixXd& logged = feature_log_prob_[static_cast<size_t>(feature)];
        for (int row = 0; row < X.rows(); ++row) {
            const int category = static_cast<int>(X(row, feature));
            if (category < 0 || category >= logged.cols()) {
                throw std::invalid_argument("category index was not seen during fit");
            }
            for (int label = 0; label < classes_.size(); ++label) {
                joint(row, label) += logged(label, category);
            }
        }
    }
    joint.rowwise() += class_log_prior_.transpose();
    return joint;
}

VectorXi CategoricalNB::predict_classes(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("CategoricalNB must be fitted before predict");
    validation::check_X(X);
    return predict_from_joint(joint_log_likelihood(X), classes_);
}

MatrixXd CategoricalNB::predict_log_proba(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("CategoricalNB must be fitted before predict_log_proba");
    validation::check_X(X);
    return log_probabilities(joint_log_likelihood(X));
}

MatrixXd CategoricalNB::predict_proba(const MatrixXd& X) const {
    return probabilities_from_log(predict_log_proba(X));
}

VectorXd CategoricalNB::decision_function(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("CategoricalNB must be fitted before decision_function");
    validation::check_X(X);
    return decision_from_joint(joint_log_likelihood(X));
}

Params CategoricalNB::get_params() const {
    Params params;
    params["alpha"] = std::to_string(alpha_);
    params["fit_prior"] = fit_prior_ ? "true" : "false";
    params["force_alpha"] = force_alpha_ ? "true" : "false";
    params["min_categories"] = min_categories_ < 0 ? "None" : std::to_string(min_categories_);
    return params;
}

Estimator& CategoricalNB::set_params(const Params& params) {
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    fit_prior_ = utils::get_param_bool(params, "fit_prior", fit_prior_);
    force_alpha_ = utils::get_param_bool(params, "force_alpha", force_alpha_);
    if (params.count("min_categories")) {
        if (params.at("min_categories") == "None") {
            min_categories_ = -1;
        } else {
            min_categories_ = utils::get_param_int(params, "min_categories", min_categories_);
        }
    }
    return *this;
}

} // namespace naive_bayes
} // namespace ingenuityml
