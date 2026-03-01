#include "ingenuityml/meta_estimators.hpp"
#include "ingenuityml/dummy.hpp"
#include "ingenuityml/lapack_detail.hpp"
#include "ingenuityml/linear_model.hpp"
#include "ingenuityml/naive_bayes.hpp"
#include "ingenuityml/neural_network.hpp"
#include "ingenuityml/tree.hpp"
#include "ingenuityml/utils.hpp"
#include <algorithm>
#include <numeric>
#include <random>
#include <unordered_map>
#include <sstream>
#include <cmath>
#include <limits>

namespace ingenuityml {
namespace meta {

namespace {

std::shared_ptr<Classifier> create_classifier(const std::function<std::shared_ptr<Classifier>()>& factory) {
    if (!factory) {
        throw std::invalid_argument("estimator_factory must be provided");
    }
    auto estimator = factory();
    if (!estimator) {
        throw std::runtime_error("estimator_factory returned null classifier");
    }
    return estimator;
}

std::shared_ptr<Regressor> create_regressor(const std::function<std::shared_ptr<Regressor>()>& factory) {
    if (!factory) {
        throw std::invalid_argument("estimator_factory must be provided");
    }
    auto estimator = factory();
    if (!estimator) {
        throw std::runtime_error("estimator_factory returned null regressor");
    }
    return estimator;
}

void apply_fit_params(Estimator& estimator, const Params& fit_params) {
    if (!fit_params.empty()) {
        estimator.set_params(fit_params);
    }
}

Estimator& fit_classifier(const std::shared_ptr<Classifier>& classifier, const MatrixXd& X, const VectorXd& y,
                          const Params& fit_params = {}, const VectorXd& sample_weight = VectorXd()) {
    auto est = dynamic_cast<Estimator*>(classifier.get());
    if (!est) {
        throw std::runtime_error("Base classifier must inherit from Estimator and Classifier");
    }
    apply_fit_params(*est, fit_params);
    if (sample_weight.size() == y.size()) {
        if (auto* tree = dynamic_cast<tree::DecisionTreeClassifier*>(classifier.get())) {
            return tree->fit(X, y, sample_weight);
        }
        if (auto* network = dynamic_cast<neural_network::MLPClassifier*>(classifier.get())) {
            return network->fit(X, y, sample_weight);
        }
        if (auto* gaussian = dynamic_cast<naive_bayes::GaussianNB*>(classifier.get())) {
            return gaussian->fit(X, y, sample_weight);
        }
        if (auto* dummy = dynamic_cast<ensemble::DummyClassifier*>(classifier.get())) {
            return dummy->fit(X, y, sample_weight);
        }
        throw std::invalid_argument("sample_weight is not supported for this classifier");
    }
    return est->fit(X, y);
}

Estimator& fit_regressor(const std::shared_ptr<Regressor>& regressor, const MatrixXd& X, const VectorXd& y,
                         const Params& fit_params = {}, const VectorXd& sample_weight = VectorXd()) {
    auto est = dynamic_cast<Estimator*>(regressor.get());
    if (!est) {
        throw std::runtime_error("Base regressor must inherit from Estimator and Regressor");
    }
    apply_fit_params(*est, fit_params);
    if (sample_weight.size() == y.size()) {
        if (auto* tree = dynamic_cast<tree::DecisionTreeRegressor*>(regressor.get())) {
            return tree->fit(X, y, sample_weight);
        }
        if (auto* network = dynamic_cast<neural_network::MLPRegressor*>(regressor.get())) {
            return network->fit(X, y, sample_weight);
        }
        if (auto* ridge = dynamic_cast<linear_model::Ridge*>(regressor.get())) {
            return ridge->fit(X, y, sample_weight);
        }
        if (auto* linear = dynamic_cast<linear_model::LinearRegression*>(regressor.get())) {
            return linear->fit(X, y, sample_weight);
        }
        if (auto* dummy = dynamic_cast<ensemble::DummyRegressor*>(regressor.get())) {
            return dummy->fit(X, y, sample_weight);
        }
        throw std::invalid_argument("sample_weight is not supported for this regressor");
    }
    return est->fit(X, y);
}

MatrixXd log_probabilities(const MatrixXd& probabilities) {
    MatrixXd logged = probabilities;
    for (int row = 0; row < logged.rows(); ++row) {
        for (int column = 0; column < logged.cols(); ++column) {
            logged(row, column) = std::log(std::max(logged(row, column), 1e-300));
        }
    }
    return logged;
}

std::vector<int> permute_order(int n_outputs, int random_state) {
    std::vector<int> order(static_cast<size_t>(n_outputs));
    std::iota(order.begin(), order.end(), 0);
    if (random_state < 0 || n_outputs <= 1) {
        return order;
    }
    lapack_detail::NumpyStream stream(static_cast<uint32_t>(random_state));
    for (int index = n_outputs - 1; index > 0; --index) {
        const int pivot = static_cast<int>(stream.randint(static_cast<uint32_t>(index + 1)));
        std::swap(order[static_cast<size_t>(index)], order[static_cast<size_t>(pivot)]);
    }
    return order;
}

VectorXd chain_response(Classifier& estimator, const MatrixXd& X, const std::string& method) {
    if (method == "predict") {
        return estimator.predict_classes(X).cast<double>();
    }
    if (method == "predict_proba" || method == "predict_log_proba") {
        MatrixXd probability = estimator.predict_proba(X);
        if (probability.cols() < 2) {
            throw std::runtime_error("chain_method needs a binary predict_proba");
        }
        VectorXd positive = probability.col(1);
        if (method == "predict_log_proba") {
            for (int row = 0; row < positive.size(); ++row) {
                positive(row) = std::log(std::max(positive(row), 1e-300));
            }
        }
        return positive;
    }
    if (method == "decision_function") {
        return estimator.decision_function(X);
    }
    throw std::invalid_argument("chain_method must be predict, predict_proba, predict_log_proba, or decision_function");
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> stratified_kfold(const VectorXd& y, int n_splits) {
    if (n_splits < 2 || n_splits > y.size()) {
        throw std::invalid_argument("cv must be at least 2 and no larger than the number of samples");
    }
    std::vector<int> classes;
    std::vector<int> encoded(static_cast<size_t>(y.size()));
    for (int row = 0; row < y.size(); ++row) {
        const int label = static_cast<int>(std::lround(y(row)));
        auto found = std::find(classes.begin(), classes.end(), label);
        if (found == classes.end()) {
            classes.push_back(label);
            encoded[static_cast<size_t>(row)] = static_cast<int>(classes.size()) - 1;
        } else {
            encoded[static_cast<size_t>(row)] = static_cast<int>(found - classes.begin());
        }
    }
    const int n_classes = static_cast<int>(classes.size());
    std::vector<int> y_order = encoded;
    std::sort(y_order.begin(), y_order.end());
    std::vector<std::vector<int>> allocation(static_cast<size_t>(n_splits), std::vector<int>(static_cast<size_t>(n_classes), 0));
    for (int fold = 0; fold < n_splits; ++fold) {
        for (size_t index = static_cast<size_t>(fold); index < y_order.size(); index += static_cast<size_t>(n_splits)) {
            allocation[static_cast<size_t>(fold)][static_cast<size_t>(y_order[index])] += 1;
        }
    }
    std::vector<int> test_folds(encoded.size(), 0);
    for (int label = 0; label < n_classes; ++label) {
        std::vector<int> folds_for_class;
        for (int fold = 0; fold < n_splits; ++fold) {
            for (int count = 0; count < allocation[static_cast<size_t>(fold)][static_cast<size_t>(label)]; ++count) {
                folds_for_class.push_back(fold);
            }
        }
        size_t cursor = 0;
        for (size_t row = 0; row < encoded.size(); ++row) {
            if (encoded[row] == label) {
                test_folds[row] = folds_for_class[cursor++];
            }
        }
    }
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits(static_cast<size_t>(n_splits));
    for (int row = 0; row < y.size(); ++row) {
        const int fold = test_folds[static_cast<size_t>(row)];
        for (int other = 0; other < n_splits; ++other) {
            (other == fold ? splits[static_cast<size_t>(other)].second : splits[static_cast<size_t>(other)].first).push_back(row);
        }
    }
    return splits;
}

std::vector<std::pair<std::vector<int>, std::vector<int>>> kfold_splits(int n_samples, int n_splits) {
    if (n_splits < 2 || n_splits > n_samples) {
        throw std::invalid_argument("cv must be at least 2 and no larger than the number of samples");
    }
    std::vector<int> sizes(static_cast<size_t>(n_splits), n_samples / n_splits);
    for (int fold = 0; fold < n_samples % n_splits; ++fold) {
        sizes[static_cast<size_t>(fold)] += 1;
    }
    std::vector<std::pair<std::vector<int>, std::vector<int>>> splits;
    int start = 0;
    for (int fold = 0; fold < n_splits; ++fold) {
        std::vector<int> test;
        std::vector<int> train;
        const int stop = start + sizes[static_cast<size_t>(fold)];
        for (int row = 0; row < n_samples; ++row) {
            (row >= start && row < stop ? test : train).push_back(row);
        }
        splits.emplace_back(std::move(train), std::move(test));
        start = stop;
    }
    return splits;
}

MatrixXd softmax_rows(const MatrixXd& scores) {
    MatrixXd probs(scores.rows(), scores.cols());
    for (int i = 0; i < scores.rows(); ++i) {
        double max_val = scores.row(i).maxCoeff();
        VectorXd exps = (scores.row(i).array() - max_val).exp();
        double sum = exps.sum();
        if (sum <= 0.0) {
            probs.row(i).setConstant(1.0 / static_cast<double>(scores.cols()));
        } else {
            probs.row(i) = (exps / sum).transpose();
        }
    }
    return probs;
}

std::string join_indices(const std::vector<int>& indices) {
    std::ostringstream oss;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (i > 0) {
            oss << ",";
        }
        oss << indices[i];
    }
    return oss.str();
}

std::vector<int> parse_indices(const std::string& value) {
    std::vector<int> indices;
    if (value.empty()) {
        return indices;
    }
    std::stringstream ss(value);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (!token.empty()) {
            indices.push_back(std::stoi(token));
        }
    }
    return indices;
}

void validate_order(const std::vector<int>& order, int n_outputs) {
    if (order.size() != static_cast<size_t>(n_outputs)) {
        throw std::invalid_argument("order must include each output exactly once");
    }
    std::vector<int> sorted = order;
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < n_outputs; ++i) {
        if (sorted[i] != i) {
            throw std::invalid_argument("order must be a permutation of output indices");
        }
    }
}

MatrixXd build_augmented(const MatrixXd& X, const MatrixXd& extra) {
    if (extra.cols() == 0) {
        return X;
    }
    MatrixXd augmented(X.rows(), X.cols() + extra.cols());
    augmented << X, extra;
    return augmented;
}

} // namespace

OneVsRestClassifier::OneVsRestClassifier(std::function<std::shared_ptr<Classifier>()> estimator_factory, int n_jobs,
                                         const Params& fit_params)
    : estimator_factory_(std::move(estimator_factory)), n_jobs_(n_jobs), fit_params_(fit_params), fitted_(false),
      classes_(), estimators_() {}

Estimator& OneVsRestClassifier::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, y);
}

Estimator& OneVsRestClassifier::fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params) {
    fit_params_ = fit_params;
    return fit(X, y);
}

Estimator& OneVsRestClassifier::partial_fit(const MatrixXd& X, const VectorXd& y, const std::vector<int>& classes) {
    validation::check_X_y(X, y);
    if (!fitted_) {
        if (!classes.empty()) {
            classes_.resize(static_cast<Eigen::Index>(classes.size()));
            for (size_t index = 0; index < classes.size(); ++index) {
                classes_(static_cast<Eigen::Index>(index)) = classes[index];
            }
        } else {
            classes_ = utils::multiclass::unique_labels(y.cast<int>());
        }
        estimators_.clear();
        for (int index = 0; index < classes_.size(); ++index) {
            estimators_.push_back(create_classifier(estimator_factory_));
        }
        fitted_ = true;
    }
    VectorXi y_int = y.cast<int>();
    const std::vector<int> binary_classes{0, 1};
    for (int i = 0; i < classes_.size(); ++i) {
        VectorXd y_binary = (y_int.array() == classes_(i)).cast<double>();
        if (auto* gaussian = dynamic_cast<naive_bayes::GaussianNB*>(estimators_[static_cast<size_t>(i)].get())) {
            gaussian->partial_fit(X, y_binary, VectorXd(), binary_classes);
            continue;
        }
        auto* network = dynamic_cast<neural_network::MLPClassifier*>(estimators_[static_cast<size_t>(i)].get());
        if (network == nullptr) {
            throw std::invalid_argument("partial_fit requires an estimator that supports partial_fit");
        }
        network->partial_fit(X, y_binary);
    }
    return *this;
}

MatrixXd OneVsRestClassifier::predict_log_proba(const MatrixXd& X) const {
    return log_probabilities(predict_proba(X));
}

Estimator& OneVsRestClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    VectorXi y_int = y.cast<int>();
    classes_ = utils::multiclass::unique_labels(y_int);
    estimators_.clear();

    for (int i = 0; i < classes_.size(); ++i) {
        int cls = classes_(i);
        VectorXd y_binary = (y_int.array() == cls).cast<double>();
        auto estimator = create_classifier(estimator_factory_);
        fit_classifier(estimator, X, y_binary, fit_params_, sample_weight_);
        estimators_.push_back(estimator);
    }

    fitted_ = true;
    return *this;
}

VectorXi OneVsRestClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneVsRestClassifier must be fitted before predict");
    }
    MatrixXd scores(X.rows(), classes_.size());
    for (int i = 0; i < classes_.size(); ++i) {
        VectorXd decision = estimators_[i]->decision_function(X);
        if (decision.size() != X.rows()) {
            throw std::runtime_error("Base estimator returned unexpected decision size");
        }
        scores.col(i) = decision;
    }

    VectorXi predictions(X.rows());
    for (int i = 0; i < scores.rows(); ++i) {
        Eigen::Index max_idx = 0;
        scores.row(i).maxCoeff(&max_idx);
        predictions(i) = classes_(static_cast<int>(max_idx));
    }
    return predictions;
}

MatrixXd OneVsRestClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneVsRestClassifier must be fitted before predict_proba");
    }
    MatrixXd scores(X.rows(), classes_.size());
    for (int i = 0; i < classes_.size(); ++i) {
        VectorXd decision = estimators_[i]->decision_function(X);
        scores.col(i) = decision;
    }
    return softmax_rows(scores);
}

VectorXd OneVsRestClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneVsRestClassifier must be fitted before decision_function");
    }
    MatrixXd scores(X.rows(), classes_.size());
    for (int i = 0; i < classes_.size(); ++i) {
        scores.col(i) = estimators_[i]->decision_function(X);
    }
    VectorXd max_scores(X.rows());
    for (int i = 0; i < scores.rows(); ++i) {
        max_scores(i) = scores.row(i).maxCoeff();
    }
    return max_scores;
}

Params OneVsRestClassifier::get_params() const {
    Params params;
    params["n_jobs"] = std::to_string(n_jobs_);
    return params;
}

Estimator& OneVsRestClassifier::set_params(const Params& params) {
    n_jobs_ = utils::get_param_int(params, "n_jobs", n_jobs_);
    return *this;
}

OneVsOneClassifier::OneVsOneClassifier(std::function<std::shared_ptr<Classifier>()> estimator_factory, int n_jobs,
                                       const Params& fit_params)
    : estimator_factory_(std::move(estimator_factory)), n_jobs_(n_jobs), fit_params_(fit_params), fitted_(false),
      classes_(), estimators_(), class_pairs_() {}

Estimator& OneVsOneClassifier::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, y);
}

Estimator& OneVsOneClassifier::fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params) {
    fit_params_ = fit_params;
    return fit(X, y);
}

Estimator& OneVsOneClassifier::partial_fit(const MatrixXd& X, const VectorXd& y, const std::vector<int>& classes) {
    validation::check_X_y(X, y);
    if (!fitted_) {
        if (!classes.empty()) {
            classes_.resize(static_cast<Eigen::Index>(classes.size()));
            for (size_t index = 0; index < classes.size(); ++index) {
                classes_(static_cast<Eigen::Index>(index)) = classes[index];
            }
        } else {
            classes_ = utils::multiclass::unique_labels(y.cast<int>());
        }
        estimators_.clear();
        class_pairs_.clear();
        for (int i = 0; i < classes_.size(); ++i) {
            for (int j = i + 1; j < classes_.size(); ++j) {
                class_pairs_.push_back({classes_(i), classes_(j)});
                estimators_.push_back(create_classifier(estimator_factory_));
            }
        }
        fitted_ = true;
    }
    VectorXi y_int = y.cast<int>();
    const std::vector<int> binary_classes{0, 1};
    for (size_t pair = 0; pair < class_pairs_.size(); ++pair) {
        std::vector<int> indices;
        for (int row = 0; row < y_int.size(); ++row) {
            if (y_int(row) == class_pairs_[pair].first || y_int(row) == class_pairs_[pair].second) {
                indices.push_back(row);
            }
        }
        if (indices.empty()) {
            continue;
        }
        MatrixXd subset(static_cast<int>(indices.size()), X.cols());
        VectorXd binary(static_cast<int>(indices.size()));
        for (size_t index = 0; index < indices.size(); ++index) {
            subset.row(static_cast<int>(index)) = X.row(indices[index]);
            binary(static_cast<int>(index)) = y_int(indices[index]) == class_pairs_[pair].second ? 1.0 : 0.0;
        }
        if (auto* gaussian = dynamic_cast<naive_bayes::GaussianNB*>(estimators_[pair].get())) {
            gaussian->partial_fit(subset, binary, VectorXd(), binary_classes);
            continue;
        }
        auto* network = dynamic_cast<neural_network::MLPClassifier*>(estimators_[pair].get());
        if (network == nullptr) {
            throw std::invalid_argument("partial_fit requires an estimator that supports partial_fit");
        }
        network->partial_fit(subset, binary);
    }
    return *this;
}

MatrixXd OneVsOneClassifier::predict_log_proba(const MatrixXd& X) const {
    return log_probabilities(predict_proba(X));
}

Estimator& OneVsOneClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    VectorXi y_int = y.cast<int>();
    classes_ = utils::multiclass::unique_labels(y_int);

    estimators_.clear();
    class_pairs_.clear();

    for (int i = 0; i < classes_.size(); ++i) {
        for (int j = i + 1; j < classes_.size(); ++j) {
            int class_i = classes_(i);
            int class_j = classes_(j);

            std::vector<int> indices;
            for (int k = 0; k < y_int.size(); ++k) {
                if (y_int(k) == class_i || y_int(k) == class_j) {
                    indices.push_back(k);
                }
            }

            MatrixXd X_subset(indices.size(), X.cols());
            VectorXd y_subset(indices.size());
            for (size_t idx = 0; idx < indices.size(); ++idx) {
                X_subset.row(idx) = X.row(indices[idx]);
                y_subset(idx) = (y_int(indices[idx]) == class_j) ? 1.0 : 0.0;
            }

            VectorXd weight_subset;
            if (sample_weight_.size() == y.size()) {
                weight_subset.resize(static_cast<int>(indices.size()));
                for (size_t idx = 0; idx < indices.size(); ++idx) {
                    weight_subset(static_cast<int>(idx)) = sample_weight_(indices[idx]);
                }
            }
            auto estimator = create_classifier(estimator_factory_);
            fit_classifier(estimator, X_subset, y_subset, fit_params_, weight_subset);
            estimators_.push_back(estimator);
            class_pairs_.push_back({class_i, class_j});
        }
    }

    fitted_ = true;
    return *this;
}

VectorXi OneVsOneClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneVsOneClassifier must be fitted before predict");
    }

    std::unordered_map<int, int> class_index;
    for (int i = 0; i < classes_.size(); ++i) {
        class_index[classes_(i)] = i;
    }

    MatrixXi votes = MatrixXi::Zero(X.rows(), classes_.size());
    MatrixXd scores = MatrixXd::Zero(X.rows(), classes_.size());

    for (size_t k = 0; k < estimators_.size(); ++k) {
        int class_i = class_pairs_[k].first;
        int class_j = class_pairs_[k].second;
        int idx_i = class_index[class_i];
        int idx_j = class_index[class_j];

        VectorXi pred = estimators_[k]->predict_classes(X);
        VectorXd decision = estimators_[k]->decision_function(X);

        for (int i = 0; i < pred.size(); ++i) {
            int predicted_label = (pred(i) == 1) ? class_j : class_i;
            int target_idx = (predicted_label == class_j) ? idx_j : idx_i;
            votes(i, target_idx) += 1;
            scores(i, target_idx) += std::abs(decision(i));
        }
    }

    VectorXi predictions(X.rows());
    for (int i = 0; i < X.rows(); ++i) {
        int best_class = 0;
        int best_votes = votes(i, 0);
        double best_score = scores(i, 0);
        for (int j = 1; j < classes_.size(); ++j) {
            if (votes(i, j) > best_votes || (votes(i, j) == best_votes && scores(i, j) > best_score)) {
                best_class = j;
                best_votes = votes(i, j);
                best_score = scores(i, j);
            }
        }
        predictions(i) = classes_(best_class);
    }

    return predictions;
}

MatrixXd OneVsOneClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneVsOneClassifier must be fitted before predict_proba");
    }
    VectorXi preds = predict_classes(X);
    MatrixXd proba = MatrixXd::Zero(X.rows(), classes_.size());
    std::unordered_map<int, int> class_index;
    for (int i = 0; i < classes_.size(); ++i) {
        class_index[classes_(i)] = i;
    }
    for (int i = 0; i < preds.size(); ++i) {
        proba(i, class_index[preds(i)]) = 1.0;
    }
    return proba;
}

VectorXd OneVsOneClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OneVsOneClassifier must be fitted before decision_function");
    }
    VectorXi preds = predict_classes(X);
    VectorXd decision(X.rows());
    for (int i = 0; i < preds.size(); ++i) {
        decision(i) = static_cast<double>(preds(i));
    }
    return decision;
}

Params OneVsOneClassifier::get_params() const {
    Params params;
    params["n_jobs"] = std::to_string(n_jobs_);
    return params;
}

Estimator& OneVsOneClassifier::set_params(const Params& params) {
    n_jobs_ = utils::get_param_int(params, "n_jobs", n_jobs_);
    return *this;
}

OutputCodeClassifier::OutputCodeClassifier(std::function<std::shared_ptr<Classifier>()> estimator_factory,
                                           int code_size, int random_state, const Params& fit_params)
    : estimator_factory_(std::move(estimator_factory)),
      code_size_(code_size),
      random_state_(random_state),
      fit_params_(fit_params),
      fitted_(false),
      classes_(),
      code_book_(),
      estimators_() {}

Estimator& OutputCodeClassifier::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, y);
}

Estimator& OutputCodeClassifier::fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params) {
    fit_params_ = fit_params;
    return fit(X, y);
}

MatrixXd OutputCodeClassifier::predict_log_proba(const MatrixXd& X) const {
    return log_probabilities(predict_proba(X));
}

Estimator& OutputCodeClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    VectorXi y_int = y.cast<int>();
    classes_ = utils::multiclass::unique_labels(y_int);

    int n_classes = classes_.size();
    int size = code_size_ > 0 ? code_size_ : std::max(2, n_classes);
    code_book_.resize(n_classes, size);

    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());
    std::uniform_int_distribution<int> dist(0, 1);

    for (int i = 0; i < n_classes; ++i) {
        for (int j = 0; j < size; ++j) {
            code_book_(i, j) = dist(rng) == 1 ? 1 : -1;
        }
    }

    estimators_.clear();
    std::unordered_map<int, int> class_index;
    for (int i = 0; i < n_classes; ++i) {
        class_index[classes_(i)] = i;
    }

    for (int j = 0; j < size; ++j) {
        VectorXd y_bit(y_int.size());
        for (int i = 0; i < y_int.size(); ++i) {
            int idx = class_index[y_int(i)];
            y_bit(i) = code_book_(idx, j) == 1 ? 1.0 : 0.0;
        }
        auto estimator = create_classifier(estimator_factory_);
        fit_classifier(estimator, X, y_bit, fit_params_, sample_weight_);
        estimators_.push_back(estimator);
    }

    fitted_ = true;
    return *this;
}

VectorXi OutputCodeClassifier::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OutputCodeClassifier must be fitted before predict");
    }
    const int n_samples = X.rows();
    const int n_classes = classes_.size();
    const int size = code_book_.cols();

    MatrixXi pred_code = MatrixXi::Zero(n_samples, size);
    for (int j = 0; j < size; ++j) {
        VectorXd decision = estimators_[j]->decision_function(X);
        for (int i = 0; i < n_samples; ++i) {
            pred_code(i, j) = decision(i) >= 0.0 ? 1 : -1;
        }
    }

    VectorXi predictions(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        int best_class = 0;
        int best_dist = std::numeric_limits<int>::max();
        for (int c = 0; c < n_classes; ++c) {
            int dist = 0;
            for (int j = 0; j < size; ++j) {
                if (pred_code(i, j) != code_book_(c, j)) {
                    dist += 1;
                }
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = c;
            }
        }
        predictions(i) = classes_(best_class);
    }
    return predictions;
}

MatrixXd OutputCodeClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OutputCodeClassifier must be fitted before predict_proba");
    }
    const int n_samples = X.rows();
    const int n_classes = classes_.size();
    const int size = code_book_.cols();

    MatrixXi pred_code = MatrixXi::Zero(n_samples, size);
    for (int j = 0; j < size; ++j) {
        VectorXd decision = estimators_[j]->decision_function(X);
        for (int i = 0; i < n_samples; ++i) {
            pred_code(i, j) = decision(i) >= 0.0 ? 1 : -1;
        }
    }

    MatrixXd distances = MatrixXd::Zero(n_samples, n_classes);
    for (int i = 0; i < n_samples; ++i) {
        for (int c = 0; c < n_classes; ++c) {
            int dist = 0;
            for (int j = 0; j < size; ++j) {
                if (pred_code(i, j) != code_book_(c, j)) {
                    dist += 1;
                }
            }
            distances(i, c) = static_cast<double>(dist);
        }
    }

    MatrixXd scores = -distances;
    return softmax_rows(scores);
}

VectorXd OutputCodeClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OutputCodeClassifier must be fitted before decision_function");
    }
    VectorXi preds = predict_classes(X);
    VectorXd decision(X.rows());
    for (int i = 0; i < preds.size(); ++i) {
        decision(i) = static_cast<double>(preds(i));
    }
    return decision;
}

Params OutputCodeClassifier::get_params() const {
    Params params;
    params["code_size"] = std::to_string(code_size_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& OutputCodeClassifier::set_params(const Params& params) {
    code_size_ = utils::get_param_int(params, "code_size", code_size_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

MultiOutputClassifier::MultiOutputClassifier(std::function<std::shared_ptr<Classifier>()> estimator_factory,
                                               const Params& fit_params)
    : estimator_factory_(std::move(estimator_factory)), fit_params_(fit_params), fitted_(false), n_outputs_(0),
      estimators_() {}

Estimator& MultiOutputClassifier::fit(const MatrixXd& X, const VectorXd& y) {
    MatrixXd Y(X.rows(), 1);
    Y.col(0) = y;
    return fit(X, Y);
}

Estimator& MultiOutputClassifier::fit(const MatrixXd& X, const MatrixXd& Y) {
    if (X.rows() != Y.rows()) {
        throw std::invalid_argument("X and Y must have the same number of samples");
    }
    n_outputs_ = static_cast<int>(Y.cols());
    estimators_.clear();

    for (int j = 0; j < n_outputs_; ++j) {
        auto estimator = create_classifier(estimator_factory_);
        fit_classifier(estimator, X, Y.col(j), fit_params_, sample_weight_);
        estimators_.push_back(estimator);
    }

    fitted_ = true;
    return *this;
}

Estimator& MultiOutputClassifier::fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, Y);
}

Estimator& MultiOutputClassifier::partial_fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight,
                                              const std::vector<std::vector<int>>& classes) {
    if (X.rows() != Y.rows()) {
        throw std::invalid_argument("X and Y must have the same number of samples");
    }
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    if (!fitted_) {
        n_outputs_ = static_cast<int>(Y.cols());
        estimators_.clear();
        estimators_.reserve(static_cast<size_t>(n_outputs_));
        for (int output = 0; output < n_outputs_; ++output) {
            estimators_.push_back(create_classifier(estimator_factory_));
        }
        fitted_ = true;
    }
    if (Y.cols() != n_outputs_) {
        throw std::invalid_argument("Y must have one column per output");
    }
    for (int output = 0; output < n_outputs_; ++output) {
        std::vector<int> output_classes;
        if (static_cast<int>(classes.size()) == n_outputs_) {
            output_classes = classes[static_cast<size_t>(output)];
        }
        if (auto* gaussian = dynamic_cast<naive_bayes::GaussianNB*>(estimators_[static_cast<size_t>(output)].get())) {
            gaussian->partial_fit(X, Y.col(output), sample_weight, output_classes);
            continue;
        }
        if (auto* network = dynamic_cast<neural_network::MLPClassifier*>(estimators_[static_cast<size_t>(output)].get())) {
            if (sample_weight.size() != 0) {
                throw std::invalid_argument("sample_weight is not supported for this classifier partial_fit");
            }
            network->partial_fit(X, Y.col(output));
            continue;
        }
        throw std::invalid_argument("partial_fit requires an estimator that supports partial_fit");
    }
    return *this;
}

std::vector<MatrixXd> MultiOutputClassifier::predict_log_proba(const MatrixXd& X) const {
    std::vector<MatrixXd> probabilities = predict_proba(X);
    for (MatrixXd& probability : probabilities) {
        probability = log_probabilities(probability);
    }
    return probabilities;
}

std::vector<VectorXd> MultiOutputClassifier::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MultiOutputClassifier must be fitted before decision_function");
    }
    std::vector<VectorXd> decisions(static_cast<size_t>(n_outputs_));
    for (int output = 0; output < n_outputs_; ++output) {
        decisions[static_cast<size_t>(output)] = estimators_[static_cast<size_t>(output)]->decision_function(X);
    }
    return decisions;
}

MatrixXi MultiOutputClassifier::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MultiOutputClassifier must be fitted before predict");
    }
    MatrixXi predictions(X.rows(), n_outputs_);
    for (int j = 0; j < n_outputs_; ++j) {
        predictions.col(j) = estimators_[j]->predict_classes(X);
    }
    return predictions;
}

std::vector<MatrixXd> MultiOutputClassifier::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MultiOutputClassifier must be fitted before predict_proba");
    }
    std::vector<MatrixXd> probs;
    probs.reserve(n_outputs_);
    for (int j = 0; j < n_outputs_; ++j) {
        probs.push_back(estimators_[j]->predict_proba(X));
    }
    return probs;
}

Params MultiOutputClassifier::get_params() const {
    return Params{};
}

Estimator& MultiOutputClassifier::set_params(const Params& params) {
    (void)params;
    return *this;
}

MultiOutputRegressor::MultiOutputRegressor(std::function<std::shared_ptr<Regressor>()> estimator_factory,
                                             const Params& fit_params)
    : estimator_factory_(std::move(estimator_factory)), fit_params_(fit_params), fitted_(false), n_outputs_(0),
      estimators_() {}

Estimator& MultiOutputRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    MatrixXd Y(X.rows(), 1);
    Y.col(0) = y;
    return fit(X, Y);
}

Estimator& MultiOutputRegressor::fit(const MatrixXd& X, const MatrixXd& Y) {
    if (X.rows() != Y.rows()) {
        throw std::invalid_argument("X and Y must have the same number of samples");
    }
    n_outputs_ = static_cast<int>(Y.cols());
    estimators_.clear();

    for (int j = 0; j < n_outputs_; ++j) {
        auto estimator = create_regressor(estimator_factory_);
        fit_regressor(estimator, X, Y.col(j), fit_params_, sample_weight_);
        estimators_.push_back(estimator);
    }

    fitted_ = true;
    return *this;
}

Estimator& MultiOutputRegressor::fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, Y);
}

Estimator& MultiOutputRegressor::partial_fit(const MatrixXd& X, const MatrixXd& Y) {
    if (!fitted_) {
        return fit(X, Y);
    }
    if (Y.cols() != n_outputs_) {
        throw std::invalid_argument("Y must have one column per output");
    }
    for (int output = 0; output < n_outputs_; ++output) {
        auto* network = dynamic_cast<neural_network::MLPRegressor*>(estimators_[static_cast<size_t>(output)].get());
        if (network == nullptr) {
            throw std::invalid_argument("partial_fit requires an estimator that supports partial_fit");
        }
        network->partial_fit(X, Y.col(output));
    }
    return *this;
}

MatrixXd MultiOutputRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MultiOutputRegressor must be fitted before predict");
    }
    MatrixXd predictions(X.rows(), n_outputs_);
    for (int j = 0; j < n_outputs_; ++j) {
        predictions.col(j) = estimators_[j]->predict(X);
    }
    return predictions;
}

Params MultiOutputRegressor::get_params() const {
    return Params{};
}

Estimator& MultiOutputRegressor::set_params(const Params& params) {
    (void)params;
    return *this;
}

ClassifierChain::ClassifierChain(std::function<std::shared_ptr<Classifier>()> estimator_factory,
                                 const std::vector<int>& order, int cv, int random_state,
                                 const std::string& chain_method, const Params& fit_params, bool random_order)
    : estimator_factory_(std::move(estimator_factory)), cv_(cv), random_state_(random_state),
      random_order_(random_order), chain_method_(chain_method), fit_params_(fit_params), fitted_(false),
      n_outputs_(0), order_(order), estimators_() {
    if (chain_method_ != "predict" && chain_method_ != "predict_proba" && chain_method_ != "predict_log_proba" &&
        chain_method_ != "decision_function") {
        throw std::invalid_argument("chain_method must be predict, predict_proba, predict_log_proba, or decision_function");
    }
    if (cv_ < 0) {
        throw std::invalid_argument("cv must be non-negative");
    }
}

Estimator& ClassifierChain::fit(const MatrixXd& X, const VectorXd& y) {
    MatrixXd Y(X.rows(), 1);
    Y.col(0) = y;
    return fit(X, Y);
}

Estimator& ClassifierChain::fit(const MatrixXd& X, const MatrixXd& Y) {
    if (X.rows() != Y.rows()) {
        throw std::invalid_argument("X and Y must have the same number of samples");
    }
    n_outputs_ = static_cast<int>(Y.cols());
    if (random_order_) {
        if (random_state_ < 0) {
            throw std::invalid_argument("random_state must be an integer when order='random'");
        }
        order_ = permute_order(n_outputs_, random_state_);
    } else if (order_.empty()) {
        order_.resize(static_cast<size_t>(n_outputs_));
        std::iota(order_.begin(), order_.end(), 0);
    }
    validate_order(order_, n_outputs_);

    estimators_.clear();
    MatrixXd chain = cv_ >= 2 ? MatrixXd::Zero(X.rows(), n_outputs_) : MatrixXd(X.rows(), n_outputs_);
    if (cv_ < 2) {
        for (int idx = 0; idx < n_outputs_; ++idx) {
            chain.col(idx) = Y.col(order_[static_cast<size_t>(idx)]);
        }
    }
    for (int idx = 0; idx < n_outputs_; ++idx) {
        const int output_idx = order_[static_cast<size_t>(idx)];
        MatrixXd previous = idx == 0 ? MatrixXd() : chain.leftCols(idx);
        MatrixXd X_aug = build_augmented(X, previous);
        auto estimator = create_classifier(estimator_factory_);
        fit_classifier(estimator, X_aug, Y.col(output_idx), fit_params_, sample_weight_);
        estimators_.push_back(estimator);
        if (cv_ >= 2 && idx + 1 < n_outputs_) {
            VectorXd oof = VectorXd::Zero(X.rows());
            for (const auto& split : stratified_kfold(Y.col(output_idx), cv_)) {
                const std::vector<int>& train = split.first;
                const std::vector<int>& test = split.second;
                if (train.empty() || test.empty()) {
                    continue;
                }
                MatrixXd X_train(static_cast<int>(train.size()), X_aug.cols());
                MatrixXd X_test(static_cast<int>(test.size()), X_aug.cols());
                VectorXd y_train(static_cast<int>(train.size()));
                for (size_t row = 0; row < train.size(); ++row) {
                    X_train.row(static_cast<int>(row)) = X_aug.row(train[row]);
                    y_train(static_cast<int>(row)) = Y(train[row], output_idx);
                }
                for (size_t row = 0; row < test.size(); ++row) {
                    X_test.row(static_cast<int>(row)) = X_aug.row(test[row]);
                }
                auto fold_estimator = create_classifier(estimator_factory_);
                fit_classifier(fold_estimator, X_train, y_train, fit_params_);
                const VectorXd predicted = chain_response(*fold_estimator, X_test, chain_method_);
                for (size_t row = 0; row < test.size(); ++row) {
                    oof(test[row]) = predicted(static_cast<int>(row));
                }
            }
            chain.col(idx) = oof;
        }
    }

    fitted_ = true;
    return *this;
}

Estimator& ClassifierChain::fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, Y);
}

MatrixXi ClassifierChain::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ClassifierChain must be fitted before predict");
    }
    MatrixXi predictions = MatrixXi::Zero(X.rows(), n_outputs_);
    MatrixXd prev;

    for (int idx = 0; idx < n_outputs_; ++idx) {
        int output_idx = order_[idx];
        MatrixXd X_aug = build_augmented(X, prev);
        VectorXi pred = estimators_[idx]->predict_classes(X_aug);
        predictions.col(output_idx) = pred;
        const VectorXd feature = chain_response(*estimators_[idx], X_aug, chain_method_);

        MatrixXd new_prev(X.rows(), idx + 1);
        if (idx > 0) {
            new_prev.leftCols(idx) = prev;
        }
        new_prev.col(idx) = feature;
        prev = new_prev;
    }

    return predictions;
}

std::vector<MatrixXd> ClassifierChain::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ClassifierChain must be fitted before predict_proba");
    }
    std::vector<MatrixXd> probs(n_outputs_);
    MatrixXd prev;

    for (int idx = 0; idx < n_outputs_; ++idx) {
        int output_idx = order_[idx];
        MatrixXd X_aug = build_augmented(X, prev);
        MatrixXd prob = estimators_[idx]->predict_proba(X_aug);
        probs[output_idx] = prob;

        const VectorXd feature = chain_response(*estimators_[idx], X_aug, chain_method_);
        MatrixXd new_prev(X.rows(), idx + 1);
        if (idx > 0) {
            new_prev.leftCols(idx) = prev;
        }
        new_prev.col(idx) = feature;
        prev = new_prev;
    }

    return probs;
}

std::vector<MatrixXd> ClassifierChain::predict_log_proba(const MatrixXd& X) const {
    std::vector<MatrixXd> probabilities = predict_proba(X);
    for (MatrixXd& probability : probabilities) {
        probability = log_probabilities(probability);
    }
    return probabilities;
}

MatrixXd ClassifierChain::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ClassifierChain must be fitted before decision_function");
    }
    MatrixXd decisions = MatrixXd::Zero(X.rows(), n_outputs_);
    MatrixXd prev;
    for (int idx = 0; idx < n_outputs_; ++idx) {
        const int output_idx = order_[static_cast<size_t>(idx)];
        MatrixXd X_aug = build_augmented(X, prev);
        decisions.col(output_idx) = estimators_[static_cast<size_t>(idx)]->decision_function(X_aug);
        const VectorXd feature = chain_response(*estimators_[static_cast<size_t>(idx)], X_aug, chain_method_);
        MatrixXd next(X.rows(), idx + 1);
        if (idx > 0) {
            next.leftCols(idx) = prev;
        }
        next.col(idx) = feature;
        prev = next;
    }
    return decisions;
}

Params ClassifierChain::get_params() const {
    Params params;
    params["order"] = join_indices(order_);
    params["cv"] = std::to_string(cv_);
    params["random_state"] = std::to_string(random_state_);
    params["chain_method"] = chain_method_;
    return params;
}

Estimator& ClassifierChain::set_params(const Params& params) {
    std::string order_str = utils::get_param_string(params, "order", "");
    if (!order_str.empty()) {
        order_ = parse_indices(order_str);
    }
    cv_ = utils::get_param_int(params, "cv", cv_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    chain_method_ = utils::get_param_string(params, "chain_method", chain_method_);
    return *this;
}

RegressorChain::RegressorChain(std::function<std::shared_ptr<Regressor>()> estimator_factory,
                               const std::vector<int>& order, int cv, int random_state, const Params& fit_params,
                               bool random_order)
    : estimator_factory_(std::move(estimator_factory)), cv_(cv), random_state_(random_state),
      random_order_(random_order), fit_params_(fit_params), fitted_(false), n_outputs_(0), order_(order),
      estimators_() {
    if (cv_ < 0) {
        throw std::invalid_argument("cv must be non-negative");
    }
    if (random_order_ && !order_.empty()) {
        throw std::invalid_argument("order='random' cannot be combined with an explicit order");
    }
}

Estimator& RegressorChain::fit(const MatrixXd& X, const VectorXd& y) {
    MatrixXd Y(X.rows(), 1);
    Y.col(0) = y;
    return fit(X, Y);
}

Estimator& RegressorChain::fit(const MatrixXd& X, const MatrixXd& Y) {
    if (X.rows() != Y.rows()) {
        throw std::invalid_argument("X and Y must have the same number of samples");
    }
    n_outputs_ = static_cast<int>(Y.cols());
    if (random_order_) {
        if (random_state_ < 0) {
            throw std::invalid_argument("random_state must be an integer when order='random'");
        }
        order_ = permute_order(n_outputs_, random_state_);
    } else if (order_.empty()) {
        order_.resize(static_cast<size_t>(n_outputs_));
        std::iota(order_.begin(), order_.end(), 0);
    }
    validate_order(order_, n_outputs_);

    estimators_.clear();
    MatrixXd chain = cv_ >= 2 ? MatrixXd::Zero(X.rows(), n_outputs_) : MatrixXd(X.rows(), n_outputs_);
    if (cv_ < 2) {
        for (int idx = 0; idx < n_outputs_; ++idx) {
            chain.col(idx) = Y.col(order_[static_cast<size_t>(idx)]);
        }
    }
    for (int idx = 0; idx < n_outputs_; ++idx) {
        const int output_idx = order_[static_cast<size_t>(idx)];
        MatrixXd previous = idx == 0 ? MatrixXd() : chain.leftCols(idx);
        MatrixXd X_aug = build_augmented(X, previous);
        auto estimator = create_regressor(estimator_factory_);
        fit_regressor(estimator, X_aug, Y.col(output_idx), fit_params_, sample_weight_);
        estimators_.push_back(estimator);
        if (cv_ >= 2 && idx + 1 < n_outputs_) {
            VectorXd oof = VectorXd::Zero(X.rows());
            for (const auto& split : kfold_splits(static_cast<int>(X.rows()), cv_)) {
                const std::vector<int>& train = split.first;
                const std::vector<int>& test = split.second;
                if (train.empty() || test.empty()) {
                    continue;
                }
                MatrixXd X_train(static_cast<int>(train.size()), X_aug.cols());
                MatrixXd X_test(static_cast<int>(test.size()), X_aug.cols());
                VectorXd y_train(static_cast<int>(train.size()));
                for (size_t row = 0; row < train.size(); ++row) {
                    X_train.row(static_cast<int>(row)) = X_aug.row(train[row]);
                    y_train(static_cast<int>(row)) = Y(train[row], output_idx);
                }
                for (size_t row = 0; row < test.size(); ++row) {
                    X_test.row(static_cast<int>(row)) = X_aug.row(test[row]);
                }
                auto fold_estimator = create_regressor(estimator_factory_);
                fit_regressor(fold_estimator, X_train, y_train, fit_params_);
                VectorXd predicted = fold_estimator->predict(X_test);
                for (size_t row = 0; row < test.size(); ++row) {
                    oof(test[row]) = predicted(static_cast<int>(row));
                }
            }
            chain.col(idx) = oof;
        }
    }

    fitted_ = true;
    return *this;
}

Estimator& RegressorChain::fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, Y);
}

MatrixXd RegressorChain::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("RegressorChain must be fitted before predict");
    }
    MatrixXd predictions = MatrixXd::Zero(X.rows(), n_outputs_);
    MatrixXd prev;

    for (int idx = 0; idx < n_outputs_; ++idx) {
        int output_idx = order_[idx];
        MatrixXd X_aug = build_augmented(X, prev);
        VectorXd pred = estimators_[idx]->predict(X_aug);
        predictions.col(output_idx) = pred;

        MatrixXd new_prev(X.rows(), idx + 1);
        if (idx > 0) {
            new_prev.leftCols(idx) = prev;
        }
        new_prev.col(idx) = pred;
        prev = new_prev;
    }

    return predictions;
}

Params RegressorChain::get_params() const {
    Params params;
    params["order"] = join_indices(order_);
    params["cv"] = std::to_string(cv_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& RegressorChain::set_params(const Params& params) {
    std::string order_str = utils::get_param_string(params, "order", "");
    if (!order_str.empty()) {
        order_ = parse_indices(order_str);
    }
    cv_ = utils::get_param_int(params, "cv", cv_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace meta
} // namespace ingenuityml
