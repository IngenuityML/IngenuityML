#pragma once

#include "base.hpp"
#include <vector>
#include <string>
#include <memory>
#include <functional>

namespace ingenuityml {
namespace ensemble {

using ClassifierFactory = std::function<std::shared_ptr<Classifier>()>;
using RegressorFactory = std::function<std::shared_ptr<Regressor>()>;

/**
 * BaggingClassifier - Bagging ensemble for classification
 * 
 * Similar to scikit-learn's BaggingClassifier, creates an ensemble
 * by training multiple classifiers on bootstrap samples.
 */
class BaggingClassifier : public Estimator, public Classifier {
private:
    ClassifierFactory base_estimator_;
    int n_estimators_;
    int max_samples_;
    int max_features_;
    int random_state_;
    bool bootstrap_;
    bool fitted_;
    std::vector<std::shared_ptr<Classifier>> estimators_;
    std::vector<std::vector<int>> estimator_features_;
    VectorXi classes_;

public:
    BaggingClassifier(
        ClassifierFactory base_estimator,
        int n_estimators = 10,
        int max_samples = -1,
        int max_features = -1,
        int random_state = -1,
        bool bootstrap = true
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

/**
 * BaggingRegressor - Bagging ensemble for regression
 */
class BaggingRegressor : public Estimator, public Regressor {
private:
    RegressorFactory base_estimator_;
    int n_estimators_;
    int max_samples_;
    int max_features_;
    int random_state_;
    bool bootstrap_;
    bool fitted_;
    std::vector<std::shared_ptr<Regressor>> estimators_;
    std::vector<std::vector<int>> estimator_features_;

public:
    BaggingRegressor(
        RegressorFactory base_estimator,
        int n_estimators = 10,
        int max_samples = -1,
        int max_features = -1,
        int random_state = -1,
        bool bootstrap = true
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd predict(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * VotingClassifier - Voting ensemble for classification
 * 
 * Similar to scikit-learn's VotingClassifier, combines predictions
 * from multiple classifiers using voting.
 */
class VotingClassifier : public Estimator, public Classifier {
private:
    std::vector<std::pair<std::string, std::shared_ptr<Classifier>>> estimators_;
    std::string voting_;
    VectorXd weights_;
    bool flatten_transform_;
    bool fitted_;
    VectorXi classes_;

    VectorXd estimator_weights() const;
    std::vector<MatrixXd> collected_probabilities(const MatrixXd& X) const;

public:
    VotingClassifier(
        const std::vector<std::pair<std::string, std::shared_ptr<Classifier>>>& estimators,
        const std::string& voting = "hard",
        const VectorXd& weights = VectorXd(),
        bool flatten_transform = true
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    VectorXd decision_function(const MatrixXd& X) const override;
    MatrixXd transform(const MatrixXd& X) const;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y);
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    std::vector<MatrixXd> collected_probabilities_public(const MatrixXd& X) const { return collected_probabilities(X); }
    const std::string& voting() const { return voting_; }
    bool flatten_transform() const { return flatten_transform_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

/**
 * VotingRegressor - Voting ensemble for regression
 */
class VotingRegressor : public Estimator, public Regressor {
private:
    std::vector<std::pair<std::string, std::shared_ptr<Regressor>>> estimators_;
    VectorXd weights_;
    bool fitted_;

public:
    VotingRegressor(
        const std::vector<std::pair<std::string, std::shared_ptr<Regressor>>>& estimators,
        const VectorXd& weights = VectorXd()
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd predict(const MatrixXd& X) const override;
    MatrixXd transform(const MatrixXd& X) const;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y);
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * StackingClassifier - Stacking ensemble for classification
 * 
 * Similar to scikit-learn's StackingClassifier, uses a meta-classifier
 * to combine predictions from base classifiers.
 */
class StackingClassifier : public Estimator, public Classifier {
private:
    std::vector<std::pair<std::string, std::shared_ptr<Classifier>>> base_estimators_;
    std::shared_ptr<Classifier> meta_classifier_;
    bool fitted_;
    VectorXi classes_;

public:
    StackingClassifier(
        const std::vector<std::pair<std::string, std::shared_ptr<Classifier>>>& base_estimators,
        std::shared_ptr<Classifier> meta_classifier
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

/**
 * StackingRegressor - Stacking ensemble for regression
 */
class StackingRegressor : public Estimator, public Regressor {
private:
    std::vector<std::pair<std::string, std::shared_ptr<Regressor>>> base_estimators_;
    std::shared_ptr<Regressor> meta_regressor_;
    bool fitted_;

public:
    StackingRegressor(
        const std::vector<std::pair<std::string, std::shared_ptr<Regressor>>>& base_estimators,
        std::shared_ptr<Regressor> meta_regressor
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd predict(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

} // namespace ensemble
} // namespace ingenuityml

