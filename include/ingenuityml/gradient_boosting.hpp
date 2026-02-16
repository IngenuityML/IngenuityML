#pragma once

#include "base.hpp"
#include "tree.hpp"
#include <Eigen/Dense>
#include <string>
#include <vector>
#include <random>
#include <fstream>

namespace ingenuityml {
namespace ensemble {

/**
 * Gradient Boosting Classifier
 * 
 * Gradient boosting builds an additive model in a forward stage-wise fashion.
 * It optimizes an arbitrary differentiable loss function by fitting weak learners
 * to the negative gradients of the loss function.
 */
class GradientBoostingClassifier : public Estimator, public Classifier {
private:
    int n_estimators_;
    double learning_rate_;
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    double min_impurity_decrease_;
    int random_state_;
    int n_features_;
    bool fitted_ = false;
    
    std::vector<tree::DecisionTreeRegressor> estimators_;
    VectorXd init_prediction_;
    std::vector<int> classes_;

public:
    GradientBoostingClassifier(int n_estimators = 100, double learning_rate = 0.1,
                              int max_depth = 3, int min_samples_split = 2,
                              int min_samples_leaf = 1, double min_impurity_decrease = 0.0,
                              int random_state = -1)
        : n_estimators_(n_estimators), learning_rate_(learning_rate), max_depth_(max_depth),
          min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf),
          min_impurity_decrease_(min_impurity_decrease), random_state_(random_state), n_features_(0) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    // Model persistence
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);

    // Additional methods
    int n_estimators() const { return n_estimators_; }
    double learning_rate() const { return learning_rate_; }
    const std::vector<int>& classes() const { 
        if (!fitted_) throw std::runtime_error("GradientBoostingClassifier must be fitted before accessing classes.");
        return classes_; 
    }

private:
    MatrixXd raw_decision(const MatrixXd& X) const;
};

/**
 * Gradient Boosting Regressor
 * 
 * Gradient boosting for regression tasks using squared error loss.
 */
class GradientBoostingRegressor : public Estimator, public Regressor {
private:
    int n_estimators_;
    double learning_rate_;
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    double min_impurity_decrease_;
    int random_state_;
    int n_features_;
    bool fitted_ = false;
    
    std::vector<tree::DecisionTreeRegressor> estimators_;
    double init_prediction_;

public:
    GradientBoostingRegressor(int n_estimators = 100, double learning_rate = 0.1,
                              int max_depth = 3, int min_samples_split = 2,
                              int min_samples_leaf = 1, double min_impurity_decrease = 0.0,
                              int random_state = -1)
        : n_estimators_(n_estimators), learning_rate_(learning_rate), max_depth_(max_depth),
          min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf),
          min_impurity_decrease_(min_impurity_decrease), random_state_(random_state), n_features_(0) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd predict(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    // Model persistence
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);

    // Additional methods
    int n_estimators() const { return n_estimators_; }
    double learning_rate() const { return learning_rate_; }
};

/**
 * Histogram gradient boosting classifier.
 *
 * Binary problems use one half-binomial tree per iteration. Multiclass problems
 * use one diagonal-Newton tree per class.
 */
class HistGradientBoostingClassifier : public Estimator, public Classifier {
public:
    struct Node {
        int feature = -1;
        int bin = -1;
        int left = -1;
        int right = -1;
        double value = 0.0;
        bool leaf = true;
    };

private:
    int max_iter_;
    double learning_rate_;
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    double min_gain_to_split_;
    int random_state_;
    int max_leaf_nodes_;
    int max_bins_;
    double l2_regularization_;
    int early_stopping_mode_;
    double validation_fraction_;
    int n_iter_no_change_;
    double tol_;
    std::string scoring_;
    bool fitted_ = false;
    int n_iter_ = 0;
    int n_trees_per_iteration_ = 1;
    std::vector<int> classes_;
    std::vector<double> baseline_;
    std::vector<float> thresholds_;
    std::vector<int> threshold_starts_;
    std::vector<int> bins_per_feature_;
    std::vector<std::vector<Node>> trees_;

    MatrixXd raw_scores(const MatrixXd& X) const;

public:
    HistGradientBoostingClassifier(int max_iter = 100, double learning_rate = 0.1,
                                   int max_depth = 3, int min_samples_split = 2,
                                   int min_samples_leaf = 1, double min_impurity_decrease = 0.0,
                                   int random_state = -1, int max_leaf_nodes = 31,
                                   int max_bins = 255, double l2_regularization = 0.0,
                                   int early_stopping_mode = -1, double validation_fraction = 0.1,
                                   int n_iter_no_change = 10, double tol = 1e-7,
                                   const std::string& scoring = "loss");

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    void save(const std::string& filepath) const;
    void load(const std::string& filepath);

    int max_iter() const { return max_iter_; }
    double learning_rate() const { return learning_rate_; }
    int n_iter() const;
    const std::vector<int>& classes() const;
};

/**
 * Hist Gradient Boosting Regressor
 *
 * Wrapper around GradientBoostingRegressor with a HistGradientBoosting-like interface.
 */
class HistGradientBoostingRegressor : public Estimator, public Regressor {
public:
    struct Node {
        int feature = -1;
        int bin = -1;
        int left = -1;
        int right = -1;
        double value = 0.0;
        bool leaf = true;
    };

private:
    int max_iter_;
    double learning_rate_;
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    double min_gain_to_split_;
    int random_state_;
    int max_leaf_nodes_;
    int max_bins_;
    double l2_regularization_;
    int early_stopping_mode_;
    double validation_fraction_;
    int n_iter_no_change_;
    double tol_;
    std::string scoring_;
    bool fitted_ = false;
    int n_iter_ = 0;
    double baseline_ = 0.0;
    std::vector<float> thresholds_;
    std::vector<int> threshold_starts_;
    std::vector<int> bins_per_feature_;
    std::vector<std::vector<Node>> trees_;

public:
    HistGradientBoostingRegressor(int max_iter = 100, double learning_rate = 0.1,
                                  int max_depth = 3, int min_samples_split = 2,
                                  int min_samples_leaf = 1, double min_impurity_decrease = 0.0,
                                  int random_state = -1, int max_leaf_nodes = 31,
                                  int max_bins = 255, double l2_regularization = 0.0,
                                  int early_stopping_mode = -1, double validation_fraction = 0.1,
                                  int n_iter_no_change = 10, double tol = 1e-7,
                                  const std::string& scoring = "loss");

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd predict(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    void save(const std::string& filepath) const;
    void load(const std::string& filepath);

    int max_iter() const { return max_iter_; }
    double learning_rate() const { return learning_rate_; }
    int n_iter() const;
};

} // namespace ensemble
} // namespace ingenuityml
