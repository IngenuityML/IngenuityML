#pragma once

#include "base.hpp"
#include "tree.hpp"
#include <Eigen/Dense>
#include <vector>
#include <random>
#include <fstream>

namespace ingenuityml {
namespace ensemble {

class RandomForestClassifier : public Estimator, public Classifier {
private:
    int n_estimators_;
    int max_depth_;
    int max_features_; // #features considered at split (sqrt for clf)
    int random_state_;
    std::string criterion_ = "gini";
    int min_samples_split_ = 2;
    int min_samples_leaf_ = 1;
    double min_weight_fraction_leaf_ = 0.0;
    int max_leaf_nodes_ = -1;
    double min_impurity_decrease_ = 0.0;
    bool bootstrap_ = true;
    bool oob_score_ = false;
    bool warm_start_ = false;
    std::string class_weight_ = "none";
    std::vector<int> class_weight_labels_;
    std::vector<double> class_weight_values_;
    double ccp_alpha_ = 0.0;
    double max_samples_ = -1.0;
    std::vector<int> monotonic_cst_;
    int n_features_;
    bool fitted_ = false;
    double oob_score_value_ = 0.0;
    std::vector<int> classes_;
    std::vector<tree::DecisionTreeClassifier> trees_;

public:
    RandomForestClassifier(int n_estimators = 100, int max_depth = -1, int max_features = -1, int random_state = -1,
                           const std::string& criterion = "gini", int min_samples_split = 2, int min_samples_leaf = 1,
                           double min_weight_fraction_leaf = 0.0, int max_leaf_nodes = -1,
                           double min_impurity_decrease = 0.0, bool bootstrap = true, bool oob_score = false,
                           bool warm_start = false, const std::string& class_weight = "none",
                           const std::vector<int>& class_weight_labels = {},
                           const std::vector<double>& class_weight_values = {}, double ccp_alpha = 0.0,
                           double max_samples = -1.0, const std::vector<int>& monotonic_cst = {})
        : n_estimators_(n_estimators), max_depth_(max_depth), max_features_(max_features), random_state_(random_state),
          criterion_(criterion), min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf),
          min_weight_fraction_leaf_(min_weight_fraction_leaf), max_leaf_nodes_(max_leaf_nodes),
          min_impurity_decrease_(min_impurity_decrease), bootstrap_(bootstrap), oob_score_(oob_score),
          warm_start_(warm_start), class_weight_(class_weight), class_weight_labels_(class_weight_labels),
          class_weight_values_(class_weight_values), ccp_alpha_(ccp_alpha), max_samples_(max_samples),
          monotonic_cst_(monotonic_cst), n_features_(0) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    double oob_score() const { return oob_score_value_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    // Model persistence
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);
};

class RandomForestRegressor : public Estimator, public Regressor {
private:
    int n_estimators_;
    int max_depth_;
    int max_features_;
    int random_state_;
    std::string criterion_ = "mse";
    int min_samples_split_ = 2;
    int min_samples_leaf_ = 1;
    double min_weight_fraction_leaf_ = 0.0;
    int max_leaf_nodes_ = -1;
    double min_impurity_decrease_ = 0.0;
    bool bootstrap_ = true;
    bool oob_score_ = false;
    bool warm_start_ = false;
    double ccp_alpha_ = 0.0;
    double max_samples_ = -1.0;
    std::vector<int> monotonic_cst_;
    int n_features_;
    bool fitted_ = false;
    double oob_score_value_ = 0.0;
    std::vector<tree::DecisionTreeRegressor> trees_;

public:
    RandomForestRegressor(int n_estimators = 100, int max_depth = -1, int max_features = -1, int random_state = -1,
                          const std::string& criterion = "mse", int min_samples_split = 2, int min_samples_leaf = 1,
                          double min_weight_fraction_leaf = 0.0, int max_leaf_nodes = -1,
                          double min_impurity_decrease = 0.0, bool bootstrap = true, bool oob_score = false,
                          bool warm_start = false, double ccp_alpha = 0.0, double max_samples = -1.0,
                          const std::vector<int>& monotonic_cst = {})
        : n_estimators_(n_estimators), max_depth_(max_depth), max_features_(max_features), random_state_(random_state),
          criterion_(criterion), min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf),
          min_weight_fraction_leaf_(min_weight_fraction_leaf), max_leaf_nodes_(max_leaf_nodes),
          min_impurity_decrease_(min_impurity_decrease), bootstrap_(bootstrap), oob_score_(oob_score),
          warm_start_(warm_start), ccp_alpha_(ccp_alpha), max_samples_(max_samples), monotonic_cst_(monotonic_cst),
          n_features_(0) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd predict(const MatrixXd& X) const override;
    double oob_score() const { return oob_score_value_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    // Model persistence
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);
};

} // namespace ensemble
} // namespace ingenuityml


