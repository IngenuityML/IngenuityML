#pragma once

#include "base.hpp"
#include "tree.hpp"
#include <vector>
#include <random>

namespace ingenuityml {
namespace tree {

/**
 * ExtraTreeClassifier - Extremely Randomized Tree Classifier
 * 
 * Similar to scikit-learn's ExtraTreeClassifier, uses random splits
 * at each node instead of finding the optimal split.
 */
class ExtraTreeClassifier : public Estimator, public Classifier {
private:
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    int max_features_;
    int random_state_;
    std::string criterion_ = "gini";
    std::string splitter_ = "random";
    double min_weight_fraction_leaf_ = 0.0;
    int max_leaf_nodes_ = -1;
    double min_impurity_decrease_ = 0.0;
    std::string class_weight_ = "none";
    std::vector<int> class_weight_labels_;
    std::vector<double> class_weight_values_;
    double ccp_alpha_ = 0.0;
    std::vector<int> monotonic_cst_;
    bool fitted_;
    int n_features_;
    int n_classes_;
    int n_nodes_ = 0;
    VectorXi classes_;
    std::unique_ptr<TreeNode> root_;

public:
    ExtraTreeClassifier(
        int max_depth = -1,
        int min_samples_split = 2,
        int min_samples_leaf = 1,
        int max_features = -1,
        int random_state = -1,
        const std::string& criterion = "gini",
        const std::string& splitter = "random",
        double min_weight_fraction_leaf = 0.0,
        int max_leaf_nodes = -1,
        double min_impurity_decrease = 0.0,
        const std::string& class_weight = "none",
        const std::vector<int>& class_weight_labels = {},
        const std::vector<double>& class_weight_values = {},
        double ccp_alpha = 0.0,
        const std::vector<int>& monotonic_cst = {}
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXi apply(const MatrixXd& X) const;
    MatrixXi decision_path(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

/**
 * ExtraTreeRegressor - Extremely Randomized Tree Regressor
 */
class ExtraTreeRegressor : public Estimator, public Regressor {
private:
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    int max_features_;
    int random_state_;
    std::string criterion_ = "mse";
    std::string splitter_ = "random";
    double min_weight_fraction_leaf_ = 0.0;
    int max_leaf_nodes_ = -1;
    double min_impurity_decrease_ = 0.0;
    double ccp_alpha_ = 0.0;
    std::vector<int> monotonic_cst_;
    bool fitted_;
    int n_features_;
    int n_nodes_ = 0;
    std::unique_ptr<TreeNode> root_;

public:
    ExtraTreeRegressor(
        int max_depth = -1,
        int min_samples_split = 2,
        int min_samples_leaf = 1,
        int max_features = -1,
        int random_state = -1,
        const std::string& criterion = "mse",
        const std::string& splitter = "random",
        double min_weight_fraction_leaf = 0.0,
        int max_leaf_nodes = -1,
        double min_impurity_decrease = 0.0,
        double ccp_alpha = 0.0,
        const std::vector<int>& monotonic_cst = {}
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd predict(const MatrixXd& X) const override;
    VectorXi apply(const MatrixXd& X) const;
    MatrixXi decision_path(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

} // namespace tree
} // namespace ingenuityml

