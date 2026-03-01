#pragma once

#include "base.hpp"
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <unordered_map>
#include <map>
#include <memory>
#include <algorithm>
#include <fstream>
#include <functional>
#include <limits>

namespace ingenuityml {
namespace tree {

/**
 * Decision Tree Node
 */
struct TreeNode {
    bool is_leaf;
    int feature_index;
    double threshold;
    double value;  // For regression or class probability
    int class_label;  // For classification
    std::map<int, int> class_counts;  // For classification probability calculation
    std::unique_ptr<TreeNode> left;
    std::unique_ptr<TreeNode> right;
    int node_id;
    double impurity = 0.0;
    double weighted_samples = 0.0;
    int sample_count = 0;
    double split_improvement = 0.0;
    int subtree_leaves = 1;
    double subtree_risk = 0.0;
    std::vector<double> class_proba;
    
    TreeNode() : is_leaf(false), feature_index(-1), threshold(0.0), 
                 value(0.0), class_label(-1), node_id(-1) {}
};

inline int assign_node_ids(TreeNode* node, int next_id) {
    if (node == nullptr) {
        return next_id;
    }
    node->node_id = next_id++;
    if (!node->is_leaf) {
        next_id = assign_node_ids(node->left.get(), next_id);
        next_id = assign_node_ids(node->right.get(), next_id);
    }
    return next_id;
}

inline int count_leaves(const TreeNode* node) {
    if (node == nullptr) {
        return 0;
    }
    if (node->is_leaf || node->left == nullptr || node->right == nullptr) {
        return 1;
    }
    return count_leaves(node->left.get()) + count_leaves(node->right.get());
}

inline void collapse_subtree(TreeNode* node) {
    if (node == nullptr) {
        return;
    }
    node->is_leaf = true;
    node->feature_index = -1;
    node->left.reset();
    node->right.reset();
    node->subtree_leaves = 1;
    node->subtree_risk = node->weighted_samples * node->impurity;
}

inline void annotate_cost_complexity(TreeNode* node) {
    if (node == nullptr) {
        return;
    }
    if (node->is_leaf || node->left == nullptr || node->right == nullptr) {
        node->subtree_leaves = 1;
        node->subtree_risk = node->weighted_samples * node->impurity;
        return;
    }
    annotate_cost_complexity(node->left.get());
    annotate_cost_complexity(node->right.get());
    node->subtree_leaves = node->left->subtree_leaves + node->right->subtree_leaves;
    node->subtree_risk = node->left->subtree_risk + node->right->subtree_risk;
}

inline void limit_leaf_nodes(TreeNode* root, int max_leaf_nodes) {
    if (root == nullptr || max_leaf_nodes < 2) {
        return;
    }
    while (count_leaves(root) > max_leaf_nodes) {
        TreeNode* weakest = nullptr;
        double weakest_improvement = std::numeric_limits<double>::infinity();
        std::vector<TreeNode*> pending{root};
        while (!pending.empty()) {
            TreeNode* node = pending.back();
            pending.pop_back();
            if (node == nullptr || node->is_leaf || node->left == nullptr || node->right == nullptr) {
                continue;
            }
            if (node->left->is_leaf && node->right->is_leaf) {
                if (node->split_improvement < weakest_improvement) {
                    weakest_improvement = node->split_improvement;
                    weakest = node;
                }
            } else {
                pending.push_back(node->left.get());
                pending.push_back(node->right.get());
            }
        }
        if (weakest == nullptr) {
            break;
        }
        collapse_subtree(weakest);
    }
}

inline void cost_complexity_prune(TreeNode* root, double ccp_alpha) {
    if (root == nullptr || !(ccp_alpha > 0.0)) {
        return;
    }
    const double total = root->weighted_samples > 0.0 ? root->weighted_samples : 1.0;
    while (!root->is_leaf && root->left != nullptr && root->right != nullptr) {
        annotate_cost_complexity(root);
        TreeNode* weakest = nullptr;
        double weakest_alpha = std::numeric_limits<double>::infinity();
        std::vector<TreeNode*> pending{root};
        while (!pending.empty()) {
            TreeNode* node = pending.back();
            pending.pop_back();
            if (node == nullptr || node->is_leaf || node->subtree_leaves <= 1) {
                continue;
            }
            const double node_risk = node->weighted_samples * node->impurity / total;
            const double branch_risk = node->subtree_risk / total;
            const double alpha = (node_risk - branch_risk) / static_cast<double>(node->subtree_leaves - 1);
            if (alpha < weakest_alpha) {
                weakest_alpha = alpha;
                weakest = node;
            }
            if (node->left != nullptr) {
                pending.push_back(node->left.get());
            }
            if (node->right != nullptr) {
                pending.push_back(node->right.get());
            }
        }
        if (weakest == nullptr || weakest_alpha > ccp_alpha) {
            break;
        }
        collapse_subtree(weakest);
    }
}

/**
 * Decision Tree Classifier
 * 
 * Simplified CART implementation for classification
 */
class DecisionTreeClassifier : public Estimator, public Classifier {
private:
    std::unique_ptr<TreeNode> root_;
    bool fitted_;
    std::string criterion_;
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    double min_impurity_decrease_;
    int random_state_;
    int max_features_;
    std::string splitter_ = "best";
    double min_weight_fraction_leaf_ = 0.0;
    int max_leaf_nodes_ = -1;
    std::string class_weight_ = "none";
    std::vector<int> class_weight_labels_;
    std::vector<double> class_weight_values_;
    double ccp_alpha_ = 0.0;
    std::vector<int> monotonic_cst_;
    int n_classes_;
    int n_features_;
    int n_nodes_ = 0;
    std::vector<int> classes_;
    MatrixXd X_train_;

public:
    DecisionTreeClassifier(const std::string& criterion = "gini", int max_depth = -1,
                          int min_samples_split = 2, int min_samples_leaf = 1,
                          double min_impurity_decrease = 0.0, int random_state = -1,
                          int max_features = -1, const std::string& splitter = "best",
                          double min_weight_fraction_leaf = 0.0, int max_leaf_nodes = -1,
                          const std::string& class_weight = "none",
                          const std::vector<int>& class_weight_labels = {},
                          const std::vector<double>& class_weight_values = {},
                          double ccp_alpha = 0.0, const std::vector<int>& monotonic_cst = {});
    const std::vector<int>& classes() const { return classes_; }
    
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
    bool is_fitted() const override;
    
    // Model persistence
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);

private:
    void build_tree(const MatrixXd& X, const VectorXi& y);
    std::unique_ptr<TreeNode> build_tree_recursive(const MatrixXd& X, const VectorXi& y,
                                                  const std::vector<int>& samples, int depth);
    std::pair<int, double> find_best_split(const MatrixXd& X, const VectorXi& y,
                                         const std::vector<int>& samples);
    double gini_impurity(const VectorXi& y, const std::vector<int>& samples);
    double entropy(const VectorXi& y, const std::vector<int>& samples);
    std::pair<std::vector<int>, std::vector<int>> split_samples(const MatrixXd& X,
                                                               const std::vector<int>& samples,
                                                               int feature, double threshold);
    std::unique_ptr<TreeNode> create_leaf(const VectorXi& y, const std::vector<int>& samples);
    int predict_single(const VectorXd& x) const;
    VectorXd predict_proba_single(const VectorXd& x) const;
};

/**
 * Decision Tree Regressor
 * 
 * Simplified CART implementation for regression
 */
class DecisionTreeRegressor : public Estimator, public Regressor {
private:
    std::unique_ptr<TreeNode> root_;
    bool fitted_;
    std::string criterion_;
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    double min_impurity_decrease_;
    int random_state_;
    int max_features_;
    int splitter_seed_ = -1;
    std::string splitter_ = "best";
    double min_weight_fraction_leaf_ = 0.0;
    int max_leaf_nodes_ = -1;
    double ccp_alpha_ = 0.0;
    std::vector<int> monotonic_cst_;
    int n_features_;
    int n_nodes_ = 0;
    MatrixXd X_train_;

public:
    DecisionTreeRegressor(const std::string& criterion = "mse", int max_depth = -1,
                         int min_samples_split = 2, int min_samples_leaf = 1,
                         double min_impurity_decrease = 0.0, int random_state = -1,
                         int max_features = -1, const std::string& splitter = "best",
                         double min_weight_fraction_leaf = 0.0, int max_leaf_nodes = -1,
                         double ccp_alpha = 0.0, const std::vector<int>& monotonic_cst = {});
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    void set_splitter_seed(int seed) { splitter_seed_ = seed; }
    void replace_terminal_values(const MatrixXd& X, const std::function<double(const std::vector<int>&)>& value_of);
    VectorXd predict(const MatrixXd& X) const override;
    VectorXi apply(const MatrixXd& X) const;
    MatrixXi decision_path(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override;
    
    // Model persistence
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);

private:
    void build_tree(const MatrixXd& X, const VectorXd& y);
    std::unique_ptr<TreeNode> build_tree_recursive(const MatrixXd& X, const VectorXd& y,
                                                  const std::vector<int>& samples, int depth);
    std::pair<int, double> find_best_split(const MatrixXd& X, const VectorXd& y,
                                         const std::vector<int>& samples);
    double calculate_mse(const VectorXd& y, const std::vector<int>& samples);
    std::pair<std::vector<int>, std::vector<int>> split_samples(const MatrixXd& X,
                                                               const std::vector<int>& samples,
                                                               int feature, double threshold);
    std::unique_ptr<TreeNode> create_leaf(const VectorXd& y, const std::vector<int>& samples);
    double predict_single(const VectorXd& x) const;
};

} // namespace tree
} // namespace ingenuityml
