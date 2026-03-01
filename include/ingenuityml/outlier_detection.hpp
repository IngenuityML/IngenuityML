#pragma once

#include "base.hpp"
#include "tree.hpp"
#include "neighbors.hpp"
#include "covariance.hpp"
#include <vector>
#include <random>

namespace ingenuityml {
namespace outlier_detection {

/**
 * IsolationForest - Isolation Forest for outlier detection
 * 
 * Similar to scikit-learn's IsolationForest, uses random trees to isolate outliers.
 */
class IsolationForest : public Estimator {
private:
    int n_estimators_;
    int max_samples_;
    double contamination_;
    int random_state_;
    double max_features_;
    bool bootstrap_;
    bool warm_start_;
    bool fitted_;
    double offset_;
    int max_samples_used_;
    std::vector<std::unique_ptr<tree::TreeNode>> trees_;
    std::vector<std::vector<int>> tree_features_;

public:
    IsolationForest(
        int n_estimators = 100,
        int max_samples = -1,
        double contamination = 0.1,
        int random_state = -1,
        double max_features = 1.0,
        bool bootstrap = false,
        bool warm_start = false
    );
    IsolationForest(int n_estimators, double contamination, int random_state = -1);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXi predict(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    double offset() const { return offset_; }
    VectorXi fit_predict(const MatrixXd& X);
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

private:
    std::unique_ptr<tree::TreeNode> build_isolation_tree(const MatrixXd& X, const std::vector<int>& samples,
                                                         const std::vector<int>& features, int depth, int max_depth,
                                                         std::mt19937& rng);
    double path_length(const tree::TreeNode* node, const VectorXd& sample, int depth) const;
};

/**
 * LocalOutlierFactor - Local Outlier Factor for outlier detection
 * 
 * Similar to scikit-learn's LocalOutlierFactor, uses local density to detect outliers.
 */
class LocalOutlierFactor : public Estimator {
private:
    int n_neighbors_;
    std::string metric_;
    double contamination_;
    bool novelty_;
    int p_;
    std::vector<double> feature_weights_;
    std::string algorithm_;
    int leaf_size_;
    bool auto_contamination_;
    bool fitted_;
    MatrixXd X_fitted_;
    VectorXd lrd_;
    VectorXd negative_outlier_factor_;
    MatrixXd neighbor_distances_;
    double offset_;
    int n_neighbors_used_;

public:
    LocalOutlierFactor(
        int n_neighbors = 20,
        const std::string& metric = "minkowski",
        double contamination = 0.1,
        bool novelty = false,
        int p = 2,
        const std::vector<double>& feature_weights = {},
        const std::string& algorithm = "auto",
        int leaf_size = 30,
        bool auto_contamination = false
    );

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    VectorXi fit_predict(const MatrixXd& X);
    const VectorXd& negative_outlier_factor() const { return negative_outlier_factor_; }
    double offset() const { return offset_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

private:
    void require_novelty(const char* method) const;
    void neighbors_of(
        const MatrixXd& queries,
        bool exclude_aligned_self,
        MatrixXd& distances,
        MatrixXi& indices
    ) const;
    VectorXd reachability_density(const MatrixXd& distances, const MatrixXi& indices) const;
};

using EllipticEnvelope = covariance::EllipticEnvelope;

} // namespace outlier_detection
} // namespace ingenuityml
