#pragma once

#include "base.hpp"
#include <string>

namespace ingenuityml {
namespace cluster {

/**
 * Hierarchical density-based clustering.
 * Euclidean distance, the brute-force minimum spanning tree, and excess-of-mass selection.
 */
class HDBSCAN : public Estimator {
private:
    int min_cluster_size_;
    int min_samples_;
    double alpha_;
    double cluster_selection_epsilon_;
    int max_cluster_size_;
    std::string metric_;
    double metric_p_;
    VectorXd metric_weights_;
    std::string algorithm_;
    int leaf_size_;
    std::string cluster_selection_method_;
    bool allow_single_cluster_;
    std::string store_centers_;
    bool fitted_ = false;
    VectorXi labels_;
    VectorXd probabilities_;
    MatrixXd centroids_;
    MatrixXd medoids_;

public:
    // max_cluster_size < 0 is None. metric_p is metric_params["p"].
    // metric_weights is metric_params["w"] or ["V"]. store_centers is "", "centroid", "medoid", or "both".
    HDBSCAN(int min_cluster_size = 5, int min_samples = -1, double alpha = 1.0,
            double cluster_selection_epsilon = 0.0, int max_cluster_size = -1,
            const std::string& metric = "euclidean", double metric_p = 2.0,
            const VectorXd& metric_weights = VectorXd(), const std::string& algorithm = "auto",
            int leaf_size = 40, const std::string& cluster_selection_method = "eom",
            bool allow_single_cluster = false, const std::string& store_centers = "");

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    const VectorXi& labels() const { return labels_; }
    const VectorXd& probabilities() const { return probabilities_; }
    const MatrixXd& centroids() const { return centroids_; }
    const MatrixXd& medoids() const { return medoids_; }
};

} // namespace cluster
} // namespace ingenuityml
