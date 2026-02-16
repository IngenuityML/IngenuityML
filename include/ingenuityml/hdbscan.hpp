#pragma once

#include "base.hpp"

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
    bool fitted_ = false;
    VectorXi labels_;
    VectorXd probabilities_;

public:
    HDBSCAN(int min_cluster_size = 5, int min_samples = -1, double alpha = 1.0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    const VectorXi& labels() const { return labels_; }
    const VectorXd& probabilities() const { return probabilities_; }
};

} // namespace cluster
} // namespace ingenuityml
