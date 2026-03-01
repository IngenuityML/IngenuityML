#pragma once

#include "base.hpp"
#include <string>

namespace ingenuityml {
namespace density {

/**
 * Kernel density estimate using the brute-force formula from
 * sklearn.neighbors.tests.test_kde.compute_kernel_slow and the kernel
 * normalization in sklearn.neighbors._binary_tree.
 * Positive atol or rtol still returns the exact density, which satisfies
 * sklearn's tolerance contract. metric, kernel, bandwidth, and sample_weight
 * change the value.
 */
class KernelDensity : public Estimator {
private:
    double bandwidth_;
    std::string bandwidth_method_;
    std::string kernel_;
    std::string algorithm_;
    std::string metric_;
    double atol_;
    double rtol_;
    bool breadth_first_;
    int leaf_size_;
    double metric_p_;
    bool fitted_;
    double bandwidth_fitted_;
    MatrixXd X_train_;
    VectorXd sample_weight_;
    double sum_weight_;

    double distance(const VectorXd& left, const VectorXd& right) const;
    double log_kernel_norm(double bandwidth, int dimension) const;
    double log_kernel(double dist, double bandwidth) const;

public:
    KernelDensity(double bandwidth = 1.0, const std::string& kernel = "gaussian",
                  const std::string& algorithm = "auto", const std::string& metric = "euclidean",
                  double atol = 0.0, double rtol = 0.0, bool breadth_first = true, int leaf_size = 40,
                  double metric_p = 2.0);
    KernelDensity(const std::string& bandwidth, const std::string& kernel = "gaussian",
                  const std::string& algorithm = "auto", const std::string& metric = "euclidean",
                  double atol = 0.0, double rtol = 0.0, bool breadth_first = true, int leaf_size = 40,
                  double metric_p = 2.0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd score_samples(const MatrixXd& X) const;
    double score(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    double bandwidth() const { return bandwidth_fitted_; }

private:
    void configure(double bandwidth, const std::string& method, const std::string& kernel,
                   const std::string& algorithm, const std::string& metric, double atol, double rtol,
                   bool breadth_first, int leaf_size, double metric_p);
};

} // namespace density
} // namespace ingenuityml
