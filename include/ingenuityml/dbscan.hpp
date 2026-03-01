#pragma once

#include "base.hpp"
#include <Eigen/Dense>
#include <vector>

namespace ingenuityml {
namespace cluster {

class DBSCAN : public Estimator {
private:
    double eps_;
    int min_samples_;
    std::string metric_;
    double p_;
    VectorXd feature_weights_;
    std::string algorithm_;
    int leaf_size_;
    bool fitted_ = false;
    VectorXi labels_;

public:
    DBSCAN(double eps = 0.5, int min_samples = 5, const std::string& metric = "euclidean", double p = 2.0,
           const VectorXd& feature_weights = VectorXd(), const std::string& algorithm = "auto", int leaf_size = 30);

    Estimator& fit(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXi fit_predict(const MatrixXd& X);
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const VectorXi& labels() const {
        if (!fitted_) throw std::runtime_error("DBSCAN must be fitted before accessing labels.");
        return labels_;
    }

private:
    double distance(const MatrixXd& X, int left, int right) const;
    std::vector<int> region_query(const MatrixXd& X, int idx) const;
};

} // namespace cluster
} // namespace ingenuityml
