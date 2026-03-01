#pragma once

#include "base.hpp"
#include <Eigen/Dense>
#include <limits>
#include <vector>
#include <string>

namespace ingenuityml {
namespace cluster {

// Agglomerative Clustering (single-linkage, euclidean)
class AgglomerativeClustering : public Estimator {
private:
    int n_clusters_;
    std::string linkage_;
    std::string affinity_;
    std::string metric_;
    MatrixXd connectivity_;
    std::string compute_full_tree_;
    double distance_threshold_;
    bool compute_distances_;
    bool fitted_ = false;
    int n_clusters_found_ = 0;
    VectorXi labels_;
    VectorXd distances_;

public:
    // metric "" keeps the positional affinity. connectivity with 0 rows is None.
    // distance_threshold NaN is None. n_clusters <= 0 is None and requires distance_threshold.
    AgglomerativeClustering(int n_clusters = 2, const std::string& linkage = "ward",
                            const std::string& affinity = "euclidean", const std::string& metric = "",
                            const MatrixXd& connectivity = MatrixXd(), const std::string& compute_full_tree = "auto",
                            double distance_threshold = std::numeric_limits<double>::quiet_NaN(),
                            bool compute_distances = false)
        : n_clusters_(n_clusters), linkage_(linkage), affinity_(affinity), metric_(metric),
          connectivity_(connectivity), compute_full_tree_(compute_full_tree),
          distance_threshold_(distance_threshold), compute_distances_(compute_distances) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    VectorXi fit_predict(const MatrixXd& X, const VectorXd& y = VectorXd());
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const VectorXi& labels() const { 
        if (!fitted_) throw std::runtime_error("AgglomerativeClustering must be fitted before accessing labels.");
        return labels_; 
    }
    int n_clusters_found() const { return n_clusters_found_; }
    const VectorXd& distances() const {
        if (!fitted_ || distances_.size() == 0) {
            throw std::runtime_error("distances are available after fit when compute_distances or distance_threshold is set");
        }
        return distances_;
    }
};

} // namespace cluster
} // namespace ingenuityml


