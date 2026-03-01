#ifndef CXML_KMEANS_HPP
#define CXML_KMEANS_HPP

#include "base.hpp"
#include <vector>
#include <string>
#include <limits>

namespace ingenuityml {
namespace cluster {

struct KMeansSolution {
    MatrixXd centers;
    VectorXi labels;
    double inertia = 0.0;
    int n_iter = 0;
};

// n_init < 0 selects sklearn's "auto" (1 for k-means++, 10 for random).
// An empty sample_weight assigns every row weight 1.
// Data are column-centered the way sklearn's Lloyd/Elkan fit is.
KMeansSolution run_kmeans(const MatrixXd& X, int n_clusters, int max_iter, double tol,
                          const std::string& init, int random_state, int n_init = -1,
                          const std::string& algorithm = "lloyd", const VectorXd& sample_weight = VectorXd());

class KMeans : public Estimator, public Transformer {
private:
    int n_clusters_;
    int max_iter_;
    double tol_;
    std::string init_;
    int random_state_;
    int n_init_;
    std::string algorithm_;
    VectorXd sample_weight_;
    bool fitted_ = false;

    MatrixXd centroids_;
    VectorXi labels_cache_;
    double inertia_cache_ = 0.0;
    int n_iter_ = 0;

public:
    KMeans(int n_clusters = 8, int max_iter = 300, double tol = 1e-4, const std::string& init = "k-means++",
           int random_state = -1, int n_init = -1, const std::string& algorithm = "lloyd",
           const VectorXd& sample_weight = VectorXd())
        : n_clusters_(n_clusters), max_iter_(max_iter), tol_(tol), init_(init), random_state_(random_state),
          n_init_(n_init), algorithm_(algorithm), sample_weight_(sample_weight) {}

    // Estimator
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    // Transformer
    MatrixXd transform(const MatrixXd& X) const override; // distances to centroids
    MatrixXd inverse_transform(const MatrixXd& X) const override; // not meaningful, return X
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;

    // API
    VectorXi predict_labels(const MatrixXd& X) const;
    const MatrixXd& cluster_centers() const { 
        if (!fitted_) throw std::runtime_error("KMeans must be fitted before accessing cluster centers.");
        return centroids_; 
    }
    const VectorXi& labels() const { 
        if (!fitted_) throw std::runtime_error("KMeans must be fitted before accessing labels.");
        return labels_cache_; 
    }
    double inertia() const { 
        if (!fitted_) throw std::runtime_error("KMeans must be fitted before accessing inertia.");
        return inertia_cache_; 
    }
    int n_iter() const {
        if (!fitted_) throw std::runtime_error("KMeans must be fitted before accessing n_iter.");
        return n_iter_;
    }
    bool is_fitted() const override { return fitted_; }

    // Params
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;

};

} // namespace cluster
} // namespace ingenuityml

#endif // CXML_KMEANS_HPP


