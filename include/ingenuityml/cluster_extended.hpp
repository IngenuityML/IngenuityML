#pragma once

#include "base.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include <string>
#include <random>
#include <limits>

namespace ingenuityml {
namespace cluster {

/**
 * SpectralClustering - Spectral clustering
 * 
 * Similar to scikit-learn's SpectralClustering, uses the spectrum of
 * the similarity matrix to perform dimensionality reduction before clustering.
 */
class SpectralClustering : public Estimator {
private:
    int n_clusters_;
    std::string affinity_;
    double gamma_;
    int n_neighbors_;
    int random_state_;
    std::string eigen_solver_;
    int n_components_;
    int n_init_;
    double eigen_tol_;
    std::string assign_labels_;
    double degree_;
    double coef0_;
    double kernel_gamma_;
    bool fitted_;
    VectorXi labels_;
    MatrixXd embedding_;

public:
    // eigen_solver "" is None. n_components < 0 is None. eigen_tol < 0 is "auto".
    // kernel_gamma NaN means kernel_params did not override gamma.
    SpectralClustering(
        int n_clusters = 8,
        const std::string& affinity = "rbf",
        double gamma = 1.0,
        int n_neighbors = 10,
        int random_state = -1,
        const std::string& eigen_solver = "",
        int n_components = -1,
        int n_init = 10,
        double eigen_tol = -1.0,
        const std::string& assign_labels = "kmeans",
        double degree = 3.0,
        double coef0 = 1.0,
        double kernel_gamma = std::numeric_limits<double>::quiet_NaN()
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi fit_predict(const MatrixXd& X);
    VectorXi labels() const { return labels_; }
    MatrixXd embedding() const { return embedding_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

private:
    MatrixXd build_affinity_matrix(const MatrixXd& X) const;
    void perform_clustering(const MatrixXd& X);
};

/**
 * MiniBatchKMeans - Mini-batch K-Means clustering
 * 
 * Similar to scikit-learn's MiniBatchKMeans, uses mini-batches to reduce
 * computation time while still achieving similar results.
 * init "k-means++" is the default. init "random" runs the three seeded
 * trials used by n_init="auto". partial_fit continues one NumPy stream.
 */
class MiniBatchKMeans : public Estimator {
private:
    int n_clusters_;
    int max_iter_;
    double tol_;
    int batch_size_;
    int random_state_;
    std::string init_;
    bool fitted_;
    MatrixXd cluster_centers_;
    VectorXi labels_;
    int max_no_improvement_;
    double reassignment_ratio_;
    bool compute_labels_;
    int init_size_;
    int n_init_;
    VectorXd sample_weight_;
    std::vector<double> counts_;
    int since_reassign_ = 0;
    bool rng_ready_ = false;
    std::array<uint32_t, 624> rng_key_{};
    int rng_position_ = 624;

public:
    // init_size < 0 and n_init < 0 are sklearn's None and "auto".
    MiniBatchKMeans(
        int n_clusters = 8,
        int max_iter = 100,
        double tol = 0.0,
        int batch_size = 1024,
        int random_state = -1,
        int max_no_improvement = 10,
        double reassignment_ratio = 0.01,
        std::string init = "k-means++",
        bool compute_labels = true,
        int init_size = -1,
        int n_init = -1,
        const VectorXd& sample_weight = VectorXd()
    );

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y);
    VectorXi fit_predict(const MatrixXd& X);
    VectorXi predict(const MatrixXd& X) const;
    MatrixXd cluster_centers() const { return cluster_centers_; }
    VectorXi labels() const { return labels_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * MeanShift - Mean shift clustering
 * 
 * Similar to scikit-learn's MeanShift, finds dense areas of data points
 * by shifting points towards the mode of the local density.
 */
class MeanShift : public Estimator {
private:
    double bandwidth_;
    std::vector<VectorXd> seeds_;
    bool bin_seeding_;
    int min_bin_freq_;
    bool cluster_all_;
    int max_iter_;
    bool fitted_;
    VectorXi labels_;
    MatrixXd cluster_centers_;

public:
    MeanShift(
        double bandwidth = -1.0,
        const std::vector<VectorXd>& seeds = std::vector<VectorXd>(),
        bool bin_seeding = false,
        int min_bin_freq = 1,
        bool cluster_all = true,
        int max_iter = 300
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi fit_predict(const MatrixXd& X);
    VectorXi predict(const MatrixXd& X) const;
    MatrixXd cluster_centers() const { return cluster_centers_; }
    VectorXi labels() const { return labels_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

private:
    double estimate_bandwidth(const MatrixXd& X) const;
    std::vector<VectorXd> mean_shift_single_seed(const MatrixXd& X, const VectorXd& seed) const;
    void remove_duplicate_centers();
};

/**
 * OPTICS - Ordering Points To Identify Clustering Structure
 * 
 * Similar to scikit-learn's OPTICS, extends DBSCAN to find clusters
 * of varying densities by ordering points and extracting cluster hierarchy.
 */
class OPTICS : public Estimator {
private:
    double min_samples_;
    double max_eps_;
    std::string metric_;
    double eps_;
    std::string cluster_method_;
    double xi_;
    bool predecessor_correction_;
    double min_cluster_size_;
    double p_;
    VectorXd feature_weights_;
    std::string algorithm_;
    int leaf_size_;
    bool fitted_;
    VectorXi labels_;
    VectorXd reachability_;
    VectorXi ordering_;
    VectorXd core_distances_;
    VectorXi predecessor_;

public:
    OPTICS(
        int min_samples = 5,
        double max_eps = std::numeric_limits<double>::infinity(),
        const std::string& metric = "euclidean",
        double eps = -1.0,
        const std::string& cluster_method = "xi",
        double xi = 0.05,
        bool predecessor_correction = true,
        int min_cluster_size = -1,
        double p = 2.0,
        const VectorXd& feature_weights = VectorXd(),
        const std::string& algorithm = "auto",
        int leaf_size = 30
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi fit_predict(const MatrixXd& X);
    VectorXi predict(const MatrixXd& X) const;
    VectorXi labels() const { return labels_; }
    VectorXd reachability() const { return reachability_; }
    VectorXi ordering() const { return ordering_; }
    VectorXd core_distances() const { return core_distances_; }
    VectorXi predecessor() const { return predecessor_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

private:
    double compute_core_distance(const MatrixXd& X, int point_idx, const std::vector<int>& neighbors) const;
    std::vector<int> get_neighbors(const MatrixXd& X, int point_idx, double radius) const;
    void extract_clusters();
};

/**
 * Birch - Balanced Iterative Reducing and Clustering using Hierarchies
 * 
 * Similar to scikit-learn's Birch, builds a CF-Tree (Clustering Feature Tree)
 * for efficient clustering of large datasets.
 */
struct BirchTreeHandle;

class Birch : public Estimator {
private:
    int n_clusters_;
    double threshold_;
    int branching_factor_;
    bool compute_labels_;
    bool fitted_;
    bool labels_ready_;
    int n_features_;
    VectorXi labels_;
    VectorXi subcluster_labels_;
    MatrixXd subcluster_centers_;
    std::unique_ptr<BirchTreeHandle> tree_;

    void start_tree(int n_features);
    void insert_points(const MatrixXd& X);
    void global_clustering(const MatrixXd* samples);

public:
    Birch(
        int n_clusters = 3,
        double threshold = 0.5,
        int branching_factor = 50,
        bool compute_labels = true
    );
    ~Birch() override;

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y);
    Estimator& partial_fit();
    VectorXi fit_predict(const MatrixXd& X);
    VectorXi predict(const MatrixXd& X) const;
    MatrixXd transform(const MatrixXd& X) const;
    MatrixXd fit_transform(const MatrixXd& X);
    VectorXi labels() const {
        if (!labels_ready_) {
            throw std::runtime_error("Birch labels are unavailable when compute_labels is false");
        }
        return labels_;
    }
    VectorXi subcluster_labels() const { return subcluster_labels_; }
    MatrixXd subcluster_centers() const { return subcluster_centers_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * BisectingKMeans - Hierarchical K-Means clustering
 *
 * Similar to scikit-learn's BisectingKMeans, recursively splits clusters
 * using k-means with k=2 until the desired number of clusters is reached.
 */
class BisectingKMeans : public Estimator {
private:
    int n_clusters_;
    int max_iter_;
    double tol_;
    std::string init_;
    int random_state_;
    int n_init_;
    std::string algorithm_;
    std::string bisecting_strategy_;
    VectorXd sample_weight_;
    bool fitted_ = false;
    MatrixXd cluster_centers_;
    VectorXi labels_;
    double inertia_ = 0.0;

public:
    BisectingKMeans(int n_clusters = 8, int max_iter = 300, double tol = 1e-4,
                    const std::string& init = "k-means++", int random_state = -1, int n_init = 1,
                    const std::string& algorithm = "lloyd", const std::string& bisecting_strategy = "biggest_inertia",
                    const VectorXd& sample_weight = VectorXd())
        : n_clusters_(n_clusters), max_iter_(max_iter), tol_(tol),
          init_(init), random_state_(random_state), n_init_(n_init), algorithm_(algorithm),
          bisecting_strategy_(bisecting_strategy), sample_weight_(sample_weight) {}

    double inertia() const { return inertia_; }

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXi fit_predict(const MatrixXd& X);
    VectorXi predict(const MatrixXd& X) const;
    MatrixXd cluster_centers() const { return cluster_centers_; }
    VectorXi labels() const { return labels_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * AffinityPropagation - Affinity propagation clustering
 *
 * Similar to scikit-learn's AffinityPropagation, identifies exemplars via
 * message passing between points.
 */
class AffinityPropagation : public Estimator {
private:
    double damping_;
    int max_iter_;
    int convergence_iter_;
    double preference_;
    int random_state_;
    std::string affinity_;
    bool fitted_ = false;
    VectorXi labels_;
    MatrixXd cluster_centers_;
    VectorXi exemplar_indices_;

public:
    AffinityPropagation(double damping = 0.5, int max_iter = 200, int convergence_iter = 15,
                        double preference = std::numeric_limits<double>::quiet_NaN(),
                        int random_state = -1, const std::string& affinity = "euclidean")
        : damping_(damping), max_iter_(max_iter), convergence_iter_(convergence_iter),
          preference_(preference), random_state_(random_state), affinity_(affinity) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi fit_predict(const MatrixXd& X);
    VectorXi predict(const MatrixXd& X) const;
    VectorXi labels() const { return labels_; }
    MatrixXd cluster_centers() const { return cluster_centers_; }
    VectorXi exemplar_indices() const { return exemplar_indices_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * FeatureAgglomeration - Agglomerative clustering on features
 *
 * Similar to scikit-learn's FeatureAgglomeration, clusters features and
 * reduces dimensionality by averaging within clusters.
 */
class FeatureAgglomeration : public Estimator, public Transformer {
private:
    int n_clusters_;
    std::string linkage_;
    std::string affinity_;
    std::string metric_;
    MatrixXd connectivity_;
    std::string compute_full_tree_;
    std::string pooling_func_;
    double distance_threshold_;
    bool compute_distances_;
    bool fitted_ = false;
    int n_features_ = 0;
    int n_clusters_out_ = 0;
    VectorXi feature_labels_;
    VectorXd distances_;

public:
    FeatureAgglomeration(int n_clusters = 2, const std::string& linkage = "single",
                         const std::string& affinity = "euclidean", const std::string& metric = "",
                         const MatrixXd& connectivity = MatrixXd(), const std::string& compute_full_tree = "auto",
                         const std::string& pooling_func = "mean",
                         double distance_threshold = std::numeric_limits<double>::quiet_NaN(),
                         bool compute_distances = false)
        : n_clusters_(n_clusters), linkage_(linkage), affinity_(affinity), metric_(metric),
          connectivity_(connectivity), compute_full_tree_(compute_full_tree), pooling_func_(pooling_func),
          distance_threshold_(distance_threshold), compute_distances_(compute_distances) {}

    const VectorXd& distances() const { return distances_; }

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    VectorXi labels() const { return feature_labels_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * SpectralBiclustering - Spectral biclustering
 *
 * Similar to scikit-learn's SpectralBiclustering, clusters rows and columns
 * of a data matrix simultaneously.
 */
class SpectralBiclustering : public Estimator {
private:
    int n_clusters_;
    int random_state_;
    std::string method_;
    int n_components_;
    int n_best_;
    std::string svd_method_;
    int n_init_;
    bool mini_batch_;
    std::string init_;
    int n_svd_vecs_;
    int n_row_clusters_;
    int n_column_clusters_;
    bool fitted_ = false;
    VectorXi row_labels_;
    VectorXi column_labels_;

public:
    // n_svd_vecs < 0 is None. n_row_clusters < 0 uses n_clusters for both axes.
    SpectralBiclustering(int n_clusters = 3, int random_state = -1, const std::string& method = "bistochastic",
                         int n_components = 6, int n_best = 3, const std::string& svd_method = "randomized",
                         int n_init = 10, bool mini_batch = false, const std::string& init = "k-means++",
                         int n_svd_vecs = -1, int n_row_clusters = -1, int n_column_clusters = -1)
        : n_clusters_(n_clusters), random_state_(random_state), method_(method), n_components_(n_components),
          n_best_(n_best), svd_method_(svd_method), n_init_(n_init), mini_batch_(mini_batch), init_(init),
          n_svd_vecs_(n_svd_vecs), n_row_clusters_(n_row_clusters), n_column_clusters_(n_column_clusters) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi row_labels() const { return row_labels_; }
    VectorXi column_labels() const { return column_labels_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * SpectralCoclustering - Spectral co-clustering
 *
 * Similar to scikit-learn's SpectralCoclustering, finds row/column clusters
 * based on spectral embeddings.
 */
class SpectralCoclustering : public Estimator {
private:
    int n_clusters_;
    int random_state_;
    std::string svd_method_;
    int n_svd_vecs_;
    bool mini_batch_;
    std::string init_;
    int n_init_;
    bool fitted_ = false;
    VectorXi row_labels_;
    VectorXi column_labels_;

public:
    SpectralCoclustering(int n_clusters = 3, int random_state = -1, const std::string& svd_method = "randomized",
                         int n_svd_vecs = -1, bool mini_batch = false, const std::string& init = "k-means++",
                         int n_init = 10)
        : n_clusters_(n_clusters), random_state_(random_state), svd_method_(svd_method), n_svd_vecs_(n_svd_vecs),
          mini_batch_(mini_batch), init_(init), n_init_(n_init) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi row_labels() const { return row_labels_; }
    VectorXi column_labels() const { return column_labels_; }
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

} // namespace cluster
} // namespace ingenuityml
