#pragma once

#include "base.hpp"
#include "pca.hpp"
#include <map>
#include <string>

namespace ingenuityml {
namespace manifold {

class MDS : public Estimator, public Transformer {
private:
    int n_components_;
    bool metric_mds_;
    int n_init_;
    std::string init_;
    int max_iter_;
    double eps_;
    int random_state_;
    std::string dissimilarity_;
    std::string metric_;
    std::map<std::string, double> metric_params_;
    bool normalized_stress_;
    bool has_init_;
    MatrixXd init_embedding_;
    bool fitted_ = false;
    MatrixXd embedding_;
    double stress_ = 0.0;
    int n_iter_ = 0;

public:
    MDS(int n_components = 2, bool metric_mds = true, int n_init = 1, const std::string& init = "random",
        int max_iter = 300, double eps = 1e-6, int random_state = -1, const std::string& dissimilarity = "euclidean",
        const std::string& metric = "euclidean", const std::map<std::string, double>& metric_params = {},
        bool normalized_stress = false, bool has_init = false, const MatrixXd& init_embedding = MatrixXd());

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    MatrixXd embedding() const { return embedding_; }
    double stress() const { return stress_; }
    int n_iter() const { return n_iter_; }
};

class Isomap : public Estimator, public Transformer {
private:
    int n_components_;
    int n_neighbors_;
    double radius_;
    std::string metric_;
    double p_;
    std::map<std::string, double> metric_params_;
    std::string path_method_;
    std::string eigen_solver_;
    double tol_;
    int max_iter_;
    std::string neighbors_algorithm_;
    bool fitted_ = false;
    MatrixXd embedding_;
    MatrixXd dist_matrix_;
    decomposition::KernelPCA kernel_pca_;

public:
    Isomap(int n_components = 2, int n_neighbors = 5, double radius = -1.0, const std::string& metric = "minkowski",
           double p = 2.0, const std::map<std::string, double>& metric_params = {},
           const std::string& path_method = "auto", const std::string& eigen_solver = "auto", double tol = 0.0,
           int max_iter = -1, const std::string& neighbors_algorithm = "auto");

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    MatrixXd embedding() const { return embedding_; }
};

class LocallyLinearEmbedding : public Estimator, public Transformer {
private:
    int n_components_;
    int n_neighbors_;
    std::string method_;
    double reg_;
    std::string eigen_solver_;
    double tol_;
    int max_iter_;
    double hessian_tol_;
    double modified_tol_;
    std::string neighbors_algorithm_;
    int random_state_;
    bool fitted_ = false;
    MatrixXd embedding_;

public:
    LocallyLinearEmbedding(int n_components = 2, int n_neighbors = 5, const std::string& method = "standard",
                           double reg = 1e-3, const std::string& eigen_solver = "auto", double tol = 1e-6,
                           int max_iter = 100, double hessian_tol = 1e-4, double modified_tol = 1e-12,
                           const std::string& neighbors_algorithm = "auto", int random_state = -1);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    MatrixXd embedding() const { return embedding_; }
};

class SpectralEmbedding : public Estimator, public Transformer {
private:
    int n_components_;
    int n_neighbors_;
    std::string affinity_;
    double gamma_;
    int random_state_;
    std::string eigen_solver_;
    double eigen_tol_;
    bool fitted_ = false;
    MatrixXd embedding_;

public:
    SpectralEmbedding(int n_components = 2, int n_neighbors = 5, const std::string& affinity = "nearest_neighbors",
                      double gamma = -1.0, int random_state = -1, const std::string& eigen_solver = "arpack",
                      double eigen_tol = -1.0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    MatrixXd embedding() const { return embedding_; }
};

class ClassicalMDS : public Estimator, public Transformer {
private:
    int n_components_;
    std::string metric_;
    std::map<std::string, double> metric_params_;
    bool fitted_ = false;
    MatrixXd embedding_;
    VectorXd eigenvalues_;

public:
    explicit ClassicalMDS(int n_components = 2, const std::string& metric = "euclidean",
                          const std::map<std::string, double>& metric_params = {})
        : n_components_(n_components), metric_(metric), metric_params_(metric_params) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    MatrixXd embedding() const { return embedding_; }
    VectorXd eigenvalues() const { return eigenvalues_; }
};

} // namespace manifold
} // namespace ingenuityml
