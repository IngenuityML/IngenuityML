#pragma once

#include "base.hpp"
#include <string>
#include <vector>

namespace ingenuityml {
namespace mixture {

class GaussianMixture : public Estimator {
private:
    int n_components_;
    int max_iter_;
    double tol_;
    int random_state_;
    std::string covariance_type_;
    double reg_covar_;
    int n_init_;
    std::string init_params_;
    bool has_weights_init_;
    VectorXd weights_init_;
    bool has_means_init_;
    MatrixXd means_init_;
    bool has_precisions_init_;
    MatrixXd precisions_init_;
    bool warm_start_;
    bool fitted_;
    int n_features_ = 0;
    int n_iter_ = 0;
    double lower_bound_ = 0.0;
    VectorXd weights_;
    MatrixXd means_;
    std::vector<MatrixXd> covariances_;
    std::vector<MatrixXd> precisions_full_;
    MatrixXd precision_tied_;
    MatrixXd precision_diag_;
    VectorXd precision_spherical_;

    void initialize_parameters(const MatrixXd& X, int random_state);
    void m_step(const MatrixXd& X, const MatrixXd& resp);
    MatrixXd estimate_log_prob(const MatrixXd& X) const;
    void expand_covariances(const MatrixXd& tied, const MatrixXd& diag, const VectorXd& spherical);
    std::vector<VectorXd> mean_vectors() const;

public:
    GaussianMixture(int n_components = 1, int max_iter = 100, double tol = 1e-3, int random_state = -1,
                    const std::string& covariance_type = "full", double reg_covar = 1e-6, int n_init = 1,
                    const std::string& init_params = "kmeans", bool has_weights_init = false,
                    const VectorXd& weights_init = VectorXd(), bool has_means_init = false,
                    const MatrixXd& means_init = MatrixXd(), bool has_precisions_init = false,
                    const MatrixXd& precisions_init = MatrixXd(), bool warm_start = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict(const MatrixXd& X) const;
    MatrixXd predict_proba(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    std::vector<VectorXd> means() const { return mean_vectors(); }
    std::vector<MatrixXd> covariances() const { return covariances_; }
    VectorXd weights() const { return weights_; }
    int n_iter() const { return n_iter_; }
    double lower_bound() const { return lower_bound_; }
};

class BayesianGaussianMixture : public Estimator {
private:
    int n_components_;
    int max_iter_;
    double tol_;
    double weight_concentration_prior_;
    int random_state_;
    std::string covariance_type_;
    double reg_covar_;
    int n_init_;
    std::string init_params_;
    std::string weight_concentration_prior_type_;
    double mean_precision_prior_;
    bool has_mean_prior_;
    VectorXd mean_prior_;
    double degrees_of_freedom_prior_;
    bool has_covariance_prior_;
    MatrixXd covariance_prior_;
    double covariance_prior_scalar_;
    bool warm_start_;
    bool fitted_;
    int n_features_ = 0;
    int n_iter_ = 0;
    double lower_bound_ = 0.0;
    VectorXd weights_;
    MatrixXd means_;
    VectorXd mean_precision_;
    VectorXd degrees_of_freedom_;
    VectorXd weight_a_;
    VectorXd weight_b_;
    VectorXd mean_prior_used_;
    MatrixXd covariance_prior_used_;
    double covariance_prior_scalar_used_ = 1.0;
    std::vector<MatrixXd> covariances_;
    std::vector<MatrixXd> precisions_full_;
    MatrixXd precision_tied_;
    MatrixXd precision_diag_;
    VectorXd precision_spherical_;

    void initialize_parameters(const MatrixXd& X, int random_state);
    void m_step(const MatrixXd& X, const MatrixXd& log_resp);
    MatrixXd estimate_log_prob(const MatrixXd& X) const;
    VectorXd estimate_log_weights() const;
    double compute_lower_bound(const MatrixXd& log_resp) const;
    std::vector<VectorXd> mean_vectors() const;

public:
    BayesianGaussianMixture(int n_components = 1, int max_iter = 100, double tol = 1e-3,
                            double weight_concentration_prior = 1.0, int random_state = -1,
                            const std::string& covariance_type = "full", double reg_covar = 1e-6, int n_init = 1,
                            const std::string& init_params = "kmeans",
                            const std::string& weight_concentration_prior_type = "dirichlet_process",
                            double mean_precision_prior = -1.0, bool has_mean_prior = false,
                            const VectorXd& mean_prior = VectorXd(), double degrees_of_freedom_prior = -1.0,
                            bool has_covariance_prior = false, const MatrixXd& covariance_prior = MatrixXd(),
                            double covariance_prior_scalar = -1.0, bool warm_start = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict(const MatrixXd& X) const;
    MatrixXd predict_proba(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    std::vector<VectorXd> means() const { return mean_vectors(); }
    std::vector<MatrixXd> covariances() const { return covariances_; }
    VectorXd weights() const { return weights_; }
    int n_iter() const { return n_iter_; }
    double lower_bound() const { return lower_bound_; }
};

} // namespace mixture
} // namespace ingenuityml
