#ifndef CXML_PCA_HPP
#define CXML_PCA_HPP

#include "base.hpp"
#include <map>
#include <string>
#include <vector>

namespace ingenuityml {
namespace decomposition {

class PCA : public Estimator, public Transformer {
private:
    int n_components_;
    bool whiten_;
    std::string svd_solver_;
    double tol_;
    int iterated_power_;
    int n_oversamples_;
    std::string power_iteration_normalizer_;
    int random_state_;
    bool fitted_ = false;

    VectorXd mean_;
    MatrixXd components_;
    VectorXd explained_variance_;
    VectorXd explained_variance_ratio_;
    VectorXd singular_values_;
    double noise_variance_ = 0.0;
    int n_samples_seen_ = 0;

    MatrixXd covariance() const;
    MatrixXd precision() const;

public:
    PCA(int n_components = -1, bool whiten = false, const std::string& svd_solver = "auto", double tol = 0.0,
        int iterated_power = -1, int n_oversamples = 10, const std::string& power_iteration_normalizer = "auto",
        int random_state = -1)
        : n_components_(n_components), whiten_(whiten), svd_solver_(svd_solver), tol_(tol),
          iterated_power_(iterated_power), n_oversamples_(n_oversamples),
          power_iteration_normalizer_(power_iteration_normalizer), random_state_(random_state) {}

    // Estimator
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    // Transformer
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;

    // API
    const MatrixXd& components() const { 
        if (!fitted_) throw std::runtime_error("PCA must be fitted before accessing components.");
        return components_; 
    }
    const VectorXd& explained_variance() const { 
        if (!fitted_) throw std::runtime_error("PCA must be fitted before accessing explained variance.");
        return explained_variance_; 
    }
    VectorXd explained_variance_ratio() const {
        if (!fitted_) throw std::runtime_error("PCA must be fitted before accessing explained variance ratio.");
        return explained_variance_ratio_;
    }
    const VectorXd& singular_values() const {
        if (!fitted_) throw std::runtime_error("PCA must be fitted before accessing singular values.");
        return singular_values_;
    }
    double noise_variance() const {
        if (!fitted_) throw std::runtime_error("PCA must be fitted before accessing noise variance.");
        return noise_variance_;
    }
    VectorXd score_samples(const MatrixXd& X) const;
    const VectorXd& mean() const { 
        if (!fitted_) throw std::runtime_error("PCA must be fitted before accessing mean.");
        return mean_; 
    }
    bool is_fitted() const override { return fitted_; }

    // Params
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
};

/**
 * KernelPCA - Kernel Principal Component Analysis
 * 
 * Non-linear dimensionality reduction using kernel trick.
 */
class KernelPCA : public Estimator, public Transformer {
private:
    int n_components_;
    std::string kernel_;
    double gamma_;
    double degree_;
    double coef0_;
    std::map<std::string, double> kernel_params_;
    double alpha_;
    bool fit_inverse_transform_;
    std::string eigen_solver_;
    double tol_;
    int max_iter_;
    int iterated_power_;
    bool remove_zero_eig_;
    int random_state_;
    MatrixXd alphas_;
    MatrixXd X_fit_;
    MatrixXd X_transformed_fit_;
    MatrixXd dual_coef_;
    VectorXd lambdas_;
    VectorXd K_fit_rows_;
    double K_fit_all_;
    double gamma_used_;
    double degree_used_;
    double coef0_used_;
    bool fitted_;

    double kernel_function(const VectorXd& x1, const VectorXd& x2) const;
    MatrixXd compute_kernel_matrix(const MatrixXd& X1, const MatrixXd* X2) const;
    MatrixXd center_training(MatrixXd kernel);
    MatrixXd center_transform(const MatrixXd& kernel) const;
    void solve_eigen(const MatrixXd& kernel);
    void fit_inverse(const MatrixXd& transformed, const MatrixXd& X);

public:
    KernelPCA(int n_components = -1, const std::string& kernel = "rbf",
              double gamma = 1.0, double degree = 3, double coef0 = 1,
              const std::map<std::string, double>& kernel_params = {}, double alpha = 1.0,
              bool fit_inverse_transform = false, const std::string& eigen_solver = "auto", double tol = 0.0,
              int max_iter = -1, int iterated_power = -1, bool remove_zero_eig = false, int random_state = -1);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    const VectorXd& eigenvalues() const { return lambdas_; }
};

/**
 * FastICA - Fast Independent Component Analysis
 * 
 * Separates multivariate signal into additive independent components.
 */
class FastICA : public Estimator, public Transformer {
private:
    int n_components_;
    std::string algorithm_;
    std::string fun_;
    int max_iter_;
    double tol_;
    int random_state_;
    std::string whiten_;
    double alpha_;
    bool has_w_init_;
    MatrixXd w_init_;
    std::string whiten_solver_;
    MatrixXd components_;
    MatrixXd mixing_;
    VectorXd mean_;
    MatrixXd whitening_;
    bool fitted_;

public:
    FastICA(int n_components = -1, const std::string& algorithm = "parallel",
            const std::string& fun = "logcosh", int max_iter = 200,
            double tol = 1e-4, int random_state = -1, const std::string& whiten = "unit-variance",
            double alpha = 1.0, bool has_w_init = false, const MatrixXd& w_init = MatrixXd(),
            const std::string& whiten_solver = "svd");
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    MatrixXd components() const { return components_; }
    MatrixXd mixing() const { return mixing_; }

private:
    void whiten(const MatrixXd& X);
    MatrixXd g_function(const MatrixXd& X) const;
    MatrixXd g_prime_function(const MatrixXd& X) const;
};

/**
 * TSNE - t-Distributed Stochastic Neighbor Embedding
 * 
 * Non-linear dimensionality reduction technique for visualization.
 */
class TSNE : public Estimator, public Transformer {
private:
    int n_components_;
    double perplexity_;
    double early_exaggeration_;
    double learning_rate_;
    int max_iter_;
    int random_state_;
    std::string method_;
    double angle_;
    std::string metric_;
    std::map<std::string, double> metric_params_;
    std::string init_;
    double min_grad_norm_;
    int n_iter_without_progress_;
    bool has_init_embedding_;
    MatrixXd init_embedding_;
    MatrixXd embedding_;
    bool fitted_;

    double pair_distance(const MatrixXd& X, int left, int right) const;

public:
    TSNE(int n_components = 2, double perplexity = 30.0, double early_exaggeration = 12.0,
         double learning_rate = 200.0, int max_iter = 1000, int random_state = -1,
         const std::string& method = "barnes_hut", double angle = 0.5,
         const std::string& metric = "euclidean", const std::map<std::string, double>& metric_params = {},
         const std::string& init = "pca", double min_grad_norm = 1e-7, int n_iter_without_progress = 300,
         bool has_init_embedding = false, const MatrixXd& init_embedding = MatrixXd());
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    MatrixXd embedding() const { return embedding_; }

private:
    std::vector<double> joint_probabilities(const MatrixXd& X) const;
    void gradient_descent(std::vector<double>& joint, int n_samples);
    void barnes_hut_descent(const MatrixXd& X);
};

/**
 * FactorAnalysis - Factor Analysis
 * 
 * A simple linear generative model with Gaussian latent variables.
 */
class FactorAnalysis : public Estimator, public Transformer {
private:
    int n_components_;
    double tol_;
    int max_iter_;
    int random_state_;
    bool has_noise_init_;
    VectorXd noise_variance_init_;
    std::string svd_method_;
    int iterated_power_;
    std::string rotation_;
    MatrixXd components_;
    VectorXd noise_variance_;
    VectorXd mean_;
    double loglike_;
    bool fitted_;

public:
    FactorAnalysis(int n_components = -1, double tol = 1e-2, int max_iter = 1000, int random_state = -1,
                   bool has_noise_init = false, const VectorXd& noise_variance_init = VectorXd(),
                   const std::string& svd_method = "randomized", int iterated_power = 3,
                   const std::string& rotation = "");
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    MatrixXd components() const { return components_; }
    VectorXd noise_variance() const { return noise_variance_; }
    double loglike() const { return loglike_; }

private:
    void fit_em_algorithm(const MatrixXd& X);
};

} // namespace decomposition
} // namespace ingenuityml

#endif // CXML_PCA_HPP


