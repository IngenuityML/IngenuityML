#pragma once

#include "base.hpp"
#include <string>
#include <vector>

namespace ingenuityml {
namespace gaussian_process {

class GaussianProcessRegressor : public Estimator, public Regressor {
private:
    double length_scale_;
    double alpha_;
    bool normalize_y_;
    std::string kernel_;
    std::string optimizer_;
    int n_restarts_optimizer_;
    int random_state_;
    double noise_level_;
    double constant_value_;
    bool fitted_;
    MatrixXd X_train_;
    VectorXd y_train_;
    double y_mean_;
    VectorXd alpha_vec_;
    MatrixXd cholesky_;

public:
    GaussianProcessRegressor(double length_scale = 1.0, double alpha = 1e-10, bool normalize_y = true,
                             const std::string& kernel = "rbf",
                             const std::string& optimizer = "fmin_l_bfgs_b",
                             int n_restarts_optimizer = 0,
                             int random_state = -1,
                             double noise_level = 1e-5,
                             double constant_value = 1.0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd predict(const MatrixXd& X) const override;
    VectorXd sample_y(const MatrixXd& X, int random_state = 0) const;
    double log_marginal_likelihood() const;
    double log_marginal_likelihood(double length_scale) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    double length_scale() const { return length_scale_; }

private:
    MatrixXd compute_kernel(const MatrixXd& A, const MatrixXd& B, bool include_noise) const;
    double marginal_likelihood_for(const MatrixXd& X, const VectorXd& y_centered, double length_scale,
                                   VectorXd* alpha_out, MatrixXd* cholesky_out) const;
};

class GaussianProcessClassifier : public Estimator, public Classifier {
private:
    double length_scale_;
    double alpha_;
    std::string kernel_;
    std::string optimizer_;
    int n_restarts_optimizer_;
    int random_state_;
    double noise_level_;
    double constant_value_;
    bool fitted_;
    VectorXi classes_;
    std::vector<GaussianProcessRegressor> regressors_;

public:
    GaussianProcessClassifier(double length_scale = 1.0, double alpha = 1e-10,
                              const std::string& kernel = "rbf",
                              const std::string& optimizer = "fmin_l_bfgs_b",
                              int n_restarts_optimizer = 0,
                              int random_state = -1,
                              double noise_level = 1e-5,
                              double constant_value = 1.0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

} // namespace gaussian_process
} // namespace ingenuityml
