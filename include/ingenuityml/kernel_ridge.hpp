#pragma once

#include "base.hpp"
#include <map>
#include <string>

namespace ingenuityml {
namespace kernel_ridge {

/**
 * Kernel ridge regression.
 * Solves (K + alpha I) dual = y and predicts with K(X, X_train) dual.
 * A non-positive gamma means 1 / n_features, matching sklearn's gamma=None.
 */
class KernelRidge : public Estimator, public Regressor {
private:
    double alpha_;
    std::string kernel_;
    double gamma_;
    double degree_;
    double coef0_;
    double gamma_used_;
    std::map<std::string, double> kernel_params_;
    MatrixXd X_fit_;
    VectorXd dual_coef_;
    bool fitted_;

public:
    KernelRidge(double alpha = 1.0, const std::string& kernel = "linear",
                double gamma = -1.0, double degree = 3.0, double coef0 = 1.0,
                const std::map<std::string, double>& kernel_params = {});

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd predict(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    VectorXd dual_coef() const { return dual_coef_; }

private:
    double kernel_function(const VectorXd& x1, const VectorXd& x2) const;
    MatrixXd compute_kernel(const MatrixXd& A, const MatrixXd& B) const;
};

/**
 * Centers a kernel matrix the way sklearn.preprocessing.KernelCenterer does.
 * fit stores column means (K_fit_rows_) and the mean of those means (K_fit_all_).
 * transform returns K - K_fit_rows_ - row_means + K_fit_all_.
 */
class KernelCenterer : public Estimator, public Transformer {
private:
    VectorXd K_fit_rows_;
    double K_fit_all_;
    bool fitted_;

public:
    KernelCenterer();

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const VectorXd& K_fit_rows() const { return K_fit_rows_; }
    double K_fit_all() const { return K_fit_all_; }
};

} // namespace kernel_ridge
} // namespace ingenuityml
