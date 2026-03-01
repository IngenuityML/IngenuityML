#pragma once

#include "base.hpp"

namespace ingenuityml {
namespace random_projection {

class GaussianRandomProjection : public Estimator, public Transformer {
private:
    int n_components_;
    int requested_components_;
    int random_state_;
    double eps_;
    bool compute_inverse_components_;
    bool fitted_;
    int n_features_;
    MatrixXd components_;
    MatrixXd inverse_components_;

public:
    GaussianRandomProjection(int n_components = -1, int random_state = -1, double eps = 0.1,
                             bool compute_inverse_components = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const { return components_; }
    const MatrixXd& inverse_components() const;
    bool compute_inverse_components() const { return compute_inverse_components_; }
};

class SparseRandomProjection : public Estimator, public Transformer {
private:
    int n_components_;
    int requested_components_;
    double density_;
    int random_state_;
    double eps_;
    bool dense_output_;
    bool compute_inverse_components_;
    bool fitted_;
    int n_features_;
    MatrixXd components_;
    MatrixXd inverse_components_;

public:
    SparseRandomProjection(int n_components = -1, double density = -1.0, int random_state = -1,
                           double eps = 0.1, bool dense_output = false,
                           bool compute_inverse_components = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const { return components_; }
    const MatrixXd& inverse_components() const;
    bool dense_output() const { return dense_output_; }
    bool compute_inverse_components() const { return compute_inverse_components_; }
};

} // namespace random_projection
} // namespace ingenuityml
