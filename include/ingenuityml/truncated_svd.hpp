#pragma once

#include "base.hpp"
#include <Eigen/Dense>
#include <string>

namespace ingenuityml {
namespace decomposition {

class TruncatedSVD : public Estimator, public Transformer {
private:
    int n_components_;
    std::string algorithm_;
    int random_state_;
    int n_iter_;
    int n_oversamples_;
    std::string power_iteration_normalizer_;
    double tol_;
    bool fitted_ = false;
    MatrixXd components_;
    VectorXd singular_values_;
    VectorXd explained_variance_;
    VectorXd explained_variance_ratio_;

public:
    TruncatedSVD(
        int n_components,
        const std::string& algorithm = "randomized",
        int random_state = -1,
        int n_iter = 5,
        int n_oversamples = 10,
        const std::string& power_iteration_normalizer = "auto",
        double tol = 0.0
    );

    Estimator& fit(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    const VectorXd& singular_values() const;
    const VectorXd& explained_variance() const;
    const VectorXd& explained_variance_ratio() const;

private:
    MatrixXd project(const MatrixXd& X);
};

} // namespace decomposition
} // namespace ingenuityml
