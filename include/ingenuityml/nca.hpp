#pragma once

#include "base.hpp"
#include <functional>
#include <string>

namespace ingenuityml {
namespace neighbors {

/**
 * Neighborhood component analysis.
 * Learns a linear map by maximizing the stochastic nearest-neighbor score
 * with limited-memory BFGS and a Moré–Thuente line search.
 * auto starts from LDA, PCA, or the identity, using the same rule as scikit-learn.
 */
class NeighborhoodComponentsAnalysis : public Estimator, public Transformer {
private:
    int n_components_;
    std::string init_;
    int max_iter_;
    double tol_;
    bool warm_start_;
    std::function<void(const MatrixXd&, int)> callback_;
    int verbose_;
    int random_state_;
    bool fitted_ = false;
    MatrixXd components_;
    int n_iter_ = 0;

public:
    NeighborhoodComponentsAnalysis(int n_components = -1, std::string init = "auto", int max_iter = 50,
                                   double tol = 1e-5, bool warm_start = false,
                                   std::function<void(const MatrixXd&, int)> callback = nullptr, int verbose = 0,
                                   int random_state = -1);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    const MatrixXd& components() const { return components_; }
    int n_iter() const { return n_iter_; }
};

} // namespace neighbors
} // namespace ingenuityml
