#pragma once

#include "base.hpp"
#include <string>

namespace ingenuityml {
namespace linear_model {

/**
 * Linear one-class SVM trained by stochastic gradient descent.
 * The update is the scikit-learn hinge SGD step with an L2 penalty and nu as the penalty weight.
 */
class SGDOneClassSVM : public Estimator {
private:
    double nu_;
    bool fit_intercept_;
    int max_iter_;
    double tol_;
    bool use_tol_;
    bool shuffle_;
    int random_state_;
    std::string learning_rate_;
    double eta0_;
    double power_t_;
    bool fitted_ = false;
    VectorXd coef_;
    double offset_ = 0.0;
    int n_iter_ = 0;

public:
    SGDOneClassSVM(double nu = 0.5, bool fit_intercept = true, int max_iter = 1000, double tol = 1e-3,
                   bool use_tol = true, bool shuffle = true, int random_state = -1,
                   std::string learning_rate = "optimal", double eta0 = 0.01, double power_t = 0.5);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd decision_function(const MatrixXd& X) const;
    VectorXd predict(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    const VectorXd& coef() const { return coef_; }
    double offset() const { return offset_; }
    int n_iter() const { return n_iter_; }
};

} // namespace linear_model
} // namespace ingenuityml
