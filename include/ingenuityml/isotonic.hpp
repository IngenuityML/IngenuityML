#pragma once

#include "base.hpp"
#include <limits>
#include <string>

namespace ingenuityml {
namespace isotonic {

/**
 * IsotonicRegression - Isotonic regression
 * 
 * Similar to scikit-learn's IsotonicRegression, fits a non-decreasing
 * function to the data.
 */
class IsotonicRegression : public Estimator, public Regressor {
private:
    bool increasing_;
    bool fitted_;
    bool has_y_min_;
    bool has_y_max_;
    double lower_bound_;
    double upper_bound_;
    std::string out_of_bounds_;
    VectorXd X_min_;
    VectorXd X_max_;
    VectorXd y_min_;
    VectorXd y_max_;
    std::vector<std::pair<double, double>> thresholds_;

public:
    IsotonicRegression(bool increasing = true, double y_min = std::numeric_limits<double>::quiet_NaN(),
                       double y_max = std::numeric_limits<double>::quiet_NaN(),
                       const std::string& out_of_bounds = "nan");
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd fit_transform(const MatrixXd& X, const VectorXd& y);
    VectorXd fit_transform(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd predict(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    /**
     * Transform input
     */
    VectorXd transform(const VectorXd& X) const;
};

} // namespace isotonic
} // namespace ingenuityml

