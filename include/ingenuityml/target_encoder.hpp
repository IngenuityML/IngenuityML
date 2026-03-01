#pragma once

#include "base.hpp"
#include <vector>

namespace ingenuityml {
namespace preprocessing {

/**
 * Category means shrunk toward the global target mean.
 * fit stores encodings on all rows. fit_transform returns the cross-fitted
 * encoding. shuffle=False matches an unshuffled KFold. shuffle=True with a
 * seed matches scikit-learn's NumPy permutation.
 */
class TargetEncoder : public Estimator, public Transformer {
private:
    double smooth_;
    bool auto_smooth_;
    int cv_;
    bool shuffle_;
    int random_state_;
    std::string target_type_;
    std::vector<std::vector<double>> supplied_categories_;
    bool fitted_ = false;
    std::string resolved_target_type_ = "continuous";
    double target_mean_ = 0.0;
    std::vector<double> classes_;
    std::vector<double> class_means_;
    std::vector<std::vector<double>> categories_;
    std::vector<std::vector<double>> encodings_;

    std::vector<double> encode_feature(const VectorXd& column, const VectorXd& y, double y_mean, double y_variance,
                                       const std::vector<double>& categories) const;

public:
    TargetEncoder(double smooth = 1.0, int cv = 5, bool auto_smooth = false, bool shuffle = false,
                  int random_state = -1, const std::vector<std::vector<double>>& categories = {},
                  const std::string& target_type = "auto");

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    double target_mean() const { return target_mean_; }
    const std::vector<std::vector<double>>& categories() const { return categories_; }
    const std::vector<std::vector<double>>& encodings() const { return encodings_; }
};

} // namespace preprocessing
} // namespace ingenuityml
