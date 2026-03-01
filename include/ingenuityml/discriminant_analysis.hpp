#pragma once

#include "base.hpp"
#include <functional>
#include <string>
#include <vector>

namespace ingenuityml {
namespace discriminant_analysis {

using CovarianceCallback = std::function<MatrixXd(const MatrixXd&)>;

class QuadraticDiscriminantAnalysis : public Estimator, public Classifier {
public:
    QuadraticDiscriminantAnalysis(const std::string& solver = "svd", int shrinkage_mode = 0, double shrinkage = 0.0,
                                  const VectorXd& priors = VectorXd(), bool has_priors = false, double reg_param = 0.0,
                                  bool store_covariance = false, double tol = 1e-4);

    void set_covariance_estimator(CovarianceCallback callback);
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    MatrixXd decision_scores(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
    const MatrixXd& means() const;
    const VectorXd& priors() const;
    std::vector<MatrixXd> covariance() const;

private:
    std::string solver_;
    int shrinkage_mode_;
    double shrinkage_;
    VectorXd priors_init_;
    bool has_priors_;
    double reg_param_;
    bool store_covariance_;
    double tol_;
    CovarianceCallback covariance_estimator_;
    bool fitted_;
    VectorXi classes_;
    MatrixXd means_;
    VectorXd priors_;
    std::vector<VectorXd> scalings_;
    std::vector<MatrixXd> rotations_;
    std::vector<MatrixXd> covariances_;
    MatrixXd log_posterior(const MatrixXd& X) const;
};

class LinearDiscriminantAnalysis : public Estimator, public Classifier {
public:
    LinearDiscriminantAnalysis(const std::string& solver = "svd", int shrinkage_mode = 0, double shrinkage = 0.0,
                               const VectorXd& priors = VectorXd(), bool has_priors = false, int n_components = -1,
                               bool store_covariance = false, double tol = 1e-4);

    void set_covariance_estimator(CovarianceCallback callback);
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    MatrixXd decision_scores(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
    const MatrixXd& means() const;
    const VectorXd& priors() const;
    const MatrixXd& covariance() const;
    const VectorXd& explained_variance_ratio() const;
    const MatrixXd& scalings() const;
    const VectorXd& xbar() const;

private:
    std::string solver_;
    int shrinkage_mode_;
    double shrinkage_;
    VectorXd priors_init_;
    bool has_priors_;
    int n_components_;
    bool store_covariance_;
    double tol_;
    CovarianceCallback covariance_estimator_;
    bool fitted_;
    bool has_covariance_;
    bool has_xbar_;
    int max_components_;
    VectorXi classes_;
    MatrixXd means_;
    VectorXd priors_;
    MatrixXd covariance_;
    MatrixXd scalings_;
    VectorXd xbar_;
    MatrixXd coef_;
    VectorXd intercept_;
    VectorXd explained_variance_ratio_;
};

} // namespace discriminant_analysis
} // namespace ingenuityml
