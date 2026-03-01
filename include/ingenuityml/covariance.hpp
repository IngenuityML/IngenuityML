#pragma once

#include "base.hpp"
#include <vector>
#include <string>

namespace ingenuityml {
namespace covariance {

class EmpiricalCovariance : public Estimator {
private:
    bool assume_centered_;
    bool store_precision_;
    bool fitted_;
    MatrixXd covariance_;
    VectorXd location_;
    MatrixXd precision_;

public:
    explicit EmpiricalCovariance(bool assume_centered = false, bool store_precision = true);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd mahalanobis(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& covariance() const;
    const VectorXd& location() const;
    const MatrixXd& precision() const;
};

class ShrunkCovariance : public Estimator {
private:
    double shrinkage_;
    bool assume_centered_;
    bool store_precision_;
    bool fitted_;
    MatrixXd covariance_;
    VectorXd location_;
    MatrixXd precision_;

public:
    ShrunkCovariance(double shrinkage = 0.1, bool assume_centered = false, bool store_precision = true);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd mahalanobis(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    double shrinkage() const { return shrinkage_; }
    const MatrixXd& covariance() const;
    const VectorXd& location() const;
    const MatrixXd& precision() const;
};

class LedoitWolf : public Estimator {
private:
    bool assume_centered_;
    bool store_precision_;
    int block_size_;
    bool fitted_;
    double shrinkage_;
    MatrixXd covariance_;
    VectorXd location_;
    MatrixXd precision_;

public:
    explicit LedoitWolf(bool assume_centered = false, bool store_precision = true, int block_size = 1000);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd mahalanobis(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    double shrinkage() const { return shrinkage_; }
    const MatrixXd& covariance() const;
    const VectorXd& location() const;
    const MatrixXd& precision() const;
};

class OAS : public Estimator {
private:
    bool assume_centered_;
    bool store_precision_;
    bool fitted_;
    double shrinkage_;
    MatrixXd covariance_;
    VectorXd location_;
    MatrixXd precision_;

public:
    explicit OAS(bool assume_centered = false, bool store_precision = true);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd mahalanobis(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    double shrinkage() const { return shrinkage_; }
    const MatrixXd& covariance() const;
    const VectorXd& location() const;
    const MatrixXd& precision() const;
};

class MinCovDet : public Estimator {
private:
    double support_fraction_;
    bool assume_centered_;
    int max_iter_;
    double tol_;
    int random_state_;
    bool store_precision_;
    bool fitted_;
    MatrixXd covariance_;
    VectorXd location_;
    MatrixXd precision_;
    VectorXi support_;

public:
    MinCovDet(double support_fraction = 0.75, bool assume_centered = false,
              int max_iter = 100, double tol = 1e-3, int random_state = -1,
              bool store_precision = true);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd mahalanobis(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& covariance() const;
    const VectorXd& location() const;
    const MatrixXd& precision() const;
    const VectorXi& support() const;
};

class EllipticEnvelope : public Estimator {
private:
    double contamination_;
    MinCovDet mcd_;
    bool fitted_;
    double threshold_;

public:
    EllipticEnvelope(double contamination = 0.1, double support_fraction = 0.75,
                     int max_iter = 100, double tol = 1e-3, int random_state = -1,
                     bool assume_centered = false, bool store_precision = true);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& covariance() const { return mcd_.covariance(); }
    const VectorXd& location() const { return mcd_.location(); }
    const MatrixXd& precision() const { return mcd_.precision(); }
    double threshold() const { return threshold_; }
};

/**
 * L1-penalized sparse inverse covariance (Friedman graphical lasso, coordinate descent).
 * The diagonal of the precision matrix is not penalized.
 */
class GraphicalLasso : public Estimator {
private:
    double alpha_;
    double tol_;
    double enet_tol_;
    int max_iter_;
    bool assume_centered_;
    std::string mode_;
    std::string covariance_input_;
    double eps_;
    bool fitted_ = false;
    int n_iter_ = 0;
    MatrixXd covariance_;
    MatrixXd precision_;
    VectorXd location_;

public:
    GraphicalLasso(double alpha = 0.01, double tol = 1e-4, double enet_tol = 1e-4, int max_iter = 100,
                   bool assume_centered = false, const std::string& mode = "cd",
                   const std::string& covariance = "", double eps = 2.2204460492503131e-16);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& covariance() const { return covariance_; }
    const MatrixXd& precision() const { return precision_; }
    const VectorXd& location() const { return location_; }
    int n_iter() const { return n_iter_; }
};

/**
 * Graphical lasso with the penalty chosen by unshuffled K-fold cross-validation.
 * An empty alpha list builds the decreasing log-spaced grid and refines it.
 */
class GraphicalLassoCV : public Estimator {
private:
    std::vector<double> alphas_;
    int n_alphas_;
    int n_refinements_;
    int cv_;
    double tol_;
    double enet_tol_;
    int max_iter_;
    bool assume_centered_;
    bool fitted_ = false;
    double alpha_ = 0.0;
    int n_iter_ = 0;
    MatrixXd covariance_;
    MatrixXd precision_;
    VectorXd location_;

public:
    GraphicalLassoCV(std::vector<double> alphas = {}, int n_alphas = 4, int n_refinements = 4, int cv = 5,
                     double tol = 1e-4, double enet_tol = 1e-4, int max_iter = 100, bool assume_centered = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    double alpha() const { return alpha_; }
    const MatrixXd& covariance() const { return covariance_; }
    const MatrixXd& precision() const { return precision_; }
    const VectorXd& location() const { return location_; }
    int n_iter() const { return n_iter_; }
};

} // namespace covariance
} // namespace ingenuityml
