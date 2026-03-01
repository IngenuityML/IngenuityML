#pragma once

#include "base.hpp"
#include <map>
#include <string>

namespace ingenuityml {
namespace kernel_approximation {

/**
 * Explicit feature map of the additive chi-squared kernel.
 * Each input feature becomes 2 * sample_steps - 1 outputs.
 * A non-positive sample_interval selects the default interval for 1, 2, or 3 steps.
 */
class AdditiveChi2Sampler : public Estimator, public Transformer {
private:
    int sample_steps_;
    double sample_interval_;
    bool fitted_ = false;
    int n_features_ = 0;

public:
    AdditiveChi2Sampler(int sample_steps = 2, double sample_interval = -1.0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * Random Fourier features for the RBF kernel.
 * gamma < 0 means 1 / (n_features * population variance of X).
 * A non-negative random_state draws the projection from NumPy's RandomState.
 * set_fourier installs the projection used by transform, so the cosine map can be
 * compared with scikit-learn given the same weights and offset.
 */
class RBFSampler : public Estimator, public Transformer {
private:
    double gamma_;
    int n_components_;
    int random_state_;
    double gamma_used_ = 1.0;
    MatrixXd random_weights_;
    VectorXd random_offset_;
    bool fitted_ = false;

public:
    RBFSampler(double gamma = 1.0, int n_components = 100, int random_state = 0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    void set_fourier(const MatrixXd& weights, const VectorXd& offset);
    double gamma_used() const { return gamma_used_; }
    MatrixXd random_weights() const { return random_weights_; }
    VectorXd random_offset() const { return random_offset_; }
};

/**
 * Random Fourier features for the skewed chi-squared kernel.
 * Entries of X must be strictly greater than -skewedness.
 */
class SkewedChi2Sampler : public Estimator, public Transformer {
private:
    double skewedness_;
    int n_components_;
    int random_state_;
    MatrixXd random_weights_;
    VectorXd random_offset_;
    bool fitted_ = false;

public:
    SkewedChi2Sampler(double skewedness = 1.0, int n_components = 100, int random_state = 0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    void set_fourier(const MatrixXd& weights, const VectorXd& offset);
};

/**
 * Tensor Sketch approximation of a polynomial kernel.
 * set_hashes installs the count-sketch tables used by transform.
 */
class PolynomialCountSketch : public Estimator, public Transformer {
private:
    double gamma_;
    int degree_;
    double coef0_;
    int n_components_;
    int random_state_;
    MatrixXd index_hash_;
    MatrixXd bit_hash_;
    bool fitted_ = false;
    int n_features_ = 0;

public:
    PolynomialCountSketch(double gamma = 1.0, int degree = 2, double coef0 = 0.0,
                          int n_components = 100, int random_state = 0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    void set_hashes(const MatrixXd& index_hash, const MatrixXd& bit_hash);
};

/**
 * Nyström feature map. random_state < 0 keeps the first n_components rows in order.
 * A non-positive gamma means 1 / n_features. Kernels are rbf, linear, and poly.
 */
class Nystroem : public Estimator, public Transformer {
private:
    std::string kernel_;
    double gamma_;
    double coef0_;
    double degree_;
    int n_components_;
    int random_state_;
    std::map<std::string, double> kernel_params_;
    double gamma_used_ = 1.0;
    MatrixXd components_;
    MatrixXd normalization_;
    bool fitted_ = false;

    double gamma_for(int n_features) const;
    MatrixXd kernel_matrix(const MatrixXd& left, const MatrixXd& right) const;

public:
    Nystroem(const std::string& kernel = "rbf", double gamma = -1.0, double coef0 = 1.0,
             double degree = 3.0, int n_components = 100, int random_state = -1,
             const std::map<std::string, double>& kernel_params = {});

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

} // namespace kernel_approximation
} // namespace ingenuityml
