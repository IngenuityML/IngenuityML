#pragma once

#include "base.hpp"
#include <string>

namespace ingenuityml {
namespace decomposition {

/**
 * Sparse codes of data against a fixed dictionary.
 * "omp" is orthogonal matching pursuit. "threshold" keeps correlations above alpha.
 * A negative n_nonzero uses min(max(n_features / 10, 1), n_components).
 */
class SparseCoder : public Estimator, public Transformer {
private:
    MatrixXd dictionary_;
    std::string algorithm_;
    int n_nonzero_;
    double alpha_;
    bool split_sign_;
    bool fitted_ = true;

    MatrixXd encode(const MatrixXd& X) const;

public:
    SparseCoder(MatrixXd dictionary, const std::string& algorithm = "omp", int n_nonzero = -1, double alpha = 1.0,
                bool split_sign = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    const MatrixXd& dictionary() const { return dictionary_; }
};

} // namespace decomposition
} // namespace ingenuityml
