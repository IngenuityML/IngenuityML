#pragma once

#include "base.hpp"
#include <string>
#include <vector>

namespace ingenuityml {
namespace decomposition {

struct SparseEncodeRequest {
    std::string algorithm = "lasso_lars";
    int n_nonzero_coefs = -1;
    double alpha = 1.0;
    int max_iter = 1000;
    bool positive = false;
    const MatrixXd* init = nullptr;
};

// Sparse codes of X against a dictionary. Rows of `dictionary` are atoms.
// Algorithms: lasso_lars, lasso_cd, lars, omp, threshold.
MatrixXd sparse_encode(const MatrixXd& X, const MatrixXd& dictionary, const SparseEncodeRequest& request);

struct DictLearningResult {
    MatrixXd code;
    MatrixXd dictionary;
    std::vector<double> error;
    int n_iter = 0;
};

// Batch dictionary learning. `method` is lasso_lars, lasso_cd, lars, or cd.
DictLearningResult dict_learning(const MatrixXd& X, int n_components, double alpha, int max_iter, double tol,
                                 const std::string& method, int method_max_iter, int random_state,
                                 bool positive_code, bool positive_dict, const MatrixXd* code_init,
                                 const MatrixXd* dict_init);

void update_dict_inplace(MatrixXd& dictionary, const MatrixXd& data, MatrixXd& code, const MatrixXd* gram_stats,
                         const MatrixXd* cross_stats, int random_state, bool positive);

/**
 * Sparse codes of data against a fixed dictionary.
 * The positional `algorithm` is sklearn's transform_algorithm.
 * A negative n_nonzero uses min(max(n_features / 10, 1), n_components).
 */
class SparseCoder : public Estimator, public Transformer {
private:
    MatrixXd dictionary_;
    std::string algorithm_;
    int n_nonzero_;
    double alpha_;
    bool split_sign_;
    bool positive_code_;
    int transform_max_iter_;
    bool fitted_ = true;

public:
    SparseCoder(MatrixXd dictionary, const std::string& algorithm = "omp", int n_nonzero = -1, double alpha = 1.0,
                bool split_sign = false, bool positive_code = false, int transform_max_iter = 1000);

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
