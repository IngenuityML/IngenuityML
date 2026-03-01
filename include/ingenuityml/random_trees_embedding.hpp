#pragma once

#include "base.hpp"
#include "extratree.hpp"
#include <vector>

namespace ingenuityml {
namespace ensemble {

/**
 * RandomTreesEmbedding - Unsupervised random tree embedding
 *
 * Similar to scikit-learn's RandomTreesEmbedding, fits random trees
 * and uses their predictions as a feature embedding.
 */
class RandomTreesEmbedding : public Estimator, public Transformer {
private:
    int n_estimators_;
    int max_depth_;
    int min_samples_split_;
    int min_samples_leaf_;
    int max_features_;
    bool bootstrap_;
    int random_state_;
    double min_weight_fraction_leaf_ = 0.0;
    int max_leaf_nodes_ = -1;
    double min_impurity_decrease_ = 0.0;
    bool warm_start_ = false;
    bool sparse_output_ = true;
    int n_features_;
    bool fitted_ = false;
    std::vector<tree::ExtraTreeRegressor> trees_;
    std::vector<std::vector<int>> categories_;

public:
    RandomTreesEmbedding(int n_estimators = 100, int max_depth = 5,
                         int min_samples_split = 2, int min_samples_leaf = 1,
                         int max_features = 1, bool bootstrap = false,
                         int random_state = -1, double min_weight_fraction_leaf = 0.0,
                         int max_leaf_nodes = -1, double min_impurity_decrease = 0.0,
                         bool warm_start = false, bool sparse_output = true)
        : n_estimators_(n_estimators), max_depth_(max_depth),
          min_samples_split_(min_samples_split), min_samples_leaf_(min_samples_leaf),
          max_features_(max_features), bootstrap_(bootstrap),
          random_state_(random_state), min_weight_fraction_leaf_(min_weight_fraction_leaf),
          max_leaf_nodes_(max_leaf_nodes), min_impurity_decrease_(min_impurity_decrease),
          warm_start_(warm_start), sparse_output_(sparse_output), n_features_(0) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

} // namespace ensemble
} // namespace ingenuityml
