#pragma once

#include "base.hpp"
#include <vector>

namespace ingenuityml {
namespace feature_extraction {

struct PatchBatch {
    std::vector<double> values;
    std::vector<int> shape;
};

/**
 * Sliding-window image patches.
 * With no patch limit, windows are emitted in row-major order.
 * With a limit, positions are drawn with replacement from NumPy's RandomState.
 */
class PatchExtractor : public Estimator, public Transformer {
private:
    int patch_height_;
    int patch_width_;
    bool limit_patches_;
    bool max_patches_is_proportion_;
    int max_patches_;
    double max_patches_proportion_;
    int random_state_;
    bool fitted_ = false;

public:
    PatchExtractor(int patch_height = -1, int patch_width = -1, bool limit_patches = false,
                   bool max_patches_is_proportion = false, int max_patches = 0,
                   double max_patches_proportion = 0.0, int random_state = -1);

    PatchBatch extract(const double* images, int n_images, int height, int width, int channels) const;
    void mark_fitted() { fitted_ = true; }

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

} // namespace feature_extraction
} // namespace ingenuityml
