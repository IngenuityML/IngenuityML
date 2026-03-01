#pragma once

#include "base.hpp"
#include "isotonic.hpp"
#include <functional>
#include <memory>

namespace ingenuityml {
namespace calibration {

/**
 * CalibratedClassifierCV - Probability calibration using cross-validation
 * 
 * Similar to scikit-learn's CalibratedClassifierCV, calibrates classifier
 * probabilities using cross-validation.
 */
class CalibratedClassifierCV : public Estimator, public Classifier {
public:
    using ClassifierFactory = std::function<std::shared_ptr<Classifier>()>;

private:
    struct FoldModel {
        std::shared_ptr<Classifier> estimator;
        std::vector<double> slope;
        std::vector<double> offset;
        std::vector<isotonic::IsotonicRegression> isotonic;
    };

    std::shared_ptr<Classifier> base_estimator_;
    std::string method_;
    int cv_;
    bool ensemble_;
    ClassifierFactory clone_;
    Params fit_params_;
    VectorXd sample_weight_;
    bool fitted_;
    VectorXi classes_;
    std::vector<double> slope_;
    std::vector<double> offset_;
    std::vector<isotonic::IsotonicRegression> isotonic_;
    std::vector<FoldModel> folds_;
    bool binary_scores_ = true;

public:
    /**
     * Constructor
     * @param base_estimator The base classifier to calibrate
     * @param method Calibration method ("sigmoid" or "isotonic")
     * @param cv Number of cross-validation folds
     */
    CalibratedClassifierCV(
        std::shared_ptr<Classifier> base_estimator,
        const std::string& method = "sigmoid",
        int cv = 3,
        bool ensemble = false,
        ClassifierFactory clone = nullptr
    );
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

} // namespace calibration
} // namespace ingenuityml

