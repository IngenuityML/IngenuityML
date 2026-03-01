#pragma once

#include "base.hpp"
#include <memory>
#include <string>
#include <vector>

namespace ingenuityml {
namespace meta {

/**
 * Binary classifier that applies a fixed probability threshold.
 * The positive score is the predict_proba column of the positive class.
 */
class FixedThresholdClassifier : public Estimator, public Classifier {
private:
    std::shared_ptr<Estimator> estimator_;
    double threshold_;
    int pos_label_;
    std::string response_method_;
    bool fitted_ = false;
    std::vector<int> classes_;

    int positive_index() const;
    std::string resolved_response() const;
    VectorXd positive_scores(const MatrixXd& X) const;

public:
    FixedThresholdClassifier(std::shared_ptr<Estimator> estimator, double threshold = 0.5, int pos_label = -1,
                             const std::string& response_method = "auto");

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    double threshold() const { return threshold_; }
};

/**
 * Binary classifier that chooses a probability cutoff by stratified cross-validation.
 * The cutoff maximizes balanced accuracy, or accuracy, of predict_proba for the last class.
 */
class TunedThresholdClassifierCV : public Estimator, public Classifier {
private:
    std::shared_ptr<Estimator> estimator_;
    std::string scoring_;
    std::string response_method_;
    int thresholds_;
    int cv_;
    bool fitted_ = false;
    double best_threshold_ = 0.5;
    double best_score_ = 0.0;
    std::vector<int> classes_;

public:
    TunedThresholdClassifierCV(std::shared_ptr<Estimator> estimator, const std::string& scoring = "balanced_accuracy",
                               int thresholds = 100, int cv = 5, const std::string& response_method = "auto");

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    double best_threshold() const { return best_threshold_; }
    double best_score() const { return best_score_; }
};

/**
 * Wrapper whose fit leaves the already fitted estimator unchanged.
 */
class FrozenEstimator : public Estimator, public Predictor {
private:
    std::shared_ptr<Estimator> estimator_;

public:
    explicit FrozenEstimator(std::shared_ptr<Estimator> estimator);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params);
    VectorXd predict(const MatrixXd& X) const override;
    MatrixXd transform(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override;
};

} // namespace meta
} // namespace ingenuityml
