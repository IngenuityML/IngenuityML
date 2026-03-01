#pragma once

#include "base.hpp"
#include <string>
#include <vector>

namespace ingenuityml {
namespace naive_bayes {

class MultinomialNB : public Estimator, public Classifier {
private:
    double alpha_;
    bool fit_prior_;
    bool force_alpha_;
    bool has_class_prior_;
    VectorXd class_prior_;
    bool fitted_;
    VectorXi classes_;
    VectorXd class_count_;
    MatrixXd feature_count_;
    VectorXd class_log_prior_;
    MatrixXd feature_log_prob_;

public:
    MultinomialNB(double alpha = 1.0, bool fit_prior = true, bool force_alpha = true,
                  const VectorXd& class_prior = VectorXd(), bool has_class_prior = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool has_sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXi& classes, bool has_classes,
                           const VectorXd& sample_weight, bool has_sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }

private:
    double resolved_alpha() const;
    void update_probabilities();
    MatrixXd joint_log_likelihood(const MatrixXd& X) const;
};

class BernoulliNB : public Estimator, public Classifier {
private:
    double alpha_;
    double binarize_threshold_;
    bool binarize_;
    bool fit_prior_;
    bool force_alpha_;
    bool has_class_prior_;
    VectorXd class_prior_;
    bool fitted_;
    VectorXi classes_;
    VectorXd class_count_;
    MatrixXd feature_count_;
    VectorXd class_log_prior_;
    MatrixXd feature_log_prob_;

public:
    BernoulliNB(double alpha = 1.0, double binarize = 0.0, bool fit_prior = true, bool force_alpha = true,
                bool binarize_enabled = true, const VectorXd& class_prior = VectorXd(), bool has_class_prior = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool has_sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXi& classes, bool has_classes,
                           const VectorXd& sample_weight, bool has_sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }

private:
    double resolved_alpha() const;
    MatrixXd prepare(const MatrixXd& X) const;
    void update_probabilities();
    MatrixXd joint_log_likelihood(const MatrixXd& X) const;
};

class ComplementNB : public Estimator, public Classifier {
private:
    double alpha_;
    bool fit_prior_;
    bool force_alpha_;
    bool norm_;
    bool has_class_prior_;
    VectorXd class_prior_;
    bool fitted_;
    VectorXi classes_;
    VectorXd class_count_;
    MatrixXd feature_count_;
    VectorXd class_log_prior_;
    MatrixXd feature_log_prob_;

public:
    ComplementNB(double alpha = 1.0, bool fit_prior = true, bool force_alpha = true, bool norm = false,
                 const VectorXd& class_prior = VectorXd(), bool has_class_prior = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool has_sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXi& classes, bool has_classes,
                           const VectorXd& sample_weight, bool has_sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }

private:
    double resolved_alpha() const;
    void update_probabilities();
    MatrixXd joint_log_likelihood(const MatrixXd& X) const;
};

class CategoricalNB : public Estimator, public Classifier {
private:
    double alpha_;
    bool fit_prior_;
    bool force_alpha_;
    bool has_class_prior_;
    VectorXd class_prior_;
    int min_categories_;
    std::vector<int> min_categories_per_feature_;
    bool fitted_;
    VectorXi classes_;
    VectorXd class_count_;
    std::vector<int> n_categories_;
    std::vector<MatrixXd> category_count_;
    VectorXd class_log_prior_;
    std::vector<MatrixXd> feature_log_prob_;

public:
    CategoricalNB(double alpha = 1.0, bool fit_prior = true, bool force_alpha = true, int min_categories = -1,
                  const std::vector<int>& min_categories_per_feature = {}, const VectorXd& class_prior = VectorXd(),
                  bool has_class_prior = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool has_sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXi& classes, bool has_classes,
                           const VectorXd& sample_weight, bool has_sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
    const std::vector<int>& n_categories() const { return n_categories_; }

private:
    double resolved_alpha() const;
    void update_probabilities();
    MatrixXd joint_log_likelihood(const MatrixXd& X) const;
    void count_categories(const MatrixXd& X, const MatrixXd& indicators);
};

} // namespace naive_bayes
} // namespace ingenuityml
