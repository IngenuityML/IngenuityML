#pragma once

#include "base.hpp"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ingenuityml {
namespace meta {

class OneVsRestClassifier : public Estimator, public Classifier {
private:
    std::function<std::shared_ptr<Classifier>()> estimator_factory_;
    int n_jobs_;
    Params fit_params_;
    VectorXd sample_weight_;
    bool fitted_;
    VectorXi classes_;
    std::vector<std::shared_ptr<Classifier>> estimators_;

public:
    explicit OneVsRestClassifier(std::function<std::shared_ptr<Classifier>()> estimator_factory, int n_jobs = 1,
                                 const Params& fit_params = {});

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const std::vector<int>& classes = {});
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

class OneVsOneClassifier : public Estimator, public Classifier {
private:
    std::function<std::shared_ptr<Classifier>()> estimator_factory_;
    int n_jobs_;
    Params fit_params_;
    VectorXd sample_weight_;
    bool fitted_;
    VectorXi classes_;
    std::vector<std::shared_ptr<Classifier>> estimators_;
    std::vector<std::pair<int, int>> class_pairs_;

public:
    explicit OneVsOneClassifier(std::function<std::shared_ptr<Classifier>()> estimator_factory, int n_jobs = 1,
                                const Params& fit_params = {});

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const std::vector<int>& classes = {});
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

class OutputCodeClassifier : public Estimator, public Classifier {
private:
    std::function<std::shared_ptr<Classifier>()> estimator_factory_;
    int code_size_;
    int random_state_;
    Params fit_params_;
    VectorXd sample_weight_;
    bool fitted_;
    VectorXi classes_;
    MatrixXi code_book_;
    std::vector<std::shared_ptr<Classifier>> estimators_;

public:
    OutputCodeClassifier(std::function<std::shared_ptr<Classifier>()> estimator_factory,
                         int code_size = 0, int random_state = -1, const Params& fit_params = {});

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
    const MatrixXi& code_book() const { return code_book_; }
};

class MultiOutputClassifier : public Estimator {
private:
    std::function<std::shared_ptr<Classifier>()> estimator_factory_;
    Params fit_params_;
    VectorXd sample_weight_;
    bool fitted_;
    int n_outputs_;
    std::vector<std::shared_ptr<Classifier>> estimators_;

public:
    explicit MultiOutputClassifier(std::function<std::shared_ptr<Classifier>()> estimator_factory,
                                   const Params& fit_params = {});

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const MatrixXd& Y);
    Estimator& fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight = VectorXd(),
                           const std::vector<std::vector<int>>& classes = {});
    MatrixXi predict(const MatrixXd& X) const;
    std::vector<MatrixXd> predict_proba(const MatrixXd& X) const;
    std::vector<MatrixXd> predict_log_proba(const MatrixXd& X) const;
    std::vector<VectorXd> decision_function(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    int n_outputs() const { return n_outputs_; }
};

class MultiOutputRegressor : public Estimator {
private:
    std::function<std::shared_ptr<Regressor>()> estimator_factory_;
    Params fit_params_;
    VectorXd sample_weight_;
    bool fitted_;
    int n_outputs_;
    std::vector<std::shared_ptr<Regressor>> estimators_;

public:
    explicit MultiOutputRegressor(std::function<std::shared_ptr<Regressor>()> estimator_factory,
                                  const Params& fit_params = {});

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const MatrixXd& Y);
    Estimator& fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const MatrixXd& Y);
    MatrixXd predict(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    int n_outputs() const { return n_outputs_; }
};

class ClassifierChain : public Estimator {
private:
    std::function<std::shared_ptr<Classifier>()> estimator_factory_;
    int cv_;
    int random_state_;
    bool random_order_;
    std::string chain_method_;
    Params fit_params_;
    VectorXd sample_weight_;
    bool fitted_;
    int n_outputs_;
    std::vector<int> order_;
    std::vector<std::shared_ptr<Classifier>> estimators_;

public:
    explicit ClassifierChain(std::function<std::shared_ptr<Classifier>()> estimator_factory,
                             const std::vector<int>& order = {}, int cv = 0, int random_state = -1,
                             const std::string& chain_method = "predict", const Params& fit_params = {},
                             bool random_order = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const MatrixXd& Y);
    Estimator& fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight);
    MatrixXi predict(const MatrixXd& X) const;
    std::vector<MatrixXd> predict_proba(const MatrixXd& X) const;
    std::vector<MatrixXd> predict_log_proba(const MatrixXd& X) const;
    MatrixXd decision_function(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    const std::vector<int>& order() const { return order_; }
};

class RegressorChain : public Estimator {
private:
    std::function<std::shared_ptr<Regressor>()> estimator_factory_;
    int cv_;
    int random_state_;
    bool random_order_;
    Params fit_params_;
    VectorXd sample_weight_;
    bool fitted_;
    int n_outputs_;
    std::vector<int> order_;
    std::vector<std::shared_ptr<Regressor>> estimators_;

public:
    explicit RegressorChain(std::function<std::shared_ptr<Regressor>()> estimator_factory,
                            const std::vector<int>& order = {}, int cv = 0, int random_state = -1,
                            const Params& fit_params = {}, bool random_order = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const MatrixXd& Y);
    Estimator& fit(const MatrixXd& X, const MatrixXd& Y, const VectorXd& sample_weight);
    MatrixXd predict(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    const std::vector<int>& order() const { return order_; }
};

} // namespace meta
} // namespace ingenuityml
