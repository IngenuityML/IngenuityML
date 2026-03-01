#pragma once

#include "base.hpp"
#include <vector>
#include <string>

namespace ingenuityml {
namespace decomposition {

class IncrementalPCA : public Estimator, public Transformer {
private:
    int n_components_;
    bool whiten_;
    int batch_size_;
    bool fitted_;
    int n_samples_seen_;
    VectorXd mean_;
    MatrixXd components_;
    VectorXd explained_variance_;
    MatrixXd buffer_;

public:
    IncrementalPCA(int n_components = -1, bool whiten = false, int batch_size = 0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y = VectorXd());
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    const VectorXd& explained_variance() const;
    VectorXd explained_variance_ratio() const;
    const VectorXd& mean() const;
};

class SparsePCA : public Estimator, public Transformer {
private:
    int n_components_;
    double alpha_;
    int max_iter_;
    double tol_;
    double ridge_alpha_;
    std::string method_;
    int random_state_;
    bool has_U_init_;
    MatrixXd U_init_;
    bool has_V_init_;
    MatrixXd V_init_;
    bool fitted_;
    VectorXd mean_;
    MatrixXd components_;
    int n_iter_ = 0;

public:
    SparsePCA(int n_components = -1, double alpha = 1.0, int max_iter = 1000, double tol = 1e-4,
              double ridge_alpha = 0.01, const std::string& method = "lars", int random_state = -1,
              bool has_U_init = false, const MatrixXd& U_init = MatrixXd(), bool has_V_init = false,
              const MatrixXd& V_init = MatrixXd());

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    int n_iter() const { return n_iter_; }
};

class MiniBatchSparsePCA : public Estimator, public Transformer {
private:
    int n_components_;
    double alpha_;
    int max_iter_;
    int batch_size_;
    double tol_;
    int random_state_;
    double ridge_alpha_;
    std::string method_;
    bool shuffle_;
    int max_no_improvement_;
    bool fitted_;
    VectorXd mean_;
    MatrixXd components_;
    int n_iter_ = 0;

public:
    MiniBatchSparsePCA(int n_components = -1, double alpha = 1.0, int max_iter = 1000,
                       int batch_size = 100, double tol = 1e-4, int random_state = -1,
                       double ridge_alpha = 0.01, const std::string& method = "lars", bool shuffle = true,
                       int max_no_improvement = 10);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    int n_iter() const { return n_iter_; }
};

class NMF : public Estimator, public Transformer {
private:
    int n_components_;
    int max_iter_;
    double tol_;
    double alpha_;
    int random_state_;
    std::string init_;
    std::string solver_;
    std::string beta_loss_;
    double alpha_W_;
    double alpha_H_;
    double l1_ratio_;
    bool shuffle_;
    bool fitted_;
    MatrixXd components_;
    MatrixXd W_;
    int n_iter_ = 0;
    double reconstruction_err_ = 0.0;

public:
    NMF(int n_components = 2, int max_iter = 200, double tol = 1e-4, double alpha = 0.0, int random_state = -1,
        const std::string& init = "", const std::string& solver = "cd", const std::string& beta_loss = "frobenius",
        double alpha_W = 0.0, double alpha_H = -1.0, double l1_ratio = 0.0, bool shuffle = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const MatrixXd& W, const MatrixXd& H);
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    int n_iter() const { return n_iter_; }
    double reconstruction_err() const { return reconstruction_err_; }
};

class MiniBatchNMF : public Estimator, public Transformer {
private:
    int n_components_;
    int max_iter_;
    int batch_size_;
    double tol_;
    double alpha_;
    int random_state_;
    std::string init_;
    std::string beta_loss_;
    double alpha_W_;
    double alpha_H_;
    double l1_ratio_;
    double forget_factor_;
    bool fresh_restarts_;
    int fresh_restarts_max_iter_;
    int max_no_improvement_;
    int transform_max_iter_;
    bool fitted_;
    bool started_;
    MatrixXd components_;
    MatrixXd W_;
    MatrixXd numerator_;
    MatrixXd denominator_;
    int n_iter_ = 0;
    int n_steps_ = 0;
    double reconstruction_err_ = 0.0;
    double rho_ = 1.0;
    bool rho_ready_ = false;

    void initialize_factors(const MatrixXd& X, const MatrixXd* W = nullptr, const MatrixXd* H = nullptr);
    double minibatch_step(const MatrixXd& X, MatrixXd& W_batch, bool update_H);
    Estimator& finish_fit(const MatrixXd& X);

public:
    MiniBatchNMF(int n_components = 2, int max_iter = 200, int batch_size = 100,
                 double tol = 1e-4, double alpha = 0.0, int random_state = -1, const std::string& init = "",
                 const std::string& beta_loss = "frobenius", double alpha_W = 0.0, double alpha_H = -1.0,
                 double l1_ratio = 0.0, double forget_factor = 0.7, bool fresh_restarts = false,
                 int fresh_restarts_max_iter = 30, int max_no_improvement = 10, int transform_max_iter = -1);

    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y = VectorXd());
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const MatrixXd& W, const MatrixXd& H);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const MatrixXd& W, const MatrixXd& H);
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y, const MatrixXd& W, const MatrixXd& H);
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    int n_iter() const { return n_iter_; }
    int n_steps() const { return n_steps_; }
};

class DictionaryLearning : public Estimator, public Transformer {
private:
    int n_components_;
    double alpha_;
    int max_iter_;
    double tol_;
    int random_state_;
    std::string fit_algorithm_;
    std::string transform_algorithm_;
    int transform_n_nonzero_coefs_;
    double transform_alpha_;
    bool positive_code_;
    bool positive_dict_;
    bool split_sign_;
    int transform_max_iter_;
    bool has_code_init_;
    MatrixXd code_init_;
    bool has_dict_init_;
    MatrixXd dict_init_;
    bool fitted_;
    MatrixXd components_;
    MatrixXd codes_;
    int n_iter_ = 0;

    MatrixXd encode(const MatrixXd& X) const;

public:
    DictionaryLearning(int n_components = 2, double alpha = 1.0, int max_iter = 100, double tol = 1e-4,
                       int random_state = -1, const std::string& fit_algorithm = "lars",
                       const std::string& transform_algorithm = "omp", int transform_n_nonzero_coefs = -1,
                       double transform_alpha = -1.0, bool positive_code = false, bool positive_dict = false,
                       bool split_sign = false, int transform_max_iter = 1000, bool has_code_init = false,
                       const MatrixXd& code_init = MatrixXd(), bool has_dict_init = false,
                       const MatrixXd& dict_init = MatrixXd());

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    const MatrixXd& codes() const;
    int n_iter() const { return n_iter_; }
};

class MiniBatchDictionaryLearning : public Estimator, public Transformer {
private:
    int n_components_;
    double alpha_;
    int max_iter_;
    int batch_size_;
    double tol_;
    int random_state_;
    std::string fit_algorithm_;
    std::string transform_algorithm_;
    int transform_n_nonzero_coefs_;
    double transform_alpha_;
    bool positive_code_;
    bool positive_dict_;
    bool split_sign_;
    int transform_max_iter_;
    bool shuffle_;
    int max_no_improvement_;
    bool has_dict_init_;
    MatrixXd dict_init_;
    bool fitted_;
    bool started_;
    MatrixXd components_;
    MatrixXd stats_A_;
    MatrixXd stats_B_;
    int n_iter_ = 0;
    int n_steps_ = 0;
    double ewa_cost_ = 0.0;
    double ewa_cost_min_ = 0.0;
    bool have_ewa_ = false;
    int no_improvement_ = 0;

    MatrixXd encode(const MatrixXd& X) const;
    void ensure_started(const MatrixXd& X);
    double minibatch_step(const MatrixXd& batch);

public:
    MiniBatchDictionaryLearning(int n_components = 2, double alpha = 1.0, int max_iter = 100,
                                int batch_size = 100, double tol = 1e-4, int random_state = -1,
                                const std::string& fit_algorithm = "lars",
                                const std::string& transform_algorithm = "omp",
                                int transform_n_nonzero_coefs = -1, double transform_alpha = -1.0,
                                bool positive_code = false, bool positive_dict = false, bool split_sign = false,
                                int transform_max_iter = 1000, bool shuffle = true, int max_no_improvement = 10,
                                bool has_dict_init = false, const MatrixXd& dict_init = MatrixXd());

    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y = VectorXd());

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    int n_iter() const { return n_iter_; }
    int n_steps() const { return n_steps_; }
};

class LatentDirichletAllocation : public Estimator, public Transformer {
private:
    int n_components_;
    int max_iter_;
    double doc_topic_prior_;
    double topic_word_prior_;
    int random_state_;
    std::string learning_method_;
    double learning_decay_;
    double learning_offset_;
    int batch_size_;
    int evaluate_every_;
    double total_samples_;
    double perp_tol_;
    double mean_change_tol_;
    int max_doc_update_iter_;
    bool fitted_;
    bool started_;
    MatrixXd components_;
    MatrixXd exp_dirichlet_component_;
    MatrixXd doc_topic_;
    int n_batch_iter_ = 1;
    int n_iter_ = 0;
    double bound_ = 0.0;

    void init_latent(int n_features);
    MatrixXd e_step(const MatrixXd& X, bool cal_sstats, bool random_init, MatrixXd* suff_stats) const;
    void em_step(const MatrixXd& X, double total_samples, bool batch_update);
    double perplexity(const MatrixXd& X, const MatrixXd& doc_topic) const;

public:
    LatentDirichletAllocation(int n_components = 10, int max_iter = 10,
                              double doc_topic_prior = 0.1, double topic_word_prior = 0.01,
                              int random_state = -1, const std::string& learning_method = "batch",
                              double learning_decay = 0.7, double learning_offset = 10.0, int batch_size = 128,
                              int evaluate_every = -1, double total_samples = 1e6, double perp_tol = 1e-1,
                              double mean_change_tol = 1e-3, int max_doc_update_iter = 100);

    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y = VectorXd());

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& components() const;
    const MatrixXd& doc_topic() const;
};

} // namespace decomposition
} // namespace ingenuityml
