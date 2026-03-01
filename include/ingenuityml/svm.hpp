#pragma once

#include "base.hpp"
#include <Eigen/Dense>
#include <vector>
#include <random>
#include <fstream>
#include <string>

namespace ingenuityml {
namespace svm {

// L2-regularized linear SVM trained with LIBLINEAR dual coordinate descent.
class LinearSVC : public Estimator, public Classifier {
private:
    MatrixXd coef_;
    VectorXd intercept_;
    VectorXi classes_;
    bool fitted_ = false;

    double C_;
    int max_iter_;
    double lr_;
    int random_state_;
    double tol_;
    bool fit_intercept_;
    double intercept_scaling_;
    std::string loss_;
    std::string dual_;
    std::string penalty_;
    std::string multi_class_;
    std::string class_weight_;
    std::vector<int> class_weight_labels_;
    std::vector<double> class_weight_values_;

    MatrixXd scores(const MatrixXd& X) const;

public:
    LinearSVC(double C = 1.0, int max_iter = 1000, double lr = 0.01, int random_state = -1,
              double tol = 1e-4, bool fit_intercept = true, const std::string& loss = "squared_hinge",
              const std::string& dual = "auto", const std::string& penalty = "l2",
              const std::string& multi_class = "ovr", double intercept_scaling = 1.0,
              const std::string& class_weight = "none",
              const std::vector<int>& class_weight_labels = {},
              const std::vector<double>& class_weight_values = {})
        : C_(C), max_iter_(max_iter), lr_(lr), random_state_(random_state), tol_(tol),
          fit_intercept_(fit_intercept), intercept_scaling_(intercept_scaling), loss_(loss), dual_(dual),
          penalty_(penalty), multi_class_(multi_class), class_weight_(class_weight),
          class_weight_labels_(class_weight_labels), class_weight_values_(class_weight_values) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);

    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    VectorXd decision_function(const MatrixXd& X) const override;

    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const MatrixXd& coef() const { return coef_; }
    const VectorXd& intercept() const { return intercept_; }
    VectorXi classes() const { return classes_; }

    void save(const std::string& filepath) const;
    void load(const std::string& filepath);
};

/**
 * Support Vector Regression (SVR)
 * Uses epsilon-insensitive loss function
 */
class SVR : public Estimator, public Regressor {
private:
    VectorXd w_;
    double b_ = 0.0;
    bool fitted_ = false;
    MatrixXd X_train_;
    VectorXd alpha_;
    
    // params
    double C_;          // regularization strength
    double epsilon_;    // epsilon-tube width
    std::string kernel_;
    double gamma_;
    double degree_;
    double coef0_;
    int max_iter_;
    double lr_;         // learning rate
    int random_state_;
    double tol_;

    double kernel_between(const VectorXd& left, const VectorXd& right) const;
    bool shrinking_ = true;
    double cache_size_ = 200.0;

public:
    SVR(double C = 1.0, double epsilon = 0.1, int max_iter = 1000,
        double lr = 0.01, int random_state = -1,
        const std::string& kernel = "linear", double gamma = 0.0,
        double degree = 3.0, double coef0 = 0.0, double tol = 1e-3,
        bool shrinking = true, double cache_size = 200.0);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd predict(const MatrixXd& X) const override;
    
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    VectorXd coef() const { return w_; }
    double intercept() const { return b_; }
};

/**
 * Support Vector Classifier (SVC)
 * Kernelized classifier using one-vs-rest strategy.
 */
class SVC : public Estimator, public Classifier {
private:
    bool fitted_ = false;
    MatrixXd X_train_;
    VectorXi classes_;
    MatrixXd pair_coef_;
    VectorXd pair_rho_;

    std::string kernel_;
    double C_;
    double gamma_;
    double degree_;
    double coef0_;
    int max_iter_;
    double lr_;
    int random_state_;
    double tol_;
    bool probability_;
    std::vector<double> prob_a_;
    std::vector<double> prob_b_;
    bool shrinking_ = true;
    double cache_size_ = 200.0;
    std::string class_weight_ = "none";
    std::vector<int> class_weight_labels_;
    std::vector<double> class_weight_values_;
    std::string decision_function_shape_ = "ovr";
    bool break_ties_ = false;
    VectorXd class_weight_fitted_;

    double kernel_between(const VectorXd& left, const VectorXd& right) const;
    VectorXd pair_scores(const MatrixXd& X, int pair) const;
    MatrixXd ovo_scores(const MatrixXd& X) const;

public:
    SVC(const std::string& kernel = "rbf", double C = 1.0, int max_iter = 1000,
        double lr = 0.01, int random_state = -1,
        double gamma = 0.0, double degree = 3.0, double coef0 = 0.0, double tol = 1e-3,
        bool probability = false, bool shrinking = true, double cache_size = 200.0,
        const std::string& class_weight = "none",
        const std::vector<int>& class_weight_labels = {},
        const std::vector<double>& class_weight_values = {},
        const std::string& decision_function_shape = "ovr", bool break_ties = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    MatrixXd decision_matrix(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

/**
 * Linear Support Vector Regression (LinearSVR)
 * Linear kernel only, optimized for speed
 */
class LinearSVR : public Estimator, public Regressor {
private:
    VectorXd w_;
    double b_ = 0.0;
    bool fitted_ = false;
    
    // params
    double C_;          // regularization strength
    double epsilon_;    // epsilon-tube width
    int max_iter_;
    double lr_;         // learning rate
    int random_state_;
    double tol_;
    bool fit_intercept_;
    double intercept_scaling_;
    std::string loss_;
    std::string dual_;

public:
    LinearSVR(double C = 1.0, double epsilon = 0.1, int max_iter = 1000,
              double lr = 0.01, int random_state = -1, double tol = 1e-4,
              bool fit_intercept = true, const std::string& loss = "epsilon_insensitive",
              const std::string& dual = "auto", double intercept_scaling = 1.0);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd predict(const MatrixXd& X) const override;
    
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    VectorXd coef() const { return w_; }
    double intercept() const { return b_; }
};

/**
 * Nu-Support Vector Classifier (NuSVC)
 * Alternative parameterization using nu parameter
 */
class NuSVC : public Estimator, public Classifier {
private:
    bool fitted_ = false;
    MatrixXd X_train_;
    VectorXi classes_;
    MatrixXd pair_coef_;
    VectorXd pair_rho_;

    double nu_;
    int max_iter_;
    double lr_;
    int random_state_;
    std::string kernel_;
    double gamma_;
    double degree_;
    double coef0_;
    double tol_;
    bool probability_ = false;
    std::vector<double> prob_a_;
    std::vector<double> prob_b_;
    bool shrinking_ = true;
    double cache_size_ = 200.0;
    std::string class_weight_ = "none";
    std::vector<int> class_weight_labels_;
    std::vector<double> class_weight_values_;
    std::string decision_function_shape_ = "ovr";
    bool break_ties_ = false;
    VectorXd class_weight_fitted_;

    double kernel_between(const VectorXd& left, const VectorXd& right) const;
    VectorXd pair_scores(const MatrixXd& X, int pair) const;
    MatrixXd ovo_scores(const MatrixXd& X) const;

public:
    NuSVC(double nu = 0.5, int max_iter = 1000, double lr = 0.01, int random_state = -1,
          const std::string& kernel = "rbf", double gamma = 0.0, double degree = 3.0,
          double coef0 = 0.0, double tol = 1e-3, bool probability = false,
          bool shrinking = true, double cache_size = 200.0,
          const std::string& class_weight = "none",
          const std::vector<int>& class_weight_labels = {},
          const std::vector<double>& class_weight_values = {},
          const std::string& decision_function_shape = "ovr", bool break_ties = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    MatrixXd decision_matrix(const MatrixXd& X) const;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXi classes() const { return classes_; }
};

/**
 * Nu-Support Vector Regression (NuSVR)
 * Alternative parameterization using nu parameter
 */
class NuSVR : public Estimator, public Regressor {
private:
    VectorXd w_;
    VectorXd alpha_;
    MatrixXd X_train_;
    double b_ = 0.0;
    bool fitted_ = false;

    double nu_;
    double C_;
    int max_iter_;
    double lr_;
    int random_state_;
    std::string kernel_;
    double gamma_;
    double degree_;
    double coef0_;
    double tol_;

    double kernel_between(const VectorXd& left, const VectorXd& right) const;
    bool shrinking_ = true;
    double cache_size_ = 200.0;

public:
    NuSVR(double nu = 0.5, double C = 1.0, int max_iter = 1000,
          double lr = 0.01, int random_state = -1,
          const std::string& kernel = "linear", double gamma = 0.0, double degree = 3.0,
          double coef0 = 0.0, double tol = 1e-3, bool shrinking = true, double cache_size = 200.0);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    VectorXd predict(const MatrixXd& X) const override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXd coef() const { return w_; }
    double intercept() const { return b_; }
};

/**
 * One-Class Support Vector Machine (OneClassSVM)
 * Outlier detection using SVM with no labels
 */
class OneClassSVM : public Estimator {
private:
    VectorXd coefficients_;
    double rho_ = 0.0;
    bool fitted_ = false;
    MatrixXd support_vectors_;

    double nu_;
    double gamma_;
    int max_iter_;
    double lr_;
    int random_state_;
    double tol_;
    double degree_ = 3.0;
    double coef0_ = 0.0;
    bool shrinking_ = true;
    double cache_size_ = 200.0;
    
    // Support for different kernels
    enum class Kernel { LINEAR, RBF, POLY, SIGMOID };
    Kernel kernel_;
    
    // Kernel functions
    double linear_kernel(const VectorXd& x1, const VectorXd& x2) const;
    double rbf_kernel(const VectorXd& x1, const VectorXd& x2) const;
    double kernel_function(const VectorXd& x1, const VectorXd& x2) const;

public:
    OneClassSVM(double nu = 0.5, double gamma = 0.0, const std::string& kernel = "rbf",
                int max_iter = 1000, double lr = 0.01, int random_state = -1, double tol = 1e-3,
                double degree = 3.0, double coef0 = 0.0, bool shrinking = true, double cache_size = 200.0);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y = VectorXd()) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    
    // Anomaly detection methods
    VectorXi predict(const MatrixXd& X) const;  // +1 for inliers, -1 for outliers
    VectorXd decision_function(const MatrixXd& X) const;  // distance to separating hyperplane
    VectorXd score_samples(const MatrixXd& X) const;      // raw anomaly scores
    
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    double get_threshold() const { return rho_; }
};

} // namespace svm
} // namespace ingenuityml

