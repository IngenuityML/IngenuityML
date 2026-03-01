#pragma once

#include "base.hpp"
#include <vector>
#include <string>
#include <algorithm>
#include <map>
#include <functional>
#include <limits>

namespace ingenuityml {
namespace preprocessing {

/**
 * MaxAbsScaler - Scale features by maximum absolute value
 * 
 * Similar to scikit-learn's MaxAbsScaler, scales features to [-1, 1]
 * by dividing by the maximum absolute value.
 */
class MaxAbsScaler : public Estimator, public Transformer {
private:
    VectorXd max_abs_;
    bool fitted_;
    bool clip_;

public:
    explicit MaxAbsScaler(bool clip = false);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y);
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXd max_abs() const { return max_abs_; }
};

/**
 * Binarizer - Binarize features
 * 
 * Similar to scikit-learn's Binarizer, sets values above threshold to 1, below to 0.
 */
class Binarizer : public Estimator, public Transformer {
private:
    double threshold_;
    bool fitted_;

public:
    Binarizer(double threshold = 0.0);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * LabelBinarizer - Binarize labels for multiclass and binary targets.
 */
class LabelBinarizer : public Estimator, public Transformer {
private:
    int neg_label_;
    int pos_label_;
    bool sparse_output_;
    bool fitted_;
    VectorXd classes_;
    std::map<double, int> class_to_index_;

public:
    LabelBinarizer(int neg_label = 0, int pos_label = 1, bool sparse_output = false);
    bool sparse_output() const { return sparse_output_; }

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXd classes() const { return classes_; }
};

/**
 * MultiLabelBinarizer - Binarize multilabel outputs.
 */
class MultiLabelBinarizer : public Estimator, public Transformer {
private:
    bool fitted_;
    bool sparse_output_;
    bool classes_supplied_;
    VectorXd classes_;
    std::vector<double> supplied_classes_;
    std::map<double, int> class_to_index_;

public:
    MultiLabelBinarizer(const std::vector<double>& classes = {}, bool sparse_output = false);
    bool sparse_output() const { return sparse_output_; }

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXd classes() const { return classes_; }
};

/**
 * KBinsDiscretizer - Discretize continuous features into bins.
 */
class KBinsDiscretizer : public Estimator, public Transformer {
private:
    int n_bins_;
    std::vector<int> n_bins_requested_;
    std::string encode_;
    std::string strategy_;
    std::string quantile_method_;
    int subsample_;
    int random_state_;
    bool fitted_;
    int n_features_;
    int output_dim_;
    std::vector<int> n_bins_per_feature_;
    std::vector<VectorXd> bin_edges_;

public:
    KBinsDiscretizer(int n_bins = 5, const std::string& encode = "onehot",
                     const std::string& strategy = "quantile",
                     const std::string& quantile_method = "averaged_inverted_cdf",
                     int subsample = 200000, int random_state = -1,
                     const std::vector<int>& n_bins_per_feature = {});

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight, bool weighted);
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    int n_bins() const { return n_bins_; }
    int output_dim() const { return output_dim_; }
    const std::vector<VectorXd>& bin_edges() const { return bin_edges_; }
};

/**
 * QuantileTransformer - Transform features using quantiles.
 */
class QuantileTransformer : public Estimator, public Transformer {
private:
    int n_quantiles_;
    int requested_quantiles_;
    std::string output_distribution_;
    int random_state_;
    int subsample_;
    bool ignore_implicit_zeros_;
    bool fitted_;
    int n_features_;
    std::vector<VectorXd> quantiles_;

public:
    QuantileTransformer(int n_quantiles = 1000, const std::string& output_distribution = "uniform",
                        int random_state = -1, int subsample = 10000, bool ignore_implicit_zeros = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * PowerTransformer - Apply power transform (Yeo-Johnson or Box-Cox).
 */
class PowerTransformer : public Estimator, public Transformer {
private:
    std::string method_;
    bool standardize_;
    bool fitted_;
    VectorXd lambdas_;
    VectorXd mean_;
    VectorXd scale_;

public:
    PowerTransformer(const std::string& method = "yeo-johnson", bool standardize = true);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXd lambdas() const { return lambdas_; }
};

/**
 * FunctionTransformer - Apply a callable or a named elementwise function.
 * Positional prefix matches the previous constructor. Later arguments follow
 * sklearn 1.9.1 defaults. Python callables are stored with set_func /
 * set_inverse_func / set_feature_names_out_fn and are invoked with kw_args.
 * feature_names_out "" means None. "one-to-one" copies input names.
 */
class FunctionTransformer : public Estimator, public Transformer {
public:
    using KwArgs = std::map<std::string, double>;
    using TransformFn = std::function<MatrixXd(const MatrixXd&, const KwArgs&)>;
    using FeatureNamesFn = std::function<std::vector<std::string>(const std::vector<std::string>&)>;

    FunctionTransformer(const std::string& func = "identity",
                        const std::string& inverse_func = "identity",
                        bool validate = true,
                        bool accept_sparse = false,
                        bool check_inverse = true,
                        const std::string& feature_names_out = "",
                        const KwArgs& kw_args = {},
                        const KwArgs& inv_kw_args = {});

    void set_func(TransformFn func);
    void set_inverse_func(TransformFn inverse_func);
    void set_feature_names_out_fn(FeatureNamesFn feature_names_out);
    void set_kw_args(const KwArgs& kw_args);
    void set_inv_kw_args(const KwArgs& inv_kw_args);
    void set_feature_names_in(const std::vector<std::string>& names);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    std::vector<std::string> get_feature_names_out(const std::vector<std::string>& input_features = {}) const;
    bool accept_sparse() const { return accept_sparse_; }
    bool check_inverse() const { return check_inverse_; }

private:
    MatrixXd apply_forward(const MatrixXd& X) const;
    MatrixXd apply_inverse(const MatrixXd& X) const;
    void validate_parameters() const;

    std::string func_;
    std::string inverse_func_;
    bool validate_ = true;
    bool accept_sparse_ = false;
    bool check_inverse_ = true;
    std::string feature_names_out_;
    KwArgs kw_args_;
    KwArgs inv_kw_args_;
    TransformFn func_fn_;
    TransformFn inverse_fn_;
    bool use_func_fn_ = false;
    bool use_inverse_fn_ = false;
    FeatureNamesFn feature_names_fn_;
    std::vector<std::string> feature_names_in_;
    int n_features_in_ = 0;
    bool fitted_ = false;
};

/**
 * SplineTransformer - B-spline basis expansion matching sklearn 1.9.1.
 * Positional prefix is (n_knots, degree, include_bias). Later arguments use
 * sklearn defaults. Pass knot positions through the MatrixXd constructor or
 * set_knot_positions to use array-like knots.
 */
class SplineTransformer : public Estimator, public Transformer {
private:
    int n_knots_;
    int degree_;
    bool include_bias_;
    std::string knots_;
    std::string extrapolation_;
    std::string order_;
    std::string handle_missing_;
    bool sparse_output_;
    bool knots_are_array_;
    MatrixXd knot_positions_;
    bool fitted_;
    int n_features_;
    int n_base_knots_;
    int n_splines_;
    int output_dim_;
    std::vector<VectorXd> knot_vectors_;
    std::vector<VectorXd> greville_;

    void validate_parameters() const;
    void configure(int n_knots, int degree, bool include_bias, const std::string& knots,
                   const std::string& extrapolation, const std::string& order,
                   const std::string& handle_missing, bool sparse_output, bool knots_are_array,
                   const MatrixXd& knot_positions);

public:
    SplineTransformer(int n_knots = 5, int degree = 3, bool include_bias = true,
                      const std::string& knots = "uniform",
                      const std::string& extrapolation = "constant",
                      const std::string& order = "C",
                      const std::string& handle_missing = "error",
                      bool sparse_output = false);
    SplineTransformer(int n_knots, int degree, bool include_bias, const MatrixXd& knot_positions,
                      const std::string& extrapolation = "constant",
                      const std::string& order = "C",
                      const std::string& handle_missing = "error",
                      bool sparse_output = false);

    void set_knot_positions(const MatrixXd& knot_positions);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    int output_dim() const { return output_dim_; }
    const std::string& order() const { return order_; }
    bool sparse_output() const { return sparse_output_; }
    const std::vector<VectorXd>& knot_vectors() const { return knot_vectors_; }
};

} // namespace preprocessing
} // namespace ingenuityml
