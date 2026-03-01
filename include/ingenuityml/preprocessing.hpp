#pragma once

#include "base.hpp"
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <unordered_map>
#include <limits>
#include <map>
#include <functional>
#include <optional>

namespace ingenuityml {
namespace preprocessing {

/**
 * StandardScaler - Standardize features by removing the mean and scaling to unit variance
 */
class StandardScaler : public Estimator, public Transformer {
private:
    VectorXd mean_;
    VectorXd scale_;
    VectorXd center_;
    VectorXd var_;
    double n_samples_seen_;
    bool fitted_;
    bool with_mean_;
    bool with_std_;

public:
    StandardScaler(bool with_mean = true, bool with_std = true);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight = {});
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override;
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);
    
    VectorXd mean() const { return mean_; }
    VectorXd scale() const { return scale_; }
};

/**
 * MinMaxScaler - Transform features by scaling each feature to a given range
 */
class MinMaxScaler : public Estimator, public Transformer {
private:
    VectorXd data_min_;
    VectorXd data_max_;
    VectorXd scale_;
    VectorXd min_;
    bool fitted_;
    double feature_range_min_;
    double feature_range_max_;
    bool clip_;

public:
    MinMaxScaler(double feature_range_min = 0.0, double feature_range_max = 1.0, bool clip = false);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y);
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override;
    
    VectorXd data_min() const { return data_min_; }
    VectorXd data_max() const { return data_max_; }
    VectorXd scale() const { return scale_; }
    VectorXd min() const { return min_; }
};

/**
 * LabelEncoder - Encode target labels with value between 0 and n_classes-1
 */
class LabelEncoder : public Estimator, public Transformer {
private:
    std::map<double, int> label_to_index_;
    std::map<int, double> index_to_label_;
    bool fitted_;
    int n_classes_;

public:
    LabelEncoder();
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXi transform(const VectorXd& y) const;
    VectorXd inverse_transform(const VectorXi& y) const;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override;
    
    int n_classes() const { return n_classes_; }
};

} // namespace preprocessing
} // namespace ingenuityml

namespace ingenuityml {
namespace preprocessing {

/**
 * RobustScaler - Scale features using statistics that are robust to outliers.
 * Uses median and IQR (interquartile range).
 */
class RobustScaler : public Estimator, public Transformer {
private:
    VectorXd center_;   // medians
    VectorXd scale_;    // IQR
    bool with_centering_;
    bool with_scaling_;
    bool unit_variance_;
    double quantile_min_;
    double quantile_max_;
    bool fitted_ = false;

public:
    RobustScaler(bool with_centering = true, bool with_scaling = true, double quantile_min = 25.0,
                 double quantile_max = 75.0, bool unit_variance = false)
        : with_centering_(with_centering), with_scaling_(with_scaling), unit_variance_(unit_variance),
          quantile_min_(quantile_min), quantile_max_(quantile_max) {}

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

private:
    static double median(VectorXd v);
    static double quantile(VectorXd v, double q);
};

} // namespace preprocessing
} // namespace ingenuityml

namespace ingenuityml {
namespace preprocessing {

/**
 * OneHotEncoder - Encode categorical features as a one-hot numeric array.
 * Numeric categories follow sklearn 1.9.1, including infrequent grouping.
 * An empty `categories` means 'auto'. An empty `drop` means None.
 * `min_frequency` NaN means None. `max_categories` < 0 means None.
 * Whole-number min_frequency values >= 1 are counts; values in (0, 1) are fractions.
 * `drop_values` is the array-like form of `drop` (one category per feature).
 */
class OneHotEncoder : public Estimator, public Transformer {
public:
    using FeatureNameCombiner = std::function<std::string(const std::string&, const std::string&)>;

    OneHotEncoder(const std::vector<std::vector<double>>& categories = {},
                  const std::string& drop = "",
                  bool sparse_output = true,
                  const std::string& handle_unknown = "error",
                  double min_frequency = std::numeric_limits<double>::quiet_NaN(),
                  int max_categories = -1,
                  const std::string& feature_name_combiner = "concat",
                  const std::vector<double>& drop_values = {});

    void set_feature_name_combiner(FeatureNameCombiner combiner);
    void set_feature_names_in(const std::vector<std::string>& names);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const std::vector<std::vector<double>>& categories() const { return categories_; }
    bool infrequent_enabled() const { return infrequent_enabled_; }
    std::vector<std::optional<std::vector<double>>> infrequent_categories() const;
    bool has_drop_idx() const { return has_drop_idx_; }
    const std::vector<int>& drop_idx() const { return drop_idx_; }
    std::vector<std::string> get_feature_names_out(const std::vector<std::string>& input_features = {}) const;
    int n_features_out() const { return output_dim_; }

private:
    void validate_parameters() const;
    std::string combine_feature_name(const std::string& feature, const std::string& category) const;

    std::vector<std::vector<double>> categories_param_;
    bool categories_auto_ = true;
    std::string drop_;
    std::vector<double> drop_values_;
    bool sparse_output_ = true;
    std::string handle_unknown_ = "error";
    double min_frequency_ = std::numeric_limits<double>::quiet_NaN();
    int max_categories_ = -1;
    std::string feature_name_combiner_ = "concat";
    FeatureNameCombiner feature_name_combiner_fn_;
    std::vector<std::string> feature_names_in_;

    std::vector<std::vector<double>> categories_;
    std::vector<int> col_offsets_;
    std::vector<int> n_features_outs_;
    int output_dim_ = 0;
    int n_features_in_ = 0;
    bool fitted_ = false;
    bool infrequent_enabled_ = false;
    std::vector<std::optional<std::vector<int>>> infrequent_indices_;
    std::vector<std::optional<std::vector<int>>> infrequent_mapping_;
    bool has_drop_idx_ = false;
    std::vector<int> drop_idx_;
    std::vector<int> drop_idx_after_grouping_;
};

/**
 * OrdinalEncoder - Encode categorical features as an integer array.
 * Empty `categories` means 'auto'. `unknown_value` nullopt means None.
 * `encoded_missing_value` defaults to NaN. `min_frequency` NaN means None.
 * `max_categories` < 0 means None.
 */
class OrdinalEncoder : public Estimator, public Transformer {
private:
    std::vector<std::vector<double>> categories_param_;
    bool categories_auto_ = true;
    std::string handle_unknown_ = "error";
    std::optional<double> unknown_value_;
    double encoded_missing_value_ = std::numeric_limits<double>::quiet_NaN();
    double min_frequency_ = std::numeric_limits<double>::quiet_NaN();
    int max_categories_ = -1;

    std::vector<std::vector<double>> categories_;
    std::vector<int> missing_indices_;
    bool infrequent_enabled_ = false;
    std::vector<std::optional<std::vector<int>>> infrequent_indices_;
    std::vector<std::optional<std::vector<int>>> infrequent_mapping_;
    bool fitted_ = false;

    void validate_parameters() const;

public:
    OrdinalEncoder(const std::vector<std::vector<double>>& categories = {},
                   const std::string& handle_unknown = "error",
                   std::optional<double> unknown_value = std::nullopt,
                   double encoded_missing_value = std::numeric_limits<double>::quiet_NaN(),
                   double min_frequency = std::numeric_limits<double>::quiet_NaN(),
                   int max_categories = -1);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }

    const std::vector<std::vector<double>>& categories() const { return categories_; }
    bool infrequent_enabled() const { return infrequent_enabled_; }
    std::vector<std::optional<std::vector<double>>> infrequent_categories() const;
    double encoded_missing_value() const { return encoded_missing_value_; }
    std::optional<double> unknown_value() const { return unknown_value_; }
};

/**
 * Normalizer - Normalize samples individually to unit norm
 */
class Normalizer : public Estimator, public Transformer {
private:
    std::string norm_;
    bool fitted_;

public:
    Normalizer(const std::string& norm = "l2");
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

/**
 * PolynomialFeatures - Generate polynomial and interaction features
 */
class PolynomialFeatures : public Estimator, public Transformer {
private:
    int degree_;
    bool interaction_only_;
    bool include_bias_;
    std::string order_;
    bool fitted_;
    int n_features_;
    int n_output_features_;

public:
    PolynomialFeatures(int degree = 2, bool interaction_only = false, bool include_bias = true,
                       const std::string& order = "C");
    const std::string& order() const { return order_; }
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    int n_input_features() const { return n_features_; }
    int n_output_features() const { return n_output_features_; }
};

/**
 * SimpleImputer - Imputation transformer for completing missing values
 */
class SimpleImputer : public Estimator, public Transformer {
private:
    std::string strategy_;
    double fill_value_;
    double missing_value_;
    bool add_indicator_;
    bool keep_empty_features_;
    bool fitted_;
    VectorXd statistics_;
    std::vector<int> indicator_features_;

    bool is_missing(double value) const;

public:
    SimpleImputer(const std::string& strategy = "mean", double fill_value = 0.0,
                  double missing_values = std::numeric_limits<double>::quiet_NaN(),
                  bool add_indicator = false, bool keep_empty_features = false);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    
    VectorXd statistics() const { return statistics_; }
};

} // namespace preprocessing
} // namespace ingenuityml
