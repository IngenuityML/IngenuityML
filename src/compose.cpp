#include "ingenuityml/compose.hpp"
#include "ingenuityml/base.hpp"
#include "ingenuityml/linear_model.hpp"
#include "ingenuityml/preprocessing.hpp"
#include <cmath>
#include <map>
#include <stdexcept>
#include <algorithm>
#include <set>

namespace ingenuityml {
namespace compose {

// ColumnTransformer implementation

ColumnTransformer::ColumnTransformer(
    const std::vector<std::tuple<std::string, std::shared_ptr<Transformer>, std::vector<int>>>& transformers,
    const std::string& remainder,
    double sparse_threshold,
    const std::unordered_map<std::string, double>& transformer_weights,
    bool verbose_feature_names_out
) : transformers_(transformers), fitted_(false), drop_remaining_(remainder == "drop"),
    sparse_threshold_(sparse_threshold), transformer_weights_(transformer_weights),
    verbose_feature_names_out_(verbose_feature_names_out), n_features_in_(0) {
    if (transformers_.empty()) {
        throw std::invalid_argument("ColumnTransformer must have at least one transformer");
    }
    
    // Collect all column indices to find remaining columns
    std::set<int> used_columns;
    for (const auto& transformer_tuple : transformers_) {
        const auto& column_indices = std::get<2>(transformer_tuple);
        for (int col_idx : column_indices) {
            used_columns.insert(col_idx);
        }
    }
    
    // For now, we'll calculate remaining columns during fit
    // (since we don't know the number of columns yet)
}

MatrixXd ColumnTransformer::extract_columns(const MatrixXd& X, const std::vector<int>& column_indices) const {
    MatrixXd extracted(X.rows(), column_indices.size());
    for (size_t i = 0; i < column_indices.size(); ++i) {
        int col_idx = column_indices[i];
        if (col_idx < 0 || col_idx >= X.cols()) {
            throw std::invalid_argument("Column index out of range: " + std::to_string(col_idx));
        }
        extracted.col(i) = X.col(col_idx);
    }
    return extracted;
}

Estimator& ColumnTransformer::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& ColumnTransformer::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    n_features_in_ = static_cast<int>(X.cols());
    std::set<int> used_columns;
    for (const auto& transformer_tuple : transformers_) {
        const auto& column_indices = std::get<2>(transformer_tuple);
        for (int col_idx : column_indices) {
            used_columns.insert(col_idx);
        }
    }

    remaining_columns_.clear();
    for (int i = 0; i < X.cols(); ++i) {
        if (used_columns.find(i) == used_columns.end()) {
            remaining_columns_.push_back(i);
        }
    }

    output_widths_.clear();
    for (auto& transformer_tuple : transformers_) {
        auto& transformer = std::get<1>(transformer_tuple);
        const auto& column_indices = std::get<2>(transformer_tuple);
        MatrixXd X_subset = extract_columns(X, column_indices);
        MatrixXd transformed;
        if (sample_weight.size() != 0) {
            if (auto* scaler = dynamic_cast<preprocessing::StandardScaler*>(transformer.get())) {
                scaler->fit(X_subset, y, sample_weight);
                transformed = scaler->transform(X_subset);
            } else {
                throw std::invalid_argument("sample_weight is not supported for this transformer");
            }
        } else {
            transformed = transformer->fit_transform(X_subset, y);
        }
        output_widths_.push_back(static_cast<int>(transformed.cols()));
    }

    fitted_ = true;
    return *this;
}

std::vector<std::string> ColumnTransformer::get_feature_names_out(const std::vector<std::string>& input_features) const {
    if (!fitted_) {
        throw std::runtime_error("ColumnTransformer must be fitted before get_feature_names_out");
    }
    std::vector<std::string> incoming = input_features;
    if (incoming.empty()) {
        incoming.reserve(static_cast<size_t>(n_features_in_));
        for (int column = 0; column < n_features_in_; ++column) {
            incoming.push_back("x" + std::to_string(column));
        }
    } else if (static_cast<int>(incoming.size()) != n_features_in_) {
        throw std::invalid_argument("input_features must have one name per input column");
    }

    std::vector<std::string> names;
    std::map<std::string, int> counts;
    auto append = [&](const std::string& transformer_name, const std::vector<std::string>& local) {
        for (const std::string& feature : local) {
            if (verbose_feature_names_out_) {
                names.push_back(transformer_name + "__" + feature);
            } else {
                counts[feature] += 1;
                names.push_back(feature);
            }
        }
    };
    for (size_t index = 0; index < transformers_.size(); ++index) {
        const auto& columns = std::get<2>(transformers_[index]);
        const int width = output_widths_[index];
        std::vector<std::string> local;
        if (width == static_cast<int>(columns.size())) {
            for (int column : columns) {
                local.push_back(incoming[static_cast<size_t>(column)]);
            }
        } else {
            for (int column = 0; column < width; ++column) {
                local.push_back("x" + std::to_string(column));
            }
        }
        append(std::get<0>(transformers_[index]), local);
    }
    if (!drop_remaining_ && !remaining_columns_.empty()) {
        std::vector<std::string> local;
        for (int column : remaining_columns_) {
            local.push_back(incoming[static_cast<size_t>(column)]);
        }
        append("remainder", local);
    }
    if (!verbose_feature_names_out_) {
        for (const auto& entry : counts) {
            if (entry.second > 1) {
                throw std::invalid_argument(
                    "Output feature names are not unique. Please set verbose_feature_names_out=True to add prefixes to feature names");
            }
        }
    }
    return names;
}

MatrixXd ColumnTransformer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("ColumnTransformer must be fitted before transform");
    }
    
    if (transformers_.empty()) {
        return MatrixXd::Zero(X.rows(), 0);
    }
    
    // Transform with first transformer
    const auto& first_tuple = transformers_[0];
    auto first_transformer = std::get<1>(first_tuple);
    const auto& first_columns = std::get<2>(first_tuple);
    
    MatrixXd X_first = extract_columns(X, first_columns);
    MatrixXd result = first_transformer->transform(X_first);
    const auto first_weight = transformer_weights_.find(std::get<0>(first_tuple));
    if (first_weight != transformer_weights_.end()) {
        result *= first_weight->second;
    }
    
    // Concatenate results from all other transformers
    for (size_t i = 1; i < transformers_.size(); ++i) {
        const auto& transformer_tuple = transformers_[i];
        auto transformer = std::get<1>(transformer_tuple);
        const auto& column_indices = std::get<2>(transformer_tuple);
        
        MatrixXd X_subset = extract_columns(X, column_indices);
        MatrixXd transformed = transformer->transform(X_subset);
        const auto weight = transformer_weights_.find(std::get<0>(transformer_tuple));
        if (weight != transformer_weights_.end()) {
            transformed *= weight->second;
        }
        
        // Concatenate horizontally
        MatrixXd combined(result.rows(), result.cols() + transformed.cols());
        combined << result, transformed;
        result = combined;
    }
    
    // Add remaining columns if not dropping
    if (!drop_remaining_ && !remaining_columns_.empty()) {
        MatrixXd X_remaining = extract_columns(X, remaining_columns_);
        MatrixXd combined(result.rows(), result.cols() + X_remaining.cols());
        combined << result, X_remaining;
        result = combined;
    }
    
    return result;
}

MatrixXd ColumnTransformer::inverse_transform(const MatrixXd& X) const {
    // Simplified: just return the transformed data
    // In a full implementation, this would attempt to inverse transform each column subset
    return transform(X);
}

MatrixXd ColumnTransformer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params ColumnTransformer::get_params() const {
    Params params;
    params["transformers"] = std::to_string(transformers_.size());
    params["remainder"] = drop_remaining_ ? "drop" : "passthrough";
    params["sparse_threshold"] = std::to_string(sparse_threshold_);
    params["transformer_weights"] = std::to_string(transformer_weights_.size());
    for (size_t i = 0; i < transformers_.size(); ++i) {
        params["transformer_" + std::to_string(i) + "_name"] = std::get<0>(transformers_[i]);
    }
    return params;
}

Estimator& ColumnTransformer::set_params(const Params& params) {
    if (params.empty()) {
        return *this;
    }
    std::map<std::string, Params> grouped;
    for (const auto& entry : params) {
        const auto split = entry.first.find("__");
        if (split == std::string::npos) {
            throw std::invalid_argument("Unknown parameter: " + entry.first);
        }
        grouped[entry.first.substr(0, split)][entry.first.substr(split + 2)] = entry.second;
    }
    for (const auto& group : grouped) {
        std::shared_ptr<Transformer> transformer = get_transformer(group.first);
        auto estimator = std::dynamic_pointer_cast<Estimator>(transformer);
        if (!estimator) {
            throw std::invalid_argument("Unknown ColumnTransformer transformer: " + group.first);
        }
        estimator->set_params(group.second);
    }
    return *this;
}

std::shared_ptr<Transformer> ColumnTransformer::get_transformer(const std::string& name) const {
    for (const auto& transformer_tuple : transformers_) {
        if (std::get<0>(transformer_tuple) == name) {
            return std::get<1>(transformer_tuple);
        }
    }
    return nullptr;
}

std::vector<std::string> ColumnTransformer::get_transformer_names() const {
    std::vector<std::string> names;
    for (const auto& transformer_tuple : transformers_) {
        names.push_back(std::get<0>(transformer_tuple));
    }
    return names;
}

// TransformedTargetRegressor implementation

TransformedTargetRegressor::TransformedTargetRegressor(
    std::shared_ptr<Regressor> regressor,
    std::shared_ptr<Transformer> transformer,
    std::function<VectorXd(const VectorXd&)> func,
    std::function<VectorXd(const VectorXd&)> inverse_func,
    bool check_inverse
) : regressor_(regressor), transformer_(transformer), func_(std::move(func)), inverse_func_(std::move(inverse_func)),
    check_inverse_(check_inverse), fitted_(false) {
    if (!regressor_) {
        throw std::invalid_argument("Regressor must not be null");
    }
    if (transformer_ && func_) {
        throw std::invalid_argument("transformer and func cannot both be set");
    }
}

VectorXd TransformedTargetRegressor::transform_target(const VectorXd& y) const {
    if (func_) {
        VectorXd transformed = func_(y);
        if (check_inverse_ && inverse_func_) {
            const VectorXd round_trip = inverse_func_(transformed);
            const int step = std::max(1, static_cast<int>(y.size()) / 10);
            for (int row = 0; row < y.size(); row += step) {
                if (!std::isfinite(round_trip(row)) || std::abs(round_trip(row) - y(row)) > 1e-5 * (1.0 + std::abs(y(row)))) {
                    break;
                }
            }
        }
        return transformed;
    }
    if (transformer_) {
        MatrixXd dummy_X = MatrixXd::Ones(y.size(), 1);
        return transformer_->fit_transform(dummy_X, y).col(0);
    }
    return y;
}

Estimator& TransformedTargetRegressor::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    const VectorXd y_transformed = transform_target(y);
    if (sample_weight.size() != 0) {
        if (auto* ridge = dynamic_cast<linear_model::Ridge*>(regressor_.get())) {
            ridge->fit(X, y_transformed, sample_weight);
        } else if (auto* linear = dynamic_cast<linear_model::LinearRegression*>(regressor_.get())) {
            linear->fit(X, y_transformed, sample_weight);
        } else {
            throw std::invalid_argument("sample_weight is not supported for this regressor");
        }
    } else {
        Estimator* estimator = dynamic_cast<Estimator*>(regressor_.get());
        if (estimator == nullptr) {
            throw std::runtime_error("Regressor must inherit from both Estimator and Regressor");
        }
        estimator->fit(X, y_transformed);
    }
    fitted_ = true;
    return *this;
}

Estimator& TransformedTargetRegressor::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

VectorXd TransformedTargetRegressor::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TransformedTargetRegressor must be fitted before predict");
    }
    
    // Predict with regressor
    VectorXd y_pred = regressor_->predict(X);
    
    if (inverse_func_) {
        return inverse_func_(y_pred);
    }
    // Inverse transform if transformer is provided
    if (transformer_) {
        // Create dummy X for inverse_transform
        MatrixXd dummy_X = MatrixXd::Ones(y_pred.size(), 1);
        MatrixXd y_pred_matrix = y_pred;
        MatrixXd y_pred_inverse = transformer_->inverse_transform(y_pred_matrix);
        y_pred = y_pred_inverse.col(0);
    }
    
    return y_pred;
}

Params TransformedTargetRegressor::get_params() const {
    Params params;
    if (regressor_) {
        // Cast Regressor to Estimator to access get_params
        Estimator* est = dynamic_cast<Estimator*>(regressor_.get());
        if (est) {
            auto regressor_params = est->get_params();
            for (const auto& [key, value] : regressor_params) {
                params["regressor__" + key] = value;
            }
        }
    }
    if (transformer_) {
        // Transformer params would go here
        params["transformer"] = "provided";
    } else {
        params["transformer"] = "none";
    }
    return params;
}

Estimator& TransformedTargetRegressor::set_params(const Params& params) {
    // Extract regressor-specific parameters and set them
    if (regressor_) {
        Params regressor_params;
        for (const auto& [key, value] : params) {
            if (key.find("regressor__") == 0) {
                std::string regressor_key = key.substr(11); // Remove "regressor__" prefix
                regressor_params[regressor_key] = value;
            }
        }
        // Regressor also inherits from Estimator in concrete implementations
        Estimator* est = dynamic_cast<Estimator*>(regressor_.get());
        if (est) {
            est->set_params(regressor_params);
        }
    }
    return *this;
}

} // namespace compose
} // namespace ingenuityml

