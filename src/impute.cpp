#include "ingenuityml/impute.hpp"
#include "ingenuityml/linear_model.hpp"
#include <limits>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <sstream>

namespace ingenuityml {
namespace impute {

// KNNImputer implementation

KNNImputer::KNNImputer(int n_neighbors, const std::string& metric, double missing_values, const std::string& weights,
                       bool add_indicator, bool keep_empty_features)
    : n_neighbors_(n_neighbors), metric_(metric), missing_value_(missing_values), weights_(weights),
      add_indicator_(add_indicator), keep_empty_features_(keep_empty_features), fitted_(false) {
    if (weights_ != "uniform" && weights_ != "distance") {
        throw std::invalid_argument("weights must be 'uniform' or 'distance'");
    }
}

bool KNNImputer::is_missing(double value) const {
    if (std::isnan(missing_value_)) {
        return std::isnan(value);
    }
    return value == missing_value_;
}

double KNNImputer::paired_distance(const MatrixXd& left, int left_row, const MatrixXd& right, int right_row) const {
    double sum = 0.0;
    int present = 0;
    const int n_features = static_cast<int>(left.cols());
    for (int feature = 0; feature < n_features; ++feature) {
        const double a = left(left_row, feature);
        const double b = right(right_row, feature);
        if (std::isnan(a) || std::isnan(b)) {
            continue;
        }
        const double diff = a - b;
        if (metric_ == "manhattan") {
            sum += std::abs(diff);
        } else {
            sum += diff * diff;
        }
        ++present;
    }
    if (present == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (metric_ == "manhattan") {
        return sum * static_cast<double>(n_features) / static_cast<double>(present);
    }
    return std::sqrt(static_cast<double>(n_features) / static_cast<double>(present) * sum);
}

Estimator& KNNImputer::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    if (n_neighbors_ <= 0) {
        throw std::invalid_argument("n_neighbors must be positive");
    }
    if (X.rows() == 0 || X.cols() == 0) {
        throw std::invalid_argument("X cannot be empty");
    }
    X_fitted_ = X;
    valid_column_.assign(static_cast<size_t>(X.cols()), 0);
    indicator_features_.clear();
    for (int feature = 0; feature < X.cols(); ++feature) {
        bool any_observed = false;
        bool any_missing = false;
        for (int row = 0; row < X.rows(); ++row) {
            if (is_missing(X_fitted_(row, feature))) {
                X_fitted_(row, feature) = std::numeric_limits<double>::quiet_NaN();
                any_missing = true;
            } else {
                any_observed = true;
            }
        }
        valid_column_[static_cast<size_t>(feature)] = any_observed ? 1 : 0;
        if (any_missing) {
            indicator_features_.push_back(feature);
        }
    }
    fitted_ = true;
    return *this;
}

double KNNImputer::distance(const VectorXd& a, const VectorXd& b) const {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vectors must have the same size");
    }
    
    double dist = 0.0;
    int valid_dims = 0;
    
    for (int i = 0; i < a.size(); ++i) {
        if (!std::isnan(a(i)) && !std::isnan(b(i))) {
            double diff = a(i) - b(i);
            if (metric_ == "euclidean" || metric_ == "minkowski") {
                dist += diff * diff;
            } else if (metric_ == "manhattan") {
                dist += std::abs(diff);
            }
            valid_dims++;
        }
    }
    
    if (valid_dims == 0) {
        return std::numeric_limits<double>::max();
    }
    
    if (metric_ == "euclidean" || metric_ == "minkowski") {
        return std::sqrt(dist);
    } else {
        return dist;
    }
}

std::vector<int> KNNImputer::find_neighbors(const VectorXd& sample, const MatrixXd& X, int k) const {
    std::vector<std::pair<double, int>> distances;
    
    for (int i = 0; i < X.rows(); ++i) {
        double dist = distance(sample, X.row(i));
        distances.push_back({dist, i});
    }
    
    // Sort by distance
    std::sort(distances.begin(), distances.end(),
              [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                  return a.first < b.first;
              });
    
    std::vector<int> neighbors;
    int k_selected = std::min(k, static_cast<int>(distances.size()));
    for (int i = 0; i < k_selected; ++i) {
        neighbors.push_back(distances[i].second);
    }
    
    return neighbors;
}

VectorXd KNNImputer::impute_sample(const VectorXd& sample, const MatrixXd& X, const std::vector<int>& neighbors) const {
    VectorXd imputed = sample;
    
    for (int j = 0; j < sample.size(); ++j) {
        if (std::isnan(sample(j))) {
            // Calculate mean from neighbors
            double sum = 0.0;
            int count = 0;
            
            for (int neighbor_idx : neighbors) {
                double val = X(neighbor_idx, j);
                if (!std::isnan(val)) {
                    sum += val;
                    count++;
                }
            }
            
            if (count > 0) {
                imputed(j) = sum / count;
            } else {
                // If no valid neighbors, use column mean
                double col_sum = 0.0;
                int col_count = 0;
                for (int i = 0; i < X.rows(); ++i) {
                    if (!std::isnan(X(i, j))) {
                        col_sum += X(i, j);
                        col_count++;
                    }
                }
                imputed(j) = col_count > 0 ? col_sum / col_count : 0.0;
            }
        }
    }
    
    return imputed;
}

MatrixXd KNNImputer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("KNNImputer must be fitted before transform");
    }
    if (X.cols() != X_fitted_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted data");
    }

    MatrixXd work = X;
    std::vector<std::vector<char>> missing(static_cast<size_t>(X.rows()), std::vector<char>(static_cast<size_t>(X.cols()), 0));
    bool any_valid_missing = false;
    for (int row = 0; row < X.rows(); ++row) {
        for (int feature = 0; feature < X.cols(); ++feature) {
            if (is_missing(work(row, feature))) {
                work(row, feature) = std::numeric_limits<double>::quiet_NaN();
                missing[static_cast<size_t>(row)][static_cast<size_t>(feature)] = 1;
                if (valid_column_[static_cast<size_t>(feature)]) {
                    any_valid_missing = true;
                }
            }
        }
    }

    if (any_valid_missing) {
        const int n_train = static_cast<int>(X_fitted_.rows());
        for (int row = 0; row < work.rows(); ++row) {
            bool row_missing = false;
            for (int feature = 0; feature < work.cols(); ++feature) {
                if (valid_column_[static_cast<size_t>(feature)] && missing[static_cast<size_t>(row)][static_cast<size_t>(feature)]) {
                    row_missing = true;
                    break;
                }
            }
            if (!row_missing) {
                continue;
            }
            std::vector<double> distances(static_cast<size_t>(n_train));
            for (int train = 0; train < n_train; ++train) {
                distances[static_cast<size_t>(train)] = paired_distance(work, row, X_fitted_, train);
            }
            for (int feature = 0; feature < work.cols(); ++feature) {
                if (!valid_column_[static_cast<size_t>(feature)] || !missing[static_cast<size_t>(row)][static_cast<size_t>(feature)]) {
                    continue;
                }
                std::vector<std::pair<double, int>> donors;
                double observed_sum = 0.0;
                int observed_count = 0;
                for (int train = 0; train < n_train; ++train) {
                    if (std::isnan(X_fitted_(train, feature))) {
                        continue;
                    }
                    observed_sum += X_fitted_(train, feature);
                    ++observed_count;
                    if (std::isfinite(distances[static_cast<size_t>(train)])) {
                        donors.push_back({distances[static_cast<size_t>(train)], train});
                    }
                }
                if (donors.empty()) {
                    work(row, feature) = observed_count > 0 ? observed_sum / static_cast<double>(observed_count) : 0.0;
                    continue;
                }
                std::sort(donors.begin(), donors.end());
                const int neighbor_count = std::min(n_neighbors_, static_cast<int>(donors.size()));
                bool zero_distance = false;
                for (int neighbor = 0; neighbor < neighbor_count; ++neighbor) {
                    if (donors[static_cast<size_t>(neighbor)].first == 0.0) {
                        zero_distance = true;
                        break;
                    }
                }
                double weighted_sum = 0.0;
                double weight_sum = 0.0;
                for (int neighbor = 0; neighbor < neighbor_count; ++neighbor) {
                    const double distance = donors[static_cast<size_t>(neighbor)].first;
                    double weight = 1.0;
                    if (weights_ == "distance") {
                        weight = zero_distance ? (distance == 0.0 ? 1.0 : 0.0) : 1.0 / distance;
                    }
                    weighted_sum += weight * X_fitted_(donors[static_cast<size_t>(neighbor)].second, feature);
                    weight_sum += weight;
                }
                work(row, feature) = weight_sum > 0.0 ? weighted_sum / weight_sum : observed_sum / static_cast<double>(observed_count);
            }
        }
    }

    int kept_columns = keep_empty_features_ ? static_cast<int>(work.cols()) : 0;
    if (!keep_empty_features_) {
        for (char valid : valid_column_) {
            kept_columns += valid ? 1 : 0;
        }
    }
    const int indicator_width = add_indicator_ ? static_cast<int>(indicator_features_.size()) : 0;
    MatrixXd result(work.rows(), kept_columns + indicator_width);
    int column = 0;
    for (int feature = 0; feature < work.cols(); ++feature) {
        if (!keep_empty_features_ && !valid_column_[static_cast<size_t>(feature)]) {
            continue;
        }
        for (int row = 0; row < work.rows(); ++row) {
            double value = work(row, feature);
            if (keep_empty_features_ && !valid_column_[static_cast<size_t>(feature)]) {
                value = 0.0;
            }
            result(row, column) = value;
        }
        ++column;
    }
    if (add_indicator_) {
        for (int index = 0; index < indicator_width; ++index) {
            const int feature = indicator_features_[static_cast<size_t>(index)];
            for (int row = 0; row < work.rows(); ++row) {
                result(row, column) = missing[static_cast<size_t>(row)][static_cast<size_t>(feature)] ? 1.0 : 0.0;
            }
            ++column;
        }
    }
    return result;
}

MatrixXd KNNImputer::inverse_transform(const MatrixXd& X) const {
    // Inverse transform not meaningful for imputation
    return X;
}

MatrixXd KNNImputer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params KNNImputer::get_params() const {
    Params params;
    params["n_neighbors"] = std::to_string(n_neighbors_);
    params["metric"] = metric_;
    params["missing_values"] = std::isnan(missing_value_) ? "nan" : std::to_string(missing_value_);
    params["weights"] = weights_;
    params["add_indicator"] = add_indicator_ ? "true" : "false";
    params["keep_empty_features"] = keep_empty_features_ ? "true" : "false";
    return params;
}

Estimator& KNNImputer::set_params(const Params& params) {
    n_neighbors_ = utils::get_param_int(params, "n_neighbors", 5);
    metric_ = utils::get_param_string(params, "metric", "euclidean");
    return *this;
}

// IterativeImputer implementation

IterativeImputer::IterativeImputer(int max_iter, double tol, int random_state)
    : max_iter_(max_iter), tol_(tol), random_state_(random_state), fitted_(false) {
    if (max_iter <= 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
}

MatrixXd IterativeImputer::initialize_missing(const MatrixXd& X) const {
    MatrixXd X_init = X;
    
    // Initialize missing values with column means
    for (int j = 0; j < X.cols(); ++j) {
        double sum = 0.0;
        int count = 0;
        
        for (int i = 0; i < X.rows(); ++i) {
            if (!std::isnan(X(i, j))) {
                sum += X(i, j);
                count++;
            }
        }
        
        double mean = count > 0 ? sum / count : 0.0;
        
        for (int i = 0; i < X.rows(); ++i) {
            if (std::isnan(X_init(i, j))) {
                X_init(i, j) = mean;
            }
        }
    }
    
    return X_init;
}

bool IterativeImputer::check_convergence(const MatrixXd& X_old, const MatrixXd& X_new) const {
    double max_diff = 0.0;
    
    for (int i = 0; i < X_old.rows(); ++i) {
        for (int j = 0; j < X_old.cols(); ++j) {
            double diff = std::abs(X_old(i, j) - X_new(i, j));
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }
    
    return max_diff < tol_;
}

Estimator& IterativeImputer::fit(const MatrixXd& X, const VectorXd& y) {
    X_fitted_ = X;
    imputation_models_.clear();
    imputation_models_.resize(X.cols());
    
    // Initialize missing values
    MatrixXd X_current = initialize_missing(X);
    
    // Iterative imputation
    for (int iter = 0; iter < max_iter_; ++iter) {
        MatrixXd X_old = X_current;
        
        // For each feature with missing values, fit a model on other features
        for (int j = 0; j < X.cols(); ++j) {
            // Find rows with missing values in column j
            std::vector<int> missing_rows;
            std::vector<int> complete_rows;
            
            for (int i = 0; i < X.rows(); ++i) {
                if (std::isnan(X(i, j))) {
                    missing_rows.push_back(i);
                } else {
                    complete_rows.push_back(i);
                }
            }
            
            if (missing_rows.empty()) {
                continue; // No missing values in this column
            }
            
            // Build feature matrix (all columns except j)
            MatrixXd X_features(complete_rows.size(), X.cols() - 1);
            VectorXd y_target(complete_rows.size());
            
            int feature_col = 0;
            for (int col = 0; col < X.cols(); ++col) {
                if (col == j) continue;
                
                for (size_t row_idx = 0; row_idx < complete_rows.size(); ++row_idx) {
                    X_features(row_idx, feature_col) = X_current(complete_rows[row_idx], col);
                }
                feature_col++;
            }
            
            for (size_t row_idx = 0; row_idx < complete_rows.size(); ++row_idx) {
                y_target(row_idx) = X_current(complete_rows[row_idx], j);
            }
            
            // Fit a simple linear regression model
            auto regressor = std::make_shared<linear_model::LinearRegression>();
            regressor->fit(X_features, y_target);
            imputation_models_[j] = regressor;
            
            // Predict missing values
            if (!missing_rows.empty()) {
                MatrixXd X_missing(missing_rows.size(), X.cols() - 1);
                feature_col = 0;
                for (int col = 0; col < X.cols(); ++col) {
                    if (col == j) continue;
                    
                    for (size_t row_idx = 0; row_idx < missing_rows.size(); ++row_idx) {
                        X_missing(row_idx, feature_col) = X_current(missing_rows[row_idx], col);
                    }
                    feature_col++;
                }
                
                VectorXd predictions = regressor->predict(X_missing);
                for (size_t row_idx = 0; row_idx < missing_rows.size(); ++row_idx) {
                    X_current(missing_rows[row_idx], j) = predictions(row_idx);
                }
            }
        }
        
        // Check convergence
        if (check_convergence(X_old, X_current)) {
            break;
        }
    }
    
    X_fitted_ = X_current;
    fitted_ = true;
    return *this;
}

MatrixXd IterativeImputer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("IterativeImputer must be fitted before transform");
    }
    
    MatrixXd X_imputed = initialize_missing(X);
    
    // Apply imputation models
    for (int iter = 0; iter < max_iter_; ++iter) {
        for (int j = 0; j < X.cols(); ++j) {
            if (imputation_models_[j] == nullptr) {
                continue;
            }
            
            // Find rows with missing values in column j
            std::vector<int> missing_rows;
            for (int i = 0; i < X.rows(); ++i) {
                if (std::isnan(X(i, j))) {
                    missing_rows.push_back(i);
                }
            }
            
            if (missing_rows.empty()) {
                continue;
            }
            
            // Build feature matrix
            MatrixXd X_features(missing_rows.size(), X.cols() - 1);
            int feature_col = 0;
            for (int col = 0; col < X.cols(); ++col) {
                if (col == j) continue;
                
                for (size_t row_idx = 0; row_idx < missing_rows.size(); ++row_idx) {
                    X_features(row_idx, feature_col) = X_imputed(missing_rows[row_idx], col);
                }
                feature_col++;
            }
            
            // Predict
            VectorXd predictions = imputation_models_[j]->predict(X_features);
            for (size_t row_idx = 0; row_idx < missing_rows.size(); ++row_idx) {
                X_imputed(missing_rows[row_idx], j) = predictions(row_idx);
            }
        }
    }
    
    return X_imputed;
}

MatrixXd IterativeImputer::inverse_transform(const MatrixXd& X) const {
    return X;
}

MatrixXd IterativeImputer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params IterativeImputer::get_params() const {
    Params params;
    params["max_iter"] = std::to_string(max_iter_);
    params["tol"] = std::to_string(tol_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& IterativeImputer::set_params(const Params& params) {
    max_iter_ = utils::get_param_int(params, "max_iter", 10);
    tol_ = utils::get_param_double(params, "tol", 1e-3);
    random_state_ = utils::get_param_int(params, "random_state", -1);
    return *this;
}

MissingIndicator::MissingIndicator(const std::string& features, double missing_values, const std::string& sparse,
                                   bool error_on_new)
    : features_(features), missing_value_(missing_values), sparse_(sparse), error_on_new_(error_on_new),
      fitted_(false), features_indices_() {
    if (features_ != "missing-only" && features_ != "all") {
        throw std::invalid_argument("features must be \"missing-only\" or \"all\"");
    }
    if (sparse_ != "auto" && sparse_ != "true" && sparse_ != "false") {
        throw std::invalid_argument("sparse must be 'auto', True, or False");
    }
}

bool MissingIndicator::is_missing(double value) const {
    if (std::isnan(missing_value_)) {
        return std::isnan(value);
    }
    return value == missing_value_;
}

Estimator& MissingIndicator::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    if (features_ != "missing-only" && features_ != "all") {
        throw std::invalid_argument("features must be \"missing-only\" or \"all\"");
    }

    n_features_ = static_cast<int>(X.cols());
    features_indices_.clear();
    if (features_ == "all") {
        for (int j = 0; j < X.cols(); ++j) {
            features_indices_.push_back(j);
        }
    } else {
        for (int j = 0; j < X.cols(); ++j) {
            bool has_missing = false;
            for (int i = 0; i < X.rows(); ++i) {
                if (is_missing(X(i, j))) {
                    has_missing = true;
                    break;
                }
            }
            if (has_missing) {
                features_indices_.push_back(j);
            }
        }
    }

    fitted_ = true;
    return *this;
}

MatrixXd MissingIndicator::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MissingIndicator must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X has a different number of features than the fitted data");
    }
    if (features_ == "missing-only" && error_on_new_) {
        std::vector<int> unexpected;
        for (int column = 0; column < X.cols(); ++column) {
            bool was_seen = std::find(features_indices_.begin(), features_indices_.end(), column) != features_indices_.end();
            if (was_seen) {
                continue;
            }
            for (int row = 0; row < X.rows(); ++row) {
                if (is_missing(X(row, column))) {
                    unexpected.push_back(column);
                    break;
                }
            }
        }
        if (!unexpected.empty()) {
            std::ostringstream message;
            message << "The features [";
            for (size_t index = 0; index < unexpected.size(); ++index) {
                if (index > 0) {
                    message << " ";
                }
                message << unexpected[index];
            }
            message << "] have missing values in transform but have no missing values in fit.";
            throw std::invalid_argument(message.str());
        }
    }
    MatrixXd indicators(X.rows(), static_cast<int>(features_indices_.size()));
    for (int i = 0; i < X.rows(); ++i) {
        for (size_t k = 0; k < features_indices_.size(); ++k) {
            int col = features_indices_[k];
            indicators(i, static_cast<int>(k)) = is_missing(X(i, col)) ? 1.0 : 0.0;
        }
    }
    return indicators;
}

MatrixXd MissingIndicator::inverse_transform(const MatrixXd& X) const {
    return X;
}

MatrixXd MissingIndicator::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params MissingIndicator::get_params() const {
    Params params;
    params["features"] = features_;
    params["missing_values"] = std::isnan(missing_value_) ? "nan" : std::to_string(missing_value_);
    params["sparse"] = sparse_;
    params["error_on_new"] = error_on_new_ ? "true" : "false";
    return params;
}

Estimator& MissingIndicator::set_params(const Params& params) {
    std::string features = utils::get_param_string(params, "features", features_);
    if (features != "missing-only" && features != "all") {
        throw std::invalid_argument("features must be \"missing-only\" or \"all\"");
    }
    features_ = features;
    auto sparse = params.find("sparse");
    if (sparse != params.end()) {
        sparse_ = sparse->second;
    }
    auto error_on_new = params.find("error_on_new");
    if (error_on_new != params.end()) {
        error_on_new_ = error_on_new->second == "true" || error_on_new->second == "1";
    }
    auto missing = params.find("missing_values");
    if (missing != params.end()) {
        missing_value_ = missing->second == "nan" ? std::numeric_limits<double>::quiet_NaN() : std::stod(missing->second);
    }
    return *this;
}

} // namespace impute
} // namespace ingenuityml
