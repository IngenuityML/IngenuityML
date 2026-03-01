#include "ingenuityml/pipeline.hpp"
#include "ingenuityml/base.hpp"
#include "ingenuityml/density_estimation.hpp"
#include "ingenuityml/preprocessing.hpp"
#include "ingenuityml/tree.hpp"
#include "ingenuityml/neural_network.hpp"
#include <cmath>
#include <map>
#include <stdexcept>
#include <algorithm>

namespace ingenuityml {
namespace pipeline {

namespace {

void apply_sample_weight(Estimator& estimator, const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() == 0) {
        estimator.fit(X, y);
        return;
    }
    if (auto* tree = dynamic_cast<tree::DecisionTreeClassifier*>(&estimator)) {
        tree->fit(X, y, sample_weight);
        return;
    }
    if (auto* tree = dynamic_cast<tree::DecisionTreeRegressor*>(&estimator)) {
        tree->fit(X, y, sample_weight);
        return;
    }
    if (auto* network = dynamic_cast<neural_network::MLPClassifier*>(&estimator)) {
        network->fit(X, y, sample_weight);
        return;
    }
    if (auto* network = dynamic_cast<neural_network::MLPRegressor*>(&estimator)) {
        network->fit(X, y, sample_weight);
        return;
    }
    if (auto* density = dynamic_cast<density::KernelDensity*>(&estimator)) {
        density->fit(X, y, sample_weight);
        return;
    }
    estimator.fit(X, y);
}

bool named_in(const std::vector<std::string>& names, const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

} // namespace

Pipeline::Pipeline(const std::vector<std::pair<std::string, std::shared_ptr<Estimator>>>& steps,
                   const std::vector<std::string>& transform_input, bool verbose)
    : steps_(steps), transform_input_(transform_input), verbose_(verbose), fitted_(false) {
    if (steps_.empty()) {
        throw std::invalid_argument("Pipeline must have at least one step");
    }
    (void)verbose_;
}

MatrixXd Pipeline::transform_until(const MatrixXd& X, size_t end) const {
    MatrixXd current = X;
    const size_t limit = std::min(end, steps_.size());
    for (size_t index = 0; index < limit; ++index) {
        auto transformer = std::dynamic_pointer_cast<Transformer>(steps_[index].second);
        if (!transformer) {
            break;
        }
        current = transformer->transform(current);
    }
    return current;
}

MatrixXd Pipeline::route_matrix(const MatrixXd& source, size_t step_index, const std::string& name) const {
    if (!named_in(transform_input_, name) || step_index == 0) {
        return source;
    }
    if (source.rows() != 0 && source.cols() == 1) {
        MatrixXd current = source;
        for (size_t index = 0; index < step_index; ++index) {
            auto transformer = std::dynamic_pointer_cast<Transformer>(steps_[index].second);
            if (!transformer) {
                break;
            }
            current = transformer->transform(current);
        }
        return current;
    }
    return transform_until(source, step_index);
}

Estimator& Pipeline::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, std::unordered_map<std::string, MatrixXd>{});
}

Estimator& Pipeline::fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params) {
    if (!fit_params.empty()) {
        set_params(fit_params);
    }
    return fit(X, y);
}

Estimator& Pipeline::fit(const MatrixXd& X, const VectorXd& y, const std::unordered_map<std::string, VectorXd>& fit_params) {
    std::unordered_map<std::string, MatrixXd> matrices;
    for (const auto& entry : fit_params) {
        matrices[entry.first] = entry.second;
    }
    return fit(X, y, matrices);
}

Estimator& Pipeline::fit(const MatrixXd& X, const VectorXd& y, const std::unordered_map<std::string, MatrixXd>& fit_params) {
    MatrixXd current = X;
    for (size_t i = 0; i < steps_.size(); ++i) {
        MatrixXd step_input = current;
        VectorXd sample_weight;
        for (const auto& entry : fit_params) {
            const auto split = entry.first.find("__");
            if (split == std::string::npos || entry.first.substr(0, split) != steps_[i].first) {
                continue;
            }
            const std::string param = entry.first.substr(split + 2);
            MatrixXd routed = route_matrix(entry.second, i, param);
            if (param == "sample_weight") {
                if (routed.cols() < 1 || routed.rows() != step_input.rows()) {
                    throw std::invalid_argument("sample_weight must have one value per sample");
                }
                sample_weight = routed.col(0);
            } else if (routed.rows() == step_input.rows()) {
                MatrixXd joined(step_input.rows(), step_input.cols() + routed.cols());
                joined << step_input, routed;
                step_input = std::move(joined);
            }
        }
        auto transformer = std::dynamic_pointer_cast<Transformer>(steps_[i].second);
        const bool last = i + 1 == steps_.size();
        if (!last && transformer && sample_weight.size() == 0) {
            current = transformer->fit_transform(step_input, y);
        } else if (!last && transformer) {
            apply_sample_weight(*steps_[i].second, step_input, y, sample_weight);
            current = transformer->transform(step_input);
        } else {
            apply_sample_weight(*steps_[i].second, step_input, y, sample_weight);
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd Pipeline::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Pipeline must be fitted before transform");
    }
    
    MatrixXd X_transformed = X;
    
    // Transform through all steps except the last
    for (size_t i = 0; i < steps_.size() - 1; ++i) {
        auto transformer = std::dynamic_pointer_cast<Transformer>(steps_[i].second);
        if (transformer) {
            X_transformed = transformer->transform(X_transformed);
        }
    }
    
    // Check if last step is a transformer
    auto last_transformer = std::dynamic_pointer_cast<Transformer>(steps_.back().second);
    if (last_transformer) {
        return last_transformer->transform(X_transformed);
    }
    
    // If last step is not a transformer, return the transformed data
    return X_transformed;
}

VectorXd Pipeline::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Pipeline must be fitted before predict");
    }
    
    MatrixXd X_transformed = X;
    
    // Transform through all steps except the last
    for (size_t i = 0; i < steps_.size() - 1; ++i) {
        auto transformer = std::dynamic_pointer_cast<Transformer>(steps_[i].second);
        if (transformer) {
            X_transformed = transformer->transform(X_transformed);
        }
    }
    
    // Predict using the last step (must be a Predictor)
    auto predictor = std::dynamic_pointer_cast<Predictor>(steps_.back().second);
    if (!predictor) {
        throw std::runtime_error("Last step in pipeline must be a Predictor for predict()");
    }
    
    return predictor->predict(X_transformed);
}

VectorXi Pipeline::predict_classes(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Pipeline must be fitted before predict_classes");
    }
    
    MatrixXd X_transformed = X;
    
    // Transform through all steps except the last
    for (size_t i = 0; i < steps_.size() - 1; ++i) {
        auto transformer = std::dynamic_pointer_cast<Transformer>(steps_[i].second);
        if (transformer) {
            X_transformed = transformer->transform(X_transformed);
        }
    }
    
    // Predict using the last step (must be a Classifier)
    auto classifier = std::dynamic_pointer_cast<Classifier>(steps_.back().second);
    if (!classifier) {
        throw std::runtime_error("Last step in pipeline must be a Classifier for predict_classes()");
    }
    
    return classifier->predict_classes(X_transformed);
}

MatrixXd Pipeline::predict_log_proba(const MatrixXd& X) const {
    MatrixXd probabilities = predict_proba(X);
    for (int row = 0; row < probabilities.rows(); ++row) {
        for (int column = 0; column < probabilities.cols(); ++column) {
            probabilities(row, column) = std::log(std::max(probabilities(row, column), 1e-300));
        }
    }
    return probabilities;
}

VectorXd Pipeline::decision_function(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Pipeline must be fitted before decision_function");
    }
    MatrixXd transformed = transform_until(X, steps_.size() - 1);
    auto classifier = std::dynamic_pointer_cast<Classifier>(steps_.back().second);
    if (!classifier) {
        throw std::runtime_error("Last step in pipeline must be a Classifier for decision_function()");
    }
    return classifier->decision_function(transformed);
}

VectorXd Pipeline::score_samples(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Pipeline must be fitted before score_samples");
    }
    MatrixXd transformed = transform_until(X, steps_.size() - 1);
    if (auto density = std::dynamic_pointer_cast<density::KernelDensity>(steps_.back().second)) {
        return density->score_samples(transformed);
    }
    throw std::runtime_error("Last step in pipeline must implement score_samples");
}

MatrixXd Pipeline::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Pipeline must be fitted before inverse_transform");
    }
    MatrixXd current = X;
    for (int index = static_cast<int>(steps_.size()) - 1; index >= 0; --index) {
        auto transformer = std::dynamic_pointer_cast<Transformer>(steps_[static_cast<size_t>(index)].second);
        if (!transformer) {
            throw std::runtime_error("Every pipeline step must be a transformer for inverse_transform");
        }
        current = transformer->inverse_transform(current);
    }
    return current;
}

MatrixXd Pipeline::predict_proba(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Pipeline must be fitted before predict_proba");
    }
    
    MatrixXd X_transformed = X;
    
    // Transform through all steps except the last
    for (size_t i = 0; i < steps_.size() - 1; ++i) {
        auto transformer = std::dynamic_pointer_cast<Transformer>(steps_[i].second);
        if (transformer) {
            X_transformed = transformer->transform(X_transformed);
        }
    }
    
    // Predict using the last step (must be a Classifier)
    auto classifier = std::dynamic_pointer_cast<Classifier>(steps_.back().second);
    if (!classifier) {
        throw std::runtime_error("Last step in pipeline must be a Classifier for predict_proba()");
    }
    
    return classifier->predict_proba(X_transformed);
}

MatrixXd Pipeline::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params Pipeline::get_params() const {
    Params params;
    params["steps"] = std::to_string(steps_.size());
    for (size_t i = 0; i < steps_.size(); ++i) {
        params["step_" + std::to_string(i) + "_name"] = steps_[i].first;
        // Merge step params
        auto step_params = steps_[i].second->get_params();
        for (const auto& [key, value] : step_params) {
            params["step_" + std::to_string(i) + "_" + key] = value;
        }
    }
    return params;
}

Estimator& Pipeline::set_params(const Params& params) {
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
        std::shared_ptr<Estimator> step = get_step(group.first);
        if (!step) {
            throw std::invalid_argument("Unknown pipeline step: " + group.first);
        }
        step->set_params(group.second);
    }
    return *this;
}

std::shared_ptr<Estimator> Pipeline::get_step(const std::string& name) const {
    for (const auto& step : steps_) {
        if (step.first == name) {
            return step.second;
        }
    }
    return nullptr;
}

std::vector<std::string> Pipeline::get_step_names() const {
    std::vector<std::string> names;
    for (const auto& step : steps_) {
        names.push_back(step.first);
    }
    return names;
}

// FeatureUnion implementation

FeatureUnion::FeatureUnion(const std::vector<std::pair<std::string, std::shared_ptr<Transformer>>>& transformers,
                           const std::unordered_map<std::string, double>& transformer_weights, bool verbose,
                           bool verbose_feature_names_out)
    : transformers_(transformers), transformer_weights_(transformer_weights), verbose_(verbose),
      verbose_feature_names_out_(verbose_feature_names_out), fitted_(false) {
    if (transformers_.empty()) {
        throw std::invalid_argument("FeatureUnion must have at least one transformer");
    }
    for (const auto& weight : transformer_weights_) {
        bool known = false;
        for (const auto& transformer : transformers_) {
            if (transformer.first == weight.first) {
                known = true;
            }
        }
        if (!known) {
            throw std::invalid_argument("transformer_weights contains an unknown transformer");
        }
    }
    (void)verbose_;
}

Estimator& FeatureUnion::fit(const MatrixXd& X, const VectorXd& y, const Params& fit_params) {
    if (!fit_params.empty()) {
        set_params(fit_params);
    }
    return fit(X, y);
}

Estimator& FeatureUnion::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& FeatureUnion::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    output_widths_.clear();
    for (auto& transformer_pair : transformers_) {
        auto transformer = transformer_pair.second;
        MatrixXd transformed;
        if (sample_weight.size() != 0) {
            if (auto* scaler = dynamic_cast<preprocessing::StandardScaler*>(transformer.get())) {
                scaler->fit(X, y, sample_weight);
                transformed = scaler->transform(X);
            } else {
                throw std::invalid_argument("sample_weight is not supported for this transformer");
            }
        } else {
            transformed = transformer->fit_transform(X, y);
        }
        output_widths_.push_back(static_cast<int>(transformed.cols()));
    }
    fitted_ = true;
    return *this;
}

std::vector<std::string> FeatureUnion::get_feature_names_out(const std::vector<std::string>& input_features) const {
    if (!fitted_) {
        throw std::runtime_error("FeatureUnion must be fitted before get_feature_names_out");
    }
    std::vector<std::string> names;
    std::map<std::string, int> counts;
    for (size_t index = 0; index < transformers_.size(); ++index) {
        const int width = output_widths_[index];
        std::vector<std::string> local;
        if (static_cast<int>(input_features.size()) == width) {
            local = input_features;
        } else {
            local.reserve(static_cast<size_t>(width));
            for (int column = 0; column < width; ++column) {
                local.push_back("x" + std::to_string(column));
            }
        }
        if (verbose_feature_names_out_) {
            for (const std::string& feature : local) {
                names.push_back(transformers_[index].first + "__" + feature);
            }
        } else {
            for (const std::string& feature : local) {
                counts[feature] += 1;
                names.push_back(feature);
            }
        }
    }
    if (!verbose_feature_names_out_) {
        std::vector<std::string> overlap;
        for (const auto& entry : counts) {
            if (entry.second > 1) {
                overlap.push_back(entry.first);
            }
        }
        if (!overlap.empty()) {
            throw std::invalid_argument(
                "Output feature names are not unique. Please set verbose_feature_names_out=True to add prefixes to feature names");
        }
    }
    return names;
}

MatrixXd FeatureUnion::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FeatureUnion must be fitted before transform");
    }
    
    if (transformers_.empty()) {
        return MatrixXd::Zero(X.rows(), 0);
    }
    
    auto weighted = [&](size_t index, MatrixXd transformed) {
        const auto found = transformer_weights_.find(transformers_[index].first);
        if (found != transformer_weights_.end()) {
            transformed *= found->second;
        }
        return transformed;
    };
    MatrixXd result = weighted(0, transformers_[0].second->transform(X));
    for (size_t i = 1; i < transformers_.size(); ++i) {
        MatrixXd transformed = weighted(i, transformers_[i].second->transform(X));
        MatrixXd combined(result.rows(), result.cols() + transformed.cols());
        combined << result, transformed;
        result = combined;
    }
    
    return result;
}

MatrixXd FeatureUnion::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FeatureUnion must be fitted before inverse_transform");
    }
    if (output_widths_.size() != transformers_.size()) {
        throw std::runtime_error("FeatureUnion output widths are missing");
    }
    int offset = 0;
    MatrixXd accumulated;
    bool have_accumulated = false;
    for (size_t index = 0; index < transformers_.size(); ++index) {
        const int width = output_widths_[index];
        if (offset + width > X.cols()) {
            throw std::invalid_argument("inverse_transform received the wrong number of columns");
        }
        MatrixXd block = X.middleCols(offset, width);
        const auto found = transformer_weights_.find(transformers_[index].first);
        if (found != transformer_weights_.end() && found->second != 0.0) {
            block /= found->second;
        }
        MatrixXd restored = transformers_[index].second->inverse_transform(block);
        if (!have_accumulated) {
            accumulated = restored;
            have_accumulated = true;
        } else if (restored.rows() == accumulated.rows() && restored.cols() == accumulated.cols()) {
            accumulated += restored;
            accumulated /= 2.0;
        }
        offset += width;
    }
    return accumulated;
}

MatrixXd FeatureUnion::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params FeatureUnion::get_params() const {
    Params params;
    params["transformers"] = std::to_string(transformers_.size());
    for (size_t i = 0; i < transformers_.size(); ++i) {
        params["transformer_" + std::to_string(i) + "_name"] = transformers_[i].first;
    }
    return params;
}

Estimator& FeatureUnion::set_params(const Params& params) {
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
            throw std::invalid_argument("Unknown FeatureUnion transformer: " + group.first);
        }
        estimator->set_params(group.second);
    }
    return *this;
}

std::shared_ptr<Transformer> FeatureUnion::get_transformer(const std::string& name) const {
    for (const auto& transformer_pair : transformers_) {
        if (transformer_pair.first == name) {
            return transformer_pair.second;
        }
    }
    return nullptr;
}

std::vector<std::string> FeatureUnion::get_transformer_names() const {
    std::vector<std::string> names;
    for (const auto& transformer_pair : transformers_) {
        names.push_back(transformer_pair.first);
    }
    return names;
}

} // namespace pipeline
} // namespace ingenuityml

