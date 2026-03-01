#include "ingenuityml/naive_bayes.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace ingenuityml {
namespace naive_bayes {

void GaussianNB::set_priors(const VectorXd& priors) {
    if (priors.size() == 0) {
        use_priors_ = false;
        priors_.resize(0);
        return;
    }
    if ((priors.array() < 0.0).any()) {
        throw std::invalid_argument("priors must be non-negative");
    }
    if (std::abs(priors.sum() - 1.0) > 1e-6) {
        throw std::invalid_argument("priors must sum to 1");
    }
    priors_ = priors;
    use_priors_ = true;
}

Estimator& GaussianNB::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& GaussianNB::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    class_prior_.clear();
    class_count_.clear();
    theta_.clear();
    sigma_.clear();
    classes_.clear();
    fitted_ = false;
    epsilon_ = 0.0;
    return partial_fit(X, y, sample_weight);
}

Estimator& GaussianNB::partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight,
                                   const std::vector<int>& classes) {
    validation::check_X_y(X, y);
    const bool weighted = sample_weight.size() != 0;
    if (weighted && sample_weight.size() != y.size()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    if (weighted && (sample_weight.array() < 0.0).any()) {
        throw std::invalid_argument("sample_weight must be non-negative");
    }

    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    double max_variance = 0.0;
    for (int feature = 0; feature < n_features; ++feature) {
        double mass = weighted ? sample_weight.sum() : static_cast<double>(n_samples);
        if (mass <= 0.0) {
            break;
        }
        double mean = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            double w = weighted ? sample_weight(row) : 1.0;
            mean += w * X(row, feature);
        }
        mean /= mass;
        double sum_of_squares = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            double w = weighted ? sample_weight(row) : 1.0;
            double delta = X(row, feature) - mean;
            sum_of_squares += w * delta * delta;
        }
        max_variance = std::max(max_variance, sum_of_squares / mass);
    }
    const double new_epsilon = var_smoothing_ * max_variance;

    if (!fitted_) {
        classes_.clear();
        if (!classes.empty()) {
            classes_ = classes;
            std::sort(classes_.begin(), classes_.end());
            classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
        } else {
            std::set<int> seen;
            for (int i = 0; i < n_samples; ++i) seen.insert(static_cast<int>(y(i)));
            classes_.assign(seen.begin(), seen.end());
        }
        for (int c : classes_) {
            class_count_[c] = 0.0;
            class_prior_[c] = 0.0;
            theta_[c] = VectorXd::Zero(n_features);
            sigma_[c] = VectorXd::Zero(n_features);
        }
    } else {
        if (n_features != static_cast<int>(theta_.at(classes_.front()).size())) {
            throw std::invalid_argument("X must have the same number of features as the first batch");
        }
        for (int c : classes_) {
            sigma_[c].array() -= epsilon_;
        }
    }

    std::set<int> known(classes_.begin(), classes_.end());
    for (int i = 0; i < n_samples; ++i) {
        int label = static_cast<int>(y(i));
        if (!known.count(label)) {
            throw std::invalid_argument("y contains a class that was not declared in the first partial_fit");
        }
    }

    for (int c : classes_) {
        double n_new = 0.0;
        VectorXd new_mean = VectorXd::Zero(n_features);
        for (int i = 0; i < n_samples; ++i) {
            if (static_cast<int>(y(i)) != c) continue;
            double w = weighted ? sample_weight(i) : 1.0;
            n_new += w;
            new_mean += w * X.row(i).transpose();
        }
        if (n_new <= 0.0) continue;
        new_mean /= n_new;
        VectorXd new_var = VectorXd::Zero(n_features);
        for (int i = 0; i < n_samples; ++i) {
            if (static_cast<int>(y(i)) != c) continue;
            double w = weighted ? sample_weight(i) : 1.0;
            VectorXd delta = X.row(i).transpose() - new_mean;
            new_var += w * delta.array().square().matrix();
        }
        new_var /= n_new;

        const double n_past = class_count_[c];
        if (n_past == 0.0) {
            theta_[c] = new_mean;
            sigma_[c] = new_var;
        } else {
            const double n_total = n_past + n_new;
            VectorXd old_mean = theta_[c];
            VectorXd mean_delta = old_mean - new_mean;
            sigma_[c] = ((n_past * sigma_[c] + n_new * new_var
                          + (n_new * n_past / n_total) * mean_delta.array().square().matrix()) / n_total).eval();
            theta_[c] = ((n_new * new_mean + n_past * old_mean) / n_total).eval();
        }
        class_count_[c] += n_new;
    }

    double total_count = 0.0;
    for (int c : classes_) total_count += class_count_[c];
    if (use_priors_ && static_cast<int>(priors_.size()) != static_cast<int>(classes_.size())) {
        throw std::invalid_argument("Number of priors must match number of classes");
    }
    for (size_t index = 0; index < classes_.size(); ++index) {
        int c = classes_[index];
        sigma_[c].array() += new_epsilon;
        if (use_priors_) class_prior_[c] = priors_(static_cast<Eigen::Index>(index));
        else class_prior_[c] = total_count > 0.0 ? class_count_[c] / total_count : 0.0;
    }
    epsilon_ = new_epsilon;
    fitted_ = true;
    return *this;
}

double GaussianNB::log_gaussian_likelihood(double x, double mean, double var) const {
    // log N(x | mean, var)
    const double two_pi = 2.0 * M_PI;
    return -0.5 * (std::log(two_pi * var) + (x - mean) * (x - mean) / var);
}

VectorXi GaussianNB::predict_classes(const MatrixXd& X) const {
    MatrixXd proba = predict_proba(X);
    VectorXi pred(X.rows());
    for (int i = 0; i < X.rows(); ++i) {
        // argmax
        int best_k = 0;
        double best_v = proba(i, 0);
        for (int k = 1; k < proba.cols(); ++k) {
            if (proba(i, k) > best_v) { best_v = proba(i, k); best_k = k; }
        }
        pred(i) = classes_[best_k];
    }
    return pred;
}

MatrixXd GaussianNB::predict_proba(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("GaussianNB must be fitted before predict_proba.");
    validation::check_X(X);

    int n_classes = static_cast<int>(classes_.size());
    MatrixXd log_proba(X.rows(), n_classes);

    for (int i = 0; i < X.rows(); ++i) {
        for (int k = 0; k < n_classes; ++k) {
            int c = classes_[k];
            double lp = std::log(std::max(class_prior_.at(c), std::numeric_limits<double>::min()));
            const VectorXd& mean = theta_.at(c);
            const VectorXd& var = sigma_.at(c);
            for (int j = 0; j < X.cols(); ++j) {
                lp += log_gaussian_likelihood(X(i, j), mean(j), var(j));
            }
            log_proba(i, k) = lp;
        }
        // log-sum-exp normalization
        double max_log = log_proba.row(i).maxCoeff();
        double sum_exp = (log_proba.row(i).array() - max_log).exp().sum();
        for (int k = 0; k < n_classes; ++k) {
            log_proba(i, k) = std::exp(log_proba(i, k) - max_log) / sum_exp;
        }
    }
    return log_proba;
}

MatrixXd GaussianNB::predict_log_proba(const MatrixXd& X) const {
    return predict_proba(X).array().log().matrix();
}

VectorXd GaussianNB::decision_function(const MatrixXd& X) const {
    // For binary case, return probability of positive class (second class)
    MatrixXd proba = predict_proba(X);
    if (proba.cols() == 2) return proba.col(1);
    // For multiclass, return max probability
    VectorXd d(X.rows());
    for (int i = 0; i < X.rows(); ++i) d(i) = proba.row(i).maxCoeff();
    return d;
}

// GaussianNB save/load implementation
void GaussianNB::save(const std::string& filepath) const {
    if (!fitted_) {
        throw std::runtime_error("GaussianNB must be fitted before saving");
    }
    
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Could not open file for saving: " + filepath);
    }
    
    // Save basic parameters
    ofs.write(reinterpret_cast<const char*>(&fitted_), sizeof(fitted_));
    ofs.write(reinterpret_cast<const char*>(&var_smoothing_), sizeof(var_smoothing_));
    
    // Save class priors
    int priors_size = class_prior_.size();
    ofs.write(reinterpret_cast<const char*>(&priors_size), sizeof(priors_size));
    for (const auto& pair : class_prior_) {
        int class_label = pair.first;
        double prior = pair.second;
        ofs.write(reinterpret_cast<const char*>(&class_label), sizeof(class_label));
        ofs.write(reinterpret_cast<const char*>(&prior), sizeof(prior));
    }
    
    // Save class means (theta_)
    int means_size = theta_.size();
    ofs.write(reinterpret_cast<const char*>(&means_size), sizeof(means_size));
    for (const auto& pair : theta_) {
        int class_label = pair.first;
        int mean_size = pair.second.size();
        ofs.write(reinterpret_cast<const char*>(&class_label), sizeof(class_label));
        ofs.write(reinterpret_cast<const char*>(&mean_size), sizeof(mean_size));
        if (mean_size > 0) {
            ofs.write(reinterpret_cast<const char*>(pair.second.data()), mean_size * sizeof(double));
        }
    }
    
    // Save class variances (sigma_)
    int vars_size = sigma_.size();
    ofs.write(reinterpret_cast<const char*>(&vars_size), sizeof(vars_size));
    for (const auto& pair : sigma_) {
        int class_label = pair.first;
        int var_size = pair.second.size();
        ofs.write(reinterpret_cast<const char*>(&class_label), sizeof(class_label));
        ofs.write(reinterpret_cast<const char*>(&var_size), sizeof(var_size));
        if (var_size > 0) {
            ofs.write(reinterpret_cast<const char*>(pair.second.data()), var_size * sizeof(double));
        }
    }
    
    // Save classes
    int classes_size = classes_.size();
    ofs.write(reinterpret_cast<const char*>(&classes_size), sizeof(classes_size));
    if (classes_size > 0) {
        ofs.write(reinterpret_cast<const char*>(classes_.data()), classes_size * sizeof(int));
    }
    
    ofs.close();
}

void GaussianNB::load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open file for loading: " + filepath);
    }
    
    // Load basic parameters
    ifs.read(reinterpret_cast<char*>(&fitted_), sizeof(fitted_));
    ifs.read(reinterpret_cast<char*>(&var_smoothing_), sizeof(var_smoothing_));
    
    // Load class priors
    int priors_size;
    ifs.read(reinterpret_cast<char*>(&priors_size), sizeof(priors_size));
    class_prior_.clear();
    for (int i = 0; i < priors_size; ++i) {
        int class_label;
        double prior;
        ifs.read(reinterpret_cast<char*>(&class_label), sizeof(class_label));
        ifs.read(reinterpret_cast<char*>(&prior), sizeof(prior));
        class_prior_[class_label] = prior;
    }
    
    // Load class means (theta_)
    int means_size;
    ifs.read(reinterpret_cast<char*>(&means_size), sizeof(means_size));
    theta_.clear();
    for (int i = 0; i < means_size; ++i) {
        int class_label;
        int mean_size;
        ifs.read(reinterpret_cast<char*>(&class_label), sizeof(class_label));
        ifs.read(reinterpret_cast<char*>(&mean_size), sizeof(mean_size));
        VectorXd means(mean_size);
        if (mean_size > 0) {
            ifs.read(reinterpret_cast<char*>(means.data()), mean_size * sizeof(double));
        }
        theta_[class_label] = means;
    }
    
    // Load class variances (sigma_)
    int vars_size;
    ifs.read(reinterpret_cast<char*>(&vars_size), sizeof(vars_size));
    sigma_.clear();
    for (int i = 0; i < vars_size; ++i) {
        int class_label;
        int var_size;
        ifs.read(reinterpret_cast<char*>(&class_label), sizeof(class_label));
        ifs.read(reinterpret_cast<char*>(&var_size), sizeof(var_size));
        VectorXd vars(var_size);
        if (var_size > 0) {
            ifs.read(reinterpret_cast<char*>(vars.data()), var_size * sizeof(double));
        }
        sigma_[class_label] = vars;
    }
    
    // Load classes
    int classes_size;
    ifs.read(reinterpret_cast<char*>(&classes_size), sizeof(classes_size));
    classes_.resize(classes_size);
    if (classes_size > 0) {
        ifs.read(reinterpret_cast<char*>(classes_.data()), classes_size * sizeof(int));
    }
    
    ifs.close();
}

} // namespace naive_bayes
} // namespace ingenuityml


