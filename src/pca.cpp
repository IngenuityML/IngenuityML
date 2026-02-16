#include "ingenuityml/pca.hpp"
#include <numeric>
#include <functional>
#include <random>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cstdint>
#include <map>

namespace ingenuityml {
namespace decomposition {

Estimator& PCA::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    
    // Validate n_components parameter
    int n_samples = X.rows();
    int n_features = X.cols();
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }
    if (n_components_ > n_features) {
        throw std::invalid_argument("n_components cannot be greater than n_features");
    }
    if (n_components_ > n_samples) {
        throw std::invalid_argument("n_components cannot be greater than n_samples");
    }
    
    mean_ = X.colwise().mean();
    MatrixXd Xc = X.rowwise() - mean_.transpose();
    // covariance matrix (biased, divide by n_samples)
    MatrixXd C = (Xc.transpose() * Xc) / static_cast<double>(n_samples);
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(C);
    VectorXd evals = es.eigenvalues();
    MatrixXd evecs = es.eigenvectors();
    // sort descending
    std::vector<int> idx(n_features);
    for (int i = 0; i < n_features; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b){ return evals(a) > evals(b); });

    int k = n_components_;
    explained_variance_.resize(k);
    components_.resize(k, n_features);
    for (int i = 0; i < k; ++i) {
        explained_variance_(i) = evals(idx[i]);
        components_.row(i) = evecs.col(idx[i]).transpose();
    }
    double total = evals.sum();
    explained_variance_ratio_sum_ = (k > 0 && total > 0) ? explained_variance_.sum() / total : 0.0;
    fitted_ = true;
    return *this;
}

MatrixXd PCA::transform(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("PCA must be fitted before transform.");
    validation::check_X(X);
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd Xc = X.rowwise() - mean_.transpose();
    MatrixXd T = Xc * components_.transpose();
    if (whiten_) {
        for (int i = 0; i < explained_variance_.size(); ++i) {
            double s = std::sqrt(std::max(explained_variance_(i), 1e-12));
            T.col(i) /= s;
        }
    }
    return T;
}

MatrixXd PCA::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("PCA must be fitted before inverse_transform.");
    MatrixXd R = X * components_;
    if (whiten_) {
        for (int i = 0; i < explained_variance_.size(); ++i) {
            double s = std::sqrt(std::max(explained_variance_(i), 1e-12));
            R.col(i) *= s;
        }
    }
    R = R.rowwise() + mean_.transpose();
    return R;
}

MatrixXd PCA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params PCA::get_params() const {
    Params p; p["n_components"] = std::to_string(n_components_); p["whiten"] = whiten_ ? "true" : "false"; return p;
}

Estimator& PCA::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    whiten_ = utils::get_param_bool(params, "whiten", whiten_);
    return *this;
}

// KernelPCA implementation
KernelPCA::KernelPCA(int n_components, const std::string& kernel, double gamma, double degree, double coef0)
    : n_components_(n_components), kernel_(kernel), gamma_(gamma), degree_(degree), coef0_(coef0),
      K_fit_all_(0.0), gamma_used_(gamma), fitted_(false) {}

Estimator& KernelPCA::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    
    int n_samples = X.rows();
    int n_features = X.cols();
    
    if (n_components_ <= 0) {
        n_components_ = std::min(n_samples, n_features);
    }
    
    X_fit_ = X;
    if (gamma_ <= 0.0) {
        double mean = X.mean();
        double var = (X.array() - mean).square().mean();
        gamma_used_ = var > 0.0 ? 1.0 / (static_cast<double>(n_features) * var) : 1.0;
    } else {
        gamma_used_ = gamma_;
    }
    
    // Compute kernel matrix and center it the way sklearn's KernelCenterer does.
    MatrixXd K = compute_kernel_matrix(X, X);
    K_fit_rows_ = K.colwise().mean();
    VectorXd row_means = K.rowwise().mean();
    K_fit_all_ = K_fit_rows_.mean();
    K.rowwise() -= K_fit_rows_.transpose();
    K.colwise() -= row_means;
    K.array() += K_fit_all_;
    
    // Eigendecomposition
    Eigen::SelfAdjointEigenSolver<MatrixXd> solver(K);
    VectorXd eigenvalues = solver.eigenvalues().reverse();
    MatrixXd eigenvectors = solver.eigenvectors().rowwise().reverse();
    
    // Keep only positive eigenvalues and corresponding eigenvectors
    int n_components = std::min(n_components_, static_cast<int>((eigenvalues.array() > 1e-8).count()));
    
    lambdas_ = eigenvalues.head(n_components);
    alphas_ = eigenvectors.leftCols(n_components);
    
    // Normalize eigenvectors
    for (int i = 0; i < n_components; ++i) {
        if (lambdas_(i) > 1e-8) {
            alphas_.col(i) /= std::sqrt(lambdas_(i));
        }
    }
    
    fitted_ = true;
    return *this;
}

MatrixXd KernelPCA::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("KernelPCA must be fitted before transform");
    }
    
    MatrixXd K = compute_kernel_matrix(X, X_fit_);
    VectorXd pred_row_means = K.rowwise().mean();
    K.rowwise() -= K_fit_rows_.transpose();
    K.colwise() -= pred_row_means;
    K.array() += K_fit_all_;
    return K * alphas_;
}

MatrixXd KernelPCA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd KernelPCA::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("KernelPCA does not support inverse_transform");
}

double KernelPCA::kernel_function(const VectorXd& x1, const VectorXd& x2) const {
    if (kernel_ == "linear") {
        return x1.dot(x2);
    } else if (kernel_ == "rbf") {
        double diff_norm = (x1 - x2).squaredNorm();
        return std::exp(-gamma_used_ * diff_norm);
    } else if (kernel_ == "poly") {
        return std::pow(gamma_used_ * x1.dot(x2) + coef0_, degree_);
    }
    return x1.dot(x2); // default to linear
}

MatrixXd KernelPCA::compute_kernel_matrix(const MatrixXd& X1, const MatrixXd& X2) const {
    MatrixXd K(X1.rows(), X2.rows());
    for (int i = 0; i < X1.rows(); ++i) {
        for (int j = 0; j < X2.rows(); ++j) {
            K(i, j) = kernel_function(X1.row(i), X2.row(j));
        }
    }
    return K;
}

Params KernelPCA::get_params() const {
    return {
        {"n_components", std::to_string(n_components_)},
        {"kernel", kernel_},
        {"gamma", std::to_string(gamma_)},
        {"degree", std::to_string(degree_)},
        {"coef0", std::to_string(coef0_)}
    };
}

Estimator& KernelPCA::set_params(const Params& params) {
    if (params.count("n_components")) n_components_ = std::stoi(params.at("n_components"));
    if (params.count("kernel")) kernel_ = params.at("kernel");
    if (params.count("gamma")) gamma_ = std::stod(params.at("gamma"));
    if (params.count("degree")) degree_ = std::stod(params.at("degree"));
    if (params.count("coef0")) coef0_ = std::stod(params.at("coef0"));
    return *this;
}

// FastICA implementation
FastICA::FastICA(int n_components, const std::string& algorithm, const std::string& fun,
                 int max_iter, double tol, int random_state)
    : n_components_(n_components), algorithm_(algorithm), fun_(fun), max_iter_(max_iter),
      tol_(tol), random_state_(random_state), fitted_(false) {}

Estimator& FastICA::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    
    int n_samples = X.rows();
    int n_features = X.cols();
    
    if (n_components_ <= 0) {
        n_components_ = n_features;
    }
    
    mean_ = X.colwise().mean();
    MatrixXd X_centered = X.rowwise() - mean_.transpose();
    
    // Whitening
    whiten(X_centered);
    MatrixXd X_white = whitening_ * X_centered.transpose();
    
    // Initialize random components
    std::mt19937 rng(random_state_ >= 0 ? random_state_ : std::random_device{}());
    std::normal_distribution<double> normal(0.0, 1.0);
    
    components_ = MatrixXd(n_components_, n_features);
    for (int i = 0; i < n_components_; ++i) {
        for (int j = 0; j < n_features; ++j) {
            components_(i, j) = normal(rng);
        }
        components_.row(i).normalize();
    }
    
    // FastICA algorithm
    for (int comp = 0; comp < n_components_; ++comp) {
        VectorXd w = components_.row(comp);
        
        for (int iter = 0; iter < max_iter_; ++iter) {
            VectorXd w_old = w;
            
            // FastICA update rule
            VectorXd wtx = w.transpose() * X_white;
            VectorXd g_wtx = g_function(wtx.transpose()).transpose();
            VectorXd g_prime_wtx = g_prime_function(wtx.transpose()).transpose();
            
            VectorXd temp = (X_white * g_wtx) / n_samples;
            w = temp - g_prime_wtx.mean() * w;
            
            // Gram-Schmidt orthogonalization
            for (int j = 0; j < comp; ++j) {
                w -= w.dot(components_.row(j)) * components_.row(j).transpose();
            }
            
            w.normalize();
            
            if (std::abs(std::abs(w.dot(w_old)) - 1.0) < tol_) {
                break;
            }
        }
        
        components_.row(comp) = w;
    }
    
    // Compute mixing matrix (pseudo-inverse of components)
    mixing_ = components_.completeOrthogonalDecomposition().pseudoInverse();
    
    fitted_ = true;
    return *this;
}

MatrixXd FastICA::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FastICA must be fitted before transform");
    }
    
    MatrixXd X_centered = X.rowwise() - mean_.transpose();
    MatrixXd X_white = whitening_ * X_centered.transpose();
    MatrixXd transformed = components_ * X_white;
    return transformed.transpose();
}

MatrixXd FastICA::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd FastICA::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FastICA must be fitted before inverse_transform");
    }
    
    MatrixXd X_mixed = mixing_ * X.transpose();
    MatrixXd whitening_inv = whitening_.completeOrthogonalDecomposition().pseudoInverse();
    MatrixXd X_unwhite = whitening_inv * X_mixed;
    MatrixXd result = X_unwhite.transpose();
    return result.rowwise() + mean_.transpose();
}

void FastICA::whiten(const MatrixXd& X) {
    // PCA whitening
    MatrixXd cov = (X.transpose() * X) / (X.rows() - 1);
    Eigen::SelfAdjointEigenSolver<MatrixXd> solver(cov);
    
    VectorXd eigenvalues = solver.eigenvalues();
    MatrixXd eigenvectors = solver.eigenvectors();
    
    // Sort eigenvalues and eigenvectors in descending order
    std::vector<int> indices(eigenvalues.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](int i, int j) {
        return eigenvalues(i) > eigenvalues(j);
    });
    
    MatrixXd sorted_vectors(eigenvectors.rows(), eigenvectors.cols());
    VectorXd sorted_values(eigenvalues.size());
    for (int i = 0; i < indices.size(); ++i) {
        sorted_vectors.col(i) = eigenvectors.col(indices[i]);
        sorted_values(i) = eigenvalues(indices[i]);
    }
    
    // Whitening matrix
    VectorXd inv_sqrt_vals = sorted_values.array().sqrt().inverse();
    whitening_ = inv_sqrt_vals.asDiagonal() * sorted_vectors.transpose();
}

MatrixXd FastICA::g_function(const MatrixXd& X) const {
    if (fun_ == "logcosh") {
        return X.array().tanh();
    } else if (fun_ == "exp") {
        return X.cwiseProduct((-0.5 * X.array().square()).exp().matrix());
    } else if (fun_ == "cube") {
        return X.array().cube();
    }
    return X.array().tanh(); // default
}

MatrixXd FastICA::g_prime_function(const MatrixXd& X) const {
    if (fun_ == "logcosh") {
        return 1.0 - X.array().tanh().square();
    } else if (fun_ == "exp") {
        return (1.0 - X.array().square()).cwiseProduct((-0.5 * X.array().square()).exp().matrix().array());
    } else if (fun_ == "cube") {
        return 3.0 * X.array().square();
    }
    return 1.0 - X.array().tanh().square(); // default
}

Params FastICA::get_params() const {
    return {
        {"n_components", std::to_string(n_components_)},
        {"algorithm", algorithm_},
        {"fun", fun_},
        {"max_iter", std::to_string(max_iter_)},
        {"tol", std::to_string(tol_)},
        {"random_state", std::to_string(random_state_)}
    };
}

Estimator& FastICA::set_params(const Params& params) {
    if (params.count("n_components")) n_components_ = std::stoi(params.at("n_components"));
    if (params.count("algorithm")) algorithm_ = params.at("algorithm");
    if (params.count("fun")) fun_ = params.at("fun");
    if (params.count("max_iter")) max_iter_ = std::stoi(params.at("max_iter"));
    if (params.count("tol")) tol_ = std::stod(params.at("tol"));
    if (params.count("random_state")) random_state_ = std::stoi(params.at("random_state"));
    return *this;
}

// FactorAnalysis implementation
FactorAnalysis::FactorAnalysis(int n_components, double tol, int max_iter, int random_state)
    : n_components_(n_components),
      tol_(tol),
      max_iter_(max_iter),
      random_state_(random_state),
      components_(),
      noise_variance_(),
      mean_(),
      loglike_(0.0),
      fitted_(false) {}

Estimator& FactorAnalysis::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);

    int n_samples = X.rows();
    int n_features = X.cols();
    if (n_samples == 0 || n_features == 0) {
        throw std::invalid_argument("X cannot be empty");
    }
    if (n_components_ <= 0) {
        n_components_ = std::min(n_samples, n_features);
    }
    if (n_components_ > n_features) {
        throw std::invalid_argument("n_components cannot be greater than n_features");
    }

    mean_ = X.colwise().mean();
    MatrixXd Xc = X.rowwise() - mean_.transpose();
    fit_em_algorithm(Xc);
    fitted_ = true;
    return *this;
}

void FactorAnalysis::fit_em_algorithm(const MatrixXd& X) {
    const int n_samples = X.rows();
    const int n_features = X.cols();
    const int k = n_components_;
    const double eps = 1e-6;

    MatrixXd cov = (X.transpose() * X) / static_cast<double>(n_samples);
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(cov);
    VectorXd evals = es.eigenvalues();
    MatrixXd evecs = es.eigenvectors();

    std::vector<int> idx(n_features);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return evals(a) > evals(b); });

    MatrixXd W = MatrixXd::Zero(n_features, k);
    for (int i = 0; i < k; ++i) {
        double val = std::max(evals(idx[i]) - eps, eps);
        W.col(i) = evecs.col(idx[i]) * std::sqrt(val);
    }

    double noise = eps;
    if (n_features > k) {
        double sum = 0.0;
        for (int i = k; i < n_features; ++i) {
            sum += evals(idx[i]);
        }
        noise = sum / static_cast<double>(n_features - k);
    }
    noise = std::max(noise, eps);
    VectorXd psi = VectorXd::Constant(n_features, noise);

    double prev_loglike = -std::numeric_limits<double>::infinity();
    const double kTwoPi = 6.28318530717958647692;

    for (int iter = 0; iter < max_iter_; ++iter) {
        MatrixXd psi_inv = psi.cwiseInverse().asDiagonal();
        MatrixXd M = W.transpose() * psi_inv * W + MatrixXd::Identity(k, k);
        MatrixXd M_inv = M.inverse();

        MatrixXd Ez = X * psi_inv * W * M_inv;
        MatrixXd Ezz = Ez.transpose() * Ez + static_cast<double>(n_samples) * M_inv;

        MatrixXd W_new = (X.transpose() * Ez) * Ezz.inverse();
        MatrixXd S = (X.transpose() * X) / static_cast<double>(n_samples);
        MatrixXd W_EzX = W_new * (Ez.transpose() * X) / static_cast<double>(n_samples);
        VectorXd psi_new = (S - W_EzX).diagonal();
        for (int i = 0; i < psi_new.size(); ++i) {
            psi_new(i) = std::max(psi_new(i), eps);
        }

        MatrixXd cov_new = W_new * W_new.transpose();
        cov_new.diagonal() += psi_new;
        Eigen::SelfAdjointEigenSolver<MatrixXd> es_cov(cov_new);
        VectorXd cov_evals = es_cov.eigenvalues();
        double log_det = 0.0;
        for (int i = 0; i < cov_evals.size(); ++i) {
            log_det += std::log(std::max(cov_evals(i), eps));
        }
        MatrixXd cov_inv = cov_new.ldlt().solve(MatrixXd::Identity(n_features, n_features));
        double trace_term = (cov_inv * S).trace();
        double loglike = -0.5 * static_cast<double>(n_samples) * (n_features * std::log(kTwoPi) + log_det + trace_term);

        if (std::abs(loglike - prev_loglike) < tol_) {
            W = W_new;
            psi = psi_new;
            prev_loglike = loglike;
            break;
        }

        W = W_new;
        psi = psi_new;
        prev_loglike = loglike;
    }

    components_ = W.transpose();
    noise_variance_ = psi;
    loglike_ = prev_loglike;
}

MatrixXd FactorAnalysis::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FactorAnalysis must be fitted before transform");
    }
    if (X.cols() != mean_.size()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    MatrixXd Xc = X.rowwise() - mean_.transpose();
    MatrixXd W = components_.transpose();
    MatrixXd psi_inv = noise_variance_.cwiseInverse().asDiagonal();
    MatrixXd M = W.transpose() * psi_inv * W + MatrixXd::Identity(n_components_, n_components_);
    MatrixXd M_inv = M.inverse();
    return Xc * psi_inv * W * M_inv;
}

MatrixXd FactorAnalysis::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

MatrixXd FactorAnalysis::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FactorAnalysis must be fitted before inverse_transform");
    }
    MatrixXd W = components_.transpose();
    MatrixXd reconstructed = X * W.transpose();
    return reconstructed.rowwise() + mean_.transpose();
}

Params FactorAnalysis::get_params() const {
    return {
        {"n_components", std::to_string(n_components_)},
        {"tol", std::to_string(tol_)},
        {"max_iter", std::to_string(max_iter_)},
        {"random_state", std::to_string(random_state_)}
    };
}

Estimator& FactorAnalysis::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// TSNE implementation
TSNE::TSNE(int n_components, double perplexity, double early_exaggeration,
           double learning_rate, int max_iter, int random_state, const std::string& method, double angle)
    : n_components_(n_components), perplexity_(perplexity), early_exaggeration_(early_exaggeration),
      learning_rate_(learning_rate), max_iter_(max_iter), random_state_(random_state), method_(method),
      angle_(angle), fitted_(false) {}

Estimator& TSNE::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    (void)y;
    const int n_samples = static_cast<int>(X.rows());
    if (n_components_ < 1) {
        throw std::invalid_argument("n_components must be at least 1");
    }
    if (!(perplexity_ > 0.0) || perplexity_ >= static_cast<double>(n_samples)) {
        throw std::invalid_argument("perplexity must be positive and less than the number of samples");
    }
    if (method_ != "exact" && method_ != "barnes_hut") {
        throw std::invalid_argument("method must be 'barnes_hut' or 'exact'");
    }
    if (angle_ < 0.0 || angle_ > 1.0) {
        throw std::invalid_argument("angle must be between 0 and 1");
    }
    if (method_ == "barnes_hut" && n_components_ > 3) {
        throw std::invalid_argument("n_components must be less than 4 for method='barnes_hut'");
    }

    std::vector<double> joint;
    if (method_ == "exact") {
        joint = joint_probabilities(X);
    }
    const VectorXd mean = X.colwise().mean();
    const MatrixXd centered = X.rowwise() - mean.transpose();
    Eigen::BDCSVD<MatrixXd> svd(centered, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int components = std::min(n_components_, static_cast<int>(svd.singularValues().size()));
    MatrixXd scores = svd.matrixU().leftCols(components) * svd.singularValues().head(components).asDiagonal();
    for (int component = 0; component < components; ++component) {
        int pivot = 0;
        double largest = std::abs(svd.matrixV()(0, component));
        for (int feature = 1; feature < svd.matrixV().rows(); ++feature) {
            const double magnitude = std::abs(svd.matrixV()(feature, component));
            if (magnitude > largest) {
                largest = magnitude;
                pivot = feature;
            }
        }
        if (svd.matrixV()(pivot, component) < 0.0) {
            scores.col(component) *= -1.0;
        }
    }
    embedding_ = MatrixXd::Zero(n_samples, n_components_);
    std::vector<float> first_column(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        first_column[static_cast<size_t>(row)] = static_cast<float>(scores(row, 0));
    }
    double column_sum = 0.0;
    for (float value : first_column) {
        column_sum += static_cast<double>(value);
    }
    const double column_mean = column_sum / static_cast<double>(n_samples);
    double variance = 0.0;
    for (float value : first_column) {
        const double delta = static_cast<double>(value) - column_mean;
        variance += delta * delta;
    }
    const double deviation = std::sqrt(variance / static_cast<double>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < components; ++component) {
            const double coordinate = static_cast<double>(static_cast<float>(scores(row, component)));
            embedding_(row, component) = static_cast<double>(static_cast<float>(coordinate / deviation * 1e-4));
        }
    }

    if (method_ == "exact") {
        gradient_descent(joint, n_samples);
    } else {
        barnes_hut_descent(X);
    }
    fitted_ = true;
    return *this;
}

MatrixXd TSNE::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TSNE must be fitted before transform");
    }
    return embedding_;
}

MatrixXd TSNE::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return embedding_;
}

MatrixXd TSNE::inverse_transform(const MatrixXd& X) const {
    throw std::runtime_error("TSNE does not support inverse_transform");
}

std::vector<double> TSNE::joint_probabilities(const MatrixXd& X) const {
    const int n_samples = static_cast<int>(X.rows());
    const double machine_eps = std::numeric_limits<double>::epsilon();
    std::vector<float> squared(static_cast<size_t>(n_samples * n_samples), 0.0f);
    for (int left = 0; left < n_samples; ++left) {
        for (int right = left + 1; right < n_samples; ++right) {
            double accum = 0.0;
            for (int feature = 0; feature < X.cols(); ++feature) {
                const double delta = X(left, feature) - X(right, feature);
                accum += delta * delta;
            }
            const float distance = static_cast<float>(accum);
            squared[static_cast<size_t>(left * n_samples + right)] = distance;
            squared[static_cast<size_t>(right * n_samples + left)] = distance;
        }
    }
    const double desired_entropy = std::log(perplexity_);
    std::vector<double> conditional(static_cast<size_t>(n_samples * n_samples), 0.0);
    for (int sample = 0; sample < n_samples; ++sample) {
        double beta_min = -std::numeric_limits<double>::infinity();
        double beta_max = std::numeric_limits<double>::infinity();
        double beta = 1.0;
        for (int step = 0; step < 100; ++step) {
            double sum_probabilities = 0.0;
            for (int neighbor = 0; neighbor < n_samples; ++neighbor) {
                if (neighbor == sample) {
                    continue;
                }
                const double probability = std::exp(
                    -static_cast<double>(squared[static_cast<size_t>(sample * n_samples + neighbor)]) * beta);
                conditional[static_cast<size_t>(sample * n_samples + neighbor)] = probability;
                sum_probabilities += probability;
            }
            if (sum_probabilities == 0.0) {
                sum_probabilities = 1e-8;
            }
            double sum_distance = 0.0;
            for (int neighbor = 0; neighbor < n_samples; ++neighbor) {
                conditional[static_cast<size_t>(sample * n_samples + neighbor)] /= sum_probabilities;
                sum_distance += static_cast<double>(squared[static_cast<size_t>(sample * n_samples + neighbor)]) *
                                conditional[static_cast<size_t>(sample * n_samples + neighbor)];
            }
            const double entropy = std::log(sum_probabilities) + beta * sum_distance;
            const double entropy_diff = entropy - desired_entropy;
            if (std::abs(entropy_diff) <= 1e-5) {
                break;
            }
            if (entropy_diff > 0.0) {
                beta_min = beta;
                beta = std::isinf(beta_max) ? beta * 2.0 : (beta + beta_max) / 2.0;
            } else {
                beta_max = beta;
                beta = std::isinf(beta_min) ? beta / 2.0 : (beta + beta_min) / 2.0;
            }
        }
    }
    double sum_joint = 0.0;
    for (int left = 0; left < n_samples; ++left) {
        for (int right = 0; right < n_samples; ++right) {
            sum_joint += conditional[static_cast<size_t>(left * n_samples + right)] +
                         conditional[static_cast<size_t>(right * n_samples + left)];
        }
    }
    sum_joint = std::max(sum_joint, machine_eps);
    std::vector<double> joint(static_cast<size_t>(n_samples * (n_samples - 1) / 2));
    int cursor = 0;
    for (int left = 0; left < n_samples; ++left) {
        for (int right = left + 1; right < n_samples; ++right) {
            const double symmetric = conditional[static_cast<size_t>(left * n_samples + right)] +
                                     conditional[static_cast<size_t>(right * n_samples + left)];
            joint[static_cast<size_t>(cursor++)] = std::max(symmetric / sum_joint, machine_eps);
        }
    }
    return joint;
}

#pragma clang fp contract(off)
void TSNE::gradient_descent(std::vector<double>& joint, int n_samples) {
    const int pairs = n_samples * (n_samples - 1) / 2;
    const int width = n_components_;
    const double machine_eps = std::numeric_limits<double>::epsilon();
    const double degrees = std::max(width - 1, 1);
    const double power = (degrees + 1.0) / -2.0;
    const double gradient_scale = 2.0 * (degrees + 1.0) / degrees;
    std::vector<float> position(static_cast<size_t>(n_samples * width));
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < width; ++component) {
            position[static_cast<size_t>(row * width + component)] = static_cast<float>(embedding_(row, component));
        }
    }
    auto descend = [&](int start, int stop, double momentum, int patience) {
#pragma clang fp contract(off)
        std::vector<double> update(position.size(), 0.0);
        std::vector<float> gains(position.size(), 1.0f);
        double best_error = std::numeric_limits<double>::max();
        int best_iter = start;
        int last = start;
        for (int iteration = start; iteration < stop; ++iteration) {
            last = iteration;
            const bool check = ((iteration + 1) % 50 == 0) || iteration == stop - 1;
            std::vector<double> distance(static_cast<size_t>(pairs));
            int cursor = 0;
            for (int left = 0; left < n_samples; ++left) {
                for (int right = left + 1; right < n_samples; ++right) {
                    float squared = 0.0f;
                    for (int component = 0; component < width; ++component) {
                        const float delta = position[static_cast<size_t>(left * width + component)] -
                                            position[static_cast<size_t>(right * width + component)];
                        squared += delta * delta;
                    }
                    double value = static_cast<double>(squared) / degrees + 1.0;
                    value = std::pow(value, power);
                    distance[static_cast<size_t>(cursor++)] = value;
                }
            }
            double distance_sum = 0.0;
            for (double value : distance) {
                distance_sum += value;
            }
            std::vector<double> low_dim(static_cast<size_t>(pairs));
            for (int index = 0; index < pairs; ++index) {
                low_dim[static_cast<size_t>(index)] = std::max(distance[static_cast<size_t>(index)] / (2.0 * distance_sum), machine_eps);
            }
            std::vector<float> gradient(position.size(), 0.0f);
            std::vector<double> affinity(static_cast<size_t>(n_samples * n_samples), 0.0);
            cursor = 0;
            for (int left = 0; left < n_samples; ++left) {
                for (int right = left + 1; right < n_samples; ++right) {
                    const double value = (joint[static_cast<size_t>(cursor)] - low_dim[static_cast<size_t>(cursor)]) *
                                         distance[static_cast<size_t>(cursor)];
                    affinity[static_cast<size_t>(left * n_samples + right)] = value;
                    affinity[static_cast<size_t>(right * n_samples + left)] = value;
                    ++cursor;
                }
            }
            for (int row = 0; row < n_samples; ++row) {
                for (int component = 0; component < width; ++component) {
                    double component_gradient = 0.0;
                    const float here = position[static_cast<size_t>(row * width + component)];
                    for (int other = 0; other < n_samples; ++other) {
                        const float difference = here - position[static_cast<size_t>(other * width + component)];
                        component_gradient += affinity[static_cast<size_t>(row * n_samples + other)] * static_cast<double>(difference);
                    }
                    gradient[static_cast<size_t>(row * width + component)] =
                        static_cast<float>(component_gradient) * static_cast<float>(gradient_scale);
                }
            }
            double error = 0.0;
            if (check) {
                for (int index = 0; index < pairs; ++index) {
                    error += joint[static_cast<size_t>(index)] *
                             std::log(std::max(joint[static_cast<size_t>(index)], machine_eps) / low_dim[static_cast<size_t>(index)]);
                }
                error *= 2.0;
            }
            double gradient_norm = 0.0;
            for (size_t index = 0; index < gradient.size(); ++index) {
                float gain = gains[index];
                if (update[index] * gradient[index] < 0.0) {
                    gain += 0.2f;
                } else {
                    gain *= 0.8f;
                }
                gain = std::max(gain, 0.01f);
                gains[index] = gain;
                const float gained = gradient[index] * gain;
                update[index] = momentum * update[index] - learning_rate_ * static_cast<double>(gained);
                position[index] = static_cast<float>(static_cast<double>(position[index]) + update[index]);
                gradient_norm += static_cast<double>(gained) * static_cast<double>(gained);
            }
            if (!check) {
                continue;
            }
            gradient_norm = std::sqrt(gradient_norm);
            if (error < best_error) {
                best_error = error;
                best_iter = iteration;
            } else if (iteration - best_iter > patience) {
                return iteration;
            }
            if (gradient_norm <= 1e-7) {
                return iteration;
            }
        }
        return last;
    };
    for (double& probability : joint) {
        probability *= early_exaggeration_;
    }
    const int explored = descend(0, std::min(max_iter_, 250), 0.5, 250);
    for (double& probability : joint) {
        probability /= early_exaggeration_;
    }
    const int remaining = max_iter_ - 250;
    if (explored < 250 || remaining > 0) {
        descend(explored + 1, max_iter_, 0.8, 300);
    }
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < width; ++component) {
            embedding_(row, component) = static_cast<double>(position[static_cast<size_t>(row * width + component)]);
        }
    }
}

namespace {

struct QuadCell {
    int64_t parent = -1;
    int64_t children[8];
    int64_t cell_id = 0;
    int64_t point_index = -1;
    bool is_leaf = true;
    float squared_max_width = 0.0f;
    int64_t depth = 0;
    int64_t cumulative_size = 0;
    float center[3] = {};
    float barycenter[3] = {};
    float min_bounds[3] = {};
    float max_bounds[3] = {};

    QuadCell() {
        for (int child = 0; child < 8; ++child) {
            children[child] = -1;
        }
    }
};

struct QuadTree {
    int n_dimensions = 2;
    int n_children = 4;
    int64_t cell_count = 0;
    int64_t n_points = 0;
    std::vector<QuadCell> cells;
};

void init_quad_cell(QuadCell& cell, int64_t parent, int64_t depth, int n_children) {
    cell.parent = parent;
    cell.is_leaf = true;
    cell.depth = depth;
    cell.squared_max_width = 0.0f;
    cell.cumulative_size = 0;
    for (int child = 0; child < n_children; ++child) {
        cell.children[child] = -1;
    }
}

int64_t select_quad_child(const QuadTree& tree, const float* point, const QuadCell& cell) {
    int64_t slot = 0;
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        slot *= 2;
        if (point[axis] >= cell.center[axis]) {
            slot += 1;
        }
    }
    return cell.children[slot];
}

bool quad_duplicate(const QuadTree& tree, const float* left, const float* right) {
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        if (std::fabs(left[axis] - right[axis]) > 1e-6f) {
            return false;
        }
    }
    return true;
}

int64_t insert_quad_child(QuadTree& tree, const float* point, int64_t parent_id, int64_t point_index, int64_t size) {
    if (tree.cell_count + 1 > static_cast<int64_t>(tree.cells.size())) {
        tree.cells.resize(tree.cells.size() * 2);
    }
    const int64_t cell_id = tree.cell_count++;
    QuadCell& parent = tree.cells[static_cast<size_t>(parent_id)];
    QuadCell& child = tree.cells[static_cast<size_t>(cell_id)];
    init_quad_cell(child, parent_id, parent.depth + 1, tree.n_children);
    child.cell_id = cell_id;
    parent.is_leaf = false;
    parent.point_index = -1;
    int slot = 0;
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        slot *= 2;
        if (point[axis] >= parent.center[axis]) {
            slot += 1;
            child.min_bounds[axis] = parent.center[axis];
            child.max_bounds[axis] = parent.max_bounds[axis];
        } else {
            child.min_bounds[axis] = parent.min_bounds[axis];
            child.max_bounds[axis] = parent.center[axis];
        }
        child.center[axis] = (child.min_bounds[axis] + child.max_bounds[axis]) / 2.0f;
        const float width = child.max_bounds[axis] - child.min_bounds[axis];
        child.barycenter[axis] = point[axis];
        child.squared_max_width = std::max(child.squared_max_width, width * width);
    }
    child.point_index = point_index;
    child.cumulative_size = size;
    parent.children[slot] = child.cell_id;
    return cell_id;
}

int64_t insert_quad_point(QuadTree& tree, const float* point, int64_t point_index, int64_t cell_id) {
    QuadCell& cell = tree.cells[static_cast<size_t>(cell_id)];
    if (cell.cumulative_size == 0) {
        cell.cumulative_size = 1;
        tree.n_points += 1;
        for (int axis = 0; axis < tree.n_dimensions; ++axis) {
            cell.barycenter[axis] = point[axis];
        }
        cell.point_index = point_index;
        return cell_id;
    }
    if (!cell.is_leaf) {
        const int64_t count = cell.cumulative_size;
        for (int axis = 0; axis < tree.n_dimensions; ++axis) {
            cell.barycenter[axis] = (static_cast<float>(count) * cell.barycenter[axis] + point[axis]) /
                                    static_cast<float>(count + 1);
        }
        cell.cumulative_size += 1;
        const int64_t selected = select_quad_child(tree, point, cell);
        if (selected == -1) {
            tree.n_points += 1;
            return insert_quad_child(tree, point, cell_id, point_index, 1);
        }
        return insert_quad_point(tree, point, point_index, selected);
    }
    if (quad_duplicate(tree, point, cell.barycenter)) {
        cell.cumulative_size += 1;
        tree.n_points += 1;
        return cell_id;
    }
    float previous[3] = {};
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        previous[axis] = cell.barycenter[axis];
    }
    const int64_t previous_index = cell.point_index;
    const int64_t previous_size = cell.cumulative_size;
    insert_quad_child(tree, previous, cell_id, previous_index, previous_size);
    return insert_quad_point(tree, point, point_index, cell_id);
}

void build_quad_tree(QuadTree& tree, const std::vector<float>& position, int n_samples) {
    tree.n_children = 1 << tree.n_dimensions;
    tree.cells.assign(100, QuadCell{});
    tree.cell_count = 0;
    tree.n_points = 0;
    float minimum[3] = {};
    float maximum[3] = {};
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        minimum[axis] = position[static_cast<size_t>(axis)];
        maximum[axis] = position[static_cast<size_t>(axis)];
    }
    for (int row = 0; row < n_samples; ++row) {
        for (int axis = 0; axis < tree.n_dimensions; ++axis) {
            const float value = position[static_cast<size_t>(row * tree.n_dimensions + axis)];
            minimum[axis] = std::min(minimum[axis], value);
            maximum[axis] = std::max(maximum[axis], value);
        }
    }
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        const double high = static_cast<double>(maximum[axis]);
        const double sign = high > 0.0 ? 1.0 : (high < 0.0 ? -1.0 : 0.0);
        maximum[axis] = static_cast<float>(std::max(high * (1.0 + 1e-3 * sign), high + 1e-3));
    }
    QuadCell& root = tree.cells[0];
    init_quad_cell(root, -1, 0, tree.n_children);
    for (int axis = 0; axis < tree.n_dimensions; ++axis) {
        root.min_bounds[axis] = minimum[axis];
        root.max_bounds[axis] = maximum[axis];
        root.center[axis] = (maximum[axis] + minimum[axis]) / 2.0f;
        const float width = maximum[axis] - minimum[axis];
        root.squared_max_width = std::max(root.squared_max_width, width * width);
    }
    root.cell_id = 0;
    tree.cell_count = 1;
    for (int row = 0; row < n_samples; ++row) {
        float point[3] = {};
        for (int axis = 0; axis < tree.n_dimensions; ++axis) {
            point[axis] = position[static_cast<size_t>(row * tree.n_dimensions + axis)];
        }
        insert_quad_point(tree, point, row, 0);
    }
}

long summarize_quad_tree(const QuadTree& tree, const float* point, std::vector<float>& summary, float squared_theta,
                         int64_t cell_id, long index) {
    const QuadCell& cell = tree.cells[static_cast<size_t>(cell_id)];
    const int dimensions = tree.n_dimensions;
    const long distance_index = index + dimensions;
    if (static_cast<size_t>(distance_index + 2) > summary.size()) {
        summary.resize(static_cast<size_t>(distance_index + 2));
    }
    summary[static_cast<size_t>(distance_index)] = 0.0f;
    bool duplicate = true;
    for (int axis = 0; axis < dimensions; ++axis) {
        const float delta = point[axis] - cell.barycenter[axis];
        summary[static_cast<size_t>(index + axis)] = delta;
        summary[static_cast<size_t>(distance_index)] += delta * delta;
        duplicate = duplicate && std::fabs(delta) <= 1e-6f;
    }
    if (duplicate && cell.is_leaf) {
        return index;
    }
    const float distance = summary[static_cast<size_t>(distance_index)];
    if (cell.is_leaf || (cell.squared_max_width / distance) < squared_theta) {
        summary[static_cast<size_t>(distance_index + 1)] = static_cast<float>(cell.cumulative_size);
        return index + dimensions + 2;
    }
    for (int child = 0; child < tree.n_children; ++child) {
        const int64_t child_id = cell.children[child];
        if (child_id != -1) {
            index = summarize_quad_tree(tree, point, summary, squared_theta, child_id, index);
        }
    }
    return index;
}

struct NeighborJoint {
    std::vector<double> values;
    std::vector<int> indices;
    std::vector<int> indptr;
};

NeighborJoint neighbor_joint(const MatrixXd& X, double perplexity) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const int n_neighbors = std::min(n_samples - 1, static_cast<int>(3.0 * perplexity + 1.0));
    const int fetched = n_neighbors + 1;
    std::vector<float> squared(static_cast<size_t>(n_samples * n_neighbors));
    std::vector<int> neighbor_index(static_cast<size_t>(n_samples * n_neighbors));
    for (int row = 0; row < n_samples; ++row) {
        std::vector<std::pair<double, int>> distances;
        distances.reserve(static_cast<size_t>(n_samples));
        for (int other = 0; other < n_samples; ++other) {
            double accum = 0.0;
            for (int feature = 0; feature < n_features; ++feature) {
                const double delta = X(row, feature) - X(other, feature);
                accum += delta * delta;
            }
            distances.emplace_back(std::sqrt(accum), other);
        }
        std::partial_sort(distances.begin(), distances.begin() + fetched, distances.end(),
                          [](const std::pair<double, int>& left, const std::pair<double, int>& right) {
                              return left.first < right.first;
                          });
        std::vector<std::pair<double, int>> kept;
        kept.reserve(static_cast<size_t>(n_neighbors));
        bool dropped_self = false;
        for (int neighbor = 0; neighbor < fetched; ++neighbor) {
            if (!dropped_self && distances[static_cast<size_t>(neighbor)].second == row) {
                dropped_self = true;
                continue;
            }
            kept.push_back(distances[static_cast<size_t>(neighbor)]);
        }
        if (!dropped_self) {
            kept.erase(kept.begin());
        }
        std::sort(kept.begin(), kept.end(),
                  [](const std::pair<double, int>& left, const std::pair<double, int>& right) {
                      return left.second < right.second;
                  });
        for (int neighbor = 0; neighbor < n_neighbors; ++neighbor) {
            const double euclidean = kept[static_cast<size_t>(neighbor)].first;
            squared[static_cast<size_t>(row * n_neighbors + neighbor)] = static_cast<float>(euclidean * euclidean);
            neighbor_index[static_cast<size_t>(row * n_neighbors + neighbor)] = kept[static_cast<size_t>(neighbor)].second;
        }
    }

    const double desired_entropy = std::log(perplexity);
    std::vector<double> conditional(squared.size(), 0.0);
    for (int row = 0; row < n_samples; ++row) {
        double beta_min = -std::numeric_limits<double>::infinity();
        double beta_max = std::numeric_limits<double>::infinity();
        double beta = 1.0;
        for (int step = 0; step < 100; ++step) {
            double sum_probabilities = 0.0;
            for (int neighbor = 0; neighbor < n_neighbors; ++neighbor) {
                const double probability = std::exp(
                    -static_cast<double>(squared[static_cast<size_t>(row * n_neighbors + neighbor)]) * beta);
                conditional[static_cast<size_t>(row * n_neighbors + neighbor)] = probability;
                sum_probabilities += probability;
            }
            if (sum_probabilities == 0.0) {
                sum_probabilities = 1e-8;
            }
            double sum_distance = 0.0;
            for (int neighbor = 0; neighbor < n_neighbors; ++neighbor) {
                conditional[static_cast<size_t>(row * n_neighbors + neighbor)] /= sum_probabilities;
                sum_distance += static_cast<double>(squared[static_cast<size_t>(row * n_neighbors + neighbor)]) *
                                conditional[static_cast<size_t>(row * n_neighbors + neighbor)];
            }
            const double entropy = std::log(sum_probabilities) + beta * sum_distance;
            const double entropy_diff = entropy - desired_entropy;
            if (std::abs(entropy_diff) <= 1e-5) {
                break;
            }
            if (entropy_diff > 0.0) {
                beta_min = beta;
                beta = std::isinf(beta_max) ? beta * 2.0 : (beta + beta_max) / 2.0;
            } else {
                beta_max = beta;
                beta = std::isinf(beta_min) ? beta / 2.0 : (beta + beta_min) / 2.0;
            }
        }
    }

    std::vector<std::map<int, double>> rows(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        for (int neighbor = 0; neighbor < n_neighbors; ++neighbor) {
            const int other = neighbor_index[static_cast<size_t>(row * n_neighbors + neighbor)];
            const double probability = conditional[static_cast<size_t>(row * n_neighbors + neighbor)];
            rows[static_cast<size_t>(row)][other] += probability;
            rows[static_cast<size_t>(other)][row] += probability;
        }
    }
    double sum_joint = 0.0;
    for (const std::map<int, double>& row : rows) {
        for (const auto& entry : row) {
            sum_joint += entry.second;
        }
    }
    sum_joint = std::max(sum_joint, std::numeric_limits<double>::epsilon());
    NeighborJoint joint;
    joint.indptr.push_back(0);
    for (int row = 0; row < n_samples; ++row) {
        for (const auto& entry : rows[static_cast<size_t>(row)]) {
            joint.indices.push_back(entry.first);
            joint.values.push_back(entry.second / sum_joint);
        }
        joint.indptr.push_back(static_cast<int>(joint.values.size()));
    }
    return joint;
}

float barnes_hut_gradient(const std::vector<float>& position, const NeighborJoint& joint, int n_samples, int width,
                          double degrees, float theta, bool compute_error, std::vector<float>& gradient) {
    QuadTree tree;
    tree.n_dimensions = width;
    build_quad_tree(tree, position, n_samples);
    const int offset = width + 2;
    const float float_degrees = static_cast<float>(degrees);
    const float exponent = static_cast<float>((degrees + 1.0) / 2.0);
    const float squared_theta = theta * theta;
    double sum_q = 0.0;
    std::vector<float> negative(static_cast<size_t>(n_samples * width), 0.0f);
    std::vector<float> summary;
    summary.reserve(static_cast<size_t>(n_samples * offset));
    for (int row = 0; row < n_samples; ++row) {
        float query[3] = {};
        for (int axis = 0; axis < width; ++axis) {
            query[axis] = position[static_cast<size_t>(row * width + axis)];
        }
        const long written = summarize_quad_tree(tree, query, summary, squared_theta, 0, 0);
        const long groups = written / offset;
        float force[3] = {};
        for (long group = 0; group < groups; ++group) {
            const float* record = summary.data() + group * offset;
            const float distance = record[width];
            const float size = record[width + 1];
            float attraction = float_degrees / (float_degrees + distance);
            if (degrees != 1.0) {
                attraction = std::pow(attraction, exponent);
            }
            sum_q += static_cast<double>(size * attraction);
            const float weight = size * attraction * attraction;
            for (int axis = 0; axis < width; ++axis) {
                force[axis] += weight * record[axis];
            }
        }
        for (int axis = 0; axis < width; ++axis) {
            negative[static_cast<size_t>(row * width + axis)] = force[axis];
        }
    }
    sum_q = std::max(sum_q, std::numeric_limits<double>::epsilon());

    const float tiny = std::numeric_limits<float>::min();
    float error = 0.0f;
    std::vector<float> positive(static_cast<size_t>(n_samples * width), 0.0f);
    for (int row = 0; row < n_samples; ++row) {
        for (int cursor = joint.indptr[static_cast<size_t>(row)]; cursor < joint.indptr[static_cast<size_t>(row + 1)];
             ++cursor) {
            const int other = joint.indices[static_cast<size_t>(cursor)];
            const float probability = static_cast<float>(joint.values[static_cast<size_t>(cursor)]);
            float delta[3] = {};
            float distance = 0.0f;
            for (int axis = 0; axis < width; ++axis) {
                delta[axis] = position[static_cast<size_t>(row * width + axis)] -
                              position[static_cast<size_t>(other * width + axis)];
                distance += delta[axis] * delta[axis];
            }
            float affinity = float_degrees / (float_degrees + distance);
            if (degrees != 1.0) {
                affinity = std::pow(affinity, exponent);
            }
            const float weighted = probability * affinity;
            if (compute_error) {
                const float normalized = static_cast<float>(static_cast<double>(affinity) / sum_q);
                const double numerator = std::max(probability, tiny);
                const double denominator = std::max(normalized, tiny);
                error += static_cast<float>(static_cast<double>(probability) * std::log(numerator / denominator));
            }
            for (int axis = 0; axis < width; ++axis) {
                positive[static_cast<size_t>(row * width + axis)] += weighted * delta[axis];
            }
        }
    }
    const float scale = static_cast<float>(2.0 * (degrees + 1.0) / degrees);
    for (int row = 0; row < n_samples; ++row) {
        for (int axis = 0; axis < width; ++axis) {
            const size_t index = static_cast<size_t>(row * width + axis);
            const float force = positive[index] - static_cast<float>(static_cast<double>(negative[index]) / sum_q);
            gradient[index] = force * scale;
        }
    }
    return error;
}

}  // namespace

void TSNE::barnes_hut_descent(const MatrixXd& X) {
    const int n_samples = static_cast<int>(X.rows());
    const int width = n_components_;
    const double degrees = std::max(width - 1, 1);
    const float theta = static_cast<float>(angle_);
    NeighborJoint joint = neighbor_joint(X, perplexity_);
    std::vector<float> position(static_cast<size_t>(n_samples * width));
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < width; ++component) {
            position[static_cast<size_t>(row * width + component)] = static_cast<float>(embedding_(row, component));
        }
    }
    auto descend = [&](int start, int stop, double momentum, int patience) {
        std::vector<double> update(position.size(), 0.0);
        std::vector<float> gains(position.size(), 1.0f);
        double best_error = std::numeric_limits<double>::max();
        int best_iter = start;
        int last = start;
        for (int iteration = start; iteration < stop; ++iteration) {
            last = iteration;
            const bool check = ((iteration + 1) % 50 == 0) || iteration == stop - 1;
            std::vector<float> gradient(position.size(), 0.0f);
            const float error = barnes_hut_gradient(position, joint, n_samples, width, degrees, theta, check, gradient);
            double gradient_norm = 0.0;
            for (size_t index = 0; index < gradient.size(); ++index) {
                float gain = gains[index];
                if (update[index] * gradient[index] < 0.0) {
                    gain += 0.2f;
                } else {
                    gain *= 0.8f;
                }
                gain = std::max(gain, 0.01f);
                gains[index] = gain;
                const float gained = gradient[index] * gain;
                update[index] = momentum * update[index] - learning_rate_ * static_cast<double>(gained);
                position[index] = static_cast<float>(static_cast<double>(position[index]) + update[index]);
                gradient_norm += static_cast<double>(gained) * static_cast<double>(gained);
            }
            if (!check) {
                continue;
            }
            gradient_norm = std::sqrt(gradient_norm);
            if (static_cast<double>(error) < best_error) {
                best_error = static_cast<double>(error);
                best_iter = iteration;
            } else if (iteration - best_iter > patience) {
                return iteration;
            }
            if (gradient_norm <= 1e-7) {
                return iteration;
            }
        }
        return last;
    };
    for (double& probability : joint.values) {
        probability *= early_exaggeration_;
    }
    const int explored = descend(0, std::min(max_iter_, 250), 0.5, 250);
    for (double& probability : joint.values) {
        probability /= early_exaggeration_;
    }
    const int remaining = max_iter_ - 250;
    if (explored < 250 || remaining > 0) {
        descend(explored + 1, max_iter_, 0.8, 300);
    }
    for (int row = 0; row < n_samples; ++row) {
        for (int component = 0; component < width; ++component) {
            embedding_(row, component) = static_cast<double>(position[static_cast<size_t>(row * width + component)]);
        }
    }
}

Params TSNE::get_params() const {
    return {
        {"n_components", std::to_string(n_components_)},
        {"perplexity", std::to_string(perplexity_)},
        {"early_exaggeration", std::to_string(early_exaggeration_)},
        {"learning_rate", std::to_string(learning_rate_)},
        {"max_iter", std::to_string(max_iter_)},
        {"random_state", std::to_string(random_state_)},
        {"method", method_},
        {"angle", std::to_string(angle_)}
    };
}

Estimator& TSNE::set_params(const Params& params) {
    if (params.count("n_components")) n_components_ = std::stoi(params.at("n_components"));
    if (params.count("perplexity")) perplexity_ = std::stod(params.at("perplexity"));
    if (params.count("early_exaggeration")) early_exaggeration_ = std::stod(params.at("early_exaggeration"));
    if (params.count("learning_rate")) learning_rate_ = std::stod(params.at("learning_rate"));
    if (params.count("max_iter")) max_iter_ = std::stoi(params.at("max_iter"));
    if (params.count("random_state")) random_state_ = std::stoi(params.at("random_state"));
    if (params.count("method")) method_ = params.at("method");
    if (params.count("angle")) angle_ = std::stod(params.at("angle"));
    return *this;
}

} // namespace decomposition
} // namespace ingenuityml
