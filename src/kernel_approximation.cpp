#include "ingenuityml/kernel_approximation.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ingenuityml {
namespace kernel_approximation {

namespace {

constexpr double kPi = 3.14159265358979323846;

class NumpyStream {
public:
    explicit NumpyStream(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    uint32_t randint(uint32_t high) {
        if (high <= 1) {
            return 0;
        }
        const uint32_t maximum = high - 1;
        uint32_t mask = maximum;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        uint32_t draw = 0;
        do {
            draw = next() & mask;
        } while (draw > maximum);
        return draw;
    }

    double random() {
        const double high = static_cast<double>(next() >> 5) * 67108864.0;
        const double low = static_cast<double>(next() >> 6);
        return (high + low) / 9007199254740992.0;
    }

    double uniform(double low, double high) {
        return low + (high - low) * random();
    }

    double standard_normal() {
        if (has_gauss_) {
            has_gauss_ = false;
            return cached_gauss_;
        }
        double x1 = 0.0;
        double x2 = 0.0;
        double radius = 0.0;
        do {
            x1 = 2.0 * random() - 1.0;
            x2 = 2.0 * random() - 1.0;
            radius = x1 * x1 + x2 * x2;
        } while (radius >= 1.0 || radius == 0.0);
        const double factor = std::sqrt(-2.0 * std::log(radius) / radius);
        cached_gauss_ = factor * x1;
        has_gauss_ = true;
        return factor * x2;
    }

private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;
    bool has_gauss_ = false;
    double cached_gauss_ = 0.0;

    void twist() {
        for (int index = 0; index < 227; ++index) {
            const uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                                   (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index + 397)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        for (int index = 227; index < 623; ++index) {
            const uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                                   (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index - 227)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        const uint32_t mixed = (key_[623] & 0x80000000u) | (key_[0] & 0x7fffffffu);
        key_[623] = key_[396] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        position_ = 0;
    }

    uint32_t next() {
        if (position_ == 624) {
            twist();
        }
        uint32_t value = key_[static_cast<size_t>(position_++)];
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680u;
        value ^= (value << 15) & 0xefc60000u;
        value ^= value >> 18;
        return value;
    }
};

void numpy_shuffle(std::vector<int>& values, NumpyStream& rng) {
    for (int index = static_cast<int>(values.size()) - 1; index > 0; --index) {
        const int swap_with = static_cast<int>(rng.randint(static_cast<uint32_t>(index + 1)));
        std::swap(values[static_cast<size_t>(index)], values[static_cast<size_t>(swap_with)]);
    }
}

std::vector<std::complex<double>> forward_fft(const std::vector<double>& values) {
    const int width = static_cast<int>(values.size());
    std::vector<std::complex<double>> spectrum(static_cast<size_t>(width));
    for (int bin = 0; bin < width; ++bin) {
        std::complex<double> sum = 0.0;
        for (int time = 0; time < width; ++time) {
            double angle = -2.0 * kPi * bin * time / width;
            sum += values[static_cast<size_t>(time)] * std::complex<double>(std::cos(angle), std::sin(angle));
        }
        spectrum[static_cast<size_t>(bin)] = sum;
    }
    return spectrum;
}

std::vector<double> inverse_fft_real(const std::vector<std::complex<double>>& spectrum) {
    const int width = static_cast<int>(spectrum.size());
    std::vector<double> values(static_cast<size_t>(width));
    for (int time = 0; time < width; ++time) {
        std::complex<double> sum = 0.0;
        for (int bin = 0; bin < width; ++bin) {
            double angle = 2.0 * kPi * bin * time / width;
            sum += spectrum[static_cast<size_t>(bin)] * std::complex<double>(std::cos(angle), std::sin(angle));
        }
        values[static_cast<size_t>(time)] = sum.real() / static_cast<double>(width);
    }
    return values;
}

} // namespace

AdditiveChi2Sampler::AdditiveChi2Sampler(int sample_steps, double sample_interval)
    : sample_steps_(sample_steps), sample_interval_(sample_interval) {
    if (sample_steps_ < 1) {
        throw std::invalid_argument("sample_steps must be at least 1");
    }
}

Estimator& AdditiveChi2Sampler::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if ((X.array() < 0.0).any()) {
        throw std::invalid_argument("AdditiveChi2Sampler requires non-negative features");
    }
    if (sample_interval_ <= 0.0 && sample_steps_ > 3) {
        throw std::invalid_argument("sample_interval is required when sample_steps is greater than 3");
    }
    n_features_ = static_cast<int>(X.cols());
    fitted_ = true;
    return *this;
}

MatrixXd AdditiveChi2Sampler::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("AdditiveChi2Sampler must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X has a different number of features than the fitted sampler");
    }
    if ((X.array() < 0.0).any()) {
        throw std::invalid_argument("AdditiveChi2Sampler requires non-negative features");
    }
    double interval = sample_interval_;
    if (interval <= 0.0) {
        if (sample_steps_ == 1) {
            interval = 0.8;
        } else if (sample_steps_ == 2) {
            interval = 0.5;
        } else {
            interval = 0.4;
        }
    }
    const int blocks = 2 * sample_steps_ - 1;
    MatrixXd mapped = MatrixXd::Zero(X.rows(), n_features_ * blocks);
    for (int row = 0; row < X.rows(); ++row) {
        for (int feature = 0; feature < n_features_; ++feature) {
            double value = X(row, feature);
            if (value == 0.0) {
                continue;
            }
            mapped(row, feature) = std::sqrt(value * interval);
            double log_step = interval * std::log(value);
            double step = 2.0 * value * interval;
            for (int harmonic = 1; harmonic < sample_steps_; ++harmonic) {
                double factor = std::sqrt(step / std::cosh(kPi * harmonic * interval));
                int cos_column = (2 * harmonic - 1) * n_features_ + feature;
                int sin_column = cos_column + n_features_;
                mapped(row, cos_column) = factor * std::cos(harmonic * log_step);
                mapped(row, sin_column) = factor * std::sin(harmonic * log_step);
            }
        }
    }
    return mapped;
}

MatrixXd AdditiveChi2Sampler::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("AdditiveChi2Sampler does not support inverse_transform");
}

MatrixXd AdditiveChi2Sampler::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params AdditiveChi2Sampler::get_params() const {
    return {{"sample_steps", std::to_string(sample_steps_)},
            {"sample_interval", std::to_string(sample_interval_)}};
}

Estimator& AdditiveChi2Sampler::set_params(const Params& params) {
    sample_steps_ = utils::get_param_int(params, "sample_steps", sample_steps_);
    sample_interval_ = utils::get_param_double(params, "sample_interval", sample_interval_);
    return *this;
}

RBFSampler::RBFSampler(double gamma, int n_components, int random_state)
    : gamma_(gamma), n_components_(n_components), random_state_(random_state) {
    if (n_components_ < 1) {
        throw std::invalid_argument("n_components must be at least 1");
    }
}

Estimator& RBFSampler::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    if (gamma_ < 0.0) {
        double mean = X.mean();
        double variance = (X.array() - mean).square().mean();
        gamma_used_ = variance == 0.0 ? 1.0 : 1.0 / (static_cast<double>(X.cols()) * variance);
    } else {
        gamma_used_ = gamma_;
    }
    NumpyStream rng(static_cast<uint32_t>(random_state_ < 0 ? 0 : random_state_));
    random_weights_.resize(X.cols(), n_components_);
    random_offset_.resize(n_components_);
    const double scale = std::sqrt(2.0 * gamma_used_);
    for (int row = 0; row < random_weights_.rows(); ++row) {
        for (int col = 0; col < random_weights_.cols(); ++col) {
            random_weights_(row, col) = scale * rng.standard_normal();
        }
    }
    for (int component = 0; component < n_components_; ++component) {
        random_offset_(component) = rng.uniform(0.0, 2.0 * kPi);
    }
    fitted_ = true;
    return *this;
}

void RBFSampler::set_fourier(const MatrixXd& weights, const VectorXd& offset) {
    if (weights.cols() != offset.size()) {
        throw std::invalid_argument("Fourier offset length must match the number of components");
    }
    random_weights_ = weights;
    random_offset_ = offset;
    n_components_ = static_cast<int>(weights.cols());
    fitted_ = true;
}

MatrixXd RBFSampler::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("RBFSampler must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != random_weights_.rows()) {
        throw std::invalid_argument("X has a different number of features than the fitted sampler");
    }
    MatrixXd projection = X * random_weights_;
    projection.rowwise() += random_offset_.transpose();
    projection = projection.array().cos().matrix();
    projection *= std::sqrt(2.0 / static_cast<double>(n_components_));
    return projection;
}

MatrixXd RBFSampler::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("RBFSampler does not support inverse_transform");
}

MatrixXd RBFSampler::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params RBFSampler::get_params() const {
    return {{"gamma", std::to_string(gamma_)},
            {"n_components", std::to_string(n_components_)},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& RBFSampler::set_params(const Params& params) {
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

SkewedChi2Sampler::SkewedChi2Sampler(double skewedness, int n_components, int random_state)
    : skewedness_(skewedness), n_components_(n_components), random_state_(random_state) {
    if (n_components_ < 1) {
        throw std::invalid_argument("n_components must be at least 1");
    }
}

Estimator& SkewedChi2Sampler::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    NumpyStream rng(static_cast<uint32_t>(random_state_ < 0 ? 0 : random_state_));
    random_weights_.resize(X.cols(), n_components_);
    random_offset_.resize(n_components_);
    for (int row = 0; row < random_weights_.rows(); ++row) {
        for (int col = 0; col < random_weights_.cols(); ++col) {
            const double draw = rng.uniform(0.0, 1.0);
            random_weights_(row, col) = (1.0 / kPi) * std::log(std::tan(kPi / 2.0 * draw));
        }
    }
    for (int component = 0; component < n_components_; ++component) {
        random_offset_(component) = rng.uniform(0.0, 2.0 * kPi);
    }
    fitted_ = true;
    return *this;
}

void SkewedChi2Sampler::set_fourier(const MatrixXd& weights, const VectorXd& offset) {
    if (weights.cols() != offset.size()) {
        throw std::invalid_argument("Fourier offset length must match the number of components");
    }
    random_weights_ = weights;
    random_offset_ = offset;
    n_components_ = static_cast<int>(weights.cols());
    fitted_ = true;
}

MatrixXd SkewedChi2Sampler::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("SkewedChi2Sampler must be fitted before transform");
    }
    validation::check_X(X);
    if ((X.array() <= -skewedness_).any()) {
        throw std::invalid_argument("X may not contain entries smaller than -skewedness");
    }
    if (X.cols() != random_weights_.rows()) {
        throw std::invalid_argument("X has a different number of features than the fitted sampler");
    }
    MatrixXd logged = (X.array() + skewedness_).log().matrix();
    MatrixXd projection = logged * random_weights_;
    projection.rowwise() += random_offset_.transpose();
    projection = projection.array().cos().matrix();
    projection *= std::sqrt(2.0) / std::sqrt(static_cast<double>(n_components_));
    return projection;
}

MatrixXd SkewedChi2Sampler::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("SkewedChi2Sampler does not support inverse_transform");
}

MatrixXd SkewedChi2Sampler::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params SkewedChi2Sampler::get_params() const {
    return {{"skewedness", std::to_string(skewedness_)},
            {"n_components", std::to_string(n_components_)},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& SkewedChi2Sampler::set_params(const Params& params) {
    skewedness_ = utils::get_param_double(params, "skewedness", skewedness_);
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

PolynomialCountSketch::PolynomialCountSketch(double gamma, int degree, double coef0, int n_components, int random_state)
    : gamma_(gamma), degree_(degree), coef0_(coef0), n_components_(n_components), random_state_(random_state) {
    if (degree_ < 1) {
        throw std::invalid_argument("degree must be at least 1");
    }
    if (n_components_ < 1) {
        throw std::invalid_argument("n_components must be at least 1");
    }
    if (gamma_ < 0.0) {
        throw std::invalid_argument("gamma must be non-negative");
    }
}

Estimator& PolynomialCountSketch::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    n_features_ = static_cast<int>(X.cols());
    int hashed_features = n_features_ + (coef0_ != 0.0 ? 1 : 0);
    NumpyStream rng(static_cast<uint32_t>(random_state_ < 0 ? 0 : random_state_));
    index_hash_.resize(degree_, hashed_features);
    bit_hash_.resize(degree_, hashed_features);
    for (int row = 0; row < degree_; ++row) {
        for (int col = 0; col < hashed_features; ++col) {
            index_hash_(row, col) = static_cast<double>(rng.randint(static_cast<uint32_t>(n_components_)));
        }
    }
    for (int row = 0; row < degree_; ++row) {
        for (int col = 0; col < hashed_features; ++col) {
            bit_hash_(row, col) = rng.randint(2) == 0 ? -1.0 : 1.0;
        }
    }
    fitted_ = true;
    return *this;
}

void PolynomialCountSketch::set_hashes(const MatrixXd& index_hash, const MatrixXd& bit_hash) {
    if (index_hash.rows() != bit_hash.rows() || index_hash.cols() != bit_hash.cols()) {
        throw std::invalid_argument("index and bit hashes must have the same shape");
    }
    if (index_hash.rows() < 1 || index_hash.cols() < 1) {
        throw std::invalid_argument("hashes must be non-empty");
    }
    index_hash_ = index_hash;
    bit_hash_ = bit_hash;
    degree_ = static_cast<int>(index_hash.rows());
    fitted_ = true;
}

MatrixXd PolynomialCountSketch::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("PolynomialCountSketch must be fitted before transform");
    }
    validation::check_X(X);
    MatrixXd features = std::sqrt(gamma_) * X;
    if (coef0_ != 0.0) {
        MatrixXd augmented(X.rows(), X.cols() + 1);
        augmented.leftCols(X.cols()) = features;
        augmented.col(X.cols()).setConstant(std::sqrt(coef0_));
        features = augmented;
    }
    if (features.cols() != index_hash_.cols()) {
        throw std::invalid_argument("Number of features does not match the fitted hash tables");
    }
    MatrixXd sketched(X.rows(), n_components_);
    for (int row = 0; row < features.rows(); ++row) {
        std::vector<std::complex<double>> product;
        for (int degree = 0; degree < degree_; ++degree) {
            std::vector<double> sketch(static_cast<size_t>(n_components_), 0.0);
            for (int feature = 0; feature < features.cols(); ++feature) {
                int bucket = static_cast<int>(std::lround(index_hash_(degree, feature)));
                if (bucket < 0 || bucket >= n_components_) {
                    throw std::invalid_argument("hash index is outside the sketch");
                }
                sketch[static_cast<size_t>(bucket)] += bit_hash_(degree, feature) * features(row, feature);
            }
            std::vector<std::complex<double>> spectrum = forward_fft(sketch);
            if (degree == 0) {
                product = std::move(spectrum);
            } else {
                for (int bin = 0; bin < n_components_; ++bin) {
                    product[static_cast<size_t>(bin)] *= spectrum[static_cast<size_t>(bin)];
                }
            }
        }
        std::vector<double> recovered = inverse_fft_real(product);
        for (int component = 0; component < n_components_; ++component) {
            sketched(row, component) = recovered[static_cast<size_t>(component)];
        }
    }
    return sketched;
}

MatrixXd PolynomialCountSketch::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("PolynomialCountSketch does not support inverse_transform");
}

MatrixXd PolynomialCountSketch::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params PolynomialCountSketch::get_params() const {
    return {{"gamma", std::to_string(gamma_)},
            {"degree", std::to_string(degree_)},
            {"coef0", std::to_string(coef0_)},
            {"n_components", std::to_string(n_components_)}};
}

Estimator& PolynomialCountSketch::set_params(const Params& params) {
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    degree_ = utils::get_param_int(params, "degree", degree_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    return *this;
}

Nystroem::Nystroem(const std::string& kernel, double gamma, double coef0, double degree, int n_components,
                   int random_state, const std::map<std::string, double>& kernel_params)
    : kernel_(kernel), gamma_(gamma), coef0_(coef0), degree_(degree), n_components_(n_components),
      random_state_(random_state), kernel_params_(kernel_params) {
    if (n_components_ < 1) {
        throw std::invalid_argument("n_components must be at least 1");
    }
    if (kernel_ != "rbf" && kernel_ != "linear" && kernel_ != "poly") {
        throw std::invalid_argument("Nystroem kernel must be rbf, linear, or poly");
    }
}

double Nystroem::gamma_for(int n_features) const {
    if (gamma_ >= 0.0) {
        return gamma_;
    }
    auto supplied = kernel_params_.find("gamma");
    if (supplied != kernel_params_.end()) {
        return supplied->second;
    }
    return 1.0 / static_cast<double>(n_features);
}

MatrixXd Nystroem::kernel_matrix(const MatrixXd& left, const MatrixXd& right) const {
    MatrixXd kernel(left.rows(), right.rows());
    for (int i = 0; i < left.rows(); ++i) {
        for (int j = 0; j < right.rows(); ++j) {
            if (kernel_ == "linear") {
                kernel(i, j) = left.row(i).dot(right.row(j));
            } else if (kernel_ == "poly") {
                kernel(i, j) = std::pow(gamma_used_ * left.row(i).dot(right.row(j)) + coef0_, degree_);
            } else {
                kernel(i, j) = std::exp(-gamma_used_ * (left.row(i) - right.row(j)).squaredNorm());
            }
        }
    }
    return kernel;
}

Estimator& Nystroem::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    gamma_used_ = gamma_for(static_cast<int>(X.cols()));
    int n_components = std::min(n_components_, static_cast<int>(X.rows()));
    std::vector<int> order(static_cast<size_t>(X.rows()));
    std::iota(order.begin(), order.end(), 0);
    if (random_state_ >= 0) {
        NumpyStream rng(static_cast<uint32_t>(random_state_));
        numpy_shuffle(order, rng);
    }
    components_.resize(n_components, X.cols());
    for (int component = 0; component < n_components; ++component) {
        components_.row(component) = X.row(order[static_cast<size_t>(component)]);
    }
    MatrixXd basis_kernel = kernel_matrix(components_, components_);
    Eigen::JacobiSVD<MatrixXd> svd(basis_kernel, Eigen::ComputeThinU | Eigen::ComputeThinV);
    VectorXd inv_sqrt = svd.singularValues().array().max(1e-12).sqrt().inverse().matrix();
    normalization_ = svd.matrixU() * inv_sqrt.asDiagonal() * svd.matrixV().transpose();
    fitted_ = true;
    return *this;
}

MatrixXd Nystroem::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Nystroem must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != components_.cols()) {
        throw std::invalid_argument("X has a different number of features than the fitted map");
    }
    return kernel_matrix(X, components_) * normalization_.transpose();
}

MatrixXd Nystroem::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("Nystroem does not support inverse_transform");
}

MatrixXd Nystroem::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params Nystroem::get_params() const {
    return {{"kernel", kernel_},
            {"gamma", std::to_string(gamma_)},
            {"coef0", std::to_string(coef0_)},
            {"degree", std::to_string(degree_)},
            {"n_components", std::to_string(n_components_)},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& Nystroem::set_params(const Params& params) {
    kernel_ = utils::get_param_string(params, "kernel", kernel_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    degree_ = utils::get_param_double(params, "degree", degree_);
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace kernel_approximation
} // namespace ingenuityml
