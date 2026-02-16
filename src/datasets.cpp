#include "ingenuityml/datasets.hpp"
#include "ingenuityml/dataset_tables.hpp"

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <pwd.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace ingenuityml {
namespace datasets {

namespace {

constexpr double kPi = 3.14159265358979323846;

class NumpyRandomState {
private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;
    struct BinomialCache {
        bool has = false;
        int64_t nsave = 0;
        double psave = 0.0;
        double r = 0.0;
        double q = 0.0;
        double fm = 0.0;
        double p1 = 0.0;
        double xm = 0.0;
        double xl = 0.0;
        double xr = 0.0;
        double c = 0.0;
        double laml = 0.0;
        double lamr = 0.0;
        double p2 = 0.0;
        double p3 = 0.0;
        double p4 = 0.0;
        int64_t m = 0;
    };

    bool has_gauss_ = false;
    double cached_gauss_ = 0.0;
    BinomialCache binomial_{};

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

public:
    explicit NumpyRandomState(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    double random() {
        const uint32_t high = next() >> 5;
        const uint32_t low = next() >> 6;
        return (static_cast<double>(high) * 67108864.0 + static_cast<double>(low)) / 9007199254740992.0;
    }

    double uniform(double low, double high) { return low + (high - low) * random(); }

    double standard_normal() {
        if (has_gauss_) {
            has_gauss_ = false;
            const double cached = cached_gauss_;
            cached_gauss_ = 0.0;
            return cached;
        }
        double radius = 0.0;
        double x1 = 0.0;
        double x2 = 0.0;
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

    void shuffle(std::vector<int>& values) {
        for (int index = static_cast<int>(values.size()) - 1; index > 0; --index) {
            const int other = static_cast<int>(randint(static_cast<uint32_t>(index + 1)));
            std::swap(values[static_cast<size_t>(index)], values[static_cast<size_t>(other)]);
        }
    }

    MatrixXd uniform_matrix(int rows, int cols, double low, double high) {
        MatrixXd values(rows, cols);
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                values(row, col) = uniform(low, high);
            }
        }
        return values;
    }

    MatrixXd standard_normal_matrix(int rows, int cols) {
        MatrixXd values(rows, cols);
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                values(row, col) = standard_normal();
            }
        }
        return values;
    }

    VectorXd standard_normal_vector(int length) {
        VectorXd values(length);
        for (int index = 0; index < length; ++index) {
            values(index) = standard_normal();
        }
        return values;
    }

    int64_t binomial_inversion(int64_t n, double probability) {
        double q = 0.0;
        double qn = 0.0;
        double np = 0.0;
        int64_t bound = 0;
        if (!binomial_.has || binomial_.nsave != n || binomial_.psave != probability) {
            binomial_.nsave = n;
            binomial_.psave = probability;
            binomial_.has = true;
            q = 1.0 - probability;
            qn = std::exp(static_cast<double>(n) * std::log(q));
            np = static_cast<double>(n) * probability;
            bound = std::min(n, static_cast<int64_t>(np + 10.0 * std::sqrt(np * q + 1.0)));
            binomial_.q = q;
            binomial_.r = qn;
            binomial_.c = np;
            binomial_.m = bound;
        } else {
            q = binomial_.q;
            qn = binomial_.r;
            np = binomial_.c;
            bound = binomial_.m;
        }
        int64_t draw = 0;
        double px = qn;
        double uniform = random();
        while (uniform > px) {
            ++draw;
            if (draw > bound) {
                draw = 0;
                px = qn;
                uniform = random();
            } else {
                uniform -= px;
                px = ((static_cast<double>(n - draw + 1) * probability * px) / (static_cast<double>(draw) * q));
            }
        }
        return draw;
    }

    int64_t binomial_btpe(int64_t n, double probability) {
        double r = 0.0;
        double q = 0.0;
        double fm = 0.0;
        double p1 = 0.0;
        double xm = 0.0;
        double xl = 0.0;
        double xr = 0.0;
        double c = 0.0;
        double laml = 0.0;
        double lamr = 0.0;
        double p2 = 0.0;
        double p3 = 0.0;
        double p4 = 0.0;
        int64_t m = 0;
        if (!binomial_.has || binomial_.nsave != n || binomial_.psave != probability) {
            binomial_.nsave = n;
            binomial_.psave = probability;
            binomial_.has = true;
            r = std::min(probability, 1.0 - probability);
            q = 1.0 - r;
            fm = static_cast<double>(n) * r + r;
            m = static_cast<int64_t>(std::floor(fm));
            p1 = std::floor(2.195 * std::sqrt(static_cast<double>(n) * r * q) - 4.6 * q) + 0.5;
            xm = static_cast<double>(m) + 0.5;
            xl = xm - p1;
            xr = xm + p1;
            c = 0.134 + 20.5 / (15.3 + static_cast<double>(m));
            double slope = (fm - xl) / (fm - xl * r);
            laml = slope * (1.0 + slope / 2.0);
            slope = (xr - fm) / (xr * q);
            lamr = slope * (1.0 + slope / 2.0);
            p2 = p1 * (1.0 + 2.0 * c);
            p3 = p2 + c / laml;
            p4 = p3 + c / lamr;
            binomial_.r = r;
            binomial_.q = q;
            binomial_.fm = fm;
            binomial_.m = m;
            binomial_.p1 = p1;
            binomial_.xm = xm;
            binomial_.xl = xl;
            binomial_.xr = xr;
            binomial_.c = c;
            binomial_.laml = laml;
            binomial_.lamr = lamr;
            binomial_.p2 = p2;
            binomial_.p3 = p3;
            binomial_.p4 = p4;
        } else {
            r = binomial_.r;
            q = binomial_.q;
            fm = binomial_.fm;
            m = binomial_.m;
            p1 = binomial_.p1;
            xm = binomial_.xm;
            xl = binomial_.xl;
            xr = binomial_.xr;
            c = binomial_.c;
            laml = binomial_.laml;
            lamr = binomial_.lamr;
            p2 = binomial_.p2;
            p3 = binomial_.p3;
            p4 = binomial_.p4;
        }
        const double nrq = static_cast<double>(n) * r * q;
        for (;;) {
            const double u = random() * p4;
            double v = random();
            int64_t y = 0;
            if (u <= p1) {
                y = static_cast<int64_t>(std::floor(xm - p1 * v + u));
            } else if (u <= p2) {
                const double x = xl + (u - p1) / c;
                v = v * c + 1.0 - std::fabs(static_cast<double>(m) - x + 0.5) / p1;
                if (v > 1.0) {
                    continue;
                }
                y = static_cast<int64_t>(std::floor(x));
                if (!btpe_accept(n, r, q, m, xm, nrq, y, v)) {
                    continue;
                }
            } else if (u <= p3) {
                y = static_cast<int64_t>(std::floor(xl + std::log(v) / laml));
                if (y < 0 || v == 0.0) {
                    continue;
                }
                v = v * (u - p2) * laml;
                if (!btpe_accept(n, r, q, m, xm, nrq, y, v)) {
                    continue;
                }
            } else {
                y = static_cast<int64_t>(std::floor(xr - std::log(v) / lamr));
                if (y > n || v == 0.0) {
                    continue;
                }
                v = v * (u - p3) * lamr;
                if (!btpe_accept(n, r, q, m, xm, nrq, y, v)) {
                    continue;
                }
            }
            if (probability > 0.5) {
                y = n - y;
            }
            return y;
        }
    }

    static bool btpe_accept(int64_t n, double r, double q, int64_t m, double xm, double nrq, int64_t y, double v) {
        const int64_t k = std::llabs(y - m);
        if (!(k > 20 && static_cast<double>(k) < (nrq / 2.0 - 1.0))) {
            const double s = r / q;
            const double a = s * static_cast<double>(n + 1);
            double series = 1.0;
            if (m < y) {
                for (int64_t index = m + 1; index <= y; ++index) {
                    series *= (a / static_cast<double>(index) - s);
                }
            } else if (m > y) {
                for (int64_t index = y + 1; index <= m; ++index) {
                    series /= (a / static_cast<double>(index) - s);
                }
            }
            return !(v > series);
        }
        const double rho = (static_cast<double>(k) / nrq) *
                           ((static_cast<double>(k) * (static_cast<double>(k) / 3.0 + 0.625) + 0.16666666666666666) / nrq +
                            0.5);
        const double t = -static_cast<double>(k) * static_cast<double>(k) / (2.0 * nrq);
        const double log_v = std::log(v);
        if (log_v < (t - rho)) {
            return true;
        }
        if (log_v > (t + rho)) {
            return false;
        }
        const double x1 = static_cast<double>(y + 1);
        const double f1 = static_cast<double>(m + 1);
        const double z = static_cast<double>(n + 1 - m);
        const double w = static_cast<double>(n - y + 1);
        const auto stirling = [](double value) {
            const double square = value * value;
            return (13680.0 - (462.0 - (132.0 - (99.0 - 140.0 / square) / square) / square) / square) / value / 166320.0;
        };
        const double threshold = xm * std::log(f1 / x1) + (static_cast<double>(n - m) + 0.5) * std::log(z / w) +
                                 static_cast<double>(y - m) * std::log(w * r / (x1 * q)) + stirling(f1) + stirling(z) +
                                 stirling(x1) + stirling(w);
        return !(log_v > threshold);
    }

    int64_t binomial(double probability, int64_t n) {
        if (probability <= 0.5) {
            if (probability * static_cast<double>(n) <= 30.0) {
                return binomial_inversion(n, probability);
            }
            return binomial_btpe(n, probability);
        }
        const double complement = 1.0 - probability;
        if (complement * static_cast<double>(n) <= 30.0) {
            return n - binomial_inversion(n, complement);
        }
        return n - binomial_btpe(n, complement);
    }

    std::vector<int> multinomial(int trials, const std::vector<double>& probabilities) {
        std::vector<int> counts(probabilities.size(), 0);
        double remaining_probability = 1.0;
        int64_t remaining = trials;
        for (size_t index = 0; index + 1 < probabilities.size(); ++index) {
            counts[index] = static_cast<int>(binomial(probabilities[index] / remaining_probability, remaining));
            remaining -= counts[index];
            if (remaining <= 0) {
                break;
            }
            remaining_probability -= probabilities[index];
        }
        if (remaining > 0 && !counts.empty()) {
            counts.back() = static_cast<int>(remaining);
        }
        return counts;
    }

    static double log_gamma(double x) {
        static const double coefficients[10] = {
            8.333333333333333e-02,  -2.777777777777778e-03, 7.936507936507937e-04, -5.952380952380952e-04,
            8.417508417508418e-04,  -1.917526917526918e-03, 6.410256410256410e-03, -2.955065359477124e-02,
            1.796443723688307e-01,  -1.39243221690590e+00};
        if (x == 1.0 || x == 2.0) {
            return 0.0;
        }
        const int64_t steps = x < 7.0 ? static_cast<int64_t>(7.0 - x) : 0;
        double shifted = x + static_cast<double>(steps);
        const double inverse_square = (1.0 / shifted) * (1.0 / shifted);
        double series = coefficients[9];
        for (int index = 8; index >= 0; --index) {
            series = series * inverse_square + coefficients[index];
        }
        double value = series / shifted + 0.5 * 1.8378770664093453e+00 + (shifted - 0.5) * std::log(shifted) - shifted;
        if (x < 7.0) {
            for (int64_t step = 1; step <= steps; ++step) {
                value -= std::log(shifted - 1.0);
                shifted -= 1.0;
            }
        }
        return value;
    }

    int64_t poisson_mult(double lambda) {
        const double threshold = std::exp(-lambda);
        int64_t draw = 0;
        double product = 1.0;
        for (;;) {
            product *= random();
            if (product > threshold) {
                ++draw;
            } else {
                return draw;
            }
        }
    }

    int64_t poisson_ptrs(double lambda) {
        const double root = std::sqrt(lambda);
        const double log_lambda = std::log(lambda);
        const double b = 0.931 + 2.53 * root;
        const double a = -0.059 + 0.02483 * b;
        const double inverse_alpha = 1.1239 + 1.1328 / (b - 3.4);
        const double accept = 0.9277 - 3.6224 / (b - 2);
        for (;;) {
            const double centered = random() - 0.5;
            const double proposal = random();
            const double half_span = 0.5 - std::fabs(centered);
            const int64_t draw = static_cast<int64_t>(
                std::floor((2.0 * a / half_span + b) * centered + lambda + 0.43));
            if (half_span >= 0.07 && proposal <= accept) {
                return draw;
            }
            if (draw < 0 || (half_span < 0.013 && proposal > half_span)) {
                continue;
            }
            const double left = std::log(proposal) + std::log(inverse_alpha) -
                                std::log(a / (half_span * half_span) + b);
            const double right = -lambda + static_cast<double>(draw) * log_lambda -
                                 log_gamma(static_cast<double>(draw + 1));
            if (left <= right) {
                return draw;
            }
        }
    }

    int64_t poisson(double lambda) {
        if (lambda >= 10.0) {
            return poisson_ptrs(lambda);
        }
        if (lambda == 0.0) {
            return 0;
        }
        return poisson_mult(lambda);
    }
};

NumpyRandomState seeded(int random_state) {
    if (random_state < 0) {
        throw std::invalid_argument("random_state must be a non-negative NumPy RandomState seed");
    }
    return NumpyRandomState(static_cast<uint32_t>(random_state));
}

void require_positive(int value, const char* name) {
    if (value < 1) {
        throw std::invalid_argument(std::string(name) + " must be at least 1");
    }
}

std::vector<int> permutation(int count, NumpyRandomState& generator) {
    std::vector<int> order(static_cast<size_t>(count));
    std::iota(order.begin(), order.end(), 0);
    generator.shuffle(order);
    return order;
}

void permute_rows(MatrixXd& values, const std::vector<int>& order) {
    MatrixXd original = values;
    for (int row = 0; row < values.rows(); ++row) {
        values.row(row) = original.row(order[static_cast<size_t>(row)]);
    }
}

void permute_rows(VectorXd& values, const std::vector<int>& order) {
    VectorXd original = values;
    for (int row = 0; row < values.size(); ++row) {
        values(row) = original(order[static_cast<size_t>(row)]);
    }
}

std::vector<int> sample_without_replacement(int64_t population, int samples, NumpyRandomState& generator) {
    if (population < 0 || samples < 0 || static_cast<int64_t>(samples) > population) {
        throw std::invalid_argument("sample_without_replacement received an inconsistent population");
    }
    if (population > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("sample_without_replacement population is too large");
    }
    const double ratio = population == 0 ? 1.0 : static_cast<double>(samples) / static_cast<double>(population);
    if (ratio > 0.01 && ratio < 0.99) {
        std::vector<int> order = permutation(static_cast<int>(population), generator);
        order.resize(static_cast<size_t>(samples));
        return order;
    }
    if (ratio < 0.2) {
        std::unordered_set<int> selected;
        std::vector<int> chosen;
        chosen.reserve(static_cast<size_t>(samples));
        while (static_cast<int>(chosen.size()) < samples) {
            const int draw = static_cast<int>(generator.randint(static_cast<uint32_t>(population)));
            if (selected.insert(draw).second) {
                chosen.push_back(draw);
            }
        }
        return chosen;
    }
    std::vector<int> chosen(static_cast<size_t>(samples));
    std::iota(chosen.begin(), chosen.end(), 0);
    for (int64_t index = samples; index < population; ++index) {
        const uint32_t slot = generator.randint(static_cast<uint32_t>(index + 1));
        if (slot < static_cast<uint32_t>(samples)) {
            chosen[slot] = static_cast<int>(index);
        }
    }
    return chosen;
}

MatrixXd hypercube_bits(int samples, int dimensions, NumpyRandomState& generator) {
    if (dimensions > 30) {
        MatrixXd joined(samples, dimensions);
        for (int row = 0; row < samples; ++row) {
            for (int col = 0; col < dimensions - 30; ++col) {
                joined(row, col) = static_cast<double>(generator.randint(2));
            }
        }
        joined.rightCols(30) = hypercube_bits(samples, 30, generator);
        return joined;
    }
    const std::vector<int> chosen = sample_without_replacement(int64_t{1} << dimensions, samples, generator);
    MatrixXd bits(samples, dimensions);
    for (int row = 0; row < samples; ++row) {
        const int id = chosen[static_cast<size_t>(row)];
        for (int col = 0; col < dimensions; ++col) {
            const int shift = dimensions - 1 - col;
            bits(row, col) = static_cast<double>((id >> shift) & 1);
        }
    }
    return bits;
}

std::pair<MatrixXd, MatrixXd> table(const double* data, int rows, int cols, const double* target, int targets) {
    MatrixXd features(rows, cols);
    MatrixXd labels(rows, targets);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            features(row, col) = data[row * cols + col];
        }
        for (int col = 0; col < targets; ++col) {
            labels(row, col) = target[row * targets + col];
        }
    }
    return {features, labels};
}

} // namespace

std::pair<MatrixXd, MatrixXd> load_iris() {
    return table(tables::iris_data, tables::iris_rows, tables::iris_cols, tables::iris_target, tables::iris_targets);
}

std::pair<MatrixXd, MatrixXd> load_wine() {
    return table(tables::wine_data, tables::wine_rows, tables::wine_cols, tables::wine_target, tables::wine_targets);
}

std::pair<MatrixXd, MatrixXd> load_breast_cancer() {
    return table(tables::breast_cancer_data, tables::breast_cancer_rows, tables::breast_cancer_cols,
                 tables::breast_cancer_target, tables::breast_cancer_targets);
}

std::pair<MatrixXd, MatrixXd> load_diabetes() {
    return table(tables::diabetes_data, tables::diabetes_rows, tables::diabetes_cols, tables::diabetes_target,
                 tables::diabetes_targets);
}

std::pair<MatrixXd, MatrixXd> load_digits() {
    return table(tables::digits_data, tables::digits_rows, tables::digits_cols, tables::digits_target,
                 tables::digits_targets);
}

std::pair<MatrixXd, MatrixXd> load_linnerud() {
    return table(tables::linnerud_data, tables::linnerud_rows, tables::linnerud_cols, tables::linnerud_target,
                 tables::linnerud_targets);
}

std::pair<MatrixXd, VectorXd> make_circles(int n_samples, double factor) {
    if (n_samples < 2) {
        throw std::invalid_argument("n_samples must be at least 2");
    }
    if (factor < 0.0 || factor >= 1.0) {
        throw std::invalid_argument("factor must be in [0, 1)");
    }
    const int outer = n_samples / 2;
    const int inner = n_samples - outer;
    MatrixXd samples(n_samples, 2);
    VectorXd labels(n_samples);
    for (int index = 0; index < outer; ++index) {
        double angle = 2.0 * kPi * static_cast<double>(index) / static_cast<double>(outer);
        samples(index, 0) = std::cos(angle);
        samples(index, 1) = std::sin(angle);
        labels(index) = 0.0;
    }
    for (int index = 0; index < inner; ++index) {
        double angle = 2.0 * kPi * static_cast<double>(index) / static_cast<double>(inner);
        samples(outer + index, 0) = std::cos(angle) * factor;
        samples(outer + index, 1) = std::sin(angle) * factor;
        labels(outer + index) = 1.0;
    }
    return {samples, labels};
}

std::pair<MatrixXd, VectorXd> make_moons(int n_samples) {
    if (n_samples < 2) {
        throw std::invalid_argument("n_samples must be at least 2");
    }
    const int outer = n_samples / 2;
    const int inner = n_samples - outer;
    MatrixXd samples(n_samples, 2);
    VectorXd labels(n_samples);
    for (int index = 0; index < outer; ++index) {
        double angle = outer == 1 ? 0.0 : kPi * static_cast<double>(index) / static_cast<double>(outer - 1);
        samples(index, 0) = std::cos(angle);
        samples(index, 1) = std::sin(angle);
        labels(index) = 0.0;
    }
    for (int index = 0; index < inner; ++index) {
        double angle = inner == 1 ? 0.0 : kPi * static_cast<double>(index) / static_cast<double>(inner - 1);
        samples(outer + index, 0) = 1.0 - std::cos(angle);
        samples(outer + index, 1) = 1.0 - std::sin(angle) - 0.5;
        labels(outer + index) = 1.0;
    }
    return {samples, labels};
}

std::pair<MatrixXd, VectorXd> make_blobs(int n_samples, int n_features, int centers, double cluster_std,
                                         double center_min, double center_max, bool shuffle, int random_state) {
    require_positive(n_samples, "n_samples");
    require_positive(n_features, "n_features");
    require_positive(centers, "centers");
    if (!(cluster_std >= 0.0)) {
        throw std::invalid_argument("cluster_std must be non-negative");
    }
    if (!(center_min < center_max)) {
        throw std::invalid_argument("center box minimum must be below its maximum");
    }
    NumpyRandomState generator = seeded(random_state);
    const MatrixXd center_locations = generator.uniform_matrix(centers, n_features, center_min, center_max);
    std::vector<int> counts(static_cast<size_t>(centers), n_samples / centers);
    for (int index = 0; index < n_samples % centers; ++index) {
        ++counts[static_cast<size_t>(index)];
    }
    MatrixXd samples(n_samples, n_features);
    VectorXd labels(n_samples);
    int cursor = 0;
    for (int center = 0; center < centers; ++center) {
        for (int sample = 0; sample < counts[static_cast<size_t>(center)]; ++sample) {
            for (int feature = 0; feature < n_features; ++feature) {
                samples(cursor, feature) =
                    center_locations(center, feature) + cluster_std * generator.standard_normal();
            }
            labels(cursor) = static_cast<double>(center);
            ++cursor;
        }
    }
    if (shuffle) {
        const std::vector<int> order = permutation(n_samples, generator);
        permute_rows(samples, order);
        permute_rows(labels, order);
    }
    return {samples, labels};
}

std::pair<MatrixXd, VectorXd> make_friedman1(int n_samples, int n_features, double noise, int random_state) {
    require_positive(n_samples, "n_samples");
    if (n_features < 5) {
        throw std::invalid_argument("n_features must be at least 5");
    }
    if (!(noise >= 0.0)) {
        throw std::invalid_argument("noise must be non-negative");
    }
    NumpyRandomState generator = seeded(random_state);
    const MatrixXd samples = generator.uniform_matrix(n_samples, n_features, 0.0, 1.0);
    const VectorXd disturbance = generator.standard_normal_vector(n_samples);
    VectorXd target(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        target(row) = 10.0 * std::sin(kPi * samples(row, 0) * samples(row, 1)) +
                      20.0 * std::pow(samples(row, 2) - 0.5, 2.0) + 10.0 * samples(row, 3) + 5.0 * samples(row, 4) +
                      noise * disturbance(row);
    }
    return {samples, target};
}

std::pair<MatrixXd, VectorXd> friedman_features(int n_samples, NumpyRandomState& generator) {
    MatrixXd samples = generator.uniform_matrix(n_samples, 4, 0.0, 1.0);
    for (int row = 0; row < n_samples; ++row) {
        samples(row, 0) *= 100.0;
        samples(row, 1) *= 520.0 * kPi;
        samples(row, 1) += 40.0 * kPi;
        samples(row, 3) *= 10.0;
        samples(row, 3) += 1.0;
    }
    return {samples, VectorXd()};
}

std::pair<MatrixXd, VectorXd> make_friedman2(int n_samples, double noise, int random_state) {
    require_positive(n_samples, "n_samples");
    if (!(noise >= 0.0)) {
        throw std::invalid_argument("noise must be non-negative");
    }
    NumpyRandomState generator = seeded(random_state);
    MatrixXd samples = friedman_features(n_samples, generator).first;
    const VectorXd disturbance = generator.standard_normal_vector(n_samples);
    VectorXd target(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        const double interaction = samples(row, 1) * samples(row, 2) - 1.0 / (samples(row, 1) * samples(row, 3));
        target(row) = std::sqrt(samples(row, 0) * samples(row, 0) + interaction * interaction) + noise * disturbance(row);
    }
    return {samples, target};
}

std::pair<MatrixXd, VectorXd> make_friedman3(int n_samples, double noise, int random_state) {
    require_positive(n_samples, "n_samples");
    if (!(noise >= 0.0)) {
        throw std::invalid_argument("noise must be non-negative");
    }
    NumpyRandomState generator = seeded(random_state);
    MatrixXd samples = friedman_features(n_samples, generator).first;
    const VectorXd disturbance = generator.standard_normal_vector(n_samples);
    VectorXd target(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        const double interaction = samples(row, 1) * samples(row, 2) - 1.0 / (samples(row, 1) * samples(row, 3));
        target(row) = std::atan(interaction / samples(row, 0)) + noise * disturbance(row);
    }
    return {samples, target};
}

std::pair<MatrixXd, VectorXd> make_hastie_10_2(int n_samples, int random_state) {
    require_positive(n_samples, "n_samples");
    NumpyRandomState generator = seeded(random_state);
    const MatrixXd samples = generator.standard_normal_matrix(n_samples, 10);
    VectorXd target(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        target(row) = samples.row(row).squaredNorm() > 9.34 ? 1.0 : -1.0;
    }
    return {samples, target};
}

std::pair<MatrixXd, VectorXd> make_sparse_uncorrelated(int n_samples, int n_features, int random_state) {
    require_positive(n_samples, "n_samples");
    if (n_features < 4) {
        throw std::invalid_argument("n_features must be at least 4");
    }
    NumpyRandomState generator = seeded(random_state);
    const MatrixXd samples = generator.standard_normal_matrix(n_samples, n_features);
    VectorXd target(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        const double location =
            samples(row, 0) + 2.0 * samples(row, 1) - 2.0 * samples(row, 2) - 1.5 * samples(row, 3);
        target(row) = location + generator.standard_normal();
    }
    return {samples, target};
}

std::pair<MatrixXd, VectorXd> make_swiss_roll(int n_samples, double noise, int random_state) {
    require_positive(n_samples, "n_samples");
    if (!(noise >= 0.0)) {
        throw std::invalid_argument("noise must be non-negative");
    }
    NumpyRandomState generator = seeded(random_state);
    VectorXd position(n_samples);
    VectorXd height(n_samples);
    for (int index = 0; index < n_samples; ++index) {
        position(index) = 1.5 * kPi * (1.0 + 2.0 * generator.random());
    }
    for (int index = 0; index < n_samples; ++index) {
        height(index) = 21.0 * generator.random();
    }
    MatrixXd samples(n_samples, 3);
    const MatrixXd disturbance = generator.standard_normal_matrix(3, n_samples);
    for (int index = 0; index < n_samples; ++index) {
        samples(index, 0) = position(index) * std::cos(position(index)) + noise * disturbance(0, index);
        samples(index, 1) = height(index) + noise * disturbance(1, index);
        samples(index, 2) = position(index) * std::sin(position(index)) + noise * disturbance(2, index);
    }
    return {samples, position};
}

std::pair<MatrixXd, VectorXd> make_s_curve(int n_samples, double noise, int random_state) {
    require_positive(n_samples, "n_samples");
    if (!(noise >= 0.0)) {
        throw std::invalid_argument("noise must be non-negative");
    }
    NumpyRandomState generator = seeded(random_state);
    VectorXd position(n_samples);
    for (int index = 0; index < n_samples; ++index) {
        position(index) = 3.0 * kPi * (generator.random() - 0.5);
    }
    MatrixXd samples(n_samples, 3);
    for (int index = 0; index < n_samples; ++index) {
        const double sign = position(index) > 0.0 ? 1.0 : (position(index) < 0.0 ? -1.0 : 0.0);
        samples(index, 0) = std::sin(position(index));
        samples(index, 1) = 2.0 * generator.random();
        samples(index, 2) = sign * (std::cos(position(index)) - 1.0);
    }
    const MatrixXd disturbance = generator.standard_normal_matrix(3, n_samples);
    for (int index = 0; index < n_samples; ++index) {
        samples(index, 0) += noise * disturbance(0, index);
        samples(index, 1) += noise * disturbance(1, index);
        samples(index, 2) += noise * disturbance(2, index);
    }
    return {samples, position};
}

std::pair<MatrixXd, VectorXd> make_gaussian_quantiles(int n_samples, int n_features, int n_classes, double cov,
                                                      bool shuffle, int random_state) {
    require_positive(n_samples, "n_samples");
    require_positive(n_features, "n_features");
    require_positive(n_classes, "n_classes");
    if (n_samples < n_classes) {
        throw std::invalid_argument("n_samples must be at least n_classes");
    }
    if (!(cov >= 0.0)) {
        throw std::invalid_argument("cov must be non-negative");
    }
    NumpyRandomState generator = seeded(random_state);
    const double scale = std::sqrt(cov);
    MatrixXd samples = generator.standard_normal_matrix(n_samples, n_features);
    if (scale != 1.0) {
        samples *= scale;
    }
    std::vector<int> order(static_cast<size_t>(n_samples));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        return samples.row(left).squaredNorm() < samples.row(right).squaredNorm();
    });
    permute_rows(samples, order);
    const int step = n_samples / n_classes;
    VectorXd labels(n_samples);
    for (int row = 0; row < n_samples; ++row) {
        const int label = row / step;
        labels(row) = static_cast<double>(label < n_classes ? label : n_classes - 1);
    }
    if (shuffle) {
        const std::vector<int> shuffled = permutation(n_samples, generator);
        permute_rows(samples, shuffled);
        permute_rows(labels, shuffled);
    }
    return {samples, labels};
}

std::pair<MatrixXd, MatrixXd> make_regression(int n_samples, int n_features, int n_informative, int n_targets,
                                              double bias, double noise, bool shuffle, int random_state) {
    require_positive(n_samples, "n_samples");
    require_positive(n_features, "n_features");
    require_positive(n_targets, "n_targets");
    if (n_informative < 0) {
        throw std::invalid_argument("n_informative must be non-negative");
    }
    if (!(noise >= 0.0)) {
        throw std::invalid_argument("noise must be non-negative");
    }
    n_informative = std::min(n_features, n_informative);
    NumpyRandomState generator = seeded(random_state);
    MatrixXd samples = generator.standard_normal_matrix(n_samples, n_features);
    MatrixXd coefficients = MatrixXd::Zero(n_features, n_targets);
    for (int feature = 0; feature < n_informative; ++feature) {
        for (int target = 0; target < n_targets; ++target) {
            coefficients(feature, target) = 100.0 * generator.random();
        }
    }
    MatrixXd response = samples * coefficients;
    response.array() += bias;
    if (noise > 0.0) {
        response += noise * generator.standard_normal_matrix(n_samples, n_targets);
    }
    if (shuffle) {
        const std::vector<int> row_order = permutation(n_samples, generator);
        permute_rows(samples, row_order);
        permute_rows(response, row_order);
        const std::vector<int> feature_order = permutation(n_features, generator);
        MatrixXd reordered = samples;
        MatrixXd reordered_coefficients = coefficients;
        for (int feature = 0; feature < n_features; ++feature) {
            reordered.col(feature) = samples.col(feature_order[static_cast<size_t>(feature)]);
            reordered_coefficients.row(feature) = coefficients.row(feature_order[static_cast<size_t>(feature)]);
        }
        samples = std::move(reordered);
        coefficients = std::move(reordered_coefficients);
    }
    (void)coefficients;
    return {samples, response};
}

std::tuple<MatrixXd, MatrixXd, MatrixXd> make_sparse_coded_signal(int n_samples, int n_components, int n_features,
                                                                  int n_nonzero_coefs, int random_state) {
    require_positive(n_samples, "n_samples");
    require_positive(n_components, "n_components");
    require_positive(n_features, "n_features");
    require_positive(n_nonzero_coefs, "n_nonzero_coefs");
    if (n_nonzero_coefs > n_components) {
        throw std::invalid_argument("n_nonzero_coefs cannot exceed n_components");
    }
    NumpyRandomState generator = seeded(random_state);
    MatrixXd dictionary = generator.standard_normal_matrix(n_features, n_components);
    for (int component = 0; component < n_components; ++component) {
        dictionary.col(component) /= std::sqrt(dictionary.col(component).squaredNorm());
    }
    MatrixXd code = MatrixXd::Zero(n_components, n_samples);
    for (int sample = 0; sample < n_samples; ++sample) {
        std::vector<int> indices(static_cast<size_t>(n_components));
        std::iota(indices.begin(), indices.end(), 0);
        generator.shuffle(indices);
        for (int slot = 0; slot < n_nonzero_coefs; ++slot) {
            code(indices[static_cast<size_t>(slot)], sample) = generator.standard_normal();
        }
    }
    const MatrixXd signal = dictionary * code;
    return {signal.transpose(), dictionary.transpose(), code.transpose()};
}

std::pair<MatrixXd, VectorXd> make_classification(int n_samples, int n_features, int n_informative, int n_redundant,
                                                  int n_repeated, int n_classes, int n_clusters_per_class, double flip_y,
                                                  double class_sep, bool hypercube, double shift, double scale,
                                                  bool shuffle, int random_state) {
    require_positive(n_samples, "n_samples");
    require_positive(n_features, "n_features");
    require_positive(n_informative, "n_informative");
    require_positive(n_classes, "n_classes");
    require_positive(n_clusters_per_class, "n_clusters_per_class");
    if (n_redundant < 0 || n_repeated < 0) {
        throw std::invalid_argument("n_redundant and n_repeated must be non-negative");
    }
    if (n_informative + n_redundant + n_repeated > n_features) {
        throw std::invalid_argument("informative, redundant, and repeated features exceed n_features");
    }
    if (!(flip_y >= 0.0 && flip_y <= 1.0)) {
        throw std::invalid_argument("flip_y must be in [0, 1]");
    }
    const int n_clusters = n_classes * n_clusters_per_class;
    if (n_informative < 63 && (int64_t{1} << n_informative) < n_clusters) {
        throw std::invalid_argument("n_classes * n_clusters_per_class must be at most 2**n_informative");
    }
    NumpyRandomState generator = seeded(random_state);
    std::vector<int> cluster_counts(static_cast<size_t>(n_clusters), 0);
    int assigned = 0;
    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        const double weight = 1.0 / static_cast<double>(n_classes);
        cluster_counts[static_cast<size_t>(cluster)] = static_cast<int>(
            static_cast<double>(n_samples) * weight / static_cast<double>(n_clusters_per_class));
        assigned += cluster_counts[static_cast<size_t>(cluster)];
    }
    for (int extra = 0; extra < n_samples - assigned; ++extra) {
        ++cluster_counts[static_cast<size_t>(extra % n_clusters)];
    }

    MatrixXd samples = MatrixXd::Zero(n_samples, n_features);
    VectorXd labels = VectorXd::Zero(n_samples);
    MatrixXd centroids = hypercube_bits(n_clusters, n_informative, generator);
    centroids = centroids * (2.0 * class_sep);
    centroids.array() -= class_sep;
    if (!hypercube) {
        for (int cluster = 0; cluster < n_clusters; ++cluster) {
            centroids.row(cluster) *= generator.random();
        }
        for (int feature = 0; feature < n_informative; ++feature) {
            centroids.col(feature) *= generator.random();
        }
    }

    samples.leftCols(n_informative) = generator.standard_normal_matrix(n_samples, n_informative);
    int cursor = 0;
    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        const int count = cluster_counts[static_cast<size_t>(cluster)];
        MatrixXd transform(n_informative, n_informative);
        for (int row = 0; row < n_informative; ++row) {
            for (int col = 0; col < n_informative; ++col) {
                transform(row, col) = 2.0 * generator.random() - 1.0;
            }
        }
        if (count > 0) {
            labels.segment(cursor, count).setConstant(static_cast<double>(cluster % n_classes));
            MatrixXd transformed = samples.block(cursor, 0, count, n_informative) * transform;
            transformed.rowwise() += centroids.row(cluster);
            samples.block(cursor, 0, count, n_informative) = transformed;
        }
        cursor += count;
    }

    if (n_redundant > 0) {
        MatrixXd combination(n_informative, n_redundant);
        for (int row = 0; row < n_informative; ++row) {
            for (int col = 0; col < n_redundant; ++col) {
                combination(row, col) = 2.0 * generator.random() - 1.0;
            }
        }
        samples.block(0, n_informative, n_samples, n_redundant) = samples.leftCols(n_informative) * combination;
    }

    const int useful = n_informative + n_redundant;
    for (int repeat = 0; repeat < n_repeated; ++repeat) {
        const int source = static_cast<int>((useful - 1) * generator.random() + 0.5);
        samples.col(useful + repeat) = samples.col(source);
    }
    const int n_random = n_features - useful - n_repeated;
    if (n_random > 0) {
        samples.rightCols(n_random) = generator.standard_normal_matrix(n_samples, n_random);
    }

    std::vector<int> flipped;
    for (int row = 0; row < n_samples; ++row) {
        if (generator.random() < flip_y) {
            flipped.push_back(row);
        }
    }
    for (int row : flipped) {
        labels(row) = static_cast<double>(generator.randint(static_cast<uint32_t>(n_classes)));
    }

    samples.array() += shift;
    samples.array() *= scale;
    if (shuffle) {
        const std::vector<int> row_order = permutation(n_samples, generator);
        permute_rows(samples, row_order);
        permute_rows(labels, row_order);
        const std::vector<int> feature_order = permutation(n_features, generator);
        MatrixXd reordered(n_samples, n_features);
        for (int feature = 0; feature < n_features; ++feature) {
            reordered.col(feature) = samples.col(feature_order[static_cast<size_t>(feature)]);
        }
        samples = std::move(reordered);
    }
    return {samples, labels};
}

MatrixXd thin_q(const MatrixXd& source) {
    Eigen::HouseholderQR<MatrixXd> factorization(source);
    MatrixXd eye = MatrixXd::Identity(source.rows(), source.cols());
    return factorization.householderQ() * eye;
}

MatrixXd make_low_rank_matrix(int n_samples, int n_features, int effective_rank, double tail_strength, int random_state) {
    require_positive(n_samples, "n_samples");
    require_positive(n_features, "n_features");
    require_positive(effective_rank, "effective_rank");
    if (!(tail_strength >= 0.0 && tail_strength <= 1.0)) {
        throw std::invalid_argument("tail_strength must be in [0, 1]");
    }
    NumpyRandomState generator = seeded(random_state);
    const int rank = std::min(n_samples, n_features);
    const MatrixXd left = thin_q(generator.standard_normal_matrix(n_samples, rank));
    const MatrixXd right = thin_q(generator.standard_normal_matrix(n_features, rank));
    VectorXd profile(rank);
    for (int index = 0; index < rank; ++index) {
        const double position = static_cast<double>(index) / static_cast<double>(effective_rank);
        const double low_rank = (1.0 - tail_strength) * std::exp(-position * position);
        const double tail = tail_strength * std::exp(-0.1 * position);
        profile(index) = low_rank + tail;
    }
    return left * profile.asDiagonal() * right.transpose();
}

std::vector<int> labels_from_counts(const std::vector<int>& counts) {
    std::vector<int> labels;
    for (size_t cluster = 0; cluster < counts.size(); ++cluster) {
        labels.insert(labels.end(), static_cast<size_t>(counts[cluster]), static_cast<int>(cluster));
    }
    return labels;
}

void shuffle_blocks(MatrixXd& values, std::vector<int>& row_labels, std::vector<int>& column_labels,
                     NumpyRandomState& generator) {
    const std::vector<int> row_order = permutation(static_cast<int>(values.rows()), generator);
    const std::vector<int> column_order = permutation(static_cast<int>(values.cols()), generator);
    MatrixXd original = values;
    for (int row = 0; row < values.rows(); ++row) {
        for (int column = 0; column < values.cols(); ++column) {
            values(row, column) = original(row_order[static_cast<size_t>(row)], column_order[static_cast<size_t>(column)]);
        }
    }
    const std::vector<int> original_rows = row_labels;
    const std::vector<int> original_columns = column_labels;
    for (int row = 0; row < values.rows(); ++row) {
        row_labels[static_cast<size_t>(row)] = original_rows[static_cast<size_t>(row_order[static_cast<size_t>(row)])];
    }
    for (int column = 0; column < values.cols(); ++column) {
        column_labels[static_cast<size_t>(column)] =
            original_columns[static_cast<size_t>(column_order[static_cast<size_t>(column)])];
    }
}

MatrixXd membership(const std::vector<int>& labels, const std::vector<int>& cluster_ids) {
    MatrixXd indicators = MatrixXd::Zero(static_cast<Eigen::Index>(cluster_ids.size()),
                                          static_cast<Eigen::Index>(labels.size()));
    for (int row = 0; row < static_cast<int>(cluster_ids.size()); ++row) {
        for (int column = 0; column < static_cast<int>(labels.size()); ++column) {
            if (labels[static_cast<size_t>(column)] == cluster_ids[static_cast<size_t>(row)]) {
                indicators(row, column) = 1.0;
            }
        }
    }
    return indicators;
}

std::vector<double> equal_probabilities(int clusters) {
    return std::vector<double>(static_cast<size_t>(clusters), 1.0 / static_cast<double>(clusters));
}

std::tuple<MatrixXd, MatrixXd, MatrixXd> make_biclusters(int n_rows, int n_cols, int n_clusters, double noise,
                                                         double minval, double maxval, bool shuffle, int random_state) {
    require_positive(n_rows, "n_rows");
    require_positive(n_cols, "n_cols");
    require_positive(n_clusters, "n_clusters");
    if (!(noise >= 0.0) || !(minval < maxval)) {
        throw std::invalid_argument("bicluster noise must be non-negative and minval must be below maxval");
    }
    NumpyRandomState generator = seeded(random_state);
    std::vector<double> levels(static_cast<size_t>(n_clusters));
    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        levels[static_cast<size_t>(cluster)] = generator.uniform(minval, maxval);
    }
    std::vector<int> row_labels = labels_from_counts(generator.multinomial(n_rows, equal_probabilities(n_clusters)));
    std::vector<int> column_labels = labels_from_counts(generator.multinomial(n_cols, equal_probabilities(n_clusters)));
    MatrixXd values = MatrixXd::Zero(n_rows, n_cols);
    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        for (int row = 0; row < n_rows; ++row) {
            if (row_labels[static_cast<size_t>(row)] != cluster) {
                continue;
            }
            for (int column = 0; column < n_cols; ++column) {
                if (column_labels[static_cast<size_t>(column)] == cluster) {
                    values(row, column) += levels[static_cast<size_t>(cluster)];
                }
            }
        }
    }
    if (noise > 0.0) {
        values += noise * generator.standard_normal_matrix(n_rows, n_cols);
    }
    if (shuffle) {
        NumpyRandomState shuffler = seeded(random_state);
        shuffle_blocks(values, row_labels, column_labels, shuffler);
    }
    std::vector<int> cluster_ids(static_cast<size_t>(n_clusters));
    std::iota(cluster_ids.begin(), cluster_ids.end(), 0);
    return {values, membership(row_labels, cluster_ids), membership(column_labels, cluster_ids)};
}

std::tuple<MatrixXd, MatrixXd, MatrixXd> make_checkerboard(int n_rows, int n_cols, int n_clusters, double noise,
                                                           double minval, double maxval, bool shuffle, int random_state) {
    require_positive(n_rows, "n_rows");
    require_positive(n_cols, "n_cols");
    require_positive(n_clusters, "n_clusters");
    if (!(noise >= 0.0) || !(minval < maxval)) {
        throw std::invalid_argument("checkerboard noise must be non-negative and minval must be below maxval");
    }
    NumpyRandomState generator = seeded(random_state);
    std::vector<int> row_labels = labels_from_counts(generator.multinomial(n_rows, equal_probabilities(n_clusters)));
    std::vector<int> column_labels = labels_from_counts(generator.multinomial(n_cols, equal_probabilities(n_clusters)));
    MatrixXd values = MatrixXd::Zero(n_rows, n_cols);
    for (int row_cluster = 0; row_cluster < n_clusters; ++row_cluster) {
        for (int column_cluster = 0; column_cluster < n_clusters; ++column_cluster) {
            const double level = generator.uniform(minval, maxval);
            for (int row = 0; row < n_rows; ++row) {
                if (row_labels[static_cast<size_t>(row)] != row_cluster) {
                    continue;
                }
                for (int column = 0; column < n_cols; ++column) {
                    if (column_labels[static_cast<size_t>(column)] == column_cluster) {
                        values(row, column) += level;
                    }
                }
            }
        }
    }
    if (noise > 0.0) {
        values += noise * generator.standard_normal_matrix(n_rows, n_cols);
    }
    if (shuffle) {
        NumpyRandomState shuffler = seeded(random_state);
        shuffle_blocks(values, row_labels, column_labels, shuffler);
    }
    std::vector<int> row_ids;
    std::vector<int> column_ids;
    row_ids.reserve(static_cast<size_t>(n_clusters * n_clusters));
    column_ids.reserve(static_cast<size_t>(n_clusters * n_clusters));
    for (int row_cluster = 0; row_cluster < n_clusters; ++row_cluster) {
        for (int repeat = 0; repeat < n_clusters; ++repeat) {
            row_ids.push_back(row_cluster);
        }
    }
    for (int repeat = 0; repeat < n_clusters; ++repeat) {
        for (int column_cluster = 0; column_cluster < n_clusters; ++column_cluster) {
            column_ids.push_back(column_cluster);
        }
    }
    return {values, membership(row_labels, row_ids), membership(column_labels, column_ids)};
}

int search_sorted(const std::vector<double>& cumulative, double value) {
    return static_cast<int>(std::lower_bound(cumulative.begin(), cumulative.end(), value) - cumulative.begin());
}

std::pair<MatrixXd, MatrixXd> make_multilabel_classification(int n_samples, int n_features, int n_classes, double n_labels,
                                                             double length, bool allow_unlabeled, int random_state) {
    require_positive(n_samples, "n_samples");
    require_positive(n_features, "n_features");
    require_positive(n_classes, "n_classes");
    if (!(n_labels > 0.0) || !(length > 0.0)) {
        throw std::invalid_argument("n_labels and length must be positive");
    }
    NumpyRandomState generator = seeded(random_state);
    std::vector<double> cumulative_class(static_cast<size_t>(n_classes));
    double class_sum = 0.0;
    for (int label = 0; label < n_classes; ++label) {
        class_sum += generator.random();
        cumulative_class[static_cast<size_t>(label)] = class_sum;
    }
    for (double& value : cumulative_class) {
        value /= class_sum;
    }
    MatrixXd word_probability(n_features, n_classes);
    VectorXd column_sum = VectorXd::Zero(n_classes);
    for (int feature = 0; feature < n_features; ++feature) {
        for (int label = 0; label < n_classes; ++label) {
            const double draw = generator.random();
            word_probability(feature, label) = draw;
            column_sum(label) += draw;
        }
    }
    for (int feature = 0; feature < n_features; ++feature) {
        for (int label = 0; label < n_classes; ++label) {
            word_probability(feature, label) /= column_sum(label);
        }
    }

    MatrixXd samples = MatrixXd::Zero(n_samples, n_features);
    MatrixXd indicators = MatrixXd::Zero(n_samples, n_classes);
    for (int sample = 0; sample < n_samples; ++sample) {
        int label_count = n_classes + 1;
        while ((!allow_unlabeled && label_count == 0) || label_count > n_classes) {
            label_count = static_cast<int>(generator.poisson(n_labels));
        }
        std::vector<int> chosen;
        std::vector<char> seen(static_cast<size_t>(n_classes), 0);
        while (static_cast<int>(chosen.size()) != label_count) {
            const int draws = label_count - static_cast<int>(chosen.size());
            for (int draw = 0; draw < draws; ++draw) {
                const int label = search_sorted(cumulative_class, generator.random());
                if (label < n_classes && seen[static_cast<size_t>(label)] == 0) {
                    seen[static_cast<size_t>(label)] = 1;
                    chosen.push_back(label);
                }
            }
        }
        int word_count = 0;
        while (word_count == 0) {
            word_count = static_cast<int>(generator.poisson(length));
        }
        if (chosen.empty()) {
            for (int word = 0; word < word_count; ++word) {
                samples(sample, generator.randint(static_cast<uint32_t>(n_features))) += 1.0;
            }
            continue;
        }
        std::vector<double> cumulative_word(static_cast<size_t>(n_features));
        double running = 0.0;
        for (int feature = 0; feature < n_features; ++feature) {
            double combined = 0.0;
            for (int label : chosen) {
                combined += word_probability(feature, label);
            }
            running += combined;
            cumulative_word[static_cast<size_t>(feature)] = running;
        }
        for (double& value : cumulative_word) {
            value /= running;
        }
        for (int word = 0; word < word_count; ++word) {
            const int feature = search_sorted(cumulative_word, generator.random());
            if (feature < n_features) {
                samples(sample, feature) += 1.0;
            }
        }
        for (int label : chosen) {
            indicators(sample, label) = 1.0;
        }
    }
    return {samples, indicators};
}

int round_half_even(double value) {
    const double lower = std::floor(value);
    const double fraction = value - lower;
    if (fraction > 0.5) {
        return static_cast<int>(lower) + 1;
    }
    if (fraction < 0.5) {
        return static_cast<int>(lower);
    }
    const int even_base = static_cast<int>(lower);
    return (even_base % 2) == 0 ? even_base : even_base + 1;
}

MatrixXd make_sparse_spd_matrix(int n_dim, double alpha, bool norm_diag, double smallest_coef, double largest_coef,
                                int random_state) {
    require_positive(n_dim, "n_dim");
    if (!(alpha >= 0.0 && alpha <= 1.0)) {
        throw std::invalid_argument("alpha must be in [0, 1]");
    }
    if (!(smallest_coef >= 0.0 && smallest_coef <= 1.0) || !(largest_coef >= 0.0 && largest_coef <= 1.0)) {
        throw std::invalid_argument("coefficients must be in [0, 1]");
    }
    const int population = n_dim * n_dim;
    NumpyRandomState generator = seeded(random_state);
    const std::vector<int> flat_order = permutation(population, generator);
    const int nonzero = round_half_even((1.0 - alpha) * static_cast<double>(population));
    std::vector<double> draws(static_cast<size_t>(nonzero));
    for (int index = 0; index < nonzero; ++index) {
        draws[static_cast<size_t>(index)] = generator.uniform(smallest_coef, largest_coef);
    }
    MatrixXd factor = MatrixXd::Zero(n_dim, n_dim);
    for (int index = 0; index < nonzero; ++index) {
        const int flat = flat_order[static_cast<size_t>(index)];
        const int row = flat % n_dim;
        const int column = flat / n_dim;
        if (row > column) {
            factor(row, column) = draws[static_cast<size_t>(index)];
        }
    }
    const std::vector<int> row_order = permutation(n_dim, generator);
    MatrixXd permuted = MatrixXd::Zero(n_dim, n_dim);
    for (int row = 0; row < n_dim; ++row) {
        for (int column = 0; column < n_dim; ++column) {
            permuted(row, column) =
                factor(row_order[static_cast<size_t>(column)], row_order[static_cast<size_t>(row)]);
        }
    }
    MatrixXd cholesky = -MatrixXd::Identity(n_dim, n_dim) + permuted;
    MatrixXd precision = cholesky.transpose() * cholesky;
    if (norm_diag) {
        VectorXd scales(n_dim);
        for (int index = 0; index < n_dim; ++index) {
            scales(index) = 1.0 / std::sqrt(precision(index, index));
        }
        for (int row = 0; row < n_dim; ++row) {
            for (int column = 0; column < n_dim; ++column) {
                precision(row, column) *= scales(row) * scales(column);
            }
        }
    }
    return precision;
}

std::vector<int> numpy_permutation(int count, int random_state) {
    if (count < 0) {
        throw std::invalid_argument("count must be non-negative");
    }
    NumpyRandomState generator = seeded(random_state);
    return permutation(count, generator);
}

void numpy_randint_then_permutation(int high, int count, int random_state, bool then_permute, int permute_count,
                                   std::vector<int>& draws, std::vector<int>& order) {
    if (high <= 0) {
        throw std::invalid_argument("randint high must be positive");
    }
    if (count < 0 || permute_count < 0) {
        throw std::invalid_argument("count must be non-negative");
    }
    NumpyRandomState generator = seeded(random_state);
    draws.resize(static_cast<size_t>(count));
    for (int index = 0; index < count; ++index) {
        draws[static_cast<size_t>(index)] = static_cast<int>(generator.randint(static_cast<uint32_t>(high)));
    }
    order.clear();
    if (then_permute) {
        order.resize(static_cast<size_t>(permute_count));
        std::iota(order.begin(), order.end(), 0);
        generator.shuffle(order);
    }
}

std::string expand_user_path(const std::string& path) {
    if (path.empty() || path[0] != '~') {
        return path;
    }
    std::string suffix;
    std::string directory;
    if (path.size() == 1 || path[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home == nullptr || home[0] == '\0') {
            return path;
        }
        directory = home;
        suffix = path.size() == 1 ? "" : path.substr(1);
    } else {
        const auto slash = path.find('/');
        const std::string user = slash == std::string::npos ? path.substr(1) : path.substr(1, slash - 1);
        suffix = slash == std::string::npos ? "" : path.substr(slash);
        const passwd* entry = getpwnam(user.c_str());
        if (entry == nullptr || entry->pw_dir == nullptr) {
            return path;
        }
        directory = entry->pw_dir;
    }
    return directory + suffix;
}

std::string get_data_home(const std::string* data_home) {
    std::string path;
    if (data_home == nullptr) {
        const char* configured = std::getenv("SCIKIT_LEARN_DATA");
        path = configured != nullptr ? configured : "~/scikit_learn_data";
    } else {
        path = *data_home;
    }
    path = expand_user_path(path);
    std::filesystem::create_directories(path);
    return path;
}

void clear_data_home(const std::string* data_home) {
    const std::string path = get_data_home(data_home);
    std::filesystem::remove_all(path);
}

std::string file_extension(const std::string& name) {
    const auto dot = name.rfind('.');
    if (dot == std::string::npos || dot == 0) {
        return "";
    }
    return name.substr(dot);
}

LoadedFiles load_files(const std::string& container_path, const std::string* description,
                       const std::vector<std::string>* categories, bool load_content, bool shuffle, int random_state,
                       const std::vector<std::string>* allowed_extensions) {
    std::vector<std::string> folders;
    for (const auto& entry : std::filesystem::directory_iterator(container_path)) {
        if (entry.is_directory()) {
            folders.push_back(entry.path().filename().string());
        }
    }
    std::sort(folders.begin(), folders.end());
    if (categories != nullptr) {
        std::vector<std::string> selected;
        for (const std::string& folder : folders) {
            if (std::find(categories->begin(), categories->end(), folder) != categories->end()) {
                selected.push_back(folder);
            }
        }
        folders = std::move(selected);
    }

    LoadedFiles loaded;
    loaded.has_description = description != nullptr;
    if (description != nullptr) {
        loaded.description = *description;
    }
    for (const std::string& folder : folders) {
        loaded.target_names.push_back(folder);
        const std::filesystem::path folder_path = std::filesystem::path(container_path) / folder;
        std::vector<std::string> names;
        for (const auto& entry : std::filesystem::directory_iterator(folder_path)) {
            names.push_back(entry.path().filename().string());
        }
        std::sort(names.begin(), names.end());
        for (const std::string& name : names) {
            if (allowed_extensions != nullptr &&
                std::find(allowed_extensions->begin(), allowed_extensions->end(), file_extension(name)) ==
                    allowed_extensions->end()) {
                continue;
            }
            loaded.filenames.push_back((folder_path / name).string());
            loaded.target.push_back(static_cast<int>(loaded.target_names.size() - 1));
        }
    }

    if (shuffle && !loaded.filenames.empty()) {
        NumpyRandomState generator = seeded(random_state);
        const std::vector<int> order = permutation(static_cast<int>(loaded.filenames.size()), generator);
        std::vector<std::string> shuffled_names(loaded.filenames.size());
        std::vector<int> shuffled_target(loaded.target.size());
        for (size_t index = 0; index < order.size(); ++index) {
            shuffled_names[index] = loaded.filenames[static_cast<size_t>(order[index])];
            shuffled_target[index] = loaded.target[static_cast<size_t>(order[index])];
        }
        loaded.filenames = std::move(shuffled_names);
        loaded.target = std::move(shuffled_target);
    }

    loaded.has_data = load_content;
    if (load_content) {
        loaded.data.reserve(loaded.filenames.size());
        for (const std::string& filename : loaded.filenames) {
            std::ifstream input(filename, std::ios::binary);
            if (!input) {
                throw std::invalid_argument("could not read " + filename);
            }
            std::ostringstream buffer;
            buffer << input.rdbuf();
            loaded.data.push_back(buffer.str());
        }
    }
    return loaded;
}

MatrixXd make_spd_matrix(int n_dim, int random_state) {
    require_positive(n_dim, "n_dim");
#if !defined(__APPLE__)
    (void)random_state;
    throw std::invalid_argument("make_spd_matrix requires the Accelerate LAPACK divide-and-conquer SVD");
#else
    NumpyRandomState generator = seeded(random_state);
    const MatrixXd samples = generator.uniform_matrix(n_dim, n_dim, 0.0, 1.0);
    MatrixXd gram(n_dim, n_dim);
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, n_dim, n_dim, n_dim, 1.0, samples.data(), n_dim,
                samples.data(), n_dim, 0.0, gram.data(), n_dim);

    MatrixXd left(n_dim, n_dim);
    MatrixXd right(n_dim, n_dim);
    VectorXd singular(n_dim);
    const std::vector<double> original(gram.data(), gram.data() + static_cast<size_t>(n_dim) * static_cast<size_t>(n_dim));
    std::vector<double> values = original;
    char job = 'A';
    int rows = n_dim;
    int columns = n_dim;
    int leading = n_dim;
    int leading_left = n_dim;
    int leading_right = n_dim;
    int info = 0;
    int work_size = -1;
    double work_query = 0.0;
    std::vector<int> integer_work(static_cast<size_t>(8 * n_dim));
    dgesdd_(&job, &rows, &columns, values.data(), &leading, singular.data(), left.data(), &leading_left, right.data(),
            &leading_right, &work_query, &work_size, integer_work.data(), &info);
    work_size = static_cast<int>(work_query);
    std::vector<double> work(static_cast<size_t>(work_size));
    values = original;
    dgesdd_(&job, &rows, &columns, values.data(), &leading, singular.data(), left.data(), &leading_left, right.data(),
            &leading_right, work.data(), &work_size, integer_work.data(), &info);
    if (info != 0) {
        throw std::invalid_argument("SVD failed while building a positive-definite matrix");
    }

    MatrixXd middle = MatrixXd::Ones(n_dim, n_dim);
    for (int index = 0; index < n_dim; ++index) {
        middle(index, index) += generator.uniform(0.0, 1.0);
    }
    return left * middle * right;
#endif
}

} // namespace datasets
} // namespace ingenuityml
