#include "ingenuityml/cluster_extended.hpp"
#include "ingenuityml/base.hpp"
#include "ingenuityml/kmeans.hpp"
#include "ingenuityml/pca.hpp"
#include <Eigen/Eigenvalues>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <algorithm>
#include <queue>
#include <limits>
#include <numeric>
#include <deque>
#include <cstdint>
#include <map>
#include <unordered_map>

#include "ingenuityml/agglomerative.hpp"
#include "ingenuityml/lapack_detail.hpp"

namespace ingenuityml {
namespace cluster {

namespace {

class NumpyStream {
public:
    explicit NumpyStream(uint32_t seed) {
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

    std::vector<int> permutation(int count) {
        std::vector<int> values(static_cast<size_t>(count));
        std::iota(values.begin(), values.end(), 0);
        for (int index = count - 1; index > 0; --index) {
            const int other = static_cast<int>(randint(static_cast<uint32_t>(index + 1)));
            std::swap(values[static_cast<size_t>(index)], values[static_cast<size_t>(other)]);
        }
        return values;
    }

    void capture(std::array<uint32_t, 624>& key, int& position) const {
        key = key_;
        position = position_;
    }

    void restore(const std::array<uint32_t, 624>& key, int position) {
        key_ = key;
        position_ = position;
    }

private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;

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

int searchsorted_left(const std::vector<double>& cdf, double value) {
    int index = 0;
    while (index < static_cast<int>(cdf.size()) && cdf[static_cast<size_t>(index)] < value) {
        ++index;
    }
    return index;
}

int searchsorted_right(const std::vector<double>& cdf, double value) {
    int index = 0;
    while (index < static_cast<int>(cdf.size()) && cdf[static_cast<size_t>(index)] <= value) {
        ++index;
    }
    return index;
}

std::vector<int> choice_without_replacement(NumpyStream& rng, int population, int size) {
    std::vector<double> weights(static_cast<size_t>(population), 1.0);
    std::vector<int> found;
    while (static_cast<int>(found.size()) < size) {
        const int need = size - static_cast<int>(found.size());
        std::vector<double> draws(static_cast<size_t>(need));
        for (int index = 0; index < need; ++index) {
            draws[static_cast<size_t>(index)] = rng.random();
        }
        if (!found.empty()) {
            for (int index : found) {
                weights[static_cast<size_t>(index)] = 0.0;
            }
        }
        double total = 0.0;
        for (double weight : weights) {
            total += weight;
        }
        std::vector<double> cdf(static_cast<size_t>(population));
        double running = 0.0;
        for (int index = 0; index < population; ++index) {
            running += weights[static_cast<size_t>(index)] / total;
            cdf[static_cast<size_t>(index)] = running;
        }
        std::vector<char> seen(static_cast<size_t>(population), 0);
        for (double draw : draws) {
            int index = searchsorted_right(cdf, draw);
            if (index >= population) {
                index = population - 1;
            }
            if (seen[static_cast<size_t>(index)] == 0) {
                seen[static_cast<size_t>(index)] = 1;
                found.push_back(index);
            }
        }
    }
    return found;
}

std::vector<double> probability_cdf(int count) {
    std::vector<double> cdf(static_cast<size_t>(count));
    const double probability = 1.0 / static_cast<double>(count);
    double running = 0.0;
    for (int index = 0; index < count; ++index) {
        running += probability;
        cdf[static_cast<size_t>(index)] = running;
    }
    const double total = cdf.back();
    for (double& value : cdf) {
        value /= total;
    }
    return cdf;
}

double row_squared_norm(const ingenuityml::MatrixXd& data, int row) {
    double sum = 0.0;
    for (int feature = 0; feature < data.cols(); ++feature) {
        const double value = data(row, feature);
        const double square = value * value;
        sum += square;
    }
    return sum;
}

double expanded_squared_distance(const ingenuityml::MatrixXd& left, int left_row, const ingenuityml::MatrixXd& right,
                                 int right_row, double left_norm, double right_norm) {
    double dot = 0.0;
    for (int feature = 0; feature < left.cols(); ++feature) {
        const double product = left(left_row, feature) * right(right_row, feature);
        dot += product;
    }
    double distance = -2.0 * dot;
    distance += left_norm;
    distance += right_norm;
    if (distance < 0.0) {
        distance = 0.0;
    }
    return distance;
}

double plain_squared_distance(const ingenuityml::MatrixXd& left, int left_row, const ingenuityml::MatrixXd& right,
                              int right_row) {
    double sum = 0.0;
    for (int feature = 0; feature < left.cols(); ++feature) {
        const double delta = left(left_row, feature) - right(right_row, feature);
        const double square = delta * delta;
        sum += square;
    }
    return sum;
}

double validation_inertia(const ingenuityml::MatrixXd& data, const std::vector<int>& rows,
                          const ingenuityml::MatrixXd& centers) {
    double total = 0.0;
    for (int row : rows) {
        double best = std::numeric_limits<double>::infinity();
        for (int cluster = 0; cluster < centers.rows(); ++cluster) {
            best = std::min(best, plain_squared_distance(data, row, centers, cluster));
        }
        total += best;
    }
    return total;
}

double minibatch_update(ingenuityml::MatrixXd& centers, std::vector<double>& counts, int& since_reassign,
                        const ingenuityml::MatrixXd& batch_data, double reassignment_ratio, NumpyStream& random_state,
                        const std::vector<double>* sample_weight = nullptr) {
    const int batch_size = static_cast<int>(batch_data.rows());
    const int n_features = static_cast<int>(batch_data.cols());
    const int n_clusters = static_cast<int>(centers.rows());
    std::vector<int> assignments(static_cast<size_t>(batch_size));
    double inertia = 0.0;
    for (int index = 0; index < batch_size; ++index) {
        double best = std::numeric_limits<double>::infinity();
        int chosen = 0;
        for (int cluster = 0; cluster < n_clusters; ++cluster) {
            const double distance = plain_squared_distance(batch_data, index, centers, cluster);
            if (distance < best) {
                best = distance;
                chosen = cluster;
            }
        }
        assignments[static_cast<size_t>(index)] = chosen;
        inertia += best;
    }
    since_reassign += batch_size;
    bool reassign = false;
    for (double count : counts) {
        if (count == 0.0) {
            reassign = true;
            break;
        }
    }
    if (since_reassign >= 10 * n_clusters) {
        reassign = true;
    }
    if (reassign) {
        since_reassign = 0;
    }
    ingenuityml::MatrixXd updated = centers;
    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        double weight = 0.0;
        std::vector<int> members;
        for (int index = 0; index < batch_size; ++index) {
            if (assignments[static_cast<size_t>(index)] == cluster) {
                members.push_back(index);
                weight += 1.0;
            }
        }
        if (weight > 0.0) {
            for (int feature = 0; feature < n_features; ++feature) {
                updated(cluster, feature) = centers(cluster, feature) * counts[static_cast<size_t>(cluster)];
            }
            double weight_sum = 0.0;
            for (int member : members) {
                const double point_weight =
                    sample_weight == nullptr ? 1.0 : (*sample_weight)[static_cast<size_t>(member)];
                weight_sum += point_weight;
                for (int feature = 0; feature < n_features; ++feature) {
                    updated(cluster, feature) += batch_data(member, feature) * point_weight;
                }
            }
            if (sample_weight != nullptr) {
                weight = weight_sum;
            }
            counts[static_cast<size_t>(cluster)] += weight;
            if (counts[static_cast<size_t>(cluster)] == 0.0) {
                for (int feature = 0; feature < n_features; ++feature) {
                    updated(cluster, feature) = centers(cluster, feature);
                }
                continue;
            }
            const double scale = 1.0 / counts[static_cast<size_t>(cluster)];
            for (int feature = 0; feature < n_features; ++feature) {
                updated(cluster, feature) *= scale;
            }
        }
    }
    if (reassign && reassignment_ratio > 0.0) {
        double maximum = 0.0;
        for (double count : counts) {
            maximum = std::max(maximum, count);
        }
        std::vector<char> selected(static_cast<size_t>(n_clusters), 0);
        int selected_count = 0;
        for (int cluster = 0; cluster < n_clusters; ++cluster) {
            if (counts[static_cast<size_t>(cluster)] < reassignment_ratio * maximum) {
                selected[static_cast<size_t>(cluster)] = 1;
                ++selected_count;
            }
        }
        if (selected_count > static_cast<int>(0.5 * batch_size)) {
            std::vector<int> order(static_cast<size_t>(n_clusters));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
                return counts[static_cast<size_t>(left)] < counts[static_cast<size_t>(right)];
            });
            const int keep = static_cast<int>(0.5 * batch_size);
            for (int index = keep; index < n_clusters; ++index) {
                const int cluster = order[static_cast<size_t>(index)];
                if (selected[static_cast<size_t>(cluster)]) {
                    selected[static_cast<size_t>(cluster)] = 0;
                    --selected_count;
                }
            }
        }
        if (selected_count > 0) {
            const std::vector<int> replacement = random_state.permutation(batch_size);
            int replacement_index = 0;
            for (int cluster = 0; cluster < n_clusters; ++cluster) {
                if (!selected[static_cast<size_t>(cluster)]) {
                    continue;
                }
                updated.row(cluster) = batch_data.row(replacement[static_cast<size_t>(replacement_index++)]);
            }
            double kept_minimum = std::numeric_limits<double>::infinity();
            for (int cluster = 0; cluster < n_clusters; ++cluster) {
                if (!selected[static_cast<size_t>(cluster)]) {
                    kept_minimum = std::min(kept_minimum, counts[static_cast<size_t>(cluster)]);
                }
            }
            for (int cluster = 0; cluster < n_clusters; ++cluster) {
                if (selected[static_cast<size_t>(cluster)]) {
                    counts[static_cast<size_t>(cluster)] = kept_minimum;
                }
            }
        }
    }
    centers = updated;
    return inertia;
}

bool nonconstant_weights(const std::vector<double>* weights) {
    if (weights == nullptr || weights->empty()) {
        return false;
    }
    const double first = weights->front();
    for (double weight : *weights) {
        if (weight != first) {
            return true;
        }
    }
    return false;
}

ingenuityml::MatrixXd initial_centers(const ingenuityml::MatrixXd& X, NumpyStream& random_state, const std::string& init,
                                     int n_clusters, int init_size, bool draw_validation, int n_init_override = -1,
                                     const std::vector<double>* sample_weight = nullptr) {
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    std::vector<double> squared_norms(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        squared_norms[static_cast<size_t>(row)] = row_squared_norm(X, row);
    }
    std::vector<int> validation;
    if (draw_validation) {
        validation.resize(static_cast<size_t>(init_size));
        for (int draw = 0; draw < init_size; ++draw) {
            validation[static_cast<size_t>(draw)] =
                static_cast<int>(random_state.randint(static_cast<uint32_t>(n_samples)));
        }
    }
    if (init == "random") {
        ingenuityml::MatrixXd best_centers;
        double best_inertia = std::numeric_limits<double>::infinity();
        const int n_init = n_init_override > 0 ? n_init_override : (draw_validation ? 3 : 1);
        for (int trial = 0; trial < n_init; ++trial) {
            std::vector<int> pool(static_cast<size_t>(init_size));
            if (init_size < n_samples) {
                for (int draw = 0; draw < init_size; ++draw) {
                    pool[static_cast<size_t>(draw)] =
                        static_cast<int>(random_state.randint(static_cast<uint32_t>(n_samples)));
                }
            } else {
                std::iota(pool.begin(), pool.end(), 0);
            }
            const std::vector<int> seeds =
                choice_without_replacement(random_state, static_cast<int>(pool.size()), n_clusters);
            ingenuityml::MatrixXd centers(n_clusters, n_features);
            for (int cluster = 0; cluster < n_clusters; ++cluster) {
                centers.row(cluster) = X.row(pool[static_cast<size_t>(seeds[static_cast<size_t>(cluster)])]);
            }
            const double inertia = draw_validation ? validation_inertia(X, validation, centers) : 0.0;
            if (!draw_validation || inertia < best_inertia) {
                best_inertia = inertia;
                best_centers = std::move(centers);
            }
        }
        return best_centers;
    }
    std::vector<int> init_rows(static_cast<size_t>(n_samples));
    std::iota(init_rows.begin(), init_rows.end(), 0);
    if (init_size < n_samples) {
        init_rows.resize(static_cast<size_t>(init_size));
        for (int draw = 0; draw < init_size; ++draw) {
            init_rows[static_cast<size_t>(draw)] = static_cast<int>(random_state.randint(static_cast<uint32_t>(n_samples)));
        }
    }
    const int trials = 2 + static_cast<int>(std::log(static_cast<double>(n_clusters)));
    const int repeats = n_init_override > 1 ? n_init_override : 1;
    ingenuityml::MatrixXd best_centers;
    double best_repeat_inertia = std::numeric_limits<double>::infinity();
    const bool weighted_init = nonconstant_weights(sample_weight);
    for (int repeat = 0; repeat < repeats; ++repeat) {
    std::vector<double> init_cdf_values;
    if (weighted_init) {
        double total = 0.0;
        for (int row : init_rows) {
            total += (*sample_weight)[static_cast<size_t>(row)];
        }
        init_cdf_values.resize(init_rows.size());
        double running = 0.0;
        for (int index = 0; index < static_cast<int>(init_rows.size()); ++index) {
            running += (*sample_weight)[static_cast<size_t>(init_rows[static_cast<size_t>(index)])] / total;
            init_cdf_values[static_cast<size_t>(index)] = running;
        }
    } else {
        init_cdf_values = probability_cdf(static_cast<int>(init_rows.size()));
    }
    const auto& init_cdf = init_cdf_values;
    int first = searchsorted_right(init_cdf, random_state.random());
    if (first >= static_cast<int>(init_rows.size())) {
        first = static_cast<int>(init_rows.size()) - 1;
    }
    ingenuityml::MatrixXd centers(n_clusters, n_features);
    centers.row(0) = X.row(init_rows[static_cast<size_t>(first)]);
    std::vector<double> closest(init_rows.size());
    const double first_norm = row_squared_norm(centers, 0);
    double potential = 0.0;
    for (int index = 0; index < static_cast<int>(init_rows.size()); ++index) {
        const int sample = init_rows[static_cast<size_t>(index)];
        closest[static_cast<size_t>(index)] =
            expanded_squared_distance(centers, 0, X, sample, first_norm, squared_norms[static_cast<size_t>(sample)]);
        const double point_weight = weighted_init ? (*sample_weight)[static_cast<size_t>(sample)] : 1.0;
        potential += closest[static_cast<size_t>(index)] * point_weight;
    }
    for (int center = 1; center < n_clusters; ++center) {
        std::vector<double> cumulative(init_rows.size());
        double running = 0.0;
        for (int index = 0; index < static_cast<int>(init_rows.size()); ++index) {
            const int sample = init_rows[static_cast<size_t>(index)];
            const double point_weight = weighted_init ? (*sample_weight)[static_cast<size_t>(sample)] : 1.0;
            running += closest[static_cast<size_t>(index)] * point_weight;
            cumulative[static_cast<size_t>(index)] = running;
        }
        std::vector<int> candidates(static_cast<size_t>(trials));
        for (int trial = 0; trial < trials; ++trial) {
            const double draw = random_state.random() * potential;
            int candidate = searchsorted_left(cumulative, draw);
            if (candidate >= static_cast<int>(init_rows.size())) {
                candidate = static_cast<int>(init_rows.size()) - 1;
            }
            candidates[static_cast<size_t>(trial)] = candidate;
        }
        double best_potential = std::numeric_limits<double>::infinity();
        int best_trial = 0;
        std::vector<double> best_distances(init_rows.size());
        for (int trial = 0; trial < trials; ++trial) {
            const int candidate_row = init_rows[static_cast<size_t>(candidates[static_cast<size_t>(trial)])];
            const double candidate_norm = squared_norms[static_cast<size_t>(candidate_row)];
            double candidate_potential = 0.0;
            std::vector<double> distances(init_rows.size());
            for (int index = 0; index < static_cast<int>(init_rows.size()); ++index) {
                const int sample = init_rows[static_cast<size_t>(index)];
                const double distance = expanded_squared_distance(X, candidate_row, X, sample, candidate_norm,
                                                                  squared_norms[static_cast<size_t>(sample)]);
                const double nearest = std::min(closest[static_cast<size_t>(index)], distance);
                distances[static_cast<size_t>(index)] = nearest;
                const double point_weight = weighted_init ? (*sample_weight)[static_cast<size_t>(sample)] : 1.0;
                candidate_potential += nearest * point_weight;
            }
            if (candidate_potential < best_potential) {
                best_potential = candidate_potential;
                best_trial = trial;
                best_distances = std::move(distances);
            }
        }
        potential = best_potential;
        closest = std::move(best_distances);
        centers.row(center) = X.row(init_rows[static_cast<size_t>(candidates[static_cast<size_t>(best_trial)])]);
    }
    const double repeat_inertia = draw_validation ? validation_inertia(X, validation, centers) : 0.0;
    if (repeat == 0 || repeat_inertia < best_repeat_inertia) {
        best_repeat_inertia = repeat_inertia;
        best_centers = centers;
    }
    }
    return best_centers;
}

}  // namespace

// MiniBatchKMeans implementation

MiniBatchKMeans::MiniBatchKMeans(int n_clusters, int max_iter, double tol, int batch_size, int random_state,
                                 int max_no_improvement, double reassignment_ratio, std::string init,
                                 bool compute_labels, int init_size, int n_init, const VectorXd& sample_weight)
    : n_clusters_(n_clusters), max_iter_(max_iter), tol_(tol), batch_size_(batch_size), random_state_(random_state),
      init_(std::move(init)), fitted_(false), max_no_improvement_(max_no_improvement),
      reassignment_ratio_(reassignment_ratio), compute_labels_(compute_labels), init_size_(init_size), n_init_(n_init),
      sample_weight_(sample_weight) {
    if (init_ != "k-means++" && init_ != "random") {
        throw std::invalid_argument("init must be k-means++ or random");
    }
    if (n_init_ == 0 || n_init_ < -1) {
        throw std::invalid_argument("n_init must be positive or negative for auto");
    }
}

Estimator& MiniBatchKMeans::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, y);
}

Estimator& MiniBatchKMeans::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    if (n_clusters_ < 1 || n_clusters_ > n_samples) {
        throw std::invalid_argument("n_clusters must be in [1, n_samples]");
    }
    if (batch_size_ < 1 || reassignment_ratio_ < 0.0) {
        throw std::invalid_argument("batch_size must be positive and reassignment_ratio must be non-negative");
    }
    const int batch_size = std::min(batch_size_, n_samples);
    int init_size = init_size_ > 0 ? init_size_ : 3 * batch_size;
    if (init_size < n_clusters_) {
        init_size = 3 * n_clusters_;
    }
    init_size = std::min(init_size, n_samples);
    std::vector<double> weights;
    const std::vector<double>* weight_pointer = nullptr;
    if (sample_weight_.size() != 0) {
        if (sample_weight_.size() != n_samples) {
            throw std::invalid_argument("sample_weight must have one value per sample");
        }
        weights.resize(static_cast<size_t>(n_samples));
        for (int row = 0; row < n_samples; ++row) {
            if (sample_weight_(row) < 0.0) {
                throw std::invalid_argument("sample_weight must be non-negative");
            }
            weights[static_cast<size_t>(row)] = sample_weight_(row);
        }
        if (nonconstant_weights(&weights)) {
            weight_pointer = &weights;
        }
    }
    uint32_t seed = 0;
    if (random_state_ >= 0) {
        seed = static_cast<uint32_t>(random_state_);
    } else {
        seed = std::random_device{}();
    }
    NumpyStream random_state(seed);
    cluster_centers_ = initial_centers(X, random_state, init_, n_clusters_, init_size, true, n_init_, weight_pointer);
    counts_.assign(static_cast<size_t>(n_clusters_), 0.0);
    since_reassign_ = 0;
    rng_ready_ = false;
    std::vector<double>& counts = counts_;
    double ewa_inertia = 0.0;
    bool have_ewa = false;
    double ewa_minimum = 0.0;
    bool have_minimum = false;
    int without_improvement = 0;
    const int n_steps = (max_iter_ * n_samples) / batch_size;
    std::vector<double> sample_cdf = probability_cdf(n_samples);
    if (weight_pointer != nullptr) {
        double total = 0.0;
        for (double weight : weights) {
            total += weight;
        }
        if (total <= 0.0) {
            throw std::invalid_argument("sample_weight must contain a positive weight");
        }
        double running = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            running += weights[static_cast<size_t>(row)] / total;
            sample_cdf[static_cast<size_t>(row)] = running;
        }
        const double scale = sample_cdf.back();
        for (double& value : sample_cdf) {
            value /= scale;
        }
    }
    int completed_steps = 0;
    for (int step = 0; step < n_steps; ++step) {
        std::vector<int> batch(static_cast<size_t>(batch_size));
        for (int index = 0; index < batch_size; ++index) {
            int sample = searchsorted_right(sample_cdf, random_state.random());
            if (sample >= n_samples) {
                sample = n_samples - 1;
            }
            batch[static_cast<size_t>(index)] = sample;
        }
        MatrixXd batch_data(batch_size, n_features);
        for (int index = 0; index < batch_size; ++index) {
            batch_data.row(index) = X.row(batch[static_cast<size_t>(index)]);
        }
        const MatrixXd previous = cluster_centers_;
        const double inertia = minibatch_update(cluster_centers_, counts, since_reassign_, batch_data, reassignment_ratio_,
                                                random_state);
        double center_shift = 0.0;
        if (tol_ > 0.0) {
            for (int cluster = 0; cluster < n_clusters_; ++cluster) {
                for (int feature = 0; feature < n_features; ++feature) {
                    const double delta = cluster_centers_(cluster, feature) - previous(cluster, feature);
                    center_shift += delta * delta;
                }
            }
        }
        ++completed_steps;
        const double mean_inertia = inertia / static_cast<double>(batch_size);
        const int reported_step = step + 1;
        if (reported_step == 1) {
            continue;
        }
        if (!have_ewa) {
            ewa_inertia = mean_inertia;
            have_ewa = true;
        } else {
            double alpha = static_cast<double>(batch_size) * 2.0 / (static_cast<double>(n_samples) + 1.0);
            alpha = std::min(alpha, 1.0);
            ewa_inertia = ewa_inertia * (1.0 - alpha) + mean_inertia * alpha;
        }
        if (tol_ > 0.0 && center_shift <= tol_) {
            break;
        }
        if (!have_minimum || ewa_inertia < ewa_minimum) {
            without_improvement = 0;
            ewa_minimum = ewa_inertia;
            have_minimum = true;
        } else {
            ++without_improvement;
        }
        if (max_no_improvement_ >= 0 && without_improvement >= max_no_improvement_) {
            break;
        }
    }
    (void)completed_steps;
    if (compute_labels_) {
        labels_ = VectorXi::Zero(n_samples);
        for (int row = 0; row < n_samples; ++row) {
            double best = std::numeric_limits<double>::infinity();
            int chosen = 0;
            for (int cluster = 0; cluster < n_clusters_; ++cluster) {
                const double distance = plain_squared_distance(X, row, cluster_centers_, cluster);
                if (distance < best) {
                    best = distance;
                    chosen = cluster;
                }
            }
            labels_(row) = chosen;
        }
    } else {
        labels_.resize(0);
    }
    fitted_ = true;
    return *this;
}

Estimator& MiniBatchKMeans::partial_fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (batch_size_ < 1 || reassignment_ratio_ < 0.0) {
        throw std::invalid_argument("batch_size must be positive and reassignment_ratio must be non-negative");
    }
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    uint32_t seed = 0;
    if (random_state_ >= 0) {
        seed = static_cast<uint32_t>(random_state_);
    } else {
        seed = std::random_device{}();
    }
    if (!fitted_) {
        if (n_clusters_ < 1 || n_clusters_ > n_samples) {
            throw std::invalid_argument("n_clusters must be in [1, n_samples]");
        }
        const int batch_size = std::min(batch_size_, n_samples);
        int init_size = init_size_ > 0 ? init_size_ : 3 * batch_size;
        if (init_size < n_clusters_) {
            init_size = 3 * n_clusters_;
        }
        init_size = std::min(init_size, n_samples);
        std::vector<double> weights;
        const std::vector<double>* weight_pointer = nullptr;
        if (sample_weight_.size() != 0) {
            if (sample_weight_.size() != n_samples) {
                throw std::invalid_argument("sample_weight must have one value per sample");
            }
            weights.resize(static_cast<size_t>(n_samples));
            for (int row = 0; row < n_samples; ++row) {
                if (sample_weight_(row) < 0.0) {
                    throw std::invalid_argument("sample_weight must be non-negative");
                }
                weights[static_cast<size_t>(row)] = sample_weight_(row);
            }
            if (nonconstant_weights(&weights)) {
                weight_pointer = &weights;
            }
        }
        NumpyStream random_state(seed);
        cluster_centers_ = initial_centers(X, random_state, init_, n_clusters_, init_size, false, n_init_, weight_pointer);
        counts_.assign(static_cast<size_t>(n_clusters_), 0.0);
        since_reassign_ = 0;
        minibatch_update(cluster_centers_, counts_, since_reassign_, X, reassignment_ratio_, random_state, weight_pointer);
        random_state.capture(rng_key_, rng_position_);
        rng_ready_ = true;
    } else {
        if (n_features != cluster_centers_.cols()) {
            throw std::invalid_argument("partial_fit received a different number of features");
        }
        std::vector<double> weights;
        const std::vector<double>* weight_pointer = nullptr;
        if (sample_weight_.size() != 0) {
            if (sample_weight_.size() != n_samples) {
                throw std::invalid_argument("sample_weight must have one value per sample");
            }
            weights.resize(static_cast<size_t>(n_samples));
            for (int row = 0; row < n_samples; ++row) {
                weights[static_cast<size_t>(row)] = sample_weight_(row);
            }
            if (nonconstant_weights(&weights)) {
                weight_pointer = &weights;
            }
        }
        NumpyStream random_state(seed);
        if (rng_ready_) {
            random_state.restore(rng_key_, rng_position_);
        }
        minibatch_update(cluster_centers_, counts_, since_reassign_, X, reassignment_ratio_, random_state, weight_pointer);
        random_state.capture(rng_key_, rng_position_);
        rng_ready_ = true;
    }
    if (compute_labels_) {
        labels_ = VectorXi::Zero(n_samples);
        for (int row = 0; row < n_samples; ++row) {
            double best = std::numeric_limits<double>::infinity();
            int chosen = 0;
            for (int cluster = 0; cluster < n_clusters_; ++cluster) {
                const double distance = plain_squared_distance(X, row, cluster_centers_, cluster);
                if (distance < best) {
                    best = distance;
                    chosen = cluster;
                }
            }
            labels_(row) = chosen;
        }
    } else {
        labels_.resize(0);
    }
    fitted_ = true;
    return *this;
}

VectorXi MiniBatchKMeans::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return labels_;
}

VectorXi MiniBatchKMeans::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MiniBatchKMeans must be fitted before predict");
    }
    
    VectorXi predictions = VectorXi::Zero(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        double best = std::numeric_limits<double>::infinity();
        int nearest = 0;
        for (int cluster = 0; cluster < n_clusters_; ++cluster) {
            const double distance = plain_squared_distance(X, row, cluster_centers_, cluster);
            if (distance < best) {
                best = distance;
                nearest = cluster;
            }
        }
        predictions(row) = nearest;
    }
    
    return predictions;
}

Params MiniBatchKMeans::get_params() const {
    Params params;
    params["n_clusters"] = std::to_string(n_clusters_);
    params["max_iter"] = std::to_string(max_iter_);
    params["tol"] = std::to_string(tol_);
    params["batch_size"] = std::to_string(batch_size_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& MiniBatchKMeans::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    batch_size_ = utils::get_param_int(params, "batch_size", batch_size_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// SpectralClustering implementation

SpectralClustering::SpectralClustering(
    int n_clusters,
    const std::string& affinity,
    double gamma,
    int n_neighbors,
    int random_state,
    const std::string& eigen_solver,
    int n_components,
    int n_init,
    double eigen_tol,
    const std::string& assign_labels,
    double degree,
    double coef0,
    double kernel_gamma
) : n_clusters_(n_clusters), affinity_(affinity), gamma_(gamma),
    n_neighbors_(n_neighbors), random_state_(random_state), eigen_solver_(eigen_solver),
    n_components_(n_components), n_init_(n_init), eigen_tol_(eigen_tol), assign_labels_(assign_labels),
    degree_(degree), coef0_(coef0), kernel_gamma_(kernel_gamma), fitted_(false) {
    if (n_init_ < 1) {
        throw std::invalid_argument("n_init must be at least 1");
    }
    if (assign_labels_ != "kmeans" && assign_labels_ != "discretize" && assign_labels_ != "cluster_qr") {
        throw std::invalid_argument("assign_labels must be kmeans, discretize, or cluster_qr");
    }
}

MatrixXd SpectralClustering::build_affinity_matrix(const MatrixXd& X) const {
    int n_samples = X.rows();
    MatrixXd affinity = MatrixXd::Zero(n_samples, n_samples);
    
    const double used_gamma = std::isnan(kernel_gamma_) ? gamma_ : kernel_gamma_;
    if (affinity_ == "rbf") {
        for (int i = 0; i < n_samples; ++i) {
            for (int j = 0; j < n_samples; ++j) {
                if (i == j) {
                    affinity(i, j) = 1.0;
                } else {
                    double dist_sq = (X.row(i) - X.row(j)).squaredNorm();
                    affinity(i, j) = std::exp(-used_gamma * dist_sq);
                }
            }
        }
    } else if (affinity_ == "nearest_neighbors" || affinity_ == "precomputed_nearest_neighbors") {
        // KNN-based affinity
        for (int i = 0; i < n_samples; ++i) {
            std::vector<std::pair<double, int>> distances;
            for (int j = 0; j < n_samples; ++j) {
                if (affinity_ == "precomputed_nearest_neighbors") {
                    distances.push_back({X(i, j), j});
                } else if (i != j) {
                    double dist = (X.row(i) - X.row(j)).norm();
                    distances.push_back({dist, j});
                }
            }
            std::sort(distances.begin(), distances.end());
            
            for (int k = 0; k < std::min(n_neighbors_, static_cast<int>(distances.size())); ++k) {
                int j = distances[k].second;
                affinity(i, j) = 1.0;
                affinity(j, i) = 1.0;
            }
        }
        affinity = 0.5 * (affinity + affinity.transpose());
    } else if (affinity_ == "precomputed") {
        if (X.rows() != X.cols()) {
            throw std::invalid_argument("precomputed affinity must be square");
        }
        affinity = X;
    } else if (affinity_ == "linear" || affinity_ == "polynomial" || affinity_ == "sigmoid" || affinity_ == "cosine" ||
               affinity_ == "laplacian") {
        for (int i = 0; i < n_samples; ++i) {
            for (int j = 0; j < n_samples; ++j) {
                if (affinity_ == "laplacian") {
                    affinity(i, j) = std::exp(-used_gamma * (X.row(i) - X.row(j)).lpNorm<1>());
                    continue;
                }
                double dot = 0.0;
                double left_norm = 0.0;
                double right_norm = 0.0;
                for (int feature = 0; feature < X.cols(); ++feature) {
                    dot += X(i, feature) * X(j, feature);
                    left_norm += X(i, feature) * X(i, feature);
                    right_norm += X(j, feature) * X(j, feature);
                }
                if (affinity_ == "linear") {
                    affinity(i, j) = dot;
                } else if (affinity_ == "cosine") {
                    const double denom = std::sqrt(left_norm) * std::sqrt(right_norm);
                    affinity(i, j) = denom == 0.0 ? 0.0 : dot / denom;
                } else if (affinity_ == "polynomial") {
                    affinity(i, j) = std::pow(used_gamma * dot + coef0_, degree_);
                } else {
                    affinity(i, j) = std::tanh(used_gamma * dot + coef0_);
                }
            }
        }
    } else {
        throw std::invalid_argument("affinity is not supported");
    }
    
    return affinity;
}

void SpectralClustering::perform_clustering(const MatrixXd& X) {
    MatrixXd affinity = build_affinity_matrix(X);
    const int n_samples = static_cast<int>(affinity.rows());
    if (n_clusters_ < 1 || n_clusters_ > n_samples) {
        throw std::invalid_argument("n_clusters must be between 1 and the number of samples");
    }

    VectorXd degree = VectorXd::Zero(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        for (int j = 0; j < n_samples; ++j) {
            if (i != j) {
                degree(i) += affinity(i, j);
            }
        }
    }
    VectorXd scale(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        scale(i) = degree(i) > 0.0 ? std::sqrt(degree(i)) : 1.0;
    }

    MatrixXd laplacian = MatrixXd::Identity(n_samples, n_samples);
    for (int i = 0; i < n_samples; ++i) {
        if (degree(i) <= 0.0) {
            continue;
        }
        for (int j = i + 1; j < n_samples; ++j) {
            if (degree(j) <= 0.0) {
                continue;
            }
            const double value = -affinity(i, j) / (scale(i) * scale(j));
            laplacian(i, j) = value;
            laplacian(j, i) = value;
        }
    }

    const int n_embed = n_components_ < 0 ? n_clusters_ : n_components_;
    if (n_embed < 1 || n_embed > n_samples) {
        throw std::invalid_argument("n_components must be between 1 and the number of samples");
    }
    if (eigen_solver_ == "amg") {
        throw std::invalid_argument("eigen_solver amg requires pyamg");
    }
    if (!eigen_solver_.empty() && eigen_solver_ != "arpack" && eigen_solver_ != "lobpcg") {
        throw std::invalid_argument("eigen_solver must be arpack, lobpcg, or amg");
    }
    MatrixXd embedding(n_samples, n_embed);
    const bool dense_solver = eigen_solver_.empty() || eigen_solver_ == "arpack";
    const bool small_lobpcg = eigen_solver_ == "lobpcg" && n_samples < 5 * n_embed + 1;
    if ((dense_solver && eigen_tol_ < 0.0) || small_lobpcg) {
        Eigen::SelfAdjointEigenSolver<MatrixXd> solver(laplacian);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("Spectral clustering failed to decompose the Laplacian");
        }
        embedding = solver.eigenvectors().leftCols(n_embed);
    } else {
        const double tolerance = eigen_tol_ < 0.0 ? 1e-6 : eigen_tol_;
        MatrixXd basis = MatrixXd::Zero(n_samples, n_embed);
        uint32_t state = static_cast<uint32_t>(std::max(random_state_, 0));
        for (int column = 0; column < n_embed; ++column) {
            for (int row = 0; row < n_samples; ++row) {
                state = 1664525u * state + 1013904223u;
                basis(row, column) = static_cast<double>(state >> 8) / 16777216.0 - 0.5;
            }
        }
        MatrixXd shifted = laplacian;
        for (int row = 0; row < n_samples; ++row) {
            shifted(row, row) += 1e-5;
        }
        for (int iteration = 0; iteration < 40; ++iteration) {
            MatrixXd next = MatrixXd::Zero(n_samples, n_embed);
            for (int column = 0; column < n_embed; ++column) {
                VectorXd solution = basis.col(column);
                for (int sweep = 0; sweep < 8; ++sweep) {
                    for (int row = 0; row < n_samples; ++row) {
                        double value = solution(row);
                        for (int column_index = 0; column_index < n_samples; ++column_index) {
                            if (column_index != row) {
                                value -= shifted(row, column_index) * solution(column_index);
                            }
                        }
                        solution(row) = value / shifted(row, row);
                    }
                }
                next.col(column) = solution;
            }
            for (int column = 0; column < n_embed; ++column) {
                for (int earlier = 0; earlier < column; ++earlier) {
                    double projection = 0.0;
                    for (int row = 0; row < n_samples; ++row) {
                        projection += next(row, column) * next(row, earlier);
                    }
                    for (int row = 0; row < n_samples; ++row) {
                        next(row, column) -= projection * next(row, earlier);
                    }
                }
                double norm = 0.0;
                for (int row = 0; row < n_samples; ++row) {
                    norm += next(row, column) * next(row, column);
                }
                norm = std::sqrt(norm);
                if (norm > 0.0) {
                    for (int row = 0; row < n_samples; ++row) {
                        next(row, column) /= norm;
                    }
                }
            }
            double change = 0.0;
            for (int row = 0; row < n_samples; ++row) {
                for (int column = 0; column < n_embed; ++column) {
                    const double delta = next(row, column) - basis(row, column);
                    change += delta * delta;
                }
            }
            basis = next;
            if (change <= tolerance) {
                break;
            }
        }
        embedding = basis;
    }
    embedding.array().colwise() /= scale.array();
    for (int component = 0; component < n_embed; ++component) {
        int pivot = 0;
        double peak = std::abs(embedding(0, component));
        for (int row = 1; row < n_samples; ++row) {
            const double magnitude = std::abs(embedding(row, component));
            if (magnitude > peak) {
                peak = magnitude;
                pivot = row;
            }
        }
        if (embedding(pivot, component) < 0.0) {
            embedding.col(component) *= -1.0;
        }
    }
    embedding_ = embedding;

    if (assign_labels_ == "kmeans") {
        const KMeansSolution solution =
            run_kmeans(embedding_, n_clusters_, 300, 1e-4, "k-means++", random_state_, n_init_, "lloyd", VectorXd());
        labels_ = solution.labels;
    } else if (assign_labels_ == "cluster_qr") {
        const int width = static_cast<int>(embedding_.cols());
        Eigen::ColPivHouseholderQR<MatrixXd> qr(embedding_.transpose());
        std::vector<int> pivots(static_cast<size_t>(width));
        for (int index = 0; index < width; ++index) {
            pivots[static_cast<size_t>(index)] = qr.colsPermutation().indices()(index);
        }
        MatrixXd selected(width, width);
        for (int row = 0; row < width; ++row) {
            selected.row(row) = embedding_.row(pivots[static_cast<size_t>(row)]);
        }
        Eigen::JacobiSVD<MatrixXd> svd(selected.transpose(), Eigen::ComputeThinU | Eigen::ComputeThinV);
        MatrixXd rotated = embedding_ * (svd.matrixU() * svd.matrixV().transpose());
        labels_ = VectorXi::Zero(n_samples);
        for (int row = 0; row < n_samples; ++row) {
            int best = 0;
            double peak = std::abs(rotated(row, 0));
            for (int column = 1; column < width; ++column) {
                const double value = std::abs(rotated(row, column));
                if (value > peak) {
                    peak = value;
                    best = column;
                }
            }
            labels_(row) = best;
        }
    } else {
        MatrixXd vectors = embedding_;
        const double norm_ones = std::sqrt(static_cast<double>(n_samples));
        for (int column = 0; column < vectors.cols(); ++column) {
            double norm = 0.0;
            for (int row = 0; row < n_samples; ++row) {
                norm += vectors(row, column) * vectors(row, column);
            }
            norm = std::sqrt(norm);
            if (norm > 0.0) {
                for (int row = 0; row < n_samples; ++row) {
                    vectors(row, column) = vectors(row, column) / norm * norm_ones;
                }
            }
            if (vectors(0, column) != 0.0) {
                const double sign = vectors(0, column) > 0.0 ? -1.0 : 1.0;
                for (int row = 0; row < n_samples; ++row) {
                    vectors(row, column) *= sign;
                }
            }
        }
        for (int row = 0; row < n_samples; ++row) {
            double norm = 0.0;
            for (int column = 0; column < vectors.cols(); ++column) {
                norm += vectors(row, column) * vectors(row, column);
            }
            norm = std::sqrt(norm);
            if (norm > 0.0) {
                for (int column = 0; column < vectors.cols(); ++column) {
                    vectors(row, column) /= norm;
                }
            }
        }
        std::mt19937 generator(static_cast<unsigned>(std::max(random_state_, 0)));
        std::uniform_int_distribution<int> pick(0, n_samples - 1);
        const int width = static_cast<int>(vectors.cols());
        MatrixXd rotation = MatrixXd::Zero(width, width);
        rotation.col(0) = vectors.row(pick(generator)).transpose();
        std::vector<double> accumulated(static_cast<size_t>(n_samples), 0.0);
        for (int column = 1; column < width; ++column) {
            for (int row = 0; row < n_samples; ++row) {
                double dot = 0.0;
                for (int feature = 0; feature < width; ++feature) {
                    dot += vectors(row, feature) * rotation(feature, column - 1);
                }
                accumulated[static_cast<size_t>(row)] += std::abs(dot);
            }
            int chosen = 0;
            for (int row = 1; row < n_samples; ++row) {
                if (accumulated[static_cast<size_t>(row)] < accumulated[static_cast<size_t>(chosen)]) {
                    chosen = row;
                }
            }
            rotation.col(column) = vectors.row(chosen).transpose();
        }
        labels_ = VectorXi::Zero(n_samples);
        double last_objective = 0.0;
        for (int iteration = 0; iteration < 20; ++iteration) {
            MatrixXd discrete = vectors * rotation;
            for (int row = 0; row < n_samples; ++row) {
                int best = 0;
                double peak = discrete(row, 0);
                for (int column = 1; column < width; ++column) {
                    if (discrete(row, column) > peak) {
                        peak = discrete(row, column);
                        best = column;
                    }
                }
                labels_(row) = best;
            }
            MatrixXd aligned = MatrixXd::Zero(width, n_samples);
            for (int row = 0; row < n_samples; ++row) {
                aligned(labels_(row), row) = 1.0;
            }
            Eigen::JacobiSVD<MatrixXd> svd(aligned * vectors, Eigen::ComputeThinU | Eigen::ComputeThinV);
            double singular_sum = 0.0;
            for (int index = 0; index < svd.singularValues().size(); ++index) {
                singular_sum += svd.singularValues()(index);
            }
            const double objective = 2.0 * (static_cast<double>(n_samples) - singular_sum);
            rotation = svd.matrixV() * svd.matrixU().transpose();
            if (std::abs(objective - last_objective) < std::numeric_limits<double>::epsilon() && iteration > 0) {
                break;
            }
            last_objective = objective;
        }
    }
}

Estimator& SpectralClustering::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X(X);
    
    perform_clustering(X);
    
    fitted_ = true;
    return *this;
}

VectorXi SpectralClustering::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return labels_;
}

Params SpectralClustering::get_params() const {
    Params params;
    params["n_clusters"] = std::to_string(n_clusters_);
    params["affinity"] = affinity_;
    params["gamma"] = std::to_string(gamma_);
    params["n_neighbors"] = std::to_string(n_neighbors_);
    params["random_state"] = std::to_string(random_state_);
    params["eigen_solver"] = eigen_solver_.empty() ? "None" : eigen_solver_;
    params["n_components"] = n_components_ < 0 ? "None" : std::to_string(n_components_);
    params["n_init"] = std::to_string(n_init_);
    params["eigen_tol"] = eigen_tol_ < 0.0 ? "auto" : std::to_string(eigen_tol_);
    params["assign_labels"] = assign_labels_;
    params["degree"] = std::to_string(degree_);
    params["coef0"] = std::to_string(coef0_);
    return params;
}

Estimator& SpectralClustering::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    affinity_ = utils::get_param_string(params, "affinity", affinity_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    n_neighbors_ = utils::get_param_int(params, "n_neighbors", n_neighbors_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    if (params.count("eigen_solver")) {
        const std::string& value = params.at("eigen_solver");
        eigen_solver_ = value == "None" ? "" : value;
    }
    if (params.count("n_components")) {
        const std::string& value = params.at("n_components");
        n_components_ = value == "None" ? -1 : std::stoi(value);
    }
    n_init_ = utils::get_param_int(params, "n_init", n_init_);
    if (params.count("eigen_tol")) {
        const std::string& value = params.at("eigen_tol");
        eigen_tol_ = value == "auto" ? -1.0 : std::stod(value);
    }
    assign_labels_ = utils::get_param_string(params, "assign_labels", assign_labels_);
    degree_ = utils::get_param_double(params, "degree", degree_);
    coef0_ = utils::get_param_double(params, "coef0", coef0_);
    if (params.count("kernel_gamma")) {
        const std::string& value = params.at("kernel_gamma");
        kernel_gamma_ = value == "None" ? std::numeric_limits<double>::quiet_NaN() : std::stod(value);
    }
    return *this;
}

// MeanShift implementation
MeanShift::MeanShift(double bandwidth, const std::vector<VectorXd>& seeds, bool bin_seeding,
                     int min_bin_freq, bool cluster_all, int max_iter)
    : bandwidth_(bandwidth), seeds_(seeds), bin_seeding_(bin_seeding),
      min_bin_freq_(min_bin_freq), cluster_all_(cluster_all), max_iter_(max_iter), fitted_(false) {}

namespace {

VectorXd as_column(const Eigen::Ref<const VectorXd>& point) {
    return point;
}

VectorXd row_as_column(const ingenuityml::MatrixXd& X, int row) {
    return X.row(row).transpose();
}

double euclidean(const VectorXd& left, const VectorXd& right) {
    return (left - right).norm();
}

struct ShiftedSeed {
    VectorXd mean;
    int points = 0;
    int iterations = 0;
};

ShiftedSeed shift_seed(const ingenuityml::MatrixXd& X, VectorXd mean, double bandwidth, int max_iter) {
    const double stop = 1e-3 * bandwidth;
    int completed = 0;
    int points = 0;
    const int n_features = static_cast<int>(mean.size());
    while (true) {
        std::vector<int> neighbors;
        for (int row = 0; row < X.rows(); ++row) {
            if (euclidean(row_as_column(X, row), mean) <= bandwidth) {
                neighbors.push_back(row);
            }
        }
        if (neighbors.empty()) {
            return {std::move(mean), 0, completed};
        }
        VectorXd next = VectorXd::Zero(n_features);
        for (int row : neighbors) {
            next += row_as_column(X, row);
        }
        next /= static_cast<double>(neighbors.size());
        points = static_cast<int>(neighbors.size());
        const double movement = euclidean(next, mean);
        mean = std::move(next);
        if (movement <= stop || completed == max_iter) {
            break;
        }
        ++completed;
    }
    return {std::move(mean), points, completed};
}

std::vector<double> coordinate_key(const VectorXd& point) {
    std::vector<double> key(static_cast<size_t>(point.size()));
    for (int index = 0; index < point.size(); ++index) {
        key[static_cast<size_t>(index)] = point(index);
    }
    return key;
}

std::vector<VectorXd> bin_seeds(const ingenuityml::MatrixXd& X, double bin_size, int min_bin_freq) {
    if (bin_size == 0.0) {
        std::vector<VectorXd> points;
        points.reserve(static_cast<size_t>(X.rows()));
        for (int row = 0; row < X.rows(); ++row) {
            points.push_back(row_as_column(X, row));
        }
        return points;
    }
    struct Key {
        std::vector<float> bins;
        bool operator<(const Key& other) const { return bins < other.bins; }
    };
    std::map<Key, int> counts;
    std::vector<Key> order;
    for (int row = 0; row < X.rows(); ++row) {
        Key key;
        key.bins.resize(static_cast<size_t>(X.cols()));
        for (int column = 0; column < X.cols(); ++column) {
            key.bins[static_cast<size_t>(column)] = static_cast<float>(std::nearbyint(X(row, column) / bin_size));
        }
        if (counts.emplace(key, 1).second) {
            order.push_back(key);
        } else {
            counts[key] += 1;
        }
    }
    if (static_cast<int>(order.size()) == X.rows()) {
        return bin_seeds(X, 0.0, min_bin_freq);
    }
    std::vector<VectorXd> seeds;
    for (const Key& key : order) {
        if (counts[key] < min_bin_freq) {
            continue;
        }
        VectorXd seed(X.cols());
        for (int column = 0; column < X.cols(); ++column) {
            seed(column) = static_cast<double>(key.bins[static_cast<size_t>(column)]) * bin_size;
        }
        seeds.push_back(std::move(seed));
    }
    return seeds;
}

}  // namespace

Estimator& MeanShift::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    const int n_samples = static_cast<int>(X.rows());
    const int n_features = static_cast<int>(X.cols());
    const double bandwidth = bandwidth_ > 0.0 ? bandwidth_ : estimate_bandwidth(X);
    if (!(bandwidth > 0.0)) {
        throw std::invalid_argument("bandwidth must be positive");
    }

    std::vector<VectorXd> seeds;
    if (!seeds_.empty()) {
        seeds = seeds_;
    } else if (bin_seeding_) {
        seeds = bin_seeds(X, bandwidth, min_bin_freq_);
    } else {
        seeds = bin_seeds(X, 0.0, min_bin_freq_);
    }
    if (seeds.empty()) {
        throw std::invalid_argument("No point was within bandwidth of any seed. Try a different seeding strategy or increase the bandwidth.");
    }

    std::map<std::vector<double>, int> intensity;
    for (const VectorXd& seed : seeds) {
        const ShiftedSeed shifted = shift_seed(X, as_column(seed), bandwidth, max_iter_);
        if (shifted.points > 0) {
            intensity[coordinate_key(shifted.mean)] = shifted.points;
        }
    }
    if (intensity.empty()) {
        throw std::invalid_argument("No point was within bandwidth of any seed. Try a different seeding strategy or increase the bandwidth.");
    }

    std::vector<std::pair<std::vector<double>, int>> ranked(intensity.begin(), intensity.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& left, const auto& right) {
        if (left.second != right.second) {
            return left.second > right.second;
        }
        return left.first > right.first;
    });
    std::vector<VectorXd> sorted_centers;
    sorted_centers.reserve(ranked.size());
    for (const auto& entry : ranked) {
        VectorXd center(n_features);
        for (int column = 0; column < n_features; ++column) {
            center(column) = entry.first[static_cast<size_t>(column)];
        }
        sorted_centers.push_back(std::move(center));
    }
    std::vector<char> unique(sorted_centers.size(), 1);
    for (size_t index = 0; index < sorted_centers.size(); ++index) {
        if (!unique[index]) {
            continue;
        }
        for (size_t neighbor = 0; neighbor < sorted_centers.size(); ++neighbor) {
            if (euclidean(sorted_centers[index], sorted_centers[neighbor]) <= bandwidth) {
                unique[neighbor] = 0;
            }
        }
        unique[index] = 1;
    }
    std::vector<VectorXd> centers;
    for (size_t index = 0; index < sorted_centers.size(); ++index) {
        if (unique[index]) {
            centers.push_back(sorted_centers[index]);
        }
    }
    cluster_centers_ = MatrixXd(static_cast<Eigen::Index>(centers.size()), n_features);
    for (size_t index = 0; index < centers.size(); ++index) {
        cluster_centers_.row(static_cast<Eigen::Index>(index)) = centers[index].transpose();
    }

    labels_ = VectorXi::Constant(n_samples, -1);
    for (int row = 0; row < n_samples; ++row) {
        double best = std::numeric_limits<double>::infinity();
        int label = 0;
        const VectorXd point = row_as_column(X, row);
        for (size_t index = 0; index < centers.size(); ++index) {
            const double distance = euclidean(point, centers[index]);
            if (distance < best) {
                best = distance;
                label = static_cast<int>(index);
            }
        }
        if (cluster_all_ || best <= bandwidth) {
            labels_(row) = label;
        }
    }
    fitted_ = true;
    return *this;
}

VectorXi MeanShift::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return labels_;
}

VectorXi MeanShift::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("MeanShift must be fitted before predict");
    }
    
    int n_samples = X.rows();
    int n_clusters = cluster_centers_.rows();
    VectorXi predictions(n_samples);
    
    for (int i = 0; i < n_samples; ++i) {
        double min_dist = std::numeric_limits<double>::max();
        int best_cluster = 0;
        for (int j = 0; j < n_clusters; ++j) {
            double dist = (X.row(i) - cluster_centers_.row(j)).norm();
            if (dist < min_dist) {
                min_dist = dist;
                best_cluster = j;
            }
        }
        predictions(i) = best_cluster;
    }
    
    return predictions;
}

double MeanShift::estimate_bandwidth(const MatrixXd& X) const {
    const int n_samples = static_cast<int>(X.rows());
    int n_neighbors = static_cast<int>(static_cast<double>(n_samples) * 0.3);
    if (n_neighbors < 1) {
        n_neighbors = 1;
    }
    double total = 0.0;
    std::vector<double> distances(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        for (int other = 0; other < n_samples; ++other) {
            distances[static_cast<size_t>(other)] = (X.row(row) - X.row(other)).norm();
        }
        std::nth_element(distances.begin(), distances.begin() + (n_neighbors - 1), distances.end());
        total += distances[static_cast<size_t>(n_neighbors - 1)];
    }
    return total / static_cast<double>(n_samples);
}

std::vector<VectorXd> MeanShift::mean_shift_single_seed(const MatrixXd& X, const VectorXd& seed) const {
    const double bandwidth = bandwidth_ > 0.0 ? bandwidth_ : estimate_bandwidth(X);
    const ShiftedSeed shifted = shift_seed(X, as_column(seed), bandwidth, max_iter_);
    if (shifted.points == 0) {
        return {};
    }
    return {shifted.mean};
}

Params MeanShift::get_params() const {
    return {
        {"bandwidth", std::to_string(bandwidth_)},
        {"bin_seeding", bin_seeding_ ? "true" : "false"},
        {"min_bin_freq", std::to_string(min_bin_freq_)},
        {"cluster_all", cluster_all_ ? "true" : "false"},
        {"max_iter", std::to_string(max_iter_)}
    };
}

Estimator& MeanShift::set_params(const Params& params) {
    if (params.count("bandwidth")) bandwidth_ = std::stod(params.at("bandwidth"));
    if (params.count("bin_seeding")) bin_seeding_ = (params.at("bin_seeding") == "true");
    if (params.count("min_bin_freq")) min_bin_freq_ = std::stoi(params.at("min_bin_freq"));
    if (params.count("cluster_all")) cluster_all_ = (params.at("cluster_all") == "true");
    if (params.count("max_iter")) max_iter_ = std::stoi(params.at("max_iter"));
    return *this;
}

namespace {

double around_decimals(double value, int decimals) {
    if (!std::isfinite(value)) {
        return value;
    }
    const double scale = std::pow(10.0, decimals);
    return std::nearbyint(value * scale) / scale;
}

double row_distance(const ingenuityml::MatrixXd& X, int left, int right, const std::string& metric, double p,
                    const ingenuityml::VectorXd& weights) {
    if (left == right) {
        return 0.0;
    }
    const int features = static_cast<int>(X.cols());
    const bool weighted = weights.size() != 0;
    std::string effective = metric == "l2" ? "euclidean" : metric;
    if (effective == "minkowski" && !weighted) {
        if (p == 1.0) {
            effective = "manhattan";
        } else if (p == 2.0) {
            effective = "euclidean";
        } else if (std::isinf(p)) {
            effective = "chebyshev";
        }
    }
    if (effective == "euclidean" && !weighted) {
        return (X.row(left) - X.row(right)).norm();
    }
    if (effective == "manhattan" && !weighted) {
        return (X.row(left) - X.row(right)).cwiseAbs().sum();
    }
    if (effective == "chebyshev" && !weighted) {
        return (X.row(left) - X.row(right)).cwiseAbs().maxCoeff();
    }
    if (effective != "minkowski" && effective != "euclidean" && effective != "manhattan" && effective != "chebyshev") {
        throw std::invalid_argument("Unsupported metric: " + metric);
    }
    if (!(p > 0.0) && !std::isinf(p)) {
        throw std::invalid_argument("p must be positive");
    }
    if (std::isinf(p)) {
        double distance = 0.0;
        for (int feature = 0; feature < features; ++feature) {
            double term = std::abs(X(left, feature) - X(right, feature));
            if (weighted) {
                term *= weights(feature);
            }
            distance = std::max(distance, term);
        }
        return distance;
    }
    double distance = 0.0;
    for (int feature = 0; feature < features; ++feature) {
        double term = std::pow(std::abs(X(left, feature) - X(right, feature)), p);
        if (weighted) {
            term *= weights(feature);
        }
        distance += term;
    }
    return std::pow(distance, 1.0 / p);
}

int resolved_count(double requested, int n_samples) {
    if (requested <= 1.0) {
        return std::max(2, static_cast<int>(requested * static_cast<double>(n_samples)));
    }
    return static_cast<int>(requested);
}

struct SteepArea {
    int start = 0;
    int end = 0;
    double mib = 0.0;
};

int extend_region(const std::vector<char>& steep, const std::vector<char>& xward, int start, int min_samples) {
    const int n_samples = static_cast<int>(steep.size());
    int non_xward = 0;
    int index = start;
    int end = start;
    while (index < n_samples) {
        if (steep[static_cast<size_t>(index)]) {
            non_xward = 0;
            end = index;
        } else if (!xward[static_cast<size_t>(index)]) {
            ++non_xward;
            if (non_xward > min_samples) {
                break;
            }
        } else {
            return end;
        }
        ++index;
    }
    return end;
}

std::vector<SteepArea> filter_steep_areas(const std::vector<SteepArea>& areas, double mib, double xi_complement,
                                          const std::vector<double>& reachability) {
    if (std::isinf(mib)) {
        return {};
    }
    std::vector<SteepArea> kept;
    for (SteepArea area : areas) {
        if (mib <= reachability[static_cast<size_t>(area.start)] * xi_complement) {
            area.mib = std::max(area.mib, mib);
            kept.push_back(area);
        }
    }
    return kept;
}

std::pair<int, int> correct_predecessor(const std::vector<double>& reachability, const std::vector<int>& predecessor,
                                        const std::vector<int>& ordering, int start, int end) {
    while (start < end) {
        if (reachability[static_cast<size_t>(start)] > reachability[static_cast<size_t>(end)]) {
            return {start, end};
        }
        const int predecessor_end = predecessor[static_cast<size_t>(end)];
        for (int index = start; index < end; ++index) {
            if (predecessor_end == ordering[static_cast<size_t>(index)]) {
                return {start, end};
            }
        }
        --end;
    }
    return {-1, -1};
}

std::vector<std::pair<int, int>> xi_clusters(const std::vector<double>& ordered_reachability,
                                             const std::vector<int>& ordered_predecessor,
                                             const std::vector<int>& ordering, double xi, int min_samples,
                                             int min_cluster_size, bool predecessor_correction) {
    std::vector<double> reachability = ordered_reachability;
    reachability.push_back(std::numeric_limits<double>::infinity());
    const double xi_complement = 1.0 - xi;
    const int n_points = static_cast<int>(ordered_reachability.size());
    std::vector<char> steep_up(static_cast<size_t>(n_points), 0);
    std::vector<char> steep_down(static_cast<size_t>(n_points), 0);
    std::vector<char> downward(static_cast<size_t>(n_points), 0);
    std::vector<char> upward(static_cast<size_t>(n_points), 0);
    std::vector<int> steep_indices;
    for (int index = 0; index < n_points; ++index) {
        const double ratio = reachability[static_cast<size_t>(index)] / reachability[static_cast<size_t>(index + 1)];
        steep_up[static_cast<size_t>(index)] = ratio <= xi_complement;
        steep_down[static_cast<size_t>(index)] = ratio >= 1.0 / xi_complement;
        downward[static_cast<size_t>(index)] = ratio > 1.0;
        upward[static_cast<size_t>(index)] = ratio < 1.0;
        if (steep_up[static_cast<size_t>(index)] || steep_down[static_cast<size_t>(index)]) {
            steep_indices.push_back(index);
        }
    }
    std::vector<SteepArea> areas;
    std::vector<std::pair<int, int>> clusters;
    int index = 0;
    double mib = 0.0;
    for (int steep_index : steep_indices) {
        if (steep_index < index) {
            continue;
        }
        double slice_max = reachability[static_cast<size_t>(index)];
        for (int cursor = index; cursor <= steep_index; ++cursor) {
            slice_max = std::max(slice_max, reachability[static_cast<size_t>(cursor)]);
        }
        mib = std::max(mib, slice_max);
        if (steep_down[static_cast<size_t>(steep_index)]) {
            areas = filter_steep_areas(areas, mib, xi_complement, reachability);
            const int end = extend_region(steep_down, upward, steep_index, min_samples);
            areas.push_back(SteepArea{steep_index, end, 0.0});
            index = end + 1;
            mib = reachability[static_cast<size_t>(index)];
        } else {
            areas = filter_steep_areas(areas, mib, xi_complement, reachability);
            const int upward_end = extend_region(steep_up, downward, steep_index, min_samples);
            index = upward_end + 1;
            mib = reachability[static_cast<size_t>(index)];
            std::vector<std::pair<int, int>> found;
            for (const SteepArea& area : areas) {
                int cluster_start = area.start;
                int cluster_end = upward_end;
                if (reachability[static_cast<size_t>(cluster_end + 1)] * xi_complement < area.mib) {
                    continue;
                }
                const double down_max = reachability[static_cast<size_t>(area.start)];
                if (down_max * xi_complement >= reachability[static_cast<size_t>(cluster_end + 1)]) {
                    while (reachability[static_cast<size_t>(cluster_start + 1)] > reachability[static_cast<size_t>(cluster_end + 1)] &&
                           cluster_start < area.end) {
                        ++cluster_start;
                    }
                } else if (reachability[static_cast<size_t>(cluster_end + 1)] * xi_complement >= down_max) {
                    while (reachability[static_cast<size_t>(cluster_end - 1)] > down_max && cluster_end > steep_index) {
                        --cluster_end;
                    }
                }
                if (predecessor_correction) {
                    const auto corrected = correct_predecessor(reachability, ordered_predecessor, ordering, cluster_start, cluster_end);
                    cluster_start = corrected.first;
                    cluster_end = corrected.second;
                }
                if (cluster_start < 0) {
                    continue;
                }
                if (cluster_end - cluster_start + 1 < min_cluster_size) {
                    continue;
                }
                if (cluster_start > area.end || cluster_end < steep_index) {
                    continue;
                }
                found.emplace_back(cluster_start, cluster_end);
            }
            std::reverse(found.begin(), found.end());
            clusters.insert(clusters.end(), found.begin(), found.end());
        }
    }
    return clusters;
}

}  // namespace

// OPTICS implementation
OPTICS::OPTICS(int min_samples, double max_eps, const std::string& metric, double eps, const std::string& cluster_method,
               double xi, bool predecessor_correction, int min_cluster_size, double p, const VectorXd& feature_weights,
               const std::string& algorithm, int leaf_size)
    : min_samples_(min_samples), max_eps_(max_eps), metric_(metric), eps_(eps), cluster_method_(cluster_method), xi_(xi),
      predecessor_correction_(predecessor_correction), min_cluster_size_(min_cluster_size), p_(p),
      feature_weights_(feature_weights), algorithm_(algorithm), leaf_size_(leaf_size), fitted_(false) {
    if (algorithm_ != "auto" && algorithm_ != "brute" && algorithm_ != "kd_tree" && algorithm_ != "ball_tree") {
        throw std::invalid_argument("algorithm must be 'auto', 'brute', 'kd_tree', or 'ball_tree'");
    }
    if (leaf_size_ < 1) {
        throw std::invalid_argument("leaf_size must be positive");
    }
    if (feature_weights_.size() != 0 && algorithm_ != "brute") {
        throw std::invalid_argument("metric_params w is only valid for algorithm='brute'");
    }
}

Estimator& OPTICS::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (metric_ != "euclidean" && metric_ != "minkowski" && metric_ != "l2" && metric_ != "manhattan" &&
        metric_ != "chebyshev") {
        throw std::invalid_argument("Unsupported metric: " + metric_);
    }
    if (feature_weights_.size() != 0 && feature_weights_.size() != X.cols()) {
        throw std::invalid_argument("metric_params w must have one weight per feature");
    }
    const int n_samples = static_cast<int>(X.rows());
    const int min_samples = resolved_count(min_samples_, n_samples);
    if (min_samples < 2) {
        throw std::invalid_argument("min_samples must be at least 2");
    }
    if (min_samples > n_samples) {
        throw std::invalid_argument("min_samples cannot exceed the number of samples");
    }
    reachability_ = VectorXd::Constant(n_samples, std::numeric_limits<double>::infinity());
    predecessor_ = VectorXi::Constant(n_samples, -1);
    core_distances_ = VectorXd::Constant(n_samples, std::numeric_limits<double>::infinity());
    ordering_ = VectorXi::Zero(n_samples);
    std::vector<double> distances(static_cast<size_t>(n_samples));
    for (int row = 0; row < n_samples; ++row) {
        for (int other = 0; other < n_samples; ++other) {
            distances[static_cast<size_t>(other)] = row_distance(X, row, other, metric_, p_, feature_weights_);
        }
        std::nth_element(distances.begin(), distances.begin() + (min_samples - 1), distances.end());
        double core = distances[static_cast<size_t>(min_samples - 1)];
        if (core > max_eps_) {
            core = std::numeric_limits<double>::infinity();
        }
        core_distances_(row) = around_decimals(core, 15);
    }
    std::vector<char> processed(static_cast<size_t>(n_samples), 0);
    for (int order_index = 0; order_index < n_samples; ++order_index) {
        int point = -1;
        double best = std::numeric_limits<double>::infinity();
        for (int index = 0; index < n_samples; ++index) {
            if (processed[static_cast<size_t>(index)]) {
                continue;
            }
            if (point < 0 || reachability_(index) < best) {
                best = reachability_(index);
                point = index;
            }
        }
        processed[static_cast<size_t>(point)] = 1;
        ordering_(order_index) = point;
        if (!std::isfinite(core_distances_(point))) {
            continue;
        }
        for (int neighbor = 0; neighbor < n_samples; ++neighbor) {
            if (processed[static_cast<size_t>(neighbor)]) {
                continue;
            }
            const double distance = row_distance(X, point, neighbor, metric_, p_, feature_weights_);
            if (distance > max_eps_) {
                continue;
            }
            const double reach = around_decimals(std::max(distance, core_distances_(point)), 15);
            if (reach < reachability_(neighbor)) {
                reachability_(neighbor) = reach;
                predecessor_(neighbor) = point;
            }
        }
    }
    labels_ = VectorXi::Constant(n_samples, -1);
    if (cluster_method_ == "dbscan") {
        const double eps = eps_ < 0.0 ? max_eps_ : eps_;
        if (eps > max_eps_) {
            throw std::invalid_argument("eps must be smaller than or equal to max_eps");
        }
        int cumulative = 0;
        for (int index = 0; index < n_samples; ++index) {
            const int sample = ordering_(index);
            const bool far = reachability_(sample) > eps;
            const bool near_core = core_distances_(sample) <= eps;
            if (far && near_core) {
                ++cumulative;
            }
            labels_(sample) = cumulative - 1;
        }
        for (int sample = 0; sample < n_samples; ++sample) {
            if (reachability_(sample) > eps && !(core_distances_(sample) <= eps)) {
                labels_(sample) = -1;
            }
        }
    } else if (cluster_method_ == "xi") {
        int min_cluster = min_cluster_size_ < 0.0 ? min_samples : resolved_count(min_cluster_size_, n_samples);
        if (min_cluster < 2) {
            min_cluster = 2;
        }
        std::vector<double> ordered_reach(static_cast<size_t>(n_samples));
        std::vector<int> ordered_predecessor(static_cast<size_t>(n_samples));
        std::vector<int> ordering(static_cast<size_t>(n_samples));
        for (int index = 0; index < n_samples; ++index) {
            const int sample = ordering_(index);
            ordered_reach[static_cast<size_t>(index)] = reachability_(sample);
            ordered_predecessor[static_cast<size_t>(index)] = predecessor_(sample);
            ordering[static_cast<size_t>(index)] = sample;
        }
        const auto clusters = xi_clusters(ordered_reach, ordered_predecessor, ordering, xi_, min_samples, min_cluster,
                                           predecessor_correction_);
        std::vector<int> ordered_labels(static_cast<size_t>(n_samples), -1);
        int label = 0;
        for (const auto& cluster : clusters) {
            bool occupied = false;
            for (int index = cluster.first; index <= cluster.second; ++index) {
                if (ordered_labels[static_cast<size_t>(index)] != -1) {
                    occupied = true;
                    break;
                }
            }
            if (!occupied) {
                for (int index = cluster.first; index <= cluster.second; ++index) {
                    ordered_labels[static_cast<size_t>(index)] = label;
                }
                ++label;
            }
        }
        for (int index = 0; index < n_samples; ++index) {
            labels_(ordering_(index)) = ordered_labels[static_cast<size_t>(index)];
        }
    } else {
        throw std::invalid_argument("cluster_method must be 'xi' or 'dbscan'");
    }
    fitted_ = true;
    return *this;
}

VectorXi OPTICS::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return labels_;
}

VectorXi OPTICS::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("OPTICS must be fitted before predict");
    }
    return labels_;
}

double OPTICS::compute_core_distance(const MatrixXd& X, int point_idx, const std::vector<int>& neighbors) const {
    if (neighbors.size() < min_samples_) {
        return std::numeric_limits<double>::infinity();
    }
    
    std::vector<double> distances;
    for (int neighbor : neighbors) {
        distances.push_back((X.row(point_idx) - X.row(neighbor)).norm());
    }
    
    std::sort(distances.begin(), distances.end());
    return distances[min_samples_ - 1];
}

std::vector<int> OPTICS::get_neighbors(const MatrixXd& X, int point_idx, double radius) const {
    std::vector<int> neighbors;
    for (int i = 0; i < X.rows(); ++i) {
        if (i != point_idx && (X.row(point_idx) - X.row(i)).norm() <= radius) {
            neighbors.push_back(i);
        }
    }
    return neighbors;
}

void OPTICS::extract_clusters() {
    if (eps_ <= 0) return;
    
    int cluster_id = 0;
    for (int i = 0; i < reachability_.size(); ++i) {
        if (reachability_(i) <= eps_) {
            if (labels_(i) == -1) {
                labels_(i) = cluster_id++;
            }
        }
    }
}

Params OPTICS::get_params() const {
    return {
        {"min_samples", std::to_string(min_samples_)},
        {"max_eps", std::to_string(max_eps_)},
        {"metric", metric_},
        {"eps", std::to_string(eps_)},
        {"p", std::to_string(p_)},
        {"algorithm", algorithm_},
        {"leaf_size", std::to_string(leaf_size_)}
    };
}

Estimator& OPTICS::set_params(const Params& params) {
    if (params.count("min_samples")) min_samples_ = std::stod(params.at("min_samples"));
    if (params.count("max_eps")) max_eps_ = std::stod(params.at("max_eps"));
    if (params.count("metric")) metric_ = params.at("metric");
    if (params.count("eps")) eps_ = std::stod(params.at("eps"));
    return *this;
}

namespace {

struct BirchNode;

struct BirchSubcluster {
    int n_samples = 0;
    VectorXd linear_sum;
    double squared_sum = 0.0;
    VectorXd centroid;
    double sq_norm = 0.0;
    BirchNode* child = nullptr;

    explicit BirchSubcluster(int n_features)
        : linear_sum(VectorXd::Zero(n_features)), centroid(VectorXd::Zero(n_features)) {}

    explicit BirchSubcluster(const VectorXd& point)
        : n_samples(1), linear_sum(point), squared_sum(point.squaredNorm()), centroid(point),
          sq_norm(point.squaredNorm()) {}

    void update(const BirchSubcluster& other) {
        n_samples += other.n_samples;
        linear_sum += other.linear_sum;
        squared_sum += other.squared_sum;
        centroid = linear_sum / static_cast<double>(n_samples);
        sq_norm = centroid.squaredNorm();
    }

    bool merge(const BirchSubcluster& nominee, double threshold) {
        const double new_squared = squared_sum + nominee.squared_sum;
        const VectorXd new_sum = linear_sum + nominee.linear_sum;
        const int new_count = n_samples + nominee.n_samples;
        const VectorXd new_centroid = new_sum / static_cast<double>(new_count);
        const double new_norm = new_centroid.squaredNorm();
        const double squared_radius = new_squared / static_cast<double>(new_count) - new_norm;
        if (squared_radius <= threshold * threshold) {
            n_samples = new_count;
            linear_sum = new_sum;
            squared_sum = new_squared;
            centroid = new_centroid;
            sq_norm = new_norm;
            return true;
        }
        return false;
    }
};

struct BirchNode {
    double threshold = 0.0;
    int branching_factor = 0;
    bool is_leaf = true;
    std::vector<BirchSubcluster*> subclusters;
    std::vector<VectorXd> centroids;
    std::vector<double> squared_norms;
    BirchNode* previous_leaf = nullptr;
    BirchNode* next_leaf = nullptr;

    void append(BirchSubcluster* subcluster) {
        subclusters.push_back(subcluster);
        centroids.push_back(subcluster->centroid);
        squared_norms.push_back(subcluster->sq_norm);
    }

    void replace(BirchSubcluster* current, BirchSubcluster* first, BirchSubcluster* second) {
        const auto found = std::find(subclusters.begin(), subclusters.end(), current);
        const int index = static_cast<int>(found - subclusters.begin());
        subclusters[static_cast<size_t>(index)] = first;
        centroids[static_cast<size_t>(index)] = first->centroid;
        squared_norms[static_cast<size_t>(index)] = first->sq_norm;
        append(second);
    }
};

struct BirchTree {
    double threshold;
    int branching_factor;
    int n_features;
    std::vector<std::unique_ptr<BirchNode>> nodes;
    std::vector<std::unique_ptr<BirchSubcluster>> subclusters;
    BirchNode* root = nullptr;
    BirchNode* dummy = nullptr;

    BirchNode* make_node(bool leaf) {
        auto node = std::make_unique<BirchNode>();
        node->threshold = threshold;
        node->branching_factor = branching_factor;
        node->is_leaf = leaf;
        BirchNode* raw = node.get();
        nodes.push_back(std::move(node));
        return raw;
    }

    BirchSubcluster* make_point(const VectorXd& point) {
        auto subcluster = std::make_unique<BirchSubcluster>(point);
        BirchSubcluster* raw = subcluster.get();
        subclusters.push_back(std::move(subcluster));
        return raw;
    }

    BirchSubcluster* make_empty() {
        auto subcluster = std::make_unique<BirchSubcluster>(n_features);
        BirchSubcluster* raw = subcluster.get();
        subclusters.push_back(std::move(subcluster));
        return raw;
    }

    std::pair<BirchSubcluster*, BirchSubcluster*> split(BirchNode* node) {
        BirchSubcluster* first_cluster = make_empty();
        BirchSubcluster* second_cluster = make_empty();
        BirchNode* first_node = make_node(node->is_leaf);
        BirchNode* second_node = make_node(node->is_leaf);
        first_cluster->child = first_node;
        second_cluster->child = second_node;
        if (node->is_leaf) {
            if (node->previous_leaf != nullptr) {
                node->previous_leaf->next_leaf = first_node;
            }
            first_node->previous_leaf = node->previous_leaf;
            first_node->next_leaf = second_node;
            second_node->previous_leaf = first_node;
            second_node->next_leaf = node->next_leaf;
            if (node->next_leaf != nullptr) {
                node->next_leaf->previous_leaf = second_node;
            }
        }
        const int count = static_cast<int>(node->centroids.size());
        const int n_features = static_cast<int>(node->centroids.front().size());
        std::vector<double> packed(static_cast<size_t>(count * n_features));
        std::vector<double> norms(static_cast<size_t>(count), 0.0);
        for (int row = 0; row < count; ++row) {
            double norm = 0.0;
            for (int feature = 0; feature < n_features; ++feature) {
                const double value = node->centroids[static_cast<size_t>(row)](feature);
                packed[static_cast<size_t>(row * n_features + feature)] = value;
                const double square = value * value;
                norm += square;
            }
            norms[static_cast<size_t>(row)] = norm;
        }
        std::vector<double> gram(static_cast<size_t>(count * count), 0.0);
        for (int row = 0; row < count; ++row) {
            for (int column = row; column < count; ++column) {
                double dot = 0.0;
                for (int feature = 0; feature < n_features; ++feature) {
                    const double product = packed[static_cast<size_t>(row * n_features + feature)] *
                                           packed[static_cast<size_t>(column * n_features + feature)];
                    dot += product;
                }
                gram[static_cast<size_t>(row * count + column)] = dot;
                gram[static_cast<size_t>(column * count + row)] = dot;
            }
        }
        double farthest = -1.0;
        int first_index = 0;
        int second_index = 0;
        std::vector<double> distances(static_cast<size_t>(count * count), 0.0);
        for (int row = 0; row < count; ++row) {
            for (int column = 0; column < count; ++column) {
                double distance = 0.0;
                if (row != column) {
                    distance = -2.0 * gram[static_cast<size_t>(row * count + column)];
                    distance += norms[static_cast<size_t>(row)];
                    distance += norms[static_cast<size_t>(column)];
                    if (distance < 0.0) {
                        distance = 0.0;
                    }
                }
                distances[static_cast<size_t>(row * count + column)] = distance;
                if (distance > farthest) {
                    farthest = distance;
                    first_index = row;
                    second_index = column;
                }
            }
        }
        for (int index = 0; index < count; ++index) {
            const double first_distance = distances[static_cast<size_t>(first_index * count + index)];
            const double second_distance = distances[static_cast<size_t>(second_index * count + index)];
            const bool closer_to_first = index == first_index || first_distance < second_distance;
            BirchSubcluster* subcluster = node->subclusters[static_cast<size_t>(index)];
            if (closer_to_first) {
                first_node->append(subcluster);
                first_cluster->update(*subcluster);
            } else {
                second_node->append(subcluster);
                second_cluster->update(*subcluster);
            }
        }
        return {first_cluster, second_cluster};
    }

    bool insert(BirchNode* node, BirchSubcluster* incoming) {
        if (node->subclusters.empty()) {
            node->append(incoming);
            return false;
        }
        double best = std::numeric_limits<double>::infinity();
        int closest_index = 0;
        for (int index = 0; index < static_cast<int>(node->centroids.size()); ++index) {
            const double distance = -2.0 * node->centroids[static_cast<size_t>(index)].dot(incoming->centroid) +
                                    node->squared_norms[static_cast<size_t>(index)];
            if (distance < best) {
                best = distance;
                closest_index = index;
            }
        }
        BirchSubcluster* closest = node->subclusters[static_cast<size_t>(closest_index)];
        if (closest->child != nullptr) {
            const bool child_split = insert(closest->child, incoming);
            if (!child_split) {
                closest->update(*incoming);
                node->centroids[static_cast<size_t>(closest_index)] = closest->centroid;
                node->squared_norms[static_cast<size_t>(closest_index)] = closest->sq_norm;
                return false;
            }
            const auto split_children = split(closest->child);
            node->replace(closest, split_children.first, split_children.second);
            return static_cast<int>(node->subclusters.size()) > node->branching_factor;
        }
        if (closest->merge(*incoming, node->threshold)) {
            node->centroids[static_cast<size_t>(closest_index)] = closest->centroid;
            node->squared_norms[static_cast<size_t>(closest_index)] = closest->sq_norm;
            return false;
        }
        node->append(incoming);
        return static_cast<int>(node->subclusters.size()) > node->branching_factor;
    }
};

template <typename Left, typename Right>
double plain_euclidean(const Eigen::MatrixBase<Left>& left, const Eigen::MatrixBase<Right>& right) {
    double sum = 0.0;
    for (int index = 0; index < left.size(); ++index) {
        const double delta = left(index) - right(index);
        sum += delta * delta;
    }
    return std::sqrt(sum);
}

std::int64_t condensed_index(std::int64_t count, std::int64_t left, std::int64_t right) {
    if (left < right) {
        return count * left - (left * (left + 1) / 2) + (right - left - 1);
    }
    return count * right - (right * (right + 1) / 2) + (left - right - 1);
}

double ward_distance(double left, double right, double between, int left_size, int right_size, int other_size) {
    const double total = static_cast<double>(left_size + right_size + other_size);
    const double scale = 1.0 / total;
    return std::sqrt((other_size + left_size) * scale * left * left + (other_size + right_size) * scale * right * right -
                     other_size * scale * between * between);
}

struct IntHeap {
    std::vector<int> values;

    void sift_down(int start, int position) {
        const int item = values[static_cast<size_t>(position)];
        while (position > start) {
            const int parent = (position - 1) >> 1;
            if (item < values[static_cast<size_t>(parent)]) {
                values[static_cast<size_t>(position)] = values[static_cast<size_t>(parent)];
                position = parent;
                continue;
            }
            break;
        }
        values[static_cast<size_t>(position)] = item;
    }

    void sift_up(int position) {
        const int end = static_cast<int>(values.size());
        const int start = position;
        const int item = values[static_cast<size_t>(position)];
        int child = 2 * position + 1;
        while (child < end) {
            const int right = child + 1;
            if (right < end && !(values[static_cast<size_t>(child)] < values[static_cast<size_t>(right)])) {
                child = right;
            }
            values[static_cast<size_t>(position)] = values[static_cast<size_t>(child)];
            position = child;
            child = 2 * position + 1;
        }
        values[static_cast<size_t>(position)] = item;
        sift_down(start, position);
    }

    void push(int item) {
        values.push_back(item);
        sift_down(0, static_cast<int>(values.size()) - 1);
    }

    void push_pop(int item) {
        if (!values.empty() && values[0] < item) {
            values[0] = item;
            sift_up(0);
        }
    }
};

int find_union(std::vector<int>& parent, int node) {
    int root = node;
    while (parent[static_cast<size_t>(root)] != root) {
        root = parent[static_cast<size_t>(root)];
    }
    while (parent[static_cast<size_t>(node)] != root) {
        const int next = parent[static_cast<size_t>(node)];
        parent[static_cast<size_t>(node)] = root;
        node = next;
    }
    return root;
}

VectorXi ward_labels(const MatrixXd& centers, int n_clusters) {
    const int count = static_cast<int>(centers.rows());
    if (count == 1) {
        return VectorXi::Zero(1);
    }
    const std::int64_t pairs = static_cast<std::int64_t>(count) * (count - 1) / 2;
    std::vector<double> distances(static_cast<size_t>(pairs));
    for (int left = 0; left < count; ++left) {
        for (int right = left + 1; right < count; ++right) {
            distances[static_cast<size_t>(condensed_index(count, left, right))] =
                plain_euclidean(centers.row(left), centers.row(right));
        }
    }
    std::vector<int> sizes(static_cast<size_t>(count), 1);
    std::vector<int> chain(static_cast<size_t>(count));
    int chain_length = 0;
    struct Merge {
        int left;
        int right;
        double distance;
        int size;
    };
    std::vector<Merge> merges;
    merges.reserve(static_cast<size_t>(count - 1));
    for (int step = 0; step < count - 1; ++step) {
        if (chain_length == 0) {
            chain_length = 1;
            for (int index = 0; index < count; ++index) {
                if (sizes[static_cast<size_t>(index)] > 0) {
                    chain[0] = index;
                    break;
                }
            }
        }
        int left = 0;
        int right = 0;
        double nearest = 0.0;
        while (true) {
            left = chain[static_cast<size_t>(chain_length - 1)];
            if (chain_length > 1) {
                right = chain[static_cast<size_t>(chain_length - 2)];
                nearest = distances[static_cast<size_t>(condensed_index(count, left, right))];
            } else {
                nearest = std::numeric_limits<double>::infinity();
            }
            for (int index = 0; index < count; ++index) {
                if (sizes[static_cast<size_t>(index)] == 0 || index == left) {
                    continue;
                }
                const double distance = distances[static_cast<size_t>(condensed_index(count, left, index))];
                if (distance < nearest) {
                    nearest = distance;
                    right = index;
                }
            }
            if (chain_length > 1 && right == chain[static_cast<size_t>(chain_length - 2)]) {
                break;
            }
            chain[static_cast<size_t>(chain_length)] = right;
            ++chain_length;
        }
        chain_length -= 2;
        if (left > right) {
            std::swap(left, right);
        }
        const int left_size = sizes[static_cast<size_t>(left)];
        const int right_size = sizes[static_cast<size_t>(right)];
        merges.push_back(Merge{left, right, nearest, left_size + right_size});
        sizes[static_cast<size_t>(left)] = 0;
        sizes[static_cast<size_t>(right)] = left_size + right_size;
        for (int index = 0; index < count; ++index) {
            const int other_size = sizes[static_cast<size_t>(index)];
            if (other_size == 0 || index == right) {
                continue;
            }
            distances[static_cast<size_t>(condensed_index(count, index, right))] = ward_distance(
                distances[static_cast<size_t>(condensed_index(count, index, left))],
                distances[static_cast<size_t>(condensed_index(count, index, right))], nearest, left_size, right_size,
                other_size);
        }
    }
    std::vector<int> order(merges.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right_index) {
        return merges[static_cast<size_t>(left)].distance < merges[static_cast<size_t>(right_index)].distance;
    });
    std::vector<Merge> ordered;
    ordered.reserve(merges.size());
    for (int index : order) {
        ordered.push_back(merges[static_cast<size_t>(index)]);
    }
    std::vector<int> parent(static_cast<size_t>(2 * count - 1));
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<int> cluster_sizes(static_cast<size_t>(2 * count - 1), 1);
    int next_label = count;
    for (Merge& merge : ordered) {
        const int left_root = find_union(parent, merge.left);
        const int right_root = find_union(parent, merge.right);
        if (left_root < right_root) {
            merge.left = left_root;
            merge.right = right_root;
        } else {
            merge.left = right_root;
            merge.right = left_root;
        }
        parent[static_cast<size_t>(left_root)] = next_label;
        parent[static_cast<size_t>(right_root)] = next_label;
        cluster_sizes[static_cast<size_t>(next_label)] =
            cluster_sizes[static_cast<size_t>(left_root)] + cluster_sizes[static_cast<size_t>(right_root)];
        merge.size = cluster_sizes[static_cast<size_t>(next_label)];
        ++next_label;
    }
    std::vector<std::pair<int, int>> children;
    children.reserve(ordered.size());
    for (const Merge& merge : ordered) {
        children.emplace_back(merge.left, merge.right);
    }
    const int root = std::max(children.back().first, children.back().second) + 1;
    IntHeap heap;
    heap.values.push_back(-root);
    for (int split = 0; split < n_clusters - 1; ++split) {
        const int node = -heap.values[0];
        const auto& child = children[static_cast<size_t>(node - count)];
        heap.push(-child.first);
        heap.push_pop(-child.second);
    }
    VectorXi labels = VectorXi::Zero(count);
    for (int label = 0; label < static_cast<int>(heap.values.size()); ++label) {
        std::vector<int> pending{(-heap.values[static_cast<size_t>(label)])};
        while (!pending.empty()) {
            const int node = pending.back();
            pending.pop_back();
            if (node < count) {
                labels(node) = label;
            } else {
                pending.push_back(children[static_cast<size_t>(node - count)].first);
                pending.push_back(children[static_cast<size_t>(node - count)].second);
            }
        }
    }
    return labels;
}

VectorXi nearest_subclusters(const MatrixXd& samples, const MatrixXd& centers) {
    VectorXi assignment(samples.rows());
    for (int row = 0; row < samples.rows(); ++row) {
        double best = std::numeric_limits<double>::infinity();
        int chosen = 0;
        for (int center = 0; center < centers.rows(); ++center) {
            const double distance = plain_euclidean(samples.row(row), centers.row(center));
            if (distance < best) {
                best = distance;
                chosen = center;
            }
        }
        assignment(row) = chosen;
    }
    return assignment;
}

}  // namespace

struct BirchTreeHandle {
    BirchTree tree;
    BirchTreeHandle(double threshold, int branching_factor, int n_features)
        : tree{threshold, branching_factor, n_features, {}, {}, nullptr, nullptr} {}
};

// Birch implementation
Birch::Birch(int n_clusters, double threshold, int branching_factor, bool compute_labels)
    : n_clusters_(n_clusters), threshold_(threshold), branching_factor_(branching_factor),
      compute_labels_(compute_labels), fitted_(false), labels_ready_(false), n_features_(0) {}

Birch::~Birch() = default;

void Birch::start_tree(int n_features) {
    tree_ = std::make_unique<BirchTreeHandle>(threshold_, branching_factor_, n_features);
    tree_->tree.root = tree_->tree.make_node(true);
    tree_->tree.dummy = tree_->tree.make_node(true);
    tree_->tree.dummy->next_leaf = tree_->tree.root;
    tree_->tree.root->previous_leaf = tree_->tree.dummy;
    n_features_ = n_features;
}

void Birch::insert_points(const MatrixXd& X) {
    if (!tree_) {
        start_tree(static_cast<int>(X.cols()));
    } else if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as the fitted data");
    }
    BirchTree& tree = tree_->tree;
    for (int row = 0; row < X.rows(); ++row) {
        const VectorXd point = X.row(row).transpose();
        BirchSubcluster* incoming = tree.make_point(point);
        if (tree.insert(tree.root, incoming)) {
            const auto halves = tree.split(tree.root);
            tree.root = tree.make_node(false);
            tree.root->append(halves.first);
            tree.root->append(halves.second);
        }
    }
    std::vector<VectorXd> centers;
    for (BirchNode* leaf = tree.dummy->next_leaf; leaf != nullptr; leaf = leaf->next_leaf) {
        centers.insert(centers.end(), leaf->centroids.begin(), leaf->centroids.end());
    }
    subcluster_centers_ = MatrixXd(static_cast<int>(centers.size()), n_features_);
    for (int row = 0; row < static_cast<int>(centers.size()); ++row) {
        subcluster_centers_.row(row) = centers[static_cast<size_t>(row)].transpose();
    }
}

void Birch::global_clustering(const MatrixXd* samples) {
    if (subcluster_centers_.rows() == 0) {
        throw std::runtime_error("Birch has no subclusters");
    }
    if (n_clusters_ < 0 || subcluster_centers_.rows() < n_clusters_) {
        subcluster_labels_ = VectorXi::LinSpaced(subcluster_centers_.rows(), 0, subcluster_centers_.rows() - 1);
    } else {
        subcluster_labels_ = ward_labels(subcluster_centers_, n_clusters_);
    }
    labels_ready_ = compute_labels_ && samples != nullptr;
    if (labels_ready_) {
        const VectorXi nearest = nearest_subclusters(*samples, subcluster_centers_);
        labels_ = VectorXi(samples->rows());
        for (int row = 0; row < samples->rows(); ++row) {
            labels_(row) = subcluster_labels_(nearest(row));
        }
    }
    fitted_ = true;
}

Estimator& Birch::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (!(threshold_ > 0.0)) {
        throw std::invalid_argument("threshold must be positive");
    }
    if (branching_factor_ < 2) {
        throw std::invalid_argument("branching_factor must be at least 2");
    }
    if (n_clusters_ == 0) {
        throw std::invalid_argument("n_clusters must be positive or omitted");
    }
    tree_.reset();
    labels_ready_ = false;
    insert_points(X);
    global_clustering(&X);
    return *this;
}

Estimator& Birch::partial_fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (!(threshold_ > 0.0)) {
        throw std::invalid_argument("threshold must be positive");
    }
    if (branching_factor_ < 2) {
        throw std::invalid_argument("branching_factor must be at least 2");
    }
    if (n_clusters_ == 0) {
        throw std::invalid_argument("n_clusters must be positive or omitted");
    }
    insert_points(X);
    global_clustering(&X);
    return *this;
}

Estimator& Birch::partial_fit() {
    if (!fitted_ || !tree_) {
        throw std::runtime_error("Birch must be fitted before partial_fit");
    }
    global_clustering(nullptr);
    return *this;
}

VectorXi Birch::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return labels_;
}

VectorXi Birch::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Birch must be fitted before predict");
    }
    validation::check_X(X);
    if (X.cols() != subcluster_centers_.cols()) {
        throw std::invalid_argument("X must have the same number of features as the fitted data");
    }
    const VectorXi nearest = nearest_subclusters(X, subcluster_centers_);
    VectorXi predictions(X.rows());
    for (int row = 0; row < X.rows(); ++row) {
        predictions(row) = subcluster_labels_(nearest(row));
    }
    return predictions;
}

MatrixXd Birch::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("Birch must be fitted before transform");
    }
    validation::check_X(X);
    if (X.cols() != subcluster_centers_.cols()) {
        throw std::invalid_argument("X must have the same number of features as the fitted data");
    }
    const int rows = static_cast<int>(X.rows());
    const int centers = static_cast<int>(subcluster_centers_.rows());
    VectorXd sample_norm = X.rowwise().squaredNorm();
    VectorXd center_norm = subcluster_centers_.rowwise().squaredNorm();
    MatrixXd distances = -2.0 * (X * subcluster_centers_.transpose());
    distances.colwise() += sample_norm;
    distances.rowwise() += center_norm.transpose();
    for (int row = 0; row < rows; ++row) {
        for (int center = 0; center < centers; ++center) {
            const double squared = distances(row, center);
            distances(row, center) = std::sqrt(std::max(0.0, squared));
        }
    }
    return distances;
}

MatrixXd Birch::fit_transform(const MatrixXd& X) {
    fit(X, VectorXd());
    return transform(X);
}

Params Birch::get_params() const {
    return {
        {"n_clusters", std::to_string(n_clusters_)},
        {"threshold", std::to_string(threshold_)},
        {"branching_factor", std::to_string(branching_factor_)},
        {"compute_labels", compute_labels_ ? "true" : "false"}
    };
}

Estimator& Birch::set_params(const Params& params) {
    if (params.count("n_clusters")) n_clusters_ = std::stoi(params.at("n_clusters"));
    if (params.count("threshold")) threshold_ = std::stod(params.at("threshold"));
    if (params.count("branching_factor")) branching_factor_ = std::stoi(params.at("branching_factor"));
    return *this;
}


// AffinityPropagation implementation

Estimator& AffinityPropagation::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);

    int n_samples = X.rows();
    MatrixXd S(n_samples, n_samples);
    if (affinity_ == "precomputed") {
        if (X.rows() != X.cols()) {
            throw std::invalid_argument("A precomputed affinity must be square");
        }
        S = X;
    } else if (affinity_ == "euclidean") {
        for (int i = 0; i < n_samples; ++i) {
            for (int k = 0; k < n_samples; ++k) {
                S(i, k) = -(X.row(i) - X.row(k)).squaredNorm();
            }
        }
    } else {
        throw std::invalid_argument("affinity must be 'euclidean' or 'precomputed'");
    }

    double preference = preference_;
    if (std::isnan(preference)) {
        std::vector<double> sims;
        sims.reserve(n_samples * n_samples);
        for (int i = 0; i < n_samples; ++i) {
            for (int k = 0; k < n_samples; ++k) {
                sims.push_back(S(i, k));
            }
        }
        size_t mid = sims.size() / 2;
        std::nth_element(sims.begin(), sims.begin() + mid, sims.end());
        preference = sims[mid];
    }

    for (int i = 0; i < n_samples; ++i) {
        S(i, i) = preference;
    }

    MatrixXd R = MatrixXd::Zero(n_samples, n_samples);
    MatrixXd A = MatrixXd::Zero(n_samples, n_samples);

    std::vector<int> last_exemplars;
    int stable_count = 0;

    for (int iter = 0; iter < max_iter_; ++iter) {
        // Update responsibilities
        MatrixXd AS = A + S;
        for (int i = 0; i < n_samples; ++i) {
            double max1 = -std::numeric_limits<double>::infinity();
            double max2 = -std::numeric_limits<double>::infinity();
            int idx1 = -1;
            for (int k = 0; k < n_samples; ++k) {
                double val = AS(i, k);
                if (val > max1) {
                    max2 = max1;
                    max1 = val;
                    idx1 = k;
                } else if (val > max2) {
                    max2 = val;
                }
            }
            for (int k = 0; k < n_samples; ++k) {
                double val = S(i, k) - ((k == idx1) ? max2 : max1);
                R(i, k) = damping_ * R(i, k) + (1.0 - damping_) * val;
            }
        }

        // Update availabilities
        for (int k = 0; k < n_samples; ++k) {
            double sum_pos = 0.0;
            for (int i = 0; i < n_samples; ++i) {
                if (i == k) continue;
                sum_pos += std::max(0.0, R(i, k));
            }
            for (int i = 0; i < n_samples; ++i) {
                double val;
                if (i == k) {
                    val = sum_pos;
                } else {
                    val = std::min(0.0, R(k, k) + sum_pos - std::max(0.0, R(i, k)));
                }
                A(i, k) = damping_ * A(i, k) + (1.0 - damping_) * val;
            }
        }

        // Check convergence
        std::vector<int> exemplars;
        for (int k = 0; k < n_samples; ++k) {
            if (A(k, k) + R(k, k) > 0.0) {
                exemplars.push_back(k);
            }
        }

        if (exemplars == last_exemplars && !exemplars.empty()) {
            stable_count++;
        } else {
            stable_count = 0;
            last_exemplars = exemplars;
        }

        if (stable_count >= convergence_iter_) {
            break;
        }
    }

    std::vector<int> exemplars = last_exemplars;
    if (exemplars.empty()) {
        int best_k = 0;
        double best_val = A(0, 0) + R(0, 0);
        for (int k = 1; k < n_samples; ++k) {
            double val = A(k, k) + R(k, k);
            if (val > best_val) {
                best_val = val;
                best_k = k;
            }
        }
        exemplars.push_back(best_k);
    }

    std::unordered_map<int, int> exemplar_to_label;
    for (int i = 0; i < static_cast<int>(exemplars.size()); ++i) {
        exemplar_to_label[exemplars[i]] = i;
    }

    labels_ = VectorXi::Zero(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        int best_exemplar = exemplars[0];
        double best_score = A(i, best_exemplar) + R(i, best_exemplar);
        for (int ex : exemplars) {
            double score = A(i, ex) + R(i, ex);
            if (score > best_score) {
                best_score = score;
                best_exemplar = ex;
            }
        }
        labels_(i) = exemplar_to_label[best_exemplar];
    }

    exemplar_indices_ = VectorXi::Zero(exemplars.size());
    cluster_centers_ = MatrixXd(exemplars.size(), X.cols());
    for (int i = 0; i < static_cast<int>(exemplars.size()); ++i) {
        exemplar_indices_(i) = exemplars[i];
        cluster_centers_.row(i) = X.row(exemplars[i]);
    }

    fitted_ = true;
    return *this;
}

VectorXi AffinityPropagation::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return labels_;
}

VectorXi AffinityPropagation::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("AffinityPropagation must be fitted before predict");
    }
    if (X.cols() != cluster_centers_.cols()) {
        throw std::runtime_error("X must have the same number of features as training data");
    }
    if (cluster_centers_.rows() == 0) {
        throw std::runtime_error("AffinityPropagation has no cluster centers");
    }

    VectorXi predictions = VectorXi::Zero(X.rows());
    for (int i = 0; i < X.rows(); ++i) {
        double min_dist = (X.row(i) - cluster_centers_.row(0)).squaredNorm();
        int best_cluster = 0;
        for (int k = 1; k < cluster_centers_.rows(); ++k) {
            double dist = (X.row(i) - cluster_centers_.row(k)).squaredNorm();
            if (dist < min_dist) {
                min_dist = dist;
                best_cluster = k;
            }
        }
        predictions(i) = best_cluster;
    }
    return predictions;
}

Params AffinityPropagation::get_params() const {
    Params params;
    params["damping"] = std::to_string(damping_);
    params["max_iter"] = std::to_string(max_iter_);
    params["convergence_iter"] = std::to_string(convergence_iter_);
    if (std::isnan(preference_)) {
        params["preference"] = "nan";
    } else {
        params["preference"] = std::to_string(preference_);
    }
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& AffinityPropagation::set_params(const Params& params) {
    damping_ = utils::get_param_double(params, "damping", damping_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    convergence_iter_ = utils::get_param_int(params, "convergence_iter", convergence_iter_);
    if (params.count("preference")) {
        const std::string& val = params.at("preference");
        if (val == "nan" || val == "NaN") {
            preference_ = std::numeric_limits<double>::quiet_NaN();
        } else {
            preference_ = std::stod(val);
        }
    }
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// FeatureAgglomeration implementation

Estimator& FeatureAgglomeration::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (pooling_func_ != "mean" && pooling_func_ != "median" && pooling_func_ != "max" && pooling_func_ != "min") {
        throw std::invalid_argument("pooling_func must be mean, median, max, or min");
    }
    const bool use_threshold = !std::isnan(distance_threshold_);
    if (!use_threshold && (n_clusters_ <= 0 || n_clusters_ > X.cols())) {
        throw std::invalid_argument("n_clusters must be in (0, n_features]");
    }

    n_features_ = X.cols();
    MatrixXd X_t = X.transpose();
    AgglomerativeClustering agg(use_threshold ? 0 : n_clusters_, linkage_, affinity_, metric_, connectivity_,
                                compute_full_tree_, distance_threshold_, compute_distances_);
    agg.fit(X_t, VectorXd());
    feature_labels_ = agg.labels();
    n_clusters_out_ = agg.n_clusters_found();
    if (compute_distances_ || use_threshold) {
        distances_ = agg.distances();
    }
    fitted_ = true;
    return *this;
}

MatrixXd FeatureAgglomeration::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FeatureAgglomeration must be fitted before transform");
    }
    if (X.cols() != n_features_) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }

    const int clusters = n_clusters_out_ > 0 ? n_clusters_out_ : n_clusters_;
    MatrixXd reduced = MatrixXd::Zero(X.rows(), clusters);
    if (pooling_func_ == "mean") {
        std::vector<int> counts(static_cast<size_t>(clusters), 0);
        for (int feature = 0; feature < n_features_; ++feature) {
            const int cluster = feature_labels_(feature);
            reduced.col(cluster) += X.col(feature);
            counts[static_cast<size_t>(cluster)]++;
        }
        for (int cluster = 0; cluster < clusters; ++cluster) {
            if (counts[static_cast<size_t>(cluster)] > 0) {
                reduced.col(cluster) /= static_cast<double>(counts[static_cast<size_t>(cluster)]);
            }
        }
    } else {
        for (int cluster = 0; cluster < clusters; ++cluster) {
            std::vector<int> members;
            for (int feature = 0; feature < n_features_; ++feature) {
                if (feature_labels_(feature) == cluster) {
                    members.push_back(feature);
                }
            }
            for (int row = 0; row < X.rows(); ++row) {
                std::vector<double> values;
                values.reserve(members.size());
                for (int feature : members) {
                    values.push_back(X(row, feature));
                }
                if (values.empty()) {
                    continue;
                }
                if (pooling_func_ == "median") {
                    std::sort(values.begin(), values.end());
                    const size_t mid = values.size() / 2;
                    reduced(row, cluster) = values.size() % 2 == 0 ? 0.5 * (values[mid - 1] + values[mid]) : values[mid];
                } else if (pooling_func_ == "max") {
                    reduced(row, cluster) = *std::max_element(values.begin(), values.end());
                } else {
                    reduced(row, cluster) = *std::min_element(values.begin(), values.end());
                }
            }
        }
    }

    return reduced;
}

MatrixXd FeatureAgglomeration::inverse_transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("FeatureAgglomeration must be fitted before inverse_transform");
    }
    const int clusters = n_clusters_out_ > 0 ? n_clusters_out_ : n_clusters_;
    if (X.cols() != clusters) {
        throw std::invalid_argument("X must have the same number of clusters as the model");
    }

    MatrixXd expanded = MatrixXd::Zero(X.rows(), n_features_);
    for (int j = 0; j < n_features_; ++j) {
        int cluster = feature_labels_(j);
        expanded.col(j) = X.col(cluster);
    }
    return expanded;
}

MatrixXd FeatureAgglomeration::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params FeatureAgglomeration::get_params() const {
    Params params;
    params["n_clusters"] = std::to_string(n_clusters_);
    params["linkage"] = linkage_;
    params["affinity"] = affinity_;
    return params;
}

Estimator& FeatureAgglomeration::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    linkage_ = utils::get_param_string(params, "linkage", linkage_);
    affinity_ = utils::get_param_string(params, "affinity", affinity_);
    return *this;
}

// SpectralBiclustering implementation

namespace {

MatrixXd make_nonnegative(const MatrixXd& input, double floor_value) {
    double minimum = input(0, 0);
    for (int row = 0; row < input.rows(); ++row) {
        for (int column = 0; column < input.cols(); ++column) {
            minimum = std::min(minimum, input(row, column));
        }
    }
    if (minimum >= floor_value) {
        return input;
    }
    MatrixXd shifted = input;
    for (int row = 0; row < shifted.rows(); ++row) {
        for (int column = 0; column < shifted.cols(); ++column) {
            shifted(row, column) += floor_value - minimum;
        }
    }
    return shifted;
}

struct ScaledMatrix {
    MatrixXd values;
    VectorXd row_diag;
    VectorXd column_diag;
};

ScaledMatrix scale_normalize(const MatrixXd& input) {
    const MatrixXd values = make_nonnegative(input, 0.0);
    ScaledMatrix scaled;
    scaled.row_diag = VectorXd::Zero(values.rows());
    scaled.column_diag = VectorXd::Zero(values.cols());
    for (int row = 0; row < values.rows(); ++row) {
        double sum = 0.0;
        for (int column = 0; column < values.cols(); ++column) {
            sum += values(row, column);
        }
        scaled.row_diag(row) = sum > 0.0 ? 1.0 / std::sqrt(sum) : 0.0;
    }
    for (int column = 0; column < values.cols(); ++column) {
        double sum = 0.0;
        for (int row = 0; row < values.rows(); ++row) {
            sum += values(row, column);
        }
        scaled.column_diag(column) = sum > 0.0 ? 1.0 / std::sqrt(sum) : 0.0;
    }
    scaled.values = MatrixXd::Zero(values.rows(), values.cols());
    for (int row = 0; row < values.rows(); ++row) {
        for (int column = 0; column < values.cols(); ++column) {
            scaled.values(row, column) = scaled.row_diag(row) * values(row, column) * scaled.column_diag(column);
        }
    }
    return scaled;
}

MatrixXd bistochastic_normalize(const MatrixXd& input) {
    MatrixXd current = make_nonnegative(input, 0.0);
    for (int iteration = 0; iteration < 1000; ++iteration) {
        const MatrixXd next = scale_normalize(current).values;
        double dist = 0.0;
        for (int row = 0; row < current.rows(); ++row) {
            for (int column = 0; column < current.cols(); ++column) {
                const double delta = current(row, column) - next(row, column);
                dist += delta * delta;
            }
        }
        current = next;
        if (std::sqrt(dist) < 1e-5) {
            break;
        }
    }
    return current;
}

MatrixXd log_normalize(const MatrixXd& input) {
    const MatrixXd values = make_nonnegative(input, 1.0);
    MatrixXd logged(values.rows(), values.cols());
    double total = 0.0;
    VectorXd row_sum = VectorXd::Zero(values.rows());
    VectorXd column_sum = VectorXd::Zero(values.cols());
    for (int row = 0; row < values.rows(); ++row) {
        for (int column = 0; column < values.cols(); ++column) {
            logged(row, column) = std::log(values(row, column));
            row_sum(row) += logged(row, column);
            column_sum(column) += logged(row, column);
            total += logged(row, column);
        }
    }
    const double grand = total / static_cast<double>(values.rows() * values.cols());
    for (int row = 0; row < values.rows(); ++row) {
        const double row_mean = row_sum(row) / static_cast<double>(values.cols());
        for (int column = 0; column < values.cols(); ++column) {
            const double column_mean = column_sum(column) / static_cast<double>(values.rows());
            logged(row, column) = logged(row, column) - row_mean - column_mean + grand;
        }
    }
    return logged;
}

struct SingularPair {
    MatrixXd left;
    MatrixXd right;
};

SingularPair spectral_svd(const MatrixXd& input, int components, const std::string& method, int n_svd_vecs,
                          int random_state) {
    const int rank_limit = std::min(static_cast<int>(input.rows()), static_cast<int>(input.cols()));
    components = std::min(std::max(components, 1), rank_limit);
    uint32_t seed = static_cast<uint32_t>(std::max(random_state, 0));
    lapack_detail::NumpyStream stream(seed);
    SingularPair pair;
    if (method == "randomized" || (method == "arpack" && n_svd_vecs > 0 && n_svd_vecs < rank_limit)) {
        int oversamples = n_svd_vecs > 0 ? n_svd_vecs : 10;
        if (method == "arpack") {
            oversamples = std::max(1, n_svd_vecs - components);
        }
        const int iterations = components < 0.1 * static_cast<double>(rank_limit) ? 7 : 4;
        const lapack_detail::RandomizedParts parts =
            lapack_detail::randomized_svd(input, components, iterations, oversamples, "auto", stream);
        pair.left = parts.left;
        pair.right = parts.vt.transpose();
        if (method == "arpack") {
            MatrixXd left = pair.left;
            MatrixXd right = pair.right;
            for (int column = 0; column < left.cols(); ++column) {
                pair.left.col(column) = left.col(left.cols() - 1 - column);
                pair.right.col(column) = right.col(right.cols() - 1 - column);
            }
        }
    } else if (method == "arpack") {
        Eigen::JacobiSVD<MatrixXd> svd(input, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const int kept = std::min(components, static_cast<int>(svd.singularValues().size()));
        MatrixXd left = svd.matrixU().leftCols(kept);
        MatrixXd right = svd.matrixV().leftCols(kept);
        pair.left = left;
        pair.right = right;
        for (int column = 0; column < kept; ++column) {
            pair.left.col(column) = left.col(kept - 1 - column);
            pair.right.col(column) = right.col(kept - 1 - column);
        }
    } else {
        throw std::invalid_argument("svd_method must be randomized or arpack");
    }
    return pair;
}

SingularPair discard_leading(SingularPair pair, int n_discard) {
    if (n_discard <= 0) {
        return pair;
    }
    if (n_discard >= pair.left.cols()) {
        throw std::invalid_argument("SVD requested more components than the matrix rank");
    }
    pair.left = pair.left.rightCols(pair.left.cols() - n_discard);
    pair.right = pair.right.rightCols(pair.right.cols() - n_discard);
    return pair;
}

VectorXi cluster_embedding(const MatrixXd& data, int n_clusters, bool mini_batch, const std::string& init, int n_init,
                           int random_state) {
    if (mini_batch) {
        MiniBatchKMeans model(n_clusters, 100, 0.0, 1024, random_state, 10, 0.01, init, true, -1, n_init);
        model.fit(data, VectorXd());
        return model.labels();
    }
    return run_kmeans(data, n_clusters, 300, 1e-4, init, random_state, n_init, "lloyd", VectorXd()).labels;
}

MatrixXd best_piecewise(const MatrixXd& vectors, int n_best, int n_clusters, bool mini_batch, const std::string& init,
                        int n_init, int random_state) {
    std::vector<double> residual(static_cast<size_t>(vectors.rows()));
    for (int row = 0; row < vectors.rows(); ++row) {
        MatrixXd column(vectors.cols(), 1);
        for (int index = 0; index < vectors.cols(); ++index) {
            column(index, 0) = vectors(row, index);
        }
        const VectorXi labels = cluster_embedding(column, n_clusters, mini_batch, init, n_init, random_state);
        std::vector<double> sum(static_cast<size_t>(n_clusters), 0.0);
        std::vector<int> count(static_cast<size_t>(n_clusters), 0);
        for (int index = 0; index < labels.size(); ++index) {
            sum[static_cast<size_t>(labels(index))] += column(index, 0);
            count[static_cast<size_t>(labels(index))]++;
        }
        double error = 0.0;
        for (int index = 0; index < labels.size(); ++index) {
            const double center = count[static_cast<size_t>(labels(index))] == 0
                                      ? 0.0
                                      : sum[static_cast<size_t>(labels(index))] /
                                            static_cast<double>(count[static_cast<size_t>(labels(index))]);
            const double delta = column(index, 0) - center;
            error += delta * delta;
        }
        residual[static_cast<size_t>(row)] = std::sqrt(error);
    }
    std::vector<int> order(static_cast<size_t>(vectors.rows()));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        return residual[static_cast<size_t>(left)] < residual[static_cast<size_t>(right)];
    });
    const int kept = std::min(n_best, static_cast<int>(order.size()));
    MatrixXd chosen(kept, vectors.cols());
    for (int row = 0; row < kept; ++row) {
        chosen.row(row) = vectors.row(order[static_cast<size_t>(row)]);
    }
    return chosen;
}

}  // namespace

Estimator& SpectralBiclustering::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (method_ != "bistochastic" && method_ != "scale" && method_ != "log") {
        throw std::invalid_argument("method must be bistochastic, scale, or log");
    }
    if (n_best_ > n_components_) {
        throw std::invalid_argument("n_best must be less than or equal to n_components");
    }
    const int row_clusters = n_row_clusters_ > 0 ? n_row_clusters_ : n_clusters_;
    const int column_clusters = n_column_clusters_ > 0 ? n_column_clusters_ : n_clusters_;
    if (row_clusters < 1 || column_clusters < 1 || row_clusters > X.rows() || column_clusters > X.cols()) {
        throw std::invalid_argument("n_clusters must be in [1, n_samples] and [1, n_features]");
    }
    MatrixXd normalized;
    int n_sv = n_components_;
    int n_discard = 1;
    if (method_ == "bistochastic") {
        normalized = bistochastic_normalize(X);
        n_sv += 1;
    } else if (method_ == "scale") {
        normalized = scale_normalize(X).values;
        n_sv += 1;
    } else {
        normalized = log_normalize(X);
        n_discard = 0;
    }
    SingularPair vectors = discard_leading(spectral_svd(normalized, n_sv, svd_method_, n_svd_vecs_, random_state_), n_discard);
    const MatrixXd best_rows = best_piecewise(vectors.left.transpose(), n_best_, row_clusters, mini_batch_, init_,
                                              n_init_, random_state_);
    const MatrixXd best_columns = best_piecewise(vectors.right.transpose(), n_best_, column_clusters, mini_batch_,
                                                 init_, n_init_, random_state_);
    row_labels_ = cluster_embedding(X * best_columns.transpose(), row_clusters, mini_batch_, init_, n_init_, random_state_);
    column_labels_ =
        cluster_embedding(X.transpose() * best_rows.transpose(), column_clusters, mini_batch_, init_, n_init_, random_state_);
    fitted_ = true;
    return *this;
}

Params SpectralBiclustering::get_params() const {
    Params params;
    params["n_clusters"] = std::to_string(n_clusters_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& SpectralBiclustering::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

// SpectralCoclustering implementation

Estimator& SpectralCoclustering::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (n_clusters_ < 1 || n_clusters_ > X.rows()) {
        throw std::invalid_argument("n_clusters must be in [1, n_samples]");
    }
    if (svd_method_ != "randomized" && svd_method_ != "arpack") {
        throw std::invalid_argument("svd_method must be randomized or arpack");
    }
    const ScaledMatrix scaled = scale_normalize(X);
    const int n_sv = 1 + static_cast<int>(std::ceil(std::log2(static_cast<double>(n_clusters_))));
    const SingularPair vectors = discard_leading(spectral_svd(scaled.values, n_sv, svd_method_, n_svd_vecs_, random_state_), 1);
    MatrixXd stacked(X.rows() + X.cols(), vectors.left.cols());
    for (int row = 0; row < X.rows(); ++row) {
        for (int column = 0; column < vectors.left.cols(); ++column) {
            stacked(row, column) = scaled.row_diag(row) * vectors.left(row, column);
        }
    }
    for (int row = 0; row < X.cols(); ++row) {
        for (int column = 0; column < vectors.right.cols(); ++column) {
            stacked(X.rows() + row, column) = scaled.column_diag(row) * vectors.right(row, column);
        }
    }
    const VectorXi labels = cluster_embedding(stacked, n_clusters_, mini_batch_, init_, n_init_, random_state_);
    row_labels_ = labels.head(X.rows());
    column_labels_ = labels.tail(X.cols());
    fitted_ = true;
    return *this;
}

Params SpectralCoclustering::get_params() const {
    Params params;
    params["n_clusters"] = std::to_string(n_clusters_);
    params["random_state"] = std::to_string(random_state_);
    return params;
}

Estimator& SpectralCoclustering::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace cluster
} // namespace ingenuityml
