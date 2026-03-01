#include "ingenuityml/kmeans.hpp"
#include "ingenuityml/cluster_extended.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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

VectorXd column_means(const MatrixXd& data) {
    VectorXd mean(data.cols());
    if (data.rows() == 0) {
        mean.setZero();
        return mean;
    }
    const double scale = 1.0 / static_cast<double>(data.rows());
    for (int column = 0; column < data.cols(); ++column) {
        double sum = 0.0;
        for (int row = 0; row < data.rows(); ++row) {
            sum += data(row, column);
        }
        mean(column) = sum * scale;
    }
    return mean;
}

double mean_population_variance(const MatrixXd& data) {
    if (data.rows() == 0 || data.cols() == 0) {
        return 0.0;
    }
    const VectorXd mean = column_means(data);
    const double scale = 1.0 / static_cast<double>(data.rows());
    double total = 0.0;
    for (int column = 0; column < data.cols(); ++column) {
        double sum = 0.0;
        for (int row = 0; row < data.rows(); ++row) {
            const double delta = data(row, column) - mean(column);
            sum += delta * delta;
        }
        total += sum * scale;
    }
    return total / static_cast<double>(data.cols());
}

std::vector<double> row_squared_norms(const MatrixXd& data) {
    std::vector<double> norms(static_cast<size_t>(data.rows()), 0.0);
    for (int row = 0; row < data.rows(); ++row) {
        double sum = 0.0;
        for (int column = 0; column < data.cols(); ++column) {
            const double value = data(row, column);
            sum += value * value;
        }
        norms[static_cast<size_t>(row)] = sum;
    }
    return norms;
}

double dot_row(const MatrixXd& left, int left_row, const MatrixXd& right, int right_row) {
    double sum = 0.0;
    for (int column = 0; column < left.cols(); ++column) {
        sum += left(left_row, column) * right(right_row, column);
    }
    return sum;
}

double squared_distance(const MatrixXd& left, int left_row, const MatrixXd& right, int right_row) {
    double sum = 0.0;
    for (int column = 0; column < left.cols(); ++column) {
        const double delta = left(left_row, column) - right(right_row, column);
        sum += delta * delta;
    }
    return sum;
}

std::vector<double> checked_weights(const VectorXd& sample_weight, int n_samples) {
    std::vector<double> weights(static_cast<size_t>(n_samples), 1.0);
    if (sample_weight.size() == 0) {
        return weights;
    }
    if (sample_weight.size() != n_samples) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    double total = 0.0;
    for (int row = 0; row < n_samples; ++row) {
        if (sample_weight(row) < 0.0) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
        weights[static_cast<size_t>(row)] = sample_weight(row);
        total += sample_weight(row);
    }
    if (total <= 0.0) {
        throw std::invalid_argument("sample_weight must contain a positive weight");
    }
    return weights;
}

int weighted_choice(NumpyStream& rng, const std::vector<double>& weights) {
    double total = 0.0;
    for (double weight : weights) {
        total += weight;
    }
    std::vector<double> cdf(weights.size());
    double running = 0.0;
    for (size_t index = 0; index < weights.size(); ++index) {
        running += weights[index] / total;
        cdf[index] = running;
    }
    int chosen = searchsorted_right(cdf, rng.random());
    if (chosen >= static_cast<int>(weights.size())) {
        chosen = static_cast<int>(weights.size()) - 1;
    }
    return chosen;
}

std::vector<int> choice_without_replacement(NumpyStream& rng, const std::vector<double>& weights, int size) {
    const int population = static_cast<int>(weights.size());
    std::vector<double> active = weights;
    std::vector<int> found;
    while (static_cast<int>(found.size()) < size) {
        const int need = size - static_cast<int>(found.size());
        std::vector<double> draws(static_cast<size_t>(need));
        for (int index = 0; index < need; ++index) {
            draws[static_cast<size_t>(index)] = rng.random();
        }
        double total = 0.0;
        for (double weight : active) {
            total += weight;
        }
        std::vector<double> cdf(static_cast<size_t>(population));
        double running = 0.0;
        for (int index = 0; index < population; ++index) {
            running += active[static_cast<size_t>(index)] / total;
            cdf[static_cast<size_t>(index)] = running;
        }
        std::vector<char> seen(static_cast<size_t>(population), 0);
        for (double draw : draws) {
            int index = searchsorted_right(cdf, draw);
            if (index >= population) {
                index = population - 1;
            }
            if (seen[static_cast<size_t>(index)] == 0 && active[static_cast<size_t>(index)] > 0.0) {
                seen[static_cast<size_t>(index)] = 1;
                found.push_back(index);
                active[static_cast<size_t>(index)] = 0.0;
            }
        }
    }
    return found;
}

MatrixXd kmeans_plusplus(const MatrixXd& data, const std::vector<double>& squared_norms,
                         const std::vector<double>& weights, int n_clusters, NumpyStream& rng) {
    const int n_samples = static_cast<int>(data.rows());
    const int n_features = static_cast<int>(data.cols());
    const int trials = 2 + static_cast<int>(std::log(static_cast<double>(n_clusters)));
    MatrixXd centers(n_clusters, n_features);
    const int first = weighted_choice(rng, weights);
    centers.row(0) = data.row(first);
    const double first_norm = squared_norms[static_cast<size_t>(first)];
    std::vector<double> closest(static_cast<size_t>(n_samples));
    double potential = 0.0;
    for (int row = 0; row < n_samples; ++row) {
        double distance = first_norm + squared_norms[static_cast<size_t>(row)] - 2.0 * dot_row(centers, 0, data, row);
        if (distance < 0.0) {
            distance = 0.0;
        }
        closest[static_cast<size_t>(row)] = distance;
        potential += distance * weights[static_cast<size_t>(row)];
    }
    for (int center = 1; center < n_clusters; ++center) {
        std::vector<double> cumulative(static_cast<size_t>(n_samples));
        double running = 0.0;
        for (int row = 0; row < n_samples; ++row) {
            running += weights[static_cast<size_t>(row)] * closest[static_cast<size_t>(row)];
            cumulative[static_cast<size_t>(row)] = running;
        }
        std::vector<int> candidates(static_cast<size_t>(trials));
        for (int trial = 0; trial < trials; ++trial) {
            const double draw = rng.random() * potential;
            int candidate = searchsorted_left(cumulative, draw);
            if (candidate >= n_samples) {
                candidate = n_samples - 1;
            }
            candidates[static_cast<size_t>(trial)] = candidate;
        }
        double best_potential = std::numeric_limits<double>::infinity();
        int best_trial = 0;
        std::vector<double> best_distances(static_cast<size_t>(n_samples));
        for (int trial = 0; trial < trials; ++trial) {
            const int candidate = candidates[static_cast<size_t>(trial)];
            const double candidate_norm = squared_norms[static_cast<size_t>(candidate)];
            double candidate_potential = 0.0;
            std::vector<double> distances(static_cast<size_t>(n_samples));
            for (int row = 0; row < n_samples; ++row) {
                double distance = candidate_norm + squared_norms[static_cast<size_t>(row)] -
                                  2.0 * dot_row(data, candidate, data, row);
                if (distance < 0.0) {
                    distance = 0.0;
                }
                const double nearest = std::min(closest[static_cast<size_t>(row)], distance);
                distances[static_cast<size_t>(row)] = nearest;
                candidate_potential += nearest * weights[static_cast<size_t>(row)];
            }
            if (candidate_potential < best_potential) {
                best_potential = candidate_potential;
                best_trial = trial;
                best_distances = std::move(distances);
            }
        }
        potential = best_potential;
        closest = std::move(best_distances);
        centers.row(center) = data.row(candidates[static_cast<size_t>(best_trial)]);
    }
    return centers;
}

MatrixXd random_centers(const MatrixXd& data, const std::vector<double>& weights, int n_clusters, NumpyStream& rng) {
    const std::vector<int> seeds = choice_without_replacement(rng, weights, n_clusters);
    MatrixXd centers(n_clusters, data.cols());
    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        centers.row(cluster) = data.row(seeds[static_cast<size_t>(cluster)]);
    }
    return centers;
}

bool same_clustering(const VectorXi& left, const VectorXi& right, int n_clusters) {
    std::vector<int> mapping(static_cast<size_t>(n_clusters), -1);
    for (int row = 0; row < left.size(); ++row) {
        const int label = left(row);
        if (label < 0 || label >= n_clusters || right(row) < 0 || right(row) >= n_clusters) {
            return false;
        }
        if (mapping[static_cast<size_t>(label)] == -1) {
            mapping[static_cast<size_t>(label)] = right(row);
        } else if (mapping[static_cast<size_t>(label)] != right(row)) {
            return false;
        }
    }
    return true;
}

void assign_labels(const MatrixXd& data, const MatrixXd& centers, VectorXi& labels) {
    const int n_clusters = static_cast<int>(centers.rows());
    std::vector<double> center_norms(static_cast<size_t>(n_clusters));
    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        double sum = 0.0;
        for (int feature = 0; feature < centers.cols(); ++feature) {
            const double value = centers(cluster, feature);
            sum += value * value;
        }
        center_norms[static_cast<size_t>(cluster)] = sum;
    }
    for (int row = 0; row < data.rows(); ++row) {
        int best = 0;
        double best_distance = center_norms[0] - 2.0 * dot_row(data, row, centers, 0);
        for (int cluster = 1; cluster < n_clusters; ++cluster) {
            const double distance = center_norms[static_cast<size_t>(cluster)] - 2.0 * dot_row(data, row, centers, cluster);
            if (distance < best_distance) {
                best_distance = distance;
                best = cluster;
            }
        }
        labels(row) = best;
    }
}

double squared_shift(const MatrixXd& left, const MatrixXd& right) {
    double total = 0.0;
    for (int cluster = 0; cluster < left.rows(); ++cluster) {
        double sum = 0.0;
        for (int feature = 0; feature < left.cols(); ++feature) {
            const double delta = left(cluster, feature) - right(cluster, feature);
            sum += delta * delta;
        }
        total += sum;
    }
    return total;
}

void relocate_empty(const MatrixXd& data, const std::vector<double>& weights, const MatrixXd& centers_old,
                    MatrixXd& centers_new, std::vector<double>& weight_in_clusters, const VectorXi& labels) {
    std::vector<int> empty;
    for (int cluster = 0; cluster < static_cast<int>(weight_in_clusters.size()); ++cluster) {
        if (weight_in_clusters[static_cast<size_t>(cluster)] == 0.0) {
            empty.push_back(cluster);
        }
    }
    if (empty.empty()) {
        return;
    }
    const int n_empty = static_cast<int>(empty.size());
    std::vector<double> distances(static_cast<size_t>(data.rows()));
    double maximum = 0.0;
    for (int row = 0; row < data.rows(); ++row) {
        distances[static_cast<size_t>(row)] = squared_distance(data, row, centers_old, labels(row));
        maximum = std::max(maximum, distances[static_cast<size_t>(row)]);
    }
    if (maximum == 0.0) {
        return;
    }
    std::vector<int> order(static_cast<size_t>(data.rows()));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        if (distances[static_cast<size_t>(left)] == distances[static_cast<size_t>(right)]) {
            return left < right;
        }
        return distances[static_cast<size_t>(left)] > distances[static_cast<size_t>(right)];
    });
    const int n_features = static_cast<int>(data.cols());
    for (int index = 0; index < n_empty; ++index) {
        const int new_cluster = empty[static_cast<size_t>(index)];
        const int far = order[static_cast<size_t>(index)];
        const int old_cluster = labels(far);
        const double weight = weights[static_cast<size_t>(far)];
        for (int feature = 0; feature < n_features; ++feature) {
            centers_new(old_cluster, feature) -= data(far, feature) * weight;
            centers_new(new_cluster, feature) = data(far, feature) * weight;
        }
        weight_in_clusters[static_cast<size_t>(new_cluster)] = weight;
        weight_in_clusters[static_cast<size_t>(old_cluster)] -= weight;
    }
}

void average_centers(MatrixXd& centers, const std::vector<double>& weight_in_clusters) {
    int heaviest = 0;
    for (int cluster = 1; cluster < static_cast<int>(weight_in_clusters.size()); ++cluster) {
        if (weight_in_clusters[static_cast<size_t>(cluster)] > weight_in_clusters[static_cast<size_t>(heaviest)]) {
            heaviest = cluster;
        }
    }
    for (int cluster = 0; cluster < centers.rows(); ++cluster) {
        if (weight_in_clusters[static_cast<size_t>(cluster)] > 0.0) {
            const double scale = 1.0 / weight_in_clusters[static_cast<size_t>(cluster)];
            for (int feature = 0; feature < centers.cols(); ++feature) {
                centers(cluster, feature) *= scale;
            }
        } else {
            centers.row(cluster) = centers.row(heaviest);
        }
    }
}

struct LloydStep {
    MatrixXd centers;
    VectorXi labels;
    bool strict = false;
    double shift = 0.0;
};

LloydStep lloyd_once(const MatrixXd& data, const std::vector<double>& weights, const MatrixXd& centers_old,
                     bool update_centers) {
    LloydStep step;
    step.labels = VectorXi::Constant(data.rows(), -1);
    assign_labels(data, centers_old, step.labels);
    if (!update_centers) {
        step.centers = centers_old;
        return step;
    }
    const int n_clusters = static_cast<int>(centers_old.rows());
    const int n_features = static_cast<int>(data.cols());
    step.centers = MatrixXd::Zero(n_clusters, n_features);
    std::vector<double> weight_in_clusters(static_cast<size_t>(n_clusters), 0.0);
    for (int row = 0; row < data.rows(); ++row) {
        const int label = step.labels(row);
        const double weight = weights[static_cast<size_t>(row)];
        weight_in_clusters[static_cast<size_t>(label)] += weight;
        for (int feature = 0; feature < n_features; ++feature) {
            step.centers(label, feature) += data(row, feature) * weight;
        }
    }
    relocate_empty(data, weights, centers_old, step.centers, weight_in_clusters, step.labels);
    average_centers(step.centers, weight_in_clusters);
    step.shift = squared_shift(centers_old, step.centers);
    return step;
}

bool elkan_stable(const MatrixXd& data, int row, const MatrixXd& centers, int label, const MatrixXd& center_distance,
                  double upper) {
    const int n_clusters = static_cast<int>(centers.rows());
    for (int cluster = 0; cluster < n_clusters; ++cluster) {
        if (cluster == label) {
            continue;
        }
        if (upper > 0.5 * center_distance(label, cluster)) {
            return false;
        }
    }
    (void)data;
    (void)row;
    return true;
}

LloydStep elkan_once(const MatrixXd& data, const std::vector<double>& weights, const MatrixXd& centers_old,
                     const VectorXi& previous, const std::vector<double>& upper_bounds, bool update_centers) {
    LloydStep step;
    step.labels = VectorXi::Constant(data.rows(), -1);
    const int n_clusters = static_cast<int>(centers_old.rows());
    MatrixXd center_distance = MatrixXd::Zero(n_clusters, n_clusters);
    for (int left = 0; left < n_clusters; ++left) {
        for (int right = left + 1; right < n_clusters; ++right) {
            const double distance = std::sqrt(squared_distance(centers_old, left, centers_old, right));
            center_distance(left, right) = distance;
            center_distance(right, left) = distance;
        }
    }
    for (int row = 0; row < data.rows(); ++row) {
        const int prior = previous.size() == data.rows() ? previous(row) : 0;
        if (prior >= 0 && prior < n_clusters && row < static_cast<int>(upper_bounds.size()) &&
            elkan_stable(data, row, centers_old, prior, center_distance, upper_bounds[static_cast<size_t>(row)])) {
            step.labels(row) = prior;
            continue;
        }
        int best = 0;
        double best_distance = std::numeric_limits<double>::infinity();
        std::vector<double> center_norms(static_cast<size_t>(n_clusters));
        for (int cluster = 0; cluster < n_clusters; ++cluster) {
            double norm = 0.0;
            for (int feature = 0; feature < centers_old.cols(); ++feature) {
                norm += centers_old(cluster, feature) * centers_old(cluster, feature);
            }
            center_norms[static_cast<size_t>(cluster)] = norm;
            const double distance = norm - 2.0 * dot_row(data, row, centers_old, cluster);
            if (distance < best_distance) {
                best_distance = distance;
                best = cluster;
            }
        }
        step.labels(row) = best;
        (void)center_norms;
    }
    if (!update_centers) {
        step.centers = centers_old;
        return step;
    }
    const int n_features = static_cast<int>(data.cols());
    step.centers = MatrixXd::Zero(n_clusters, n_features);
    std::vector<double> weight_in_clusters(static_cast<size_t>(n_clusters), 0.0);
    for (int row = 0; row < data.rows(); ++row) {
        const int label = step.labels(row);
        const double weight = weights[static_cast<size_t>(row)];
        weight_in_clusters[static_cast<size_t>(label)] += weight;
        for (int feature = 0; feature < n_features; ++feature) {
            step.centers(label, feature) += data(row, feature) * weight;
        }
    }
    relocate_empty(data, weights, centers_old, step.centers, weight_in_clusters, step.labels);
    average_centers(step.centers, weight_in_clusters);
    step.shift = squared_shift(centers_old, step.centers);
    return step;
}

struct SingleRun {
    MatrixXd centers;
    VectorXi labels;
    double inertia = 0.0;
    int n_iter = 0;
};

SingleRun run_single(const MatrixXd& data, const std::vector<double>& weights, MatrixXd centers, int max_iter,
                     double tol, const std::string& algorithm) {
    const std::string method = (algorithm == "elkan" && centers.rows() > 1) ? "elkan" : "lloyd";
    VectorXi labels = VectorXi::Constant(data.rows(), -1);
    VectorXi labels_old = labels;
    std::vector<double> upper(static_cast<size_t>(data.rows()), std::numeric_limits<double>::infinity());
    bool strict = false;
    int iteration = 0;
    for (; iteration < max_iter; ++iteration) {
        LloydStep step = method == "elkan" ? elkan_once(data, weights, centers, labels, upper, true)
                                           : lloyd_once(data, weights, centers, true);
        centers = std::move(step.centers);
        bool unchanged = iteration > 0 && step.labels.size() == labels_old.size();
        if (unchanged) {
            for (int row = 0; row < step.labels.size(); ++row) {
                if (step.labels(row) != labels_old(row)) {
                    unchanged = false;
                    break;
                }
            }
        }
        if (unchanged) {
            labels = step.labels;
            strict = true;
            break;
        }
        labels_old = step.labels;
        labels = step.labels;
        if (method == "elkan") {
            for (int row = 0; row < data.rows(); ++row) {
                upper[static_cast<size_t>(row)] = std::sqrt(squared_distance(data, row, centers, labels(row)));
            }
        }
        if (step.shift <= tol) {
            break;
        }
    }
    if (!strict) {
        LloydStep refresh = method == "elkan" ? elkan_once(data, weights, centers, labels, upper, false)
                                              : lloyd_once(data, weights, centers, false);
        labels = refresh.labels;
    }
    double inertia = 0.0;
    for (int row = 0; row < data.rows(); ++row) {
        inertia += weights[static_cast<size_t>(row)] * squared_distance(data, row, centers, labels(row));
    }
    if (iteration == max_iter) {
        iteration = max_iter;
    } else {
        ++iteration;
    }
    return {std::move(centers), std::move(labels), inertia, iteration};
}

int resolved_n_init(int n_init, const std::string& init, int auto_random) {
    if (n_init > 0) {
        return n_init;
    }
    if (n_init < 0) {
        return init == "random" ? auto_random : 1;
    }
    throw std::invalid_argument("n_init must be positive or negative for auto");
}

KMeansSolution kmeans_centered(const MatrixXd& centered, const std::vector<double>& weights, int n_clusters,
                               int max_iter, double tol, const std::string& init, int n_init,
                               const std::string& algorithm, NumpyStream& rng, bool scale_tolerance,
                               const MatrixXd& variance_source) {
    if (init != "k-means++" && init != "random") {
        throw std::invalid_argument("init must be k-means++ or random");
    }
    if (algorithm != "lloyd" && algorithm != "elkan") {
        throw std::invalid_argument("algorithm must be lloyd or elkan");
    }
    if (n_clusters < 1 || n_clusters > centered.rows()) {
        throw std::invalid_argument("n_clusters must be in [1, n_samples]");
    }
    if (max_iter < 1) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (tol < 0.0) {
        throw std::invalid_argument("tol must be non-negative");
    }
    const int runs = resolved_n_init(n_init, init, 10);
    const double effective_tol = tol == 0.0 || !scale_tolerance ? tol : mean_population_variance(variance_source) * tol;
    const std::vector<double> squared_norms = row_squared_norms(centered);
    SingleRun best;
    bool have_best = false;
    for (int run = 0; run < runs; ++run) {
        MatrixXd start = init == "random" ? random_centers(centered, weights, n_clusters, rng)
                                          : kmeans_plusplus(centered, squared_norms, weights, n_clusters, rng);
        SingleRun candidate = run_single(centered, weights, std::move(start), max_iter, effective_tol, algorithm);
        if (!have_best || (candidate.inertia < best.inertia && !same_clustering(candidate.labels, best.labels, n_clusters))) {
            best = std::move(candidate);
            have_best = true;
        }
    }
    KMeansSolution solution;
    solution.centers = std::move(best.centers);
    solution.labels = std::move(best.labels);
    solution.inertia = best.inertia;
    solution.n_iter = best.n_iter;
    return solution;
}

void add_mean(MatrixXd& centers, const VectorXd& mean) {
    for (int cluster = 0; cluster < centers.rows(); ++cluster) {
        for (int feature = 0; feature < centers.cols(); ++feature) {
            centers(cluster, feature) += mean(feature);
        }
    }
}

MatrixXd rows_of(const MatrixXd& data, const std::vector<int>& indices) {
    MatrixXd subset(static_cast<int>(indices.size()), data.cols());
    for (int row = 0; row < static_cast<int>(indices.size()); ++row) {
        subset.row(row) = data.row(indices[static_cast<size_t>(row)]);
    }
    return subset;
}

struct BisectNode {
    std::vector<int> indices;
    VectorXd center;
    double score = 0.0;
    int left = -1;
    int right = -1;
};

double cluster_inertia(const MatrixXd& data, const std::vector<double>& weights, const MatrixXd& centers,
                       const VectorXi& labels, int label) {
    double total = 0.0;
    for (int row = 0; row < data.rows(); ++row) {
        if (labels(row) == label) {
            total += weights[static_cast<size_t>(row)] * squared_distance(data, row, centers, label);
        }
    }
    return total;
}

}  // namespace

KMeansSolution run_kmeans(const MatrixXd& X, int n_clusters, int max_iter, double tol, const std::string& init,
                          int random_state, int n_init, const std::string& algorithm, const VectorXd& sample_weight) {
    validation::check_X(X);
    MatrixXd centered = X;
    const VectorXd mean = column_means(X);
    for (int row = 0; row < centered.rows(); ++row) {
        for (int column = 0; column < centered.cols(); ++column) {
            centered(row, column) -= mean(column);
        }
    }
    const std::vector<double> weights = checked_weights(sample_weight, static_cast<int>(X.rows()));
    uint32_t seed = 0;
    if (random_state >= 0) {
        seed = static_cast<uint32_t>(random_state);
    } else {
        seed = std::random_device{}();
    }
    NumpyStream rng(seed);
    KMeansSolution solution =
        kmeans_centered(centered, weights, n_clusters, max_iter, tol, init, n_init, algorithm, rng, true, X);
    add_mean(solution.centers, mean);
    return solution;
}

Estimator& KMeans::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, y);
}

Estimator& KMeans::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    const KMeansSolution solution =
        run_kmeans(X, n_clusters_, max_iter_, tol_, init_, random_state_, n_init_, algorithm_, sample_weight_);
    centroids_ = solution.centers;
    labels_cache_ = solution.labels;
    inertia_cache_ = solution.inertia;
    n_iter_ = solution.n_iter;
    fitted_ = true;
    return *this;
}

MatrixXd KMeans::transform(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("KMeans must be fitted before transform.");
    MatrixXd distances(X.rows(), centroids_.rows());
    for (int row = 0; row < X.rows(); ++row) {
        for (int cluster = 0; cluster < centroids_.rows(); ++cluster) {
            distances(row, cluster) = std::sqrt(squared_distance(X, row, centroids_, cluster));
        }
    }
    return distances;
}

MatrixXd KMeans::inverse_transform(const MatrixXd& X) const {
    return X;
}

MatrixXd KMeans::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

VectorXi KMeans::predict_labels(const MatrixXd& X) const {
    if (!fitted_) throw std::runtime_error("KMeans must be fitted before predict_labels.");
    VectorXi labels(X.rows());
    assign_labels(X, centroids_, labels);
    return labels;
}

Params KMeans::get_params() const {
    Params params;
    params["n_clusters"] = std::to_string(n_clusters_);
    params["max_iter"] = std::to_string(max_iter_);
    params["tol"] = std::to_string(tol_);
    params["init"] = init_;
    params["random_state"] = std::to_string(random_state_);
    params["n_init"] = n_init_ < 0 ? "auto" : std::to_string(n_init_);
    params["algorithm"] = algorithm_;
    return params;
}

Estimator& KMeans::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    init_ = utils::get_param_string(params, "init", init_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    if (params.count("n_init")) {
        const std::string& value = params.at("n_init");
        n_init_ = (value == "auto") ? -1 : std::stoi(value);
    }
    algorithm_ = utils::get_param_string(params, "algorithm", algorithm_);
    return *this;
}

Estimator& BisectingKMeans::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    sample_weight_ = sample_weight;
    return fit(X, y);
}

Estimator& BisectingKMeans::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (n_clusters_ < 1 || n_clusters_ > X.rows()) {
        throw std::invalid_argument("n_clusters must be in [1, n_samples]");
    }
    if (init_ != "k-means++" && init_ != "random") {
        throw std::invalid_argument("init must be k-means++ or random");
    }
    if (algorithm_ != "lloyd" && algorithm_ != "elkan") {
        throw std::invalid_argument("algorithm must be lloyd or elkan");
    }
    if (bisecting_strategy_ != "biggest_inertia" && bisecting_strategy_ != "largest_cluster") {
        throw std::invalid_argument("bisecting_strategy must be biggest_inertia or largest_cluster");
    }
    if (n_init_ < 1) {
        throw std::invalid_argument("n_init must be at least 1");
    }
    MatrixXd centered = X;
    const VectorXd mean = column_means(X);
    for (int row = 0; row < centered.rows(); ++row) {
        for (int column = 0; column < centered.cols(); ++column) {
            centered(row, column) -= mean(column);
        }
    }
    const std::vector<double> weights = checked_weights(sample_weight_, static_cast<int>(X.rows()));
    uint32_t seed = 0;
    if (random_state_ >= 0) {
        seed = static_cast<uint32_t>(random_state_);
    } else {
        seed = std::random_device{}();
    }
    NumpyStream rng(seed);
    std::vector<BisectNode> nodes(1);
    nodes[0].indices.resize(static_cast<size_t>(X.rows()));
    std::iota(nodes[0].indices.begin(), nodes[0].indices.end(), 0);
    nodes[0].center = VectorXd::Zero(X.cols());
    auto leaves = [&]() {
        std::vector<int> found;
        std::vector<int> pending{0};
        while (!pending.empty()) {
            const int node = pending.back();
            pending.pop_back();
            if (nodes[static_cast<size_t>(node)].left < 0) {
                found.push_back(node);
            } else {
                pending.push_back(nodes[static_cast<size_t>(node)].right);
                pending.push_back(nodes[static_cast<size_t>(node)].left);
            }
        }
        return found;
    };
    for (int split = 0; split < n_clusters_ - 1; ++split) {
        const std::vector<int> leaf_ids = leaves();
        int chosen = leaf_ids.front();
        double best_score = nodes[static_cast<size_t>(chosen)].score;
        bool have_score = false;
        for (int leaf : leaf_ids) {
            if (nodes[static_cast<size_t>(leaf)].indices.size() < 2) {
                continue;
            }
            if (!have_score || nodes[static_cast<size_t>(leaf)].score > best_score) {
                best_score = nodes[static_cast<size_t>(leaf)].score;
                chosen = leaf;
                have_score = true;
            }
        }
        if (nodes[static_cast<size_t>(chosen)].indices.size() < 2) {
            throw std::invalid_argument("Cannot bisect a cluster with fewer than 2 samples");
        }
        const MatrixXd subset = rows_of(centered, nodes[static_cast<size_t>(chosen)].indices);
        std::vector<double> subset_weights(nodes[static_cast<size_t>(chosen)].indices.size());
        for (size_t index = 0; index < subset_weights.size(); ++index) {
            subset_weights[index] = weights[static_cast<size_t>(nodes[static_cast<size_t>(chosen)].indices[index])];
        }
        KMeansSolution best;
        bool have_best = false;
        for (int trial = 0; trial < n_init_; ++trial) {
            KMeansSolution candidate = kmeans_centered(subset, subset_weights, 2, max_iter_, tol_, init_, 1, algorithm_,
                                                       rng, false, subset);
            if (!have_best || candidate.inertia < best.inertia * (1.0 - 1e-6)) {
                best = std::move(candidate);
                have_best = true;
            }
        }
        VectorXd scores(2);
        if (bisecting_strategy_ == "largest_cluster") {
            scores(0) = 0.0;
            scores(1) = 0.0;
            for (int row = 0; row < best.labels.size(); ++row) {
                scores(best.labels(row)) += 1.0;
            }
        } else {
            scores(0) = cluster_inertia(subset, subset_weights, best.centers, best.labels, 0);
            scores(1) = cluster_inertia(subset, subset_weights, best.centers, best.labels, 1);
        }
        const int left_index = static_cast<int>(nodes.size());
        const int right_index = left_index + 1;
        nodes.push_back(BisectNode{});
        nodes.push_back(BisectNode{});
        for (int row = 0; row < best.labels.size(); ++row) {
            const int parent_index = nodes[static_cast<size_t>(chosen)].indices[static_cast<size_t>(row)];
            if (best.labels(row) == 0) {
                nodes[static_cast<size_t>(left_index)].indices.push_back(parent_index);
            } else {
                nodes[static_cast<size_t>(right_index)].indices.push_back(parent_index);
            }
        }
        nodes[static_cast<size_t>(left_index)].center = best.centers.row(0).transpose();
        nodes[static_cast<size_t>(right_index)].center = best.centers.row(1).transpose();
        nodes[static_cast<size_t>(left_index)].score = scores(0);
        nodes[static_cast<size_t>(right_index)].score = scores(1);
        nodes[static_cast<size_t>(chosen)].left = left_index;
        nodes[static_cast<size_t>(chosen)].right = right_index;
        nodes[static_cast<size_t>(chosen)].indices.clear();
    }
    const std::vector<int> leaf_ids = leaves();
    labels_ = VectorXi::Constant(X.rows(), -1);
    cluster_centers_ = MatrixXd::Zero(static_cast<int>(leaf_ids.size()), X.cols());
    for (int label = 0; label < static_cast<int>(leaf_ids.size()); ++label) {
        const BisectNode& leaf = nodes[static_cast<size_t>(leaf_ids[static_cast<size_t>(label)])];
        for (int feature = 0; feature < X.cols(); ++feature) {
            cluster_centers_(label, feature) = leaf.center(feature) + mean(feature);
        }
        for (int index : leaf.indices) {
            labels_(index) = label;
        }
    }
    inertia_ = 0.0;
    for (int row = 0; row < X.rows(); ++row) {
        inertia_ += weights[static_cast<size_t>(row)] * squared_distance(X, row, cluster_centers_, labels_(row));
    }
    fitted_ = true;
    return *this;
}

VectorXi BisectingKMeans::fit_predict(const MatrixXd& X) {
    fit(X, VectorXd());
    return labels_;
}

VectorXi BisectingKMeans::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("BisectingKMeans must be fitted before predict");
    }
    if (X.cols() != cluster_centers_.cols()) {
        throw std::invalid_argument("X must have the same number of features as training data");
    }
    VectorXi predictions(X.rows());
    assign_labels(X, cluster_centers_, predictions);
    return predictions;
}

Params BisectingKMeans::get_params() const {
    Params params;
    params["n_clusters"] = std::to_string(n_clusters_);
    params["max_iter"] = std::to_string(max_iter_);
    params["tol"] = std::to_string(tol_);
    params["init"] = init_;
    params["random_state"] = std::to_string(random_state_);
    params["n_init"] = std::to_string(n_init_);
    params["algorithm"] = algorithm_;
    params["bisecting_strategy"] = bisecting_strategy_;
    return params;
}

Estimator& BisectingKMeans::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    init_ = utils::get_param_string(params, "init", init_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    n_init_ = utils::get_param_int(params, "n_init", n_init_);
    algorithm_ = utils::get_param_string(params, "algorithm", algorithm_);
    bisecting_strategy_ = utils::get_param_string(params, "bisecting_strategy", bisecting_strategy_);
    return *this;
}

}  // namespace cluster
}  // namespace ingenuityml
