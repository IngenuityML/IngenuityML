#include "ingenuityml/manifold.hpp"
#include "ingenuityml/lapack_detail.hpp"

#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ingenuityml {
namespace manifold {

namespace {

double minkowski_p(const std::map<std::string, double>& params, double fallback) {
    const auto found = params.find("p");
    if (found == params.end()) {
        return fallback;
    }
    if (!(found->second > 0.0)) {
        throw std::invalid_argument("minkowski p must be positive");
    }
    return found->second;
}

double row_distance(const MatrixXd& X, int left, int right, const std::string& metric, double p) {
    if (metric == "euclidean" || (metric == "minkowski" && p == 2.0)) {
        return (X.row(left) - X.row(right)).norm();
    }
    if (metric == "manhattan" || (metric == "minkowski" && p == 1.0)) {
        return (X.row(left) - X.row(right)).cwiseAbs().sum();
    }
    if (metric == "chebyshev") {
        return (X.row(left) - X.row(right)).cwiseAbs().maxCoeff();
    }
    if (metric == "cosine") {
        const double left_norm = X.row(left).norm();
        const double right_norm = X.row(right).norm();
        if (left_norm == 0.0 || right_norm == 0.0) {
            return 0.0;
        }
        return 1.0 - X.row(left).dot(X.row(right)) / (left_norm * right_norm);
    }
    if (metric == "minkowski") {
        double total = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            total += std::pow(std::abs(X(left, feature) - X(right, feature)), p);
        }
        return std::pow(total, 1.0 / p);
    }
    throw std::invalid_argument("metric must be euclidean, manhattan, minkowski, chebyshev, cosine, or precomputed");
}

void require_neighbor_algorithm(const std::string& algorithm, const std::string& metric) {
    if (algorithm != "auto" && algorithm != "brute" && algorithm != "kd_tree" && algorithm != "ball_tree") {
        throw std::invalid_argument("neighbors_algorithm must be auto, brute, kd_tree, or ball_tree");
    }
    const bool minkowski = metric == "minkowski" || metric == "euclidean" || metric == "manhattan" || metric == "chebyshev";
    if ((algorithm == "kd_tree" || algorithm == "ball_tree") && !minkowski) {
        throw std::invalid_argument("kd_tree and ball_tree require a Minkowski metric");
    }
}

MatrixXd pairwise_distances(const MatrixXd& X, const std::string& metric, double p) {
    if (metric == "precomputed") {
        if (X.rows() != X.cols()) {
            throw std::invalid_argument("A precomputed metric must be square");
        }
        return X;
    }
    MatrixXd distances = MatrixXd::Zero(X.rows(), X.rows());
    for (int left = 0; left < X.rows(); ++left) {
        for (int right = left + 1; right < X.rows(); ++right) {
            const double distance = row_distance(X, left, right, metric, p);
            distances(left, right) = distance;
            distances(right, left) = distance;
        }
    }
    return distances;
}

std::vector<std::vector<int>> neighbor_indices(const MatrixXd& X, int n_neighbors, double radius, const std::string& metric,
                                               double p) {
    const int samples = static_cast<int>(X.rows());
    std::vector<std::vector<int>> neighbors(static_cast<size_t>(samples));
    const MatrixXd source = metric == "precomputed" ? X : pairwise_distances(X, metric, p);
    for (int row = 0; row < samples; ++row) {
        std::vector<std::pair<double, int>> distances;
        for (int other = 0; other < samples; ++other) {
            if (other == row) {
                continue;
            }
            distances.emplace_back(source(row, other), other);
        }
        if (radius >= 0.0 && n_neighbors < 0) {
            for (const auto& entry : distances) {
                if (entry.first <= radius) {
                    neighbors[static_cast<size_t>(row)].push_back(entry.second);
                }
            }
            continue;
        }
        const int kept = std::min(n_neighbors, static_cast<int>(distances.size()));
        std::partial_sort(distances.begin(), distances.begin() + kept, distances.end());
        for (int index = 0; index < kept; ++index) {
            neighbors[static_cast<size_t>(row)].push_back(distances[static_cast<size_t>(index)].second);
        }
    }
    return neighbors;
}

MatrixXd neighbor_graph(const MatrixXd& X, const std::vector<std::vector<int>>& neighbors, const std::string& metric, double p) {
    const int samples = static_cast<int>(X.rows());
    const double infinity = std::numeric_limits<double>::infinity();
    MatrixXd graph = MatrixXd::Constant(samples, samples, infinity);
    for (int row = 0; row < samples; ++row) {
        graph(row, row) = 0.0;
    }
    const MatrixXd source = metric == "precomputed" ? X : MatrixXd();
    for (int row = 0; row < samples; ++row) {
        for (int neighbor : neighbors[static_cast<size_t>(row)]) {
            const double distance = metric == "precomputed" ? source(row, neighbor) : row_distance(X, row, neighbor, metric, p);
            graph(row, neighbor) = std::min(graph(row, neighbor), distance);
            graph(neighbor, row) = std::min(graph(neighbor, row), distance);
        }
    }
    return graph;
}

void connect_components(MatrixXd& graph, const MatrixXd& X, const std::string& metric, double p) {
    const int samples = static_cast<int>(graph.rows());
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<int> labels(static_cast<size_t>(samples), -1);
    int components = 0;
    for (int start = 0; start < samples; ++start) {
        if (labels[static_cast<size_t>(start)] >= 0) {
            continue;
        }
        std::vector<int> stack{start};
        labels[static_cast<size_t>(start)] = components;
        while (!stack.empty()) {
            const int node = stack.back();
            stack.pop_back();
            for (int other = 0; other < samples; ++other) {
                if (labels[static_cast<size_t>(other)] < 0 && std::isfinite(graph(node, other))) {
                    labels[static_cast<size_t>(other)] = components;
                    stack.push_back(other);
                }
            }
        }
        ++components;
    }
    while (components > 1) {
        double best = infinity;
        int left = 0;
        int right = 1;
        for (int row = 0; row < samples; ++row) {
            for (int column = row + 1; column < samples; ++column) {
                if (labels[static_cast<size_t>(row)] == labels[static_cast<size_t>(column)]) {
                    continue;
                }
                const double distance = metric == "precomputed" ? X(row, column) : row_distance(X, row, column, metric, p);
                if (distance < best) {
                    best = distance;
                    left = row;
                    right = column;
                }
            }
        }
        graph(left, right) = best;
        graph(right, left) = best;
        const int merged = labels[static_cast<size_t>(right)];
        const int keep = labels[static_cast<size_t>(left)];
        for (int index = 0; index < samples; ++index) {
            if (labels[static_cast<size_t>(index)] == merged) {
                labels[static_cast<size_t>(index)] = keep;
            }
        }
        --components;
    }
}

MatrixXd floyd_warshall(MatrixXd graph) {
    const int samples = static_cast<int>(graph.rows());
    for (int mid = 0; mid < samples; ++mid) {
        for (int left = 0; left < samples; ++left) {
            if (!std::isfinite(graph(left, mid))) {
                continue;
            }
            for (int right = 0; right < samples; ++right) {
                if (!std::isfinite(graph(mid, right))) {
                    continue;
                }
                graph(left, right) = std::min(graph(left, right), graph(left, mid) + graph(mid, right));
            }
        }
    }
    return graph;
}

MatrixXd dijkstra(const MatrixXd& graph) {
    const int samples = static_cast<int>(graph.rows());
    const double infinity = std::numeric_limits<double>::infinity();
    MatrixXd distances = MatrixXd::Constant(samples, samples, infinity);
    for (int source = 0; source < samples; ++source) {
        using Node = std::pair<double, int>;
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> queue;
        distances(source, source) = 0.0;
        queue.emplace(0.0, source);
        while (!queue.empty()) {
            const auto [distance, node] = queue.top();
            queue.pop();
            if (distance > distances(source, node)) {
                continue;
            }
            for (int other = 0; other < samples; ++other) {
                if (!std::isfinite(graph(node, other))) {
                    continue;
                }
                const double next = distance + graph(node, other);
                if (next < distances(source, other)) {
                    distances(source, other) = next;
                    queue.emplace(next, other);
                }
            }
        }
    }
    return distances;
}

VectorXd column_mean(const MatrixXd& matrix) {
    VectorXd mean = VectorXd::Zero(matrix.cols());
    for (int row = 0; row < matrix.rows(); ++row) {
        mean += matrix.row(row).transpose();
    }
    if (matrix.rows() > 0) {
        mean /= static_cast<double>(matrix.rows());
    }
    return mean;
}

MatrixXd classical_embedding(const MatrixXd& distances, int components) {
    const int samples = static_cast<int>(distances.rows());
    const int kept = std::min(components, samples);
    MatrixXd gram = distances.array().square().matrix();
    const VectorXd means = column_mean(gram);
    for (int row = 0; row < samples; ++row) {
        double row_sum = 0.0;
        for (int column = 0; column < samples; ++column) {
            row_sum += gram(row, column);
        }
        const double row_mean = row_sum / static_cast<double>(samples);
        for (int column = 0; column < samples; ++column) {
            gram(row, column) = -0.5 * (gram(row, column) - means(column) - row_mean + means.mean());
        }
    }
    const auto pairs = lapack_detail::dense_extremal_eigen(gram, kept, true);
    MatrixXd embedding = MatrixXd::Zero(samples, kept);
    for (int column = 0; column < kept; ++column) {
        const double scale = pairs.values(column) > 0.0 ? std::sqrt(pairs.values(column)) : 0.0;
        embedding.col(column) = pairs.vectors.col(column) * scale;
    }
    return embedding;
}

std::vector<double> isotonic_predict(const std::vector<double>& x, const std::vector<double>& y) {
    const int count = static_cast<int>(x.size());
    std::vector<int> order(static_cast<size_t>(count));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int left, int right) { return x[static_cast<size_t>(left)] < x[static_cast<size_t>(right)]; });
    struct Block {
        double sum = 0.0;
        int count = 0;
    };
    std::vector<Block> blocks;
    std::vector<int> assignment(static_cast<size_t>(count));
    for (int index = 0; index < count; ++index) {
        blocks.push_back({y[static_cast<size_t>(order[static_cast<size_t>(index)])], 1});
        assignment[static_cast<size_t>(index)] = static_cast<int>(blocks.size()) - 1;
        while (blocks.size() >= 2) {
            const Block& previous = blocks[blocks.size() - 2];
            const Block& current = blocks.back();
            if (previous.sum / previous.count <= current.sum / current.count) {
                break;
            }
            Block merged{previous.sum + current.sum, previous.count + current.count};
            blocks.pop_back();
            blocks.back() = merged;
        }
    }
    std::vector<double> fitted(static_cast<size_t>(count));
    int cursor = 0;
    for (const Block& block : blocks) {
        const double value = block.sum / static_cast<double>(block.count);
        for (int repeat = 0; repeat < block.count; ++repeat) {
            fitted[static_cast<size_t>(order[static_cast<size_t>(cursor++)])] = value;
        }
    }
    return fitted;
}

struct SmacofResult {
    MatrixXd embedding;
    double stress = 0.0;
    int n_iter = 0;
};

SmacofResult smacof_single(const MatrixXd& dissimilarities, bool metric, MatrixXd configuration, int max_iter, double eps,
                           bool normalized) {
    const int samples = static_cast<int>(dissimilarities.rows());
    const int components = static_cast<int>(configuration.cols());
    std::vector<double> flat;
    flat.reserve(static_cast<size_t>(samples * samples));
    for (int row = 0; row < samples; ++row) {
        for (int column = 0; column < samples; ++column) {
            flat.push_back(row < column ? dissimilarities(row, column) : 0.0);
        }
    }
    MatrixXd distances = pairwise_distances(configuration, "euclidean", 2.0);
    double old_stress = 0.0;
    bool have_old = false;
    MatrixXd disparities = dissimilarities;
    int iteration = 0;
    double stress = 0.0;
    for (; iteration < max_iter; ++iteration) {
        if (metric) {
            disparities = dissimilarities;
        } else {
            std::vector<double> x_values;
            std::vector<double> y_values;
            std::vector<int> slots;
            for (int index = 0; index < static_cast<int>(flat.size()); ++index) {
                if (flat[static_cast<size_t>(index)] == 0.0) {
                    continue;
                }
                slots.push_back(index);
                x_values.push_back(flat[static_cast<size_t>(index)]);
                const int row = index / samples;
                const int column = index % samples;
                y_values.push_back(iteration < 1 ? flat[static_cast<size_t>(index)] : distances(row, column));
            }
            const std::vector<double> predicted = iteration < 1 ? x_values : isotonic_predict(x_values, y_values);
            std::vector<double> expanded(flat.size(), 0.0);
            for (int index = 0; index < static_cast<int>(slots.size()); ++index) {
                expanded[static_cast<size_t>(slots[static_cast<size_t>(index)])] = predicted[static_cast<size_t>(index)];
            }
            double square = 0.0;
            for (double value : expanded) {
                square += value * value;
            }
            const double scale = std::sqrt((static_cast<double>(samples * (samples - 1)) / 2.0) / std::max(square, 1e-16));
            disparities = MatrixXd::Zero(samples, samples);
            for (int index = 0; index < static_cast<int>(expanded.size()); ++index) {
                const int row = index / samples;
                const int column = index % samples;
                disparities(row, column) = expanded[static_cast<size_t>(index)] * scale;
            }
            disparities += disparities.transpose();
        }
        for (int row = 0; row < samples; ++row) {
            for (int column = 0; column < samples; ++column) {
                if (distances(row, column) == 0.0) {
                    distances(row, column) = 1e-5;
                }
            }
        }
        MatrixXd ratio = disparities.cwiseQuotient(distances);
        MatrixXd transform = -ratio;
        for (int row = 0; row < samples; ++row) {
            transform(row, row) += ratio.row(row).sum();
        }
        configuration = transform * configuration / static_cast<double>(samples);
        distances = pairwise_distances(configuration, "euclidean", 2.0);
        stress = 0.0;
        for (int row = 0; row < samples; ++row) {
            for (int column = 0; column < samples; ++column) {
                const double delta = distances(row, column) - disparities(row, column);
                stress += delta * delta;
            }
        }
        stress *= 0.5;
        if (have_old) {
            const double sum_squared = distances.squaredNorm();
            if ((old_stress - stress) / (sum_squared / 2.0) < eps) {
                ++iteration;
                break;
            }
        }
        old_stress = stress;
        have_old = true;
    }
    if (iteration == max_iter) {
        // The loop already counted a full run.
    } else if (iteration == 0) {
        iteration = 1;
    }
    if (normalized) {
        stress = std::sqrt(stress / std::max(distances.squaredNorm() / 2.0, 1e-16));
    }
    return {configuration, stress, std::max(iteration, 1)};
}

MatrixXd null_space(const MatrixXd& matrix, int components, int skip, const std::string& solver, double tol, int max_iter,
                    int random_state) {
    std::string chosen = solver;
    const int request = components + skip;
    if (chosen == "auto") {
        chosen = matrix.rows() > 200 && request < 10 ? "arpack" : "dense";
    }
    lapack_detail::EigenPairs pairs;
    if (chosen == "dense") {
        pairs = lapack_detail::dense_extremal_eigen(matrix, request, false);
    } else if (chosen == "arpack") {
        uint32_t seed = random_state >= 0 ? static_cast<uint32_t>(random_state) : std::random_device{}();
        lapack_detail::NumpyStream stream(seed);
        pairs = lapack_detail::shift_invert_smallest_eigen(matrix, request, tol, max_iter, stream);
    } else {
        throw std::invalid_argument("eigen_solver must be auto, arpack, or dense");
    }
    std::vector<int> order(static_cast<size_t>(pairs.values.size()));
    std::iota(order.begin(), order.end(), 0);
    if (static_cast<int>(order.size()) > skip) {
        std::sort(order.begin() + skip, order.end(), [&](int left, int right) {
            return std::abs(pairs.values(left)) < std::abs(pairs.values(right));
        });
    }
    const int kept = std::max(0, static_cast<int>(order.size()) - skip);
    MatrixXd embedding(matrix.rows(), std::min(components, kept));
    for (int column = 0; column < embedding.cols(); ++column) {
        embedding.col(column) = pairs.vectors.col(order[static_cast<size_t>(skip + column)]);
    }
    lapack_detail::flip_eigen_signs(embedding);
    return embedding;
}

void add_local_block(MatrixXd& matrix, const std::vector<int>& neighbors, const MatrixXd& update) {
    for (int row = 0; row < static_cast<int>(neighbors.size()); ++row) {
        for (int column = 0; column < static_cast<int>(neighbors.size()); ++column) {
            matrix(neighbors[static_cast<size_t>(row)], neighbors[static_cast<size_t>(column)]) += update(row, column);
        }
    }
}

MatrixXd local_basis(const MatrixXd& centered, int components, bool largest) {
    const int rows = static_cast<int>(centered.rows());
    const int cols = static_cast<int>(centered.cols());
    if (rows > cols) {
        Eigen::JacobiSVD<MatrixXd> svd(centered, Eigen::ComputeFullU);
        return largest ? svd.matrixU().leftCols(std::min(components, rows)) : svd.matrixU();
    }
    const MatrixXd gram = centered * centered.transpose();
    const auto pairs = lapack_detail::dense_extremal_eigen(gram, largest ? std::min(components, rows) : rows, true);
    return pairs.vectors;
}

double median_of(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t mid = values.size() / 2;
    if (values.size() % 2 == 0) {
        return 0.5 * (values[mid - 1] + values[mid]);
    }
    return values[mid];
}

MatrixXd normalized_laplacian(const MatrixXd& affinity, VectorXd& diagonal) {
    const int samples = static_cast<int>(affinity.rows());
    diagonal = VectorXd::Ones(samples);
    VectorXd degree = VectorXd::Zero(samples);
    for (int row = 0; row < samples; ++row) {
        degree(row) = std::max(affinity.row(row).sum(), 0.0);
        diagonal(row) = degree(row) > 0.0 ? 1.0 / std::sqrt(degree(row)) : 1.0;
    }
    MatrixXd laplacian = MatrixXd::Zero(samples, samples);
    for (int row = 0; row < samples; ++row) {
        for (int column = 0; column < samples; ++column) {
            if (row == column) {
                laplacian(row, column) = degree(row) > 0.0 ? 1.0 : 0.0;
            } else if (degree(row) > 0.0 && degree(column) > 0.0) {
                laplacian(row, column) = -affinity(row, column) * diagonal(row) * diagonal(column);
            }
        }
    }
    return laplacian;
}

void flip_embedding_rows(MatrixXd& embedding) {
    for (int row = 0; row < embedding.rows(); ++row) {
        int pivot = 0;
        double magnitude = 0.0;
        for (int column = 0; column < embedding.cols(); ++column) {
            const double value = std::abs(embedding(row, column));
            if (value > magnitude) {
                magnitude = value;
                pivot = column;
            }
        }
        if (embedding(row, pivot) < 0.0) {
            embedding.row(row) *= -1.0;
        }
    }
}

} // namespace

MDS::MDS(int n_components, bool metric_mds, int n_init, const std::string& init, int max_iter, double eps, int random_state,
         const std::string& dissimilarity, const std::string& metric, const std::map<std::string, double>& metric_params,
         bool normalized_stress, bool has_init, const MatrixXd& init_embedding)
    : n_components_(n_components), metric_mds_(metric_mds), n_init_(n_init), init_(init), max_iter_(max_iter), eps_(eps),
      random_state_(random_state), dissimilarity_(dissimilarity), metric_(metric), metric_params_(metric_params),
      normalized_stress_(normalized_stress), has_init_(has_init), init_embedding_(init_embedding) {}

Estimator& MDS::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (n_components_ <= 0 || max_iter_ <= 0 || n_init_ <= 0 || eps_ < 0.0) {
        throw std::invalid_argument("n_components, n_init, and max_iter must be positive and eps must be non-negative");
    }
    std::string start = init_ == "warn" ? "random" : init_;
    if (start != "random" && start != "classical_mds") {
        throw std::invalid_argument("init must be random or classical_mds");
    }
    const bool precomputed = dissimilarity_ == "precomputed" || metric_ == "precomputed";
    const double power = minkowski_p(metric_params_, 2.0);
    const MatrixXd dissimilarities = precomputed ? pairwise_distances(X, "precomputed", power)
                                                 : pairwise_distances(X, metric_, power);
    if ((dissimilarities - dissimilarities.transpose()).cwiseAbs().maxCoeff() > 1e-8) {
        throw std::invalid_argument("Dissimilarity matrix must be symmetric");
    }
    if ((has_init_ || start == "classical_mds") && n_init_ > 1) {
        throw std::invalid_argument("n_init must be 1 when init is not random");
    }
    uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    lapack_detail::NumpyStream stream(seed);
    const int samples = static_cast<int>(dissimilarities.rows());
    double best_stress = std::numeric_limits<double>::infinity();
    const bool normalize = normalized_stress_;
    for (int restart = 0; restart < (start == "random" && !has_init_ ? n_init_ : 1); ++restart) {
        MatrixXd configuration;
        if (has_init_) {
            if (init_embedding_.rows() != samples) {
                throw std::invalid_argument("init embedding must have one row per sample");
            }
            configuration = init_embedding_;
        } else if (start == "classical_mds") {
            configuration = classical_embedding(dissimilarities, n_components_);
        } else {
            configuration = MatrixXd(samples, n_components_);
            for (int row = 0; row < samples; ++row) {
                for (int column = 0; column < n_components_; ++column) {
                    configuration(row, column) = stream.random();
                }
            }
        }
        const SmacofResult result =
            smacof_single(dissimilarities, metric_mds_, configuration, max_iter_, eps_, normalize);
        if (result.stress < best_stress) {
            best_stress = result.stress;
            embedding_ = result.embedding;
            n_iter_ = result.n_iter;
            stress_ = result.stress;
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd MDS::transform(const MatrixXd&) const {
    if (!fitted_) {
        throw std::runtime_error("MDS must be fitted before transform");
    }
    return embedding_;
}

MatrixXd MDS::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("MDS does not support inverse_transform");
}

MatrixXd MDS::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return embedding_;
}

Params MDS::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"metric_mds", metric_mds_ ? "true" : "false"},
            {"n_init", std::to_string(n_init_)},
            {"init", init_},
            {"max_iter", std::to_string(max_iter_)},
            {"eps", std::to_string(eps_)},
            {"random_state", std::to_string(random_state_)},
            {"dissimilarity", dissimilarity_},
            {"metric", metric_},
            {"normalized_stress", normalized_stress_ ? "true" : "false"}};
}

Estimator& MDS::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    metric_mds_ = utils::get_param_bool(params, "metric_mds", metric_mds_);
    n_init_ = utils::get_param_int(params, "n_init", n_init_);
    init_ = utils::get_param_string(params, "init", init_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    eps_ = utils::get_param_double(params, "eps", eps_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    dissimilarity_ = utils::get_param_string(params, "dissimilarity", dissimilarity_);
    metric_ = utils::get_param_string(params, "metric", metric_);
    normalized_stress_ = utils::get_param_bool(params, "normalized_stress", normalized_stress_);
    return *this;
}

Isomap::Isomap(int n_components, int n_neighbors, double radius, const std::string& metric, double p,
               const std::map<std::string, double>& metric_params, const std::string& path_method,
               const std::string& eigen_solver, double tol, int max_iter, const std::string& neighbors_algorithm)
    : n_components_(n_components), n_neighbors_(n_neighbors), radius_(radius), metric_(metric), p_(p),
      metric_params_(metric_params), path_method_(path_method), eigen_solver_(eigen_solver), tol_(tol),
      max_iter_(max_iter), neighbors_algorithm_(neighbors_algorithm) {}

Estimator& Isomap::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (n_neighbors_ >= 0 && radius_ >= 0.0) {
        throw std::invalid_argument("Both n_neighbors and radius are provided");
    }
    if (n_neighbors_ < 0 && radius_ < 0.0) {
        throw std::invalid_argument("Either n_neighbors or radius must be provided");
    }
    if (path_method_ != "auto" && path_method_ != "FW" && path_method_ != "D") {
        throw std::invalid_argument("path_method must be auto, FW, or D");
    }
    require_neighbor_algorithm(neighbors_algorithm_, metric_);
    const double power = minkowski_p(metric_params_, p_);
    auto neighbors = neighbor_indices(X, n_neighbors_, radius_, metric_, power);
    MatrixXd graph = neighbor_graph(X, neighbors, metric_, power);
    connect_components(graph, X, metric_, power);
    dist_matrix_ = (path_method_ == "FW") ? floyd_warshall(graph) : dijkstra(graph);
    MatrixXd kernel = -0.5 * dist_matrix_.array().square().matrix();
    kernel_pca_ = decomposition::KernelPCA(n_components_, "precomputed", 1.0, 3.0, 1.0, {}, 1.0, false, eigen_solver_,
                                            tol_, max_iter_, -1, false, -1);
    embedding_ = kernel_pca_.fit_transform(kernel, VectorXd());
    fitted_ = true;
    return *this;
}

MatrixXd Isomap::transform(const MatrixXd&) const {
    if (!fitted_) {
        throw std::runtime_error("Isomap must be fitted before transform");
    }
    return embedding_;
}

MatrixXd Isomap::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("Isomap does not support inverse_transform");
}

MatrixXd Isomap::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return embedding_;
}

Params Isomap::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"n_neighbors", std::to_string(n_neighbors_)},
            {"radius", std::to_string(radius_)},
            {"metric", metric_},
            {"p", std::to_string(p_)},
            {"path_method", path_method_},
            {"eigen_solver", eigen_solver_},
            {"tol", std::to_string(tol_)},
            {"max_iter", std::to_string(max_iter_)},
            {"neighbors_algorithm", neighbors_algorithm_}};
}

Estimator& Isomap::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    n_neighbors_ = utils::get_param_int(params, "n_neighbors", n_neighbors_);
    radius_ = utils::get_param_double(params, "radius", radius_);
    metric_ = utils::get_param_string(params, "metric", metric_);
    p_ = utils::get_param_double(params, "p", p_);
    path_method_ = utils::get_param_string(params, "path_method", path_method_);
    eigen_solver_ = utils::get_param_string(params, "eigen_solver", eigen_solver_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    neighbors_algorithm_ = utils::get_param_string(params, "neighbors_algorithm", neighbors_algorithm_);
    return *this;
}

LocallyLinearEmbedding::LocallyLinearEmbedding(int n_components, int n_neighbors, const std::string& method, double reg,
                                               const std::string& eigen_solver, double tol, int max_iter,
                                               double hessian_tol, double modified_tol, const std::string& neighbors_algorithm,
                                               int random_state)
    : n_components_(n_components), n_neighbors_(n_neighbors), method_(method), reg_(reg), eigen_solver_(eigen_solver),
      tol_(tol), max_iter_(max_iter), hessian_tol_(hessian_tol), modified_tol_(modified_tol),
      neighbors_algorithm_(neighbors_algorithm), random_state_(random_state) {}

Estimator& LocallyLinearEmbedding::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    const int samples = static_cast<int>(X.rows());
    const int features = static_cast<int>(X.cols());
    if (n_components_ <= 0 || n_components_ > features) {
        throw std::invalid_argument("output dimension must be less than or equal to input dimension");
    }
    if (n_neighbors_ <= 0 || n_neighbors_ >= samples) {
        throw std::invalid_argument("n_neighbors must be positive and smaller than n_samples");
    }
    if (method_ != "standard" && method_ != "hessian" && method_ != "modified" && method_ != "ltsa") {
        throw std::invalid_argument("method must be standard, hessian, modified, or ltsa");
    }
    require_neighbor_algorithm(neighbors_algorithm_, "euclidean");
    const auto neighbors = neighbor_indices(X, n_neighbors_, -1.0, "euclidean", 2.0);
    MatrixXd reconstruction = MatrixXd::Zero(samples, samples);
    if (method_ == "standard") {
        MatrixXd weights = MatrixXd::Zero(samples, samples);
        for (int row = 0; row < samples; ++row) {
            const auto& index = neighbors[static_cast<size_t>(row)];
            const int width = static_cast<int>(index.size());
            MatrixXd centered(width, features);
            for (int column = 0; column < width; ++column) {
                centered.row(column) = X.row(index[static_cast<size_t>(column)]) - X.row(row);
            }
            MatrixXd gram = centered * centered.transpose();
            const double trace = gram.trace();
            gram.diagonal().array() += trace > 0.0 ? reg_ * trace : reg_;
            Eigen::LLT<MatrixXd> factor(gram);
            VectorXd solution = VectorXd::Ones(width);
            if (factor.info() == Eigen::Success) {
                solution = factor.solve(VectorXd::Ones(width));
            }
            const double total = solution.sum();
            if (std::abs(total) > 0.0) {
                solution /= total;
            }
            for (int column = 0; column < width; ++column) {
                weights(row, index[static_cast<size_t>(column)]) = solution(column);
            }
        }
        reconstruction = weights.transpose() * weights - weights.transpose() - weights;
        reconstruction.diagonal().array() += 1.0;
    } else if (method_ == "hessian") {
        const int pairs = n_components_ * (n_components_ + 1) / 2;
        if (n_neighbors_ <= n_components_ + pairs) {
            throw std::invalid_argument("for method='hessian', n_neighbors must be greater than n_components * (n_components + 3) / 2");
        }
        for (int row = 0; row < samples; ++row) {
            const auto& index = neighbors[static_cast<size_t>(row)];
            MatrixXd neighborhood(index.size(), features);
            for (int column = 0; column < static_cast<int>(index.size()); ++column) {
                neighborhood.row(column) = X.row(index[static_cast<size_t>(column)]);
            }
            neighborhood.rowwise() -= column_mean(neighborhood).transpose();
            const MatrixXd basis = local_basis(neighborhood, n_components_, true);
            MatrixXd design = MatrixXd::Ones(static_cast<int>(index.size()), 1 + n_components_ + pairs);
            design.middleCols(1, n_components_) = basis.leftCols(n_components_);
            int cursor = 1 + n_components_;
            for (int left = 0; left < n_components_; ++left) {
                for (int right = left; right < n_components_; ++right) {
                    design.col(cursor++) = basis.col(left).cwiseProduct(basis.col(right));
                }
            }
            Eigen::HouseholderQR<MatrixXd> qr(design);
            const MatrixXd q = qr.householderQ() * MatrixXd::Identity(design.rows(), design.rows());
            MatrixXd hessian = q.rightCols(design.rows() - n_components_ - 1);
            VectorXd scale = VectorXd::Zero(hessian.cols());
            for (int column = 0; column < hessian.cols(); ++column) {
                scale(column) = hessian.col(column).sum();
                if (std::abs(scale(column)) < hessian_tol_) {
                    scale(column) = 1.0;
                }
                hessian.col(column) /= scale(column);
            }
            add_local_block(reconstruction, index, hessian * hessian.transpose());
        }
    } else if (method_ == "modified") {
        if (n_neighbors_ < n_components_) {
            throw std::invalid_argument("modified LLE requires n_neighbors >= n_components");
        }
        const int nev = std::min(features, n_neighbors_);
        for (int row = 0; row < samples; ++row) {
            const auto& index = neighbors[static_cast<size_t>(row)];
            MatrixXd neighborhood(n_neighbors_, features);
            for (int column = 0; column < n_neighbors_; ++column) {
                neighborhood.row(column) = X.row(index[static_cast<size_t>(column)]) - X.row(row);
            }
            MatrixXd vectors;
            VectorXd values;
            if (n_neighbors_ > features) {
                Eigen::JacobiSVD<MatrixXd> svd(neighborhood, Eigen::ComputeFullU);
                vectors = svd.matrixU();
                values = svd.singularValues().array().square().matrix();
            } else {
                const auto pairs = lapack_detail::dense_extremal_eigen(neighborhood * neighborhood.transpose(), n_neighbors_, true);
                vectors = pairs.vectors;
                values = pairs.values;
            }
            const double regularizer = 1e-3 * values.sum();
            VectorXd tmp = vectors.transpose() * VectorXd::Ones(n_neighbors_);
            for (int column = 0; column < n_neighbors_; ++column) {
                const double denominator = column < nev ? values(std::min(column, static_cast<int>(values.size()) - 1)) + regularizer
                                                        : regularizer;
                tmp(column) /= denominator == 0.0 ? regularizer : denominator;
            }
            VectorXd regularized = vectors * tmp;
            const double weight_sum = regularized.sum();
            if (weight_sum != 0.0) {
                regularized /= weight_sum;
            }
            double tail = 0.0;
            double head = 0.0;
            for (int column = 0; column < values.size(); ++column) {
                if (column < n_components_) {
                    head += values(column);
                } else {
                    tail += values(column);
                }
            }
            const double eta = head == 0.0 ? 0.0 : tail / head;
            int almost_null = n_neighbors_ - nev;
            double cumulative = 0.0;
            for (int column = static_cast<int>(values.size()) - 1; column >= 0; --column) {
                cumulative += values(column);
                const double prefix = values.sum() - cumulative;
                if (prefix > 0.0 && cumulative / prefix < eta) {
                    almost_null = n_neighbors_ - column;
                }
            }
            almost_null = std::max(1, std::min(almost_null, n_neighbors_));
            const MatrixXd selected = vectors.rightCols(almost_null);
            const double alpha = selected.colwise().sum().norm() / std::sqrt(static_cast<double>(almost_null));
            VectorXd house = VectorXd::Constant(almost_null, alpha) - selected.transpose() * VectorXd::Ones(n_neighbors_);
            const double house_norm = house.norm();
            if (house_norm < modified_tol_) {
                house.setZero();
            } else {
                house /= house_norm;
            }
            MatrixXd local = selected - 2.0 * (selected * house) * house.transpose();
            for (int column = 0; column < local.cols(); ++column) {
                local.col(column) += (1.0 - alpha) * regularized;
            }
            add_local_block(reconstruction, index, local * local.transpose());
            const VectorXd margin = local.rowwise().sum();
            for (int column = 0; column < n_neighbors_; ++column) {
                reconstruction(row, index[static_cast<size_t>(column)]) -= margin(column);
                reconstruction(index[static_cast<size_t>(column)], row) -= margin(column);
            }
            reconstruction(row, row) += static_cast<double>(almost_null);
        }
    } else {
        for (int row = 0; row < samples; ++row) {
            const auto& index = neighbors[static_cast<size_t>(row)];
            MatrixXd neighborhood(n_neighbors_, features);
            for (int column = 0; column < n_neighbors_; ++column) {
                neighborhood.row(column) = X.row(index[static_cast<size_t>(column)]);
            }
            neighborhood.rowwise() -= column_mean(neighborhood).transpose();
            const MatrixXd basis = local_basis(neighborhood, n_components_, true);
            MatrixXd tangent(n_neighbors_, n_components_ + 1);
            tangent.col(0).setConstant(1.0 / std::sqrt(static_cast<double>(n_neighbors_)));
            tangent.rightCols(n_components_) = basis.leftCols(n_components_);
            const MatrixXd gram = tangent * tangent.transpose();
            for (int left = 0; left < n_neighbors_; ++left) {
                for (int right = 0; right < n_neighbors_; ++right) {
                    reconstruction(index[static_cast<size_t>(left)], index[static_cast<size_t>(right)]) -= gram(left, right);
                }
                reconstruction(index[static_cast<size_t>(left)], index[static_cast<size_t>(left)]) += 1.0;
            }
        }
    }
    embedding_ = null_space(reconstruction, n_components_, 1, eigen_solver_, tol_, max_iter_, random_state_);
    fitted_ = true;
    return *this;
}

MatrixXd LocallyLinearEmbedding::transform(const MatrixXd&) const {
    if (!fitted_) {
        throw std::runtime_error("LocallyLinearEmbedding must be fitted before transform");
    }
    return embedding_;
}

MatrixXd LocallyLinearEmbedding::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("LocallyLinearEmbedding does not support inverse_transform");
}

MatrixXd LocallyLinearEmbedding::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return embedding_;
}

Params LocallyLinearEmbedding::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"n_neighbors", std::to_string(n_neighbors_)},
            {"method", method_},
            {"reg", std::to_string(reg_)},
            {"eigen_solver", eigen_solver_},
            {"tol", std::to_string(tol_)},
            {"max_iter", std::to_string(max_iter_)},
            {"hessian_tol", std::to_string(hessian_tol_)},
            {"modified_tol", std::to_string(modified_tol_)},
            {"neighbors_algorithm", neighbors_algorithm_},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& LocallyLinearEmbedding::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    n_neighbors_ = utils::get_param_int(params, "n_neighbors", n_neighbors_);
    method_ = utils::get_param_string(params, "method", method_);
    reg_ = utils::get_param_double(params, "reg", reg_);
    eigen_solver_ = utils::get_param_string(params, "eigen_solver", eigen_solver_);
    tol_ = utils::get_param_double(params, "tol", tol_);
    max_iter_ = utils::get_param_int(params, "max_iter", max_iter_);
    hessian_tol_ = utils::get_param_double(params, "hessian_tol", hessian_tol_);
    modified_tol_ = utils::get_param_double(params, "modified_tol", modified_tol_);
    neighbors_algorithm_ = utils::get_param_string(params, "neighbors_algorithm", neighbors_algorithm_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

SpectralEmbedding::SpectralEmbedding(int n_components, int n_neighbors, const std::string& affinity, double gamma,
                                     int random_state, const std::string& eigen_solver, double eigen_tol)
    : n_components_(n_components), n_neighbors_(n_neighbors), affinity_(affinity), gamma_(gamma),
      random_state_(random_state), eigen_solver_(eigen_solver), eigen_tol_(eigen_tol) {}

Estimator& SpectralEmbedding::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }
    MatrixXd affinity;
    if (affinity_ == "nearest_neighbors") {
        const auto neighbors = neighbor_indices(X, n_neighbors_, -1.0, "euclidean", 2.0);
        affinity = MatrixXd::Zero(X.rows(), X.rows());
        for (int row = 0; row < X.rows(); ++row) {
            for (int neighbor : neighbors[static_cast<size_t>(row)]) {
                affinity(row, neighbor) = 1.0;
                affinity(neighbor, row) = 1.0;
            }
        }
    } else if (affinity_ == "rbf") {
        const double gamma = gamma_ < 0.0 ? 1.0 / static_cast<double>(std::max(static_cast<int>(X.cols()), 1)) : gamma_;
        affinity = MatrixXd::Zero(X.rows(), X.rows());
        for (int left = 0; left < X.rows(); ++left) {
            affinity(left, left) = 1.0;
            for (int right = left + 1; right < X.rows(); ++right) {
                const double value = std::exp(-gamma * (X.row(left) - X.row(right)).squaredNorm());
                affinity(left, right) = value;
                affinity(right, left) = value;
            }
        }
    } else if (affinity_ == "precomputed") {
        if (X.rows() != X.cols()) {
            throw std::invalid_argument("precomputed affinity must be square");
        }
        affinity = 0.5 * (X + X.transpose());
    } else {
        throw std::invalid_argument("affinity must be nearest_neighbors, rbf, or precomputed");
    }
    VectorXd diagonal;
    MatrixXd laplacian = normalized_laplacian(affinity, diagonal);
    const int request = n_components_ + 1;
    std::string solver = eigen_solver_.empty() ? "arpack" : eigen_solver_;
    const int samples = static_cast<int>(laplacian.rows());
    int nonzeros = 0;
    for (int row = 0; row < samples; ++row) {
        for (int column = 0; column < samples; ++column) {
            if (affinity(row, column) != 0.0) {
                ++nonzeros;
            }
        }
    }
    const bool dense_graph = samples < 5 * request || static_cast<double>(nonzeros) > 0.5 * static_cast<double>(samples * samples);
    if (solver == "amg" && dense_graph) {
        solver = "arpack";
    }
    uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
    lapack_detail::NumpyStream stream(seed);
    lapack_detail::EigenPairs pairs;
    if (solver == "arpack") {
        const double tolerance = eigen_tol_ < 0.0 ? 0.0 : eigen_tol_;
        pairs = lapack_detail::shift_invert_smallest_eigen(laplacian, std::min(request, samples), tolerance, -1, stream);
    } else if (solver == "lobpcg") {
        const double tolerance = eigen_tol_ < 0.0 ? 0.0 : eigen_tol_;
        pairs = lapack_detail::lobpcg_smallest_eigen(laplacian, std::min(request, samples), tolerance, 2000, stream, &diagonal,
                                                     false);
    } else if (solver == "amg") {
        const double tolerance = eigen_tol_ < 0.0 ? 0.0 : eigen_tol_;
        pairs = lapack_detail::lobpcg_smallest_eigen(laplacian, std::min(request, samples), tolerance, 2000, stream, &diagonal,
                                                     true);
    } else {
        throw std::invalid_argument("eigen_solver must be arpack, lobpcg, or amg");
    }
    MatrixXd ordered(pairs.vectors.cols(), samples);
    for (int component = 0; component < pairs.vectors.cols(); ++component) {
        for (int row = 0; row < samples; ++row) {
            ordered(component, row) = pairs.vectors(row, component) / diagonal(row);
        }
    }
    flip_embedding_rows(ordered);
    const int available = std::max(0, static_cast<int>(ordered.rows()) - 1);
    const int kept = std::min(n_components_, available);
    embedding_ = MatrixXd::Zero(samples, kept);
    for (int component = 0; component < kept; ++component) {
        embedding_.col(component) = ordered.row(component + 1).transpose();
    }
    fitted_ = true;
    return *this;
}

MatrixXd SpectralEmbedding::transform(const MatrixXd&) const {
    if (!fitted_) {
        throw std::runtime_error("SpectralEmbedding must be fitted before transform");
    }
    return embedding_;
}

MatrixXd SpectralEmbedding::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("SpectralEmbedding does not support inverse_transform");
}

MatrixXd SpectralEmbedding::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return embedding_;
}

Params SpectralEmbedding::get_params() const {
    return {{"n_components", std::to_string(n_components_)},
            {"n_neighbors", std::to_string(n_neighbors_)},
            {"affinity", affinity_},
            {"gamma", std::to_string(gamma_)},
            {"random_state", std::to_string(random_state_)},
            {"eigen_solver", eigen_solver_},
            {"eigen_tol", std::to_string(eigen_tol_)}};
}

Estimator& SpectralEmbedding::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    n_neighbors_ = utils::get_param_int(params, "n_neighbors", n_neighbors_);
    affinity_ = utils::get_param_string(params, "affinity", affinity_);
    gamma_ = utils::get_param_double(params, "gamma", gamma_);
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    eigen_solver_ = utils::get_param_string(params, "eigen_solver", eigen_solver_);
    eigen_tol_ = utils::get_param_double(params, "eigen_tol", eigen_tol_);
    return *this;
}

Estimator& ClassicalMDS::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (n_components_ <= 0) {
        throw std::invalid_argument("n_components must be positive");
    }
    if (!metric_params_.empty() && metric_ != "minkowski") {
        throw std::invalid_argument("metric_params are only used by the minkowski metric");
    }
    const double power = minkowski_p(metric_params_, 2.0);
    const MatrixXd distances = pairwise_distances(X, metric_, power);
    if (metric_ == "precomputed" && (distances - distances.transpose()).cwiseAbs().maxCoeff() > 1e-8) {
        throw std::invalid_argument("A precomputed metric must be symmetric");
    }
    const int samples = static_cast<int>(distances.rows());
    const int comps = std::min(n_components_, samples);
    MatrixXd gram = distances.array().square().matrix();
    const VectorXd means = column_mean(gram);
    for (int row = 0; row < samples; ++row) {
        double row_sum = 0.0;
        for (int column = 0; column < samples; ++column) {
            row_sum += gram(row, column);
        }
        const double row_mean = row_sum / static_cast<double>(samples);
        for (int column = 0; column < samples; ++column) {
            gram(row, column) -= means(column) + row_mean;
        }
    }
    gram.array() += means.mean();
    gram *= -0.5;
    const auto pairs = lapack_detail::dense_extremal_eigen(gram, comps, true);
    eigenvalues_ = pairs.values;
    embedding_ = MatrixXd::Zero(samples, comps);
    for (int column = 0; column < comps; ++column) {
        const double scale = pairs.values(column) > 0.0 ? std::sqrt(pairs.values(column)) : 0.0;
        embedding_.col(column) = pairs.vectors.col(column) * scale;
        int pivot = 0;
        embedding_.col(column).cwiseAbs().maxCoeff(&pivot);
        if (embedding_(pivot, column) < 0.0) {
            embedding_.col(column) *= -1.0;
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd ClassicalMDS::transform(const MatrixXd&) const {
    if (!fitted_) {
        throw std::runtime_error("ClassicalMDS must be fitted before transform");
    }
    return embedding_;
}

MatrixXd ClassicalMDS::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("ClassicalMDS does not support inverse_transform");
}

MatrixXd ClassicalMDS::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return embedding_;
}

Params ClassicalMDS::get_params() const {
    return {{"n_components", std::to_string(n_components_)}};
}

Estimator& ClassicalMDS::set_params(const Params& params) {
    n_components_ = utils::get_param_int(params, "n_components", n_components_);
    return *this;
}

} // namespace manifold
} // namespace ingenuityml
