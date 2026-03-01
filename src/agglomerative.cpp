#include "ingenuityml/agglomerative.hpp"
#include "ingenuityml/base.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <algorithm>

namespace {

double plain_euclidean(const Eigen::VectorXd& left, const Eigen::VectorXd& right) {
    double sum = 0.0;
    for (int index = 0; index < left.size(); ++index) {
        const double delta = left(index) - right(index);
        const double square = delta * delta;
        sum += square;
    }
    return std::sqrt(sum);
}

std::int64_t condensed_index(std::int64_t count, std::int64_t left, std::int64_t right) {
    if (left > right) {
        std::swap(left, right);
    }
    return count * left - (left * (left + 1) / 2) + (right - left - 1);
}

double ward_distance(double left, double right, double between, int left_size, int right_size, int other_size) {
    const double total = static_cast<double>(left_size + right_size + other_size);
    const double scale = 1.0 / total;
    const double left_term = static_cast<double>(other_size + left_size) * scale * left * left;
    const double right_term = static_cast<double>(other_size + right_size) * scale * right * right;
    const double between_term = static_cast<double>(other_size) * scale * between * between;
    return std::sqrt(left_term + right_term - between_term);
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

ingenuityml::VectorXi ward_labels(const ingenuityml::MatrixXd& points, int n_clusters,
                                   std::vector<double>* merge_distances = nullptr) {
    const int count = static_cast<int>(points.rows());
    if (count == 1) {
        return ingenuityml::VectorXi::Zero(1);
    }
    const std::int64_t pairs = static_cast<std::int64_t>(count) * (count - 1) / 2;
    std::vector<double> distances(static_cast<size_t>(pairs));
    for (int left = 0; left < count; ++left) {
        for (int right = left + 1; right < count; ++right) {
            distances[static_cast<size_t>(condensed_index(count, left, right))] =
                plain_euclidean(points.row(left), points.row(right));
        }
    }
    std::vector<int> sizes(static_cast<size_t>(count), 1);
    std::vector<int> chain(static_cast<size_t>(count));
    int chain_length = 0;
    struct Merge {
        int left;
        int right;
        double distance;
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
        merges.push_back(Merge{left, right, nearest});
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
    if (merge_distances != nullptr) {
        merge_distances->resize(ordered.size());
        for (size_t index = 0; index < ordered.size(); ++index) {
            (*merge_distances)[static_cast<size_t>(index)] = ordered[index].distance;
        }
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
    ingenuityml::VectorXi labels = ingenuityml::VectorXi::Zero(count);
    for (int label = 0; label < static_cast<int>(heap.values.size()); ++label) {
        std::vector<int> pending{-heap.values[static_cast<size_t>(label)]};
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

double point_distance(const ingenuityml::MatrixXd& points, int left, int right, const std::string& metric) {
    if (metric == "precomputed") {
        return points(left, right);
    }
    if (metric == "manhattan" || metric == "l1" || metric == "cityblock") {
        return (points.row(left) - points.row(right)).lpNorm<1>();
    }
    if (metric == "cosine") {
        double dot = 0.0;
        double left_norm = 0.0;
        double right_norm = 0.0;
        for (int feature = 0; feature < points.cols(); ++feature) {
            dot += points(left, feature) * points(right, feature);
            left_norm += points(left, feature) * points(left, feature);
            right_norm += points(right, feature) * points(right, feature);
        }
        const double denom = std::sqrt(left_norm) * std::sqrt(right_norm);
        return denom == 0.0 ? 0.0 : 1.0 - dot / denom;
    }
    if (metric == "euclidean" || metric == "l2") {
        return plain_euclidean(points.row(left), points.row(right));
    }
    throw std::invalid_argument("metric must be euclidean, l1, l2, manhattan, cosine, cityblock, or precomputed");
}

double cluster_gap(const ingenuityml::MatrixXd& points, const std::vector<int>& left, const std::vector<int>& right,
                   const std::string& linkage, const std::string& metric, const Eigen::VectorXd& left_mean,
                   const Eigen::VectorXd& right_mean) {
    if (linkage == "ward") {
        const double scale = static_cast<double>(left.size() * right.size()) / static_cast<double>(left.size() + right.size());
        return std::sqrt(scale) * plain_euclidean(left_mean, right_mean);
    }
    double value = linkage == "complete" ? 0.0 : (linkage == "average" ? 0.0 : std::numeric_limits<double>::infinity());
    int pairs = 0;
    for (int left_index : left) {
        for (int right_index : right) {
            const double distance = point_distance(points, left_index, right_index, metric);
            ++pairs;
            if (linkage == "single") {
                value = std::min(value, distance);
            } else if (linkage == "complete") {
                value = std::max(value, distance);
            } else if (linkage == "average") {
                value += distance;
            } else {
                throw std::invalid_argument("linkage must be ward, complete, average, or single");
            }
        }
    }
    if (linkage == "average") {
        return pairs == 0 ? 0.0 : value / static_cast<double>(pairs);
    }
    return value;
}

ingenuityml::VectorXi cut_children(const std::vector<std::pair<int, int>>& children, int count, int n_clusters) {
    const int root = count + static_cast<int>(children.size()) - 1;
    IntHeap heap;
    heap.values.push_back(-root);
    for (int split = 0; split < n_clusters - 1; ++split) {
        const int node = -heap.values[0];
        const auto& child = children[static_cast<size_t>(node - count)];
        heap.push(-child.first);
        heap.push_pop(-child.second);
    }
    ingenuityml::VectorXi labels = ingenuityml::VectorXi::Zero(count);
    for (int label = 0; label < static_cast<int>(heap.values.size()); ++label) {
        std::vector<int> pending{-heap.values[static_cast<size_t>(label)]};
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

struct Agglomeration {
    ingenuityml::VectorXi labels;
    std::vector<double> distances;
};

Agglomeration agglomerate(const ingenuityml::MatrixXd& points, const std::string& linkage, const std::string& metric,
                          const ingenuityml::MatrixXd& connectivity, int n_clusters, bool full_tree) {
    const int count = static_cast<int>(points.rows());
    const bool constrained = connectivity.rows() != 0;
    if (constrained && (connectivity.rows() != count || connectivity.cols() != count)) {
        throw std::invalid_argument("connectivity must be square with one row per sample");
    }
    std::vector<std::vector<int>> members(static_cast<size_t>(2 * count - 1));
    std::vector<Eigen::VectorXd> means(static_cast<size_t>(2 * count - 1));
    std::vector<std::vector<int>> neighbors(static_cast<size_t>(2 * count - 1));
    std::vector<char> alive(static_cast<size_t>(2 * count - 1), 0);
    for (int index = 0; index < count; ++index) {
        members[static_cast<size_t>(index)] = {index};
        means[static_cast<size_t>(index)] = points.row(index).transpose();
        alive[static_cast<size_t>(index)] = 1;
    }
    if (constrained) {
        for (int left = 0; left < count; ++left) {
            for (int right = left + 1; right < count; ++right) {
                if (connectivity(left, right) != 0.0 || connectivity(right, left) != 0.0) {
                    neighbors[static_cast<size_t>(left)].push_back(right);
                    neighbors[static_cast<size_t>(right)].push_back(left);
                }
            }
        }
    }
    const int target = full_tree ? 1 : std::max(n_clusters, 1);
    std::vector<std::pair<int, int>> children;
    std::vector<double> distances;
    int alive_count = count;
    int next_id = count;
    while (alive_count > target) {
        double best = std::numeric_limits<double>::infinity();
        int left = -1;
        int right = -1;
        for (int first = 0; first < next_id; ++first) {
            if (!alive[static_cast<size_t>(first)]) {
                continue;
            }
            const std::vector<int> candidates = constrained ? neighbors[static_cast<size_t>(first)] : std::vector<int>{};
            auto consider = [&](int second) {
                if (second <= first || !alive[static_cast<size_t>(second)]) {
                    return;
                }
                const double distance = cluster_gap(points, members[static_cast<size_t>(first)], members[static_cast<size_t>(second)],
                                                    linkage, metric, means[static_cast<size_t>(first)],
                                                    means[static_cast<size_t>(second)]);
                if (distance < best) {
                    best = distance;
                    left = first;
                    right = second;
                }
            };
            if (constrained) {
                for (int second : candidates) {
                    consider(second);
                }
            } else {
                for (int second = first + 1; second < next_id; ++second) {
                    consider(second);
                }
            }
        }
        if (left < 0) {
            break;
        }
        children.emplace_back(left, right);
        distances.push_back(best);
        alive[static_cast<size_t>(left)] = 0;
        alive[static_cast<size_t>(right)] = 0;
        alive[static_cast<size_t>(next_id)] = 1;
        members[static_cast<size_t>(next_id)].insert(members[static_cast<size_t>(next_id)].end(),
                                                     members[static_cast<size_t>(left)].begin(),
                                                     members[static_cast<size_t>(left)].end());
        members[static_cast<size_t>(next_id)].insert(members[static_cast<size_t>(next_id)].end(),
                                                     members[static_cast<size_t>(right)].begin(),
                                                     members[static_cast<size_t>(right)].end());
        const double left_weight = static_cast<double>(members[static_cast<size_t>(left)].size());
        const double right_weight = static_cast<double>(members[static_cast<size_t>(right)].size());
        means[static_cast<size_t>(next_id)] =
            (means[static_cast<size_t>(left)] * left_weight + means[static_cast<size_t>(right)] * right_weight) /
            (left_weight + right_weight);
        if (constrained) {
            std::vector<char> seen(static_cast<size_t>(next_id + 1), 0);
            for (int side : {left, right}) {
                for (int neighbor : neighbors[static_cast<size_t>(side)]) {
                    if (neighbor == left || neighbor == right || seen[static_cast<size_t>(neighbor)]) {
                        continue;
                    }
                    seen[static_cast<size_t>(neighbor)] = 1;
                    neighbors[static_cast<size_t>(next_id)].push_back(neighbor);
                    auto& slots = neighbors[static_cast<size_t>(neighbor)];
                    slots.erase(std::remove_if(slots.begin(), slots.end(), [&](int value) { return value == left || value == right; }),
                                slots.end());
                    slots.push_back(next_id);
                }
            }
        }
        ++next_id;
        --alive_count;
    }
    Agglomeration result;
    result.distances = distances;
    if (!full_tree || children.empty() || alive_count != 1) {
        result.labels = ingenuityml::VectorXi::Constant(count, -1);
        int label = 0;
        for (int node = 0; node < next_id; ++node) {
            if (!alive[static_cast<size_t>(node)]) {
                continue;
            }
            for (int member : members[static_cast<size_t>(node)]) {
                result.labels(member) = label;
            }
            ++label;
        }
        return result;
    }
    result.labels = cut_children(children, count, n_clusters);
    return result;
}

}  // namespace

namespace ingenuityml {
namespace cluster {

Estimator& AgglomerativeClustering::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    const std::string metric = metric_.empty() ? affinity_ : metric_;
    const bool threshold = !std::isnan(distance_threshold_);
    if (threshold && n_clusters_ > 0) {
        throw std::invalid_argument("Exactly one of n_clusters and distance_threshold has to be set, and the other needs to be None.");
    }
    if (!threshold && (n_clusters_ <= 0 || n_clusters_ > X.rows())) {
        throw std::invalid_argument("n_clusters must be in (0, n_samples]");
    }
    if (threshold && distance_threshold_ < 0.0) {
        throw std::invalid_argument("distance_threshold must be non-negative");
    }
    if (linkage_ != "ward" && linkage_ != "complete" && linkage_ != "average" && linkage_ != "single") {
        throw std::invalid_argument("linkage must be ward, complete, average, or single");
    }
    if (linkage_ == "ward" && metric != "euclidean" && metric != "l2") {
        throw std::invalid_argument("Ward can only work with euclidean distances");
    }
    if (metric == "precomputed" && X.rows() != X.cols()) {
        throw std::invalid_argument("precomputed metric requires a square distance matrix");
    }
    bool full_tree = true;
    if (connectivity_.rows() != 0) {
        if (compute_full_tree_ == "auto") {
            full_tree = threshold || n_clusters_ < std::max(100.0, 0.02 * static_cast<double>(X.rows()));
        } else if (compute_full_tree_ == "false" || compute_full_tree_ == "False") {
            full_tree = false;
        } else if (compute_full_tree_ != "true" && compute_full_tree_ != "True" && compute_full_tree_ != "auto") {
            throw std::invalid_argument("compute_full_tree must be auto, true, or false");
        }
    }
    if (threshold && !full_tree) {
        throw std::invalid_argument("compute_full_tree must be True if distance_threshold is set");
    }
    const bool legacy_ward = linkage_ == "ward" && (metric == "euclidean" || metric == "l2") && connectivity_.rows() == 0;
    if (legacy_ward && !threshold) {
        if (compute_distances_) {
            std::vector<double> stored;
            labels_ = ward_labels(X, n_clusters_, &stored);
            distances_ = VectorXd::Map(stored.data(), static_cast<Eigen::Index>(stored.size()));
        } else {
            labels_ = ward_labels(X, n_clusters_);
        }
        n_clusters_found_ = n_clusters_;
        fitted_ = true;
        return *this;
    }
    if (legacy_ward) {
        std::vector<double> stored;
        ward_labels(X, 1, &stored);
        int cut = 1;
        for (double distance : stored) {
            if (distance >= distance_threshold_) {
                ++cut;
            }
        }
        cut = std::min(cut, static_cast<int>(X.rows()));
        labels_ = ward_labels(X, cut, &stored);
        distances_ = VectorXd::Map(stored.data(), static_cast<Eigen::Index>(stored.size()));
        n_clusters_found_ = cut;
        fitted_ = true;
        return *this;
    }
    int cut = threshold ? 1 : n_clusters_;
    Agglomeration tree = agglomerate(X, linkage_, metric, connectivity_, std::max(cut, 1), full_tree || threshold);
    if (threshold) {
        cut = 1;
        for (double distance : tree.distances) {
            if (distance >= distance_threshold_) {
                ++cut;
            }
        }
        cut = std::min(std::max(cut, 1), static_cast<int>(X.rows()));
        if (full_tree) {
            tree = agglomerate(X, linkage_, metric, connectivity_, cut, true);
        }
    }
    labels_ = tree.labels;
    n_clusters_found_ = 0;
    for (int row = 0; row < labels_.size(); ++row) {
        n_clusters_found_ = std::max(n_clusters_found_, labels_(row) + 1);
    }
    if (compute_distances_ || threshold) {
        distances_ = VectorXd::Map(tree.distances.data(), static_cast<Eigen::Index>(tree.distances.size()));
    }
    fitted_ = true;
    return *this;
}

VectorXi AgglomerativeClustering::fit_predict(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return labels_;
}

Params AgglomerativeClustering::get_params() const {
    return {{"n_clusters", std::to_string(n_clusters_)},
            {"linkage", linkage_},
            {"affinity", affinity_},
            {"metric", metric_.empty() ? affinity_ : metric_},
            {"compute_full_tree", compute_full_tree_},
            {"compute_distances", compute_distances_ ? "true" : "false"}};
}

Estimator& AgglomerativeClustering::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    linkage_ = utils::get_param_string(params, "linkage", linkage_);
    affinity_ = utils::get_param_string(params, "affinity", affinity_);
    if (params.count("metric")) {
        metric_ = params.at("metric");
    }
    compute_full_tree_ = utils::get_param_string(params, "compute_full_tree", compute_full_tree_);
    if (params.count("compute_distances")) {
        compute_distances_ = params.at("compute_distances") == "true" || params.at("compute_distances") == "1";
    }
    if (params.count("distance_threshold")) {
        const std::string& value = params.at("distance_threshold");
        distance_threshold_ = value == "None" ? std::numeric_limits<double>::quiet_NaN() : std::stod(value);
    }
    return *this;
}

} // namespace cluster
} // namespace ingenuityml


