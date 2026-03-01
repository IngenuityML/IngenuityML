#include "ingenuityml/hdbscan.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace ingenuityml {
namespace cluster {

namespace {

struct Edge {
    int current;
    int next;
    double distance;
};

struct HierarchyNode {
    int left;
    int right;
    double value;
    int cluster_size;
};

struct CondensedNode {
    int parent;
    int child;
    double value;
    int cluster_size;
};

struct LinkUnion {
    std::vector<int> parent;
    std::vector<int> size;
    int next_label;

    explicit LinkUnion(int samples)
        : parent(static_cast<size_t>(2 * samples - 1), -1), size(static_cast<size_t>(2 * samples - 1), 0),
          next_label(samples) {
        std::fill(size.begin(), size.begin() + samples, 1);
    }

    int find(int node) {
        int root = node;
        while (parent[static_cast<size_t>(root)] != -1) {
            root = parent[static_cast<size_t>(root)];
        }
        while (node != root) {
            int next = parent[static_cast<size_t>(node)];
            parent[static_cast<size_t>(node)] = root;
            if (next == -1) {
                break;
            }
            node = next;
        }
        return root;
    }

    void unite(int left, int right) {
        parent[static_cast<size_t>(left)] = next_label;
        parent[static_cast<size_t>(right)] = next_label;
        size[static_cast<size_t>(next_label)] = size[static_cast<size_t>(left)] + size[static_cast<size_t>(right)];
        ++next_label;
    }
};

struct TreeUnion {
    std::vector<int> parent;
    std::vector<int> rank;

    explicit TreeUnion(int count) : parent(static_cast<size_t>(count)), rank(static_cast<size_t>(count), 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int find(int node) {
        if (parent[static_cast<size_t>(node)] != node) {
            parent[static_cast<size_t>(node)] = find(parent[static_cast<size_t>(node)]);
        }
        return parent[static_cast<size_t>(node)];
    }

    void unite(int left, int right) {
        int left_root = find(left);
        int right_root = find(right);
        if (rank[static_cast<size_t>(left_root)] < rank[static_cast<size_t>(right_root)]) {
            parent[static_cast<size_t>(left_root)] = right_root;
        } else if (rank[static_cast<size_t>(left_root)] > rank[static_cast<size_t>(right_root)]) {
            parent[static_cast<size_t>(right_root)] = left_root;
        } else {
            parent[static_cast<size_t>(right_root)] = left_root;
            ++rank[static_cast<size_t>(left_root)];
        }
    }
};

double euclidean(const MatrixXd& X, int left, int right) {
    return (X.row(left) - X.row(right)).norm();
}

double pairwise(const MatrixXd& X, int left, int right, const std::string& metric, double power, const VectorXd& weights) {
    if (metric == "precomputed") {
        return X(left, right);
    }
    if (metric == "manhattan" || metric == "l1" || metric == "cityblock") {
        return (X.row(left) - X.row(right)).lpNorm<1>();
    }
    if (metric == "chebyshev") {
        return (X.row(left) - X.row(right)).lpNorm<Eigen::Infinity>();
    }
    if (metric == "cosine") {
        double dot = 0.0;
        double left_norm = 0.0;
        double right_norm = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            dot += X(left, feature) * X(right, feature);
            left_norm += X(left, feature) * X(left, feature);
            right_norm += X(right, feature) * X(right, feature);
        }
        const double denom = std::sqrt(left_norm) * std::sqrt(right_norm);
        return denom == 0.0 ? 0.0 : 1.0 - dot / denom;
    }
    if (metric == "seuclidean") {
        double sum = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            const double delta = X(left, feature) - X(right, feature);
            const double scale = feature < weights.size() && weights(feature) > 0.0 ? weights(feature) : 1.0;
            sum += delta * delta / scale;
        }
        return std::sqrt(sum);
    }
    if (metric == "minkowski" || metric == "euclidean" || metric == "l2" || metric == "sqeuclidean") {
        if ((metric == "euclidean" || metric == "l2") && weights.size() == 0) {
            return euclidean(X, left, right);
        }
        double sum = 0.0;
        for (int feature = 0; feature < X.cols(); ++feature) {
            double delta = std::fabs(X(left, feature) - X(right, feature));
            if (weights.size() != 0) {
                const double scale = feature < weights.size() && weights(feature) != 0.0 ? std::fabs(weights(feature)) : 1.0;
                delta /= scale;
            }
            sum += std::pow(delta, power);
        }
        const double distance = std::pow(sum, 1.0 / power);
        return metric == "sqeuclidean" ? distance * distance : distance;
    }
    throw std::invalid_argument("metric is not supported for HDBSCAN");
}

std::vector<int> cluster_leaves(const std::vector<CondensedNode>& tree, int node) {
    std::vector<int> children;
    for (const CondensedNode& edge : tree) {
        if (edge.parent == node) {
            children.push_back(edge.child);
        }
    }
    if (children.empty()) {
        return {node};
    }
    std::vector<int> leaves;
    for (int child : children) {
        const std::vector<int> nested = cluster_leaves(tree, child);
        leaves.insert(leaves.end(), nested.begin(), nested.end());
    }
    return leaves;
}

std::vector<int> breadth_first(const std::vector<HierarchyNode>& hierarchy, int root) {
    const int samples = static_cast<int>(hierarchy.size()) + 1;
    std::vector<int> queue{root};
    std::vector<int> order;
    while (!queue.empty()) {
        order.insert(order.end(), queue.begin(), queue.end());
        std::vector<int> internal;
        for (int node : queue) {
            if (node >= samples) {
                internal.push_back(node - samples);
            }
        }
        queue.clear();
        for (int node : internal) {
            queue.push_back(hierarchy[static_cast<size_t>(node)].left);
            queue.push_back(hierarchy[static_cast<size_t>(node)].right);
        }
    }
    return order;
}

std::vector<Edge> minimum_spanning_tree(const std::vector<std::vector<double>>& reachability) {
    const int samples = static_cast<int>(reachability.size());
    std::vector<int> labels(static_cast<size_t>(samples));
    std::iota(labels.begin(), labels.end(), 0);
    std::vector<double> nearest(static_cast<size_t>(samples), std::numeric_limits<double>::infinity());
    std::vector<Edge> tree;
    tree.reserve(static_cast<size_t>(samples - 1));
    int current = 0;
    for (int edge = 0; edge < samples - 1; ++edge) {
        std::vector<int> remaining;
        std::vector<double> updated;
        remaining.reserve(labels.size());
        for (size_t index = 0; index < labels.size(); ++index) {
            int label = labels[index];
            if (label == current) {
                continue;
            }
            remaining.push_back(label);
            updated.push_back(std::min(nearest[index], reachability[static_cast<size_t>(current)][static_cast<size_t>(label)]));
        }
        size_t best = static_cast<size_t>(std::min_element(updated.begin(), updated.end()) - updated.begin());
        tree.push_back({current, remaining[best], updated[best]});
        labels.swap(remaining);
        nearest.swap(updated);
        current = tree.back().next;
    }
    return tree;
}

} // namespace

HDBSCAN::HDBSCAN(int min_cluster_size, int min_samples, double alpha, double cluster_selection_epsilon,
                 int max_cluster_size, const std::string& metric, double metric_p, const VectorXd& metric_weights,
                 const std::string& algorithm, int leaf_size, const std::string& cluster_selection_method,
                 bool allow_single_cluster, const std::string& store_centers)
    : min_cluster_size_(min_cluster_size), min_samples_(min_samples), alpha_(alpha),
      cluster_selection_epsilon_(cluster_selection_epsilon), max_cluster_size_(max_cluster_size), metric_(metric),
      metric_p_(metric_p), metric_weights_(metric_weights), algorithm_(algorithm), leaf_size_(leaf_size),
      cluster_selection_method_(cluster_selection_method), allow_single_cluster_(allow_single_cluster),
      store_centers_(store_centers) {
    if (min_cluster_size_ < 2) {
        throw std::invalid_argument("min_cluster_size must be at least 2");
    }
    if (alpha_ <= 0.0) {
        throw std::invalid_argument("alpha must be positive");
    }
    if (cluster_selection_epsilon_ < 0.0) {
        throw std::invalid_argument("cluster_selection_epsilon must be non-negative");
    }
    if (metric_p_ <= 0.0) {
        throw std::invalid_argument("metric_params p must be positive");
    }
    if (leaf_size_ < 1) {
        throw std::invalid_argument("leaf_size must be at least 1");
    }
}

Estimator& HDBSCAN::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    const int samples = static_cast<int>(X.rows());
    if (samples < 2) {
        throw std::invalid_argument("HDBSCAN requires at least 2 samples");
    }
    const int min_samples = min_samples_ < 0 ? min_cluster_size_ : min_samples_;
    if (min_samples > samples) {
        throw std::invalid_argument("min_samples cannot exceed the number of samples");
    }
    if (algorithm_ != "auto" && algorithm_ != "brute" && algorithm_ != "kd_tree" && algorithm_ != "ball_tree") {
        throw std::invalid_argument("algorithm must be auto, brute, kd_tree, or ball_tree");
    }
    if (cluster_selection_method_ != "eom" && cluster_selection_method_ != "leaf") {
        throw std::invalid_argument("cluster_selection_method must be eom or leaf");
    }
    if (!store_centers_.empty() && store_centers_ != "centroid" && store_centers_ != "medoid" && store_centers_ != "both") {
        throw std::invalid_argument("store_centers must be centroid, medoid, or both");
    }
    if (!store_centers_.empty() && metric_ == "precomputed") {
        throw std::invalid_argument("store_centers requires raw features");
    }
    if (algorithm_ == "kd_tree" && (metric_ == "cosine" || metric_ == "precomputed" || metric_ == "seuclidean")) {
        throw std::invalid_argument("metric is not valid for kd_tree");
    }
    if (algorithm_ == "ball_tree" && metric_ == "precomputed") {
        throw std::invalid_argument("metric is not valid for ball_tree");
    }
    if (metric_ == "precomputed" && X.rows() != X.cols()) {
        throw std::invalid_argument("precomputed metric requires a square distance matrix");
    }
    const bool legacy_metric = (metric_ == "euclidean" || metric_ == "l2") && metric_weights_.size() == 0;
    const int neighbor = min_samples - 1;
    std::vector<std::vector<double>> distance(static_cast<size_t>(samples), std::vector<double>(static_cast<size_t>(samples)));
    std::vector<double> core(static_cast<size_t>(samples));
    for (int row = 0; row < samples; ++row) {
        for (int col = 0; col < samples; ++col) {
            if (legacy_metric) {
                distance[static_cast<size_t>(row)][static_cast<size_t>(col)] = euclidean(X, row, col) / alpha_;
            } else {
                distance[static_cast<size_t>(row)][static_cast<size_t>(col)] =
                    pairwise(X, row, col, metric_, metric_p_, metric_weights_) / alpha_;
            }
        }
        std::vector<double> row_distances = distance[static_cast<size_t>(row)];
        std::nth_element(row_distances.begin(), row_distances.begin() + neighbor, row_distances.end());
        core[static_cast<size_t>(row)] = row_distances[static_cast<size_t>(neighbor)];
    }
    std::vector<std::vector<double>> reachability = distance;
    for (int row = 0; row < samples; ++row) {
        for (int col = 0; col < samples; ++col) {
            reachability[static_cast<size_t>(row)][static_cast<size_t>(col)] =
                std::max(core[static_cast<size_t>(row)],
                         std::max(core[static_cast<size_t>(col)], distance[static_cast<size_t>(row)][static_cast<size_t>(col)]));
        }
    }

    std::vector<Edge> tree = minimum_spanning_tree(reachability);
    std::vector<int> order(tree.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
        return tree[static_cast<size_t>(left)].distance < tree[static_cast<size_t>(right)].distance;
    });

    LinkUnion clusters(samples);
    std::vector<HierarchyNode> hierarchy(static_cast<size_t>(samples - 1));
    for (int index = 0; index < samples - 1; ++index) {
        const Edge& edge = tree[static_cast<size_t>(order[static_cast<size_t>(index)])];
        int left = clusters.find(edge.current);
        int right = clusters.find(edge.next);
        hierarchy[static_cast<size_t>(index)] = {left, right, edge.distance,
                                                 clusters.size[static_cast<size_t>(left)] + clusters.size[static_cast<size_t>(right)]};
        clusters.unite(left, right);
    }

    const int root = 2 * (samples - 1);
    std::vector<int> relabel(static_cast<size_t>(root + 1), -1);
    relabel[static_cast<size_t>(root)] = samples;
    std::vector<char> ignore(static_cast<size_t>(root + 1), 0);
    std::vector<CondensedNode> condensed;
    int next_label = samples + 1;
    for (int node : breadth_first(hierarchy, root)) {
        if (ignore[static_cast<size_t>(node)] || node < samples) {
            continue;
        }
        const HierarchyNode& children = hierarchy[static_cast<size_t>(node - samples)];
        auto count_of = [&](int child) {
            return child >= samples ? hierarchy[static_cast<size_t>(child - samples)].cluster_size : 1;
        };
        const int left_count = count_of(children.left);
        const int right_count = count_of(children.right);
        const double lambda = children.value > 0.0 ? 1.0 / children.value : std::numeric_limits<double>::infinity();
        auto drop_points = [&](int child) {
            for (int sub_node : breadth_first(hierarchy, child)) {
                if (sub_node < samples) {
                    condensed.push_back({relabel[static_cast<size_t>(node)], sub_node, lambda, 1});
                }
                ignore[static_cast<size_t>(sub_node)] = 1;
            }
        };
        if (left_count >= min_cluster_size_ && right_count >= min_cluster_size_) {
            relabel[static_cast<size_t>(children.left)] = next_label++;
            condensed.push_back({relabel[static_cast<size_t>(node)], relabel[static_cast<size_t>(children.left)], lambda, left_count});
            relabel[static_cast<size_t>(children.right)] = next_label++;
            condensed.push_back({relabel[static_cast<size_t>(node)], relabel[static_cast<size_t>(children.right)], lambda, right_count});
        } else if (left_count < min_cluster_size_ && right_count < min_cluster_size_) {
            drop_points(children.left);
            drop_points(children.right);
        } else if (left_count < min_cluster_size_) {
            relabel[static_cast<size_t>(children.right)] = relabel[static_cast<size_t>(node)];
            drop_points(children.left);
        } else {
            relabel[static_cast<size_t>(children.left)] = relabel[static_cast<size_t>(node)];
            drop_points(children.right);
        }
    }

    const int smallest = std::min_element(condensed.begin(), condensed.end(), [](const CondensedNode& left, const CondensedNode& right) {
                             return left.parent < right.parent;
                         })->parent;
    const int largest_parent = std::max_element(condensed.begin(), condensed.end(), [](const CondensedNode& left, const CondensedNode& right) {
                                   return left.parent < right.parent;
                               })->parent;
    int largest_child = smallest;
    for (const CondensedNode& node : condensed) {
        largest_child = std::max(largest_child, node.child);
    }
    std::vector<double> births(static_cast<size_t>(largest_child + 1), std::numeric_limits<double>::quiet_NaN());
    for (const CondensedNode& node : condensed) {
        births[static_cast<size_t>(node.child)] = node.value;
    }
    births[static_cast<size_t>(smallest)] = 0.0;
    const int cluster_count = largest_parent - smallest + 1;
    std::vector<double> stability(static_cast<size_t>(cluster_count), 0.0);
    for (const CondensedNode& node : condensed) {
        stability[static_cast<size_t>(node.parent - smallest)] +=
            (node.value - births[static_cast<size_t>(node.parent)]) * static_cast<double>(node.cluster_size);
    }

    std::vector<CondensedNode> cluster_tree;
    for (const CondensedNode& node : condensed) {
        if (node.cluster_size > 1) {
            cluster_tree.push_back(node);
        }
    }
    std::map<int, int> cluster_sizes;
    for (const CondensedNode& node : cluster_tree) {
        cluster_sizes[node.child] = node.cluster_size;
    }
    if (allow_single_cluster_) {
        int root_size = 0;
        for (const CondensedNode& node : cluster_tree) {
            if (node.parent == smallest) {
                root_size += node.cluster_size;
            }
        }
        cluster_sizes[smallest] = root_size;
    }
    std::map<int, bool> selected;
    std::vector<int> selection_order;
    const int lowest = allow_single_cluster_ ? smallest - 1 : smallest;
    for (int cluster = largest_parent; cluster > lowest; --cluster) {
        selection_order.push_back(cluster);
        selected[cluster] = true;
    }

    auto descendants = [&](int node) {
        std::vector<int> result;
        std::vector<int> queue{node};
        while (!queue.empty()) {
            result.insert(result.end(), queue.begin(), queue.end());
            std::set<int> parents(queue.begin(), queue.end());
            queue.clear();
            for (const CondensedNode& edge : cluster_tree) {
                if (parents.count(edge.parent) != 0) {
                    queue.push_back(edge.child);
                }
            }
        }
        return result;
    };

    auto edge_value = [&](int child) {
        for (const CondensedNode& edge : cluster_tree) {
            if (edge.child == child) {
                return edge.value;
            }
        }
        return 0.0;
    };
    auto parent_of = [&](int child) {
        for (const CondensedNode& edge : cluster_tree) {
            if (edge.child == child) {
                return edge.parent;
            }
        }
        return child;
    };
    auto climb = [&](int leaf) {
        int current = leaf;
        while (true) {
            const int parent = parent_of(current);
            if (parent == smallest || parent == current) {
                return allow_single_cluster_ ? parent : current;
            }
            const double value = edge_value(parent);
            const double parent_epsilon =
                value == 0.0 ? std::numeric_limits<double>::infinity() : 1.0 / value;
            if (parent_epsilon > cluster_selection_epsilon_) {
                return parent;
            }
            current = parent;
        }
    };
    auto apply_epsilon = [&](const std::vector<int>& seeds) {
        std::set<int> processed;
        std::vector<int> picked;
        for (int leaf : seeds) {
            const double value = edge_value(leaf);
            const double epsilon = value == 0.0 ? std::numeric_limits<double>::infinity() : 1.0 / value;
            if (epsilon < cluster_selection_epsilon_) {
                if (processed.count(leaf) == 0) {
                    const int chosen_node = climb(leaf);
                    picked.push_back(chosen_node);
                    for (int sub_node : descendants(chosen_node)) {
                        if (sub_node != chosen_node) {
                            processed.insert(sub_node);
                        }
                    }
                }
            } else {
                picked.push_back(leaf);
            }
        }
        for (auto& item : selected) {
            item.second = false;
        }
        for (int node : picked) {
            selected[node] = true;
        }
    };

    if (cluster_selection_method_ == "eom") {
        for (int node : selection_order) {
            double subtree = 0.0;
            for (const CondensedNode& edge : cluster_tree) {
                if (edge.parent == node) {
                    subtree += stability[static_cast<size_t>(edge.child - smallest)];
                }
            }
            const bool too_big = max_cluster_size_ >= 0 && cluster_sizes.count(node) != 0 &&
                                 cluster_sizes[node] > max_cluster_size_;
            if (subtree > stability[static_cast<size_t>(node - smallest)] || too_big) {
                selected[node] = false;
                stability[static_cast<size_t>(node - smallest)] = subtree;
            } else {
                for (int sub_node : descendants(node)) {
                    if (sub_node != node) {
                        selected[sub_node] = false;
                    }
                }
            }
        }
        if (cluster_selection_epsilon_ != 0.0 && !cluster_tree.empty()) {
            std::vector<int> seeds;
            for (const auto& item : selected) {
                if (item.second) {
                    seeds.push_back(item.first);
                }
            }
            const bool only_root = seeds.size() == 1 && seeds[0] == smallest;
            if (!(only_root && !allow_single_cluster_)) {
                if (!(only_root && allow_single_cluster_)) {
                    std::sort(seeds.begin(), seeds.end(), std::greater<int>());
                    apply_epsilon(seeds);
                }
            }
        }
    } else {
        std::vector<int> leaves = cluster_tree.empty() ? std::vector<int>{} : cluster_leaves(cluster_tree, smallest);
        if (leaves.empty()) {
            for (auto& item : selected) {
                item.second = false;
            }
            selected[smallest] = true;
        } else if (cluster_selection_epsilon_ != 0.0) {
            apply_epsilon(leaves);
        } else {
            for (auto& item : selected) {
                item.second = false;
            }
            for (int leaf : leaves) {
                selected[leaf] = true;
            }
        }
    }

    std::vector<int> chosen;
    for (const auto& item : selected) {
        if (item.second) {
            chosen.push_back(item.first);
        }
    }
    std::sort(chosen.begin(), chosen.end());
    std::map<int, int> cluster_label;
    std::map<int, int> label_cluster;
    for (size_t index = 0; index < chosen.size(); ++index) {
        cluster_label[chosen[index]] = static_cast<int>(index);
        label_cluster[static_cast<int>(index)] = chosen[index];
    }
    std::set<int> chosen_set(chosen.begin(), chosen.end());
    TreeUnion membership(largest_parent + 1);
    for (const CondensedNode& edge : condensed) {
        if (chosen_set.count(edge.child) == 0) {
            membership.unite(edge.parent, edge.child);
        }
    }
    labels_ = VectorXi::Constant(samples, -1);
    const int root_cluster = smallest;
    for (int point = 0; point < samples; ++point) {
        int cluster = membership.find(point);
        if (cluster != root_cluster) {
            labels_(point) = cluster_label[cluster];
        }
    }
    if (allow_single_cluster_ && chosen.size() == 1 && chosen[0] == root_cluster) {
        double sibling_max = 0.0;
        for (const CondensedNode& edge : condensed) {
            if (edge.parent == root_cluster) {
                sibling_max = std::max(sibling_max, edge.value);
            }
        }
        const double threshold =
            cluster_selection_epsilon_ != 0.0 ? 1.0 / cluster_selection_epsilon_ : sibling_max;
        for (const CondensedNode& edge : condensed) {
            if (edge.child < samples && edge.value >= threshold) {
                labels_(edge.child) = cluster_label[root_cluster];
            }
        }
    }

    std::vector<double> deaths(static_cast<size_t>(largest_parent + 1), 0.0);
    if (!condensed.empty()) {
        int current_parent = condensed.front().parent;
        double max_lambda = condensed.front().value;
        for (size_t index = 1; index < condensed.size(); ++index) {
            if (condensed[index].parent == current_parent) {
                max_lambda = std::max(max_lambda, condensed[index].value);
            } else {
                deaths[static_cast<size_t>(current_parent)] = max_lambda;
                current_parent = condensed[index].parent;
                max_lambda = condensed[index].value;
            }
        }
        deaths[static_cast<size_t>(current_parent)] = max_lambda;
    }
    probabilities_ = VectorXd::Zero(samples);
    for (const CondensedNode& edge : condensed) {
        if (edge.child >= root_cluster || labels_(edge.child) < 0) {
            continue;
        }
        int cluster = label_cluster[labels_(edge.child)];
        double max_lambda = deaths[static_cast<size_t>(cluster)];
        if (max_lambda == 0.0 || !std::isfinite(edge.value)) {
            probabilities_(edge.child) = 1.0;
        } else {
            probabilities_(edge.child) = std::min(edge.value, max_lambda) / max_lambda;
        }
    }
    centroids_.resize(0, X.cols());
    medoids_.resize(0, X.cols());
    if (!store_centers_.empty()) {
        int found = 0;
        for (int row = 0; row < labels_.size(); ++row) {
            found = std::max(found, labels_(row) + 1);
        }
        const bool make_centroids = store_centers_ == "centroid" || store_centers_ == "both";
        const bool make_medoids = store_centers_ == "medoid" || store_centers_ == "both";
        if (make_centroids) {
            centroids_ = MatrixXd::Zero(found, X.cols());
        }
        if (make_medoids) {
            medoids_ = MatrixXd::Zero(found, X.cols());
        }
        for (int cluster = 0; cluster < found; ++cluster) {
            std::vector<int> members;
            for (int row = 0; row < labels_.size(); ++row) {
                if (labels_(row) == cluster) {
                    members.push_back(row);
                }
            }
            if (members.empty()) {
                continue;
            }
            if (make_centroids) {
                VectorXd center = VectorXd::Zero(X.cols());
                double weight_sum = 0.0;
                for (int row : members) {
                    const double weight = probabilities_(row);
                    weight_sum += weight;
                    for (int column = 0; column < X.cols(); ++column) {
                        center(column) += weight * X(row, column);
                    }
                }
                if (weight_sum == 0.0) {
                    for (int column = 0; column < X.cols(); ++column) {
                        double sum = 0.0;
                        for (int row : members) {
                            sum += X(row, column);
                        }
                        center(column) = sum / static_cast<double>(members.size());
                    }
                } else {
                    center /= weight_sum;
                }
                centroids_.row(cluster) = center.transpose();
            }
            if (make_medoids) {
                int best = members.front();
                double best_score = std::numeric_limits<double>::infinity();
                for (int candidate : members) {
                    double score = 0.0;
                    for (int other : members) {
                        const double gap = legacy_metric ? euclidean(X, candidate, other)
                                                         : pairwise(X, candidate, other, metric_, metric_p_, metric_weights_);
                        score += probabilities_(other) * gap;
                    }
                    if (score < best_score) {
                        best_score = score;
                        best = candidate;
                    }
                }
                medoids_.row(cluster) = X.row(best);
            }
        }
    }
    fitted_ = true;
    return *this;
}

Params HDBSCAN::get_params() const {
    return {{"min_cluster_size", std::to_string(min_cluster_size_)},
            {"min_samples", std::to_string(min_samples_)},
            {"alpha", std::to_string(alpha_)},
            {"cluster_selection_epsilon", std::to_string(cluster_selection_epsilon_)},
            {"max_cluster_size", std::to_string(max_cluster_size_)},
            {"metric", metric_},
            {"metric_p", std::to_string(metric_p_)},
            {"algorithm", algorithm_},
            {"leaf_size", std::to_string(leaf_size_)},
            {"cluster_selection_method", cluster_selection_method_},
            {"allow_single_cluster", allow_single_cluster_ ? "true" : "false"},
            {"store_centers", store_centers_}};
}

Estimator& HDBSCAN::set_params(const Params& params) {
    min_cluster_size_ = utils::get_param_int(params, "min_cluster_size", min_cluster_size_);
    min_samples_ = utils::get_param_int(params, "min_samples", min_samples_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    cluster_selection_epsilon_ = utils::get_param_double(params, "cluster_selection_epsilon", cluster_selection_epsilon_);
    max_cluster_size_ = utils::get_param_int(params, "max_cluster_size", max_cluster_size_);
    metric_ = utils::get_param_string(params, "metric", metric_);
    metric_p_ = utils::get_param_double(params, "metric_p", metric_p_);
    algorithm_ = utils::get_param_string(params, "algorithm", algorithm_);
    leaf_size_ = utils::get_param_int(params, "leaf_size", leaf_size_);
    cluster_selection_method_ = utils::get_param_string(params, "cluster_selection_method", cluster_selection_method_);
    if (params.count("allow_single_cluster")) {
        allow_single_cluster_ = params.at("allow_single_cluster") == "true" || params.at("allow_single_cluster") == "1";
    }
    if (params.count("store_centers")) {
        store_centers_ = params.at("store_centers");
    }
    return *this;
}

} // namespace cluster
} // namespace ingenuityml
