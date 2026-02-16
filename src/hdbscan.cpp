#include "ingenuityml/hdbscan.hpp"
#include <algorithm>
#include <cmath>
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

HDBSCAN::HDBSCAN(int min_cluster_size, int min_samples, double alpha)
    : min_cluster_size_(min_cluster_size), min_samples_(min_samples), alpha_(alpha) {
    if (min_cluster_size_ < 2) {
        throw std::invalid_argument("min_cluster_size must be at least 2");
    }
    if (alpha_ <= 0.0) {
        throw std::invalid_argument("alpha must be positive");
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
    const int neighbor = min_samples - 1;
    std::vector<std::vector<double>> distance(static_cast<size_t>(samples), std::vector<double>(static_cast<size_t>(samples)));
    std::vector<double> core(static_cast<size_t>(samples));
    for (int row = 0; row < samples; ++row) {
        for (int col = 0; col < samples; ++col) {
            distance[static_cast<size_t>(row)][static_cast<size_t>(col)] = euclidean(X, row, col) / alpha_;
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
    std::map<int, bool> selected;
    std::vector<int> selection_order;
    for (int cluster = largest_parent; cluster > smallest; --cluster) {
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

    for (int node : selection_order) {
        double subtree = 0.0;
        for (const CondensedNode& edge : cluster_tree) {
            if (edge.parent == node) {
                subtree += stability[static_cast<size_t>(edge.child - smallest)];
            }
        }
        if (subtree > stability[static_cast<size_t>(node - smallest)]) {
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
    fitted_ = true;
    return *this;
}

Params HDBSCAN::get_params() const {
    return {{"min_cluster_size", std::to_string(min_cluster_size_)},
            {"min_samples", std::to_string(min_samples_)},
            {"alpha", std::to_string(alpha_)}};
}

Estimator& HDBSCAN::set_params(const Params& params) {
    min_cluster_size_ = utils::get_param_int(params, "min_cluster_size", min_cluster_size_);
    min_samples_ = utils::get_param_int(params, "min_samples", min_samples_);
    alpha_ = utils::get_param_double(params, "alpha", alpha_);
    return *this;
}

} // namespace cluster
} // namespace ingenuityml
