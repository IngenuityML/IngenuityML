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

ingenuityml::VectorXi ward_labels(const ingenuityml::MatrixXd& points, int n_clusters) {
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

}  // namespace

namespace ingenuityml {
namespace cluster {

Estimator& AgglomerativeClustering::fit(const MatrixXd& X, const VectorXd& y) {
    (void)y;
    validation::check_X(X);
    if (n_clusters_ <= 0 || n_clusters_ > X.rows()) {
        throw std::invalid_argument("n_clusters must be in (0, n_samples]");
    }
    if (affinity_ != "euclidean") {
        throw std::invalid_argument("Only euclidean affinity is supported");
    }
    if (linkage_ != "single" && linkage_ != "ward") {
        throw std::invalid_argument("linkage must be 'ward' or 'single'");
    }
    if (linkage_ == "ward") {
        labels_ = ward_labels(X, n_clusters_);
        fitted_ = true;
        return *this;
    }

    const int n = X.rows();
    labels_ = VectorXi::LinSpaced(n, 0, n - 1); // each point its own cluster

    auto dist = [&](int i, int j) {
        return (X.row(i) - X.row(j)).norm();
    };

    int num_clusters = n;
    // Simple O(n^3) agglomeration for clarity
    while (num_clusters > n_clusters_) {
        double best = std::numeric_limits<double>::infinity();
        int ca = -1, cb = -1;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (labels_(i) == labels_(j)) continue;
                double dmin = std::numeric_limits<double>::infinity();
                // single-linkage: min pairwise distance between clusters
                for (int a = 0; a < n; ++a) if (labels_(a) == labels_(i))
                    for (int b = 0; b < n; ++b) if (labels_(b) == labels_(j))
                        dmin = std::min(dmin, dist(a, b));
                if (dmin < best) { best = dmin; ca = labels_(i); cb = labels_(j); }
            }
        }
        if (ca == -1 || cb == -1) break;
        // merge cluster cb into ca
        for (int k = 0; k < n; ++k) if (labels_(k) == cb) labels_(k) = ca;
        num_clusters--;
    }
    // relabel to 0..C-1 compactly
    std::vector<int> uniq;
    uniq.reserve(n);
    for (int i = 0; i < n; ++i) uniq.push_back(labels_(i));
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (int i = 0; i < n; ++i) labels_(i) = static_cast<int>(std::lower_bound(uniq.begin(), uniq.end(), labels_(i)) - uniq.begin());

    fitted_ = true;
    return *this;
}

Estimator& AgglomerativeClustering::set_params(const Params& params) {
    n_clusters_ = utils::get_param_int(params, "n_clusters", n_clusters_);
    linkage_ = utils::get_param_string(params, "linkage", linkage_);
    affinity_ = utils::get_param_string(params, "affinity", affinity_);
    return *this;
}

} // namespace cluster
} // namespace ingenuityml


