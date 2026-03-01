// Replacement bindings for the cluster classes whose sklearn 1.9.1 arguments
// are implemented in the C++ headers. Splice this into the cluster submodule
// in place of the existing class_<...> blocks. Do not include it beside those
// blocks: pybind11 rejects a second registration of the same C++ type.
//
// Sentinel mapping:
//   n_init "auto" or omitted -> -1 for KMeans and MiniBatchKMeans
//   metric None -> "" so the positional affinity stays in effect
//   connectivity None -> empty matrix
//   distance_threshold None -> NaN
//   max_cluster_size None -> -1
//   store_centers None -> ""
//   eigen_solver None -> ""
//   n_components None -> -1
//   eigen_tol "auto" -> -1
//   kernel_params gamma -> kernel_gamma, otherwise NaN
//   n_svd_vecs None -> -1
//   init_size None -> -1

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <string>
#include <vector>

#include "ingenuityml/agglomerative.hpp"
#include "ingenuityml/cluster_extended.hpp"
#include "ingenuityml/hdbscan.hpp"
#include "ingenuityml/kmeans.hpp"

namespace py = pybind11;

namespace {

int resolve_auto_count(const py::object& value) {
    if (value.is_none()) {
        return -1;
    }
    if (py::isinstance<py::str>(value)) {
        if (value.cast<std::string>() != "auto") {
            throw std::invalid_argument("n_init must be 'auto' or a positive integer");
        }
        return -1;
    }
    return value.cast<int>();
}

ingenuityml::VectorXd optional_vector(const py::object& value) {
    if (value.is_none()) {
        return ingenuityml::VectorXd();
    }
    return value.cast<ingenuityml::VectorXd>();
}

ingenuityml::MatrixXd optional_matrix(const py::object& value) {
    if (value.is_none()) {
        return ingenuityml::MatrixXd();
    }
    return value.cast<ingenuityml::MatrixXd>();
}

double optional_threshold(const py::object& value) {
    if (value.is_none()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return value.cast<double>();
}

std::string tree_flag(const py::object& value) {
    if (py::isinstance<py::bool_>(value)) {
        return value.cast<bool>() ? "true" : "false";
    }
    return value.cast<std::string>();
}

void read_metric_params(const py::object& metric_params, double& power, ingenuityml::VectorXd& weights) {
    if (metric_params.is_none()) {
        return;
    }
    const py::dict params = metric_params.cast<py::dict>();
    if (params.contains("p")) {
        power = params["p"].cast<double>();
    }
    py::object raw;
    if (params.contains("V")) {
        raw = params["V"];
    } else if (params.contains("w")) {
        raw = params["w"];
    }
    if (!raw.is_none()) {
        const std::vector<double> values = raw.cast<std::vector<double>>();
        weights = ingenuityml::VectorXd::Map(values.data(), static_cast<Eigen::Index>(values.size()));
    }
}

double kernel_gamma_of(const py::object& kernel_params) {
    if (kernel_params.is_none()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const py::dict params = kernel_params.cast<py::dict>();
    if (!params.contains("gamma")) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return params["gamma"].cast<double>();
}

}  // namespace

void bind_cluster_parity(py::module_& cluster_module) {
    py::class_<ingenuityml::cluster::KMeans, ingenuityml::Estimator, ingenuityml::Transformer>(cluster_module, "KMeans")
        .def(py::init([](int n_clusters, int max_iter, double tol, const std::string& init, int random_state,
                         py::object n_init, const std::string& algorithm, py::object sample_weight) {
                 return ingenuityml::cluster::KMeans(n_clusters, max_iter, tol, init, random_state,
                                                     resolve_auto_count(n_init), algorithm, optional_vector(sample_weight));
             }),
             py::arg("n_clusters") = 8, py::arg("max_iter") = 300, py::arg("tol") = 1e-4, py::arg("init") = "k-means++",
             py::arg("random_state") = -1, py::arg("n_init") = "auto", py::arg("algorithm") = "lloyd",
             py::arg("sample_weight") = py::none())
        .def("fit", &ingenuityml::cluster::KMeans::fit)
        .def("transform", &ingenuityml::cluster::KMeans::transform)
        .def("inverse_transform", &ingenuityml::cluster::KMeans::inverse_transform)
        .def("fit_transform", &ingenuityml::cluster::KMeans::fit_transform)
        .def("predict", &ingenuityml::cluster::KMeans::predict_labels)
        .def("fit_predict", [](ingenuityml::cluster::KMeans& self, const ingenuityml::MatrixXd& X, py::object y) {
                 if (y.is_none()) {
                     self.fit(X, ingenuityml::VectorXd());
                 } else {
                     self.fit(X, y.cast<ingenuityml::VectorXd>());
                 }
                 return self.labels();
             }, py::arg("X"), py::arg("y") = py::none())
        .def("predict_labels", &ingenuityml::cluster::KMeans::predict_labels)
        .def("cluster_centers", &ingenuityml::cluster::KMeans::cluster_centers)
        .def("labels", &ingenuityml::cluster::KMeans::labels)
        .def("inertia", &ingenuityml::cluster::KMeans::inertia)
        .def("n_iter", &ingenuityml::cluster::KMeans::n_iter)
        .def("get_params", &ingenuityml::cluster::KMeans::get_params)
        .def("set_params", &ingenuityml::cluster::KMeans::set_params)
        .def("is_fitted", &ingenuityml::cluster::KMeans::is_fitted);

    py::class_<ingenuityml::cluster::MiniBatchKMeans, ingenuityml::Estimator>(cluster_module, "MiniBatchKMeans")
        .def(py::init([](int n_clusters, int max_iter, double tol, int batch_size, int random_state,
                         int max_no_improvement, double reassignment_ratio, const std::string& init, bool compute_labels,
                         py::object init_size, py::object n_init, py::object sample_weight) {
                 const int resolved_init_size = init_size.is_none() ? -1 : init_size.cast<int>();
                 return ingenuityml::cluster::MiniBatchKMeans(
                     n_clusters, max_iter, tol, batch_size, random_state, max_no_improvement, reassignment_ratio, init,
                     compute_labels, resolved_init_size, resolve_auto_count(n_init), optional_vector(sample_weight));
             }),
             py::arg("n_clusters") = 8, py::arg("max_iter") = 100, py::arg("tol") = 0.0, py::arg("batch_size") = 1024,
             py::arg("random_state") = -1, py::arg("max_no_improvement") = 10, py::arg("reassignment_ratio") = 0.01,
             py::arg("init") = "k-means++", py::arg("compute_labels") = true, py::arg("init_size") = py::none(),
             py::arg("n_init") = "auto", py::arg("sample_weight") = py::none())
        .def("fit", [](ingenuityml::cluster::MiniBatchKMeans& self, const ingenuityml::MatrixXd& X, py::object y) {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 return self.fit(X, target);
             }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [](ingenuityml::cluster::MiniBatchKMeans& self, const ingenuityml::MatrixXd& X, py::object y) {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 return self.partial_fit(X, target);
             }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("fit_predict", &ingenuityml::cluster::MiniBatchKMeans::fit_predict)
        .def("predict", &ingenuityml::cluster::MiniBatchKMeans::predict)
        .def("cluster_centers", &ingenuityml::cluster::MiniBatchKMeans::cluster_centers)
        .def("labels", &ingenuityml::cluster::MiniBatchKMeans::labels)
        .def("get_params", &ingenuityml::cluster::MiniBatchKMeans::get_params)
        .def("set_params", &ingenuityml::cluster::MiniBatchKMeans::set_params)
        .def("is_fitted", &ingenuityml::cluster::MiniBatchKMeans::is_fitted);

    py::class_<ingenuityml::cluster::BisectingKMeans, ingenuityml::Estimator>(cluster_module, "BisectingKMeans")
        .def(py::init([](int n_clusters, int max_iter, double tol, const std::string& init, int random_state, int n_init,
                         const std::string& algorithm, const std::string& bisecting_strategy, py::object sample_weight) {
                 return ingenuityml::cluster::BisectingKMeans(n_clusters, max_iter, tol, init, random_state, n_init,
                                                              algorithm, bisecting_strategy, optional_vector(sample_weight));
             }),
             py::arg("n_clusters") = 8, py::arg("max_iter") = 300, py::arg("tol") = 1e-4, py::arg("init") = "k-means++",
             py::arg("random_state") = -1, py::arg("n_init") = 1, py::arg("algorithm") = "lloyd",
             py::arg("bisecting_strategy") = "biggest_inertia", py::arg("sample_weight") = py::none())
        .def("fit", [](ingenuityml::cluster::BisectingKMeans& self, const ingenuityml::MatrixXd& X, py::object y) {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 return static_cast<ingenuityml::cluster::BisectingKMeans&>(self.fit(X, target));
             }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("fit_predict", &ingenuityml::cluster::BisectingKMeans::fit_predict)
        .def("predict", &ingenuityml::cluster::BisectingKMeans::predict)
        .def("cluster_centers", &ingenuityml::cluster::BisectingKMeans::cluster_centers)
        .def("labels", &ingenuityml::cluster::BisectingKMeans::labels)
        .def("inertia", &ingenuityml::cluster::BisectingKMeans::inertia)
        .def("get_params", &ingenuityml::cluster::BisectingKMeans::get_params)
        .def("set_params", &ingenuityml::cluster::BisectingKMeans::set_params)
        .def("is_fitted", &ingenuityml::cluster::BisectingKMeans::is_fitted);

    py::class_<ingenuityml::cluster::AgglomerativeClustering, ingenuityml::Estimator>(cluster_module, "AgglomerativeClustering")
        .def(py::init([](int n_clusters, const std::string& linkage, const std::string& affinity, py::object metric,
                         py::object connectivity, py::object compute_full_tree, py::object distance_threshold,
                         bool compute_distances) {
                 const std::string resolved_metric = metric.is_none() ? "" : metric.cast<std::string>();
                 return ingenuityml::cluster::AgglomerativeClustering(
                     n_clusters, linkage, affinity, resolved_metric, optional_matrix(connectivity), tree_flag(compute_full_tree),
                     optional_threshold(distance_threshold), compute_distances);
             }),
             py::arg("n_clusters") = 2, py::arg("linkage") = "ward", py::arg("affinity") = "euclidean",
             py::arg("metric") = py::none(), py::arg("connectivity") = py::none(), py::arg("compute_full_tree") = "auto",
             py::arg("distance_threshold") = py::none(), py::arg("compute_distances") = false)
        .def("fit", &ingenuityml::cluster::AgglomerativeClustering::fit)
        .def("fit_predict", &ingenuityml::cluster::AgglomerativeClustering::fit_predict)
        .def("get_params", &ingenuityml::cluster::AgglomerativeClustering::get_params)
        .def("set_params", &ingenuityml::cluster::AgglomerativeClustering::set_params)
        .def("is_fitted", &ingenuityml::cluster::AgglomerativeClustering::is_fitted)
        .def("labels", &ingenuityml::cluster::AgglomerativeClustering::labels)
        .def("n_clusters_", &ingenuityml::cluster::AgglomerativeClustering::n_clusters_found)
        .def("distances_", &ingenuityml::cluster::AgglomerativeClustering::distances);

    py::class_<ingenuityml::cluster::FeatureAgglomeration, ingenuityml::Estimator, ingenuityml::Transformer>(
        cluster_module, "FeatureAgglomeration")
        .def(py::init([](int n_clusters, const std::string& linkage, const std::string& affinity, py::object metric,
                         py::object connectivity, py::object compute_full_tree, const std::string& pooling_func,
                         py::object distance_threshold, bool compute_distances) {
                 const std::string resolved_metric = metric.is_none() ? "" : metric.cast<std::string>();
                 return ingenuityml::cluster::FeatureAgglomeration(
                     n_clusters, linkage, affinity, resolved_metric, optional_matrix(connectivity), tree_flag(compute_full_tree),
                     pooling_func, optional_threshold(distance_threshold), compute_distances);
             }),
             py::arg("n_clusters") = 2, py::arg("linkage") = "single", py::arg("affinity") = "euclidean",
             py::arg("metric") = py::none(), py::arg("connectivity") = py::none(), py::arg("compute_full_tree") = "auto",
             py::arg("pooling_func") = "mean", py::arg("distance_threshold") = py::none(),
             py::arg("compute_distances") = false)
        .def("fit", [](ingenuityml::cluster::FeatureAgglomeration& self, const ingenuityml::MatrixXd& X, py::object y) {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 return static_cast<ingenuityml::cluster::FeatureAgglomeration&>(self.fit(X, target));
             }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("transform", &ingenuityml::cluster::FeatureAgglomeration::transform)
        .def("inverse_transform", &ingenuityml::cluster::FeatureAgglomeration::inverse_transform)
        .def("fit_transform", &ingenuityml::cluster::FeatureAgglomeration::fit_transform)
        .def("labels", &ingenuityml::cluster::FeatureAgglomeration::labels)
        .def("distances_", &ingenuityml::cluster::FeatureAgglomeration::distances)
        .def("get_params", &ingenuityml::cluster::FeatureAgglomeration::get_params)
        .def("set_params", &ingenuityml::cluster::FeatureAgglomeration::set_params)
        .def("is_fitted", &ingenuityml::cluster::FeatureAgglomeration::is_fitted);

    py::class_<ingenuityml::cluster::HDBSCAN, ingenuityml::Estimator>(cluster_module, "HDBSCAN")
        .def(py::init([](int min_cluster_size, py::object min_samples, double alpha, double cluster_selection_epsilon,
                         py::object max_cluster_size, const std::string& metric, py::object metric_params,
                         const std::string& algorithm, int leaf_size, const std::string& cluster_selection_method,
                         bool allow_single_cluster, py::object store_centers) {
                 double power = 2.0;
                 ingenuityml::VectorXd weights;
                 read_metric_params(metric_params, power, weights);
                 const int samples = min_samples.is_none() ? -1 : min_samples.cast<int>();
                 const int max_size = max_cluster_size.is_none() ? -1 : max_cluster_size.cast<int>();
                 const std::string centers = store_centers.is_none() ? "" : store_centers.cast<std::string>();
                 return ingenuityml::cluster::HDBSCAN(min_cluster_size, samples, alpha, cluster_selection_epsilon, max_size,
                                                      metric, power, weights, algorithm, leaf_size, cluster_selection_method,
                                                      allow_single_cluster, centers);
             }),
             py::arg("min_cluster_size") = 5, py::arg("min_samples") = py::none(), py::arg("alpha") = 1.0,
             py::arg("cluster_selection_epsilon") = 0.0, py::arg("max_cluster_size") = py::none(),
             py::arg("metric") = "euclidean", py::arg("metric_params") = py::none(), py::arg("algorithm") = "auto",
             py::arg("leaf_size") = 40, py::arg("cluster_selection_method") = "eom", py::arg("allow_single_cluster") = false,
             py::arg("store_centers") = py::none())
        .def("fit", &ingenuityml::cluster::HDBSCAN::fit, py::arg("X"), py::arg("y") = ingenuityml::VectorXd())
        .def("get_params", &ingenuityml::cluster::HDBSCAN::get_params)
        .def("set_params", &ingenuityml::cluster::HDBSCAN::set_params)
        .def("is_fitted", &ingenuityml::cluster::HDBSCAN::is_fitted)
        .def("labels", &ingenuityml::cluster::HDBSCAN::labels)
        .def("probabilities", &ingenuityml::cluster::HDBSCAN::probabilities)
        .def("centroids_", &ingenuityml::cluster::HDBSCAN::centroids)
        .def("medoids_", &ingenuityml::cluster::HDBSCAN::medoids);

    py::class_<ingenuityml::cluster::SpectralClustering, ingenuityml::Estimator>(cluster_module, "SpectralClustering")
        .def(py::init([](int n_clusters, const std::string& affinity, double gamma, int n_neighbors, int random_state,
                         py::object eigen_solver, py::object n_components, int n_init, py::object eigen_tol,
                         const std::string& assign_labels, double degree, double coef0, py::object kernel_params) {
                 const std::string solver = eigen_solver.is_none() ? "" : eigen_solver.cast<std::string>();
                 const int components = n_components.is_none() ? -1 : n_components.cast<int>();
                 double tolerance = -1.0;
                 if (!eigen_tol.is_none() && !(py::isinstance<py::str>(eigen_tol) && eigen_tol.cast<std::string>() == "auto")) {
                     tolerance = eigen_tol.cast<double>();
                 }
                 return ingenuityml::cluster::SpectralClustering(n_clusters, affinity, gamma, n_neighbors, random_state, solver,
                                                                 components, n_init, tolerance, assign_labels, degree, coef0,
                                                                 kernel_gamma_of(kernel_params));
             }),
             py::arg("n_clusters") = 8, py::arg("affinity") = "rbf", py::arg("gamma") = 1.0, py::arg("n_neighbors") = 10,
             py::arg("random_state") = -1, py::arg("eigen_solver") = py::none(), py::arg("n_components") = py::none(),
             py::arg("n_init") = 10, py::arg("eigen_tol") = "auto", py::arg("assign_labels") = "kmeans",
             py::arg("degree") = 3.0, py::arg("coef0") = 1.0, py::arg("kernel_params") = py::none())
        .def("fit", &ingenuityml::cluster::SpectralClustering::fit)
        .def("fit_predict", &ingenuityml::cluster::SpectralClustering::fit_predict)
        .def("labels", &ingenuityml::cluster::SpectralClustering::labels)
        .def("embedding", &ingenuityml::cluster::SpectralClustering::embedding)
        .def("get_params", &ingenuityml::cluster::SpectralClustering::get_params)
        .def("set_params", &ingenuityml::cluster::SpectralClustering::set_params)
        .def("is_fitted", &ingenuityml::cluster::SpectralClustering::is_fitted);

    py::class_<ingenuityml::cluster::SpectralBiclustering, ingenuityml::Estimator>(cluster_module, "SpectralBiclustering")
        .def(py::init([](py::object n_clusters, int random_state, const std::string& method, int n_components, int n_best,
                         const std::string& svd_method, int n_init, bool mini_batch, const std::string& init,
                         py::object n_svd_vecs) {
                 int clusters = 3;
                 int row_clusters = -1;
                 int column_clusters = -1;
                 if (py::isinstance<py::tuple>(n_clusters) || py::isinstance<py::list>(n_clusters)) {
                     const std::vector<int> pair = n_clusters.cast<std::vector<int>>();
                     if (pair.size() != 2) {
                         throw std::invalid_argument("n_clusters tuple must be (n_row_clusters, n_column_clusters)");
                     }
                     row_clusters = pair[0];
                     column_clusters = pair[1];
                     clusters = row_clusters;
                 } else {
                     clusters = n_clusters.cast<int>();
                 }
                 const int vectors = n_svd_vecs.is_none() ? -1 : n_svd_vecs.cast<int>();
                 return ingenuityml::cluster::SpectralBiclustering(clusters, random_state, method, n_components, n_best,
                                                                   svd_method, n_init, mini_batch, init, vectors, row_clusters,
                                                                   column_clusters);
             }),
             py::arg("n_clusters") = 3, py::arg("random_state") = -1, py::arg("method") = "bistochastic",
             py::arg("n_components") = 6, py::arg("n_best") = 3, py::arg("svd_method") = "randomized", py::arg("n_init") = 10,
             py::arg("mini_batch") = false, py::arg("init") = "k-means++", py::arg("n_svd_vecs") = py::none())
        .def("fit", [](ingenuityml::cluster::SpectralBiclustering& self, const ingenuityml::MatrixXd& X, py::object y) {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 return static_cast<ingenuityml::cluster::SpectralBiclustering&>(self.fit(X, target));
             }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("row_labels", &ingenuityml::cluster::SpectralBiclustering::row_labels)
        .def("column_labels", &ingenuityml::cluster::SpectralBiclustering::column_labels)
        .def("get_params", &ingenuityml::cluster::SpectralBiclustering::get_params)
        .def("set_params", &ingenuityml::cluster::SpectralBiclustering::set_params)
        .def("is_fitted", &ingenuityml::cluster::SpectralBiclustering::is_fitted);

    py::class_<ingenuityml::cluster::SpectralCoclustering, ingenuityml::Estimator>(cluster_module, "SpectralCoclustering")
        .def(py::init([](int n_clusters, int random_state, const std::string& svd_method, py::object n_svd_vecs,
                         bool mini_batch, const std::string& init, int n_init) {
                 const int vectors = n_svd_vecs.is_none() ? -1 : n_svd_vecs.cast<int>();
                 return ingenuityml::cluster::SpectralCoclustering(n_clusters, random_state, svd_method, vectors, mini_batch,
                                                                   init, n_init);
             }),
             py::arg("n_clusters") = 3, py::arg("random_state") = -1, py::arg("svd_method") = "randomized",
             py::arg("n_svd_vecs") = py::none(), py::arg("mini_batch") = false, py::arg("init") = "k-means++",
             py::arg("n_init") = 10)
        .def("fit", [](ingenuityml::cluster::SpectralCoclustering& self, const ingenuityml::MatrixXd& X, py::object y) {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 return static_cast<ingenuityml::cluster::SpectralCoclustering&>(self.fit(X, target));
             }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("row_labels", &ingenuityml::cluster::SpectralCoclustering::row_labels)
        .def("column_labels", &ingenuityml::cluster::SpectralCoclustering::column_labels)
        .def("get_params", &ingenuityml::cluster::SpectralCoclustering::get_params)
        .def("set_params", &ingenuityml::cluster::SpectralCoclustering::set_params)
        .def("is_fitted", &ingenuityml::cluster::SpectralCoclustering::is_fitted);
}
