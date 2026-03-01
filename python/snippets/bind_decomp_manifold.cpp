// Paste into the existing pybind module. Do not add this file to the extension sources.
// Assumes `m` is the ingenuityml module and pybind11/eigen are already included.

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ingenuityml/decomposition_extended.hpp"
#include "ingenuityml/manifold.hpp"
#include "ingenuityml/mixture.hpp"
#include "ingenuityml/pca.hpp"
#include "ingenuityml/sparse_coder.hpp"

namespace py = pybind11;

void bind_decomp_manifold(py::module_& m) {
    py::module_ decomp = m.def_submodule("decomposition");
    py::class_<ingenuityml::decomposition::SparseCoder, ingenuityml::Estimator, ingenuityml::Transformer>(decomp, "SparseCoder")
        .def(py::init<ingenuityml::MatrixXd, const std::string&, int, double, bool, bool, int>(),
             py::arg("dictionary"), py::arg("algorithm") = "omp", py::arg("n_nonzero") = -1, py::arg("alpha") = 1.0,
             py::arg("split_sign") = false, py::arg("positive_code") = false, py::arg("transform_max_iter") = 1000);

    py::class_<ingenuityml::decomposition::SparsePCA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp, "SparsePCA")
        .def(py::init<int, double, int, double, double, const std::string&, int, bool, const ingenuityml::MatrixXd&, bool,
                      const ingenuityml::MatrixXd&>(),
             py::arg("n_components") = -1, py::arg("alpha") = 1.0, py::arg("max_iter") = 1000, py::arg("tol") = 1e-4,
             py::arg("ridge_alpha") = 0.01, py::arg("method") = "lars", py::arg("random_state") = -1,
             py::arg("has_U_init") = false, py::arg("U_init") = ingenuityml::MatrixXd(), py::arg("has_V_init") = false,
             py::arg("V_init") = ingenuityml::MatrixXd());

    py::class_<ingenuityml::decomposition::MiniBatchSparsePCA, ingenuityml::Estimator, ingenuityml::Transformer>(
        decomp, "MiniBatchSparsePCA")
        .def(py::init<int, double, int, int, double, int, double, const std::string&, bool, int>(),
             py::arg("n_components") = -1, py::arg("alpha") = 1.0, py::arg("max_iter") = 1000, py::arg("batch_size") = 100,
             py::arg("tol") = 1e-4, py::arg("random_state") = -1, py::arg("ridge_alpha") = 0.01, py::arg("method") = "lars",
             py::arg("shuffle") = true, py::arg("max_no_improvement") = 10);

    py::class_<ingenuityml::decomposition::NMF, ingenuityml::Estimator, ingenuityml::Transformer>(decomp, "NMF")
        .def(py::init<int, int, double, double, int, const std::string&, const std::string&, const std::string&, double, double,
                      double, bool>(),
             py::arg("n_components") = 2, py::arg("max_iter") = 200, py::arg("tol") = 1e-4, py::arg("alpha") = 0.0,
             py::arg("random_state") = -1, py::arg("init") = "", py::arg("solver") = "cd", py::arg("beta_loss") = "frobenius",
             py::arg("alpha_W") = 0.0, py::arg("alpha_H") = -1.0, py::arg("l1_ratio") = 0.0, py::arg("shuffle") = false);

    py::class_<ingenuityml::decomposition::MiniBatchNMF, ingenuityml::Estimator, ingenuityml::Transformer>(decomp, "MiniBatchNMF")
        .def(py::init<int, int, int, double, double, int, const std::string&, const std::string&, double, double, double, double,
                      bool, int, int>(),
             py::arg("n_components") = 2, py::arg("max_iter") = 200, py::arg("batch_size") = 100, py::arg("tol") = 1e-4,
             py::arg("alpha") = 0.0, py::arg("random_state") = -1, py::arg("init") = "", py::arg("beta_loss") = "frobenius",
             py::arg("alpha_W") = 0.0, py::arg("alpha_H") = -1.0, py::arg("l1_ratio") = 0.0, py::arg("forget_factor") = 0.7,
             py::arg("fresh_restarts") = false, py::arg("fresh_restarts_max_iter") = 30, py::arg("max_no_improvement") = 10)
        .def("partial_fit", &ingenuityml::decomposition::MiniBatchNMF::partial_fit);

    py::class_<ingenuityml::decomposition::DictionaryLearning, ingenuityml::Estimator, ingenuityml::Transformer>(
        decomp, "DictionaryLearning")
        .def(py::init<int, double, int, double, int, const std::string&, const std::string&, int, double, bool, bool, bool, int,
                      bool, const ingenuityml::MatrixXd&, bool, const ingenuityml::MatrixXd&>(),
             py::arg("n_components") = 2, py::arg("alpha") = 1.0, py::arg("max_iter") = 100, py::arg("tol") = 1e-4,
             py::arg("random_state") = -1, py::arg("fit_algorithm") = "lars", py::arg("transform_algorithm") = "omp",
             py::arg("transform_n_nonzero_coefs") = -1, py::arg("transform_alpha") = -1.0, py::arg("positive_code") = false,
             py::arg("positive_dict") = false, py::arg("split_sign") = false, py::arg("transform_max_iter") = 1000,
             py::arg("has_code_init") = false, py::arg("code_init") = ingenuityml::MatrixXd(), py::arg("has_dict_init") = false,
             py::arg("dict_init") = ingenuityml::MatrixXd());

    py::class_<ingenuityml::decomposition::MiniBatchDictionaryLearning, ingenuityml::Estimator, ingenuityml::Transformer>(
        decomp, "MiniBatchDictionaryLearning")
        .def(py::init<int, double, int, int, double, int, const std::string&, const std::string&, int, double, bool, bool, bool,
                      int, bool, int, bool, const ingenuityml::MatrixXd&>(),
             py::arg("n_components") = 2, py::arg("alpha") = 1.0, py::arg("max_iter") = 100, py::arg("batch_size") = 100,
             py::arg("tol") = 1e-4, py::arg("random_state") = -1, py::arg("fit_algorithm") = "lars",
             py::arg("transform_algorithm") = "omp", py::arg("transform_n_nonzero_coefs") = -1,
             py::arg("transform_alpha") = -1.0, py::arg("positive_code") = false, py::arg("positive_dict") = false,
             py::arg("split_sign") = false, py::arg("transform_max_iter") = 1000, py::arg("shuffle") = true,
             py::arg("max_no_improvement") = 10, py::arg("has_dict_init") = false,
             py::arg("dict_init") = ingenuityml::MatrixXd())
        .def("partial_fit", &ingenuityml::decomposition::MiniBatchDictionaryLearning::partial_fit);

    py::class_<ingenuityml::decomposition::LatentDirichletAllocation, ingenuityml::Estimator, ingenuityml::Transformer>(
        decomp, "LatentDirichletAllocation")
        .def(py::init<int, int, double, double, int, const std::string&, double, double, int, int, double, double, double, int>(),
             py::arg("n_components") = 10, py::arg("max_iter") = 10, py::arg("doc_topic_prior") = 0.1,
             py::arg("topic_word_prior") = 0.01, py::arg("random_state") = -1, py::arg("learning_method") = "batch",
             py::arg("learning_decay") = 0.7, py::arg("learning_offset") = 10.0, py::arg("batch_size") = 128,
             py::arg("evaluate_every") = -1, py::arg("total_samples") = 1e6, py::arg("perp_tol") = 1e-1,
             py::arg("mean_change_tol") = 1e-3, py::arg("max_doc_update_iter") = 100)
        .def("partial_fit", &ingenuityml::decomposition::LatentDirichletAllocation::partial_fit);

    py::class_<ingenuityml::decomposition::KernelPCA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp, "KernelPCA")
        .def(py::init<int, const std::string&, double, double, double, const std::map<std::string, double>&, double, bool,
                      const std::string&, double, int, int, bool, int>(),
             py::arg("n_components") = -1, py::arg("kernel") = "rbf", py::arg("gamma") = 1.0, py::arg("degree") = 3.0,
             py::arg("coef0") = 1.0, py::arg("kernel_params") = std::map<std::string, double>(), py::arg("alpha") = 1.0,
             py::arg("fit_inverse_transform") = false, py::arg("eigen_solver") = "auto", py::arg("tol") = 0.0,
             py::arg("max_iter") = -1, py::arg("iterated_power") = -1, py::arg("remove_zero_eig") = false,
             py::arg("random_state") = -1);

    py::class_<ingenuityml::decomposition::TSNE, ingenuityml::Estimator, ingenuityml::Transformer>(decomp, "TSNE")
        .def(py::init<int, double, double, double, int, int, const std::string&, double, const std::string&,
                      const std::map<std::string, double>&, const std::string&, double, int, bool, const ingenuityml::MatrixXd&>(),
             py::arg("n_components") = 2, py::arg("perplexity") = 30.0, py::arg("early_exaggeration") = 12.0,
             py::arg("learning_rate") = 200.0, py::arg("max_iter") = 1000, py::arg("random_state") = -1,
             py::arg("method") = "barnes_hut", py::arg("angle") = 0.5, py::arg("metric") = "euclidean",
             py::arg("metric_params") = std::map<std::string, double>(), py::arg("init") = "pca",
             py::arg("min_grad_norm") = 1e-7, py::arg("n_iter_without_progress") = 300, py::arg("has_init_embedding") = false,
             py::arg("init_embedding") = ingenuityml::MatrixXd());

    py::module_ manifold = m.def_submodule("manifold");
    py::class_<ingenuityml::manifold::MDS, ingenuityml::Estimator, ingenuityml::Transformer>(manifold, "MDS")
        .def(py::init<int, bool, int, const std::string&, int, double, int, const std::string&, const std::string&,
                      const std::map<std::string, double>&, bool, bool, const ingenuityml::MatrixXd&>(),
             py::arg("n_components") = 2, py::arg("metric_mds") = true, py::arg("n_init") = 1, py::arg("init") = "random",
             py::arg("max_iter") = 300, py::arg("eps") = 1e-6, py::arg("random_state") = -1,
             py::arg("dissimilarity") = "euclidean", py::arg("metric") = "euclidean",
             py::arg("metric_params") = std::map<std::string, double>(), py::arg("normalized_stress") = false,
             py::arg("has_init") = false, py::arg("init_embedding") = ingenuityml::MatrixXd());

    py::class_<ingenuityml::manifold::Isomap, ingenuityml::Estimator, ingenuityml::Transformer>(manifold, "Isomap")
        .def(py::init<int, int, double, const std::string&, double, const std::map<std::string, double>&, const std::string&,
                      const std::string&, double, int, const std::string&>(),
             py::arg("n_components") = 2, py::arg("n_neighbors") = 5, py::arg("radius") = -1.0, py::arg("metric") = "minkowski",
             py::arg("p") = 2.0, py::arg("metric_params") = std::map<std::string, double>(), py::arg("path_method") = "auto",
             py::arg("eigen_solver") = "auto", py::arg("tol") = 0.0, py::arg("max_iter") = -1,
             py::arg("neighbors_algorithm") = "auto");

    py::class_<ingenuityml::manifold::LocallyLinearEmbedding, ingenuityml::Estimator, ingenuityml::Transformer>(
        manifold, "LocallyLinearEmbedding")
        .def(py::init<int, int, const std::string&, double, const std::string&, double, int, double, double, const std::string&,
                      int>(),
             py::arg("n_components") = 2, py::arg("n_neighbors") = 5, py::arg("method") = "standard", py::arg("reg") = 1e-3,
             py::arg("eigen_solver") = "auto", py::arg("tol") = 1e-6, py::arg("max_iter") = 100, py::arg("hessian_tol") = 1e-4,
             py::arg("modified_tol") = 1e-12, py::arg("neighbors_algorithm") = "auto", py::arg("random_state") = -1);

    py::class_<ingenuityml::manifold::SpectralEmbedding, ingenuityml::Estimator, ingenuityml::Transformer>(
        manifold, "SpectralEmbedding")
        .def(py::init<int, int, const std::string&, double, int, const std::string&, double>(), py::arg("n_components") = 2,
             py::arg("n_neighbors") = 5, py::arg("affinity") = "nearest_neighbors", py::arg("gamma") = -1.0,
             py::arg("random_state") = -1, py::arg("eigen_solver") = "arpack", py::arg("eigen_tol") = -1.0);

    py::module_ mix = m.def_submodule("mixture");
    py::class_<ingenuityml::mixture::GaussianMixture, ingenuityml::Estimator>(mix, "GaussianMixture")
        .def(py::init<int, int, double, int, const std::string&, double, int, const std::string&, bool, const ingenuityml::VectorXd&,
                      bool, const ingenuityml::MatrixXd&, bool, const ingenuityml::MatrixXd&, bool>(),
             py::arg("n_components") = 1, py::arg("max_iter") = 100, py::arg("tol") = 1e-3, py::arg("random_state") = -1,
             py::arg("covariance_type") = "full", py::arg("reg_covar") = 1e-6, py::arg("n_init") = 1,
             py::arg("init_params") = "kmeans", py::arg("has_weights_init") = false,
             py::arg("weights_init") = ingenuityml::VectorXd(), py::arg("has_means_init") = false,
             py::arg("means_init") = ingenuityml::MatrixXd(), py::arg("has_precisions_init") = false,
             py::arg("precisions_init") = ingenuityml::MatrixXd(), py::arg("warm_start") = false);

    py::class_<ingenuityml::mixture::BayesianGaussianMixture, ingenuityml::Estimator>(mix, "BayesianGaussianMixture")
        .def(py::init<int, int, double, double, int, const std::string&, double, int, const std::string&, const std::string&,
                      double, bool, const ingenuityml::VectorXd&, double, bool, const ingenuityml::MatrixXd&, double, bool>(),
             py::arg("n_components") = 1, py::arg("max_iter") = 100, py::arg("tol") = 1e-3,
             py::arg("weight_concentration_prior") = 1.0, py::arg("random_state") = -1, py::arg("covariance_type") = "full",
             py::arg("reg_covar") = 1e-6, py::arg("n_init") = 1, py::arg("init_params") = "kmeans",
             py::arg("weight_concentration_prior_type") = "dirichlet_process", py::arg("mean_precision_prior") = -1.0,
             py::arg("has_mean_prior") = false, py::arg("mean_prior") = ingenuityml::VectorXd(),
             py::arg("degrees_of_freedom_prior") = -1.0, py::arg("has_covariance_prior") = false,
             py::arg("covariance_prior") = ingenuityml::MatrixXd(), py::arg("covariance_prior_scalar") = -1.0,
             py::arg("warm_start") = false);
}
