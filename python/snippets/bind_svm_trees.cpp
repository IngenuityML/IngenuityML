// Pybind snippets for the sklearn 1.9.1 SVM and tree arguments.
// Not compiled. Paste the added arguments into python/ingenuityml_bindings.cpp.
//
// class_weight is "none", "balanced", "balanced_subsample" (forests), or "dict".
// Dict weights travel as parallel label and value vectors.
// max_samples < 0 means None. (0, 1] is a fraction of n_samples. Values above 1 are a count.
// monotonic_cst is empty for no constraint, otherwise one of -1, 0, 1 per feature.

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void bind_svm_trees_snippet(py::module_& svm_module, py::module_& tree_module, py::module_& ensemble_module) {
    py::class_<ingenuityml::svm::SVR, ingenuityml::Estimator, ingenuityml::Regressor>(svm_module, "SVR")
        .def(py::init<double, double, int, double, int, const std::string&, double, double, double, double, bool, double>(),
             py::arg("C") = 1.0, py::arg("epsilon") = 0.1, py::arg("max_iter") = 1000,
             py::arg("lr") = 0.01, py::arg("random_state") = -1, py::arg("kernel") = "linear",
             py::arg("gamma") = 0.0, py::arg("degree") = 3.0, py::arg("coef0") = 0.0, py::arg("tol") = 1e-3,
             py::arg("shrinking") = true, py::arg("cache_size") = 200.0)
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::svm::SVR::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"));

    py::class_<ingenuityml::svm::SVC, ingenuityml::Estimator, ingenuityml::Classifier>(svm_module, "SVC")
        .def(py::init<const std::string&, double, int, double, int, double, double, double, double, bool, bool, double,
                      const std::string&, const std::vector<int>&, const std::vector<double>&, const std::string&, bool>(),
             py::arg("kernel") = "rbf", py::arg("C") = 1.0, py::arg("max_iter") = 1000, py::arg("lr") = 0.01,
             py::arg("random_state") = -1, py::arg("gamma") = 0.0, py::arg("degree") = 3.0, py::arg("coef0") = 0.0,
             py::arg("tol") = 1e-3, py::arg("probability") = false, py::arg("shrinking") = true,
             py::arg("cache_size") = 200.0, py::arg("class_weight") = "none",
             py::arg("class_weight_labels") = std::vector<int>{}, py::arg("class_weight_values") = std::vector<double>{},
             py::arg("decision_function_shape") = "ovr", py::arg("break_ties") = false)
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::svm::SVC::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"))
        .def("predict_log_proba", &ingenuityml::svm::SVC::predict_log_proba)
        .def("decision_matrix", &ingenuityml::svm::SVC::decision_matrix);

    py::class_<ingenuityml::svm::NuSVC, ingenuityml::Estimator, ingenuityml::Classifier>(svm_module, "NuSVC")
        .def(py::init<double, int, double, int, const std::string&, double, double, double, double, bool, bool, double,
                      const std::string&, const std::vector<int>&, const std::vector<double>&, const std::string&, bool>(),
             py::arg("nu") = 0.5, py::arg("max_iter") = 1000, py::arg("lr") = 0.01, py::arg("random_state") = -1,
             py::arg("kernel") = "rbf", py::arg("gamma") = 0.0, py::arg("degree") = 3.0, py::arg("coef0") = 0.0,
             py::arg("tol") = 1e-3, py::arg("probability") = false, py::arg("shrinking") = true,
             py::arg("cache_size") = 200.0, py::arg("class_weight") = "none",
             py::arg("class_weight_labels") = std::vector<int>{}, py::arg("class_weight_values") = std::vector<double>{},
             py::arg("decision_function_shape") = "ovr", py::arg("break_ties") = false)
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::svm::NuSVC::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"))
        .def("predict_log_proba", &ingenuityml::svm::NuSVC::predict_log_proba)
        .def("decision_matrix", &ingenuityml::svm::NuSVC::decision_matrix);

    py::class_<ingenuityml::svm::NuSVR, ingenuityml::Estimator, ingenuityml::Regressor>(svm_module, "NuSVR")
        .def(py::init<double, double, int, double, int, const std::string&, double, double, double, double, bool, double>(),
             py::arg("nu") = 0.5, py::arg("C") = 1.0, py::arg("max_iter") = 1000, py::arg("lr") = 0.01,
             py::arg("random_state") = -1, py::arg("kernel") = "linear", py::arg("gamma") = 0.0,
             py::arg("degree") = 3.0, py::arg("coef0") = 0.0, py::arg("tol") = 1e-3,
             py::arg("shrinking") = true, py::arg("cache_size") = 200.0)
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::svm::NuSVR::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"));

    py::class_<ingenuityml::svm::OneClassSVM, ingenuityml::Estimator>(svm_module, "OneClassSVM")
        .def(py::init<double, double, const std::string&, int, double, int, double, double, double, bool, double>(),
             py::arg("nu") = 0.5, py::arg("gamma") = 0.0, py::arg("kernel") = "rbf", py::arg("max_iter") = 1000,
             py::arg("lr") = 0.01, py::arg("random_state") = -1, py::arg("tol") = 1e-3, py::arg("degree") = 3.0,
             py::arg("coef0") = 0.0, py::arg("shrinking") = true, py::arg("cache_size") = 200.0)
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::svm::OneClassSVM::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"));

    py::class_<ingenuityml::tree::DecisionTreeClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(
        tree_module, "DecisionTreeClassifier")
        .def(py::init<const std::string&, int, int, int, double, int, int, const std::string&, double, int,
                      const std::string&, const std::vector<int>&, const std::vector<double>&, double, const std::vector<int>&>(),
             py::arg("criterion") = "gini", py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("min_impurity_decrease") = 0.0, py::arg("random_state") = -1,
             py::arg("max_features") = -1, py::arg("splitter") = "best", py::arg("min_weight_fraction_leaf") = 0.0,
             py::arg("max_leaf_nodes") = -1, py::arg("class_weight") = "none",
             py::arg("class_weight_labels") = std::vector<int>{}, py::arg("class_weight_values") = std::vector<double>{},
             py::arg("ccp_alpha") = 0.0, py::arg("monotonic_cst") = std::vector<int>{})
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::tree::DecisionTreeClassifier::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"))
        .def("predict_log_proba", &ingenuityml::tree::DecisionTreeClassifier::predict_log_proba)
        .def("apply", &ingenuityml::tree::DecisionTreeClassifier::apply)
        .def("decision_path", &ingenuityml::tree::DecisionTreeClassifier::decision_path);

    py::class_<ingenuityml::tree::DecisionTreeRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(
        tree_module, "DecisionTreeRegressor")
        .def(py::init<const std::string&, int, int, int, double, int, int, const std::string&, double, int, double,
                      const std::vector<int>&>(),
             py::arg("criterion") = "mse", py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("min_impurity_decrease") = 0.0, py::arg("random_state") = -1,
             py::arg("max_features") = -1, py::arg("splitter") = "best", py::arg("min_weight_fraction_leaf") = 0.0,
             py::arg("max_leaf_nodes") = -1, py::arg("ccp_alpha") = 0.0, py::arg("monotonic_cst") = std::vector<int>{})
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::tree::DecisionTreeRegressor::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"))
        .def("apply", &ingenuityml::tree::DecisionTreeRegressor::apply)
        .def("decision_path", &ingenuityml::tree::DecisionTreeRegressor::decision_path);

    py::class_<ingenuityml::tree::ExtraTreeClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(
        tree_module, "ExtraTreeClassifier")
        .def(py::init<int, int, int, int, int, const std::string&, const std::string&, double, int, double,
                      const std::string&, const std::vector<int>&, const std::vector<double>&, double, const std::vector<int>&>(),
             py::arg("max_depth") = -1, py::arg("min_samples_split") = 2, py::arg("min_samples_leaf") = 1,
             py::arg("max_features") = -1, py::arg("random_state") = -1, py::arg("criterion") = "gini",
             py::arg("splitter") = "random", py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("min_impurity_decrease") = 0.0, py::arg("class_weight") = "none",
             py::arg("class_weight_labels") = std::vector<int>{}, py::arg("class_weight_values") = std::vector<double>{},
             py::arg("ccp_alpha") = 0.0, py::arg("monotonic_cst") = std::vector<int>{})
        .def("predict_log_proba", &ingenuityml::tree::ExtraTreeClassifier::predict_log_proba)
        .def("apply", &ingenuityml::tree::ExtraTreeClassifier::apply)
        .def("decision_path", &ingenuityml::tree::ExtraTreeClassifier::decision_path);

    py::class_<ingenuityml::tree::ExtraTreeRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(
        tree_module, "ExtraTreeRegressor")
        .def(py::init<int, int, int, int, int, const std::string&, const std::string&, double, int, double, double,
                      const std::vector<int>&>(),
             py::arg("max_depth") = -1, py::arg("min_samples_split") = 2, py::arg("min_samples_leaf") = 1,
             py::arg("max_features") = -1, py::arg("random_state") = -1, py::arg("criterion") = "mse",
             py::arg("splitter") = "random", py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("min_impurity_decrease") = 0.0, py::arg("ccp_alpha") = 0.0,
             py::arg("monotonic_cst") = std::vector<int>{})
        .def("apply", &ingenuityml::tree::ExtraTreeRegressor::apply)
        .def("decision_path", &ingenuityml::tree::ExtraTreeRegressor::decision_path);

    py::class_<ingenuityml::ensemble::ExtraTreesClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(
        ensemble_module, "ExtraTreesClassifier")
        .def(py::init<int, int, int, int, int, bool, int, const std::string&, double, int, double, const std::string&,
                      const std::vector<int>&, const std::vector<double>&, double, const std::vector<int>&, bool, bool, double>(),
             py::arg("n_estimators") = 100, py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("max_features") = -1, py::arg("bootstrap") = false,
             py::arg("random_state") = -1, py::arg("criterion") = "gini", py::arg("min_weight_fraction_leaf") = 0.0,
             py::arg("max_leaf_nodes") = -1, py::arg("min_impurity_decrease") = 0.0, py::arg("class_weight") = "none",
             py::arg("class_weight_labels") = std::vector<int>{}, py::arg("class_weight_values") = std::vector<double>{},
             py::arg("ccp_alpha") = 0.0, py::arg("monotonic_cst") = std::vector<int>{}, py::arg("oob_score") = false,
             py::arg("warm_start") = false, py::arg("max_samples") = -1.0)
        .def("predict_log_proba", &ingenuityml::ensemble::ExtraTreesClassifier::predict_log_proba)
        .def("oob_score_", &ingenuityml::ensemble::ExtraTreesClassifier::oob_score);

    py::class_<ingenuityml::ensemble::ExtraTreesRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(
        ensemble_module, "ExtraTreesRegressor")
        .def(py::init<int, int, int, int, int, bool, int, const std::string&, double, int, double, double,
                      const std::vector<int>&, bool, bool, double>(),
             py::arg("n_estimators") = 100, py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("max_features") = -1, py::arg("bootstrap") = false,
             py::arg("random_state") = -1, py::arg("criterion") = "mse", py::arg("min_weight_fraction_leaf") = 0.0,
             py::arg("max_leaf_nodes") = -1, py::arg("min_impurity_decrease") = 0.0, py::arg("ccp_alpha") = 0.0,
             py::arg("monotonic_cst") = std::vector<int>{}, py::arg("oob_score") = false, py::arg("warm_start") = false,
             py::arg("max_samples") = -1.0);

    py::class_<ingenuityml::ensemble::RandomForestClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(
        ensemble_module, "RandomForestClassifier")
        .def(py::init<int, int, int, int, const std::string&, int, int, double, int, double, bool, bool, bool,
                      const std::string&, const std::vector<int>&, const std::vector<double>&, double, double,
                      const std::vector<int>&>(),
             py::arg("n_estimators") = 100, py::arg("max_depth") = -1, py::arg("max_features") = -1,
             py::arg("random_state") = -1, py::arg("criterion") = "gini", py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("min_impurity_decrease") = 0.0, py::arg("bootstrap") = true, py::arg("oob_score") = false,
             py::arg("warm_start") = false, py::arg("class_weight") = "none",
             py::arg("class_weight_labels") = std::vector<int>{}, py::arg("class_weight_values") = std::vector<double>{},
             py::arg("ccp_alpha") = 0.0, py::arg("max_samples") = -1.0, py::arg("monotonic_cst") = std::vector<int>{})
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::ensemble::RandomForestClassifier::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"))
        .def("predict_log_proba", &ingenuityml::ensemble::RandomForestClassifier::predict_log_proba)
        .def("oob_score_", &ingenuityml::ensemble::RandomForestClassifier::oob_score);

    py::class_<ingenuityml::ensemble::RandomForestRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(
        ensemble_module, "RandomForestRegressor")
        .def(py::init<int, int, int, int, const std::string&, int, int, double, int, double, bool, bool, bool, double, double,
                      const std::vector<int>&>(),
             py::arg("n_estimators") = 100, py::arg("max_depth") = -1, py::arg("max_features") = -1,
             py::arg("random_state") = -1, py::arg("criterion") = "mse", py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("min_impurity_decrease") = 0.0, py::arg("bootstrap") = true, py::arg("oob_score") = false,
             py::arg("warm_start") = false, py::arg("ccp_alpha") = 0.0, py::arg("max_samples") = -1.0,
             py::arg("monotonic_cst") = std::vector<int>{})
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&, const ingenuityml::VectorXd&>(
                        &ingenuityml::ensemble::RandomForestRegressor::fit),
             py::arg("X"), py::arg("y"), py::arg("sample_weight"))
        .def("oob_score_", &ingenuityml::ensemble::RandomForestRegressor::oob_score);

    py::class_<ingenuityml::ensemble::RandomTreesEmbedding, ingenuityml::Estimator, ingenuityml::Transformer>(
        ensemble_module, "RandomTreesEmbedding")
        .def(py::init<int, int, int, int, int, bool, int, double, int, double, bool, bool>(),
             py::arg("n_estimators") = 100, py::arg("max_depth") = 5, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("max_features") = 1, py::arg("bootstrap") = false,
             py::arg("random_state") = -1, py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("min_impurity_decrease") = 0.0, py::arg("warm_start") = false, py::arg("sparse_output") = true);
}
