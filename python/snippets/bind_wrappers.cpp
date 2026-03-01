// Pybind11 snippets for the sklearn-parity wrappers.
// Paste into python/ingenuityml_bindings.cpp. This file is not part of the build.

// KernelDensity
// .def(py::init<double, std::string, std::string, std::string, double, double, bool, int, double>(),
//      py::arg("bandwidth") = 1.0, py::arg("kernel") = "gaussian", py::arg("algorithm") = "auto",
//      py::arg("metric") = "euclidean", py::arg("atol") = 0.0, py::arg("rtol") = 0.0,
//      py::arg("breadth_first") = true, py::arg("leaf_size") = 40, py::arg("metric_params_p") = 2.0)
// .def(py::init<std::string, std::string, std::string, std::string, double, double, bool, int, double>(),
//      py::arg("bandwidth"), py::arg("kernel") = "gaussian", py::arg("algorithm") = "auto",
//      py::arg("metric") = "euclidean", py::arg("atol") = 0.0, py::arg("rtol") = 0.0,
//      py::arg("breadth_first") = true, py::arg("leaf_size") = 40, py::arg("metric_params_p") = 2.0)
// .def("score_samples", &ingenuityml::density::KernelDensity::score_samples)
// .def("fit", py::overload_cast<const MatrixXd&, const VectorXd&, const VectorXd&>(
//          &ingenuityml::density::KernelDensity::fit), py::arg("X"), py::arg("y"), py::arg("sample_weight"))

// MLPClassifier / MLPRegressor trailing arguments:
// learning_rate_init = nan, power_t = 0.5, shuffle = true, learning_rate_schedule = "constant"
// .def("partial_fit", &ingenuityml::neural_network::MLPClassifier::partial_fit,
//      py::arg("X"), py::arg("y"), py::arg("classes") = std::vector<int>{})
// .def("predict_log_proba", &ingenuityml::neural_network::MLPClassifier::predict_log_proba)
// .def("partial_fit", &ingenuityml::neural_network::MLPRegressor::partial_fit)
// .def("partial_fit", &ingenuityml::neural_network::BernoulliRBM::partial_fit)
// .def("score_samples", &ingenuityml::neural_network::BernoulliRBM::score_samples)

// GaussianProcessRegressor trailing arguments:
// kernel = "rbf", optimizer = "fmin_l_bfgs_b", n_restarts_optimizer = 0, random_state = -1,
// noise_level = 1e-5, constant_value = 1.0
// .def("log_marginal_likelihood", py::overload_cast<>(&ingenuityml::gaussian_process::GaussianProcessRegressor::log_marginal_likelihood, py::const_))
// .def("log_marginal_likelihood", py::overload_cast<double>(&ingenuityml::gaussian_process::GaussianProcessRegressor::log_marginal_likelihood, py::const_))
// .def("sample_y", &ingenuityml::gaussian_process::GaussianProcessRegressor::sample_y, py::arg("X"), py::arg("random_state") = 0)

// CountVectorizer trailing arguments after max_n:
// analyzer = "word", stop_words = {}, token_pattern = "(?u)\\b\\w\\w+\\b",
// min_df = 1.0, max_df = 1.0, max_features = -1, vocabulary = {}
// .def("inverse_documents", &ingenuityml::feature_extraction::CountVectorizer::inverse_documents)
// TfidfVectorizer adds the same trailing arguments plus norm = "".
// HashingVectorizer trailing arguments after max_n:
// analyzer = "word", stop_words = {}, token_pattern = "(?u)\\b\\w\\w+\\b", norm = ""

// OneVsRestClassifier / OneVsOneClassifier: fit_params = {} after n_jobs
// .def("partial_fit", &ingenuityml::meta::OneVsRestClassifier::partial_fit)
// .def("predict_log_proba", &ingenuityml::meta::OneVsRestClassifier::predict_log_proba)
// .def("fit", py::overload_cast<const MatrixXd&, const VectorXd&, const VectorXd&>(
//          &ingenuityml::meta::OneVsRestClassifier::fit), py::arg("X"), py::arg("y"), py::arg("sample_weight"))

// OutputCodeClassifier: fit_params = {} after random_state
// MultiOutputClassifier / MultiOutputRegressor: fit_params = {}
// .def("partial_fit", &ingenuityml::meta::MultiOutputClassifier::partial_fit)
// .def("predict_log_proba", &ingenuityml::meta::MultiOutputClassifier::predict_log_proba)
// .def("decision_function", &ingenuityml::meta::MultiOutputClassifier::decision_function)

// ClassifierChain after order:
// cv = 0, random_state = -1, chain_method = "predict", fit_params = {}
// .def("predict_log_proba", &ingenuityml::meta::ClassifierChain::predict_log_proba)
// .def("decision_function", &ingenuityml::meta::ClassifierChain::decision_function)
// RegressorChain after order: cv = 0, random_state = -1, fit_params = {}

// CalibratedClassifierCV
// .def("fit", py::overload_cast<const MatrixXd&, const VectorXd&, const VectorXd&>(
//          &ingenuityml::calibration::CalibratedClassifierCV::fit),
//      py::arg("X"), py::arg("y"), py::arg("sample_weight"))

// ColumnTransformer trailing argument: transformer_weights = {}
// TransformedTargetRegressor trailing arguments:
// func = nullptr, inverse_func = nullptr, check_inverse = true

// NeighborhoodComponentsAnalysis trailing arguments:
// warm_start = false, callback = nullptr, verbose = 0, random_state = -1
// IsolationForest trailing arguments: max_features = 1.0, bootstrap = false, warm_start = false
// .def("score_samples", &ingenuityml::outlier_detection::IsolationForest::score_samples)
// AdaBoostClassifier / AdaBoostRegressor
// .def("staged_predict", &ingenuityml::ensemble::AdaBoostClassifier::staged_predict)
