// Pybind11 snippets for OneHotEncoder, OrdinalEncoder, SplineTransformer,
// FunctionTransformer, and KernelCenterer. Paste into python/ingenuityml_bindings.cpp.
// This file is not part of the build.
//
// Numeric categories only. Inverse of an unknown value, a missing value, and the
// infrequent token "infrequent_sklearn" is NaN. sparse_output, order, and
// accept_sparse are stored and change validation or the exposed parameter, but
// dense MatrixXd values match sklearn's CSR.toarray().
//
// SplineTransformer::fit is overloaded. Replace `&SplineTransformer::fit` with the
// static_cast below or the existing binding will be ambiguous. The 3-argument
// constructor prefix (n_knots, degree, include_bias) still matches py::init<int, int, bool>.

// OneHotEncoder
// categories {} means "auto". drop "" means None. min_frequency NaN means None.
// max_categories < 0 means None. drop_values is the array-like form of drop.
.def(py::init<const std::vector<std::vector<double>>&, const std::string&, bool, const std::string&, double, int,
              const std::string&, const std::vector<double>&>(),
     py::arg("categories") = std::vector<std::vector<double>>{},
     py::arg("drop") = "",
     py::arg("sparse_output") = true,
     py::arg("handle_unknown") = "error",
     py::arg("min_frequency") = std::numeric_limits<double>::quiet_NaN(),
     py::arg("max_categories") = -1,
     py::arg("feature_name_combiner") = "concat",
     py::arg("drop_values") = std::vector<double>{})
.def("categories", &ingenuityml::preprocessing::OneHotEncoder::categories)
.def("infrequent_enabled", &ingenuityml::preprocessing::OneHotEncoder::infrequent_enabled)
.def("has_drop_idx", &ingenuityml::preprocessing::OneHotEncoder::has_drop_idx)
.def("n_features_out", &ingenuityml::preprocessing::OneHotEncoder::n_features_out)
.def("set_feature_names_in", &ingenuityml::preprocessing::OneHotEncoder::set_feature_names_in)
.def("get_feature_names_out", &ingenuityml::preprocessing::OneHotEncoder::get_feature_names_out,
     py::arg("input_features") = std::vector<std::string>{})
.def("drop_idx", [](const ingenuityml::preprocessing::OneHotEncoder& self) {
    if (!self.has_drop_idx()) {
        return py::none();
    }
    py::list indices;
    for (int index : self.drop_idx()) {
        if (index < 0) {
            indices.append(py::none());
        } else {
            indices.append(index);
        }
    }
    return py::object(indices);
})
.def("infrequent_categories", [](const ingenuityml::preprocessing::OneHotEncoder& self) {
    py::list columns;
    for (const auto& column : self.infrequent_categories()) {
        if (!column) {
            columns.append(py::none());
            continue;
        }
        py::list values;
        for (double value : *column) {
            values.append(value);
        }
        columns.append(values);
    }
    return columns;
})
.def("set_feature_name_combiner", [](ingenuityml::preprocessing::OneHotEncoder& self, py::function combiner) {
    self.set_feature_name_combiner(
        [combiner](const std::string& feature, const std::string& category) {
            return combiner(feature, category).cast<std::string>();
        });
})

// OrdinalEncoder
// unknown_value nullopt means None. encoded_missing_value defaults to NaN.
.def(py::init<const std::vector<std::vector<double>>&, const std::string&, std::optional<double>, double, double, int>(),
     py::arg("categories") = std::vector<std::vector<double>>{},
     py::arg("handle_unknown") = "error",
     py::arg("unknown_value") = std::nullopt,
     py::arg("encoded_missing_value") = std::numeric_limits<double>::quiet_NaN(),
     py::arg("min_frequency") = std::numeric_limits<double>::quiet_NaN(),
     py::arg("max_categories") = -1)
.def("categories", &ingenuityml::preprocessing::OrdinalEncoder::categories)
.def("encoded_missing_value", &ingenuityml::preprocessing::OrdinalEncoder::encoded_missing_value)
.def("unknown_value", &ingenuityml::preprocessing::OrdinalEncoder::unknown_value)
.def("infrequent_enabled", &ingenuityml::preprocessing::OrdinalEncoder::infrequent_enabled)
.def("infrequent_categories", [](const ingenuityml::preprocessing::OrdinalEncoder& self) {
    py::list columns;
    for (const auto& column : self.infrequent_categories()) {
        if (!column) {
            columns.append(py::none());
            continue;
        }
        py::list values;
        for (double value : *column) {
            values.append(value);
        }
        columns.append(values);
    }
    return columns;
})

// FunctionTransformer
// Callables are installed with the setters. kw_args values are doubles and are
// passed to the Python callable as keyword arguments.
.def(py::init<const std::string&, const std::string&, bool, bool, bool, const std::string&,
              const ingenuityml::preprocessing::FunctionTransformer::KwArgs&,
              const ingenuityml::preprocessing::FunctionTransformer::KwArgs&>(),
     py::arg("func") = "identity",
     py::arg("inverse_func") = "identity",
     py::arg("validate") = true,
     py::arg("accept_sparse") = false,
     py::arg("check_inverse") = true,
     py::arg("feature_names_out") = "",
     py::arg("kw_args") = ingenuityml::preprocessing::FunctionTransformer::KwArgs{},
     py::arg("inv_kw_args") = ingenuityml::preprocessing::FunctionTransformer::KwArgs{})
.def("accept_sparse", &ingenuityml::preprocessing::FunctionTransformer::accept_sparse)
.def("check_inverse", &ingenuityml::preprocessing::FunctionTransformer::check_inverse)
.def("set_feature_names_in", &ingenuityml::preprocessing::FunctionTransformer::set_feature_names_in)
.def("set_kw_args", &ingenuityml::preprocessing::FunctionTransformer::set_kw_args)
.def("set_inv_kw_args", &ingenuityml::preprocessing::FunctionTransformer::set_inv_kw_args)
.def("get_feature_names_out", &ingenuityml::preprocessing::FunctionTransformer::get_feature_names_out,
     py::arg("input_features") = std::vector<std::string>{})
.def("set_func", [](ingenuityml::preprocessing::FunctionTransformer& self, py::function func) {
    self.set_func([func](const Eigen::MatrixXd& X,
                         const ingenuityml::preprocessing::FunctionTransformer::KwArgs& kwargs) {
        py::dict py_kwargs;
        for (const auto& item : kwargs) {
            py_kwargs[py::str(item.first)] = item.second;
        }
        py::array_t<double> input({X.rows(), X.cols()});
        auto buffer = input.mutable_unchecked<2>();
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            for (Eigen::Index column = 0; column < X.cols(); ++column) {
                buffer(row, column) = X(row, column);
            }
        }
        py::object result = func(*py::make_tuple(input), **py_kwargs);
        auto output = result.cast<py::array_t<double>>();
        auto view = output.unchecked<2>();
        Eigen::MatrixXd matrix(view.shape(0), view.shape(1));
        for (py::ssize_t row = 0; row < view.shape(0); ++row) {
            for (py::ssize_t column = 0; column < view.shape(1); ++column) {
                matrix(row, column) = view(row, column);
            }
        }
        return matrix;
    });
})
.def("set_inverse_func", [](ingenuityml::preprocessing::FunctionTransformer& self, py::function func) {
    self.set_inverse_func([func](const Eigen::MatrixXd& X,
                                 const ingenuityml::preprocessing::FunctionTransformer::KwArgs& kwargs) {
        py::dict py_kwargs;
        for (const auto& item : kwargs) {
            py_kwargs[py::str(item.first)] = item.second;
        }
        py::array_t<double> input({X.rows(), X.cols()});
        auto buffer = input.mutable_unchecked<2>();
        for (Eigen::Index row = 0; row < X.rows(); ++row) {
            for (Eigen::Index column = 0; column < X.cols(); ++column) {
                buffer(row, column) = X(row, column);
            }
        }
        py::object result = func(*py::make_tuple(input), **py_kwargs);
        auto output = result.cast<py::array_t<double>>();
        auto view = output.unchecked<2>();
        Eigen::MatrixXd matrix(view.shape(0), view.shape(1));
        for (py::ssize_t row = 0; row < view.shape(0); ++row) {
            for (py::ssize_t column = 0; column < view.shape(1); ++column) {
                matrix(row, column) = view(row, column);
            }
        }
        return matrix;
    });
})
.def("set_feature_names_out_fn", [](ingenuityml::preprocessing::FunctionTransformer& self, py::function func) {
    self.set_feature_names_out_fn([func](const std::vector<std::string>& names) {
        return func(names).cast<std::vector<std::string>>();
    });
})

// SplineTransformer
// String knots ("uniform" / "quantile") use the first constructor. Array knots use
// the MatrixXd constructor or set_knot_positions. sample_weight of size 0 means None.
.def(py::init<int, int, bool, const std::string&, const std::string&, const std::string&, const std::string&, bool>(),
     py::arg("n_knots") = 5,
     py::arg("degree") = 3,
     py::arg("include_bias") = true,
     py::arg("knots") = "uniform",
     py::arg("extrapolation") = "constant",
     py::arg("order") = "C",
     py::arg("handle_missing") = "error",
     py::arg("sparse_output") = false)
.def(py::init<int, int, bool, const Eigen::MatrixXd&, const std::string&, const std::string&, const std::string&, bool>(),
     py::arg("n_knots"),
     py::arg("degree"),
     py::arg("include_bias"),
     py::arg("knot_positions"),
     py::arg("extrapolation") = "constant",
     py::arg("order") = "C",
     py::arg("handle_missing") = "error",
     py::arg("sparse_output") = false)
.def("set_knot_positions", &ingenuityml::preprocessing::SplineTransformer::set_knot_positions)
.def("order", &ingenuityml::preprocessing::SplineTransformer::order)
.def("sparse_output", &ingenuityml::preprocessing::SplineTransformer::sparse_output)
.def("output_dim", &ingenuityml::preprocessing::SplineTransformer::output_dim)
.def("knot_vectors", &ingenuityml::preprocessing::SplineTransformer::knot_vectors)
.def("fit",
     static_cast<ingenuityml::Estimator& (ingenuityml::preprocessing::SplineTransformer::*)(const Eigen::MatrixXd&, const Eigen::VectorXd&)>(
         &ingenuityml::preprocessing::SplineTransformer::fit),
     py::arg("X"), py::arg("y"))
.def("fit",
     static_cast<ingenuityml::Estimator& (ingenuityml::preprocessing::SplineTransformer::*)(
         const Eigen::MatrixXd&, const Eigen::VectorXd&, const Eigen::VectorXd&)>(
         &ingenuityml::preprocessing::SplineTransformer::fit),
     py::arg("X"), py::arg("y"), py::arg("sample_weight"))
.def("fit_transform",
     static_cast<Eigen::MatrixXd (ingenuityml::preprocessing::SplineTransformer::*)(const Eigen::MatrixXd&, const Eigen::VectorXd&)>(
         &ingenuityml::preprocessing::SplineTransformer::fit_transform),
     py::arg("X"), py::arg("y"))
.def("fit_transform",
     static_cast<Eigen::MatrixXd (ingenuityml::preprocessing::SplineTransformer::*)(
         const Eigen::MatrixXd&, const Eigen::VectorXd&, const Eigen::VectorXd&)>(
         &ingenuityml::preprocessing::SplineTransformer::fit_transform),
     py::arg("X"), py::arg("y"), py::arg("sample_weight"))

// KernelCenterer. fit stays a single overload, so the existing &fit binding still compiles.
.def("K_fit_rows", &ingenuityml::kernel_ridge::KernelCenterer::K_fit_rows)
.def("K_fit_all", &ingenuityml::kernel_ridge::KernelCenterer::K_fit_all)
