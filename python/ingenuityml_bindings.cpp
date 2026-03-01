#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <pybind11/functional.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <limits>
#include <sstream>
#include <unordered_map>

#include "ingenuityml/base.hpp"
#include "ingenuityml/kernel_ridge.hpp"
#include "ingenuityml/kernel_approximation.hpp"
#include "ingenuityml/sparse_coder.hpp"
#include "ingenuityml/datasets.hpp"
#include "ingenuityml/hdbscan.hpp"
#include "ingenuityml/text.hpp"
#include "ingenuityml/image.hpp"
#include "ingenuityml/target_encoder.hpp"
#include "ingenuityml/meta_wrappers.hpp"
#include "ingenuityml/random.hpp"
#include "ingenuityml/linear_model.hpp"
#include "ingenuityml/sgd_one_class.hpp"
#include "ingenuityml/neighbors.hpp"
#include "ingenuityml/nca.hpp"
#include "ingenuityml/tree.hpp"
#include "ingenuityml/metrics.hpp"
#include "ingenuityml/preprocessing.hpp"
#include "ingenuityml/model_selection.hpp"
#include "ingenuityml/naive_bayes.hpp"
#include "ingenuityml/kmeans.hpp"
#include "ingenuityml/pca.hpp"
#include "ingenuityml/dbscan.hpp"
#include "ingenuityml/truncated_svd.hpp"
#include "ingenuityml/decomposition_extended.hpp"
#include "ingenuityml/cross_decomposition.hpp"
#include "ingenuityml/lda.hpp"
#include "ingenuityml/agglomerative.hpp"
#include "ingenuityml/svm.hpp"
#include "ingenuityml/random_forest.hpp"
#include "ingenuityml/extra_trees.hpp"
#include "ingenuityml/random_trees_embedding.hpp"
#include "ingenuityml/gradient_boosting.hpp"
#include "ingenuityml/adaboost.hpp"
#include "ingenuityml/xgboost.hpp"
#include "ingenuityml/catboost.hpp"
#include "ingenuityml/pipeline.hpp"
#include "ingenuityml/compose.hpp"
#include "ingenuityml/neural_network.hpp"
#include "ingenuityml/feature_selection.hpp"
#include "ingenuityml/impute.hpp"
#include "ingenuityml/utils.hpp"
#include "ingenuityml/inspection.hpp"
#include "ingenuityml/ensemble_wrappers.hpp"
#include "ingenuityml/dummy.hpp"
#include "ingenuityml/covariance.hpp"
#include "ingenuityml/meta_estimators.hpp"
#include "ingenuityml/calibration.hpp"
#include "ingenuityml/isotonic.hpp"
#include "ingenuityml/discriminant_analysis.hpp"
#include "ingenuityml/naive_bayes_variants.hpp"
#include "ingenuityml/extratree.hpp"
#include "ingenuityml/outlier_detection.hpp"
#include "ingenuityml/mixture.hpp"
#include "ingenuityml/gaussian_process.hpp"
#include "ingenuityml/semi_supervised.hpp"
#include "ingenuityml/preprocessing_extended.hpp"
#include "ingenuityml/density_estimation.hpp"
#include "ingenuityml/random_projection.hpp"
#include "ingenuityml/cluster_extended.hpp"
#include "ingenuityml/manifold.hpp"

namespace py = pybind11;

static ingenuityml::Params params_from_kwargs(const py::kwargs& kwargs) {
    ingenuityml::Params params;
    for (auto item : kwargs) {
        params[py::cast<std::string>(item.first)] = py::str(item.second);
    }
    return params;
}

// Helper function to convert numpy arrays to Eigen matrices
template<typename T>
Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> numpy_to_eigen(py::array_t<T> arr) {
    py::buffer_info buf_info = arr.request();
    
    if (buf_info.ndim == 1) {
        // Convert 1D array to column vector
        return Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>(
            static_cast<T*>(buf_info.ptr), buf_info.shape[0]).transpose();
    } else if (buf_info.ndim == 2) {
        // Convert 2D array to matrix
        return Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>(
            static_cast<T*>(buf_info.ptr), buf_info.shape[0], buf_info.shape[1]);
    } else {
        throw std::runtime_error("Number of dimensions must be 1 or 2");
    }
}

// Helper function to convert Eigen matrices to numpy arrays
template<typename T>
py::array_t<T> eigen_to_numpy(const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>& mat) {
    // Create numpy array with proper shape (rows, cols)
    py::array_t<T> result({mat.rows(), mat.cols()});
    py::buffer_info buf_info = result.request();
    T* ptr = static_cast<T*>(buf_info.ptr);
    
    // Copy data row by row to ensure correct layout
    for (int i = 0; i < mat.rows(); ++i) {
        for (int j = 0; j < mat.cols(); ++j) {
            ptr[i * mat.cols() + j] = mat(i, j);
        }
    }
    
    return result;
}

namespace {

py::object newsgroup_token_pattern() {
    return py::module_::import("re").attr("compile")("(?u)\\b\\w\\w+\\b");
}

void count_document_tokens(py::handle document, py::handle pattern, std::unordered_map<std::string, int>& vocabulary,
                           bool fixed, std::vector<std::pair<int, int>>& row) {
    const py::list tokens = pattern.attr("findall")(document.attr("lower")());
    std::unordered_map<int, int> counts;
    for (py::handle token : tokens) {
        const std::string term = py::cast<std::string>(token);
        int feature = -1;
        const auto found = vocabulary.find(term);
        if (found == vocabulary.end()) {
            if (fixed) {
                continue;
            }
            feature = static_cast<int>(vocabulary.size());
            vocabulary.emplace(term, feature);
        } else {
            feature = found->second;
        }
        counts[feature] += 1;
    }
    row.reserve(counts.size());
    for (const auto& entry : counts) {
        row.emplace_back(entry.first, entry.second);
    }
}

py::list decode_latin1(const std::vector<std::string>& documents) {
    py::list decoded;
    for (const std::string& bytes : documents) {
        decoded.append(py::bytes(bytes).attr("decode")("latin1"));
    }
    return decoded;
}

py::object counts_to_csr(const std::vector<std::vector<std::pair<int, int>>>& rows, int n_features, bool normalize) {
    int nnz = 0;
    for (const auto& row : rows) {
        nnz += static_cast<int>(row.size());
    }
    py::array_t<int> indices(static_cast<py::ssize_t>(nnz));
    py::array_t<int> indptr(static_cast<py::ssize_t>(rows.size() + 1));
    int* index_data = indices.mutable_data();
    int* pointer_data = indptr.mutable_data();
    pointer_data[0] = 0;
    std::vector<int> counts(static_cast<size_t>(nnz));
    int cursor = 0;
    for (size_t row = 0; row < rows.size(); ++row) {
        for (const auto& entry : rows[row]) {
            index_data[cursor] = entry.first;
            counts[static_cast<size_t>(cursor)] = entry.second;
            ++cursor;
        }
        pointer_data[row + 1] = cursor;
    }
    py::object values;
    if (normalize) {
        py::array_t<double> data(static_cast<py::ssize_t>(nnz));
        double* stored = data.mutable_data();
        for (int index = 0; index < nnz; ++index) {
            stored[index] = static_cast<double>(static_cast<std::int16_t>(counts[static_cast<size_t>(index)]));
        }
        for (size_t row = 0; row < rows.size(); ++row) {
            double sum_of_squares = 0.0;
            for (int index = pointer_data[row]; index < pointer_data[row + 1]; ++index) {
                sum_of_squares += stored[index] * stored[index];
            }
            if (sum_of_squares == 0.0) {
                continue;
            }
            const double norm = std::sqrt(sum_of_squares);
            for (int index = pointer_data[row]; index < pointer_data[row + 1]; ++index) {
                stored[index] /= norm;
            }
        }
        values = std::move(data);
    } else {
        py::array_t<std::int16_t> data(static_cast<py::ssize_t>(nnz));
        std::int16_t* stored = data.mutable_data();
        for (int index = 0; index < nnz; ++index) {
            stored[index] = static_cast<std::int16_t>(counts[static_cast<size_t>(index)]);
        }
        values = std::move(data);
    }
    py::module_ sparse = py::module_::import("scipy.sparse");
    return sparse.attr("csr_matrix")(py::make_tuple(values, indices, indptr),
                                     py::arg("shape") = py::make_tuple(rows.size(), n_features));
}

} // namespace

template <typename Model>
Model* fit_with_sample_weight(Model& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y,
                              py::object sample_weight) {
    if (sample_weight.is_none()) {
        self.fit(X, y);
    } else {
        self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
    }
    return &self;
}

PYBIND11_MODULE(ingenuityml, m) {
    m.doc() = "IngenuityML: High-performance C++ machine learning library";
    
    // Bind base classes
    py::class_<ingenuityml::Estimator>(m, "Estimator");
    py::class_<ingenuityml::Predictor>(m, "Predictor");
    py::class_<ingenuityml::Classifier, ingenuityml::Predictor>(m, "Classifier");
    py::class_<ingenuityml::Regressor, ingenuityml::Predictor>(m, "Regressor");
    py::class_<ingenuityml::Transformer>(m, "Transformer");
    
    // Bind parameter types
    py::class_<ingenuityml::Params>(m, "Params")
        .def(py::init<>())
        .def("__getitem__", [](const ingenuityml::Params& p, const std::string& key) {
            auto it = p.find(key);
            if (it != p.end()) return it->second;
            throw std::runtime_error("Key not found");
        })
        .def("__setitem__", [](ingenuityml::Params& p, const std::string& key, const std::string& value) {
            p[key] = value;
        });
    
    py::module_ datasets_module = m.def_submodule("datasets", "Bundled datasets and toy generators");
    auto bind_table = [](auto loader) {
        return [loader]() {
            auto result = loader();
            return py::make_tuple(result.first, result.second);
        };
    };
    datasets_module.def("load_iris", bind_table(ingenuityml::datasets::load_iris));
    datasets_module.def("load_wine", bind_table(ingenuityml::datasets::load_wine));
    datasets_module.def("load_breast_cancer", bind_table(ingenuityml::datasets::load_breast_cancer));
    datasets_module.def("load_diabetes", bind_table(ingenuityml::datasets::load_diabetes));
    datasets_module.def("load_digits", bind_table(ingenuityml::datasets::load_digits));
    datasets_module.def("load_linnerud", bind_table(ingenuityml::datasets::load_linnerud));
    datasets_module.def("make_circles", [](int n_samples, double factor) {
        auto result = ingenuityml::datasets::make_circles(n_samples, factor);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("factor") = 0.8);
    datasets_module.def("make_moons", [](int n_samples) {
        auto result = ingenuityml::datasets::make_moons(n_samples);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100);
    datasets_module.def("make_blobs", [](int n_samples, int n_features, int centers, double cluster_std,
                                         double center_min, double center_max, bool shuffle, int random_state) {
        auto result = ingenuityml::datasets::make_blobs(n_samples, n_features, centers, cluster_std, center_min,
                                                        center_max, shuffle, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("n_features") = 2, py::arg("centers") = 3, py::arg("cluster_std") = 1.0,
       py::arg("center_min") = -10.0, py::arg("center_max") = 10.0, py::arg("shuffle") = true,
       py::arg("random_state") = 0);
    datasets_module.def("make_friedman1", [](int n_samples, int n_features, double noise, int random_state) {
        auto result = ingenuityml::datasets::make_friedman1(n_samples, n_features, noise, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("n_features") = 10, py::arg("noise") = 0.0, py::arg("random_state") = 0);
    datasets_module.def("make_friedman2", [](int n_samples, double noise, int random_state) {
        auto result = ingenuityml::datasets::make_friedman2(n_samples, noise, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("noise") = 0.0, py::arg("random_state") = 0);
    datasets_module.def("make_friedman3", [](int n_samples, double noise, int random_state) {
        auto result = ingenuityml::datasets::make_friedman3(n_samples, noise, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("noise") = 0.0, py::arg("random_state") = 0);
    datasets_module.def("make_hastie_10_2", [](int n_samples, int random_state) {
        auto result = ingenuityml::datasets::make_hastie_10_2(n_samples, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 12000, py::arg("random_state") = 0);
    datasets_module.def("make_sparse_uncorrelated", [](int n_samples, int n_features, int random_state) {
        auto result = ingenuityml::datasets::make_sparse_uncorrelated(n_samples, n_features, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("n_features") = 10, py::arg("random_state") = 0);
    datasets_module.def("make_swiss_roll", [](int n_samples, double noise, int random_state) {
        auto result = ingenuityml::datasets::make_swiss_roll(n_samples, noise, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("noise") = 0.0, py::arg("random_state") = 0);
    datasets_module.def("make_s_curve", [](int n_samples, double noise, int random_state) {
        auto result = ingenuityml::datasets::make_s_curve(n_samples, noise, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("noise") = 0.0, py::arg("random_state") = 0);
    datasets_module.def("make_gaussian_quantiles", [](int n_samples, int n_features, int n_classes, double cov,
                                                      bool shuffle, int random_state) {
        auto result = ingenuityml::datasets::make_gaussian_quantiles(n_samples, n_features, n_classes, cov, shuffle,
                                                                     random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("n_features") = 2, py::arg("n_classes") = 3, py::arg("cov") = 1.0,
       py::arg("shuffle") = true, py::arg("random_state") = 0);
    datasets_module.def("make_regression", [](int n_samples, int n_features, int n_informative, int n_targets,
                                              double bias, double noise, bool shuffle, int random_state) {
        auto result = ingenuityml::datasets::make_regression(n_samples, n_features, n_informative, n_targets, bias,
                                                             noise, shuffle, random_state);
        py::object response = result.second.cols() == 1 ? py::cast(ingenuityml::VectorXd(result.second.col(0)))
                                                        : py::cast(result.second);
        return py::make_tuple(result.first, response);
    }, py::arg("n_samples") = 100, py::arg("n_features") = 100, py::arg("n_informative") = 10,
       py::arg("n_targets") = 1, py::arg("bias") = 0.0, py::arg("noise") = 0.0, py::arg("shuffle") = true,
       py::arg("random_state") = 0);
    datasets_module.def("make_low_rank_matrix", [](int n_samples, int n_features, int effective_rank, double tail_strength,
                                                   int random_state) {
        return ingenuityml::datasets::make_low_rank_matrix(n_samples, n_features, effective_rank, tail_strength,
                                                           random_state);
    }, py::arg("n_samples") = 100, py::arg("n_features") = 100, py::arg("effective_rank") = 10,
       py::arg("tail_strength") = 0.5, py::arg("random_state") = 0);
    datasets_module.def("make_classification", [](int n_samples, int n_features, int n_informative, int n_redundant,
                                                  int n_repeated, int n_classes, int n_clusters_per_class, double flip_y,
                                                  double class_sep, bool hypercube, double shift, double scale, bool shuffle,
                                                  int random_state) {
        auto result = ingenuityml::datasets::make_classification(
            n_samples, n_features, n_informative, n_redundant, n_repeated, n_classes, n_clusters_per_class, flip_y,
            class_sep, hypercube, shift, scale, shuffle, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("n_features") = 20, py::arg("n_informative") = 2,
       py::arg("n_redundant") = 2, py::arg("n_repeated") = 0, py::arg("n_classes") = 2,
       py::arg("n_clusters_per_class") = 2, py::arg("flip_y") = 0.01, py::arg("class_sep") = 1.0,
       py::arg("hypercube") = true, py::arg("shift") = 0.0, py::arg("scale") = 1.0, py::arg("shuffle") = true,
       py::arg("random_state") = 0);
    datasets_module.def("make_biclusters", [](int n_rows, int n_cols, int n_clusters, double noise, double minval,
                                              double maxval, bool shuffle, int random_state) {
        auto result = ingenuityml::datasets::make_biclusters(n_rows, n_cols, n_clusters, noise, minval, maxval, shuffle,
                                                             random_state);
        return py::make_tuple(std::get<0>(result), std::get<1>(result), std::get<2>(result));
    }, py::arg("n_rows"), py::arg("n_cols"), py::arg("n_clusters"), py::arg("noise") = 0.0, py::arg("minval") = 10.0,
       py::arg("maxval") = 100.0, py::arg("shuffle") = true, py::arg("random_state") = 0);
    datasets_module.def("make_checkerboard", [](int n_rows, int n_cols, int n_clusters, double noise, double minval,
                                                double maxval, bool shuffle, int random_state) {
        auto result = ingenuityml::datasets::make_checkerboard(n_rows, n_cols, n_clusters, noise, minval, maxval,
                                                               shuffle, random_state);
        return py::make_tuple(std::get<0>(result), std::get<1>(result), std::get<2>(result));
    },        py::arg("n_rows"), py::arg("n_cols"), py::arg("n_clusters"), py::arg("noise") = 0.0, py::arg("minval") = 10.0,
       py::arg("maxval") = 100.0, py::arg("shuffle") = true, py::arg("random_state") = 0);
    datasets_module.def("make_multilabel_classification", [](int n_samples, int n_features, int n_classes, double n_labels,
                                                             double length, bool allow_unlabeled, int random_state) {
        auto result = ingenuityml::datasets::make_multilabel_classification(
            n_samples, n_features, n_classes, n_labels, length, allow_unlabeled, random_state);
        return py::make_tuple(result.first, result.second);
    }, py::arg("n_samples") = 100, py::arg("n_features") = 20, py::arg("n_classes") = 5, py::arg("n_labels") = 2.0,
       py::arg("length") = 50.0, py::arg("allow_unlabeled") = true, py::arg("random_state") = 0);
    datasets_module.def("make_spd_matrix", [](int n_dim, int random_state) {
        return ingenuityml::datasets::make_spd_matrix(n_dim, random_state);
    }, py::arg("n_dim"), py::arg("random_state") = 0);
    datasets_module.def("make_sparse_spd_matrix", [](int n_dim, double alpha, bool norm_diag, double smallest_coef,
                                                     double largest_coef, int random_state) {
        return ingenuityml::datasets::make_sparse_spd_matrix(n_dim, alpha, norm_diag, smallest_coef, largest_coef,
                                                             random_state);
    }, py::arg("n_dim") = 1, py::arg("alpha") = 0.95, py::arg("norm_diag") = false, py::arg("smallest_coef") = 0.1,
       py::arg("largest_coef") = 0.9, py::arg("random_state") = 0);
    auto zero_based_mode = [](const py::object& value) {
        if (py::isinstance<py::bool_>(value)) {
            return value.cast<bool>() ? std::string("true") : std::string("false");
        }
        return value.cast<std::string>();
    };
    auto pack_svmlight = [](const ingenuityml::datasets::SvmLightData& data) -> py::object {
        py::object target = data.is_multilabel ? py::cast(data.multilabel) : py::cast(data.target);
        if (data.has_query) {
            return py::make_tuple(data.features, target, data.query);
        }
        return py::make_tuple(data.features, target);
    };
    datasets_module.def("load_svmlight_file", [=](const std::string& path, py::object n_features, bool multilabel,
                                                  py::object zero_based, bool query_id, long long offset, long long length) {
        const int width = n_features.is_none() ? -1 : n_features.cast<int>();
        auto loaded = ingenuityml::datasets::load_svmlight_files({path}, width, multilabel, zero_based_mode(zero_based),
                                                                  query_id, offset, length);
        return pack_svmlight(loaded.front());
    }, py::arg("f"), py::arg("n_features") = py::none(), py::arg("multilabel") = false,
       py::arg("zero_based") = "auto", py::arg("query_id") = false, py::arg("offset") = 0, py::arg("length") = -1);
    datasets_module.def("load_svmlight_files", [=](const std::vector<std::string>& paths, py::object n_features,
                                                   bool multilabel, py::object zero_based, bool query_id, long long offset,
                                                   long long length) {
        const int width = n_features.is_none() ? -1 : n_features.cast<int>();
        auto loaded = ingenuityml::datasets::load_svmlight_files(paths, width, multilabel, zero_based_mode(zero_based),
                                                                  query_id, offset, length);
        py::list result;
        for (const auto& data : loaded) {
            py::tuple packed = pack_svmlight(data);
            for (py::handle item : packed) {
                result.append(item);
            }
        }
        return result;
    }, py::arg("files"), py::arg("n_features") = py::none(), py::arg("multilabel") = false,
       py::arg("zero_based") = "auto", py::arg("query_id") = false, py::arg("offset") = 0, py::arg("length") = -1);
    datasets_module.def("dump_svmlight_file", [](const ingenuityml::MatrixXd& features, py::object target, const std::string& path,
                                                 bool zero_based, const std::string& comment, py::object query,
                                                 bool multilabel) {
        ingenuityml::MatrixXd labels;
        if (py::isinstance<py::array>(target) && target.cast<py::array>().ndim() == 1) {
            labels = target.cast<ingenuityml::VectorXd>();
        } else {
            labels = target.cast<ingenuityml::MatrixXd>();
        }
        if (!query.is_none()) {
            ingenuityml::VectorXd query_id = query.cast<ingenuityml::VectorXd>();
            ingenuityml::datasets::dump_svmlight_file(features, labels, path, zero_based, comment, &query_id, multilabel);
            return;
        }
        ingenuityml::datasets::dump_svmlight_file(features, labels, path, zero_based, comment, nullptr, multilabel);
    }, py::arg("X"), py::arg("y"), py::arg("f"), py::arg("zero_based") = true, py::arg("comment") = "",
       py::arg("query_id") = py::none(), py::arg("multilabel") = false);
    datasets_module.def("get_data_home", [](py::object data_home) {
        if (data_home.is_none()) {
            return ingenuityml::datasets::get_data_home(nullptr);
        }
        const std::string path = data_home.cast<std::string>();
        return ingenuityml::datasets::get_data_home(&path);
    }, py::arg("data_home") = py::none());
    datasets_module.def("fetch_file", [](const std::string& url, py::object folder, py::object local_filename, py::object sha256,
                                         int n_retries, double delay) {
        const std::string folder_text = folder.is_none() ? std::string() : folder.cast<std::string>();
        const std::string filename_text = local_filename.is_none() ? std::string() : local_filename.cast<std::string>();
        const std::string checksum_text = sha256.is_none() ? std::string() : sha256.cast<std::string>();
        return ingenuityml::datasets::fetch_file(url, folder.is_none() ? nullptr : &folder_text,
                                                 local_filename.is_none() ? nullptr : &filename_text,
                                                 sha256.is_none() ? nullptr : &checksum_text, n_retries, delay);
    }, py::arg("url"), py::arg("folder") = py::none(), py::arg("local_filename") = py::none(),
       py::arg("sha256") = py::none(), py::arg("n_retries") = 3, py::arg("delay") = 1.0);
    datasets_module.def("fetch_california_housing", [](py::object data_home, bool download_if_missing, bool return_X_y,
                                                       int n_retries, double delay) -> py::object {
        const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
        auto housing = ingenuityml::datasets::fetch_california_housing(data_home.is_none() ? nullptr : &home,
                                                                       download_if_missing, n_retries, delay);
        if (return_X_y) {
            return py::make_tuple(housing.data, housing.target);
        }
        py::dict result;
        result["data"] = housing.data;
        result["target"] = housing.target;
        result["feature_names"] = housing.feature_names;
        result["target_names"] = housing.target_names;
        return result;
    }, py::arg("data_home") = py::none(), py::arg("download_if_missing") = true, py::arg("return_X_y") = false,
       py::arg("n_retries") = 3, py::arg("delay") = 1.0);
    datasets_module.def("fetch_olivetti_faces", [](py::object data_home, bool shuffle, int random_state,
                                                   bool download_if_missing, bool return_X_y, int n_retries,
                                                   double delay) -> py::object {
        const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
        auto faces = ingenuityml::datasets::fetch_olivetti_faces(data_home.is_none() ? nullptr : &home, shuffle,
                                                                 random_state, download_if_missing, n_retries, delay);
        py::array_t<float> data({faces.n_samples, 4096});
        py::array_t<float> images({faces.n_samples, 64, 64});
        py::array_t<int> target(faces.n_samples);
        std::copy(faces.data.begin(), faces.data.end(), data.mutable_data());
        std::copy(faces.images.begin(), faces.images.end(), images.mutable_data());
        std::copy(faces.target.begin(), faces.target.end(), target.mutable_data());
        if (return_X_y) {
            return py::make_tuple(data, target);
        }
        py::dict result;
        result["data"] = data;
        result["images"] = images;
        result["target"] = target;
        return result;
    }, py::arg("data_home") = py::none(), py::arg("shuffle") = false, py::arg("random_state") = 0,
       py::arg("download_if_missing") = true, py::arg("return_X_y") = false, py::arg("n_retries") = 3,
       py::arg("delay") = 1.0);
    datasets_module.def("fetch_20newsgroups", [](py::object data_home, const std::string& subset, py::object categories,
                                                 bool shuffle, int random_state, py::object remove,
                                                 bool download_if_missing, bool return_X_y, int n_retries,
                                                 double delay) -> py::object {
        const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
        const std::vector<std::string> category_list =
            categories.is_none() ? std::vector<std::string>() : categories.cast<std::vector<std::string>>();
        const std::vector<std::string> remove_list =
            remove.is_none() ? std::vector<std::string>() : remove.cast<std::vector<std::string>>();
        auto news = ingenuityml::datasets::fetch_20newsgroups(
            data_home.is_none() ? nullptr : &home, subset, categories.is_none() ? nullptr : &category_list, shuffle,
            random_state, remove_list, download_if_missing, n_retries, delay);
        py::list data;
        for (const std::string& bytes : news.data) {
            data.append(py::bytes(bytes).attr("decode")("latin1"));
        }
        if (return_X_y) {
            return py::make_tuple(data, news.target);
        }
        py::dict result;
        result["data"] = data;
        result["target"] = news.target;
        result["filenames"] = news.filenames;
        result["target_names"] = news.target_names;
        result["DESCR"] = std::string("20 newsgroups by date, train and test.");
        return result;
    }, py::arg("data_home") = py::none(), py::arg("subset") = "train", py::arg("categories") = py::none(),
       py::arg("shuffle") = true, py::arg("random_state") = 42, py::arg("remove") = py::tuple(),
       py::arg("download_if_missing") = true, py::arg("return_X_y") = false, py::arg("n_retries") = 3,
       py::arg("delay") = 1.0);
    datasets_module.def(
        "fetch_20newsgroups_vectorized",
        [](const std::string& subset, py::object remove, py::object data_home, bool download_if_missing, bool return_X_y,
           bool normalize, bool as_frame, int n_retries, double delay) -> py::object {
            if (subset != "train" && subset != "test" && subset != "all") {
                throw std::invalid_argument("subset must be 'train', 'test', or 'all'");
            }
            if (as_frame) {
                throw std::invalid_argument("as_frame is not supported");
            }
            const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
            const std::vector<std::string> remove_list =
                remove.is_none() ? std::vector<std::string>() : remove.cast<std::vector<std::string>>();
            const auto load_split = [&](const char* split) {
                return ingenuityml::datasets::fetch_20newsgroups(data_home.is_none() ? nullptr : &home, split, nullptr,
                                                                 true, 12, remove_list, download_if_missing, n_retries,
                                                                 delay);
            };
            const auto train_news = load_split("train");
            const auto test_news = load_split("test");
            const py::list train_documents = decode_latin1(train_news.data);
            const py::list test_documents = decode_latin1(test_news.data);
            const py::object pattern = newsgroup_token_pattern();
            std::unordered_map<std::string, int> insertion_order;
            std::vector<std::vector<std::pair<int, int>>> train_rows(static_cast<size_t>(py::len(train_documents)));
            for (py::ssize_t index = 0; index < py::len(train_documents); ++index) {
                count_document_tokens(train_documents[index], pattern, insertion_order, false, train_rows[static_cast<size_t>(index)]);
            }
            if (insertion_order.empty()) {
                throw std::invalid_argument("empty vocabulary; perhaps the documents only contain stop words");
            }
            std::vector<std::pair<std::string, int>> ordered(insertion_order.begin(), insertion_order.end());
            std::sort(ordered.begin(), ordered.end(),
                      [](const std::pair<std::string, int>& left, const std::pair<std::string, int>& right) {
                          return left.first < right.first;
                      });
            std::vector<int> remap(ordered.size());
            std::unordered_map<std::string, int> vocabulary;
            std::vector<std::string> feature_names;
            feature_names.reserve(ordered.size());
            vocabulary.reserve(ordered.size());
            for (size_t index = 0; index < ordered.size(); ++index) {
                remap[static_cast<size_t>(ordered[index].second)] = static_cast<int>(index);
                feature_names.push_back(ordered[index].first);
                vocabulary.emplace(ordered[index].first, static_cast<int>(index));
            }
            for (auto& row : train_rows) {
                for (auto& entry : row) {
                    entry.first = remap[static_cast<size_t>(entry.first)];
                }
                std::sort(row.begin(), row.end());
            }
            std::vector<std::vector<std::pair<int, int>>> test_rows(static_cast<size_t>(py::len(test_documents)));
            for (py::ssize_t index = 0; index < py::len(test_documents); ++index) {
                count_document_tokens(test_documents[index], pattern, vocabulary, true, test_rows[static_cast<size_t>(index)]);
                std::sort(test_rows[static_cast<size_t>(index)].begin(), test_rows[static_cast<size_t>(index)].end());
            }
            const int n_features = static_cast<int>(feature_names.size());
            py::object data;
            std::vector<int> target;
            if (subset == "train") {
                data = counts_to_csr(train_rows, n_features, normalize);
                target = train_news.target;
            } else if (subset == "test") {
                data = counts_to_csr(test_rows, n_features, normalize);
                target = test_news.target;
            } else {
                train_rows.insert(train_rows.end(), test_rows.begin(), test_rows.end());
                data = counts_to_csr(train_rows, n_features, normalize);
                target = train_news.target;
                target.insert(target.end(), test_news.target.begin(), test_news.target.end());
            }
            py::array_t<int> labels(static_cast<py::ssize_t>(target.size()));
            std::copy(target.begin(), target.end(), labels.mutable_data());
            if (return_X_y) {
                return py::make_tuple(data, labels);
            }
            py::dict result;
            result["data"] = data;
            result["target"] = labels;
            result["target_names"] = train_news.target_names;
            result["feature_names"] = feature_names;
            result["frame"] = py::none();
            result["DESCR"] = std::string("20 newsgroups vectorized with a word count vocabulary.");
            return result;
        },
        py::arg("subset") = "train", py::arg("remove") = py::tuple(), py::arg("data_home") = py::none(),
        py::arg("download_if_missing") = true, py::arg("return_X_y") = false, py::arg("normalize") = true,
        py::arg("as_frame") = false, py::arg("n_retries") = 3, py::arg("delay") = 1.0);
    datasets_module.def("fetch_covtype", [](py::object data_home, bool download_if_missing, bool shuffle, int random_state,
                                            bool return_X_y, int n_retries, double delay) -> py::object {
        const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
        auto cover = ingenuityml::datasets::fetch_covtype(data_home.is_none() ? nullptr : &home, download_if_missing,
                                                          shuffle, random_state, n_retries, delay);
        py::array_t<int> target(static_cast<py::ssize_t>(cover.target.size()));
        std::copy(cover.target.begin(), cover.target.end(), target.mutable_data());
        if (return_X_y) {
            return py::make_tuple(cover.data, target);
        }
        py::dict result;
        result["data"] = cover.data;
        result["target"] = target;
        result["feature_names"] = cover.feature_names;
        result["target_names"] = cover.target_names;
        return result;
    }, py::arg("data_home") = py::none(), py::arg("download_if_missing") = true, py::arg("shuffle") = false,
       py::arg("random_state") = 0, py::arg("return_X_y") = false, py::arg("n_retries") = 3, py::arg("delay") = 1.0);
    datasets_module.def("fetch_species_distributions", [](py::object data_home, bool download_if_missing, int n_retries,
                                                         double delay) {
        const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
        auto species = ingenuityml::datasets::fetch_species_distributions(data_home.is_none() ? nullptr : &home,
                                                                          download_if_missing, n_retries, delay);
        const auto pack_species = [](const std::vector<ingenuityml::datasets::SpeciesPoint>& points) {
            py::module_ numpy = py::module_::import("numpy");
            py::array values = numpy.attr("zeros")(static_cast<py::ssize_t>(points.size()), py::dtype("S22"));
            auto info = values.request();
            auto* destination = static_cast<char*>(info.ptr);
            for (size_t index = 0; index < points.size(); ++index) {
                std::copy_n(points[index].species.begin(), 22, destination + index * 22);
            }
            return values;
        };
        const auto pack_axis = [](const std::vector<ingenuityml::datasets::SpeciesPoint>& points, bool latitude) {
            py::array_t<float> values(static_cast<py::ssize_t>(points.size()));
            float* data = values.mutable_data();
            for (size_t index = 0; index < points.size(); ++index) {
                data[index] = latitude ? points[index].latitude : points[index].longitude;
            }
            return values;
        };
        py::array_t<std::int16_t> coverages({species.n_coverages, species.ny, species.nx});
        std::copy(species.coverages.begin(), species.coverages.end(), coverages.mutable_data());
        py::dict result;
        result["coverages"] = coverages;
        result["train_species"] = pack_species(species.train);
        result["train_longitude"] = pack_axis(species.train, false);
        result["train_latitude"] = pack_axis(species.train, true);
        result["test_species"] = pack_species(species.test);
        result["test_longitude"] = pack_axis(species.test, false);
        result["test_latitude"] = pack_axis(species.test, true);
        result["Nx"] = species.nx;
        result["Ny"] = species.ny;
        result["x_left_lower_corner"] = species.x_left_lower_corner;
        result["y_left_lower_corner"] = species.y_left_lower_corner;
        result["grid_size"] = species.grid_size;
        return result;
    }, py::arg("data_home") = py::none(), py::arg("download_if_missing") = true, py::arg("n_retries") = 3,
       py::arg("delay") = 1.0);
    datasets_module.def(
        "fetch_kddcup99",
        [](py::object data_home, py::object subset, bool shuffle, int random_state, bool percent10, bool download_if_missing,
           bool return_X_y, int n_retries, double delay) -> py::object {
            const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
            const std::string subset_name = subset.is_none() ? std::string() : subset.cast<std::string>();
            auto table = ingenuityml::datasets::fetch_kddcup99(data_home.is_none() ? nullptr : &home, subset_name, shuffle,
                                                               random_state, percent10, download_if_missing, n_retries, delay);
            py::module_ numpy = py::module_::import("numpy");
            const auto as_column = [&numpy](const ingenuityml::datasets::KddColumn& column) {
                if (column.kind == ingenuityml::datasets::KddKind::Integer) {
                    py::array_t<std::int64_t> values(static_cast<py::ssize_t>(column.integers.size()));
                    std::copy(column.integers.begin(), column.integers.end(), values.mutable_data());
                    return py::reinterpret_steal<py::object>(values.release());
                }
                if (column.kind == ingenuityml::datasets::KddKind::Real) {
                    py::array_t<double> values(static_cast<py::ssize_t>(column.reals.size()));
                    std::copy(column.reals.begin(), column.reals.end(), values.mutable_data());
                    return py::reinterpret_steal<py::object>(values.release());
                }
                py::list values;
                for (const std::string& text : column.text) {
                    values.append(py::bytes(text));
                }
                return py::reinterpret_steal<py::object>(numpy.attr("array")(values, py::dtype("object")).release());
            };
            const py::ssize_t rows = table.target.kind == ingenuityml::datasets::KddKind::Text
                                         ? static_cast<py::ssize_t>(table.target.text.size())
                                         : static_cast<py::ssize_t>(table.target.integers.size());
            const py::ssize_t columns = static_cast<py::ssize_t>(table.features.size());
            py::object data = numpy.attr("empty")(py::make_tuple(rows, columns), py::dtype("object"));
            for (py::ssize_t column = 0; column < columns; ++column) {
                data.attr("__setitem__")(py::make_tuple(py::ellipsis(), column), as_column(table.features[static_cast<size_t>(column)]));
            }
            py::object target = as_column(table.target);
            if (return_X_y) {
                return py::make_tuple(data, target);
            }
            std::vector<std::string> feature_names;
            feature_names.reserve(table.features.size());
            for (const auto& feature : table.features) {
                feature_names.push_back(feature.name);
            }
            py::dict result;
            result["data"] = data;
            result["target"] = target;
            result["feature_names"] = feature_names;
            result["target_names"] = std::vector<std::string>{table.target.name};
            return result;
        },
        py::arg("data_home") = py::none(), py::arg("subset") = py::none(), py::arg("shuffle") = false,
        py::arg("random_state") = 0, py::arg("percent10") = true, py::arg("download_if_missing") = true,
        py::arg("return_X_y") = false, py::arg("n_retries") = 3, py::arg("delay") = 1.0);
    datasets_module.def(
        "fetch_rcv1",
        [](py::object data_home, const std::string& subset, bool shuffle, int random_state, bool download_if_missing,
           bool return_X_y, int n_retries, double delay) -> py::object {
            const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
            auto rcv1 = ingenuityml::datasets::fetch_rcv1(data_home.is_none() ? nullptr : &home, subset, shuffle,
                                                          random_state, download_if_missing, n_retries, delay);
            py::module_ sparse = py::module_::import("scipy.sparse");
            const auto csr = [&sparse](py::object values, py::object column_index, py::object pointers, int rows, int columns) {
                return sparse.attr("csr_matrix")(py::make_tuple(values, column_index, pointers),
                                                 py::arg("shape") = py::make_tuple(rows, columns));
            };
            py::array_t<double> data(static_cast<py::ssize_t>(rcv1.data.size()));
            py::array_t<int> indices(static_cast<py::ssize_t>(rcv1.indices.size()));
            py::array_t<int> indptr(static_cast<py::ssize_t>(rcv1.indptr.size()));
            std::copy(rcv1.data.begin(), rcv1.data.end(), data.mutable_data());
            std::copy(rcv1.indices.begin(), rcv1.indices.end(), indices.mutable_data());
            std::copy(rcv1.indptr.begin(), rcv1.indptr.end(), indptr.mutable_data());
            py::array_t<std::uint8_t> target_data(static_cast<py::ssize_t>(rcv1.target_data.size()));
            py::array_t<int> target_indices(static_cast<py::ssize_t>(rcv1.target_indices.size()));
            py::array_t<int> target_indptr(static_cast<py::ssize_t>(rcv1.target_indptr.size()));
            std::copy(rcv1.target_data.begin(), rcv1.target_data.end(), target_data.mutable_data());
            std::copy(rcv1.target_indices.begin(), rcv1.target_indices.end(), target_indices.mutable_data());
            std::copy(rcv1.target_indptr.begin(), rcv1.target_indptr.end(), target_indptr.mutable_data());
            py::object features = csr(data, indices, indptr, rcv1.rows, rcv1.n_features);
            py::object target = csr(target_data, target_indices, target_indptr, rcv1.rows, rcv1.n_categories);
            py::array_t<std::uint32_t> sample_id(static_cast<py::ssize_t>(rcv1.sample_id.size()));
            std::copy(rcv1.sample_id.begin(), rcv1.sample_id.end(), sample_id.mutable_data());
            if (return_X_y) {
                return py::make_tuple(features, target);
            }
            py::dict result;
            result["data"] = features;
            result["target"] = target;
            result["sample_id"] = sample_id;
            result["target_names"] = rcv1.target_names;
            return result;
        },
        py::arg("data_home") = py::none(), py::arg("subset") = "all", py::arg("shuffle") = false, py::arg("random_state") = 0,
        py::arg("download_if_missing") = true, py::arg("return_X_y") = false, py::arg("n_retries") = 3, py::arg("delay") = 1.0);
    const auto load_lfw_images = [](const std::vector<std::string>& paths, py::object slice_spec, py::object resize,
                                    bool color) {
        int height_start = 70;
        int height_stop = 195;
        int width_start = 78;
        int width_stop = 172;
        int height_step = 1;
        int width_step = 1;
        if (!slice_spec.is_none()) {
            const py::tuple parts = slice_spec.cast<py::tuple>();
            const auto read_slice = [](py::handle part, int& start, int& stop, int& step) {
                const py::object slice_start = part.attr("start");
                const py::object slice_stop = part.attr("stop");
                const py::object slice_step = part.attr("step");
                if (!slice_start.is_none()) {
                    start = slice_start.cast<int>();
                }
                if (!slice_stop.is_none()) {
                    stop = slice_stop.cast<int>();
                }
                if (!slice_step.is_none()) {
                    step = slice_step.cast<int>();
                }
            };
            read_slice(parts[0], height_start, height_stop, height_step);
            read_slice(parts[1], width_start, width_stop, width_step);
        }
        int height = (height_stop - height_start) / height_step;
        int width = (width_stop - width_start) / width_step;
        if (!resize.is_none()) {
            const double scale = resize.cast<double>();
            height = static_cast<int>(scale * static_cast<double>(height));
            width = static_cast<int>(scale * static_cast<double>(width));
        }
        py::module_ image_module = py::module_::import("PIL.Image");
        py::module_ numpy = py::module_::import("numpy");
        py::object faces = color ? numpy.attr("zeros")(py::make_tuple(paths.size(), height, width, 3), py::dtype("float32"))
                                 : numpy.attr("zeros")(py::make_tuple(paths.size(), height, width), py::dtype("float32"));
        for (size_t index = 0; index < paths.size(); ++index) {
            py::object opened = image_module.attr("open")(paths[index]);
            py::object cropped = opened.attr("crop")(py::make_tuple(width_start, height_start, width_stop, height_stop));
            opened.attr("close")();
            py::object decoded = cropped;
            if (!resize.is_none()) {
                decoded = cropped.attr("resize")(py::make_tuple(width, height));
            }
            py::object face = numpy.attr("asarray")(decoded, py::arg("dtype") = numpy.attr("float32"));
            face = face.attr("__itruediv__")(255.0);
            if (!color) {
                face = face.attr("mean")(py::arg("axis") = 2);
            }
            faces.attr("__setitem__")(index, face);
        }
        return faces;
    };
    datasets_module.def(
        "fetch_lfw_people",
        [load_lfw_images](py::object data_home, bool funneled, py::object resize, int min_faces_per_person, bool color,
                         py::object slice_spec, bool download_if_missing, bool return_X_y, int n_retries,
                         double delay) -> py::object {
            const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
            auto people = ingenuityml::datasets::fetch_lfw_people(data_home.is_none() ? nullptr : &home, funneled,
                                                                  min_faces_per_person, download_if_missing, n_retries, delay);
            py::object images = load_lfw_images(people.paths, slice_spec, resize, color);
            py::object data = images.attr("reshape")(py::make_tuple(people.paths.size(), -1));
            py::array_t<int> target(static_cast<py::ssize_t>(people.target.size()));
            std::copy(people.target.begin(), people.target.end(), target.mutable_data());
            if (return_X_y) {
                return py::make_tuple(data, target);
            }
            py::dict result;
            result["data"] = data;
            result["images"] = images;
            result["target"] = target;
            result["target_names"] = people.target_names;
            return result;
        },
        py::arg("data_home") = py::none(), py::arg("funneled") = true, py::arg("resize") = 0.5,
        py::arg("min_faces_per_person") = 0, py::arg("color") = false, py::arg("slice_") = py::none(),
        py::arg("download_if_missing") = true, py::arg("return_X_y") = false, py::arg("n_retries") = 3,
        py::arg("delay") = 1.0);
    datasets_module.def(
        "fetch_lfw_pairs",
        [load_lfw_images](py::object data_home, const std::string& subset, bool funneled, py::object resize, bool color,
                         py::object slice_spec, bool download_if_missing, int n_retries, double delay) {
            const std::string home = data_home.is_none() ? std::string() : data_home.cast<std::string>();
            auto pairs = ingenuityml::datasets::fetch_lfw_pairs(data_home.is_none() ? nullptr : &home, subset, funneled,
                                                                download_if_missing, n_retries, delay);
            py::object flat = load_lfw_images(pairs.paths, slice_spec, resize, color);
            const py::ssize_t n_pairs = static_cast<py::ssize_t>(pairs.paths.size() / 2);
            py::tuple shape = flat.attr("shape").cast<py::tuple>();
            py::list pair_shape;
            pair_shape.append(n_pairs);
            pair_shape.append(2);
            for (py::ssize_t axis = 1; axis < shape.size(); ++axis) {
                pair_shape.append(shape[axis]);
            }
            py::object images = flat.attr("reshape")(py::tuple(pair_shape));
            py::object data = images.attr("reshape")(py::make_tuple(n_pairs, -1));
            py::array_t<int> target(static_cast<py::ssize_t>(pairs.target.size()));
            std::copy(pairs.target.begin(), pairs.target.end(), target.mutable_data());
            py::dict result;
            result["data"] = data;
            result["pairs"] = images;
            result["target"] = target;
            result["target_names"] = pairs.target_names;
            return result;
        },
        py::arg("data_home") = py::none(), py::arg("subset") = "train", py::arg("funneled") = true, py::arg("resize") = 0.5,
        py::arg("color") = false, py::arg("slice_") = py::none(), py::arg("download_if_missing") = true,
        py::arg("n_retries") = 3, py::arg("delay") = 1.0);
    datasets_module.def(
        "fetch_openml",
        [](py::object name, py::object version, py::object data_id, py::object data_home, py::object target_column, bool cache,
           bool return_X_y, py::object as_frame, int n_retries, double delay, const std::string& parser,
           py::object read_csv_kwargs) -> py::object {
            (void)read_csv_kwargs;
            if (py::isinstance<py::str>(as_frame)) {
                if (as_frame.cast<std::string>() != "auto") {
                    throw std::invalid_argument("as_frame must be a bool or 'auto'");
                }
            } else if (as_frame.cast<bool>()) {
                throw std::invalid_argument("as_frame=True requires pandas. Use as_frame=False and parser='liac-arff'.");
            }
            if (parser == "pandas") {
                throw std::invalid_argument("parser='pandas' requires pandas. Use parser='liac-arff'.");
            }
            if (parser != "auto" && parser != "liac-arff") {
                throw std::invalid_argument("parser must be 'auto', 'pandas', or 'liac-arff'");
            }
            struct CacheGuard {
                std::filesystem::path path;
                bool active = false;
                ~CacheGuard() {
                    if (active) {
                        std::error_code error;
                        std::filesystem::remove_all(path, error);
                    }
                }
            } guard;
            std::string folder;
            if (cache) {
                const std::string home = data_home.is_none() ? ingenuityml::datasets::get_data_home(nullptr)
                                                             : data_home.cast<std::string>();
                folder = (std::filesystem::path(home) / "openml").string();
            } else {
                guard.path = std::filesystem::temp_directory_path() / "ingenuityml-openml-cache";
                guard.active = true;
                folder = guard.path.string();
            }
            const auto text_of = [](py::handle value) { return py::str(value).cast<std::string>(); };
            const auto load_json = [&](const std::string& url, const std::string& filename) {
                const std::string path =
                    ingenuityml::datasets::fetch_file(url, &folder, &filename, nullptr, n_retries, delay);
                std::ifstream input(path, std::ios::binary);
                if (!input) {
                    throw std::runtime_error("could not read " + path);
                }
                std::ostringstream buffer;
                buffer << input.rdbuf();
                std::string body = buffer.str();
                if (body.size() >= 2 && static_cast<unsigned char>(body[0]) == 0x1f &&
                    static_cast<unsigned char>(body[1]) == 0x8b) {
                    body = py::module_::import("gzip").attr("decompress")(py::bytes(body)).cast<std::string>();
                }
                return py::module_::import("json").attr("loads")(body);
            };
            const auto read_body = [&](const std::string& url, const std::string& filename) {
                const std::string path =
                    ingenuityml::datasets::fetch_file(url, &folder, &filename, nullptr, n_retries, delay);
                std::ifstream input(path, std::ios::binary);
                if (!input) {
                    throw std::runtime_error("could not read " + path);
                }
                std::ostringstream buffer;
                buffer << input.rdbuf();
                std::string body = buffer.str();
                if (body.size() >= 2 && static_cast<unsigned char>(body[0]) == 0x1f &&
                    static_cast<unsigned char>(body[1]) == 0x8b) {
                    body = py::module_::import("gzip").attr("decompress")(py::bytes(body)).cast<std::string>();
                }
                return body;
            };
            int id = -1;
            if (!name.is_none()) {
                if (!data_id.is_none()) {
                    throw std::invalid_argument("Dataset data_id and name were both passed, but only one may be specified");
                }
                const std::string dataset_name = py::str(name).attr("lower")().cast<std::string>();
                const std::string version_text = text_of(version);
                std::string url = "https://www.openml.org/api/v1/json/data/list/data_name/" + dataset_name + "/limit/2";
                std::string filename = "list_" + dataset_name + "_" + version_text + ".json";
                if (version_text == "active") {
                    url += "/status/active/";
                } else {
                    url += "/data_version/" + version_text;
                }
                py::object payload;
                try {
                    payload = load_json(url, filename);
                } catch (const std::runtime_error&) {
                    if (version_text == "active") {
                        throw;
                    }
                    payload = load_json(url + "/status/deactivated", filename + ".deactivated.json");
                }
                py::object datasets = payload["data"]["dataset"];
                py::object first = py::isinstance<py::list>(datasets) ? datasets[py::int_(0)] : datasets;
                id = std::stoi(text_of(first["did"]));
            } else if (!data_id.is_none()) {
                if (text_of(version) != "active") {
                    throw std::invalid_argument("Dataset data_id and version were both passed, but only one may be specified");
                }
                id = data_id.cast<int>();
            } else {
                throw std::invalid_argument("Neither name nor data_id are provided. Please provide name or data_id.");
            }
            const py::object description =
                load_json("https://www.openml.org/api/v1/json/data/" + std::to_string(id), "data_" + std::to_string(id) + ".json")["data_set_description"];
            py::object feature_list =
                load_json("https://www.openml.org/api/v1/json/data/features/" + std::to_string(id),
                          "features_" + std::to_string(id) + ".json")["data_features"]["feature"];
            if (!py::isinstance<py::list>(feature_list)) {
                py::list single;
                single.append(feature_list);
                feature_list = std::move(single);
            }
            struct Column {
                std::string name;
                int index = 0;
                std::string data_type;
                bool is_target = false;
                bool is_ignore = false;
                bool is_row_identifier = false;
                int missing = 0;
            };
            std::vector<Column> columns;
            for (py::handle feature : feature_list) {
                Column column;
                column.name = text_of(feature["name"]);
                column.index = std::stoi(text_of(feature["index"]));
                column.data_type = text_of(feature["data_type"]);
                column.is_target = text_of(feature["is_target"]) == "true";
                column.is_ignore = text_of(feature["is_ignore"]) == "true";
                column.is_row_identifier = text_of(feature["is_row_identifier"]) == "true";
                column.missing = std::stoi(text_of(feature["number_of_missing_values"]));
                columns.push_back(std::move(column));
            }
            std::vector<std::string> target_names;
            if (target_column.is_none()) {
                target_names.clear();
            } else if (py::isinstance<py::str>(target_column) && text_of(target_column) == "default-target") {
                for (const Column& column : columns) {
                    if (column.is_target) {
                        target_names.push_back(column.name);
                    }
                }
            } else if (py::isinstance<py::str>(target_column)) {
                target_names.push_back(text_of(target_column));
            } else {
                target_names = target_column.cast<std::vector<std::string>>();
            }
            std::vector<std::string> feature_names;
            std::vector<int> feature_indices;
            std::vector<int> target_indices;
            for (const std::string& target_name : target_names) {
                const auto found = std::find_if(columns.begin(), columns.end(), [&](const Column& column) {
                    return column.name == target_name;
                });
                if (found == columns.end()) {
                    throw std::invalid_argument("Could not find target_column='" + target_name + "'");
                }
                if (found->missing > 0) {
                    throw std::invalid_argument("Target column '" + target_name + "' has " + std::to_string(found->missing) +
                                                " missing values. Missing values are not supported for target columns.");
                }
                target_indices.push_back(found->index);
            }
            for (const Column& column : columns) {
                if (std::find(target_names.begin(), target_names.end(), column.name) != target_names.end() || column.is_ignore ||
                    column.is_row_identifier) {
                    continue;
                }
                if (column.data_type == "string") {
                    throw std::invalid_argument(
                        "STRING attributes are not supported for array representation. Try as_frame=True");
                }
                feature_names.push_back(column.name);
                feature_indices.push_back(column.index);
            }
            const std::string arff_url = text_of(description["url"]);
            const std::string checksum = text_of(description["md5_checksum"]);
            const std::string arff = read_body(arff_url, "dataset_" + std::to_string(id) + ".arff");
            const std::string actual =
                py::module_::import("hashlib").attr("md5")(py::bytes(arff)).attr("hexdigest")().cast<std::string>();
            if (actual != checksum) {
                throw std::invalid_argument("The md5 checksum of the OpenML file does not match the dataset description");
            }
            const auto parsed = ingenuityml::datasets::load_openml_arff(arff, feature_indices, target_indices, feature_names,
                                                                         target_names);
            py::object target = py::none();
            if (parsed.n_targets > 0 && parsed.target_nominal) {
                py::module_ numpy = py::module_::import("numpy");
                if (parsed.n_targets == 1) {
                    py::object labels = numpy.attr("empty")(static_cast<py::ssize_t>(parsed.target_labels.size()), py::dtype("O"));
                    for (size_t index = 0; index < parsed.target_labels.size(); ++index) {
                        labels.attr("__setitem__")(index, parsed.target_labels[index]);
                    }
                    target = std::move(labels);
                } else {
                    const py::ssize_t rows = static_cast<py::ssize_t>(parsed.target_labels.size() / parsed.n_targets);
                    py::object labels = numpy.attr("empty")(py::make_tuple(rows, parsed.n_targets), py::dtype("O"));
                    for (size_t index = 0; index < parsed.target_labels.size(); ++index) {
                        const py::ssize_t row = static_cast<py::ssize_t>(index / parsed.n_targets);
                        const py::ssize_t column = static_cast<py::ssize_t>(index % parsed.n_targets);
                        labels.attr("__setitem__")(py::make_tuple(row, column), parsed.target_labels[index]);
                    }
                    target = std::move(labels);
                }
            } else if (parsed.n_targets == 1) {
                Eigen::VectorXd values = parsed.target_numeric.col(0);
                target = py::cast(values);
            } else if (parsed.n_targets > 1) {
                target = py::cast(parsed.target_numeric);
            }
            if (return_X_y) {
                return py::make_tuple(parsed.data, target);
            }
            py::dict categories;
            for (const auto& entry : parsed.categories) {
                categories[py::str(entry.first)] = entry.second;
            }
            std::string summary;
            if (description.contains("description")) {
                summary = text_of(description["description"]);
            }
            py::dict result;
            result["data"] = parsed.data;
            result["target"] = target;
            result["feature_names"] = parsed.feature_names;
            result["target_names"] = parsed.target_names;
            result["categories"] = categories;
            result["details"] = description;
            result["frame"] = py::none();
            result["url"] = "https://www.openml.org/d/" + std::to_string(id);
            result["DESCR"] = summary + "\n\nDownloaded from openml.org.";
            return result;
        },
        py::arg("name") = py::none(), py::kw_only(), py::arg("version") = "active", py::arg("data_id") = py::none(),
        py::arg("data_home") = py::none(), py::arg("target_column") = "default-target", py::arg("cache") = true,
        py::arg("return_X_y") = false, py::arg("as_frame") = "auto", py::arg("n_retries") = 3, py::arg("delay") = 1.0,
        py::arg("parser") = "auto", py::arg("read_csv_kwargs") = py::none());
    datasets_module.def("clear_data_home", [](py::object data_home) {
        if (data_home.is_none()) {
            ingenuityml::datasets::clear_data_home(nullptr);
            return;
        }
        const std::string path = data_home.cast<std::string>();
        ingenuityml::datasets::clear_data_home(&path);
    }, py::arg("data_home") = py::none());
    datasets_module.def("load_files", [](const std::string& container_path, py::object description, py::object categories,
                                         bool load_content, bool shuffle, py::object encoding, const std::string& decode_error,
                                         int random_state, py::object allowed_extensions) {
        const std::string description_text = description.is_none() ? std::string() : description.cast<std::string>();
        const std::vector<std::string> category_list =
            categories.is_none() ? std::vector<std::string>() : categories.cast<std::vector<std::string>>();
        const std::vector<std::string> extensions = allowed_extensions.is_none()
                                                        ? std::vector<std::string>()
                                                        : allowed_extensions.cast<std::vector<std::string>>();
        auto loaded = ingenuityml::datasets::load_files(
            container_path, description.is_none() ? nullptr : &description_text,
            categories.is_none() ? nullptr : &category_list, load_content, shuffle, random_state,
            allowed_extensions.is_none() ? nullptr : &extensions);
        py::dict result;
        result["filenames"] = loaded.filenames;
        result["target_names"] = loaded.target_names;
        result["target"] = loaded.target;
        result["DESCR"] = description.is_none() ? py::object(py::none()) : py::cast(loaded.description);
        if (loaded.has_data) {
            py::list data;
            for (const std::string& bytes : loaded.data) {
                py::bytes raw(bytes);
                if (encoding.is_none()) {
                    data.append(raw);
                } else {
                    data.append(raw.attr("decode")(encoding, decode_error));
                }
            }
            result["data"] = data;
        }
        return result;
    }, py::arg("container_path"), py::arg("description") = py::none(), py::arg("categories") = py::none(),
       py::arg("load_content") = true, py::arg("shuffle") = true, py::arg("encoding") = py::none(),
       py::arg("decode_error") = "strict", py::arg("random_state") = 0, py::arg("allowed_extensions") = py::none());
    auto load_sample_bundle = []() {
        const std::filesystem::path root = std::filesystem::path(INGENUITYML_SOURCE_DIR) / "data" / "images";
        std::ifstream description_file(root / "README.txt");
        std::stringstream description;
        description << description_file.rdbuf();
        std::vector<std::filesystem::path> paths;
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            if (entry.is_regular_file() && entry.path().extension() == ".jpg") {
                paths.push_back(entry.path());
            }
        }
        std::sort(paths.begin(), paths.end());
        py::module_ pil = py::module_::import("PIL.Image");
        py::module_ numpy = py::module_::import("numpy");
        py::list images;
        py::list filenames;
        for (const std::filesystem::path& path : paths) {
            py::object handle = pil.attr("open")(path.string());
            images.append(numpy.attr("asarray")(handle));
            handle.attr("close")();
            filenames.append(path.string());
        }
        py::dict result;
        result["images"] = images;
        result["filenames"] = filenames;
        result["DESCR"] = description.str();
        return result;
    };
    datasets_module.def("load_sample_images", [=]() { return load_sample_bundle(); });
    datasets_module.def("load_sample_image", [=](const std::string& image_name) {
        if (image_name != "china.jpg" && image_name != "flower.jpg") {
            throw py::value_error("image_name must be 'china.jpg' or 'flower.jpg'");
        }
        py::dict bundle = load_sample_bundle();
        py::list filenames = bundle["filenames"];
        py::list images = bundle["images"];
        for (py::ssize_t index = 0; index < filenames.size(); ++index) {
            const std::string filename = filenames[index].cast<std::string>();
            if (filename.size() >= image_name.size() &&
                filename.compare(filename.size() - image_name.size(), image_name.size(), image_name) == 0) {
                return images[index].cast<py::object>();
            }
        }
        throw py::attribute_error("Cannot find sample image: " + image_name);
    }, py::arg("image_name"));
    datasets_module.def("make_sparse_coded_signal", [](int n_samples, int n_components, int n_features,
                                                       int n_nonzero_coefs, int random_state) {
        auto result = ingenuityml::datasets::make_sparse_coded_signal(n_samples, n_components, n_features,
                                                                      n_nonzero_coefs, random_state);
        return py::make_tuple(std::get<0>(result), std::get<1>(result), std::get<2>(result));
    }, py::arg("n_samples"), py::arg("n_components"), py::arg("n_features"), py::arg("n_nonzero_coefs"),
       py::arg("random_state") = 0);

    // Random module
    py::module_ random_module = m.def_submodule("random", "Random number generation");
    
    py::class_<ingenuityml::random::PCG64>(random_module, "PCG64")
        .def(py::init<uint64_t>(), py::arg("seed") = 0)
        .def("seed", &ingenuityml::random::PCG64::seed)
        .def("uniform", &ingenuityml::random::PCG64::uniform, py::arg("low") = 0.0, py::arg("high") = 1.0)
        .def("normal", &ingenuityml::random::PCG64::normal, py::arg("mean") = 0.0, py::arg("std") = 1.0)
        .def("randint", &ingenuityml::random::PCG64::randint, py::arg("low"), py::arg("high"))
        .def("get_state", &ingenuityml::random::PCG64::get_state)
        .def("set_state", &ingenuityml::random::PCG64::set_state)
        .def("get_params", &ingenuityml::random::PCG64::get_params)
        .def("set_params", &ingenuityml::random::PCG64::set_params)
        .def("set_params", [](ingenuityml::random::PCG64& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        });
    
    // Linear models module
    py::module_ linear_module = m.def_submodule("linear_model", "Linear models");
    
    py::class_<ingenuityml::linear_model::SGDOneClassSVM, ingenuityml::Estimator>(linear_module, "SGDOneClassSVM")
        .def(py::init([](double nu, bool fit_intercept, int max_iter, py::object tol, bool shuffle, py::object random_state,
                         const std::string& learning_rate, double eta0, double power_t) {
                 bool use_tol = !tol.is_none();
                 double tolerance = use_tol ? tol.cast<double>() : 0.0;
                 int seed = random_state.is_none() ? -1 : random_state.cast<int>();
                 return ingenuityml::linear_model::SGDOneClassSVM(nu, fit_intercept, max_iter, tolerance, use_tol, shuffle,
                                                                  seed, learning_rate, eta0, power_t);
             }),
             py::arg("nu") = 0.5, py::arg("fit_intercept") = true, py::arg("max_iter") = 1000, py::arg("tol") = 1e-3,
             py::arg("shuffle") = true, py::arg("random_state") = py::none(), py::arg("learning_rate") = "optimal",
             py::arg("eta0") = 0.01, py::arg("power_t") = 0.5)
        .def("fit", &ingenuityml::linear_model::SGDOneClassSVM::fit, py::arg("X"), py::arg("y") = ingenuityml::VectorXd())
        .def("predict", &ingenuityml::linear_model::SGDOneClassSVM::predict)
        .def("decision_function", &ingenuityml::linear_model::SGDOneClassSVM::decision_function)
        .def("coef", &ingenuityml::linear_model::SGDOneClassSVM::coef)
        .def("offset", &ingenuityml::linear_model::SGDOneClassSVM::offset)
        .def("n_iter", &ingenuityml::linear_model::SGDOneClassSVM::n_iter)
        .def("is_fitted", &ingenuityml::linear_model::SGDOneClassSVM::is_fitted);

    py::class_<ingenuityml::linear_model::LinearRegression, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "LinearRegression")
        .def(py::init<bool, bool, int, double, bool>(),
             py::arg("fit_intercept") = true, py::arg("copy_X") = true, py::arg("n_jobs") = 1,
             py::arg("tol") = 1e-6, py::arg("positive") = false)
        .def("fit", [](ingenuityml::linear_model::LinearRegression& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::linear_model::LinearRegression& {
                 if (sample_weight.is_none()) self.fit(X, y);
                 else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::linear_model::LinearRegression::predict)
        .def("get_params", &ingenuityml::linear_model::LinearRegression::get_params)
        .def("set_params", &ingenuityml::linear_model::LinearRegression::set_params)
        .def("is_fitted", &ingenuityml::linear_model::LinearRegression::is_fitted)
        .def("coef", &ingenuityml::linear_model::LinearRegression::coef)
        .def("intercept", &ingenuityml::linear_model::LinearRegression::intercept)
        .def("save_to_file", &ingenuityml::linear_model::LinearRegression::save_to_file)
        .def("load_from_file", &ingenuityml::linear_model::LinearRegression::load_from_file);
    
    py::class_<ingenuityml::linear_model::Ridge, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "Ridge")
        .def(py::init<double, bool, bool, int, std::string, int, double, bool, int>(),
             py::arg("alpha") = 1.0, py::arg("fit_intercept") = true, py::arg("copy_X") = true,
             py::arg("n_jobs") = 1, py::arg("solver") = "auto", py::arg("max_iter") = -1,
             py::arg("tol") = 1e-4, py::arg("positive") = false, py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::linear_model::Ridge& self, const Eigen::MatrixXd& X,
                       const Eigen::VectorXd& y, py::object sample_weight) -> ingenuityml::linear_model::Ridge& {
            if (sample_weight.is_none()) {
                self.fit(X, y);
            } else {
                self.fit(X, y, sample_weight.cast<Eigen::VectorXd>());
            }
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::linear_model::Ridge::predict)
        .def("get_params", &ingenuityml::linear_model::Ridge::get_params)
        .def("set_params", &ingenuityml::linear_model::Ridge::set_params)
        .def("is_fitted", &ingenuityml::linear_model::Ridge::is_fitted)
        .def("coef", &ingenuityml::linear_model::Ridge::coef)
        .def("intercept", &ingenuityml::linear_model::Ridge::intercept)
        .def("save_to_file", &ingenuityml::linear_model::Ridge::save_to_file)
        .def("load_from_file", &ingenuityml::linear_model::Ridge::load_from_file);
    
    py::class_<ingenuityml::linear_model::Lasso, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "Lasso")
        .def(py::init<double, bool, bool, int, int, double, bool, bool, std::string, int>(),
             py::arg("alpha") = 1.0, py::arg("fit_intercept") = true, py::arg("copy_X") = true,
             py::arg("n_jobs") = 1, py::arg("max_iter") = 1000, py::arg("tol") = 1e-4,
             py::arg("positive") = false, py::arg("warm_start") = false,
             py::arg("selection") = "cyclic", py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::linear_model::Lasso& self, const Eigen::MatrixXd& X,
                       const Eigen::VectorXd& y, py::object sample_weight) -> ingenuityml::linear_model::Lasso& {
            if (sample_weight.is_none()) {
                self.fit(X, y);
            } else {
                self.fit(X, y, sample_weight.cast<Eigen::VectorXd>());
            }
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::linear_model::Lasso::predict)
        .def("get_params", &ingenuityml::linear_model::Lasso::get_params)
        .def("set_params", &ingenuityml::linear_model::Lasso::set_params)
        .def("is_fitted", &ingenuityml::linear_model::Lasso::is_fitted)
        .def("coef", &ingenuityml::linear_model::Lasso::coef)
        .def("intercept", &ingenuityml::linear_model::Lasso::intercept);
    
    py::class_<ingenuityml::linear_model::ElasticNet, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "ElasticNet")
        .def(py::init<double, double, bool, bool, int, int, double, bool, bool, std::string, int>(),
             py::arg("alpha") = 1.0, py::arg("l1_ratio") = 0.5, py::arg("fit_intercept") = true,
             py::arg("copy_X") = true, py::arg("n_jobs") = 1, py::arg("max_iter") = 1000, py::arg("tol") = 1e-4,
             py::arg("positive") = false, py::arg("warm_start") = false,
             py::arg("selection") = "cyclic", py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::linear_model::ElasticNet& self, const Eigen::MatrixXd& X,
                       const Eigen::VectorXd& y, py::object sample_weight) -> ingenuityml::linear_model::ElasticNet& {
            if (sample_weight.is_none()) {
                self.fit(X, y);
            } else {
                self.fit(X, y, sample_weight.cast<Eigen::VectorXd>());
            }
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::linear_model::ElasticNet::predict)
        .def("get_params", &ingenuityml::linear_model::ElasticNet::get_params)
        .def("set_params", &ingenuityml::linear_model::ElasticNet::set_params)
        .def("is_fitted", &ingenuityml::linear_model::ElasticNet::is_fitted)
        .def("coef", &ingenuityml::linear_model::ElasticNet::coef)
        .def("intercept", &ingenuityml::linear_model::ElasticNet::intercept);
    
    py::class_<ingenuityml::linear_model::RidgeCV, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "RidgeCV")
        .def(py::init<const std::vector<double>&, bool, int>(),
             py::arg("alphas") = std::vector<double>{0.1, 1.0, 10.0},
             py::arg("fit_intercept") = true, py::arg("cv") = 5)
        .def("fit", &ingenuityml::linear_model::RidgeCV::fit)
        .def("predict", &ingenuityml::linear_model::RidgeCV::predict)
        .def("get_params", &ingenuityml::linear_model::RidgeCV::get_params)
        .def("set_params", &ingenuityml::linear_model::RidgeCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::RidgeCV::is_fitted)
        .def("best_alpha", &ingenuityml::linear_model::RidgeCV::best_alpha)
        .def("coef", &ingenuityml::linear_model::RidgeCV::coef)
        .def("intercept", &ingenuityml::linear_model::RidgeCV::intercept);

    py::class_<ingenuityml::linear_model::LassoCV, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "LassoCV")
        .def(py::init<const std::vector<double>&, bool, int, int, double>(),
             py::arg("alphas") = std::vector<double>{0.1, 1.0, 10.0},
             py::arg("fit_intercept") = true, py::arg("cv") = 5,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::LassoCV::fit)
        .def("predict", &ingenuityml::linear_model::LassoCV::predict)
        .def("get_params", &ingenuityml::linear_model::LassoCV::get_params)
        .def("set_params", &ingenuityml::linear_model::LassoCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::LassoCV::is_fitted)
        .def("best_alpha", &ingenuityml::linear_model::LassoCV::best_alpha)
        .def("coef", &ingenuityml::linear_model::LassoCV::coef)
        .def("intercept", &ingenuityml::linear_model::LassoCV::intercept);

    py::class_<ingenuityml::linear_model::ElasticNetCV, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "ElasticNetCV")
        .def(py::init<const std::vector<double>&, const std::vector<double>&, bool, int, int, double>(),
             py::arg("alphas") = std::vector<double>{0.1, 1.0, 10.0},
             py::arg("l1_ratios") = std::vector<double>{0.1, 0.5, 0.9},
             py::arg("fit_intercept") = true, py::arg("cv") = 5,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::ElasticNetCV::fit)
        .def("predict", &ingenuityml::linear_model::ElasticNetCV::predict)
        .def("get_params", &ingenuityml::linear_model::ElasticNetCV::get_params)
        .def("set_params", &ingenuityml::linear_model::ElasticNetCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::ElasticNetCV::is_fitted)
        .def("best_alpha", &ingenuityml::linear_model::ElasticNetCV::best_alpha)
        .def("best_l1_ratio", &ingenuityml::linear_model::ElasticNetCV::best_l1_ratio)
        .def("coef", &ingenuityml::linear_model::ElasticNetCV::coef)
        .def("intercept", &ingenuityml::linear_model::ElasticNetCV::intercept);

    py::class_<ingenuityml::linear_model::BayesianRidge, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "BayesianRidge")
        .def(py::init([](double alpha_1, double alpha_2, double lambda_1, double lambda_2, bool fit_intercept, int max_iter,
                         double tol, py::object alpha_init, py::object lambda_init, bool compute_score) {
                 const bool has_alpha = !alpha_init.is_none();
                 const bool has_lambda = !lambda_init.is_none();
                 const double alpha_value = has_alpha ? alpha_init.cast<double>() : 1.0;
                 const double lambda_value = has_lambda ? lambda_init.cast<double>() : 1.0;
                 return ingenuityml::linear_model::BayesianRidge(
                     alpha_1, alpha_2, lambda_1, lambda_2, fit_intercept, max_iter, tol, has_alpha, alpha_value,
                     has_lambda, lambda_value, compute_score);
             }),
             py::arg("alpha_1") = 1e-6, py::arg("alpha_2") = 1e-6,
             py::arg("lambda_1") = 1e-6, py::arg("lambda_2") = 1e-6,
             py::arg("fit_intercept") = true, py::arg("max_iter") = 300, py::arg("tol") = 1e-3,
             py::arg("alpha_init") = py::none(), py::arg("lambda_init") = py::none(), py::arg("compute_score") = false)
        .def("fit", [](ingenuityml::linear_model::BayesianRidge& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::linear_model::BayesianRidge& {
                 if (sample_weight.is_none()) self.fit(X, y);
                 else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::linear_model::BayesianRidge::predict)
        .def("get_params", &ingenuityml::linear_model::BayesianRidge::get_params)
        .def("set_params", &ingenuityml::linear_model::BayesianRidge::set_params)
        .def("is_fitted", &ingenuityml::linear_model::BayesianRidge::is_fitted)
        .def("coef", &ingenuityml::linear_model::BayesianRidge::coef)
        .def("intercept", &ingenuityml::linear_model::BayesianRidge::intercept)
        .def("scores", &ingenuityml::linear_model::BayesianRidge::scores);

    py::class_<ingenuityml::linear_model::ARDRegression, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "ARDRegression")
        .def(py::init<double, double, double, double, bool, int, double, bool, double>(),
             py::arg("alpha_1") = 1e-6, py::arg("alpha_2") = 1e-6,
             py::arg("lambda_1") = 1e-6, py::arg("lambda_2") = 1e-6,
             py::arg("fit_intercept") = true, py::arg("max_iter") = 300, py::arg("tol") = 1e-3,
             py::arg("compute_score") = false, py::arg("threshold_lambda") = 1.0e4)
        .def("fit", &ingenuityml::linear_model::ARDRegression::fit)
        .def("predict", &ingenuityml::linear_model::ARDRegression::predict)
        .def("get_params", &ingenuityml::linear_model::ARDRegression::get_params)
        .def("set_params", &ingenuityml::linear_model::ARDRegression::set_params)
        .def("is_fitted", &ingenuityml::linear_model::ARDRegression::is_fitted)
        .def("coef", &ingenuityml::linear_model::ARDRegression::coef)
        .def("intercept", &ingenuityml::linear_model::ARDRegression::intercept)
        .def("scores", &ingenuityml::linear_model::ARDRegression::scores)
        .def("lambda_precision", &ingenuityml::linear_model::ARDRegression::lambda_precision)
        .def("n_iter", &ingenuityml::linear_model::ARDRegression::n_iter);

    py::class_<ingenuityml::linear_model::HuberRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "HuberRegressor")
        .def(py::init<double, double, bool, int, double>(),
             py::arg("epsilon") = 1.35, py::arg("alpha") = 0.0001,
             py::arg("fit_intercept") = true, py::arg("max_iter") = 100, py::arg("tol") = 1e-5)
        .def("fit", &ingenuityml::linear_model::HuberRegressor::fit)
        .def("predict", &ingenuityml::linear_model::HuberRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::HuberRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::HuberRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::HuberRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::HuberRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::HuberRegressor::intercept);

    py::class_<ingenuityml::linear_model::LogisticRegression, ingenuityml::Estimator, ingenuityml::Classifier>(linear_module, "LogisticRegression")
        .def(py::init([](double C, bool fit_intercept, int max_iter, double tol, int random_state,
                         const std::string& penalty, py::object class_weight) {
            const std::string weight = class_weight.is_none() ? "" : class_weight.cast<std::string>();
            return new ingenuityml::linear_model::LogisticRegression(
                C, fit_intercept, max_iter, tol, random_state, penalty, weight);
        }), py::arg("C") = 1.0, py::arg("fit_intercept") = true, py::arg("max_iter") = 100,
             py::arg("tol") = 1e-4, py::arg("random_state") = -1,
             py::arg("penalty") = "l2", py::arg("class_weight") = py::none())
        .def("fit", [](ingenuityml::linear_model::LogisticRegression& self, const Eigen::MatrixXd& X,
                       const Eigen::VectorXd& y, py::object sample_weight) -> ingenuityml::linear_model::LogisticRegression& {
            if (sample_weight.is_none()) {
                self.fit(X, y);
            } else {
                self.fit(X, y, sample_weight.cast<Eigen::VectorXd>());
            }
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::linear_model::LogisticRegression::predict_classes)
        .def("predict_proba", &ingenuityml::linear_model::LogisticRegression::predict_proba)
        .def("predict_log_proba", &ingenuityml::linear_model::LogisticRegression::predict_log_proba)
        .def("decision_function", &ingenuityml::linear_model::LogisticRegression::decision_function)
        .def("get_params", &ingenuityml::linear_model::LogisticRegression::get_params)
        .def("set_params", &ingenuityml::linear_model::LogisticRegression::set_params)
        .def("is_fitted", &ingenuityml::linear_model::LogisticRegression::is_fitted)
        .def("coef", &ingenuityml::linear_model::LogisticRegression::coef)
        .def("intercept", &ingenuityml::linear_model::LogisticRegression::intercept)
        .def("classes", &ingenuityml::linear_model::LogisticRegression::classes)
        .def("n_classes", &ingenuityml::linear_model::LogisticRegression::n_classes);

    py::class_<ingenuityml::linear_model::Lars, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "Lars")
        .def(py::init<int, bool, int, double>(),
             py::arg("n_nonzero_coefs") = 0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 500, py::arg("eps") = 1e-3)
        .def("fit", &ingenuityml::linear_model::Lars::fit)
        .def("predict", &ingenuityml::linear_model::Lars::predict)
        .def("get_params", &ingenuityml::linear_model::Lars::get_params)
        .def("set_params", &ingenuityml::linear_model::Lars::set_params)
        .def("is_fitted", &ingenuityml::linear_model::Lars::is_fitted)
        .def("coef", &ingenuityml::linear_model::Lars::coef)
        .def("intercept", &ingenuityml::linear_model::Lars::intercept);

    py::class_<ingenuityml::linear_model::LarsCV, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "LarsCV")
        .def(py::init<int, bool, int, double>(),
             py::arg("cv") = 5, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 500, py::arg("eps") = 1e-3)
        .def("fit", &ingenuityml::linear_model::LarsCV::fit)
        .def("predict", &ingenuityml::linear_model::LarsCV::predict)
        .def("get_params", &ingenuityml::linear_model::LarsCV::get_params)
        .def("set_params", &ingenuityml::linear_model::LarsCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::LarsCV::is_fitted)
        .def("best_n_nonzero_coefs", &ingenuityml::linear_model::LarsCV::best_n_nonzero_coefs)
        .def("coef", &ingenuityml::linear_model::LarsCV::coef)
        .def("intercept", &ingenuityml::linear_model::LarsCV::intercept);

    py::class_<ingenuityml::linear_model::LassoLars, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "LassoLars")
        .def(py::init<double, bool, int, double>(),
             py::arg("alpha") = 1.0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::LassoLars::fit)
        .def("predict", &ingenuityml::linear_model::LassoLars::predict)
        .def("get_params", &ingenuityml::linear_model::LassoLars::get_params)
        .def("set_params", &ingenuityml::linear_model::LassoLars::set_params)
        .def("is_fitted", &ingenuityml::linear_model::LassoLars::is_fitted)
        .def("coef", &ingenuityml::linear_model::LassoLars::coef)
        .def("intercept", &ingenuityml::linear_model::LassoLars::intercept);

    py::class_<ingenuityml::linear_model::LassoLarsCV, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "LassoLarsCV")
        .def(py::init<const std::vector<double>&, int, bool, int, double>(),
             py::arg("alphas") = std::vector<double>{0.1, 1.0, 10.0}, py::arg("cv") = 5,
             py::arg("fit_intercept") = true, py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::LassoLarsCV::fit)
        .def("predict", &ingenuityml::linear_model::LassoLarsCV::predict)
        .def("get_params", &ingenuityml::linear_model::LassoLarsCV::get_params)
        .def("set_params", &ingenuityml::linear_model::LassoLarsCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::LassoLarsCV::is_fitted)
        .def("best_alpha", &ingenuityml::linear_model::LassoLarsCV::best_alpha)
        .def("coef", &ingenuityml::linear_model::LassoLarsCV::coef)
        .def("intercept", &ingenuityml::linear_model::LassoLarsCV::intercept);

    py::class_<ingenuityml::linear_model::LassoLarsIC, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "LassoLarsIC")
        .def(py::init<const std::vector<double>&, const std::string&, bool, int, double>(),
             py::arg("alphas") = std::vector<double>{0.1, 1.0, 10.0}, py::arg("criterion") = "aic",
             py::arg("fit_intercept") = true, py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::LassoLarsIC::fit)
        .def("predict", &ingenuityml::linear_model::LassoLarsIC::predict)
        .def("get_params", &ingenuityml::linear_model::LassoLarsIC::get_params)
        .def("set_params", &ingenuityml::linear_model::LassoLarsIC::set_params)
        .def("is_fitted", &ingenuityml::linear_model::LassoLarsIC::is_fitted)
        .def("best_alpha", &ingenuityml::linear_model::LassoLarsIC::best_alpha)
        .def("coef", &ingenuityml::linear_model::LassoLarsIC::coef)
        .def("intercept", &ingenuityml::linear_model::LassoLarsIC::intercept);

    py::class_<ingenuityml::linear_model::OrthogonalMatchingPursuit, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "OrthogonalMatchingPursuit")
        .def(py::init([](int n_nonzero_coefs, bool fit_intercept, int max_iter, double tol, py::object precompute) {
                 std::string mode = "auto";
                 if (py::isinstance<py::bool_>(precompute)) {
                     mode = precompute.cast<bool>() ? "true" : "false";
                 } else if (!precompute.is_none()) {
                     mode = precompute.cast<std::string>();
                 }
                 return ingenuityml::linear_model::OrthogonalMatchingPursuit(
                     n_nonzero_coefs, fit_intercept, max_iter, tol, mode);
             }),
             py::arg("n_nonzero_coefs") = 0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4, py::arg("precompute") = "auto")
        .def("fit", &ingenuityml::linear_model::OrthogonalMatchingPursuit::fit)
        .def("predict", &ingenuityml::linear_model::OrthogonalMatchingPursuit::predict)
        .def("get_params", &ingenuityml::linear_model::OrthogonalMatchingPursuit::get_params)
        .def("set_params", &ingenuityml::linear_model::OrthogonalMatchingPursuit::set_params)
        .def("is_fitted", &ingenuityml::linear_model::OrthogonalMatchingPursuit::is_fitted)
        .def("coef", &ingenuityml::linear_model::OrthogonalMatchingPursuit::coef)
        .def("intercept", &ingenuityml::linear_model::OrthogonalMatchingPursuit::intercept);

    py::class_<ingenuityml::linear_model::OrthogonalMatchingPursuitCV, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "OrthogonalMatchingPursuitCV")
        .def(py::init<int, bool, int, double>(),
             py::arg("cv") = 5, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", [](ingenuityml::linear_model::OrthogonalMatchingPursuitCV& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::kwargs fit_params) -> ingenuityml::linear_model::OrthogonalMatchingPursuitCV& {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to OrthogonalMatchingPursuitCV.fit is only supported if enable_metadata_routing=True");
                 }
                 self.fit(X, y);
                 return self;
             }, py::arg("X"), py::arg("y"), py::return_value_policy::reference)
        .def("predict", &ingenuityml::linear_model::OrthogonalMatchingPursuitCV::predict)
        .def("get_params", &ingenuityml::linear_model::OrthogonalMatchingPursuitCV::get_params)
        .def("set_params", &ingenuityml::linear_model::OrthogonalMatchingPursuitCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::OrthogonalMatchingPursuitCV::is_fitted)
        .def("best_n_nonzero_coefs", &ingenuityml::linear_model::OrthogonalMatchingPursuitCV::best_n_nonzero_coefs)
        .def("coef", &ingenuityml::linear_model::OrthogonalMatchingPursuitCV::coef)
        .def("intercept", &ingenuityml::linear_model::OrthogonalMatchingPursuitCV::intercept);

    py::class_<ingenuityml::linear_model::RANSACRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "RANSACRegressor")
        .def(py::init<int, int, double, int, bool>(),
             py::arg("max_trials") = 100, py::arg("min_samples") = -1,
             py::arg("residual_threshold") = -1.0, py::arg("random_state") = -1,
             py::arg("fit_intercept") = true)
        .def("fit", &ingenuityml::linear_model::RANSACRegressor::fit)
        .def("predict", &ingenuityml::linear_model::RANSACRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::RANSACRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::RANSACRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::RANSACRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::RANSACRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::RANSACRegressor::intercept);

    py::class_<ingenuityml::linear_model::TheilSenRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "TheilSenRegressor")
        .def(py::init<int, int, bool, double, int, double>(),
             py::arg("n_subsamples") = 100, py::arg("random_state") = -1, py::arg("fit_intercept") = true,
             py::arg("max_subpopulation") = 1.0e4, py::arg("max_iter") = 300, py::arg("tol") = 1.0e-3)
        .def("fit", &ingenuityml::linear_model::TheilSenRegressor::fit)
        .def("predict", &ingenuityml::linear_model::TheilSenRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::TheilSenRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::TheilSenRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::TheilSenRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::TheilSenRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::TheilSenRegressor::intercept);

    py::class_<ingenuityml::linear_model::SGDRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "SGDRegressor")
        .def(py::init<const std::string&, const std::string&, double, double, bool, int, double, const std::string&, double, double, bool, int, double>(),
             py::arg("loss") = "squared_loss", py::arg("penalty") = "l2", py::arg("alpha") = 0.0001,
             py::arg("l1_ratio") = 0.15, py::arg("fit_intercept") = true, py::arg("max_iter") = 1000,
             py::arg("tol") = 1e-3, py::arg("learning_rate") = "invscaling", py::arg("eta0") = 0.01,
             py::arg("power_t") = 0.5, py::arg("shuffle") = true, py::arg("random_state") = -1,
             py::arg("epsilon") = 0.1)
        .def("fit", &ingenuityml::linear_model::SGDRegressor::fit)
        .def("predict", &ingenuityml::linear_model::SGDRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::SGDRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::SGDRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::SGDRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::SGDRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::SGDRegressor::intercept);

    py::class_<ingenuityml::linear_model::SGDClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(linear_module, "SGDClassifier")
        .def(py::init<const std::string&, const std::string&, double, double, bool, int, double, const std::string&, double, double, bool, int>(),
             py::arg("loss") = "hinge", py::arg("penalty") = "l2", py::arg("alpha") = 0.0001,
             py::arg("l1_ratio") = 0.15, py::arg("fit_intercept") = true, py::arg("max_iter") = 1000,
             py::arg("tol") = 1e-3, py::arg("learning_rate") = "invscaling", py::arg("eta0") = 0.01,
             py::arg("power_t") = 0.5, py::arg("shuffle") = true, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::linear_model::SGDClassifier::fit)
        .def("predict", &ingenuityml::linear_model::SGDClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::linear_model::SGDClassifier::predict_proba)
        .def("decision_function", &ingenuityml::linear_model::SGDClassifier::decision_function)
        .def("get_params", &ingenuityml::linear_model::SGDClassifier::get_params)
        .def("set_params", &ingenuityml::linear_model::SGDClassifier::set_params)
        .def("is_fitted", &ingenuityml::linear_model::SGDClassifier::is_fitted)
        .def("coef", &ingenuityml::linear_model::SGDClassifier::coef)
        .def("intercept", &ingenuityml::linear_model::SGDClassifier::intercept)
        .def("classes", &ingenuityml::linear_model::SGDClassifier::classes)
        .def("n_classes", &ingenuityml::linear_model::SGDClassifier::n_classes);

    py::class_<ingenuityml::linear_model::PassiveAggressiveRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "PassiveAggressiveRegressor")
        .def(py::init<double, double, bool, int, bool, int, const std::string&>(),
             py::arg("C") = 1.0, py::arg("epsilon") = 0.1, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("shuffle") = true, py::arg("random_state") = -1,
             py::arg("loss") = "epsilon_insensitive")
        .def("fit", &ingenuityml::linear_model::PassiveAggressiveRegressor::fit)
        .def("predict", &ingenuityml::linear_model::PassiveAggressiveRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::PassiveAggressiveRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::PassiveAggressiveRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::PassiveAggressiveRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::PassiveAggressiveRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::PassiveAggressiveRegressor::intercept);

    py::class_<ingenuityml::linear_model::PassiveAggressiveClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(linear_module, "PassiveAggressiveClassifier")
        .def(py::init<double, bool, int, bool, int>(),
             py::arg("C") = 1.0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("shuffle") = true, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::linear_model::PassiveAggressiveClassifier::fit)
        .def("predict", &ingenuityml::linear_model::PassiveAggressiveClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::linear_model::PassiveAggressiveClassifier::predict_proba)
        .def("decision_function", &ingenuityml::linear_model::PassiveAggressiveClassifier::decision_function)
        .def("get_params", &ingenuityml::linear_model::PassiveAggressiveClassifier::get_params)
        .def("set_params", &ingenuityml::linear_model::PassiveAggressiveClassifier::set_params)
        .def("is_fitted", &ingenuityml::linear_model::PassiveAggressiveClassifier::is_fitted)
        .def("coef", &ingenuityml::linear_model::PassiveAggressiveClassifier::coef)
        .def("intercept", &ingenuityml::linear_model::PassiveAggressiveClassifier::intercept)
        .def("classes", &ingenuityml::linear_model::PassiveAggressiveClassifier::classes)
        .def("n_classes", &ingenuityml::linear_model::PassiveAggressiveClassifier::n_classes);

    py::class_<ingenuityml::linear_model::Perceptron, ingenuityml::Estimator, ingenuityml::Classifier>(linear_module, "Perceptron")
        .def(py::init<bool, int, double, bool, int>(),
             py::arg("fit_intercept") = true, py::arg("max_iter") = 1000, py::arg("tol") = 1e-3,
             py::arg("shuffle") = true, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::linear_model::Perceptron::fit)
        .def("predict", &ingenuityml::linear_model::Perceptron::predict_classes)
        .def("predict_proba", &ingenuityml::linear_model::Perceptron::predict_proba)
        .def("decision_function", &ingenuityml::linear_model::Perceptron::decision_function)
        .def("get_params", &ingenuityml::linear_model::Perceptron::get_params)
        .def("set_params", &ingenuityml::linear_model::Perceptron::set_params)
        .def("is_fitted", &ingenuityml::linear_model::Perceptron::is_fitted)
        .def("coef", &ingenuityml::linear_model::Perceptron::coef)
        .def("intercept", &ingenuityml::linear_model::Perceptron::intercept)
        .def("classes", &ingenuityml::linear_model::Perceptron::classes)
        .def("n_classes", &ingenuityml::linear_model::Perceptron::n_classes);

    py::class_<ingenuityml::linear_model::LogisticRegressionCV, ingenuityml::Estimator, ingenuityml::Classifier>(linear_module, "LogisticRegressionCV")
        .def(py::init<const std::vector<double>&, int, const std::string&, bool, int, double, int>(),
             py::arg("Cs") = std::vector<double>{0.1, 1.0, 10.0}, py::arg("cv") = 5,
             py::arg("scoring") = "accuracy", py::arg("fit_intercept") = true,
             py::arg("max_iter") = 100, py::arg("tol") = 1e-4, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::linear_model::LogisticRegressionCV::fit)
        .def("predict", &ingenuityml::linear_model::LogisticRegressionCV::predict_classes)
        .def("predict_proba", &ingenuityml::linear_model::LogisticRegressionCV::predict_proba)
        .def("decision_function", &ingenuityml::linear_model::LogisticRegressionCV::decision_function)
        .def("get_params", &ingenuityml::linear_model::LogisticRegressionCV::get_params)
        .def("set_params", &ingenuityml::linear_model::LogisticRegressionCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::LogisticRegressionCV::is_fitted)
        .def("best_C", &ingenuityml::linear_model::LogisticRegressionCV::best_C)
        .def("coef", &ingenuityml::linear_model::LogisticRegressionCV::coef)
        .def("intercept", &ingenuityml::linear_model::LogisticRegressionCV::intercept)
        .def("classes", &ingenuityml::linear_model::LogisticRegressionCV::classes)
        .def("n_classes", &ingenuityml::linear_model::LogisticRegressionCV::n_classes);

    py::class_<ingenuityml::linear_model::RidgeClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(linear_module, "RidgeClassifier")
        .def(py::init<double, bool>(), py::arg("alpha") = 1.0, py::arg("fit_intercept") = true)
        .def("fit", &ingenuityml::linear_model::RidgeClassifier::fit)
        .def("predict", &ingenuityml::linear_model::RidgeClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::linear_model::RidgeClassifier::predict_proba)
        .def("decision_function", &ingenuityml::linear_model::RidgeClassifier::decision_function)
        .def("get_params", &ingenuityml::linear_model::RidgeClassifier::get_params)
        .def("set_params", &ingenuityml::linear_model::RidgeClassifier::set_params)
        .def("is_fitted", &ingenuityml::linear_model::RidgeClassifier::is_fitted)
        .def("coef", &ingenuityml::linear_model::RidgeClassifier::coef)
        .def("intercept", &ingenuityml::linear_model::RidgeClassifier::intercept)
        .def("classes", &ingenuityml::linear_model::RidgeClassifier::classes)
        .def("n_classes", &ingenuityml::linear_model::RidgeClassifier::n_classes);

    py::class_<ingenuityml::linear_model::RidgeClassifierCV, ingenuityml::Estimator, ingenuityml::Classifier>(linear_module, "RidgeClassifierCV")
        .def(py::init<const std::vector<double>&, int, const std::string&, bool>(),
             py::arg("alphas") = std::vector<double>{0.1, 1.0, 10.0}, py::arg("cv") = 5,
             py::arg("scoring") = "accuracy", py::arg("fit_intercept") = true)
        .def("fit", &ingenuityml::linear_model::RidgeClassifierCV::fit)
        .def("predict", &ingenuityml::linear_model::RidgeClassifierCV::predict_classes)
        .def("predict_proba", &ingenuityml::linear_model::RidgeClassifierCV::predict_proba)
        .def("decision_function", &ingenuityml::linear_model::RidgeClassifierCV::decision_function)
        .def("get_params", &ingenuityml::linear_model::RidgeClassifierCV::get_params)
        .def("set_params", &ingenuityml::linear_model::RidgeClassifierCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::RidgeClassifierCV::is_fitted)
        .def("best_alpha", &ingenuityml::linear_model::RidgeClassifierCV::best_alpha)
        .def("coef", &ingenuityml::linear_model::RidgeClassifierCV::coef)
        .def("intercept", &ingenuityml::linear_model::RidgeClassifierCV::intercept)
        .def("classes", &ingenuityml::linear_model::RidgeClassifierCV::classes)
        .def("n_classes", &ingenuityml::linear_model::RidgeClassifierCV::n_classes);

    py::class_<ingenuityml::linear_model::QuantileRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "QuantileRegressor")
        .def(py::init<double, double, bool, int, double, double>(),
             py::arg("quantile") = 0.5, py::arg("alpha") = 0.0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4, py::arg("learning_rate") = 0.01)
        .def("fit", &ingenuityml::linear_model::QuantileRegressor::fit)
        .def("predict", &ingenuityml::linear_model::QuantileRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::QuantileRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::QuantileRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::QuantileRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::QuantileRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::QuantileRegressor::intercept);

    py::class_<ingenuityml::linear_model::PoissonRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "PoissonRegressor")
        .def(py::init<double, bool, int, double, double>(),
             py::arg("alpha") = 0.0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4, py::arg("learning_rate") = 0.01)
        .def("fit", &ingenuityml::linear_model::PoissonRegressor::fit)
        .def("predict", &ingenuityml::linear_model::PoissonRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::PoissonRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::PoissonRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::PoissonRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::PoissonRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::PoissonRegressor::intercept);

    py::class_<ingenuityml::linear_model::GammaRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "GammaRegressor")
        .def(py::init<double, bool, int, double, double>(),
             py::arg("alpha") = 0.0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4, py::arg("learning_rate") = 0.01)
        .def("fit", &ingenuityml::linear_model::GammaRegressor::fit)
        .def("predict", &ingenuityml::linear_model::GammaRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::GammaRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::GammaRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::GammaRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::GammaRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::GammaRegressor::intercept);

    py::class_<ingenuityml::linear_model::TweedieRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "TweedieRegressor")
        .def(py::init<double, double, bool, int, double, double>(),
             py::arg("power") = 1.5, py::arg("alpha") = 0.0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4, py::arg("learning_rate") = 0.01)
        .def("fit", &ingenuityml::linear_model::TweedieRegressor::fit)
        .def("predict", &ingenuityml::linear_model::TweedieRegressor::predict)
        .def("get_params", &ingenuityml::linear_model::TweedieRegressor::get_params)
        .def("set_params", &ingenuityml::linear_model::TweedieRegressor::set_params)
        .def("is_fitted", &ingenuityml::linear_model::TweedieRegressor::is_fitted)
        .def("coef", &ingenuityml::linear_model::TweedieRegressor::coef)
        .def("intercept", &ingenuityml::linear_model::TweedieRegressor::intercept);

    py::class_<ingenuityml::linear_model::MultiTaskLasso, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "MultiTaskLasso")
        .def(py::init<double, bool, int, double>(),
             py::arg("alpha") = 1.0, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::MultiTaskLasso::fit_tasks)
        .def("predict", &ingenuityml::linear_model::MultiTaskLasso::predict_tasks)
        .def("get_params", &ingenuityml::linear_model::MultiTaskLasso::get_params)
        .def("set_params", &ingenuityml::linear_model::MultiTaskLasso::set_params)
        .def("is_fitted", &ingenuityml::linear_model::MultiTaskLasso::is_fitted)
        .def("coef", [](const ingenuityml::linear_model::MultiTaskLasso& self) { return self.coef(); })
        .def("intercept", [](const ingenuityml::linear_model::MultiTaskLasso& self) { return self.intercept(); });

    py::class_<ingenuityml::linear_model::MultiTaskLassoCV, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "MultiTaskLassoCV")
        .def(py::init<const std::vector<double>&, int, bool, int, double>(),
             py::arg("alphas") = std::vector<double>{0.1, 1.0, 10.0}, py::arg("cv") = 5,
             py::arg("fit_intercept") = true, py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::MultiTaskLassoCV::fit_tasks)
        .def("predict", &ingenuityml::linear_model::MultiTaskLassoCV::predict_tasks)
        .def("get_params", &ingenuityml::linear_model::MultiTaskLassoCV::get_params)
        .def("set_params", &ingenuityml::linear_model::MultiTaskLassoCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::MultiTaskLassoCV::is_fitted)
        .def("best_alpha", &ingenuityml::linear_model::MultiTaskLassoCV::best_alpha)
        .def("coef", [](const ingenuityml::linear_model::MultiTaskLassoCV& self) { return self.coef(); })
        .def("intercept", [](const ingenuityml::linear_model::MultiTaskLassoCV& self) { return self.intercept(); });

    py::class_<ingenuityml::linear_model::MultiTaskElasticNet, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "MultiTaskElasticNet")
        .def(py::init<double, double, bool, int, double>(),
             py::arg("alpha") = 1.0, py::arg("l1_ratio") = 0.5, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::MultiTaskElasticNet::fit_tasks)
        .def("predict", &ingenuityml::linear_model::MultiTaskElasticNet::predict_tasks)
        .def("get_params", &ingenuityml::linear_model::MultiTaskElasticNet::get_params)
        .def("set_params", &ingenuityml::linear_model::MultiTaskElasticNet::set_params)
        .def("is_fitted", &ingenuityml::linear_model::MultiTaskElasticNet::is_fitted)
        .def("coef", [](const ingenuityml::linear_model::MultiTaskElasticNet& self) { return self.coef(); })
        .def("intercept", [](const ingenuityml::linear_model::MultiTaskElasticNet& self) { return self.intercept(); });

    py::class_<ingenuityml::linear_model::MultiTaskElasticNetCV, ingenuityml::Estimator, ingenuityml::Regressor>(linear_module, "MultiTaskElasticNetCV")
        .def(py::init<const std::vector<double>&, const std::vector<double>&, int, bool, int, double>(),
             py::arg("alphas") = std::vector<double>{0.1, 1.0, 10.0},
             py::arg("l1_ratios") = std::vector<double>{0.1, 0.5, 0.9},
             py::arg("cv") = 5, py::arg("fit_intercept") = true,
             py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::linear_model::MultiTaskElasticNetCV::fit_tasks)
        .def("predict", &ingenuityml::linear_model::MultiTaskElasticNetCV::predict_tasks)
        .def("get_params", &ingenuityml::linear_model::MultiTaskElasticNetCV::get_params)
        .def("set_params", &ingenuityml::linear_model::MultiTaskElasticNetCV::set_params)
        .def("is_fitted", &ingenuityml::linear_model::MultiTaskElasticNetCV::is_fitted)
        .def("best_alpha", &ingenuityml::linear_model::MultiTaskElasticNetCV::best_alpha)
        .def("best_l1_ratio", &ingenuityml::linear_model::MultiTaskElasticNetCV::best_l1_ratio)
        .def("coef", [](const ingenuityml::linear_model::MultiTaskElasticNetCV& self) { return self.coef(); })
        .def("intercept", [](const ingenuityml::linear_model::MultiTaskElasticNetCV& self) { return self.intercept(); });
    
    // Neighbors module
    py::module_ neighbors_module = m.def_submodule("neighbors", "Nearest neighbors");
    
    auto configure_neighbor_search = [](auto& model, int leaf_size, py::object metric_params) {
        bool has_p = false;
        double metric_p = 2.0;
        ingenuityml::VectorXd weights;
        if (!metric_params.is_none()) {
            py::dict params = metric_params.cast<py::dict>();
            if (params.contains("p")) {
                has_p = true;
                metric_p = params["p"].cast<double>();
            }
            if (params.contains("w") && !params["w"].is_none()) {
                weights = params["w"].cast<ingenuityml::VectorXd>();
            }
        }
        model.configure_search(leaf_size, has_p, metric_p, weights);
    };

    py::class_<ingenuityml::neighbors::KNeighborsClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(neighbors_module, "KNeighborsClassifier")
        .def(py::init([configure_neighbor_search](int n_neighbors, const std::string& weights, const std::string& algorithm, const std::string& metric, double p, int n_jobs, int leaf_size, py::object metric_params) {
                 ingenuityml::neighbors::KNeighborsClassifier model(n_neighbors, weights, algorithm, metric, p, n_jobs);
                 configure_neighbor_search(model, leaf_size, metric_params);
                 return model;
             }),
             py::arg("n_neighbors") = 5, py::arg("weights") = "uniform", py::arg("algorithm") = "auto",
             py::arg("metric") = "euclidean", py::arg("p") = 2, py::arg("n_jobs") = 1,
             py::arg("leaf_size") = 30, py::arg("metric_params") = py::none())
        .def("fit", &ingenuityml::neighbors::KNeighborsClassifier::fit)
        .def("predict", &ingenuityml::neighbors::KNeighborsClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::neighbors::KNeighborsClassifier::predict_proba)
        .def("decision_function", &ingenuityml::neighbors::KNeighborsClassifier::decision_function)
        .def("get_params", &ingenuityml::neighbors::KNeighborsClassifier::get_params)
        .def("set_params", &ingenuityml::neighbors::KNeighborsClassifier::set_params)
        .def("is_fitted", &ingenuityml::neighbors::KNeighborsClassifier::is_fitted)
        .def("save", &ingenuityml::neighbors::KNeighborsClassifier::save)
        .def("load", &ingenuityml::neighbors::KNeighborsClassifier::load);
    
    py::class_<ingenuityml::neighbors::NeighborhoodComponentsAnalysis, ingenuityml::Estimator, ingenuityml::Transformer>(
        neighbors_module, "NeighborhoodComponentsAnalysis")
        .def(py::init([](py::object n_components, const std::string& init, int max_iter, double tol) {
                 int components = n_components.is_none() ? -1 : n_components.cast<int>();
                 return ingenuityml::neighbors::NeighborhoodComponentsAnalysis(components, init, max_iter, tol);
             }),
             py::arg("n_components") = py::none(), py::arg("init") = "auto", py::arg("max_iter") = 50,
             py::arg("tol") = 1e-5)
        .def("fit", &ingenuityml::neighbors::NeighborhoodComponentsAnalysis::fit, py::arg("X"), py::arg("y"))
        .def("transform", &ingenuityml::neighbors::NeighborhoodComponentsAnalysis::transform)
        .def("fit_transform", &ingenuityml::neighbors::NeighborhoodComponentsAnalysis::fit_transform, py::arg("X"), py::arg("y"))
        .def("components", &ingenuityml::neighbors::NeighborhoodComponentsAnalysis::components)
        .def("n_iter", &ingenuityml::neighbors::NeighborhoodComponentsAnalysis::n_iter)
        .def("is_fitted", &ingenuityml::neighbors::NeighborhoodComponentsAnalysis::is_fitted);

    py::class_<ingenuityml::neighbors::KNeighborsRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(neighbors_module, "KNeighborsRegressor")
        .def(py::init([configure_neighbor_search](int n_neighbors, const std::string& weights, const std::string& algorithm, const std::string& metric, double p, int n_jobs, int leaf_size, py::object metric_params) {
                 ingenuityml::neighbors::KNeighborsRegressor model(n_neighbors, weights, algorithm, metric, p, n_jobs);
                 configure_neighbor_search(model, leaf_size, metric_params);
                 return model;
             }),
             py::arg("n_neighbors") = 5, py::arg("weights") = "uniform", py::arg("algorithm") = "auto",
             py::arg("metric") = "euclidean", py::arg("p") = 2, py::arg("n_jobs") = 1,
             py::arg("leaf_size") = 30, py::arg("metric_params") = py::none())
        .def("fit", &ingenuityml::neighbors::KNeighborsRegressor::fit)
        .def("predict", &ingenuityml::neighbors::KNeighborsRegressor::predict)
        .def("get_params", &ingenuityml::neighbors::KNeighborsRegressor::get_params)
        .def("set_params", &ingenuityml::neighbors::KNeighborsRegressor::set_params)
        .def("is_fitted", &ingenuityml::neighbors::KNeighborsRegressor::is_fitted)
        .def("save", &ingenuityml::neighbors::KNeighborsRegressor::save)
        .def("load", &ingenuityml::neighbors::KNeighborsRegressor::load);

    auto nearest_neighbors_fit = [](ingenuityml::neighbors::NearestNeighbors& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::neighbors::NearestNeighbors& {
        ingenuityml::VectorXd y_dummy = ingenuityml::VectorXd::Zero(X.rows());
        if (!y_py.is_none()) {
            y_dummy = y_py.cast<ingenuityml::VectorXd>();
        }
        self.fit(X, y_dummy);
        return self;
    };

    py::class_<ingenuityml::neighbors::NearestNeighbors, ingenuityml::Estimator>(neighbors_module, "NearestNeighbors")
        .def(py::init([configure_neighbor_search](int n_neighbors, double radius, const std::string& algorithm, const std::string& metric, double p, int n_jobs, int leaf_size, py::object metric_params) {
                 ingenuityml::neighbors::NearestNeighbors model(n_neighbors, radius, algorithm, metric, p, n_jobs);
                 configure_neighbor_search(model, leaf_size, metric_params);
                 return model;
             }),
             py::arg("n_neighbors") = 5, py::arg("radius") = 1.0, py::arg("algorithm") = "auto",
             py::arg("metric") = "euclidean", py::arg("p") = 2.0, py::arg("n_jobs") = 1,
             py::arg("leaf_size") = 30, py::arg("metric_params") = py::none())
        .def("fit", nearest_neighbors_fit, py::arg("X"), py::arg("y") = py::none())
        .def("kneighbors", &ingenuityml::neighbors::NearestNeighbors::kneighbors,
             py::arg("X"), py::arg("n_neighbors") = -1)
        .def("radius_neighbors", &ingenuityml::neighbors::NearestNeighbors::radius_neighbors,
             py::arg("X"), py::arg("radius") = -1.0)
        .def("radius_neighbors_graph", [](const ingenuityml::neighbors::NearestNeighbors& self, py::object X, py::object radius, const std::string& mode, bool sort_results) {
                 (void)sort_results;
                 ingenuityml::MatrixXd query = X.is_none() ? self.training() : X.cast<ingenuityml::MatrixXd>();
                 double used_radius = radius.is_none() ? -1.0 : radius.cast<double>();
                 return self.radius_neighbors_graph(query, used_radius, mode, X.is_none());
             }, py::arg("X") = py::none(), py::arg("radius") = py::none(), py::arg("mode") = "connectivity", py::arg("sort_results") = false)
        .def("get_params", &ingenuityml::neighbors::NearestNeighbors::get_params)
        .def("set_params", &ingenuityml::neighbors::NearestNeighbors::set_params)
        .def("is_fitted", &ingenuityml::neighbors::NearestNeighbors::is_fitted);

    py::class_<ingenuityml::neighbors::RadiusNeighborsClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(neighbors_module, "RadiusNeighborsClassifier")
        .def(py::init([configure_neighbor_search](double radius, const std::string& weights, const std::string& algorithm, const std::string& metric, double p, int n_jobs, int leaf_size, py::object metric_params, py::object outlier_label) {
                 ingenuityml::neighbors::RadiusNeighborsClassifier model(radius, weights, algorithm, metric, p, n_jobs);
                 configure_neighbor_search(model, leaf_size, metric_params);
                 if (outlier_label.is_none()) {
                     model.configure_outlier(0, 0.0);
                 } else if (py::isinstance<py::str>(outlier_label)) {
                     if (outlier_label.cast<std::string>() != "most_frequent") {
                         throw std::invalid_argument("outlier_label must be a label, 'most_frequent', or None");
                     }
                     model.configure_outlier(1, 0.0);
                 } else {
                     model.configure_outlier(2, outlier_label.cast<double>());
                 }
                 return model;
             }),
             py::arg("radius") = 1.0, py::arg("weights") = "uniform", py::arg("algorithm") = "auto",
             py::arg("metric") = "euclidean", py::arg("p") = 2, py::arg("n_jobs") = 1,
             py::arg("leaf_size") = 30, py::arg("metric_params") = py::none(), py::arg("outlier_label") = py::none())
        .def("fit", &ingenuityml::neighbors::RadiusNeighborsClassifier::fit)
        .def("predict", &ingenuityml::neighbors::RadiusNeighborsClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::neighbors::RadiusNeighborsClassifier::predict_proba)
        .def("decision_function", &ingenuityml::neighbors::RadiusNeighborsClassifier::decision_function)
        .def("get_params", &ingenuityml::neighbors::RadiusNeighborsClassifier::get_params)
        .def("set_params", &ingenuityml::neighbors::RadiusNeighborsClassifier::set_params)
        .def("is_fitted", &ingenuityml::neighbors::RadiusNeighborsClassifier::is_fitted);

    py::class_<ingenuityml::neighbors::RadiusNeighborsRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(neighbors_module, "RadiusNeighborsRegressor")
        .def(py::init([configure_neighbor_search](double radius, const std::string& weights, const std::string& algorithm, const std::string& metric, double p, int n_jobs, int leaf_size, py::object metric_params) {
                 ingenuityml::neighbors::RadiusNeighborsRegressor model(radius, weights, algorithm, metric, p, n_jobs);
                 configure_neighbor_search(model, leaf_size, metric_params);
                 return model;
             }),
             py::arg("radius") = 1.0, py::arg("weights") = "uniform", py::arg("algorithm") = "auto",
             py::arg("metric") = "euclidean", py::arg("p") = 2, py::arg("n_jobs") = 1,
             py::arg("leaf_size") = 30, py::arg("metric_params") = py::none())
        .def("fit", &ingenuityml::neighbors::RadiusNeighborsRegressor::fit)
        .def("predict", &ingenuityml::neighbors::RadiusNeighborsRegressor::predict)
        .def("get_params", &ingenuityml::neighbors::RadiusNeighborsRegressor::get_params)
        .def("set_params", &ingenuityml::neighbors::RadiusNeighborsRegressor::set_params)
        .def("is_fitted", &ingenuityml::neighbors::RadiusNeighborsRegressor::is_fitted);

    auto knn_transformer_fit = [](ingenuityml::neighbors::KNeighborsTransformer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::neighbors::KNeighborsTransformer& {
        ingenuityml::VectorXd y_dummy = ingenuityml::VectorXd::Zero(X.rows());
        if (!y_py.is_none()) {
            y_dummy = y_py.cast<ingenuityml::VectorXd>();
        }
        self.fit(X, y_dummy);
        return self;
    };
    auto knn_transformer_fit_transform = [](ingenuityml::neighbors::KNeighborsTransformer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) {
        ingenuityml::VectorXd y_dummy = ingenuityml::VectorXd::Zero(X.rows());
        if (!y_py.is_none()) {
            y_dummy = y_py.cast<ingenuityml::VectorXd>();
        }
        return self.fit_transform(X, y_dummy);
    };

    py::class_<ingenuityml::neighbors::KNeighborsTransformer, ingenuityml::Estimator, ingenuityml::Transformer>(neighbors_module, "KNeighborsTransformer")
        .def(py::init([configure_neighbor_search](int n_neighbors, const std::string& mode, const std::string& metric, double p, int n_jobs, const std::string& algorithm, int leaf_size, py::object metric_params) {
                 ingenuityml::neighbors::KNeighborsTransformer model(n_neighbors, mode, metric, p, n_jobs);
                 model.set_algorithm(algorithm);
                 configure_neighbor_search(model, leaf_size, metric_params);
                 return model;
             }),
             py::arg("n_neighbors") = 5, py::arg("mode") = "distance",
             py::arg("metric") = "euclidean", py::arg("p") = 2.0, py::arg("n_jobs") = 1,
             py::arg("algorithm") = "auto", py::arg("leaf_size") = 30, py::arg("metric_params") = py::none())
        .def("fit", knn_transformer_fit, py::arg("X"), py::arg("y") = py::none())
        .def("transform", &ingenuityml::neighbors::KNeighborsTransformer::transform)
        .def("inverse_transform", &ingenuityml::neighbors::KNeighborsTransformer::inverse_transform)
        .def("fit_transform", knn_transformer_fit_transform, py::arg("X"), py::arg("y") = py::none())
        .def("get_params", &ingenuityml::neighbors::KNeighborsTransformer::get_params)
        .def("set_params", &ingenuityml::neighbors::KNeighborsTransformer::set_params)
        .def("is_fitted", &ingenuityml::neighbors::KNeighborsTransformer::is_fitted);

    auto radius_transformer_fit = [](ingenuityml::neighbors::RadiusNeighborsTransformer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::neighbors::RadiusNeighborsTransformer& {
        ingenuityml::VectorXd y_dummy = ingenuityml::VectorXd::Zero(X.rows());
        if (!y_py.is_none()) {
            y_dummy = y_py.cast<ingenuityml::VectorXd>();
        }
        self.fit(X, y_dummy);
        return self;
    };
    auto radius_transformer_fit_transform = [](ingenuityml::neighbors::RadiusNeighborsTransformer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) {
        ingenuityml::VectorXd y_dummy = ingenuityml::VectorXd::Zero(X.rows());
        if (!y_py.is_none()) {
            y_dummy = y_py.cast<ingenuityml::VectorXd>();
        }
        return self.fit_transform(X, y_dummy);
    };

    py::class_<ingenuityml::neighbors::RadiusNeighborsTransformer, ingenuityml::Estimator, ingenuityml::Transformer>(neighbors_module, "RadiusNeighborsTransformer")
        .def(py::init([configure_neighbor_search](double radius, const std::string& mode, const std::string& metric, double p, int n_jobs, const std::string& algorithm, int leaf_size, py::object metric_params) {
                 ingenuityml::neighbors::RadiusNeighborsTransformer model(radius, mode, metric, p, n_jobs);
                 model.set_algorithm(algorithm);
                 configure_neighbor_search(model, leaf_size, metric_params);
                 return model;
             }),
             py::arg("radius") = 1.0, py::arg("mode") = "distance",
             py::arg("metric") = "euclidean", py::arg("p") = 2.0, py::arg("n_jobs") = 1,
             py::arg("algorithm") = "auto", py::arg("leaf_size") = 30, py::arg("metric_params") = py::none())
        .def("fit", radius_transformer_fit, py::arg("X"), py::arg("y") = py::none())
        .def("transform", &ingenuityml::neighbors::RadiusNeighborsTransformer::transform)
        .def("inverse_transform", &ingenuityml::neighbors::RadiusNeighborsTransformer::inverse_transform)
        .def("fit_transform", radius_transformer_fit_transform, py::arg("X"), py::arg("y") = py::none())
        .def("get_params", &ingenuityml::neighbors::RadiusNeighborsTransformer::get_params)
        .def("set_params", &ingenuityml::neighbors::RadiusNeighborsTransformer::set_params)
        .def("is_fitted", &ingenuityml::neighbors::RadiusNeighborsTransformer::is_fitted);

    py::class_<ingenuityml::neighbors::NearestCentroid, ingenuityml::Estimator, ingenuityml::Classifier>(m, "NearestCentroid")
        .def(py::init([](const std::string& metric, double p, py::object shrink_threshold, py::object priors) {
                 const bool has_shrink = !shrink_threshold.is_none();
                 const double threshold = has_shrink ? shrink_threshold.cast<double>() : 0.0;
                 std::string mode = "uniform";
                 ingenuityml::VectorXd supplied;
                 if (py::isinstance<py::str>(priors)) {
                     mode = priors.cast<std::string>();
                 } else if (!priors.is_none()) {
                     std::vector<double> values = priors.cast<std::vector<double>>();
                     supplied = ingenuityml::VectorXd::Map(values.data(), static_cast<Eigen::Index>(values.size()));
                     mode = "array";
                 }
                 return ingenuityml::neighbors::NearestCentroid(metric, p, has_shrink, threshold, mode, supplied);
             }),
             py::arg("metric") = "euclidean", py::arg("p") = 2.0,
             py::arg("shrink_threshold") = py::none(), py::arg("priors") = "uniform")
        .def("fit", &ingenuityml::neighbors::NearestCentroid::fit)
        .def("predict", &ingenuityml::neighbors::NearestCentroid::predict_classes)
        .def("predict_proba", &ingenuityml::neighbors::NearestCentroid::predict_proba)
        .def("predict_log_proba", &ingenuityml::neighbors::NearestCentroid::predict_log_proba)
        .def("decision_function", &ingenuityml::neighbors::NearestCentroid::decision_function)
        .def("get_params", &ingenuityml::neighbors::NearestCentroid::get_params)
        .def("set_params", &ingenuityml::neighbors::NearestCentroid::set_params)
        .def("is_fitted", &ingenuityml::neighbors::NearestCentroid::is_fitted);
    
    // Tree module
    py::module_ tree_module = m.def_submodule("tree", "Decision trees");
    
    py::class_<ingenuityml::tree::DecisionTreeClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(tree_module, "DecisionTreeClassifier")
        .def(py::init<std::string, int, int, int, double, int, int, const std::string&, double, int, const std::string&,
                      const std::vector<int>&, const std::vector<double>&, double, const std::vector<int>&>(),
             py::arg("criterion") = "gini", py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("min_impurity_decrease") = 0.0,
             py::arg("random_state") = -1, py::arg("max_features") = -1, py::arg("splitter") = "best",
             py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("class_weight") = "none", py::arg("class_weight_labels") = std::vector<int>{},
             py::arg("class_weight_values") = std::vector<double>{}, py::arg("ccp_alpha") = 0.0,
             py::arg("monotonic_cst") = std::vector<int>{})
        .def("fit", [](ingenuityml::tree::DecisionTreeClassifier& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::tree::DecisionTreeClassifier& {
                 if (sample_weight.is_none()) self.fit(X, y);
                 else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict", &ingenuityml::tree::DecisionTreeClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::tree::DecisionTreeClassifier::predict_proba)
        .def("predict_log_proba", &ingenuityml::tree::DecisionTreeClassifier::predict_log_proba)
        .def("apply", &ingenuityml::tree::DecisionTreeClassifier::apply)
        .def("decision_path", &ingenuityml::tree::DecisionTreeClassifier::decision_path)
        .def("decision_function", &ingenuityml::tree::DecisionTreeClassifier::decision_function)
        .def("get_params", &ingenuityml::tree::DecisionTreeClassifier::get_params)
        .def("set_params", &ingenuityml::tree::DecisionTreeClassifier::set_params)
        .def("is_fitted", &ingenuityml::tree::DecisionTreeClassifier::is_fitted)
        .def("save", &ingenuityml::tree::DecisionTreeClassifier::save)
        .def("load", &ingenuityml::tree::DecisionTreeClassifier::load);
    
    py::class_<ingenuityml::tree::DecisionTreeRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(tree_module, "DecisionTreeRegressor")
        .def(py::init<std::string, int, int, int, double, int, int, const std::string&, double, int, double, const std::vector<int>&>(),
             py::arg("criterion") = "mse", py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("min_impurity_decrease") = 0.0,
             py::arg("random_state") = -1, py::arg("max_features") = -1, py::arg("splitter") = "best",
             py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("ccp_alpha") = 0.0, py::arg("monotonic_cst") = std::vector<int>{})
        .def("fit", [](ingenuityml::tree::DecisionTreeRegressor& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::tree::DecisionTreeRegressor& {
                 if (sample_weight.is_none()) self.fit(X, y);
                 else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict", &ingenuityml::tree::DecisionTreeRegressor::predict)
        .def("apply", &ingenuityml::tree::DecisionTreeRegressor::apply)
        .def("decision_path", &ingenuityml::tree::DecisionTreeRegressor::decision_path)
        .def("get_params", &ingenuityml::tree::DecisionTreeRegressor::get_params)
        .def("set_params", &ingenuityml::tree::DecisionTreeRegressor::set_params)
        .def("is_fitted", &ingenuityml::tree::DecisionTreeRegressor::is_fitted)
        .def("save", &ingenuityml::tree::DecisionTreeRegressor::save)
        .def("load", &ingenuityml::tree::DecisionTreeRegressor::load);
    
    // Metrics module
    py::module_ metrics_module = m.def_submodule("metrics", "Evaluation metrics");
    
    // Classification metrics
    metrics_module.def("accuracy_score", &ingenuityml::metrics::accuracy_score);
    metrics_module.def("balanced_accuracy_score", &ingenuityml::metrics::balanced_accuracy_score);
    metrics_module.def("top_k_accuracy_score", &ingenuityml::metrics::top_k_accuracy_score, py::arg("y_true"), py::arg("y_score"), py::arg("k") = 5);
    metrics_module.def("roc_auc_score", 
        [](const ingenuityml::VectorXi& y_true, const ingenuityml::VectorXd& y_score) {
            return ingenuityml::metrics::roc_auc_score(y_true, y_score);
        }, py::arg("y_true"), py::arg("y_score"));
    metrics_module.def("roc_auc_score_multiclass", &ingenuityml::metrics::roc_auc_score_multiclass, py::arg("y_true"), py::arg("y_score"), py::arg("average") = "macro");
    metrics_module.def("average_precision_score", &ingenuityml::metrics::average_precision_score);
    metrics_module.def("log_loss", &ingenuityml::metrics::log_loss);
    metrics_module.def("hinge_loss", &ingenuityml::metrics::hinge_loss);
    metrics_module.def("cohen_kappa_score", &ingenuityml::metrics::cohen_kappa_score);
    metrics_module.def("matthews_corrcoef", &ingenuityml::metrics::matthews_corrcoef);
    metrics_module.def("hamming_loss", &ingenuityml::metrics::hamming_loss);
    metrics_module.def("jaccard_score", &ingenuityml::metrics::jaccard_score, py::arg("y_true"), py::arg("y_pred"), py::arg("average") = "macro");
    metrics_module.def("zero_one_loss", &ingenuityml::metrics::zero_one_loss);
    metrics_module.def("brier_score_loss", &ingenuityml::metrics::brier_score_loss);
    metrics_module.def("precision_score", &ingenuityml::metrics::precision_score, py::arg("y_true"), py::arg("y_pred"), py::arg("average") = "macro");
    metrics_module.def("recall_score", &ingenuityml::metrics::recall_score, py::arg("y_true"), py::arg("y_pred"), py::arg("average") = "macro");
    metrics_module.def("f1_score", &ingenuityml::metrics::f1_score, py::arg("y_true"), py::arg("y_pred"), py::arg("average") = "macro");
    metrics_module.def("confusion_matrix", &ingenuityml::metrics::confusion_matrix);
    metrics_module.def("classification_report", &ingenuityml::metrics::classification_report);
    
    // Regression metrics
    metrics_module.def("mean_squared_error", &ingenuityml::metrics::mean_squared_error);
    metrics_module.def("root_mean_squared_error", &ingenuityml::metrics::root_mean_squared_error);
    metrics_module.def("mean_absolute_error", &ingenuityml::metrics::mean_absolute_error);
    metrics_module.def("median_absolute_error", &ingenuityml::metrics::median_absolute_error);
    metrics_module.def("max_error", &ingenuityml::metrics::max_error);
    metrics_module.def("mean_poisson_deviance", &ingenuityml::metrics::mean_poisson_deviance);
    metrics_module.def("mean_gamma_deviance", &ingenuityml::metrics::mean_gamma_deviance);
    metrics_module.def("mean_tweedie_deviance", &ingenuityml::metrics::mean_tweedie_deviance, py::arg("y_true"), py::arg("y_pred"), py::arg("power") = 0.0);
    metrics_module.def("d2_tweedie_score", &ingenuityml::metrics::d2_tweedie_score, py::arg("y_true"), py::arg("y_pred"), py::arg("power") = 0.0);
    metrics_module.def("d2_pinball_score", &ingenuityml::metrics::d2_pinball_score, py::arg("y_true"), py::arg("y_pred"), py::arg("alpha") = 0.5);
    metrics_module.def("d2_absolute_error_score", &ingenuityml::metrics::d2_absolute_error_score);
    metrics_module.def("r2_score", &ingenuityml::metrics::r2_score);
    metrics_module.def("explained_variance_score", &ingenuityml::metrics::explained_variance_score);
    metrics_module.def("mean_absolute_percentage_error", &ingenuityml::metrics::mean_absolute_percentage_error);
    
    // Clustering metrics
    metrics_module.def("silhouette_score", &ingenuityml::metrics::silhouette_score);
    metrics_module.def("silhouette_samples", &ingenuityml::metrics::silhouette_samples);
    metrics_module.def("calinski_harabasz_score", &ingenuityml::metrics::calinski_harabasz_score);
    metrics_module.def("davies_bouldin_score", &ingenuityml::metrics::davies_bouldin_score);
    
    // Clustering comparison metrics
    metrics_module.def("adjusted_rand_score", &ingenuityml::metrics::adjusted_rand_score);
    metrics_module.def("adjusted_mutual_info_score", &ingenuityml::metrics::adjusted_mutual_info_score);
    metrics_module.def("normalized_mutual_info_score", &ingenuityml::metrics::normalized_mutual_info_score);
    metrics_module.def("homogeneity_score", &ingenuityml::metrics::homogeneity_score);
    metrics_module.def("completeness_score", &ingenuityml::metrics::completeness_score);
    metrics_module.def("v_measure_score", &ingenuityml::metrics::v_measure_score);
    metrics_module.def("fowlkes_mallows_score", &ingenuityml::metrics::fowlkes_mallows_score);
    metrics_module.def("roc_curve", &ingenuityml::metrics::roc_curve,
                       py::arg("y_true"), py::arg("y_score"), py::arg("pos_label") = 1,
                       py::arg("drop_intermediate") = true);
    metrics_module.def("precision_recall_curve", &ingenuityml::metrics::precision_recall_curve,
                       py::arg("y_true"), py::arg("y_score"), py::arg("pos_label") = 1,
                       py::arg("drop_intermediate") = false);
    metrics_module.def("auc", &ingenuityml::metrics::auc);
    py::class_<ingenuityml::metrics::Scorer>(metrics_module, "Scorer")
        .def("score", &ingenuityml::metrics::Scorer::score)
        .def("__call__", &ingenuityml::metrics::Scorer::score)
        .def_property_readonly("greater_is_better", &ingenuityml::metrics::Scorer::greater_is_better);
    metrics_module.def("make_scorer", &ingenuityml::metrics::make_scorer,
                       py::arg("name"), py::arg("greater_is_better") = true);
    metrics_module.def("euclidean_distances", &ingenuityml::metrics::euclidean_distances);
    metrics_module.def("cosine_similarity", &ingenuityml::metrics::cosine_similarity);
    
    py::module_ text_module = m.def_submodule("feature_extraction", "Text and dict feature extraction");
    text_module.def("murmurhash3_32", &ingenuityml::feature_extraction::murmurhash3_bytes_s32,
                    py::arg("key"), py::arg("seed") = 0);

    py::class_<ingenuityml::feature_extraction::CountVectorizer, ingenuityml::Estimator, ingenuityml::Transformer>(text_module, "CountVectorizer")
        .def(py::init<bool, bool, int, int>(), py::arg("lowercase") = true, py::arg("binary") = false,
             py::arg("min_n") = 1, py::arg("max_n") = 1)
        .def("fit", [](ingenuityml::feature_extraction::CountVectorizer& self, const std::vector<std::string>& documents) {
            return self.fit_documents(documents);
        })
        .def("transform", &ingenuityml::feature_extraction::CountVectorizer::transform_documents)
        .def("fit_transform", &ingenuityml::feature_extraction::CountVectorizer::fit_transform_documents)
        .def("vocabulary", &ingenuityml::feature_extraction::CountVectorizer::vocabulary)
        .def("is_fitted", &ingenuityml::feature_extraction::CountVectorizer::is_fitted);

    py::class_<ingenuityml::feature_extraction::TfidfTransformer, ingenuityml::Estimator, ingenuityml::Transformer>(text_module, "TfidfTransformer")
        .def(py::init<const std::string&, bool, bool, bool>(), py::arg("norm") = "l2", py::arg("use_idf") = true,
             py::arg("smooth_idf") = true, py::arg("sublinear_tf") = false)
        .def("fit", &ingenuityml::feature_extraction::TfidfTransformer::fit)
        .def("transform", &ingenuityml::feature_extraction::TfidfTransformer::transform)
        .def("fit_transform", &ingenuityml::feature_extraction::TfidfTransformer::fit_transform)
        .def("idf", &ingenuityml::feature_extraction::TfidfTransformer::idf)
        .def("is_fitted", &ingenuityml::feature_extraction::TfidfTransformer::is_fitted);

    py::class_<ingenuityml::feature_extraction::TfidfVectorizer, ingenuityml::Estimator, ingenuityml::Transformer>(text_module, "TfidfVectorizer")
        .def(py::init<bool, bool, int, int, bool, bool, bool, bool>(), py::arg("lowercase") = true, py::arg("binary") = false,
             py::arg("min_n") = 1, py::arg("max_n") = 1, py::arg("norm_l2") = true, py::arg("use_idf") = true,
             py::arg("smooth_idf") = true, py::arg("sublinear_tf") = false)
        .def("fit", [](ingenuityml::feature_extraction::TfidfVectorizer& self, const std::vector<std::string>& documents) {
            return self.fit_documents(documents);
        })
        .def("transform", &ingenuityml::feature_extraction::TfidfVectorizer::transform_documents)
        .def("fit_transform", &ingenuityml::feature_extraction::TfidfVectorizer::fit_transform_documents)
        .def("vocabulary", &ingenuityml::feature_extraction::TfidfVectorizer::vocabulary)
        .def("idf", &ingenuityml::feature_extraction::TfidfVectorizer::idf)
        .def("is_fitted", &ingenuityml::feature_extraction::TfidfVectorizer::is_fitted);

    py::class_<ingenuityml::feature_extraction::HashingVectorizer, ingenuityml::Estimator, ingenuityml::Transformer>(text_module, "HashingVectorizer")
        .def(py::init<int, bool, bool, bool, bool, int, int>(), py::arg("n_features") = 1048576, py::arg("lowercase") = true,
             py::arg("binary") = false, py::arg("alternate_sign") = true, py::arg("norm_l2") = true,
             py::arg("min_n") = 1, py::arg("max_n") = 1)
        .def("fit_transform", &ingenuityml::feature_extraction::HashingVectorizer::fit_transform_documents)
        .def("transform", &ingenuityml::feature_extraction::HashingVectorizer::transform_documents);

    auto expand_feature_dicts = [](py::handle raw, const std::string& separator) {
        std::vector<std::map<std::string, double>> rows;
        for (py::handle row : raw) {
            std::map<std::string, double> features;
            for (auto item : row.cast<py::dict>()) {
                std::string key = py::str(item.first);
                py::handle value = item.second;
                auto add_named = [&](const std::string& name, double amount) {
                    features[name] += amount;
                };
                if (py::isinstance<py::str>(value)) {
                    add_named(key + separator + value.cast<std::string>(), 1.0);
                } else if (py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value)) {
                    for (py::handle part : value) {
                        if (!py::isinstance<py::str>(part)) {
                            throw std::invalid_argument("DictVectorizer iterable values must contain strings");
                        }
                        add_named(key + separator + part.cast<std::string>(), 1.0);
                    }
                } else {
                    add_named(key, value.cast<double>());
                }
            }
            rows.push_back(std::move(features));
        }
        return rows;
    };
    auto materialize_dict_matrix = [](const ingenuityml::feature_extraction::DictVectorizer& self, const ingenuityml::MatrixXd& encoded) {
        if (!self.sparse()) {
            return py::cast(encoded);
        }
        return py::module_::import("scipy.sparse").attr("csr_matrix")(py::cast(encoded));
    };
    py::class_<ingenuityml::feature_extraction::DictVectorizer, ingenuityml::Estimator, ingenuityml::Transformer>(text_module, "DictVectorizer")
        .def(py::init<bool, const std::string&, bool>(), py::arg("sort") = true, py::arg("separator") = "=", py::arg("sparse") = false)
        .def("fit", [expand_feature_dicts](ingenuityml::feature_extraction::DictVectorizer& self, py::handle rows) {
            return self.fit_rows(expand_feature_dicts(rows, self.separator()));
        })
        .def("transform", [expand_feature_dicts, materialize_dict_matrix](const ingenuityml::feature_extraction::DictVectorizer& self, py::handle rows) {
            return materialize_dict_matrix(self, self.transform_rows(expand_feature_dicts(rows, self.separator())));
        })
        .def("fit_transform", [expand_feature_dicts, materialize_dict_matrix](ingenuityml::feature_extraction::DictVectorizer& self, py::handle rows) {
            self.fit_rows(expand_feature_dicts(rows, self.separator()));
            return materialize_dict_matrix(self, self.transform_rows(expand_feature_dicts(rows, self.separator())));
        })
        .def("inverse_transform", [](const ingenuityml::feature_extraction::DictVectorizer& self, py::object encoded) {
            ingenuityml::MatrixXd dense = py::hasattr(encoded, "toarray")
                ? encoded.attr("toarray")().cast<ingenuityml::MatrixXd>()
                : encoded.cast<ingenuityml::MatrixXd>();
            return self.inverse_rows(dense);
        })
        .def("feature_names", &ingenuityml::feature_extraction::DictVectorizer::feature_names);

    py::class_<ingenuityml::feature_extraction::FeatureHasher, ingenuityml::Estimator, ingenuityml::Transformer>(text_module, "FeatureHasher")
        .def(py::init<int, bool, const std::string&>(), py::arg("n_features") = 1048576,
             py::arg("alternate_sign") = true, py::arg("input_type") = "dict")
        .def("transform", [](const ingenuityml::feature_extraction::FeatureHasher& self, py::object raw) {
            if (self.input_type() == "dict") {
                return self.transform_rows(raw.cast<std::vector<std::map<std::string, double>>>());
            }
            if (self.input_type() == "pair") {
                return self.transform_pairs(raw.cast<std::vector<std::vector<std::pair<std::string, double>>>>());
            }
            return self.transform_tokens(raw.cast<std::vector<std::vector<std::string>>>());
        })
        .def("fit_transform", [](ingenuityml::feature_extraction::FeatureHasher& self, const std::vector<std::map<std::string, double>>& rows) {
            self.fit(ingenuityml::MatrixXd(), ingenuityml::VectorXd());
            return self.transform_rows(rows);
        });

    py::class_<ingenuityml::feature_extraction::PatchExtractor, ingenuityml::Estimator, ingenuityml::Transformer>(text_module, "PatchExtractor")
        .def(py::init([](py::object patch_size, py::object max_patches, py::object random_state) {
                 int patch_height = -1;
                 int patch_width = -1;
                 if (!patch_size.is_none()) {
                     auto size = patch_size.cast<std::vector<int>>();
                     if (size.size() != 2) {
                         throw std::invalid_argument("patch_size must be a pair of integers");
                     }
                     patch_height = size[0];
                     patch_width = size[1];
                 }
                 bool limit = false;
                 bool proportion = false;
                 int maximum = 0;
                 double fraction = 0.0;
                 if (!max_patches.is_none()) {
                     limit = true;
                     proportion = !py::isinstance<py::int_>(max_patches);
                     if (proportion) {
                         fraction = max_patches.cast<double>();
                     } else {
                         maximum = max_patches.cast<int>();
                     }
                 }
                 int seed = random_state.is_none() ? -1 : random_state.cast<int>();
                 return ingenuityml::feature_extraction::PatchExtractor(patch_height, patch_width, limit, proportion,
                                                                        maximum, fraction, seed);
             }),
             py::arg("patch_size") = py::none(), py::arg("max_patches") = py::none(),
             py::arg("random_state") = py::none())
        .def("fit", [](ingenuityml::feature_extraction::PatchExtractor& self, py::object, py::object) {
            self.mark_fitted();
            return self;
        })
        .def("transform", [](ingenuityml::feature_extraction::PatchExtractor& self, py::array_t<double, py::array::c_style | py::array::forcecast> images) {
            py::buffer_info info = images.request();
            if (info.ndim != 3 && info.ndim != 4) {
                throw std::invalid_argument("PatchExtractor expects images of shape (n, height, width) or (n, height, width, channels)");
            }
            int channels = info.ndim == 4 ? static_cast<int>(info.shape[3]) : 1;
            auto batch = self.extract(static_cast<double*>(info.ptr), static_cast<int>(info.shape[0]),
                                      static_cast<int>(info.shape[1]), static_cast<int>(info.shape[2]), channels);
            std::vector<py::ssize_t> shape;
            shape.reserve(batch.shape.size());
            for (int axis : batch.shape) {
                shape.push_back(static_cast<py::ssize_t>(axis));
            }
            py::array_t<double> result(shape);
            if (!batch.values.empty()) {
                std::copy(batch.values.begin(), batch.values.end(), result.mutable_data());
            }
            return result;
        })
        .def("fit_transform", [](ingenuityml::feature_extraction::PatchExtractor& self, py::array_t<double, py::array::c_style | py::array::forcecast> images) {
            self.mark_fitted();
            py::buffer_info info = images.request();
            if (info.ndim != 3 && info.ndim != 4) {
                throw std::invalid_argument("PatchExtractor expects images of shape (n, height, width) or (n, height, width, channels)");
            }
            int channels = info.ndim == 4 ? static_cast<int>(info.shape[3]) : 1;
            auto batch = self.extract(static_cast<double*>(info.ptr), static_cast<int>(info.shape[0]),
                                      static_cast<int>(info.shape[1]), static_cast<int>(info.shape[2]), channels);
            std::vector<py::ssize_t> shape;
            for (int axis : batch.shape) {
                shape.push_back(static_cast<py::ssize_t>(axis));
            }
            py::array_t<double> result(shape);
            if (!batch.values.empty()) {
                std::copy(batch.values.begin(), batch.values.end(), result.mutable_data());
            }
            return result;
        })
        .def("is_fitted", &ingenuityml::feature_extraction::PatchExtractor::is_fitted);

    // Preprocessing module
    py::module_ preprocessing_module = m.def_submodule("preprocessing", "Data preprocessing");
    
    py::class_<ingenuityml::preprocessing::StandardScaler, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "StandardScaler")
        .def(py::init<bool, bool>(), py::arg("with_mean") = true, py::arg("with_std") = true)
        .def("fit", [](ingenuityml::preprocessing::StandardScaler& self, const ingenuityml::MatrixXd& X, py::object y, py::object sample_weight) -> ingenuityml::preprocessing::StandardScaler& {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : y.cast<ingenuityml::VectorXd>();
                 if (sample_weight.is_none()) self.fit(X, target);
                 else self.fit(X, target, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y") = py::none(), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [](ingenuityml::preprocessing::StandardScaler& self, const ingenuityml::MatrixXd& X, py::object y, py::object sample_weight) -> ingenuityml::preprocessing::StandardScaler& {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : y.cast<ingenuityml::VectorXd>();
                 ingenuityml::VectorXd weight = sample_weight.is_none() ? ingenuityml::VectorXd() : sample_weight.cast<ingenuityml::VectorXd>();
                 self.partial_fit(X, target, weight);
                 return self;
             }, py::arg("X"), py::arg("y") = py::none(), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("transform", &ingenuityml::preprocessing::StandardScaler::transform)
        .def("transform", [](ingenuityml::preprocessing::StandardScaler& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y) {
            (void)y;
            return self.transform(X);
        })
        .def("inverse_transform", &ingenuityml::preprocessing::StandardScaler::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::StandardScaler::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::StandardScaler::get_params)
        .def("set_params", &ingenuityml::preprocessing::StandardScaler::set_params)
        .def("set_params", [](ingenuityml::preprocessing::StandardScaler& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::preprocessing::StandardScaler::is_fitted)
        .def("mean", &ingenuityml::preprocessing::StandardScaler::mean)
        .def("scale", &ingenuityml::preprocessing::StandardScaler::scale)
        .def_property_readonly("mean_", &ingenuityml::preprocessing::StandardScaler::mean)
        .def_property_readonly("scale_", &ingenuityml::preprocessing::StandardScaler::scale)
        .def("save", &ingenuityml::preprocessing::StandardScaler::save)
        .def("load", &ingenuityml::preprocessing::StandardScaler::load);
    
    py::class_<ingenuityml::preprocessing::MinMaxScaler, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "MinMaxScaler")
        .def(py::init([](py::object feature_range, double feature_range_min, double feature_range_max, bool clip) {
            double lower = feature_range_min;
            double upper = feature_range_max;
            if (!feature_range.is_none()) {
                std::vector<double> bounds = feature_range.cast<std::vector<double>>();
                if (bounds.size() != 2) throw std::invalid_argument("feature_range must contain two values");
                lower = bounds[0];
                upper = bounds[1];
            }
            return ingenuityml::preprocessing::MinMaxScaler(lower, upper, clip);
        }), py::arg("feature_range") = py::none(), py::arg("feature_range_min") = 0.0,
            py::arg("feature_range_max") = 1.0, py::arg("clip") = false)
        .def("fit", &ingenuityml::preprocessing::MinMaxScaler::fit)
        .def("partial_fit", &ingenuityml::preprocessing::MinMaxScaler::partial_fit, py::arg("X"), py::arg("y"))
        .def("transform", &ingenuityml::preprocessing::MinMaxScaler::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::MinMaxScaler::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::MinMaxScaler::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::MinMaxScaler::get_params)
        .def("set_params", &ingenuityml::preprocessing::MinMaxScaler::set_params)
        .def("set_params", [](ingenuityml::preprocessing::MinMaxScaler& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::preprocessing::MinMaxScaler::is_fitted)
        .def("data_min", &ingenuityml::preprocessing::MinMaxScaler::data_min)
        .def("data_max", &ingenuityml::preprocessing::MinMaxScaler::data_max)
        .def("scale", &ingenuityml::preprocessing::MinMaxScaler::scale)
        .def("min", &ingenuityml::preprocessing::MinMaxScaler::min);

    py::class_<ingenuityml::preprocessing::TargetEncoder, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "TargetEncoder")
        .def(py::init([](double smooth, int cv, bool auto_smooth, bool shuffle, int random_state, py::object categories, const std::string& target_type) {
                 std::vector<std::vector<double>> supplied;
                 if (!categories.is_none()) {
                     for (py::handle column : categories) {
                         supplied.push_back(column.cast<std::vector<double>>());
                     }
                 }
                 return ingenuityml::preprocessing::TargetEncoder(
                     smooth, cv, auto_smooth, shuffle, random_state, supplied, target_type);
             }), py::arg("smooth") = 1.0, py::arg("cv") = 5,
             py::arg("auto_smooth") = false, py::arg("shuffle") = false, py::arg("random_state") = -1,
             py::arg("categories") = py::none(), py::arg("target_type") = "auto")
        .def("fit", &ingenuityml::preprocessing::TargetEncoder::fit)
        .def("transform", &ingenuityml::preprocessing::TargetEncoder::transform)
        .def("fit_transform", &ingenuityml::preprocessing::TargetEncoder::fit_transform)
        .def("target_mean", &ingenuityml::preprocessing::TargetEncoder::target_mean)
        .def("encodings", &ingenuityml::preprocessing::TargetEncoder::encodings)
        .def("categories", &ingenuityml::preprocessing::TargetEncoder::categories)
        .def("is_fitted", &ingenuityml::preprocessing::TargetEncoder::is_fitted);

    py::class_<ingenuityml::preprocessing::RobustScaler, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "RobustScaler")
        .def(py::init([](bool with_centering, bool with_scaling, py::object quantile_range, bool unit_variance) {
            double lower = 25.0;
            double upper = 75.0;
            if (!quantile_range.is_none()) {
                std::vector<double> bounds = quantile_range.cast<std::vector<double>>();
                if (bounds.size() != 2) throw std::invalid_argument("quantile_range must contain two values");
                lower = bounds[0];
                upper = bounds[1];
            }
            return ingenuityml::preprocessing::RobustScaler(with_centering, with_scaling, lower, upper, unit_variance);
        }), py::arg("with_centering") = true, py::arg("with_scaling") = true,
            py::arg("quantile_range") = py::none(), py::arg("unit_variance") = false)
        .def("fit", &ingenuityml::preprocessing::RobustScaler::fit)
        .def("transform", &ingenuityml::preprocessing::RobustScaler::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::RobustScaler::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::RobustScaler::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::RobustScaler::get_params)
        .def("set_params", &ingenuityml::preprocessing::RobustScaler::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::RobustScaler::is_fitted);
    
    py::class_<ingenuityml::preprocessing::LabelEncoder, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "LabelEncoder")
        .def(py::init<>())
        .def("fit", &ingenuityml::preprocessing::LabelEncoder::fit)
        .def("transform", static_cast<ingenuityml::MatrixXd (ingenuityml::preprocessing::LabelEncoder::*)(const ingenuityml::MatrixXd&) const>(&ingenuityml::preprocessing::LabelEncoder::transform))
        .def("inverse_transform", static_cast<ingenuityml::MatrixXd (ingenuityml::preprocessing::LabelEncoder::*)(const ingenuityml::MatrixXd&) const>(&ingenuityml::preprocessing::LabelEncoder::inverse_transform))
        .def("fit_transform", &ingenuityml::preprocessing::LabelEncoder::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::LabelEncoder::get_params)
        .def("set_params", &ingenuityml::preprocessing::LabelEncoder::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::LabelEncoder::is_fitted)
        .def("n_classes", &ingenuityml::preprocessing::LabelEncoder::n_classes);

    py::class_<ingenuityml::preprocessing::OneHotEncoder, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "OneHotEncoder")
        .def(py::init([](const std::vector<std::vector<double>>& categories, const std::string& drop, bool sparse_output,
                         const std::string& handle_unknown, double min_frequency, int max_categories,
                         py::object feature_name_combiner, const std::vector<double>& drop_values) {
                 auto* encoder = new ingenuityml::preprocessing::OneHotEncoder(
                     categories, drop, sparse_output, handle_unknown, min_frequency, max_categories, "concat", drop_values);
                 if (py::isinstance<py::str>(feature_name_combiner)) {
                     if (feature_name_combiner.cast<std::string>() != "concat") {
                         throw std::invalid_argument("feature_name_combiner must be 'concat' or a callable");
                     }
                 } else if (py::hasattr(feature_name_combiner, "__call__")) {
                     encoder->set_feature_name_combiner(
                         [feature_name_combiner](const std::string& feature, const std::string& category) {
                             return feature_name_combiner(feature, category).cast<std::string>();
                         });
                 } else {
                     throw std::invalid_argument("feature_name_combiner must be 'concat' or a callable");
                 }
                 return encoder;
             }),
             py::arg("categories") = std::vector<std::vector<double>>{},
             py::arg("drop") = "",
             py::arg("sparse_output") = true,
             py::arg("handle_unknown") = "error",
             py::arg("min_frequency") = std::numeric_limits<double>::quiet_NaN(),
             py::arg("max_categories") = -1,
             py::arg("feature_name_combiner") = "concat",
             py::arg("drop_values") = std::vector<double>{})
        .def("fit", &ingenuityml::preprocessing::OneHotEncoder::fit)
        .def("transform", &ingenuityml::preprocessing::OneHotEncoder::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::OneHotEncoder::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::OneHotEncoder::fit_transform)
        .def("get_feature_names_out", &ingenuityml::preprocessing::OneHotEncoder::get_feature_names_out,
             py::arg("input_features") = std::vector<std::string>{})
        .def("get_params", &ingenuityml::preprocessing::OneHotEncoder::get_params)
        .def("set_params", &ingenuityml::preprocessing::OneHotEncoder::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::OneHotEncoder::is_fitted);

    py::class_<ingenuityml::preprocessing::OrdinalEncoder, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "OrdinalEncoder")
        .def(py::init([](const std::vector<std::vector<double>>& categories, const std::string& handle_unknown,
                         py::object unknown_value, double encoded_missing_value, double min_frequency, int max_categories) {
            std::optional<double> unknown;
            if (!unknown_value.is_none()) {
                unknown = unknown_value.cast<double>();
            }
            return new ingenuityml::preprocessing::OrdinalEncoder(
                categories, handle_unknown, unknown, encoded_missing_value, min_frequency, max_categories);
        }), py::arg("categories") = std::vector<std::vector<double>>{},
             py::arg("handle_unknown") = "error", py::arg("unknown_value") = py::none(),
             py::arg("encoded_missing_value") = std::numeric_limits<double>::quiet_NaN(),
             py::arg("min_frequency") = std::numeric_limits<double>::quiet_NaN(),
             py::arg("max_categories") = -1)
        .def("fit", &ingenuityml::preprocessing::OrdinalEncoder::fit)
        .def("transform", &ingenuityml::preprocessing::OrdinalEncoder::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::OrdinalEncoder::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::OrdinalEncoder::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::OrdinalEncoder::get_params)
        .def("set_params", &ingenuityml::preprocessing::OrdinalEncoder::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::OrdinalEncoder::is_fitted)
        .def("categories", &ingenuityml::preprocessing::OrdinalEncoder::categories);
    
    py::class_<ingenuityml::preprocessing::Normalizer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "Normalizer")
        .def(py::init<const std::string&>(), py::arg("norm") = "l2")
        .def("fit", &ingenuityml::preprocessing::Normalizer::fit)
        .def("transform", &ingenuityml::preprocessing::Normalizer::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::Normalizer::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::Normalizer::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::Normalizer::get_params)
        .def("set_params", &ingenuityml::preprocessing::Normalizer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::Normalizer::is_fitted);
    
    py::class_<ingenuityml::preprocessing::PolynomialFeatures, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "PolynomialFeatures")
        .def(py::init<int, bool, bool, const std::string&>(), py::arg("degree") = 2,
             py::arg("interaction_only") = false, py::arg("include_bias") = true, py::arg("order") = "C")
        .def("fit", &ingenuityml::preprocessing::PolynomialFeatures::fit)
        .def("transform", [](const ingenuityml::preprocessing::PolynomialFeatures& self, const ingenuityml::MatrixXd& X) {
            ingenuityml::MatrixXd transformed = self.transform(X);
            const py::ssize_t rows = transformed.rows();
            const py::ssize_t cols = transformed.cols();
            if (self.order() == "F") {
                py::array_t<double> array({rows, cols}, {static_cast<py::ssize_t>(sizeof(double)), rows * static_cast<py::ssize_t>(sizeof(double))});
                std::memcpy(array.mutable_data(), transformed.data(), sizeof(double) * static_cast<size_t>(rows * cols));
                return array;
            }
            py::array_t<double> array({rows, cols});
            auto view = array.mutable_unchecked<2>();
            for (py::ssize_t i = 0; i < rows; ++i) {
                for (py::ssize_t j = 0; j < cols; ++j) view(i, j) = transformed(i, j);
            }
            return array;
        })
        .def("inverse_transform", &ingenuityml::preprocessing::PolynomialFeatures::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::PolynomialFeatures::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::PolynomialFeatures::get_params)
        .def("set_params", &ingenuityml::preprocessing::PolynomialFeatures::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::PolynomialFeatures::is_fitted)
        .def("n_input_features", &ingenuityml::preprocessing::PolynomialFeatures::n_input_features)
        .def("n_output_features", &ingenuityml::preprocessing::PolynomialFeatures::n_output_features);
    
    py::class_<ingenuityml::preprocessing::SimpleImputer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "SimpleImputer")
        .def(py::init<const std::string&, double, double, bool, bool>(),
             py::arg("strategy") = "mean", py::arg("fill_value") = 0.0,
             py::arg("missing_values") = std::numeric_limits<double>::quiet_NaN(),
             py::arg("add_indicator") = false, py::arg("keep_empty_features") = false)
        .def("fit", &ingenuityml::preprocessing::SimpleImputer::fit)
        .def("transform", &ingenuityml::preprocessing::SimpleImputer::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::SimpleImputer::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::SimpleImputer::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::SimpleImputer::get_params)
        .def("set_params", &ingenuityml::preprocessing::SimpleImputer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::SimpleImputer::is_fitted)
        .def("statistics", &ingenuityml::preprocessing::SimpleImputer::statistics);
    
    // Model selection module
    py::module_ model_selection_module = m.def_submodule("model_selection", "Model selection utilities");
    
    // Base cross validator class
    py::class_<ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "BaseCrossValidator")
        .def("split", &ingenuityml::model_selection::BaseCrossValidator::split)
        .def("get_n_splits", &ingenuityml::model_selection::BaseCrossValidator::get_n_splits);

    auto param_map_from_py = [](const py::dict& param_dict) {
        std::map<std::string, std::vector<std::string>> params;
        for (auto item : param_dict) {
            std::string key = py::cast<std::string>(item.first);
            py::iterable values = py::cast<py::iterable>(item.second);
            std::vector<std::string> vals;
            for (auto v : values) {
                vals.push_back(py::str(v));
            }
            params[key] = vals;
        }
        return params;
    };

    py::class_<ingenuityml::model_selection::ParameterGrid>(model_selection_module, "ParameterGrid")
        .def(py::init([&](const py::dict& param_grid) {
            return new ingenuityml::model_selection::ParameterGrid(param_map_from_py(param_grid));
        }), py::arg("param_grid"))
        .def("grid", &ingenuityml::model_selection::ParameterGrid::grid)
        .def("size", &ingenuityml::model_selection::ParameterGrid::size);

    py::class_<ingenuityml::model_selection::ParameterSampler>(model_selection_module, "ParameterSampler")
        .def(py::init([&](const py::dict& param_distributions, int n_iter, int random_state) {
            return new ingenuityml::model_selection::ParameterSampler(param_map_from_py(param_distributions), n_iter, random_state);
        }), py::arg("param_distributions"), py::arg("n_iter") = 10, py::arg("random_state") = -1)
        .def("samples", &ingenuityml::model_selection::ParameterSampler::samples)
        .def("size", &ingenuityml::model_selection::ParameterSampler::size);
    
    model_selection_module.def("train_test_split", 
        [](const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, double test_size, double train_size, 
           int random_state, bool shuffle, const ingenuityml::VectorXd& stratify) {
            return ingenuityml::model_selection::train_test_split(X, y, test_size, train_size, random_state, shuffle, stratify);
        },
        py::arg("X"), py::arg("y"), py::arg("test_size") = 0.25, py::arg("train_size") = -1,
        py::arg("random_state") = -1, py::arg("shuffle") = true, py::arg("stratify") = ingenuityml::VectorXd());
    
    py::class_<ingenuityml::model_selection::KFold, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "KFold")
        .def(py::init<int, bool, int>(), py::arg("n_splits") = 5, py::arg("shuffle") = false, py::arg("random_state") = -1)
        .def("split", [](const ingenuityml::model_selection::KFold& self, const ingenuityml::MatrixXd& X) {
            return self.split(X);
        })
        .def("split", [](const ingenuityml::model_selection::KFold& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y) {
            return self.split(X, y);
        })
        .def("get_n_splits", &ingenuityml::model_selection::KFold::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::KFold::get_params)
        .def("set_params", &ingenuityml::model_selection::KFold::set_params);

    py::class_<ingenuityml::model_selection::StratifiedKFold, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "StratifiedKFold")
        .def(py::init<int, bool, int>(), py::arg("n_splits") = 5, py::arg("shuffle") = false, py::arg("random_state") = -1)
        .def("split", [](const ingenuityml::model_selection::StratifiedKFold& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y) {
            return self.split(X, y);
        })
        .def("get_n_splits", &ingenuityml::model_selection::StratifiedKFold::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::StratifiedKFold::get_params)
        .def("set_params", &ingenuityml::model_selection::StratifiedKFold::set_params);

    py::class_<ingenuityml::model_selection::GroupKFold>(model_selection_module, "GroupKFold")
        .def(py::init<int>(), py::arg("n_splits") = 5)
        .def("split", [](const ingenuityml::model_selection::GroupKFold& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, const ingenuityml::VectorXd& groups) {
            return self.split(X, y, groups);
        })
        .def("get_n_splits", &ingenuityml::model_selection::GroupKFold::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::GroupKFold::get_params)
        .def("set_params", &ingenuityml::model_selection::GroupKFold::set_params);

    py::class_<ingenuityml::model_selection::StratifiedGroupKFold>(model_selection_module, "StratifiedGroupKFold")
        .def(py::init<int, bool, int>(), py::arg("n_splits") = 5, py::arg("shuffle") = false, py::arg("random_state") = -1)
        .def("split", [](const ingenuityml::model_selection::StratifiedGroupKFold& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, const ingenuityml::VectorXd& groups) {
            return self.split(X, y, groups);
        })
        .def("get_n_splits", &ingenuityml::model_selection::StratifiedGroupKFold::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::StratifiedGroupKFold::get_params)
        .def("set_params", &ingenuityml::model_selection::StratifiedGroupKFold::set_params);

    py::class_<ingenuityml::model_selection::LeaveOneGroupOut>(model_selection_module, "LeaveOneGroupOut")
        .def(py::init<>())
        .def("split", [](const ingenuityml::model_selection::LeaveOneGroupOut& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, const ingenuityml::VectorXd& groups) {
            return self.split(X, y, groups);
        })
        .def("get_n_splits", py::overload_cast<>(&ingenuityml::model_selection::LeaveOneGroupOut::get_n_splits, py::const_))
        .def("get_n_splits", py::overload_cast<const ingenuityml::VectorXd&>(&ingenuityml::model_selection::LeaveOneGroupOut::get_n_splits, py::const_));

    py::class_<ingenuityml::model_selection::LeavePGroupsOut>(model_selection_module, "LeavePGroupsOut")
        .def(py::init<int>(), py::arg("n_groups") = 2)
        .def("split", [](const ingenuityml::model_selection::LeavePGroupsOut& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, const ingenuityml::VectorXd& groups) {
            return self.split(X, y, groups);
        })
        .def("get_n_splits", py::overload_cast<>(&ingenuityml::model_selection::LeavePGroupsOut::get_n_splits, py::const_))
        .def("get_n_splits", py::overload_cast<const ingenuityml::VectorXd&>(&ingenuityml::model_selection::LeavePGroupsOut::get_n_splits, py::const_))
        .def("get_params", &ingenuityml::model_selection::LeavePGroupsOut::get_params);

    py::class_<ingenuityml::model_selection::RepeatedKFold, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "RepeatedKFold")
        .def(py::init<int, int, int>(), py::arg("n_splits") = 5, py::arg("n_repeats") = 10, py::arg("random_state") = -1)
        .def("split", [](const ingenuityml::model_selection::RepeatedKFold& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y) {
            return self.split(X, y);
        })
        .def("get_n_splits", &ingenuityml::model_selection::RepeatedKFold::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::RepeatedKFold::get_params)
        .def("set_params", &ingenuityml::model_selection::RepeatedKFold::set_params);

    py::class_<ingenuityml::model_selection::RepeatedStratifiedKFold, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "RepeatedStratifiedKFold")
        .def(py::init<int, int, int>(), py::arg("n_splits") = 5, py::arg("n_repeats") = 10, py::arg("random_state") = -1)
        .def("split", [](const ingenuityml::model_selection::RepeatedStratifiedKFold& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y) {
            return self.split(X, y);
        })
        .def("get_n_splits", &ingenuityml::model_selection::RepeatedStratifiedKFold::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::RepeatedStratifiedKFold::get_params)
        .def("set_params", &ingenuityml::model_selection::RepeatedStratifiedKFold::set_params);

    py::class_<ingenuityml::model_selection::ShuffleSplit, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "ShuffleSplit")
        .def(py::init<int, double, double, int>(), py::arg("n_splits") = 10, py::arg("test_size") = 0.1, py::arg("train_size") = -1.0, py::arg("random_state") = -1)
        .def("split", [](const ingenuityml::model_selection::ShuffleSplit& self, const ingenuityml::MatrixXd& X) {
            return self.split(X);
        })
        .def("get_n_splits", &ingenuityml::model_selection::ShuffleSplit::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::ShuffleSplit::get_params)
        .def("set_params", &ingenuityml::model_selection::ShuffleSplit::set_params);

    py::class_<ingenuityml::model_selection::StratifiedShuffleSplit, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "StratifiedShuffleSplit")
        .def(py::init<int, double, double, int>(), py::arg("n_splits") = 10, py::arg("test_size") = 0.1, py::arg("train_size") = -1.0, py::arg("random_state") = -1)
        .def("split", [](const ingenuityml::model_selection::StratifiedShuffleSplit& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y) {
            return self.split(X, y);
        })
        .def("get_n_splits", &ingenuityml::model_selection::StratifiedShuffleSplit::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::StratifiedShuffleSplit::get_params)
        .def("set_params", &ingenuityml::model_selection::StratifiedShuffleSplit::set_params);

    py::class_<ingenuityml::model_selection::GroupShuffleSplit>(model_selection_module, "GroupShuffleSplit")
        .def(py::init<int, double, double, int>(), py::arg("n_splits") = 5, py::arg("test_size") = 0.2, py::arg("train_size") = -1.0, py::arg("random_state") = -1)
        .def("split", [](const ingenuityml::model_selection::GroupShuffleSplit& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, const ingenuityml::VectorXd& groups) {
            return self.split(X, y, groups);
        })
        .def("get_n_splits", &ingenuityml::model_selection::GroupShuffleSplit::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::GroupShuffleSplit::get_params)
        .def("set_params", &ingenuityml::model_selection::GroupShuffleSplit::set_params);

    py::class_<ingenuityml::model_selection::PredefinedSplit, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "PredefinedSplit")
        .def(py::init<const std::vector<int>&>(), py::arg("test_fold"))
        .def("split", [](const ingenuityml::model_selection::PredefinedSplit& self, const ingenuityml::MatrixXd& X) {
            return self.split(X);
        })
        .def("get_n_splits", &ingenuityml::model_selection::PredefinedSplit::get_n_splits)
        .def("test_fold", &ingenuityml::model_selection::PredefinedSplit::test_fold);

    py::class_<ingenuityml::model_selection::LeaveOneOut, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "LeaveOneOut")
        .def(py::init<>())
        .def("split", [](const ingenuityml::model_selection::LeaveOneOut& self, const ingenuityml::MatrixXd& X) {
            return self.split(X);
        })
        .def("get_n_splits", &ingenuityml::model_selection::LeaveOneOut::get_n_splits);

    py::class_<ingenuityml::model_selection::LeavePOut, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "LeavePOut")
        .def(py::init<int>(), py::arg("p") = 2)
        .def("split", [](const ingenuityml::model_selection::LeavePOut& self, const ingenuityml::MatrixXd& X) {
            return self.split(X);
        })
        .def("get_n_splits", &ingenuityml::model_selection::LeavePOut::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::LeavePOut::get_params)
        .def("set_params", &ingenuityml::model_selection::LeavePOut::set_params);
    
    // Helper function for cross_val_score
    auto cross_val_score_wrapper = [](py::object estimator, py::array_t<double> X_array, py::array_t<double> y_array, 
                                      py::object cv, const std::string& scoring) {
        // Convert numpy arrays to Eigen types
        py::buffer_info X_buf = X_array.request();
        py::buffer_info y_buf = y_array.request();
        
        if (X_buf.ndim != 2) {
            throw std::runtime_error("X must be a 2D array");
        }
        if (y_buf.ndim != 1) {
            throw std::runtime_error("y must be a 1D array");
        }
        
        ingenuityml::MatrixXd X = Eigen::Map<ingenuityml::MatrixXd>(static_cast<double*>(X_buf.ptr), X_buf.shape[0], X_buf.shape[1]);
        ingenuityml::VectorXd y = Eigen::Map<ingenuityml::VectorXd>(static_cast<double*>(y_buf.ptr), y_buf.shape[0]);
        
        // Cast estimator to the correct type
        ingenuityml::Estimator& est = estimator.cast<ingenuityml::Estimator&>();
        const ingenuityml::model_selection::BaseCrossValidator& cv_obj = cv.cast<const ingenuityml::model_selection::BaseCrossValidator&>();
        
        // Call the C++ function
        ingenuityml::VectorXd scores = ingenuityml::model_selection::cross_val_score(est, X, y, cv_obj, scoring);
        
        // Convert back to numpy array
        return py::array_t<double>(scores.size(), scores.data());
    };
    
    model_selection_module.def("cross_val_score", cross_val_score_wrapper,
        py::arg("estimator"), py::arg("X"), py::arg("y"), py::arg("cv"), py::arg("scoring") = "accuracy");

    model_selection_module.def("cross_validate",
        [](ingenuityml::Estimator& estimator, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y,
           const ingenuityml::model_selection::BaseCrossValidator& cv, const std::string& scoring, bool return_train_score) {
            auto result = ingenuityml::model_selection::cross_validate(estimator, X, y, cv, scoring, return_train_score);
            py::dict out;
            out["test_score"] = py::cast(result.test_score);
            out["fit_time"] = py::cast(result.fit_time);
            out["score_time"] = py::cast(result.score_time);
            if (return_train_score) {
                out["train_score"] = py::cast(result.train_score);
            }
            return out;
        },
        py::arg("estimator"), py::arg("X"), py::arg("y"), py::arg("cv"),
        py::arg("scoring") = "r2", py::arg("return_train_score") = false);

    model_selection_module.def("cross_val_predict", &ingenuityml::model_selection::cross_val_predict,
        py::arg("estimator"), py::arg("X"), py::arg("y"), py::arg("cv"));

    model_selection_module.def("learning_curve",
        [](ingenuityml::Estimator& estimator, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y,
           const ingenuityml::model_selection::BaseCrossValidator& cv, const ingenuityml::VectorXd& train_sizes,
           const std::string& scoring, bool fractions) {
            auto result = ingenuityml::model_selection::learning_curve(
                estimator, X, y, cv, train_sizes, scoring, fractions);
            return py::make_tuple(result.train_sizes, result.train_scores, result.test_scores);
        },
        py::arg("estimator"), py::arg("X"), py::arg("y"), py::arg("cv"), py::arg("train_sizes"),
        py::arg("scoring") = "r2", py::arg("fractions") = true);

    model_selection_module.def("validation_curve",
        [](ingenuityml::Estimator& estimator, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y,
           const std::string& param_name, const ingenuityml::VectorXd& param_range,
           const ingenuityml::model_selection::BaseCrossValidator& cv, const std::string& scoring) {
            auto result = ingenuityml::model_selection::validation_curve(
                estimator, X, y, param_name, param_range, cv, scoring);
            return py::make_tuple(result.train_scores, result.test_scores);
        },
        py::arg("estimator"), py::arg("X"), py::arg("y"), py::arg("param_name"), py::arg("param_range"),
        py::arg("cv"), py::arg("scoring") = "r2");

    model_selection_module.attr("LogisticRegressionCV") = linear_module.attr("LogisticRegressionCV");
    
    // Naive Bayes submodule
    py::module_ nb_module = m.def_submodule("naive_bayes", "Naive Bayes algorithms");
    py::class_<ingenuityml::naive_bayes::GaussianNB, ingenuityml::Classifier, ingenuityml::Estimator>(nb_module, "GaussianNB")
        .def(py::init([](double var_smoothing, py::object priors) {
            ingenuityml::naive_bayes::GaussianNB model(var_smoothing);
            if (!priors.is_none()) model.set_priors(priors.cast<ingenuityml::VectorXd>());
            return model;
        }), py::arg("var_smoothing") = 1e-9, py::arg("priors") = py::none())
        .def("fit", [](ingenuityml::naive_bayes::GaussianNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::naive_bayes::GaussianNB& {
            if (sample_weight.is_none()) self.fit(X, y);
            else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [](ingenuityml::naive_bayes::GaussianNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object classes, py::object sample_weight) -> ingenuityml::naive_bayes::GaussianNB& {
            std::vector<int> declared;
            if (!classes.is_none()) {
                for (double label : classes.cast<std::vector<double>>()) declared.push_back(static_cast<int>(label));
            }
            ingenuityml::VectorXd weight;
            if (!sample_weight.is_none()) weight = sample_weight.cast<ingenuityml::VectorXd>();
            self.partial_fit(X, y, weight, declared);
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("classes") = py::none(), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::naive_bayes::GaussianNB::predict_classes)
        .def("predict_log_proba", &ingenuityml::naive_bayes::GaussianNB::predict_log_proba)
        .def("predict_classes", &ingenuityml::naive_bayes::GaussianNB::predict_classes)
        .def("predict_proba", &ingenuityml::naive_bayes::GaussianNB::predict_proba)
        .def("decision_function", &ingenuityml::naive_bayes::GaussianNB::decision_function)
        .def("get_params", &ingenuityml::naive_bayes::GaussianNB::get_params)
        .def("set_params", &ingenuityml::naive_bayes::GaussianNB::set_params)
        .def("is_fitted", &ingenuityml::naive_bayes::GaussianNB::is_fitted)
        .def("save", &ingenuityml::naive_bayes::GaussianNB::save)
        .def("load", &ingenuityml::naive_bayes::GaussianNB::load);

    // Clustering
    py::module_ cluster_module = m.def_submodule("cluster", "Clustering algorithms");
    py::class_<ingenuityml::cluster::KMeans, ingenuityml::Estimator, ingenuityml::Transformer>(cluster_module, "KMeans")
        .def(py::init<int, int, double, const std::string&, int, int, const std::string&, const ingenuityml::VectorXd&>(),
             py::arg("n_clusters") = 8, py::arg("max_iter") = 300, py::arg("tol") = 1e-4,
             py::arg("init") = "k-means++", py::arg("random_state") = -1, py::arg("n_init") = -1,
             py::arg("algorithm") = "lloyd", py::arg("sample_weight") = ingenuityml::VectorXd())
        .def("fit", [](ingenuityml::cluster::KMeans& self, const ingenuityml::MatrixXd& X, py::object y,
                       py::object sample_weight) -> ingenuityml::Estimator& {
            ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            if (sample_weight.is_none()) {
                return self.fit(X, target);
            }
            return self.fit(X, target, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y") = py::none(), py::arg("sample_weight") = py::none(),
             py::return_value_policy::reference)
        .def("transform", &ingenuityml::cluster::KMeans::transform)
        .def("inverse_transform", &ingenuityml::cluster::KMeans::inverse_transform)
        .def("fit_transform", &ingenuityml::cluster::KMeans::fit_transform)
        .def("predict", &ingenuityml::cluster::KMeans::predict_labels)
        .def("fit_predict", [](ingenuityml::cluster::KMeans& self, const ingenuityml::MatrixXd& X, py::object y) {
            if (y.is_none()) self.fit(X, ingenuityml::VectorXd());
            else self.fit(X, y.cast<ingenuityml::VectorXd>());
            return self.labels();
        }, py::arg("X"), py::arg("y") = py::none())
        .def("predict_labels", &ingenuityml::cluster::KMeans::predict_labels)
        .def("cluster_centers", &ingenuityml::cluster::KMeans::cluster_centers)
        .def("inertia", &ingenuityml::cluster::KMeans::inertia)
        .def("get_params", &ingenuityml::cluster::KMeans::get_params)
        .def("set_params", &ingenuityml::cluster::KMeans::set_params)
        .def("is_fitted", &ingenuityml::cluster::KMeans::is_fitted);

    py::class_<ingenuityml::cluster::HDBSCAN, ingenuityml::Estimator>(cluster_module, "HDBSCAN")
        .def(py::init([](int min_cluster_size, int min_samples, double alpha, double cluster_selection_epsilon,
                         int max_cluster_size, const std::string& metric, double p, py::object metric_params,
                         const std::string& algorithm, int leaf_size, const std::string& cluster_selection_method,
                         bool allow_single_cluster, py::object store_centers) {
                 ingenuityml::VectorXd weights;
                 double effective_p = p;
                 if (!metric_params.is_none()) {
                     py::dict params = metric_params.cast<py::dict>();
                     if (params.contains("p")) effective_p = params["p"].cast<double>();
                     if (params.contains("w")) {
                         const std::vector<double> values = params["w"].cast<std::vector<double>>();
                         weights = ingenuityml::VectorXd::Map(values.data(), static_cast<Eigen::Index>(values.size()));
                     }
                 }
                 std::string centers = store_centers.is_none() ? "" : store_centers.cast<std::string>();
                 return ingenuityml::cluster::HDBSCAN(
                     min_cluster_size, min_samples, alpha, cluster_selection_epsilon, max_cluster_size, metric,
                     effective_p, weights, algorithm, leaf_size, cluster_selection_method, allow_single_cluster, centers);
             }),
             py::arg("min_cluster_size") = 5, py::arg("min_samples") = -1, py::arg("alpha") = 1.0,
             py::arg("cluster_selection_epsilon") = 0.0, py::arg("max_cluster_size") = -1,
             py::arg("metric") = "euclidean", py::arg("p") = 2.0, py::arg("metric_params") = py::none(),
             py::arg("algorithm") = "auto", py::arg("leaf_size") = 40,
             py::arg("cluster_selection_method") = "eom", py::arg("allow_single_cluster") = false,
             py::arg("store_centers") = py::none())
        .def("fit", &ingenuityml::cluster::HDBSCAN::fit, py::arg("X"), py::arg("y") = ingenuityml::VectorXd())
        .def("get_params", &ingenuityml::cluster::HDBSCAN::get_params)
        .def("set_params", &ingenuityml::cluster::HDBSCAN::set_params)
        .def("is_fitted", &ingenuityml::cluster::HDBSCAN::is_fitted)
        .def("labels", &ingenuityml::cluster::HDBSCAN::labels)
        .def("probabilities", &ingenuityml::cluster::HDBSCAN::probabilities);

    py::class_<ingenuityml::cluster::DBSCAN, ingenuityml::Estimator>(cluster_module, "DBSCAN")
        .def(py::init([](double eps, int min_samples, const std::string& metric, double p, py::object metric_params,
                         const std::string& algorithm, int leaf_size) {
                 ingenuityml::VectorXd weights;
                 double effective_p = p;
                 if (!metric_params.is_none()) {
                     py::dict params = metric_params.cast<py::dict>();
                     if (params.contains("p")) {
                         effective_p = params["p"].cast<double>();
                     }
                     if (params.contains("w")) {
                         const std::vector<double> values = params["w"].cast<std::vector<double>>();
                         weights = ingenuityml::VectorXd::Map(values.data(), static_cast<Eigen::Index>(values.size()));
                     }
                 }
                 return ingenuityml::cluster::DBSCAN(eps, min_samples, metric, effective_p, weights, algorithm, leaf_size);
             }),
             py::arg("eps") = 0.5, py::arg("min_samples") = 5, py::arg("metric") = "euclidean", py::arg("p") = 2.0,
             py::arg("metric_params") = py::none(), py::arg("algorithm") = "auto", py::arg("leaf_size") = 30)
        .def("fit", [](ingenuityml::cluster::DBSCAN& self, const ingenuityml::MatrixXd& X, py::object y,
                       py::object sample_weight) -> ingenuityml::cluster::DBSCAN& {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 if (sample_weight.is_none()) self.fit(X, target);
                 else self.fit(X, target, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y") = py::none(), py::arg("sample_weight") = py::none(),
             py::return_value_policy::reference)
        .def("fit_predict", &ingenuityml::cluster::DBSCAN::fit_predict)
        .def("get_params", &ingenuityml::cluster::DBSCAN::get_params)
        .def("set_params", &ingenuityml::cluster::DBSCAN::set_params)
        .def("is_fitted", &ingenuityml::cluster::DBSCAN::is_fitted)
        .def("labels", &ingenuityml::cluster::DBSCAN::labels);

    py::class_<ingenuityml::cluster::AgglomerativeClustering, ingenuityml::Estimator>(cluster_module, "AgglomerativeClustering")
        .def(py::init([](py::object n_clusters, const std::string& linkage, const std::string& affinity,
                         const std::string& metric, const ingenuityml::MatrixXd& connectivity,
                         const std::string& compute_full_tree, py::object distance_threshold, bool compute_distances) {
                 int clusters = n_clusters.is_none() ? 0 : n_clusters.cast<int>();
                 double threshold = distance_threshold.is_none()
                                        ? std::numeric_limits<double>::quiet_NaN()
                                        : distance_threshold.cast<double>();
                 return ingenuityml::cluster::AgglomerativeClustering(
                     clusters, linkage, affinity, metric, connectivity, compute_full_tree, threshold, compute_distances);
             }),
             py::arg("n_clusters") = 2, py::arg("linkage") = "ward", py::arg("affinity") = "euclidean",
             py::arg("metric") = "", py::arg("connectivity") = ingenuityml::MatrixXd(),
             py::arg("compute_full_tree") = "auto", py::arg("distance_threshold") = py::none(),
             py::arg("compute_distances") = false)
        .def("fit", &ingenuityml::cluster::AgglomerativeClustering::fit)
        .def("distances", &ingenuityml::cluster::AgglomerativeClustering::distances)
        .def("get_params", &ingenuityml::cluster::AgglomerativeClustering::get_params)
        .def("set_params", &ingenuityml::cluster::AgglomerativeClustering::set_params)
        .def("is_fitted", &ingenuityml::cluster::AgglomerativeClustering::is_fitted)
        .def("labels", &ingenuityml::cluster::AgglomerativeClustering::labels);

    // Decomposition
    py::module_ kernel_ridge_module = m.def_submodule("kernel_ridge", "Kernel ridge regression");
    py::class_<ingenuityml::kernel_ridge::KernelRidge, ingenuityml::Estimator, ingenuityml::Regressor>(kernel_ridge_module, "KernelRidge")
        .def(py::init([](double alpha, const std::string& kernel, double gamma, double degree, double coef0, py::object kernel_params) {
                 std::map<std::string, double> params;
                 if (!kernel_params.is_none()) {
                     for (auto item : kernel_params.cast<py::dict>()) {
                         params[py::str(item.first)] = item.second.cast<double>();
                     }
                 }
                 return ingenuityml::kernel_ridge::KernelRidge(alpha, kernel, gamma, degree, coef0, params);
             }), py::arg("alpha") = 1.0, py::arg("kernel") = "linear", py::arg("gamma") = -1.0,
             py::arg("degree") = 3.0, py::arg("coef0") = 1.0, py::arg("kernel_params") = py::none())
        .def("fit", [](ingenuityml::kernel_ridge::KernelRidge& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::kernel_ridge::KernelRidge& {
                 if (sample_weight.is_none()) self.fit(X, y);
                 else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::kernel_ridge::KernelRidge::predict)
        .def("get_params", &ingenuityml::kernel_ridge::KernelRidge::get_params)
        .def("set_params", &ingenuityml::kernel_ridge::KernelRidge::set_params)
        .def("is_fitted", &ingenuityml::kernel_ridge::KernelRidge::is_fitted)
        .def("dual_coef", &ingenuityml::kernel_ridge::KernelRidge::dual_coef);

    py::class_<ingenuityml::kernel_ridge::KernelCenterer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "KernelCenterer")
        .def(py::init<>())
        .def("fit", &ingenuityml::kernel_ridge::KernelCenterer::fit)
        .def("transform", &ingenuityml::kernel_ridge::KernelCenterer::transform)
        .def("fit_transform", &ingenuityml::kernel_ridge::KernelCenterer::fit_transform)
        .def("is_fitted", &ingenuityml::kernel_ridge::KernelCenterer::is_fitted);

    py::module_ kernel_approx_module = m.def_submodule("kernel_approximation", "Kernel approximation feature maps");
    py::class_<ingenuityml::kernel_approximation::AdditiveChi2Sampler, ingenuityml::Estimator, ingenuityml::Transformer>(kernel_approx_module, "AdditiveChi2Sampler")
        .def(py::init<int, double>(), py::arg("sample_steps") = 2, py::arg("sample_interval") = -1.0)
        .def("fit", &ingenuityml::kernel_approximation::AdditiveChi2Sampler::fit)
        .def("transform", &ingenuityml::kernel_approximation::AdditiveChi2Sampler::transform)
        .def("fit_transform", &ingenuityml::kernel_approximation::AdditiveChi2Sampler::fit_transform)
        .def("is_fitted", &ingenuityml::kernel_approximation::AdditiveChi2Sampler::is_fitted);
    py::class_<ingenuityml::kernel_approximation::RBFSampler, ingenuityml::Estimator, ingenuityml::Transformer>(kernel_approx_module, "RBFSampler")
        .def(py::init<double, int, int>(), py::arg("gamma") = 1.0, py::arg("n_components") = 100, py::arg("random_state") = 0)
        .def("fit", &ingenuityml::kernel_approximation::RBFSampler::fit)
        .def("transform", &ingenuityml::kernel_approximation::RBFSampler::transform)
        .def("fit_transform", &ingenuityml::kernel_approximation::RBFSampler::fit_transform)
        .def("set_fourier", &ingenuityml::kernel_approximation::RBFSampler::set_fourier)
        .def("gamma_used", &ingenuityml::kernel_approximation::RBFSampler::gamma_used)
        .def("random_weights", &ingenuityml::kernel_approximation::RBFSampler::random_weights)
        .def("random_offset", &ingenuityml::kernel_approximation::RBFSampler::random_offset)
        .def("is_fitted", &ingenuityml::kernel_approximation::RBFSampler::is_fitted);
    py::class_<ingenuityml::kernel_approximation::SkewedChi2Sampler, ingenuityml::Estimator, ingenuityml::Transformer>(kernel_approx_module, "SkewedChi2Sampler")
        .def(py::init<double, int, int>(), py::arg("skewedness") = 1.0, py::arg("n_components") = 100, py::arg("random_state") = 0)
        .def("fit", &ingenuityml::kernel_approximation::SkewedChi2Sampler::fit)
        .def("transform", &ingenuityml::kernel_approximation::SkewedChi2Sampler::transform)
        .def("fit_transform", &ingenuityml::kernel_approximation::SkewedChi2Sampler::fit_transform)
        .def("set_fourier", &ingenuityml::kernel_approximation::SkewedChi2Sampler::set_fourier)
        .def("is_fitted", &ingenuityml::kernel_approximation::SkewedChi2Sampler::is_fitted);
    py::class_<ingenuityml::kernel_approximation::PolynomialCountSketch, ingenuityml::Estimator, ingenuityml::Transformer>(kernel_approx_module, "PolynomialCountSketch")
        .def(py::init<double, int, double, int, int>(),
             py::arg("gamma") = 1.0, py::arg("degree") = 2, py::arg("coef0") = 0.0,
             py::arg("n_components") = 100, py::arg("random_state") = 0)
        .def("fit", &ingenuityml::kernel_approximation::PolynomialCountSketch::fit)
        .def("transform", &ingenuityml::kernel_approximation::PolynomialCountSketch::transform)
        .def("fit_transform", &ingenuityml::kernel_approximation::PolynomialCountSketch::fit_transform)
        .def("set_hashes", &ingenuityml::kernel_approximation::PolynomialCountSketch::set_hashes)
        .def("is_fitted", &ingenuityml::kernel_approximation::PolynomialCountSketch::is_fitted);
    py::class_<ingenuityml::kernel_approximation::Nystroem, ingenuityml::Estimator, ingenuityml::Transformer>(kernel_approx_module, "Nystroem")
        .def(py::init([](const std::string& kernel, double gamma, double coef0, double degree, int n_components,
                         int random_state, py::object kernel_params) {
                 std::map<std::string, double> params;
                 if (!kernel_params.is_none()) {
                     params = kernel_params.cast<std::map<std::string, double>>();
                 }
                 return ingenuityml::kernel_approximation::Nystroem(
                     kernel, gamma, coef0, degree, n_components, random_state, params);
             }),
             py::arg("kernel") = "rbf", py::arg("gamma") = -1.0, py::arg("coef0") = 1.0,
             py::arg("degree") = 3.0, py::arg("n_components") = 100, py::arg("random_state") = -1,
             py::arg("kernel_params") = py::none())
        .def("fit", &ingenuityml::kernel_approximation::Nystroem::fit)
        .def("transform", &ingenuityml::kernel_approximation::Nystroem::transform)
        .def("fit_transform", &ingenuityml::kernel_approximation::Nystroem::fit_transform)
        .def("is_fitted", &ingenuityml::kernel_approximation::Nystroem::is_fitted);

    py::module_ decomp_module = m.def_submodule("decomposition", "Decomposition algorithms");
    py::class_<ingenuityml::decomposition::PCA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "PCA")
        .def(py::init<int, bool, const std::string&, double, int, int, const std::string&, int>(),
             py::arg("n_components") = -1, py::arg("whiten") = false, py::arg("svd_solver") = "auto",
             py::arg("tol") = 0.0, py::arg("iterated_power") = -1, py::arg("n_oversamples") = 10,
             py::arg("power_iteration_normalizer") = "auto", py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::decomposition::PCA& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::decomposition::PCA& {
            ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            self.fit(X, target);
            return self;
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("transform", &ingenuityml::decomposition::PCA::transform)
        .def("inverse_transform", &ingenuityml::decomposition::PCA::inverse_transform)
        .def("fit_transform", [](ingenuityml::decomposition::PCA& self, const ingenuityml::MatrixXd& X, py::object y) {
            ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return self.fit_transform(X, target);
        }, py::arg("X"), py::arg("y") = py::none())
        .def("score_samples", &ingenuityml::decomposition::PCA::score_samples)
        .def("components", &ingenuityml::decomposition::PCA::components)
        .def("explained_variance", &ingenuityml::decomposition::PCA::explained_variance)
        .def("explained_variance_ratio", &ingenuityml::decomposition::PCA::explained_variance_ratio)
        .def("singular_values", &ingenuityml::decomposition::PCA::singular_values)
        .def("noise_variance", &ingenuityml::decomposition::PCA::noise_variance)
        .def("mean", &ingenuityml::decomposition::PCA::mean)
        .def("get_params", &ingenuityml::decomposition::PCA::get_params)
        .def("set_params", &ingenuityml::decomposition::PCA::set_params)
        .def("set_params", [](ingenuityml::decomposition::PCA& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::decomposition::PCA::is_fitted);

    py::class_<ingenuityml::decomposition::KernelPCA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "KernelPCA")
        .def(py::init([](int n_components, const std::string& kernel, double gamma, double degree, double coef0,
                         py::object kernel_params, double alpha, bool fit_inverse_transform, const std::string& eigen_solver,
                         double tol, int max_iter, int iterated_power, bool remove_zero_eig, int random_state) {
                 std::map<std::string, double> params;
                 if (!kernel_params.is_none()) {
                     for (auto item : kernel_params.cast<py::dict>()) {
                         params[py::str(item.first)] = item.second.cast<double>();
                     }
                 }
                 return ingenuityml::decomposition::KernelPCA(
                     n_components, kernel, gamma, degree, coef0, params, alpha, fit_inverse_transform, eigen_solver,
                     tol, max_iter, iterated_power, remove_zero_eig, random_state);
             }),
             py::arg("n_components") = -1, py::arg("kernel") = "linear", py::arg("gamma") = 1.0,
             py::arg("degree") = 3.0, py::arg("coef0") = 1.0, py::arg("kernel_params") = py::none(),
             py::arg("alpha") = 1.0, py::arg("fit_inverse_transform") = false, py::arg("eigen_solver") = "auto",
             py::arg("tol") = 0.0, py::arg("max_iter") = -1, py::arg("iterated_power") = -1,
             py::arg("remove_zero_eig") = false, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::decomposition::KernelPCA::fit)
        .def("transform", &ingenuityml::decomposition::KernelPCA::transform)
        .def("inverse_transform", &ingenuityml::decomposition::KernelPCA::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::KernelPCA::fit_transform)
        .def("get_params", &ingenuityml::decomposition::KernelPCA::get_params)
        .def("set_params", &ingenuityml::decomposition::KernelPCA::set_params)
        .def("is_fitted", &ingenuityml::decomposition::KernelPCA::is_fitted);

    py::class_<ingenuityml::decomposition::TSNE, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "TSNE")
        .def(py::init<int, double, double, double, int, int, const std::string&, double>(),
             py::arg("n_components") = 2, py::arg("perplexity") = 30.0,
             py::arg("early_exaggeration") = 12.0, py::arg("learning_rate") = 200.0,
             py::arg("max_iter") = 1000, py::arg("random_state") = -1,
             py::arg("method") = "barnes_hut", py::arg("angle") = 0.5)
        .def("fit", &ingenuityml::decomposition::TSNE::fit)
        .def("transform", &ingenuityml::decomposition::TSNE::transform)
        .def("inverse_transform", &ingenuityml::decomposition::TSNE::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::TSNE::fit_transform)
        .def("get_params", &ingenuityml::decomposition::TSNE::get_params)
        .def("set_params", &ingenuityml::decomposition::TSNE::set_params)
        .def("is_fitted", &ingenuityml::decomposition::TSNE::is_fitted)
        .def("embedding", &ingenuityml::decomposition::TSNE::embedding);

    py::class_<ingenuityml::decomposition::IncrementalPCA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "IncrementalPCA")
        .def(py::init<int, bool, int>(), py::arg("n_components") = -1, py::arg("whiten") = false, py::arg("batch_size") = 0)
        .def("fit", &ingenuityml::decomposition::IncrementalPCA::fit)
        .def("partial_fit", &ingenuityml::decomposition::IncrementalPCA::partial_fit)
        .def("transform", &ingenuityml::decomposition::IncrementalPCA::transform)
        .def("inverse_transform", &ingenuityml::decomposition::IncrementalPCA::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::IncrementalPCA::fit_transform)
        .def("get_params", &ingenuityml::decomposition::IncrementalPCA::get_params)
        .def("set_params", &ingenuityml::decomposition::IncrementalPCA::set_params)
        .def("is_fitted", &ingenuityml::decomposition::IncrementalPCA::is_fitted)
        .def("components", &ingenuityml::decomposition::IncrementalPCA::components)
        .def("explained_variance", &ingenuityml::decomposition::IncrementalPCA::explained_variance)
        .def("explained_variance_ratio", &ingenuityml::decomposition::IncrementalPCA::explained_variance_ratio)
        .def("mean", &ingenuityml::decomposition::IncrementalPCA::mean);

    py::class_<ingenuityml::decomposition::SparsePCA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "SparsePCA")
        .def(py::init<int, double, int, double>(),
             py::arg("n_components") = -1, py::arg("alpha") = 1.0, py::arg("max_iter") = 1000, py::arg("tol") = 1e-4)
        .def("fit", &ingenuityml::decomposition::SparsePCA::fit)
        .def("transform", &ingenuityml::decomposition::SparsePCA::transform)
        .def("inverse_transform", &ingenuityml::decomposition::SparsePCA::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::SparsePCA::fit_transform)
        .def("get_params", &ingenuityml::decomposition::SparsePCA::get_params)
        .def("set_params", &ingenuityml::decomposition::SparsePCA::set_params)
        .def("is_fitted", &ingenuityml::decomposition::SparsePCA::is_fitted)
        .def("components", &ingenuityml::decomposition::SparsePCA::components);

    py::class_<ingenuityml::decomposition::MiniBatchSparsePCA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "MiniBatchSparsePCA")
        .def(py::init<int, double, int, int, double, int>(),
             py::arg("n_components") = -1, py::arg("alpha") = 1.0, py::arg("max_iter") = 1000,
             py::arg("batch_size") = 100, py::arg("tol") = 1e-4, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::decomposition::MiniBatchSparsePCA::fit)
        .def("transform", &ingenuityml::decomposition::MiniBatchSparsePCA::transform)
        .def("inverse_transform", &ingenuityml::decomposition::MiniBatchSparsePCA::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::MiniBatchSparsePCA::fit_transform)
        .def("get_params", &ingenuityml::decomposition::MiniBatchSparsePCA::get_params)
        .def("set_params", &ingenuityml::decomposition::MiniBatchSparsePCA::set_params)
        .def("is_fitted", &ingenuityml::decomposition::MiniBatchSparsePCA::is_fitted)
        .def("components", &ingenuityml::decomposition::MiniBatchSparsePCA::components);

    py::class_<ingenuityml::decomposition::FastICA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "FastICA")
        .def(py::init([](int n_components, const std::string& algorithm, const std::string& fun, int max_iter,
                         double tol, int random_state, py::object whiten, py::object fun_args, py::object w_init,
                         const std::string& whiten_solver) {
                 std::string whiten_text = "unit-variance";
                 if (py::isinstance<py::bool_>(whiten)) {
                     if (whiten.cast<bool>()) {
                         throw std::invalid_argument("whiten=True is not a valid FastICA setting");
                     }
                     whiten_text = "false";
                 } else if (!whiten.is_none()) {
                     whiten_text = whiten.cast<std::string>();
                 }
                 double alpha = 1.0;
                 if (!fun_args.is_none()) {
                     py::dict args = fun_args.cast<py::dict>();
                     if (args.contains("alpha")) {
                         alpha = args["alpha"].cast<double>();
                     }
                 }
                 ingenuityml::MatrixXd initial;
                 const bool has_initial = !w_init.is_none();
                 if (has_initial) {
                     initial = w_init.cast<ingenuityml::MatrixXd>();
                 }
                 return ingenuityml::decomposition::FastICA(n_components, algorithm, fun, max_iter, tol, random_state,
                                                            whiten_text, alpha, has_initial, initial, whiten_solver);
             }),
             py::arg("n_components") = -1, py::arg("algorithm") = "parallel", py::arg("fun") = "logcosh",
             py::arg("max_iter") = 200, py::arg("tol") = 1e-4, py::arg("random_state") = -1,
             py::arg("whiten") = "unit-variance", py::arg("fun_args") = py::none(), py::arg("w_init") = py::none(),
             py::arg("whiten_solver") = "svd")
        .def("fit", &ingenuityml::decomposition::FastICA::fit)
        .def("transform", &ingenuityml::decomposition::FastICA::transform)
        .def("inverse_transform", &ingenuityml::decomposition::FastICA::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::FastICA::fit_transform)
        .def("get_params", &ingenuityml::decomposition::FastICA::get_params)
        .def("set_params", &ingenuityml::decomposition::FastICA::set_params)
        .def("is_fitted", &ingenuityml::decomposition::FastICA::is_fitted)
        .def("components", &ingenuityml::decomposition::FastICA::components)
        .def("mixing", &ingenuityml::decomposition::FastICA::mixing);

    py::class_<ingenuityml::decomposition::FactorAnalysis, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "FactorAnalysis")
        .def(py::init([](int n_components, double tol, int max_iter, int random_state, py::object noise_variance_init,
                         const std::string& svd_method, int iterated_power, py::object rotation) {
                 ingenuityml::VectorXd noise;
                 const bool has_noise = !noise_variance_init.is_none();
                 if (has_noise) {
                     noise = noise_variance_init.cast<ingenuityml::VectorXd>();
                 }
                 const std::string rotation_text = rotation.is_none() ? "" : rotation.cast<std::string>();
                 return ingenuityml::decomposition::FactorAnalysis(n_components, tol, max_iter, random_state, has_noise,
                                                                   noise, svd_method, iterated_power, rotation_text);
             }),
             py::arg("n_components") = -1, py::arg("tol") = 1e-2, py::arg("max_iter") = 1000,
             py::arg("random_state") = -1, py::arg("noise_variance_init") = py::none(),
             py::arg("svd_method") = "randomized", py::arg("iterated_power") = 3, py::arg("rotation") = py::none())
        .def("fit", &ingenuityml::decomposition::FactorAnalysis::fit)
        .def("score_samples", &ingenuityml::decomposition::FactorAnalysis::score_samples)
        .def("transform", &ingenuityml::decomposition::FactorAnalysis::transform)
        .def("inverse_transform", &ingenuityml::decomposition::FactorAnalysis::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::FactorAnalysis::fit_transform)
        .def("get_params", &ingenuityml::decomposition::FactorAnalysis::get_params)
        .def("set_params", &ingenuityml::decomposition::FactorAnalysis::set_params)
        .def("is_fitted", &ingenuityml::decomposition::FactorAnalysis::is_fitted)
        .def("components", &ingenuityml::decomposition::FactorAnalysis::components)
        .def("noise_variance", &ingenuityml::decomposition::FactorAnalysis::noise_variance)
        .def("loglike", &ingenuityml::decomposition::FactorAnalysis::loglike);

    py::class_<ingenuityml::decomposition::TruncatedSVD, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "TruncatedSVD")
        .def(py::init<int, const std::string&, int, int, int, const std::string&, double>(),
             py::arg("n_components"), py::arg("algorithm") = "randomized", py::arg("random_state") = -1,
             py::arg("n_iter") = 5, py::arg("n_oversamples") = 10,
             py::arg("power_iteration_normalizer") = "auto", py::arg("tol") = 0.0)
        .def("fit", [](ingenuityml::decomposition::TruncatedSVD& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::decomposition::TruncatedSVD& {
            ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            self.fit(X, target);
            return self;
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("transform", &ingenuityml::decomposition::TruncatedSVD::transform)
        .def("inverse_transform", &ingenuityml::decomposition::TruncatedSVD::inverse_transform)
        .def("fit_transform", [](ingenuityml::decomposition::TruncatedSVD& self, const ingenuityml::MatrixXd& X, py::object y) {
            ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return self.fit_transform(X, target);
        }, py::arg("X"), py::arg("y") = py::none())
        .def("get_params", &ingenuityml::decomposition::TruncatedSVD::get_params)
        .def("set_params", &ingenuityml::decomposition::TruncatedSVD::set_params)
        .def("set_params", [](ingenuityml::decomposition::TruncatedSVD& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::decomposition::TruncatedSVD::is_fitted)
        .def("components", &ingenuityml::decomposition::TruncatedSVD::components)
        .def("singular_values", &ingenuityml::decomposition::TruncatedSVD::singular_values)
        .def("explained_variance", &ingenuityml::decomposition::TruncatedSVD::explained_variance)
        .def("explained_variance_ratio", &ingenuityml::decomposition::TruncatedSVD::explained_variance_ratio);

    py::class_<ingenuityml::decomposition::NMF, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "NMF")
        .def(py::init<int, int, double, double, int, const std::string&, const std::string&, const std::string&, double, double, double, bool>(),
             py::arg("n_components") = 2, py::arg("max_iter") = 200, py::arg("tol") = 1e-4,
             py::arg("alpha") = 0.0, py::arg("random_state") = -1, py::arg("init") = "",
             py::arg("solver") = "cd", py::arg("beta_loss") = "frobenius", py::arg("alpha_W") = 0.0,
             py::arg("alpha_H") = -1.0, py::arg("l1_ratio") = 0.0, py::arg("shuffle") = false)
        .def("fit", [](ingenuityml::decomposition::NMF& self, const ingenuityml::MatrixXd& X, py::object y, py::object W,
                       py::object H) -> ingenuityml::Estimator& {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 if (W.is_none() && H.is_none()) {
                     return self.fit(X, target);
                 }
                 if (W.is_none() || H.is_none()) {
                     throw std::invalid_argument("W and H must both be provided when init='custom'");
                 }
                 return self.fit(X, target, W.cast<ingenuityml::MatrixXd>(), H.cast<ingenuityml::MatrixXd>());
             }, py::arg("X"), py::arg("y") = py::none(), py::arg("W") = py::none(), py::arg("H") = py::none(),
             py::return_value_policy::reference)
        .def("transform", &ingenuityml::decomposition::NMF::transform)
        .def("inverse_transform", &ingenuityml::decomposition::NMF::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::NMF::fit_transform)
        .def("get_params", &ingenuityml::decomposition::NMF::get_params)
        .def("set_params", &ingenuityml::decomposition::NMF::set_params)
        .def("is_fitted", &ingenuityml::decomposition::NMF::is_fitted)
        .def("components", &ingenuityml::decomposition::NMF::components);

    py::class_<ingenuityml::decomposition::MiniBatchNMF, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "MiniBatchNMF")
        .def(py::init<int, int, int, double, double, int, const std::string&, const std::string&, double, double, double, double, bool, int, int, int>(),
             py::arg("n_components") = 2, py::arg("max_iter") = 200, py::arg("batch_size") = 100,
             py::arg("tol") = 1e-4, py::arg("alpha") = 0.0, py::arg("random_state") = -1, py::arg("init") = "",
             py::arg("beta_loss") = "frobenius", py::arg("alpha_W") = 0.0, py::arg("alpha_H") = -1.0,
             py::arg("l1_ratio") = 0.0, py::arg("forget_factor") = 0.7, py::arg("fresh_restarts") = false,
             py::arg("fresh_restarts_max_iter") = 30, py::arg("max_no_improvement") = 10,
             py::arg("transform_max_iter") = -1)
        .def("partial_fit", [](ingenuityml::decomposition::MiniBatchNMF& self, const ingenuityml::MatrixXd& X,
                               py::object y, py::object W, py::object H) -> ingenuityml::Estimator& {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 if (W.is_none() && H.is_none()) {
                     return self.partial_fit(X, target);
                 }
                 if (W.is_none() || H.is_none()) {
                     throw std::invalid_argument("W and H must both be provided when init='custom'");
                 }
                 return self.partial_fit(X, target, W.cast<ingenuityml::MatrixXd>(), H.cast<ingenuityml::MatrixXd>());
             }, py::arg("X"), py::arg("y") = py::none(), py::arg("W") = py::none(), py::arg("H") = py::none(),
             py::return_value_policy::reference)
        .def("fit", [](ingenuityml::decomposition::MiniBatchNMF& self, const ingenuityml::MatrixXd& X, py::object y,
                       py::object W, py::object H) -> ingenuityml::Estimator& {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 if (W.is_none() && H.is_none()) {
                     return self.fit(X, target);
                 }
                 if (W.is_none() || H.is_none()) {
                     throw std::invalid_argument("W and H must both be provided when init='custom'");
                 }
                 return self.fit(X, target, W.cast<ingenuityml::MatrixXd>(), H.cast<ingenuityml::MatrixXd>());
             }, py::arg("X"), py::arg("y") = py::none(), py::arg("W") = py::none(), py::arg("H") = py::none(),
             py::return_value_policy::reference)
        .def("transform", &ingenuityml::decomposition::MiniBatchNMF::transform)
        .def("inverse_transform", &ingenuityml::decomposition::MiniBatchNMF::inverse_transform)
        .def("fit_transform", [](ingenuityml::decomposition::MiniBatchNMF& self, const ingenuityml::MatrixXd& X, py::object y,
                                 py::object W, py::object H) {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 if (W.is_none() && H.is_none()) {
                     return self.fit_transform(X, target);
                 }
                 if (W.is_none() || H.is_none()) {
                     throw std::invalid_argument("W and H must both be provided when init='custom'");
                 }
                 return self.fit_transform(X, target, W.cast<ingenuityml::MatrixXd>(), H.cast<ingenuityml::MatrixXd>());
             }, py::arg("X"), py::arg("y") = py::none(), py::arg("W") = py::none(), py::arg("H") = py::none())
        .def("get_params", &ingenuityml::decomposition::MiniBatchNMF::get_params)
        .def("set_params", &ingenuityml::decomposition::MiniBatchNMF::set_params)
        .def("is_fitted", &ingenuityml::decomposition::MiniBatchNMF::is_fitted)
        .def("components", &ingenuityml::decomposition::MiniBatchNMF::components);

    py::class_<ingenuityml::decomposition::SparseCoder, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "SparseCoder")
        .def(py::init<ingenuityml::MatrixXd, std::string, int, double, bool>(),
             py::arg("dictionary"), py::arg("algorithm") = "omp", py::arg("n_nonzero") = -1,
             py::arg("alpha") = 1.0, py::arg("split_sign") = false)
        .def("fit", &ingenuityml::decomposition::SparseCoder::fit)
        .def("transform", &ingenuityml::decomposition::SparseCoder::transform)
        .def("inverse_transform", &ingenuityml::decomposition::SparseCoder::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::SparseCoder::fit_transform)
        .def("is_fitted", &ingenuityml::decomposition::SparseCoder::is_fitted)
        .def("dictionary", &ingenuityml::decomposition::SparseCoder::dictionary);

    py::class_<ingenuityml::decomposition::DictionaryLearning, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "DictionaryLearning")
        .def(py::init<int, double, int, double, int>(),
             py::arg("n_components") = 2, py::arg("alpha") = 1.0, py::arg("max_iter") = 100,
             py::arg("tol") = 1e-4, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::decomposition::DictionaryLearning::fit)
        .def("transform", &ingenuityml::decomposition::DictionaryLearning::transform)
        .def("inverse_transform", &ingenuityml::decomposition::DictionaryLearning::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::DictionaryLearning::fit_transform)
        .def("get_params", &ingenuityml::decomposition::DictionaryLearning::get_params)
        .def("set_params", &ingenuityml::decomposition::DictionaryLearning::set_params)
        .def("is_fitted", &ingenuityml::decomposition::DictionaryLearning::is_fitted)
        .def("components", &ingenuityml::decomposition::DictionaryLearning::components)
        .def("codes", &ingenuityml::decomposition::DictionaryLearning::codes);

    py::class_<ingenuityml::decomposition::MiniBatchDictionaryLearning, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "MiniBatchDictionaryLearning")
        .def(py::init<int, double, int, int, double, int>(),
             py::arg("n_components") = 2, py::arg("alpha") = 1.0, py::arg("max_iter") = 100,
             py::arg("batch_size") = 100, py::arg("tol") = 1e-4, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::decomposition::MiniBatchDictionaryLearning::fit)
        .def("transform", &ingenuityml::decomposition::MiniBatchDictionaryLearning::transform)
        .def("inverse_transform", &ingenuityml::decomposition::MiniBatchDictionaryLearning::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::MiniBatchDictionaryLearning::fit_transform)
        .def("get_params", &ingenuityml::decomposition::MiniBatchDictionaryLearning::get_params)
        .def("set_params", &ingenuityml::decomposition::MiniBatchDictionaryLearning::set_params)
        .def("is_fitted", &ingenuityml::decomposition::MiniBatchDictionaryLearning::is_fitted)
        .def("components", &ingenuityml::decomposition::MiniBatchDictionaryLearning::components);

    py::class_<ingenuityml::decomposition::LDA, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "LDA")
        .def(py::init<int>(), py::arg("n_components") = -1)
        .def("fit", &ingenuityml::decomposition::LDA::fit)
        .def("transform", &ingenuityml::decomposition::LDA::transform)
        .def("inverse_transform", &ingenuityml::decomposition::LDA::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::LDA::fit_transform)
        .def("get_params", &ingenuityml::decomposition::LDA::get_params)
        .def("set_params", &ingenuityml::decomposition::LDA::set_params)
        .def("set_params", [](ingenuityml::decomposition::LDA& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::decomposition::LDA::is_fitted)
        .def("components", &ingenuityml::decomposition::LDA::components)
        .def("explained_variance", &ingenuityml::decomposition::LDA::explained_variance)
        .def("explained_variance_ratio", &ingenuityml::decomposition::LDA::explained_variance_ratio)
        .def("mean", &ingenuityml::decomposition::LDA::mean)
        .def("class_means", &ingenuityml::decomposition::LDA::class_means)
        .def("classes", &ingenuityml::decomposition::LDA::classes);

    py::class_<ingenuityml::decomposition::LatentDirichletAllocation, ingenuityml::Estimator, ingenuityml::Transformer>(decomp_module, "LatentDirichletAllocation")
        .def(py::init<int, int, double, double, int, const std::string&, double, double, int, int, double, double, double, int>(),
             py::arg("n_components") = 10, py::arg("max_iter") = 10,
             py::arg("doc_topic_prior") = 0.1, py::arg("topic_word_prior") = 0.01,
             py::arg("random_state") = -1, py::arg("learning_method") = "batch",
             py::arg("learning_decay") = 0.7, py::arg("learning_offset") = 10.0, py::arg("batch_size") = 128,
             py::arg("evaluate_every") = -1, py::arg("total_samples") = 1.0e6, py::arg("perp_tol") = 1e-1,
             py::arg("mean_change_tol") = 1e-3, py::arg("max_doc_update_iter") = 100)
        .def("partial_fit", &ingenuityml::decomposition::LatentDirichletAllocation::partial_fit)
        .def("fit", &ingenuityml::decomposition::LatentDirichletAllocation::fit)
        .def("transform", &ingenuityml::decomposition::LatentDirichletAllocation::transform)
        .def("inverse_transform", &ingenuityml::decomposition::LatentDirichletAllocation::inverse_transform)
        .def("fit_transform", &ingenuityml::decomposition::LatentDirichletAllocation::fit_transform)
        .def("get_params", &ingenuityml::decomposition::LatentDirichletAllocation::get_params)
        .def("set_params", &ingenuityml::decomposition::LatentDirichletAllocation::set_params)
        .def("is_fitted", &ingenuityml::decomposition::LatentDirichletAllocation::is_fitted)
        .def("components", &ingenuityml::decomposition::LatentDirichletAllocation::components)
        .def("doc_topic", &ingenuityml::decomposition::LatentDirichletAllocation::doc_topic);

    // Cross-Decomposition
    py::module_ cross_module = m.def_submodule("cross_decomposition", "Cross-decomposition algorithms");
    py::class_<ingenuityml::cross_decomposition::PLSCanonical, ingenuityml::Estimator, ingenuityml::Transformer>(cross_module, "PLSCanonical")
        .def(py::init<int, bool, int, double, const std::string&>(),
             py::arg("n_components") = 2, py::arg("scale") = true, py::arg("max_iter") = 500, py::arg("tol") = 1e-6,
             py::arg("algorithm") = "nipals")
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&>(&ingenuityml::cross_decomposition::PLSCanonical::fit))
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::MatrixXd&>(&ingenuityml::cross_decomposition::PLSCanonical::fit))
        .def("predict", [](const ingenuityml::cross_decomposition::PLSCanonical& self, const ingenuityml::MatrixXd& X) {
            return self.predict_multi(X);
        })
        .def("transform", &ingenuityml::cross_decomposition::PLSCanonical::transform)
        .def("inverse_transform", &ingenuityml::cross_decomposition::PLSCanonical::inverse_transform)
        .def("transform_y", &ingenuityml::cross_decomposition::PLSCanonical::transform_y)
        .def("fit_transform", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&>(&ingenuityml::cross_decomposition::PLSCanonical::fit_transform))
        .def("fit_transform", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::MatrixXd&>(&ingenuityml::cross_decomposition::PLSCanonical::fit_transform))
        .def("get_params", &ingenuityml::cross_decomposition::PLSCanonical::get_params)
        .def("set_params", &ingenuityml::cross_decomposition::PLSCanonical::set_params)
        .def("is_fitted", &ingenuityml::cross_decomposition::PLSCanonical::is_fitted)
        .def("x_weights", &ingenuityml::cross_decomposition::PLSCanonical::x_weights)
        .def("y_weights", &ingenuityml::cross_decomposition::PLSCanonical::y_weights)
        .def("x_loadings", &ingenuityml::cross_decomposition::PLSCanonical::x_loadings)
        .def("y_loadings", &ingenuityml::cross_decomposition::PLSCanonical::y_loadings)
        .def("x_scores", &ingenuityml::cross_decomposition::PLSCanonical::x_scores)
        .def("y_scores", &ingenuityml::cross_decomposition::PLSCanonical::y_scores);

    py::class_<ingenuityml::cross_decomposition::PLSRegression, ingenuityml::Estimator, ingenuityml::Regressor, ingenuityml::Transformer>(cross_module, "PLSRegression")
        .def(py::init<int, bool, int, double>(),
             py::arg("n_components") = 2, py::arg("scale") = true, py::arg("max_iter") = 500, py::arg("tol") = 1e-6)
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&>(&ingenuityml::cross_decomposition::PLSRegression::fit))
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::MatrixXd&>(&ingenuityml::cross_decomposition::PLSRegression::fit))
        .def("predict", [](const ingenuityml::cross_decomposition::PLSRegression& self, const ingenuityml::MatrixXd& X) {
            return self.predict_multi(X);
        })
        .def("predict_multi", &ingenuityml::cross_decomposition::PLSRegression::predict_multi)
        .def("transform", &ingenuityml::cross_decomposition::PLSRegression::transform)
        .def("inverse_transform", &ingenuityml::cross_decomposition::PLSRegression::inverse_transform)
        .def("transform_y", &ingenuityml::cross_decomposition::PLSRegression::transform_y)
        .def("fit_transform", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&>(&ingenuityml::cross_decomposition::PLSRegression::fit_transform))
        .def("fit_transform", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::MatrixXd&>(&ingenuityml::cross_decomposition::PLSRegression::fit_transform))
        .def("get_params", &ingenuityml::cross_decomposition::PLSRegression::get_params)
        .def("set_params", &ingenuityml::cross_decomposition::PLSRegression::set_params)
        .def("is_fitted", &ingenuityml::cross_decomposition::PLSRegression::is_fitted)
        .def("x_weights", &ingenuityml::cross_decomposition::PLSRegression::x_weights)
        .def("y_weights", &ingenuityml::cross_decomposition::PLSRegression::y_weights)
        .def("x_loadings", &ingenuityml::cross_decomposition::PLSRegression::x_loadings)
        .def("y_loadings", &ingenuityml::cross_decomposition::PLSRegression::y_loadings)
        .def("x_scores", &ingenuityml::cross_decomposition::PLSRegression::x_scores)
        .def("y_scores", &ingenuityml::cross_decomposition::PLSRegression::y_scores)
        .def("coef", &ingenuityml::cross_decomposition::PLSRegression::coef)
        .def("intercept", &ingenuityml::cross_decomposition::PLSRegression::intercept);

    py::class_<ingenuityml::cross_decomposition::CCA, ingenuityml::Estimator, ingenuityml::Transformer>(cross_module, "CCA")
        .def(py::init<int, bool, int, double>(),
             py::arg("n_components") = 2, py::arg("scale") = true, py::arg("max_iter") = 500, py::arg("tol") = 1e-6)
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&>(&ingenuityml::cross_decomposition::CCA::fit))
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::MatrixXd&>(&ingenuityml::cross_decomposition::CCA::fit))
        .def("predict", [](const ingenuityml::cross_decomposition::CCA& self, const ingenuityml::MatrixXd& X) {
            return self.predict_multi(X);
        })
        .def("transform", &ingenuityml::cross_decomposition::CCA::transform)
        .def("inverse_transform", &ingenuityml::cross_decomposition::CCA::inverse_transform)
        .def("transform_y", &ingenuityml::cross_decomposition::CCA::transform_y)
        .def("fit_transform", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&>(&ingenuityml::cross_decomposition::CCA::fit_transform))
        .def("fit_transform", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::MatrixXd&>(&ingenuityml::cross_decomposition::CCA::fit_transform))
        .def("get_params", &ingenuityml::cross_decomposition::CCA::get_params)
        .def("set_params", &ingenuityml::cross_decomposition::CCA::set_params)
        .def("is_fitted", &ingenuityml::cross_decomposition::CCA::is_fitted)
        .def("x_weights", &ingenuityml::cross_decomposition::CCA::x_weights)
        .def("y_weights", &ingenuityml::cross_decomposition::CCA::y_weights)
        .def("x_scores", &ingenuityml::cross_decomposition::CCA::x_scores)
        .def("y_scores", &ingenuityml::cross_decomposition::CCA::y_scores)
        .def("correlations", &ingenuityml::cross_decomposition::CCA::correlations);

    py::class_<ingenuityml::cross_decomposition::PLSSVD, ingenuityml::Estimator, ingenuityml::Transformer>(cross_module, "PLSSVD")
        .def(py::init<int, bool>(), py::arg("n_components") = 2, py::arg("scale") = true)
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&>(&ingenuityml::cross_decomposition::PLSSVD::fit))
        .def("fit", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::MatrixXd&>(&ingenuityml::cross_decomposition::PLSSVD::fit))
        .def("transform", &ingenuityml::cross_decomposition::PLSSVD::transform)
        .def("transform_y", &ingenuityml::cross_decomposition::PLSSVD::transform_y)
        .def("fit_transform", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&>(&ingenuityml::cross_decomposition::PLSSVD::fit_transform))
        .def("fit_transform", py::overload_cast<const ingenuityml::MatrixXd&, const ingenuityml::MatrixXd&>(&ingenuityml::cross_decomposition::PLSSVD::fit_transform))
        .def("get_params", &ingenuityml::cross_decomposition::PLSSVD::get_params)
        .def("set_params", &ingenuityml::cross_decomposition::PLSSVD::set_params)
        .def("is_fitted", &ingenuityml::cross_decomposition::PLSSVD::is_fitted)
        .def("x_weights", &ingenuityml::cross_decomposition::PLSSVD::x_weights)
        .def("y_weights", &ingenuityml::cross_decomposition::PLSSVD::y_weights)
        .def("x_scores", &ingenuityml::cross_decomposition::PLSSVD::x_scores)
        .def("y_scores", &ingenuityml::cross_decomposition::PLSSVD::y_scores);

    // Random Projection
    py::module_ random_projection_module = m.def_submodule("random_projection", "Random projection algorithms");
    py::class_<ingenuityml::random_projection::GaussianRandomProjection, ingenuityml::Estimator, ingenuityml::Transformer>(random_projection_module, "GaussianRandomProjection")
        .def(py::init<int, int, double, bool>(), py::arg("n_components") = -1, py::arg("random_state") = -1,
             py::arg("eps") = 0.1, py::arg("compute_inverse_components") = false)
        .def("fit", &ingenuityml::random_projection::GaussianRandomProjection::fit)
        .def("transform", &ingenuityml::random_projection::GaussianRandomProjection::transform)
        .def("inverse_transform", &ingenuityml::random_projection::GaussianRandomProjection::inverse_transform)
        .def("inverse_components", &ingenuityml::random_projection::GaussianRandomProjection::inverse_components)
        .def("fit_transform", &ingenuityml::random_projection::GaussianRandomProjection::fit_transform)
        .def("get_params", &ingenuityml::random_projection::GaussianRandomProjection::get_params)
        .def("set_params", &ingenuityml::random_projection::GaussianRandomProjection::set_params)
        .def("is_fitted", &ingenuityml::random_projection::GaussianRandomProjection::is_fitted)
        .def("components", &ingenuityml::random_projection::GaussianRandomProjection::components);

    py::class_<ingenuityml::random_projection::SparseRandomProjection, ingenuityml::Estimator, ingenuityml::Transformer>(random_projection_module, "SparseRandomProjection")
        .def(py::init<int, double, int, double, bool, bool>(),
             py::arg("n_components") = -1, py::arg("density") = -1.0, py::arg("random_state") = -1,
             py::arg("eps") = 0.1, py::arg("dense_output") = false, py::arg("compute_inverse_components") = false)
        .def("fit", &ingenuityml::random_projection::SparseRandomProjection::fit)
        .def("transform", [](const ingenuityml::random_projection::SparseRandomProjection& self, const ingenuityml::MatrixXd& X) {
            ingenuityml::MatrixXd projected = self.transform(X);
            if (self.dense_output()) {
                return py::cast(projected);
            }
            return py::module_::import("scipy.sparse").attr("csr_matrix")(py::cast(projected));
        })
        .def("inverse_transform", &ingenuityml::random_projection::SparseRandomProjection::inverse_transform)
        .def("inverse_components", &ingenuityml::random_projection::SparseRandomProjection::inverse_components)
        .def("fit_transform", &ingenuityml::random_projection::SparseRandomProjection::fit_transform)
        .def("get_params", &ingenuityml::random_projection::SparseRandomProjection::get_params)
        .def("set_params", &ingenuityml::random_projection::SparseRandomProjection::set_params)
        .def("is_fitted", &ingenuityml::random_projection::SparseRandomProjection::is_fitted)
        .def("components", &ingenuityml::random_projection::SparseRandomProjection::components);

    // Gaussian Processes
    py::module_ gaussian_process_module = m.def_submodule("gaussian_process", "Gaussian process models");
    py::class_<ingenuityml::gaussian_process::GaussianProcessRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(gaussian_process_module, "GaussianProcessRegressor")
        .def(py::init<double, double, bool>(), py::arg("length_scale") = 1.0, py::arg("alpha") = 1e-10, py::arg("normalize_y") = true)
        .def("fit", &ingenuityml::gaussian_process::GaussianProcessRegressor::fit)
        .def("predict", &ingenuityml::gaussian_process::GaussianProcessRegressor::predict)
        .def("get_params", &ingenuityml::gaussian_process::GaussianProcessRegressor::get_params)
        .def("set_params", &ingenuityml::gaussian_process::GaussianProcessRegressor::set_params)
        .def("is_fitted", &ingenuityml::gaussian_process::GaussianProcessRegressor::is_fitted);

    py::class_<ingenuityml::gaussian_process::GaussianProcessClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(gaussian_process_module, "GaussianProcessClassifier")
        .def(py::init<double, double>(), py::arg("length_scale") = 1.0, py::arg("alpha") = 1e-10)
        .def("fit", &ingenuityml::gaussian_process::GaussianProcessClassifier::fit)
        .def("predict", &ingenuityml::gaussian_process::GaussianProcessClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::gaussian_process::GaussianProcessClassifier::predict_proba)
        .def("decision_function", &ingenuityml::gaussian_process::GaussianProcessClassifier::decision_function)
        .def("get_params", &ingenuityml::gaussian_process::GaussianProcessClassifier::get_params)
        .def("set_params", &ingenuityml::gaussian_process::GaussianProcessClassifier::set_params)
        .def("is_fitted", &ingenuityml::gaussian_process::GaussianProcessClassifier::is_fitted)
        .def("classes", &ingenuityml::gaussian_process::GaussianProcessClassifier::classes);

    // Density Estimation
    py::module_ density_module = m.def_submodule("density", "Density estimation");
    py::class_<ingenuityml::density::KernelDensity, ingenuityml::Estimator>(density_module, "KernelDensity")
        .def(py::init<double, const std::string&, const std::string&, const std::string&, double, double, bool, int, double>(),
             py::arg("bandwidth") = 1.0, py::arg("kernel") = "gaussian", py::arg("algorithm") = "auto",
             py::arg("metric") = "euclidean", py::arg("atol") = 0.0, py::arg("rtol") = 0.0,
             py::arg("breadth_first") = true, py::arg("leaf_size") = 40, py::arg("metric_params_p") = 2.0)
        .def(py::init<const std::string&, const std::string&, const std::string&, const std::string&, double, double, bool, int, double>(),
             py::arg("bandwidth"), py::arg("kernel") = "gaussian", py::arg("algorithm") = "auto",
             py::arg("metric") = "euclidean", py::arg("atol") = 0.0, py::arg("rtol") = 0.0,
             py::arg("breadth_first") = true, py::arg("leaf_size") = 40, py::arg("metric_params_p") = 2.0)
        .def("fit", &fit_with_sample_weight<ingenuityml::density::KernelDensity>, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("score_samples", &ingenuityml::density::KernelDensity::score_samples)
        .def("score", &ingenuityml::density::KernelDensity::score)
        .def("get_params", &ingenuityml::density::KernelDensity::get_params)
        .def("set_params", &ingenuityml::density::KernelDensity::set_params)
        .def("is_fitted", &ingenuityml::density::KernelDensity::is_fitted);

    // Covariance estimation
    py::module_ covariance_module = m.def_submodule("covariance", "Covariance estimation");

    auto empirical_cov_fit = [](ingenuityml::covariance::EmpiricalCovariance& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::covariance::EmpiricalCovariance& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto shrunk_cov_fit = [](ingenuityml::covariance::ShrunkCovariance& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::covariance::ShrunkCovariance& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto ledoit_cov_fit = [](ingenuityml::covariance::LedoitWolf& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::covariance::LedoitWolf& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto oas_cov_fit = [](ingenuityml::covariance::OAS& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::covariance::OAS& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto mcd_fit = [](ingenuityml::covariance::MinCovDet& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::covariance::MinCovDet& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto envelope_fit = [](ingenuityml::covariance::EllipticEnvelope& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::covariance::EllipticEnvelope& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };

    py::class_<ingenuityml::covariance::EmpiricalCovariance, ingenuityml::Estimator>(covariance_module, "EmpiricalCovariance")
        .def(py::init<bool, bool>(), py::arg("assume_centered") = false, py::arg("store_precision") = true)
        .def("fit", empirical_cov_fit, py::arg("X"), py::arg("y") = py::none())
        .def("mahalanobis", &ingenuityml::covariance::EmpiricalCovariance::mahalanobis)
        .def("score_samples", &ingenuityml::covariance::EmpiricalCovariance::score_samples)
        .def("covariance", &ingenuityml::covariance::EmpiricalCovariance::covariance)
        .def("location", &ingenuityml::covariance::EmpiricalCovariance::location)
        .def("precision", &ingenuityml::covariance::EmpiricalCovariance::precision)
        .def("get_params", &ingenuityml::covariance::EmpiricalCovariance::get_params)
        .def("set_params", &ingenuityml::covariance::EmpiricalCovariance::set_params)
        .def("is_fitted", &ingenuityml::covariance::EmpiricalCovariance::is_fitted);

    py::class_<ingenuityml::covariance::ShrunkCovariance, ingenuityml::Estimator>(covariance_module, "ShrunkCovariance")
        .def(py::init<double, bool, bool>(), py::arg("shrinkage") = 0.1, py::arg("assume_centered") = false, py::arg("store_precision") = true)
        .def("fit", shrunk_cov_fit, py::arg("X"), py::arg("y") = py::none())
        .def("mahalanobis", &ingenuityml::covariance::ShrunkCovariance::mahalanobis)
        .def("score_samples", &ingenuityml::covariance::ShrunkCovariance::score_samples)
        .def("covariance", &ingenuityml::covariance::ShrunkCovariance::covariance)
        .def("location", &ingenuityml::covariance::ShrunkCovariance::location)
        .def("precision", &ingenuityml::covariance::ShrunkCovariance::precision)
        .def("shrinkage", &ingenuityml::covariance::ShrunkCovariance::shrinkage)
        .def("get_params", &ingenuityml::covariance::ShrunkCovariance::get_params)
        .def("set_params", &ingenuityml::covariance::ShrunkCovariance::set_params)
        .def("is_fitted", &ingenuityml::covariance::ShrunkCovariance::is_fitted);

    py::class_<ingenuityml::covariance::LedoitWolf, ingenuityml::Estimator>(covariance_module, "LedoitWolf")
        .def(py::init<bool, bool, int>(), py::arg("assume_centered") = false,
             py::arg("store_precision") = true, py::arg("block_size") = 1000)
        .def("fit", ledoit_cov_fit, py::arg("X"), py::arg("y") = py::none())
        .def("mahalanobis", &ingenuityml::covariance::LedoitWolf::mahalanobis)
        .def("score_samples", &ingenuityml::covariance::LedoitWolf::score_samples)
        .def("covariance", &ingenuityml::covariance::LedoitWolf::covariance)
        .def("location", &ingenuityml::covariance::LedoitWolf::location)
        .def("precision", &ingenuityml::covariance::LedoitWolf::precision)
        .def("shrinkage", &ingenuityml::covariance::LedoitWolf::shrinkage)
        .def("get_params", &ingenuityml::covariance::LedoitWolf::get_params)
        .def("set_params", &ingenuityml::covariance::LedoitWolf::set_params)
        .def("is_fitted", &ingenuityml::covariance::LedoitWolf::is_fitted);

    py::class_<ingenuityml::covariance::OAS, ingenuityml::Estimator>(covariance_module, "OAS")
        .def(py::init<bool, bool>(), py::arg("assume_centered") = false, py::arg("store_precision") = true)
        .def("fit", oas_cov_fit, py::arg("X"), py::arg("y") = py::none())
        .def("mahalanobis", &ingenuityml::covariance::OAS::mahalanobis)
        .def("score_samples", &ingenuityml::covariance::OAS::score_samples)
        .def("covariance", &ingenuityml::covariance::OAS::covariance)
        .def("location", &ingenuityml::covariance::OAS::location)
        .def("precision", &ingenuityml::covariance::OAS::precision)
        .def("shrinkage", &ingenuityml::covariance::OAS::shrinkage)
        .def("get_params", &ingenuityml::covariance::OAS::get_params)
        .def("set_params", &ingenuityml::covariance::OAS::set_params)
        .def("is_fitted", &ingenuityml::covariance::OAS::is_fitted);

    py::class_<ingenuityml::covariance::MinCovDet, ingenuityml::Estimator>(covariance_module, "MinCovDet")
        .def(py::init<double, bool, int, double, int, bool>(),
             py::arg("support_fraction") = 0.75, py::arg("assume_centered") = false,
             py::arg("max_iter") = 100, py::arg("tol") = 1e-3, py::arg("random_state") = -1,
             py::arg("store_precision") = true)
        .def("fit", mcd_fit, py::arg("X"), py::arg("y") = py::none())
        .def("mahalanobis", &ingenuityml::covariance::MinCovDet::mahalanobis)
        .def("score_samples", &ingenuityml::covariance::MinCovDet::score_samples)
        .def("covariance", &ingenuityml::covariance::MinCovDet::covariance)
        .def("location", &ingenuityml::covariance::MinCovDet::location)
        .def("precision", &ingenuityml::covariance::MinCovDet::precision)
        .def("support", &ingenuityml::covariance::MinCovDet::support)
        .def("get_params", &ingenuityml::covariance::MinCovDet::get_params)
        .def("set_params", &ingenuityml::covariance::MinCovDet::set_params)
        .def("is_fitted", &ingenuityml::covariance::MinCovDet::is_fitted);

    py::class_<ingenuityml::covariance::EllipticEnvelope, ingenuityml::Estimator>(covariance_module, "EllipticEnvelope")
        .def(py::init<double, double, int, double, int, bool, bool>(),
             py::arg("contamination") = 0.1, py::arg("support_fraction") = 0.75,
             py::arg("max_iter") = 100, py::arg("tol") = 1e-3, py::arg("random_state") = -1,
             py::arg("assume_centered") = false, py::arg("store_precision") = true)
        .def("fit", envelope_fit, py::arg("X"), py::arg("y") = py::none())
        .def("predict", &ingenuityml::covariance::EllipticEnvelope::predict)
        .def("decision_function", &ingenuityml::covariance::EllipticEnvelope::decision_function)
        .def("score_samples", &ingenuityml::covariance::EllipticEnvelope::score_samples)
        .def("covariance", &ingenuityml::covariance::EllipticEnvelope::covariance)
        .def("location", &ingenuityml::covariance::EllipticEnvelope::location)
        .def("precision", &ingenuityml::covariance::EllipticEnvelope::precision)
        .def("threshold", &ingenuityml::covariance::EllipticEnvelope::threshold)
        .def("get_params", &ingenuityml::covariance::EllipticEnvelope::get_params)
        .def("set_params", &ingenuityml::covariance::EllipticEnvelope::set_params)
        .def("is_fitted", &ingenuityml::covariance::EllipticEnvelope::is_fitted);

    auto glasso_fit = [](ingenuityml::covariance::GraphicalLasso& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none())
        -> ingenuityml::covariance::GraphicalLasso& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto glasso_cv_fit = [](ingenuityml::covariance::GraphicalLassoCV& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none())
        -> ingenuityml::covariance::GraphicalLassoCV& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    py::class_<ingenuityml::covariance::GraphicalLasso, ingenuityml::Estimator>(covariance_module, "GraphicalLasso")
        .def(py::init([](double alpha, double tol, double enet_tol, int max_iter, bool assume_centered,
                         const std::string& mode, py::object covariance, double eps) {
                 std::string covariance_input;
                 if (!covariance.is_none()) {
                     covariance_input = covariance.cast<std::string>();
                 }
                 return ingenuityml::covariance::GraphicalLasso(alpha, tol, enet_tol, max_iter, assume_centered, mode,
                                                                covariance_input, eps);
             }),
             py::arg("alpha") = 0.01, py::arg("tol") = 1e-4, py::arg("enet_tol") = 1e-4,
             py::arg("max_iter") = 100, py::arg("assume_centered") = false, py::arg("mode") = "cd",
             py::arg("covariance") = py::none(), py::arg("eps") = 2.2204460492503131e-16)
        .def("fit", glasso_fit, py::arg("X"), py::arg("y") = py::none())
        .def("covariance", &ingenuityml::covariance::GraphicalLasso::covariance)
        .def("precision", &ingenuityml::covariance::GraphicalLasso::precision)
        .def("location", &ingenuityml::covariance::GraphicalLasso::location)
        .def("n_iter", &ingenuityml::covariance::GraphicalLasso::n_iter)
        .def("is_fitted", &ingenuityml::covariance::GraphicalLasso::is_fitted);
    py::class_<ingenuityml::covariance::GraphicalLassoCV, ingenuityml::Estimator>(covariance_module, "GraphicalLassoCV")
        .def(py::init<std::vector<double>, int, int, int, double, double, int, bool>(),
             py::arg("alphas") = std::vector<double>{}, py::arg("n_alphas") = 4, py::arg("n_refinements") = 4,
             py::arg("cv") = 5, py::arg("tol") = 1e-4, py::arg("enet_tol") = 1e-4,
             py::arg("max_iter") = 100, py::arg("assume_centered") = false)
        .def("fit", glasso_cv_fit, py::arg("X"), py::arg("y") = py::none())
        .def("alpha", &ingenuityml::covariance::GraphicalLassoCV::alpha)
        .def("covariance", &ingenuityml::covariance::GraphicalLassoCV::covariance)
        .def("precision", &ingenuityml::covariance::GraphicalLassoCV::precision)
        .def("location", &ingenuityml::covariance::GraphicalLassoCV::location)
        .def("n_iter", &ingenuityml::covariance::GraphicalLassoCV::n_iter)
        .def("is_fitted", &ingenuityml::covariance::GraphicalLassoCV::is_fitted);

    // SVM
    py::module_ svm_module = m.def_submodule("svm", "Support Vector Machines");
    auto linear_svc_init = [](double C, int max_iter, double lr, int random_state, double tol, bool fit_intercept,
                               const std::string& loss, const std::string& dual, const std::string& penalty,
                               const std::string& multi_class, double intercept_scaling, py::object class_weight) {
        std::string mode = "none";
        std::vector<int> labels;
        std::vector<double> values;
        if (class_weight.is_none()) {
            mode = "none";
        } else if (py::isinstance<py::str>(class_weight)) {
            mode = class_weight.cast<std::string>();
            if (mode != "none" && mode != "balanced") {
                throw std::invalid_argument("class_weight must be None, 'balanced', or a dict");
            }
        } else if (py::isinstance<py::dict>(class_weight)) {
            mode = "dict";
            for (const auto& item : class_weight.cast<py::dict>()) {
                labels.push_back(item.first.cast<int>());
                values.push_back(item.second.cast<double>());
            }
        } else {
            throw std::invalid_argument("class_weight must be None, 'balanced', or a dict");
        }
        return ingenuityml::svm::LinearSVC(
            C, max_iter, lr, random_state, tol, fit_intercept, loss, dual, penalty, multi_class, intercept_scaling,
            mode, labels, values);
    };
    py::class_<ingenuityml::svm::LinearSVC, ingenuityml::Estimator, ingenuityml::Classifier>(svm_module, "LinearSVC")
        .def(py::init(linear_svc_init),
             py::arg("C")=1.0, py::arg("max_iter")=1000, py::arg("lr")=0.01, py::arg("random_state")=-1,
             py::arg("tol")=1e-4, py::arg("fit_intercept")=true, py::arg("loss")="squared_hinge",
             py::arg("dual")="auto", py::arg("penalty")="l2", py::arg("multi_class")="ovr",
             py::arg("intercept_scaling")=1.0, py::arg("class_weight")=py::none())
        .def("fit", [](ingenuityml::svm::LinearSVC& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::svm::LinearSVC& {
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict", &ingenuityml::svm::LinearSVC::predict_classes)
        .def("predict_proba", &ingenuityml::svm::LinearSVC::predict_proba)
        .def("decision_function", &ingenuityml::svm::LinearSVC::decision_function)
        .def("coef", [](const ingenuityml::svm::LinearSVC& self) { return self.coef(); })
        .def("intercept", [](const ingenuityml::svm::LinearSVC& self) { return self.intercept(); })
        .def("classes", &ingenuityml::svm::LinearSVC::classes)
        .def("get_params", &ingenuityml::svm::LinearSVC::get_params)
        .def("set_params", &ingenuityml::svm::LinearSVC::set_params)
        .def("is_fitted", &ingenuityml::svm::LinearSVC::is_fitted)
        .def("save", &ingenuityml::svm::LinearSVC::save)
        .def("load", &ingenuityml::svm::LinearSVC::load);

    py::class_<ingenuityml::svm::SVR, ingenuityml::Estimator, ingenuityml::Regressor>(svm_module, "SVR")
        .def(py::init<double,double,int,double,int,const std::string&,double,double,double,double,bool,double>(),
             py::arg("C")=1.0, py::arg("epsilon")=0.1, py::arg("max_iter")=1000,
             py::arg("lr")=0.01, py::arg("random_state")=-1,
             py::arg("kernel")="linear", py::arg("gamma")=0.0, py::arg("degree")=3.0, py::arg("coef0")=0.0,
             py::arg("tol")=1e-3, py::arg("shrinking")=true, py::arg("cache_size")=200.0)
        .def("fit", &fit_with_sample_weight<ingenuityml::svm::SVR>, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::svm::SVR::predict)
        .def("get_params", &ingenuityml::svm::SVR::get_params)
        .def("set_params", &ingenuityml::svm::SVR::set_params)
        .def("is_fitted", &ingenuityml::svm::SVR::is_fitted)
        .def("coef", &ingenuityml::svm::SVR::coef)
        .def("intercept", &ingenuityml::svm::SVR::intercept);

    py::class_<ingenuityml::svm::LinearSVR, ingenuityml::Estimator, ingenuityml::Regressor>(svm_module, "LinearSVR")
        .def(py::init<double,double,int,double,int,double,bool,const std::string&,const std::string&,double>(),
             py::arg("C")=1.0, py::arg("epsilon")=0.1, py::arg("max_iter")=1000,
             py::arg("lr")=0.01, py::arg("random_state")=-1, py::arg("tol")=1e-4,
             py::arg("fit_intercept")=true, py::arg("loss")="epsilon_insensitive",
             py::arg("dual")="auto", py::arg("intercept_scaling")=1.0)
        .def("fit", [](ingenuityml::svm::LinearSVR& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::svm::LinearSVR& {
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict", &ingenuityml::svm::LinearSVR::predict)
        .def("get_params", &ingenuityml::svm::LinearSVR::get_params)
        .def("set_params", &ingenuityml::svm::LinearSVR::set_params)
        .def("is_fitted", &ingenuityml::svm::LinearSVR::is_fitted)
        .def("coef", &ingenuityml::svm::LinearSVR::coef)
        .def("intercept", &ingenuityml::svm::LinearSVR::intercept);

    py::class_<ingenuityml::svm::NuSVC, ingenuityml::Estimator, ingenuityml::Classifier>(svm_module, "NuSVC")
        .def(py::init([](double nu, int max_iter, double lr, int random_state, const std::string& kernel, double gamma,
                         double degree, double coef0, double tol, bool probability, bool shrinking, double cache_size,
                         py::object class_weight, const std::string& decision_function_shape, bool break_ties) {
                 std::string mode = "none";
                 std::vector<int> labels;
                 std::vector<double> values;
                 if (class_weight.is_none()) {
                     mode = "none";
                 } else if (py::isinstance<py::str>(class_weight)) {
                     mode = class_weight.cast<std::string>();
                 } else if (py::isinstance<py::dict>(class_weight)) {
                     mode = "dict";
                     for (const auto& item : class_weight.cast<py::dict>()) {
                         labels.push_back(item.first.cast<int>());
                         values.push_back(item.second.cast<double>());
                     }
                 } else {
                     throw std::invalid_argument("class_weight must be None, 'balanced', or a dict");
                 }
                 return ingenuityml::svm::NuSVC(nu, max_iter, lr, random_state, kernel, gamma, degree, coef0, tol,
                                                probability, shrinking, cache_size, mode, labels, values,
                                                decision_function_shape, break_ties);
             }),
             py::arg("nu")=0.5, py::arg("max_iter")=1000,
             py::arg("lr")=0.01, py::arg("random_state")=-1,
             py::arg("kernel")="rbf", py::arg("gamma")=0.0, py::arg("degree")=3.0,
             py::arg("coef0")=0.0, py::arg("tol")=1e-3, py::arg("probability")=false,
             py::arg("shrinking")=true, py::arg("cache_size")=200.0, py::arg("class_weight")=py::none(),
             py::arg("decision_function_shape")="ovr", py::arg("break_ties")=false)
        .def("fit", &fit_with_sample_weight<ingenuityml::svm::NuSVC>, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::svm::NuSVC::predict_classes)
        .def("predict_proba", &ingenuityml::svm::NuSVC::predict_proba)
        .def("predict_log_proba", &ingenuityml::svm::NuSVC::predict_log_proba)
        .def("decision_function", &ingenuityml::svm::NuSVC::decision_function)
        .def("get_params", &ingenuityml::svm::NuSVC::get_params)
        .def("set_params", &ingenuityml::svm::NuSVC::set_params)
        .def("is_fitted", &ingenuityml::svm::NuSVC::is_fitted)
        .def("classes", &ingenuityml::svm::NuSVC::classes);

    py::class_<ingenuityml::svm::NuSVR, ingenuityml::Estimator, ingenuityml::Regressor>(svm_module, "NuSVR")
        .def(py::init<double,double,int,double,int,const std::string&,double,double,double,double,bool,double>(),
             py::arg("nu")=0.5, py::arg("C")=1.0, py::arg("max_iter")=1000,
             py::arg("lr")=0.01, py::arg("random_state")=-1,
             py::arg("kernel")="linear", py::arg("gamma")=0.0, py::arg("degree")=3.0,
             py::arg("coef0")=0.0, py::arg("tol")=1e-3, py::arg("shrinking")=true, py::arg("cache_size")=200.0)
        .def("fit", &fit_with_sample_weight<ingenuityml::svm::NuSVR>, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::svm::NuSVR::predict)
        .def("get_params", &ingenuityml::svm::NuSVR::get_params)
        .def("set_params", &ingenuityml::svm::NuSVR::set_params)
        .def("is_fitted", &ingenuityml::svm::NuSVR::is_fitted)
        .def("coef", &ingenuityml::svm::NuSVR::coef)
        .def("intercept", &ingenuityml::svm::NuSVR::intercept);

    py::class_<ingenuityml::svm::OneClassSVM, ingenuityml::Estimator>(svm_module, "OneClassSVM")
        .def(py::init<double,double,const std::string&,int,double,int,double,double,double,bool,double>(),
             py::arg("nu")=0.5, py::arg("gamma")=0.0, py::arg("kernel")="rbf",
             py::arg("max_iter")=1000, py::arg("lr")=0.01, py::arg("random_state")=-1,
             py::arg("tol")=1e-3, py::arg("degree")=3.0, py::arg("coef0")=0.0,
             py::arg("shrinking")=true, py::arg("cache_size")=200.0)
        .def("fit", &fit_with_sample_weight<ingenuityml::svm::OneClassSVM>, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::svm::OneClassSVM::predict)
        .def("decision_function", &ingenuityml::svm::OneClassSVM::decision_function)
        .def("score_samples", &ingenuityml::svm::OneClassSVM::score_samples)
        .def("get_params", &ingenuityml::svm::OneClassSVM::get_params)
        .def("set_params", &ingenuityml::svm::OneClassSVM::set_params)
        .def("is_fitted", &ingenuityml::svm::OneClassSVM::is_fitted)
        .def("get_threshold", &ingenuityml::svm::OneClassSVM::get_threshold);

    py::class_<ingenuityml::svm::SVC, ingenuityml::Estimator, ingenuityml::Classifier>(svm_module, "SVC")
        .def(py::init([](const std::string& kernel, double C, int max_iter, double lr, int random_state, double gamma,
                         double degree, double coef0, double tol, bool probability, bool shrinking, double cache_size,
                         py::object class_weight, const std::string& decision_function_shape, bool break_ties) {
                 std::string mode = "none";
                 std::vector<int> labels;
                 std::vector<double> values;
                 if (class_weight.is_none()) {
                     mode = "none";
                 } else if (py::isinstance<py::str>(class_weight)) {
                     mode = class_weight.cast<std::string>();
                 } else if (py::isinstance<py::dict>(class_weight)) {
                     mode = "dict";
                     for (const auto& item : class_weight.cast<py::dict>()) {
                         labels.push_back(item.first.cast<int>());
                         values.push_back(item.second.cast<double>());
                     }
                 } else {
                     throw std::invalid_argument("class_weight must be None, 'balanced', or a dict");
                 }
                 return ingenuityml::svm::SVC(kernel, C, max_iter, lr, random_state, gamma, degree, coef0, tol,
                                              probability, shrinking, cache_size, mode, labels, values,
                                              decision_function_shape, break_ties);
             }),
             py::arg("kernel") = "rbf", py::arg("C") = 1.0, py::arg("max_iter") = 1000,
             py::arg("lr") = 0.01, py::arg("random_state") = -1,
             py::arg("gamma") = 0.0, py::arg("degree") = 3.0, py::arg("coef0") = 0.0,
             py::arg("tol") = 1e-3, py::arg("probability") = false, py::arg("shrinking") = true,
             py::arg("cache_size") = 200.0, py::arg("class_weight") = py::none(),
             py::arg("decision_function_shape") = "ovr", py::arg("break_ties") = false)
        .def("fit", &fit_with_sample_weight<ingenuityml::svm::SVC>, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::svm::SVC::predict_classes)
        .def("predict_proba", &ingenuityml::svm::SVC::predict_proba)
        .def("predict_log_proba", &ingenuityml::svm::SVC::predict_log_proba)
        .def("decision_function", &ingenuityml::svm::SVC::decision_function)
        .def("get_params", &ingenuityml::svm::SVC::get_params)
        .def("set_params", &ingenuityml::svm::SVC::set_params)
        .def("is_fitted", &ingenuityml::svm::SVC::is_fitted)
        .def("classes", &ingenuityml::svm::SVC::classes);

    // RandomForest
    py::module_ rf_module = m.def_submodule("ensemble", "Ensemble methods");
    py::class_<ingenuityml::ensemble::RandomForestClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(rf_module, "RandomForestClassifier")
        .def(py::init<int, int, int, int, const std::string&, int, int, double, int, double, bool, bool, bool, const std::string&,
                      const std::vector<int>&, const std::vector<double>&, double, double, const std::vector<int>&>(),
             py::arg("n_estimators")=100, py::arg("max_depth")=-1, py::arg("max_features")=-1, py::arg("random_state")=-1,
             py::arg("criterion")="gini", py::arg("min_samples_split")=2, py::arg("min_samples_leaf")=1,
             py::arg("min_weight_fraction_leaf")=0.0, py::arg("max_leaf_nodes")=-1, py::arg("min_impurity_decrease")=0.0,
             py::arg("bootstrap")=true, py::arg("oob_score")=false, py::arg("warm_start")=false,
             py::arg("class_weight")="none", py::arg("class_weight_labels")=std::vector<int>{},
             py::arg("class_weight_values")=std::vector<double>{}, py::arg("ccp_alpha")=0.0,
             py::arg("max_samples")=-1.0, py::arg("monotonic_cst")=std::vector<int>{})
        .def("fit", [](ingenuityml::ensemble::RandomForestClassifier& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::Estimator& {
            if (sample_weight.is_none()) return self.fit(X, y);
            return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::RandomForestClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::RandomForestClassifier::predict_proba)
        .def("predict_log_proba", &ingenuityml::ensemble::RandomForestClassifier::predict_log_proba)
        .def("decision_function", &ingenuityml::ensemble::RandomForestClassifier::decision_function)
        .def("get_params", &ingenuityml::ensemble::RandomForestClassifier::get_params)
        .def("set_params", &ingenuityml::ensemble::RandomForestClassifier::set_params)
        .def("is_fitted", &ingenuityml::ensemble::RandomForestClassifier::is_fitted)
        .def("save", &ingenuityml::ensemble::RandomForestClassifier::save)
        .def("load", &ingenuityml::ensemble::RandomForestClassifier::load);

    py::class_<ingenuityml::ensemble::RandomForestRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(rf_module, "RandomForestRegressor")
        .def(py::init<int, int, int, int, const std::string&, int, int, double, int, double, bool, bool, bool, double, double, const std::vector<int>&>(),
             py::arg("n_estimators")=100, py::arg("max_depth")=-1, py::arg("max_features")=-1, py::arg("random_state")=-1,
             py::arg("criterion")="mse", py::arg("min_samples_split")=2, py::arg("min_samples_leaf")=1,
             py::arg("min_weight_fraction_leaf")=0.0, py::arg("max_leaf_nodes")=-1, py::arg("min_impurity_decrease")=0.0,
             py::arg("bootstrap")=true, py::arg("oob_score")=false, py::arg("warm_start")=false,
             py::arg("ccp_alpha")=0.0, py::arg("max_samples")=-1.0, py::arg("monotonic_cst")=std::vector<int>{})
        .def("fit", [](ingenuityml::ensemble::RandomForestRegressor& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::Estimator& {
            if (sample_weight.is_none()) return self.fit(X, y);
            return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::RandomForestRegressor::predict)
        .def("get_params", &ingenuityml::ensemble::RandomForestRegressor::get_params)
        .def("set_params", &ingenuityml::ensemble::RandomForestRegressor::set_params)
        .def("is_fitted", &ingenuityml::ensemble::RandomForestRegressor::is_fitted)
        .def("save", &ingenuityml::ensemble::RandomForestRegressor::save)
        .def("load", &ingenuityml::ensemble::RandomForestRegressor::load);

    py::class_<ingenuityml::ensemble::ExtraTreesClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(rf_module, "ExtraTreesClassifier")
        .def(py::init<int, int, int, int, int, bool, int, const std::string&, double, int, double, const std::string&,
                      const std::vector<int>&, const std::vector<double>&, double, const std::vector<int>&, bool, bool, double>(),
             py::arg("n_estimators")=100, py::arg("max_depth")=-1, py::arg("min_samples_split")=2,
             py::arg("min_samples_leaf")=1, py::arg("max_features")=-1,
             py::arg("bootstrap")=false, py::arg("random_state")=-1, py::arg("criterion")="gini",
             py::arg("min_weight_fraction_leaf")=0.0, py::arg("max_leaf_nodes")=-1,
             py::arg("min_impurity_decrease")=0.0, py::arg("class_weight")="none",
             py::arg("class_weight_labels")=std::vector<int>{}, py::arg("class_weight_values")=std::vector<double>{},
             py::arg("ccp_alpha")=0.0, py::arg("monotonic_cst")=std::vector<int>{},
             py::arg("oob_score")=false, py::arg("warm_start")=false, py::arg("max_samples")=-1.0)
        .def("fit", [](ingenuityml::ensemble::ExtraTreesClassifier& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::Estimator& {
            if (sample_weight.is_none()) return self.fit(X, y);
            return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::ExtraTreesClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::ExtraTreesClassifier::predict_proba)
        .def("decision_function", &ingenuityml::ensemble::ExtraTreesClassifier::decision_function)
        .def("get_params", &ingenuityml::ensemble::ExtraTreesClassifier::get_params)
        .def("set_params", &ingenuityml::ensemble::ExtraTreesClassifier::set_params)
        .def("is_fitted", &ingenuityml::ensemble::ExtraTreesClassifier::is_fitted);

    py::class_<ingenuityml::ensemble::ExtraTreesRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(rf_module, "ExtraTreesRegressor")
        .def(py::init<int, int, int, int, int, bool, int, const std::string&, double, int, double, double, const std::vector<int>&, bool, bool, double>(),
             py::arg("n_estimators")=100, py::arg("max_depth")=-1, py::arg("min_samples_split")=2,
             py::arg("min_samples_leaf")=1, py::arg("max_features")=-1,
             py::arg("bootstrap")=false, py::arg("random_state")=-1, py::arg("criterion")="mse",
             py::arg("min_weight_fraction_leaf")=0.0, py::arg("max_leaf_nodes")=-1,
             py::arg("min_impurity_decrease")=0.0, py::arg("ccp_alpha")=0.0,
             py::arg("monotonic_cst")=std::vector<int>{}, py::arg("oob_score")=false,
             py::arg("warm_start")=false, py::arg("max_samples")=-1.0)
        .def("fit", [](ingenuityml::ensemble::ExtraTreesRegressor& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::Estimator& {
            if (sample_weight.is_none()) return self.fit(X, y);
            return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::ExtraTreesRegressor::predict)
        .def("get_params", &ingenuityml::ensemble::ExtraTreesRegressor::get_params)
        .def("set_params", &ingenuityml::ensemble::ExtraTreesRegressor::set_params)
        .def("is_fitted", &ingenuityml::ensemble::ExtraTreesRegressor::is_fitted);

    py::class_<ingenuityml::ensemble::RandomTreesEmbedding, ingenuityml::Estimator, ingenuityml::Transformer>(rf_module, "RandomTreesEmbedding")
        .def(py::init<int, int, int, int, int, bool, int, double, int, double, bool, bool>(),
             py::arg("n_estimators")=100, py::arg("max_depth")=5, py::arg("min_samples_split")=2,
             py::arg("min_samples_leaf")=1, py::arg("max_features")=1,
             py::arg("bootstrap")=false, py::arg("random_state")=-1,
             py::arg("min_weight_fraction_leaf")=0.0, py::arg("max_leaf_nodes")=-1,
             py::arg("min_impurity_decrease")=0.0, py::arg("warm_start")=false, py::arg("sparse_output")=true)
        .def("fit", &ingenuityml::ensemble::RandomTreesEmbedding::fit)
        .def("transform", &ingenuityml::ensemble::RandomTreesEmbedding::transform)
        .def("inverse_transform", &ingenuityml::ensemble::RandomTreesEmbedding::inverse_transform)
        .def("fit_transform", &ingenuityml::ensemble::RandomTreesEmbedding::fit_transform)
        .def("get_params", &ingenuityml::ensemble::RandomTreesEmbedding::get_params)
        .def("set_params", &ingenuityml::ensemble::RandomTreesEmbedding::set_params)
        .def("is_fitted", &ingenuityml::ensemble::RandomTreesEmbedding::is_fitted);

    py::class_<ingenuityml::ensemble::DummyClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(rf_module, "DummyClassifier")
        .def(py::init([](const std::string& strategy, int random_state, py::object constant) {
                 const bool has_constant = !constant.is_none();
                 const double value = has_constant ? constant.cast<double>() : 0.0;
                 return ingenuityml::ensemble::DummyClassifier(strategy, random_state, has_constant, value);
             }),
             py::arg("strategy") = "prior", py::arg("random_state") = -1, py::arg("constant") = py::none())
        .def("fit", [](ingenuityml::ensemble::DummyClassifier& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::ensemble::DummyClassifier& {
                 if (sample_weight.is_none()) self.fit(X, y);
                 else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict", &ingenuityml::ensemble::DummyClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::DummyClassifier::predict_proba)
        .def("predict_log_proba", &ingenuityml::ensemble::DummyClassifier::predict_log_proba)
        .def("decision_function", &ingenuityml::ensemble::DummyClassifier::decision_function)
        .def("get_params", &ingenuityml::ensemble::DummyClassifier::get_params)
        .def("set_params", &ingenuityml::ensemble::DummyClassifier::set_params)
        .def("set_params", [](ingenuityml::ensemble::DummyClassifier& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::ensemble::DummyClassifier::is_fitted)
        .def("classes", &ingenuityml::ensemble::DummyClassifier::classes);

    py::class_<ingenuityml::ensemble::DummyRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(rf_module, "DummyRegressor")
        .def(py::init<const std::string&, double, double>(),
             py::arg("strategy") = "mean", py::arg("quantile") = 0.5, py::arg("constant") = 0.0)
        .def("fit", [](ingenuityml::ensemble::DummyRegressor& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::ensemble::DummyRegressor& {
                 if (sample_weight.is_none()) self.fit(X, y);
                 else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::DummyRegressor::predict)
        .def("get_params", &ingenuityml::ensemble::DummyRegressor::get_params)
        .def("set_params", &ingenuityml::ensemble::DummyRegressor::set_params)
        .def("set_params", [](ingenuityml::ensemble::DummyRegressor& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::ensemble::DummyRegressor::is_fitted)
        .def("statistic", &ingenuityml::ensemble::DummyRegressor::statistic);

    // Gradient Boosting
    py::module_ gb_module = m.def_submodule("gradient_boosting", "Gradient Boosting algorithms");
    py::class_<ingenuityml::ensemble::GradientBoostingClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(gb_module, "GradientBoostingClassifier")
        .def(py::init<int,double,int,int,int,double,int>(),
             py::arg("n_estimators")=100, py::arg("learning_rate")=0.1, py::arg("max_depth")=3,
             py::arg("min_samples_split")=2, py::arg("min_samples_leaf")=1, 
             py::arg("min_impurity_decrease")=0.0, py::arg("random_state")=-1)
        .def("fit", &ingenuityml::ensemble::GradientBoostingClassifier::fit)
        .def("predict_classes", &ingenuityml::ensemble::GradientBoostingClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::GradientBoostingClassifier::predict_proba)
        .def("predict", &ingenuityml::ensemble::GradientBoostingClassifier::predict_classes)
        .def("get_params", &ingenuityml::ensemble::GradientBoostingClassifier::get_params)
        .def("set_params", &ingenuityml::ensemble::GradientBoostingClassifier::set_params)
        .def("is_fitted", &ingenuityml::ensemble::GradientBoostingClassifier::is_fitted)
        .def("n_estimators", &ingenuityml::ensemble::GradientBoostingClassifier::n_estimators)
        .def("learning_rate", &ingenuityml::ensemble::GradientBoostingClassifier::learning_rate)
        .def("classes", &ingenuityml::ensemble::GradientBoostingClassifier::classes)
        .def("save", &ingenuityml::ensemble::GradientBoostingClassifier::save)
        .def("load", &ingenuityml::ensemble::GradientBoostingClassifier::load);

    auto hist_early_mode = [](const py::object& early_stopping) {
        if (py::isinstance<py::bool_>(early_stopping)) {
            return early_stopping.cast<bool>() ? 1 : 0;
        }
        if (py::isinstance<py::str>(early_stopping)) {
            const std::string text = early_stopping.cast<std::string>();
            if (text == "auto") {
                return -1;
            }
            if (text == "true" || text == "True") {
                return 1;
            }
            if (text == "false" || text == "False") {
                return 0;
            }
        }
        throw std::invalid_argument("early_stopping must be 'auto', True, or False");
    };
    py::class_<ingenuityml::ensemble::HistGradientBoostingClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(gb_module, "HistGradientBoostingClassifier")
        .def(py::init([hist_early_mode](int max_iter, double learning_rate, int max_depth, int min_samples_split,
                                        int min_samples_leaf, double min_impurity_decrease, int random_state,
                                        int max_leaf_nodes, int max_bins, double l2_regularization,
                                        py::object early_stopping, double validation_fraction, int n_iter_no_change,
                                        double tol, const std::string& scoring) {
                 return ingenuityml::ensemble::HistGradientBoostingClassifier(
                     max_iter, learning_rate, max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease,
                     random_state, max_leaf_nodes, max_bins, l2_regularization, hist_early_mode(early_stopping),
                     validation_fraction, n_iter_no_change, tol, scoring);
             }),
             py::arg("max_iter")=100, py::arg("learning_rate")=0.1, py::arg("max_depth")=3,
             py::arg("min_samples_split")=2, py::arg("min_samples_leaf")=1,
             py::arg("min_impurity_decrease")=0.0, py::arg("random_state")=-1,
             py::arg("max_leaf_nodes")=31, py::arg("max_bins")=255,
             py::arg("l2_regularization")=0.0, py::arg("early_stopping")="auto",
             py::arg("validation_fraction")=0.1, py::arg("n_iter_no_change")=10, py::arg("tol")=1e-7,
             py::arg("scoring")="loss")
        .def("fit", &ingenuityml::ensemble::HistGradientBoostingClassifier::fit)
        .def("predict_classes", &ingenuityml::ensemble::HistGradientBoostingClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::HistGradientBoostingClassifier::predict_proba)
        .def("decision_function", &ingenuityml::ensemble::HistGradientBoostingClassifier::decision_function)
        .def("predict", &ingenuityml::ensemble::HistGradientBoostingClassifier::predict_classes)
        .def("get_params", &ingenuityml::ensemble::HistGradientBoostingClassifier::get_params)
        .def("set_params", &ingenuityml::ensemble::HistGradientBoostingClassifier::set_params)
        .def("is_fitted", &ingenuityml::ensemble::HistGradientBoostingClassifier::is_fitted)
        .def("max_iter", &ingenuityml::ensemble::HistGradientBoostingClassifier::max_iter)
        .def("learning_rate", &ingenuityml::ensemble::HistGradientBoostingClassifier::learning_rate)
        .def("n_iter", &ingenuityml::ensemble::HistGradientBoostingClassifier::n_iter)
        .def("classes", &ingenuityml::ensemble::HistGradientBoostingClassifier::classes)
        .def("save", &ingenuityml::ensemble::HistGradientBoostingClassifier::save)
        .def("load", &ingenuityml::ensemble::HistGradientBoostingClassifier::load);

    py::class_<ingenuityml::ensemble::HistGradientBoostingRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(gb_module, "HistGradientBoostingRegressor")
        .def(py::init([hist_early_mode](int max_iter, double learning_rate, int max_depth, int min_samples_split,
                                        int min_samples_leaf, double min_impurity_decrease, int random_state,
                                        int max_leaf_nodes, int max_bins, double l2_regularization,
                                        py::object early_stopping, double validation_fraction, int n_iter_no_change,
                                        double tol, const std::string& scoring) {
                 return ingenuityml::ensemble::HistGradientBoostingRegressor(
                     max_iter, learning_rate, max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease,
                     random_state, max_leaf_nodes, max_bins, l2_regularization, hist_early_mode(early_stopping),
                     validation_fraction, n_iter_no_change, tol, scoring);
             }),
             py::arg("max_iter")=100, py::arg("learning_rate")=0.1, py::arg("max_depth")=3,
             py::arg("min_samples_split")=2, py::arg("min_samples_leaf")=1,
             py::arg("min_impurity_decrease")=0.0, py::arg("random_state")=-1,
             py::arg("max_leaf_nodes")=31, py::arg("max_bins")=255,
             py::arg("l2_regularization")=0.0, py::arg("early_stopping")="auto",
             py::arg("validation_fraction")=0.1, py::arg("n_iter_no_change")=10, py::arg("tol")=1e-7,
             py::arg("scoring")="loss")
        .def("fit", &ingenuityml::ensemble::HistGradientBoostingRegressor::fit)
        .def("predict", &ingenuityml::ensemble::HistGradientBoostingRegressor::predict)
        .def("get_params", &ingenuityml::ensemble::HistGradientBoostingRegressor::get_params)
        .def("set_params", &ingenuityml::ensemble::HistGradientBoostingRegressor::set_params)
        .def("is_fitted", &ingenuityml::ensemble::HistGradientBoostingRegressor::is_fitted)
        .def("max_iter", &ingenuityml::ensemble::HistGradientBoostingRegressor::max_iter)
        .def("learning_rate", &ingenuityml::ensemble::HistGradientBoostingRegressor::learning_rate)
        .def("n_iter", &ingenuityml::ensemble::HistGradientBoostingRegressor::n_iter)
        .def("save", &ingenuityml::ensemble::HistGradientBoostingRegressor::save)
        .def("load", &ingenuityml::ensemble::HistGradientBoostingRegressor::load);

    py::class_<ingenuityml::ensemble::GradientBoostingRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(gb_module, "GradientBoostingRegressor")
        .def(py::init<int,double,int,int,int,double,int>(),
             py::arg("n_estimators")=100, py::arg("learning_rate")=0.1, py::arg("max_depth")=3,
             py::arg("min_samples_split")=2, py::arg("min_samples_leaf")=1, 
             py::arg("min_impurity_decrease")=0.0, py::arg("random_state")=-1)
        .def("fit", &ingenuityml::ensemble::GradientBoostingRegressor::fit)
        .def("predict", &ingenuityml::ensemble::GradientBoostingRegressor::predict)
        .def("get_params", &ingenuityml::ensemble::GradientBoostingRegressor::get_params)
        .def("set_params", &ingenuityml::ensemble::GradientBoostingRegressor::set_params)
        .def("is_fitted", &ingenuityml::ensemble::GradientBoostingRegressor::is_fitted)
        .def("n_estimators", &ingenuityml::ensemble::GradientBoostingRegressor::n_estimators)
        .def("learning_rate", &ingenuityml::ensemble::GradientBoostingRegressor::learning_rate)
        .def("save", &ingenuityml::ensemble::GradientBoostingRegressor::save)
        .def("load", &ingenuityml::ensemble::GradientBoostingRegressor::load);

    // AdaBoost
    py::module_ adaboost_module = m.def_submodule("adaboost", "AdaBoost algorithms");
    py::class_<ingenuityml::ensemble::AdaBoostClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(adaboost_module, "AdaBoostClassifier")
        .def(py::init<int, double, int>(),
             py::arg("n_estimators") = 50, py::arg("learning_rate") = 1.0, py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::ensemble::AdaBoostClassifier& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::Estimator& {
            if (sample_weight.is_none()) return self.fit(X, y);
            return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::AdaBoostClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::AdaBoostClassifier::predict_proba)
        .def("decision_function", &ingenuityml::ensemble::AdaBoostClassifier::decision_function)
        .def("get_params", &ingenuityml::ensemble::AdaBoostClassifier::get_params)
        .def("set_params", &ingenuityml::ensemble::AdaBoostClassifier::set_params)
        .def("set_params", [](ingenuityml::ensemble::AdaBoostClassifier& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::ensemble::AdaBoostClassifier::is_fitted)
        .def("classes", &ingenuityml::ensemble::AdaBoostClassifier::classes);

    py::class_<ingenuityml::ensemble::AdaBoostRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(adaboost_module, "AdaBoostRegressor")
        .def(py::init<int, double, std::string, int>(),
             py::arg("n_estimators") = 50, py::arg("learning_rate") = 1.0,
             py::arg("loss") = "linear", py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::ensemble::AdaBoostRegressor& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::Estimator& {
            if (sample_weight.is_none()) return self.fit(X, y);
            return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::AdaBoostRegressor::predict)
        .def("get_params", &ingenuityml::ensemble::AdaBoostRegressor::get_params)
        .def("set_params", &ingenuityml::ensemble::AdaBoostRegressor::set_params)
        .def("set_params", [](ingenuityml::ensemble::AdaBoostRegressor& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::ensemble::AdaBoostRegressor::is_fitted);

    // XGBoost
    py::module_ xgb_module = m.def_submodule("xgboost", "XGBoost algorithms");
    py::class_<ingenuityml::ensemble::XGBClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(xgb_module, "XGBClassifier")
        .def(py::init<int, double, int, double, double, double, int, double, double, int>(),
             py::arg("n_estimators") = 100, py::arg("learning_rate") = 0.1,
             py::arg("max_depth") = 6, py::arg("gamma") = 0.0, py::arg("reg_alpha") = 0.0,
             py::arg("reg_lambda") = 1.0, py::arg("min_child_weight") = 1,
             py::arg("subsample") = 1.0, py::arg("colsample_bytree") = 1.0,
             py::arg("random_state") = -1)
        .def("fit", &ingenuityml::ensemble::XGBClassifier::fit)
        .def("predict", &ingenuityml::ensemble::XGBClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::XGBClassifier::predict_proba)
        .def("decision_function", &ingenuityml::ensemble::XGBClassifier::decision_function)
        .def("get_params", &ingenuityml::ensemble::XGBClassifier::get_params)
        .def("set_params", &ingenuityml::ensemble::XGBClassifier::set_params)
        .def("set_params", [](ingenuityml::ensemble::XGBClassifier& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::ensemble::XGBClassifier::is_fitted)
        .def("classes", &ingenuityml::ensemble::XGBClassifier::classes);

    py::class_<ingenuityml::ensemble::XGBRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(xgb_module, "XGBRegressor")
        .def(py::init<int, double, int, double, double, double, int, double, double, int>(),
             py::arg("n_estimators") = 100, py::arg("learning_rate") = 0.1,
             py::arg("max_depth") = 6, py::arg("gamma") = 0.0, py::arg("reg_alpha") = 0.0,
             py::arg("reg_lambda") = 1.0, py::arg("min_child_weight") = 1,
             py::arg("subsample") = 1.0, py::arg("colsample_bytree") = 1.0,
             py::arg("random_state") = -1)
        .def("fit", &ingenuityml::ensemble::XGBRegressor::fit)
        .def("predict", &ingenuityml::ensemble::XGBRegressor::predict)
        .def("get_params", &ingenuityml::ensemble::XGBRegressor::get_params)
        .def("set_params", &ingenuityml::ensemble::XGBRegressor::set_params)
        .def("set_params", [](ingenuityml::ensemble::XGBRegressor& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::ensemble::XGBRegressor::is_fitted);

    // CatBoost
    py::module_ catboost_module = m.def_submodule("catboost", "CatBoost algorithms");
    py::class_<ingenuityml::ensemble::CatBoostClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(catboost_module, "CatBoostClassifier")
        .def(py::init<int, double, int, double, double, double, int>(),
             py::arg("n_estimators") = 100, py::arg("learning_rate") = 0.03,
             py::arg("max_depth") = 6, py::arg("l2_leaf_reg") = 3.0,
             py::arg("border_count") = 32.0, py::arg("bagging_temperature") = 1.0,
             py::arg("random_state") = -1)
        .def("fit", &ingenuityml::ensemble::CatBoostClassifier::fit)
        .def("predict", &ingenuityml::ensemble::CatBoostClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::CatBoostClassifier::predict_proba)
        .def("decision_function", &ingenuityml::ensemble::CatBoostClassifier::decision_function)
        .def("get_params", &ingenuityml::ensemble::CatBoostClassifier::get_params)
        .def("set_params", &ingenuityml::ensemble::CatBoostClassifier::set_params)
        .def("set_params", [](ingenuityml::ensemble::CatBoostClassifier& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::ensemble::CatBoostClassifier::is_fitted)
        .def("classes", &ingenuityml::ensemble::CatBoostClassifier::classes);

    py::class_<ingenuityml::ensemble::CatBoostRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(catboost_module, "CatBoostRegressor")
        .def(py::init<int, double, int, double, double, double, int>(),
             py::arg("n_estimators") = 100, py::arg("learning_rate") = 0.03,
             py::arg("max_depth") = 6, py::arg("l2_leaf_reg") = 3.0,
             py::arg("border_count") = 32.0, py::arg("bagging_temperature") = 1.0,
             py::arg("random_state") = -1)
        .def("fit", &ingenuityml::ensemble::CatBoostRegressor::fit)
        .def("predict", &ingenuityml::ensemble::CatBoostRegressor::predict)
        .def("get_params", &ingenuityml::ensemble::CatBoostRegressor::get_params)
        .def("set_params", &ingenuityml::ensemble::CatBoostRegressor::set_params)
        .def("set_params", [](ingenuityml::ensemble::CatBoostRegressor& self, py::kwargs kwargs) -> void {
            self.set_params(params_from_kwargs(kwargs));
        })
        .def("is_fitted", &ingenuityml::ensemble::CatBoostRegressor::is_fitted);

    py::class_<ingenuityml::model_selection::GridSearchCV>(model_selection_module, "GridSearchCV")
        .def(py::init<ingenuityml::Estimator&, const std::vector<ingenuityml::Params>&, const ingenuityml::model_selection::BaseCrossValidator&, std::string, int, bool>(),
             py::arg("estimator"), py::arg("param_grid"), py::arg("cv"), py::arg("scoring") = "accuracy",
             py::arg("n_jobs") = 1, py::arg("verbose") = false)
        .def("fit", &ingenuityml::model_selection::GridSearchCV::fit)
        .def("predict", &ingenuityml::model_selection::GridSearchCV::predict)
        .def("best_params", &ingenuityml::model_selection::GridSearchCV::best_params)
        .def("best_score", &ingenuityml::model_selection::GridSearchCV::best_score)
        .def("get_params", &ingenuityml::model_selection::GridSearchCV::get_params)
        .def("set_params", &ingenuityml::model_selection::GridSearchCV::set_params)
        .def("get_n_splits", &ingenuityml::model_selection::GridSearchCV::get_n_splits);
    
    py::class_<ingenuityml::model_selection::RandomizedSearchCV>(model_selection_module, "RandomizedSearchCV")
        .def(py::init<ingenuityml::Estimator&, const std::vector<ingenuityml::Params>&, const ingenuityml::model_selection::BaseCrossValidator&, std::string, int, int, bool>(),
             py::arg("estimator"), py::arg("param_distributions"), py::arg("cv"), py::arg("scoring") = "accuracy",
             py::arg("n_iter") = 10, py::arg("n_jobs") = 1, py::arg("verbose") = false)
        .def("fit", &ingenuityml::model_selection::RandomizedSearchCV::fit)
        .def("predict", &ingenuityml::model_selection::RandomizedSearchCV::predict)
        .def("best_params", &ingenuityml::model_selection::RandomizedSearchCV::best_params)
        .def("best_score", &ingenuityml::model_selection::RandomizedSearchCV::best_score)
        .def("get_params", &ingenuityml::model_selection::RandomizedSearchCV::get_params)
        .def("set_params", &ingenuityml::model_selection::RandomizedSearchCV::set_params)
        .def("get_n_splits", &ingenuityml::model_selection::RandomizedSearchCV::get_n_splits);

    py::class_<ingenuityml::model_selection::HalvingGridSearchCV>(model_selection_module, "HalvingGridSearchCV")
        .def(py::init<ingenuityml::Estimator&, const std::vector<ingenuityml::Params>&, ingenuityml::model_selection::BaseCrossValidator&, std::string, int, int, bool, int, bool>(),
             py::arg("estimator"), py::arg("param_grid"), py::arg("cv"), py::arg("scoring") = "accuracy",
             py::arg("factor") = 3, py::arg("min_resources") = 1, py::arg("aggressive_elimination") = false,
             py::arg("n_jobs") = 1, py::arg("verbose") = false)
        .def("fit", &ingenuityml::model_selection::HalvingGridSearchCV::fit)
        .def("predict", &ingenuityml::model_selection::HalvingGridSearchCV::predict)
        .def("best_params", &ingenuityml::model_selection::HalvingGridSearchCV::best_params)
        .def("best_score", &ingenuityml::model_selection::HalvingGridSearchCV::best_score)
        .def("get_params", &ingenuityml::model_selection::HalvingGridSearchCV::get_params)
        .def("set_params", &ingenuityml::model_selection::HalvingGridSearchCV::set_params)
        .def("is_fitted", &ingenuityml::model_selection::HalvingGridSearchCV::is_fitted)
        .def("get_n_splits", &ingenuityml::model_selection::HalvingGridSearchCV::get_n_splits);

    py::class_<ingenuityml::model_selection::HalvingRandomSearchCV>(model_selection_module, "HalvingRandomSearchCV")
        .def(py::init([&](ingenuityml::Estimator& estimator, const py::dict& param_distributions,
                          ingenuityml::model_selection::BaseCrossValidator& cv, const std::string& scoring,
                          int n_candidates, int factor, int min_resources, bool aggressive_elimination,
                          int random_state, int n_jobs, bool verbose) {
            return new ingenuityml::model_selection::HalvingRandomSearchCV(
                estimator, param_map_from_py(param_distributions), cv, scoring, n_candidates, factor,
                min_resources, aggressive_elimination, random_state, n_jobs, verbose);
        }),
             py::arg("estimator"), py::arg("param_distributions"), py::arg("cv"), py::arg("scoring") = "accuracy",
             py::arg("n_candidates") = 10, py::arg("factor") = 3, py::arg("min_resources") = 1,
             py::arg("aggressive_elimination") = false, py::arg("random_state") = -1,
             py::arg("n_jobs") = 1, py::arg("verbose") = false)
        .def("fit", &ingenuityml::model_selection::HalvingRandomSearchCV::fit)
        .def("predict", &ingenuityml::model_selection::HalvingRandomSearchCV::predict)
        .def("best_params", &ingenuityml::model_selection::HalvingRandomSearchCV::best_params)
        .def("best_score", &ingenuityml::model_selection::HalvingRandomSearchCV::best_score)
        .def("get_params", &ingenuityml::model_selection::HalvingRandomSearchCV::get_params)
        .def("set_params", &ingenuityml::model_selection::HalvingRandomSearchCV::set_params)
        .def("is_fitted", &ingenuityml::model_selection::HalvingRandomSearchCV::is_fitted)
        .def("get_n_splits", &ingenuityml::model_selection::HalvingRandomSearchCV::get_n_splits);

    py::class_<ingenuityml::model_selection::TimeSeriesSplit, ingenuityml::model_selection::BaseCrossValidator>(model_selection_module, "TimeSeriesSplit")
        .def(py::init<int, int, int, int>(), py::arg("n_splits") = 5, py::arg("max_train_size") = -1, py::arg("test_size") = -1, py::arg("gap") = 0)
        .def("split", [](const ingenuityml::model_selection::TimeSeriesSplit& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y) {
            auto splits = self.split(X, y);
            py::list result;
            for (const auto& split : splits) {
                py::tuple split_tuple = py::make_tuple(
                    py::array_t<int>(split.first.size(), split.first.data()),
                    py::array_t<int>(split.second.size(), split.second.data())
                );
                result.append(split_tuple);
            }
            return result;
        }, py::arg("X"), py::arg("y") = ingenuityml::VectorXd())
        .def("get_n_splits", &ingenuityml::model_selection::TimeSeriesSplit::get_n_splits)
        .def("get_params", &ingenuityml::model_selection::TimeSeriesSplit::get_params)
        .def("set_params", &ingenuityml::model_selection::TimeSeriesSplit::set_params);
    
    // Pipeline module
    py::module_ pipeline_module = m.def_submodule("pipeline", "Pipeline and FeatureUnion utilities");
    
    // Helper lambda to create Pipeline from Python list of (name, estimator) tuples
    auto pipeline_init = [](py::list steps_py) {
        std::vector<std::pair<std::string, std::shared_ptr<ingenuityml::Estimator>>> steps;
        for (auto item : steps_py) {
            py::tuple step_tuple = py::cast<py::tuple>(item);
            if (step_tuple.size() != 2) {
                throw std::runtime_error("Each step must be a (name, estimator) tuple");
            }
            std::string name = py::cast<std::string>(step_tuple[0]);
            py::object estimator_obj = step_tuple[1];
            // Extract raw pointer and wrap in shared_ptr with no-op deleter (Python manages lifetime)
            ingenuityml::Estimator* estimator_ptr = estimator_obj.cast<ingenuityml::Estimator*>();
            std::shared_ptr<ingenuityml::Estimator> estimator(estimator_ptr, [](ingenuityml::Estimator*) {});
            steps.push_back({name, estimator});
        }
        return new ingenuityml::pipeline::Pipeline(steps);
    };
    
    py::class_<ingenuityml::pipeline::Pipeline>(pipeline_module, "Pipeline")
        .def(py::init(pipeline_init), py::arg("steps"))
        .def("fit", static_cast<ingenuityml::Estimator& (ingenuityml::pipeline::Pipeline::*)(const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&)>(&ingenuityml::pipeline::Pipeline::fit), py::arg("X"), py::arg("y"))
        .def("transform", &ingenuityml::pipeline::Pipeline::transform, py::arg("X"))
        .def("predict", &ingenuityml::pipeline::Pipeline::predict, py::arg("X"))
        .def("predict_classes", &ingenuityml::pipeline::Pipeline::predict_classes, py::arg("X"))
        .def("predict_proba", &ingenuityml::pipeline::Pipeline::predict_proba, py::arg("X"))
        .def("fit_transform", &ingenuityml::pipeline::Pipeline::fit_transform, py::arg("X"), py::arg("y"))
        .def("get_params", &ingenuityml::pipeline::Pipeline::get_params)
        .def("set_params", &ingenuityml::pipeline::Pipeline::set_params)
        .def("is_fitted", &ingenuityml::pipeline::Pipeline::is_fitted)
        .def("get_step", &ingenuityml::pipeline::Pipeline::get_step, py::arg("name"))
        .def("get_step_names", &ingenuityml::pipeline::Pipeline::get_step_names);

    py::module_ frozen_module = m.def_submodule("frozen", "Frozen estimators");
    py::class_<ingenuityml::meta::FrozenEstimator, ingenuityml::Estimator>(frozen_module, "FrozenEstimator")
        .def(py::init([](py::object estimator) {
            ingenuityml::Estimator* pointer = estimator.cast<ingenuityml::Estimator*>();
            py::object keeper = estimator;
            return ingenuityml::meta::FrozenEstimator(
                std::shared_ptr<ingenuityml::Estimator>(pointer, [keeper](ingenuityml::Estimator*) {}));
        }), py::arg("estimator"))
        .def("fit", [](ingenuityml::meta::FrozenEstimator& self, py::args args, py::kwargs) -> ingenuityml::Estimator& {
                 ingenuityml::MatrixXd X;
                 ingenuityml::VectorXd y;
                 if (args.size() >= 1 && !args[0].is_none()) {
                     X = args[0].cast<ingenuityml::MatrixXd>();
                 }
                 if (args.size() >= 2 && !args[1].is_none()) {
                     y = args[1].cast<ingenuityml::VectorXd>();
                 }
                 return self.fit(X, y);
             }, py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::FrozenEstimator::predict)
        .def("transform", &ingenuityml::meta::FrozenEstimator::transform)
        .def("is_fitted", &ingenuityml::meta::FrozenEstimator::is_fitted);

    py::class_<ingenuityml::meta::FixedThresholdClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(model_selection_module, "FixedThresholdClassifier")
        .def(py::init([](py::object estimator, double threshold, int pos_label, const std::string& response_method) {
            ingenuityml::Classifier* classifier = estimator.cast<ingenuityml::Classifier*>();
            ingenuityml::Estimator* pointer = dynamic_cast<ingenuityml::Estimator*>(classifier);
            if (pointer == nullptr) {
                throw std::invalid_argument("FixedThresholdClassifier requires a classifier");
            }
            py::object keeper = estimator;
            return ingenuityml::meta::FixedThresholdClassifier(
                std::shared_ptr<ingenuityml::Estimator>(pointer, [keeper](ingenuityml::Estimator*) {}),
                threshold, pos_label, response_method);
        }), py::arg("estimator"), py::arg("threshold") = 0.5, py::arg("pos_label") = -1,
           py::arg("response_method") = "auto")
        .def("fit", [](ingenuityml::meta::FixedThresholdClassifier& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::kwargs fit_params) -> ingenuityml::meta::FixedThresholdClassifier& {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to FixedThresholdClassifier.fit is only supported if enable_metadata_routing=True");
                 }
                 self.fit(X, y);
                 return self;
             }, py::arg("X"), py::arg("y"), py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::FixedThresholdClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::meta::FixedThresholdClassifier::predict_proba)
        .def("predict_log_proba", &ingenuityml::meta::FixedThresholdClassifier::predict_log_proba)
        .def("decision_function", &ingenuityml::meta::FixedThresholdClassifier::decision_function)
        .def("set_params", &ingenuityml::meta::FixedThresholdClassifier::set_params)
        .def("is_fitted", &ingenuityml::meta::FixedThresholdClassifier::is_fitted);

    py::class_<ingenuityml::meta::TunedThresholdClassifierCV, ingenuityml::Estimator, ingenuityml::Classifier>(model_selection_module, "TunedThresholdClassifierCV")
        .def(py::init([](py::object estimator, std::string scoring, int thresholds, int cv) {
            ingenuityml::Classifier* classifier = estimator.cast<ingenuityml::Classifier*>();
            ingenuityml::Estimator* pointer = dynamic_cast<ingenuityml::Estimator*>(classifier);
            if (pointer == nullptr) {
                throw std::invalid_argument("TunedThresholdClassifierCV requires a classifier");
            }
            py::object keeper = estimator;
            return ingenuityml::meta::TunedThresholdClassifierCV(
                std::shared_ptr<ingenuityml::Estimator>(pointer, [keeper](ingenuityml::Estimator*) {}),
                scoring, thresholds, cv);
        }), py::arg("estimator"), py::arg("scoring") = "balanced_accuracy", py::arg("thresholds") = 100, py::arg("cv") = 5)
        .def("fit", &ingenuityml::meta::TunedThresholdClassifierCV::fit)
        .def("predict", &ingenuityml::meta::TunedThresholdClassifierCV::predict_classes)
        .def("predict_proba", &ingenuityml::meta::TunedThresholdClassifierCV::predict_proba)
        .def("decision_function", &ingenuityml::meta::TunedThresholdClassifierCV::decision_function)
        .def("best_threshold", &ingenuityml::meta::TunedThresholdClassifierCV::best_threshold)
        .def("best_score", &ingenuityml::meta::TunedThresholdClassifierCV::best_score)
        .def("is_fitted", &ingenuityml::meta::TunedThresholdClassifierCV::is_fitted);
    
    // Helper lambda to create FeatureUnion from Python list of (name, transformer) tuples
    auto featureunion_init = [](py::list transformers_py, py::object transformer_weights, bool verbose_feature_names_out) {
        std::vector<std::pair<std::string, std::shared_ptr<ingenuityml::Transformer>>> transformers;
        for (auto item : transformers_py) {
            py::tuple transformer_tuple = py::cast<py::tuple>(item);
            if (transformer_tuple.size() != 2) {
                throw std::runtime_error("Each transformer must be a (name, transformer) tuple");
            }
            std::string name = py::cast<std::string>(transformer_tuple[0]);
            py::object transformer_obj = transformer_tuple[1];
            ingenuityml::Transformer* transformer_ptr = transformer_obj.cast<ingenuityml::Transformer*>();
            py::object keeper = transformer_obj;
            std::shared_ptr<ingenuityml::Transformer> transformer(transformer_ptr, [keeper](ingenuityml::Transformer*) {});
            transformers.push_back({name, transformer});
        }
        std::unordered_map<std::string, double> weights;
        if (!transformer_weights.is_none()) {
            py::dict weight_dict = transformer_weights.cast<py::dict>();
            for (auto item : weight_dict) {
                weights[item.first.cast<std::string>()] = item.second.cast<double>();
            }
        }
        return new ingenuityml::pipeline::FeatureUnion(transformers, weights, false, verbose_feature_names_out);
    };
    
    py::class_<ingenuityml::pipeline::FeatureUnion>(pipeline_module, "FeatureUnion")
        .def(py::init(featureunion_init), py::arg("transformer_list"), py::arg("transformer_weights") = py::none(),
             py::arg("verbose_feature_names_out") = true)
        .def("fit", [](ingenuityml::pipeline::FeatureUnion& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::kwargs fit_params) -> ingenuityml::pipeline::FeatureUnion& {
                 if (fit_params.size() == 0) {
                     self.fit(X, y);
                     return self;
                 }
                 if (fit_params.size() == 1 && fit_params.contains("sample_weight")) {
                     self.fit(X, y, fit_params["sample_weight"].cast<ingenuityml::VectorXd>());
                     return self;
                 }
                 throw std::invalid_argument("FeatureUnion fit_params could not be routed");
             }, py::arg("X"), py::arg("y"), py::return_value_policy::reference)
        .def("transform", &ingenuityml::pipeline::FeatureUnion::transform, py::arg("X"))
        .def("fit_transform", [](ingenuityml::pipeline::FeatureUnion& self, const ingenuityml::MatrixXd& X,
                                 const ingenuityml::VectorXd& y, py::kwargs fit_params) {
                 if (fit_params.size() == 0) {
                     self.fit(X, y);
                 } else if (fit_params.size() == 1 && fit_params.contains("sample_weight")) {
                     self.fit(X, y, fit_params["sample_weight"].cast<ingenuityml::VectorXd>());
                 } else {
                     throw std::invalid_argument("FeatureUnion fit_params could not be routed");
                 }
                 return self.transform(X);
             }, py::arg("X"), py::arg("y"))
        .def("get_params", &ingenuityml::pipeline::FeatureUnion::get_params)
        .def("set_params", &ingenuityml::pipeline::FeatureUnion::set_params)
        .def("is_fitted", &ingenuityml::pipeline::FeatureUnion::is_fitted)
        .def("get_transformer", &ingenuityml::pipeline::FeatureUnion::get_transformer, py::arg("name"))
        .def("get_transformer_names", &ingenuityml::pipeline::FeatureUnion::get_transformer_names)
        .def("get_feature_names_out", &ingenuityml::pipeline::FeatureUnion::get_feature_names_out,
             py::arg("input_features") = std::vector<std::string>{});
    
    // Compose module
    py::module_ compose_module = m.def_submodule("compose", "Composition utilities");
    
    // Helper lambda to create ColumnTransformer from Python list
    auto columntransformer_init = [](py::list transformers_py, const std::string& remainder, double sparse_threshold,
                                     py::object transformer_weights, bool verbose_feature_names_out) {
        std::vector<std::tuple<std::string, std::shared_ptr<ingenuityml::Transformer>, std::vector<int>>> transformers;
        for (auto item : transformers_py) {
            py::tuple transformer_tuple = py::cast<py::tuple>(item);
            if (transformer_tuple.size() != 3) {
                throw std::runtime_error("Each transformer must be a (name, transformer, column_indices) tuple");
            }
            std::string name = py::cast<std::string>(transformer_tuple[0]);
            py::object transformer_obj = transformer_tuple[1];
            ingenuityml::Transformer* transformer_ptr = transformer_obj.cast<ingenuityml::Transformer*>();
            py::object keeper = transformer_obj;
            std::shared_ptr<ingenuityml::Transformer> transformer(transformer_ptr, [keeper](ingenuityml::Transformer*) {});
            py::list columns_py = py::cast<py::list>(transformer_tuple[2]);
            std::vector<int> column_indices;
            for (auto col : columns_py) {
                column_indices.push_back(py::cast<int>(col));
            }
            transformers.push_back(std::make_tuple(name, transformer, column_indices));
        }
        std::unordered_map<std::string, double> weights;
        if (!transformer_weights.is_none()) {
            py::dict weight_dict = transformer_weights.cast<py::dict>();
            for (auto item : weight_dict) {
                weights[item.first.cast<std::string>()] = item.second.cast<double>();
            }
        }
        return new ingenuityml::compose::ColumnTransformer(transformers, remainder, sparse_threshold, weights, verbose_feature_names_out);
    };
    
    py::class_<ingenuityml::compose::ColumnTransformer>(compose_module, "ColumnTransformer")
        .def(py::init(columntransformer_init),
             py::arg("transformers"), py::arg("remainder") = "drop", py::arg("sparse_threshold") = 0.3,
             py::arg("transformer_weights") = py::none(), py::arg("verbose_feature_names_out") = true)
        .def("fit", [](ingenuityml::compose::ColumnTransformer& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::kwargs fit_params) -> ingenuityml::compose::ColumnTransformer& {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to ColumnTransformer.fit is only supported if enable_metadata_routing=True");
                 }
                 self.fit(X, y);
                 return self;
             }, py::arg("X"), py::arg("y"), py::return_value_policy::reference)
        .def("transform", &ingenuityml::compose::ColumnTransformer::transform, py::arg("X"))
        .def("fit_transform", [](ingenuityml::compose::ColumnTransformer& self, const ingenuityml::MatrixXd& X,
                                 const ingenuityml::VectorXd& y, py::kwargs fit_params) {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to ColumnTransformer.fit_transform is only supported if enable_metadata_routing=True");
                 }
                 self.fit(X, y);
                 return self.transform(X);
             }, py::arg("X"), py::arg("y"))
        .def("get_params", &ingenuityml::compose::ColumnTransformer::get_params)
        .def("set_params", &ingenuityml::compose::ColumnTransformer::set_params)
        .def("is_fitted", &ingenuityml::compose::ColumnTransformer::is_fitted)
        .def("get_transformer", &ingenuityml::compose::ColumnTransformer::get_transformer, py::arg("name"))
        .def("get_transformer_names", &ingenuityml::compose::ColumnTransformer::get_transformer_names)
        .def("get_feature_names_out", &ingenuityml::compose::ColumnTransformer::get_feature_names_out,
             py::arg("input_features") = std::vector<std::string>{});
    
    // Helper lambda to create TransformedTargetRegressor
    auto transformedtargetregressor_init = [](py::object regressor_py, py::object transformer_py, py::object func,
                                              py::object inverse_func, bool check_inverse) {
        ingenuityml::Regressor* regressor_ptr = regressor_py.cast<ingenuityml::Regressor*>();
        py::object regressor_keeper = regressor_py;
        std::shared_ptr<ingenuityml::Regressor> regressor(regressor_ptr, [regressor_keeper](ingenuityml::Regressor*) {});
        std::shared_ptr<ingenuityml::Transformer> transformer = nullptr;
        if (!transformer_py.is_none()) {
            ingenuityml::Transformer* transformer_ptr = transformer_py.cast<ingenuityml::Transformer*>();
            py::object transformer_keeper = transformer_py;
            transformer = std::shared_ptr<ingenuityml::Transformer>(transformer_ptr, [transformer_keeper](ingenuityml::Transformer*) {});
        }
        std::function<ingenuityml::VectorXd(const ingenuityml::VectorXd&)> func_fn;
        std::function<ingenuityml::VectorXd(const ingenuityml::VectorXd&)> inverse_fn;
        auto apply_vector = [](const py::object& function, const ingenuityml::VectorXd& values) {
            py::gil_scoped_acquire gil;
            py::object result = function(py::cast(values));
            py::array_t<double> array = result.cast<py::array_t<double>>();
            auto view = array.unchecked<1>();
            ingenuityml::VectorXd output(view.shape(0));
            for (py::ssize_t index = 0; index < view.shape(0); ++index) {
                output(static_cast<Eigen::Index>(index)) = view(index);
            }
            return output;
        };
        if (!func.is_none()) {
            func_fn = [func, apply_vector](const ingenuityml::VectorXd& values) { return apply_vector(func, values); };
        }
        if (!inverse_func.is_none()) {
            inverse_fn = [inverse_func, apply_vector](const ingenuityml::VectorXd& values) {
                return apply_vector(inverse_func, values);
            };
        }
        return new ingenuityml::compose::TransformedTargetRegressor(regressor, transformer, func_fn, inverse_fn, check_inverse);
    };
    
    py::class_<ingenuityml::compose::TransformedTargetRegressor>(compose_module, "TransformedTargetRegressor")
        .def(py::init(transformedtargetregressor_init),
             py::arg("regressor"), py::arg("transformer") = py::none(), py::arg("func") = py::none(),
             py::arg("inverse_func") = py::none(), py::arg("check_inverse") = true)
        .def("fit", [](ingenuityml::compose::TransformedTargetRegressor& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::compose::TransformedTargetRegressor& {
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::compose::TransformedTargetRegressor::predict, py::arg("X"))
        .def("get_params", &ingenuityml::compose::TransformedTargetRegressor::get_params)
        .def("set_params", &ingenuityml::compose::TransformedTargetRegressor::set_params)
        .def("is_fitted", &ingenuityml::compose::TransformedTargetRegressor::is_fitted)
        .def("regressor", &ingenuityml::compose::TransformedTargetRegressor::regressor)
        .def("transformer", &ingenuityml::compose::TransformedTargetRegressor::transformer);
    
    // Feature selection module
    py::module_ feature_selection_module = m.def_submodule("feature_selection", "Feature selection utilities");
    
    py::class_<ingenuityml::feature_selection::VarianceThreshold, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "VarianceThreshold")
        .def(py::init<double>(), py::arg("threshold") = 0.0)
        .def("fit", &ingenuityml::feature_selection::VarianceThreshold::fit)
        .def("transform", &ingenuityml::feature_selection::VarianceThreshold::transform)
        .def("fit_transform", &ingenuityml::feature_selection::VarianceThreshold::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::VarianceThreshold::get_params)
        .def("set_params", &ingenuityml::feature_selection::VarianceThreshold::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::VarianceThreshold::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::VarianceThreshold::get_support);
    
    auto score_func_from_py = [](py::object score_func_py) {
        return [score_func_py](const ingenuityml::VectorXd& X_feature, const ingenuityml::VectorXd& y) {
            py::array_t<double> X_arr = py::cast(X_feature);
            py::array_t<double> y_arr = py::cast(y);
            py::object result = score_func_py(X_arr, y_arr);
            return py::cast<double>(result);
        };
    };

    // Helper lambda to create SelectKBest with scoring function
    auto selectkbest_init = [&](py::object score_func_py, int k = 10) {
        return new ingenuityml::feature_selection::SelectKBest(score_func_from_py(score_func_py), k);
    };
    
    py::class_<ingenuityml::feature_selection::SelectKBest, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "SelectKBest")
        .def(py::init(selectkbest_init), py::arg("score_func"), py::arg("k") = 10)
        .def("fit", &ingenuityml::feature_selection::SelectKBest::fit)
        .def("transform", &ingenuityml::feature_selection::SelectKBest::transform)
        .def("fit_transform", &ingenuityml::feature_selection::SelectKBest::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::SelectKBest::get_params)
        .def("set_params", &ingenuityml::feature_selection::SelectKBest::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::SelectKBest::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::SelectKBest::get_support)
        .def("scores", &ingenuityml::feature_selection::SelectKBest::scores);
    
    // Helper lambda to create SelectPercentile with scoring function
    auto selectpercentile_init = [&](py::object score_func_py, int percentile = 10) {
        return new ingenuityml::feature_selection::SelectPercentile(score_func_from_py(score_func_py), percentile);
    };
    
    py::class_<ingenuityml::feature_selection::SelectPercentile, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "SelectPercentile")
        .def(py::init(selectpercentile_init), py::arg("score_func"), py::arg("percentile") = 10)
        .def("fit", &ingenuityml::feature_selection::SelectPercentile::fit)
        .def("transform", &ingenuityml::feature_selection::SelectPercentile::transform)
        .def("fit_transform", &ingenuityml::feature_selection::SelectPercentile::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::SelectPercentile::get_params)
        .def("set_params", &ingenuityml::feature_selection::SelectPercentile::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::SelectPercentile::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::SelectPercentile::get_support)
        .def("scores", &ingenuityml::feature_selection::SelectPercentile::scores);

    auto selectfpr_init = [&](py::object score_func_py, double alpha = 0.05) {
        return new ingenuityml::feature_selection::SelectFpr(score_func_from_py(score_func_py), alpha);
    };
    auto selectfdr_init = [&](py::object score_func_py, double alpha = 0.05) {
        return new ingenuityml::feature_selection::SelectFdr(score_func_from_py(score_func_py), alpha);
    };
    auto selectfwe_init = [&](py::object score_func_py, double alpha = 0.05) {
        return new ingenuityml::feature_selection::SelectFwe(score_func_from_py(score_func_py), alpha);
    };
    auto generic_univariate_init = [&](py::object score_func_py, const std::string& mode, double param) {
        return new ingenuityml::feature_selection::GenericUnivariateSelect(score_func_from_py(score_func_py), mode, param);
    };

    py::class_<ingenuityml::feature_selection::SelectFpr, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "SelectFpr")
        .def(py::init(selectfpr_init), py::arg("score_func"), py::arg("alpha") = 0.05)
        .def("fit", &ingenuityml::feature_selection::SelectFpr::fit)
        .def("transform", &ingenuityml::feature_selection::SelectFpr::transform)
        .def("fit_transform", &ingenuityml::feature_selection::SelectFpr::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::SelectFpr::get_params)
        .def("set_params", &ingenuityml::feature_selection::SelectFpr::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::SelectFpr::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::SelectFpr::get_support)
        .def("scores", &ingenuityml::feature_selection::SelectFpr::scores);

    py::class_<ingenuityml::feature_selection::SelectFdr, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "SelectFdr")
        .def(py::init(selectfdr_init), py::arg("score_func"), py::arg("alpha") = 0.05)
        .def("fit", &ingenuityml::feature_selection::SelectFdr::fit)
        .def("transform", &ingenuityml::feature_selection::SelectFdr::transform)
        .def("fit_transform", &ingenuityml::feature_selection::SelectFdr::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::SelectFdr::get_params)
        .def("set_params", &ingenuityml::feature_selection::SelectFdr::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::SelectFdr::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::SelectFdr::get_support)
        .def("scores", &ingenuityml::feature_selection::SelectFdr::scores);

    py::class_<ingenuityml::feature_selection::SelectFwe, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "SelectFwe")
        .def(py::init(selectfwe_init), py::arg("score_func"), py::arg("alpha") = 0.05)
        .def("fit", &ingenuityml::feature_selection::SelectFwe::fit)
        .def("transform", &ingenuityml::feature_selection::SelectFwe::transform)
        .def("fit_transform", &ingenuityml::feature_selection::SelectFwe::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::SelectFwe::get_params)
        .def("set_params", &ingenuityml::feature_selection::SelectFwe::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::SelectFwe::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::SelectFwe::get_support)
        .def("scores", &ingenuityml::feature_selection::SelectFwe::scores);

    py::class_<ingenuityml::feature_selection::GenericUnivariateSelect, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "GenericUnivariateSelect")
        .def(py::init(generic_univariate_init), py::arg("score_func"), py::arg("mode") = "percentile", py::arg("param") = 10.0)
        .def("fit", &ingenuityml::feature_selection::GenericUnivariateSelect::fit)
        .def("transform", &ingenuityml::feature_selection::GenericUnivariateSelect::transform)
        .def("fit_transform", &ingenuityml::feature_selection::GenericUnivariateSelect::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::GenericUnivariateSelect::get_params)
        .def("set_params", &ingenuityml::feature_selection::GenericUnivariateSelect::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::GenericUnivariateSelect::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::GenericUnivariateSelect::get_support)
        .def("scores", &ingenuityml::feature_selection::GenericUnivariateSelect::scores);

    py::class_<ingenuityml::feature_selection::SelectFromModel, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "SelectFromModel")
        .def(py::init<ingenuityml::Estimator&, double, int>(), py::arg("estimator"), py::arg("threshold") = 0.0, py::arg("max_features") = -1)
        .def("fit", &ingenuityml::feature_selection::SelectFromModel::fit)
        .def("transform", &ingenuityml::feature_selection::SelectFromModel::transform)
        .def("fit_transform", &ingenuityml::feature_selection::SelectFromModel::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::SelectFromModel::get_params)
        .def("set_params", &ingenuityml::feature_selection::SelectFromModel::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::SelectFromModel::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::SelectFromModel::get_support)
        .def("importances", &ingenuityml::feature_selection::SelectFromModel::importances);

    py::class_<ingenuityml::feature_selection::RFE, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "RFE")
        .def(py::init<ingenuityml::Estimator&, int, int>(), py::arg("estimator"), py::arg("n_features_to_select") = -1, py::arg("step") = 1)
        .def("fit", &ingenuityml::feature_selection::RFE::fit)
        .def("transform", &ingenuityml::feature_selection::RFE::transform)
        .def("fit_transform", &ingenuityml::feature_selection::RFE::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::RFE::get_params)
        .def("set_params", &ingenuityml::feature_selection::RFE::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::RFE::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::RFE::get_support);

    py::class_<ingenuityml::feature_selection::RFECV, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "RFECV")
        .def(py::init<ingenuityml::Estimator&, ingenuityml::model_selection::BaseCrossValidator&, int, std::string, int>(),
             py::arg("estimator"), py::arg("cv"), py::arg("step") = 1, py::arg("scoring") = "accuracy",
             py::arg("min_features_to_select") = 1)
        .def("fit", &ingenuityml::feature_selection::RFECV::fit)
        .def("transform", &ingenuityml::feature_selection::RFECV::transform)
        .def("fit_transform", &ingenuityml::feature_selection::RFECV::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::RFECV::get_params)
        .def("set_params", &ingenuityml::feature_selection::RFECV::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::RFECV::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::RFECV::get_support);

    py::class_<ingenuityml::feature_selection::SequentialFeatureSelector, ingenuityml::Estimator, ingenuityml::Transformer>(feature_selection_module, "SequentialFeatureSelector")
        .def(py::init([](ingenuityml::Estimator& estimator, ingenuityml::model_selection::BaseCrossValidator& cv,
                         py::object n_features_to_select, const std::string& direction, const std::string& scoring,
                         py::object tol) {
                 int count = -1;
                 if (!n_features_to_select.is_none()) {
                     if (!(py::isinstance<py::str>(n_features_to_select) &&
                           n_features_to_select.cast<std::string>() == "auto")) {
                         count = n_features_to_select.cast<int>();
                     }
                 }
                 const double tolerance = tol.is_none() ? std::numeric_limits<double>::quiet_NaN() : tol.cast<double>();
                 return new ingenuityml::feature_selection::SequentialFeatureSelector(
                     estimator, cv, count, direction, scoring, tolerance);
             }),
             py::arg("estimator"), py::arg("cv"), py::arg("n_features_to_select") = py::none(),
             py::arg("direction") = "forward", py::arg("scoring") = "accuracy", py::arg("tol") = py::none())
        .def("fit", &ingenuityml::feature_selection::SequentialFeatureSelector::fit)
        .def("transform", &ingenuityml::feature_selection::SequentialFeatureSelector::transform)
        .def("fit_transform", &ingenuityml::feature_selection::SequentialFeatureSelector::fit_transform)
        .def("get_params", &ingenuityml::feature_selection::SequentialFeatureSelector::get_params)
        .def("set_params", &ingenuityml::feature_selection::SequentialFeatureSelector::set_params)
        .def("is_fitted", &ingenuityml::feature_selection::SequentialFeatureSelector::is_fitted)
        .def("get_support", &ingenuityml::feature_selection::SequentialFeatureSelector::get_support);
    
    // Scoring functions
    py::module_ scores_module = feature_selection_module.def_submodule("scores", "Scoring functions");
    scores_module.def("f_classif", &ingenuityml::feature_selection::scores::f_classif);
    scores_module.def("f_regression", &ingenuityml::feature_selection::scores::f_regression);
    scores_module.def("mutual_info_classif", &ingenuityml::feature_selection::scores::mutual_info_classif);
    scores_module.def("mutual_info_regression", &ingenuityml::feature_selection::scores::mutual_info_regression,
                      py::arg("X_feature"), py::arg("y"), py::arg("n_neighbors") = 3, py::arg("random_state") = 0);
    scores_module.def("chi2", 
        [](const ingenuityml::VectorXd& X_feature, const ingenuityml::VectorXi& y) {
            return ingenuityml::feature_selection::scores::chi2(X_feature, y);
        });
    
    // Impute module
    py::module_ impute_module = m.def_submodule("impute", "Imputation utilities");
    
    // Helper lambdas for optional y parameter in imputers
    auto knn_imputer_fit = [](ingenuityml::impute::KNNImputer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::impute::KNNImputer& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto knn_imputer_fit_transform = [](ingenuityml::impute::KNNImputer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        return self.fit_transform(X, y);
    };
    auto iterative_imputer_fit = [](ingenuityml::impute::IterativeImputer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::impute::IterativeImputer& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto iterative_imputer_fit_transform = [](ingenuityml::impute::IterativeImputer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        return self.fit_transform(X, y);
    };
    
    py::class_<ingenuityml::impute::KNNImputer, ingenuityml::Estimator, ingenuityml::Transformer>(impute_module, "KNNImputer")
        .def(py::init<int, const std::string&, double, const std::string&, bool, bool>(),
             py::arg("n_neighbors") = 5, py::arg("metric") = "euclidean",
             py::arg("missing_values") = std::numeric_limits<double>::quiet_NaN(),
             py::arg("weights") = "uniform", py::arg("add_indicator") = false,
             py::arg("keep_empty_features") = false)
        .def("fit", knn_imputer_fit, py::arg("X"), py::arg("y") = py::none())
        .def("transform", &ingenuityml::impute::KNNImputer::transform)
        .def("fit_transform", knn_imputer_fit_transform, py::arg("X"), py::arg("y") = py::none())
        .def("get_params", &ingenuityml::impute::KNNImputer::get_params)
        .def("set_params", &ingenuityml::impute::KNNImputer::set_params)
        .def("is_fitted", &ingenuityml::impute::KNNImputer::is_fitted);
    
    py::class_<ingenuityml::impute::IterativeImputer, ingenuityml::Estimator, ingenuityml::Transformer>(impute_module, "IterativeImputer")
        .def(py::init<int, double, int>(), py::arg("max_iter") = 10, py::arg("tol") = 1e-3, py::arg("random_state") = -1)
        .def("fit", iterative_imputer_fit, py::arg("X"), py::arg("y") = py::none())
        .def("transform", &ingenuityml::impute::IterativeImputer::transform)
        .def("fit_transform", iterative_imputer_fit_transform, py::arg("X"), py::arg("y") = py::none())
        .def("get_params", &ingenuityml::impute::IterativeImputer::get_params)
        .def("set_params", &ingenuityml::impute::IterativeImputer::set_params)
        .def("is_fitted", &ingenuityml::impute::IterativeImputer::is_fitted);

    auto missing_indicator_fit = [](ingenuityml::impute::MissingIndicator& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::impute::MissingIndicator& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto materialize_indicator = [](const ingenuityml::impute::MissingIndicator& self, const ingenuityml::MatrixXd& dense) -> py::object {
        if (!self.wants_sparse()) {
            return py::cast(dense);
        }
        return py::module_::import("scipy.sparse").attr("csc_matrix")(py::cast(dense));
    };
    py::class_<ingenuityml::impute::MissingIndicator, ingenuityml::Estimator, ingenuityml::Transformer>(impute_module, "MissingIndicator")
        .def(py::init([](const std::string& features, double missing_values, py::object sparse, bool error_on_new) {
                 std::string sparse_mode = "auto";
                 if (py::isinstance<py::bool_>(sparse)) {
                     sparse_mode = sparse.cast<bool>() ? "true" : "false";
                 } else if (py::isinstance<py::str>(sparse)) {
                     sparse_mode = sparse.cast<std::string>();
                 } else {
                     throw std::invalid_argument("sparse must be 'auto', True, or False");
                 }
                 return ingenuityml::impute::MissingIndicator(features, missing_values, sparse_mode, error_on_new);
             }),
             py::arg("features") = "missing-only",
             py::arg("missing_values") = std::numeric_limits<double>::quiet_NaN(),
             py::arg("sparse") = "auto", py::arg("error_on_new") = true)
        .def("fit", missing_indicator_fit, py::arg("X"), py::arg("y") = py::none())
        .def("transform", [materialize_indicator](const ingenuityml::impute::MissingIndicator& self, const ingenuityml::MatrixXd& X) {
                 return materialize_indicator(self, self.transform(X));
             }, py::arg("X"))
        .def("fit_transform", [materialize_indicator](ingenuityml::impute::MissingIndicator& self, const ingenuityml::MatrixXd& X, py::object y_py) {
                 ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
                 return materialize_indicator(self, self.fit_transform(X, y));
             }, py::arg("X"), py::arg("y") = py::none())
        .def("get_params", &ingenuityml::impute::MissingIndicator::get_params)
        .def("set_params", &ingenuityml::impute::MissingIndicator::set_params)
        .def("is_fitted", &ingenuityml::impute::MissingIndicator::is_fitted)
        .def("features", &ingenuityml::impute::MissingIndicator::features);
    
    // Utils module
    py::module_ utils_module = m.def_submodule("utils", "Utility functions");
    
    // Multiclass utilities
    py::module_ multiclass_module = utils_module.def_submodule("multiclass", "Multiclass utilities");
    multiclass_module.def("is_multiclass", &ingenuityml::utils::multiclass::is_multiclass);
    multiclass_module.def("unique_labels", &ingenuityml::utils::multiclass::unique_labels);
    multiclass_module.def("type_of_target", &ingenuityml::utils::multiclass::type_of_target);
    
    // Resample utilities
    py::module_ resample_module = utils_module.def_submodule("resample", "Resampling utilities");
    resample_module.def("resample", 
        [](const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, int n_samples, int random_state) {
            auto result = ingenuityml::utils::resample::resample(X, y, n_samples, random_state);
            return py::make_tuple(result.first, result.second);
        }, py::arg("X"), py::arg("y"), py::arg("n_samples") = -1, py::arg("random_state") = -1);
    resample_module.def("shuffle", &ingenuityml::utils::resample::shuffle, 
        py::arg("X"), py::arg("y"), py::arg("random_state") = -1);
    resample_module.def("train_test_split_stratified", 
        [](const ingenuityml::MatrixXd& X, const ingenuityml::VectorXi& y, double test_size, int random_state) {
            auto result = ingenuityml::utils::resample::train_test_split_stratified(X, y, test_size, random_state);
            return py::make_tuple(result.first.first, result.first.second, result.second.first, result.second.second);
        }, py::arg("X"), py::arg("y"), py::arg("test_size") = 0.25, py::arg("random_state") = -1);
    
    // Validation utilities
    py::module_ validation_module = utils_module.def_submodule("validation", "Validation utilities");
    validation_module.def("check_finite", &ingenuityml::utils::validation::check_finite);
    validation_module.def("check_has_nan", &ingenuityml::utils::validation::check_has_nan);
    validation_module.def("check_has_inf", &ingenuityml::utils::validation::check_has_inf);
    
    // Class weight utilities
    py::module_ class_weight_module = utils_module.def_submodule("class_weight", "Class weight utilities");
    class_weight_module.def("compute_class_weight", &ingenuityml::utils::class_weight::compute_class_weight);
    class_weight_module.def("compute_sample_weight", &ingenuityml::utils::class_weight::compute_sample_weight);
    
    // Array utilities
    py::module_ array_module = utils_module.def_submodule("array", "Array utilities");
    array_module.def("issparse", &ingenuityml::utils::array::issparse);
    array_module.def("shape", 
        [](const ingenuityml::MatrixXd& X) {
            auto shape = ingenuityml::utils::array::shape(X);
            return py::make_tuple(shape.first, shape.second);
        });
    
    // Inspection module
    py::module_ inspection_module = m.def_submodule("inspection", "Model inspection utilities");
    
    auto permutationimportance_init = [](py::object estimator_py, const std::string& scoring = "accuracy", int n_repeats = 5, int random_state = -1) {
        ingenuityml::Estimator* estimator_ptr = estimator_py.cast<ingenuityml::Estimator*>();
        std::shared_ptr<ingenuityml::Estimator> estimator(estimator_ptr, [](ingenuityml::Estimator*) {});
        return new ingenuityml::inspection::PermutationImportance(estimator, scoring, n_repeats, random_state);
    };
    
    py::class_<ingenuityml::inspection::PermutationImportance>(inspection_module, "PermutationImportance")
        .def(py::init(permutationimportance_init),
             py::arg("estimator"), py::arg("scoring") = "accuracy", py::arg("n_repeats") = 5, py::arg("random_state") = -1)
        .def("fit", &ingenuityml::inspection::PermutationImportance::fit)
        .def("feature_importances", &ingenuityml::inspection::PermutationImportance::feature_importances);
    
    auto partialdependence_init = [](py::object estimator_py, const std::vector<int>& features) {
        ingenuityml::Predictor* estimator_ptr = estimator_py.cast<ingenuityml::Predictor*>();
        std::shared_ptr<ingenuityml::Predictor> estimator(estimator_ptr, [](ingenuityml::Predictor*) {});
        return new ingenuityml::inspection::PartialDependence(estimator, features);
    };
    
    py::class_<ingenuityml::inspection::PartialDependence>(inspection_module, "PartialDependence")
        .def(py::init(partialdependence_init),
             py::arg("estimator"), py::arg("features"))
        .def("compute", &ingenuityml::inspection::PartialDependence::compute)
        .def("grid", &ingenuityml::inspection::PartialDependence::grid)
        .def("partial_dependence", &ingenuityml::inspection::PartialDependence::partial_dependence);
    
    // Additional ensemble methods
    auto keep_classifier = [](py::object estimator_obj) {
        ingenuityml::Classifier* pointer = estimator_obj.cast<ingenuityml::Classifier*>();
        py::object keeper = estimator_obj;
        return std::shared_ptr<ingenuityml::Classifier>(pointer, [keeper](ingenuityml::Classifier*) {});
    };
    auto keep_regressor = [](py::object estimator_obj) {
        ingenuityml::Regressor* pointer = estimator_obj.cast<ingenuityml::Regressor*>();
        py::object keeper = estimator_obj;
        return std::shared_ptr<ingenuityml::Regressor>(pointer, [keeper](ingenuityml::Regressor*) {});
    };
    auto clone_classifier = [keep_classifier](py::object prototype) {
        return [prototype, keep_classifier]() {
            py::object cloned = py::type::of(prototype)();
            if (py::hasattr(prototype, "get_params") && py::hasattr(cloned, "set_params")) {
                cloned.attr("set_params")(prototype.attr("get_params")());
            }
            return keep_classifier(cloned);
        };
    };
    auto baggingclassifier_init = [clone_classifier](py::object base_estimator_py, int n_estimators = 10, int max_samples = -1,
                                                    int max_features = -1, int random_state = -1, bool bootstrap = true) {
        return new ingenuityml::ensemble::BaggingClassifier(clone_classifier(base_estimator_py), n_estimators, max_samples,
                                                            max_features, random_state, bootstrap);
    };
    
    py::class_<ingenuityml::ensemble::BaggingClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(rf_module, "BaggingClassifier")
        .def(py::init(baggingclassifier_init), py::arg("base_estimator"), py::arg("n_estimators") = 10, 
             py::arg("max_samples") = -1, py::arg("max_features") = -1, py::arg("random_state") = -1,
             py::arg("bootstrap") = true)
        .def("fit", &ingenuityml::ensemble::BaggingClassifier::fit)
        .def("predict", &ingenuityml::ensemble::BaggingClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::BaggingClassifier::predict_proba)
        .def("classes", &ingenuityml::ensemble::BaggingClassifier::classes);
    
    auto clone_regressor = [keep_regressor](py::object prototype) {
        return [prototype, keep_regressor]() {
            py::object cloned = py::type::of(prototype)();
            if (py::hasattr(prototype, "get_params") && py::hasattr(cloned, "set_params")) {
                cloned.attr("set_params")(prototype.attr("get_params")());
            }
            return keep_regressor(cloned);
        };
    };
    auto baggingregressor_init = [clone_regressor](py::object base_estimator_py, int n_estimators = 10, int max_samples = -1,
                                                  int max_features = -1, int random_state = -1, bool bootstrap = true) {
        return new ingenuityml::ensemble::BaggingRegressor(clone_regressor(base_estimator_py), n_estimators, max_samples,
                                                           max_features, random_state, bootstrap);
    };
    
    py::class_<ingenuityml::ensemble::BaggingRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(rf_module, "BaggingRegressor")
        .def(py::init(baggingregressor_init), py::arg("base_estimator"), py::arg("n_estimators") = 10, 
             py::arg("max_samples") = -1, py::arg("max_features") = -1, py::arg("random_state") = -1,
             py::arg("bootstrap") = true)
        .def("fit", &ingenuityml::ensemble::BaggingRegressor::fit)
        .def("predict", &ingenuityml::ensemble::BaggingRegressor::predict);
    
    auto voting_transform = [](ingenuityml::ensemble::VotingClassifier& self, const ingenuityml::MatrixXd& X) {
        if (self.voting() == "soft" && !self.flatten_transform()) {
            const std::vector<ingenuityml::MatrixXd> parts = self.collected_probabilities_public(X);
            const py::ssize_t n_estimators = static_cast<py::ssize_t>(parts.size());
            const py::ssize_t n_samples = parts.empty() ? 0 : static_cast<py::ssize_t>(parts[0].rows());
            const py::ssize_t n_classes = parts.empty() ? 0 : static_cast<py::ssize_t>(parts[0].cols());
            py::array_t<double> output({n_estimators, n_samples, n_classes});
            auto view = output.mutable_unchecked<3>();
            for (py::ssize_t estimator = 0; estimator < n_estimators; ++estimator) {
                for (py::ssize_t sample = 0; sample < n_samples; ++sample) {
                    for (py::ssize_t cls = 0; cls < n_classes; ++cls) {
                        view(estimator, sample, cls) = parts[static_cast<size_t>(estimator)](sample, cls);
                    }
                }
            }
            return py::object(output);
        }
        return py::cast(self.transform(X));
    };
    auto votingclassifier_init = [keep_classifier](py::list estimators_py, const std::string& voting, py::object weights, bool flatten_transform) {
        std::vector<std::pair<std::string, std::shared_ptr<ingenuityml::Classifier>>> estimators;
        for (auto item : estimators_py) {
            py::tuple est_tuple = py::cast<py::tuple>(item);
            estimators.push_back({py::cast<std::string>(est_tuple[0]), keep_classifier(est_tuple[1])});
        }
        ingenuityml::VectorXd weight_values;
        if (!weights.is_none()) {
            weight_values = weights.cast<ingenuityml::VectorXd>();
        }
        return new ingenuityml::ensemble::VotingClassifier(estimators, voting, weight_values, flatten_transform);
    };
    
    py::class_<ingenuityml::ensemble::VotingClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(rf_module, "VotingClassifier")
        .def(py::init(votingclassifier_init), py::arg("estimators"), py::arg("voting") = "hard",
             py::arg("weights") = py::none(), py::arg("flatten_transform") = true)
        .def("fit", [](ingenuityml::ensemble::VotingClassifier& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::ensemble::VotingClassifier& {
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::VotingClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::VotingClassifier::predict_proba)
        .def("classes", &ingenuityml::ensemble::VotingClassifier::classes)
        .def("transform", voting_transform, py::arg("X"))
        .def("fit_transform", [voting_transform](ingenuityml::ensemble::VotingClassifier& self, const ingenuityml::MatrixXd& X,
                                                 const ingenuityml::VectorXd& y, py::object sample_weight) {
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return voting_transform(self, X);
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none());
    
    auto votingregressor_init = [keep_regressor](py::list estimators_py, py::object weights) {
        std::vector<std::pair<std::string, std::shared_ptr<ingenuityml::Regressor>>> estimators;
        for (auto item : estimators_py) {
            py::tuple est_tuple = py::cast<py::tuple>(item);
            estimators.push_back({py::cast<std::string>(est_tuple[0]), keep_regressor(est_tuple[1])});
        }
        ingenuityml::VectorXd weight_values;
        if (!weights.is_none()) {
            weight_values = weights.cast<ingenuityml::VectorXd>();
        }
        return new ingenuityml::ensemble::VotingRegressor(estimators, weight_values);
    };
    
    py::class_<ingenuityml::ensemble::VotingRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(rf_module, "VotingRegressor")
        .def(py::init(votingregressor_init), py::arg("estimators"), py::arg("weights") = py::none())
        .def("fit", [](ingenuityml::ensemble::VotingRegressor& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::ensemble::VotingRegressor& {
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::ensemble::VotingRegressor::predict)
        .def("transform", &ingenuityml::ensemble::VotingRegressor::transform)
        .def("fit_transform", [](ingenuityml::ensemble::VotingRegressor& self, const ingenuityml::MatrixXd& X,
                                 const ingenuityml::VectorXd& y, py::object sample_weight) {
                 if (sample_weight.is_none()) {
                     return self.fit_transform(X, y);
                 }
                 return self.fit_transform(X, y, sample_weight.cast<ingenuityml::VectorXd>());
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none());
    
    auto stackingclassifier_init = [keep_classifier](py::list base_estimators_py, py::object meta_classifier_py) {
        std::vector<std::pair<std::string, std::shared_ptr<ingenuityml::Classifier>>> base_estimators;
        for (auto item : base_estimators_py) {
            py::tuple est_tuple = py::cast<py::tuple>(item);
            base_estimators.push_back({py::cast<std::string>(est_tuple[0]), keep_classifier(est_tuple[1])});
        }
        return new ingenuityml::ensemble::StackingClassifier(base_estimators, keep_classifier(meta_classifier_py));
    };
    
    py::class_<ingenuityml::ensemble::StackingClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(rf_module, "StackingClassifier")
        .def(py::init(stackingclassifier_init), py::arg("base_estimators"), py::arg("meta_classifier"))
        .def("fit", &ingenuityml::ensemble::StackingClassifier::fit)
        .def("predict", &ingenuityml::ensemble::StackingClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::ensemble::StackingClassifier::predict_proba)
        .def("classes", &ingenuityml::ensemble::StackingClassifier::classes);
    
    auto stackingregressor_init = [keep_regressor](py::list base_estimators_py, py::object meta_regressor_py) {
        std::vector<std::pair<std::string, std::shared_ptr<ingenuityml::Regressor>>> base_estimators;
        for (auto item : base_estimators_py) {
            py::tuple est_tuple = py::cast<py::tuple>(item);
            base_estimators.push_back({py::cast<std::string>(est_tuple[0]), keep_regressor(est_tuple[1])});
        }
        return new ingenuityml::ensemble::StackingRegressor(base_estimators, keep_regressor(meta_regressor_py));
    };
    
    py::class_<ingenuityml::ensemble::StackingRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(rf_module, "StackingRegressor")
        .def(py::init(stackingregressor_init), py::arg("base_estimators"), py::arg("meta_regressor"))
        .def("fit", &ingenuityml::ensemble::StackingRegressor::fit)
        .def("predict", &ingenuityml::ensemble::StackingRegressor::predict);
    
    // Calibration module
    py::module_ calibration_module = m.def_submodule("calibration", "Probability calibration");
    
    auto calibratedclassifiercv_init = [clone_classifier](py::object base_estimator_py, const std::string& method = "sigmoid", int cv = 5, bool ensemble = true) {
        ingenuityml::Classifier* base_estimator_ptr = base_estimator_py.cast<ingenuityml::Classifier*>();
        py::object keeper = base_estimator_py;
        std::shared_ptr<ingenuityml::Classifier> base_estimator(base_estimator_ptr, [keeper](ingenuityml::Classifier*) {});
        return new ingenuityml::calibration::CalibratedClassifierCV(
            base_estimator, method, cv, ensemble, clone_classifier(base_estimator_py));
    };
    
    py::class_<ingenuityml::calibration::CalibratedClassifierCV, ingenuityml::Estimator, ingenuityml::Classifier>(calibration_module, "CalibratedClassifierCV")
        .def(py::init(calibratedclassifiercv_init), py::arg("base_estimator"), py::arg("method") = "sigmoid", py::arg("cv") = 5, py::arg("ensemble") = true)
        .def("fit", &fit_with_sample_weight<ingenuityml::calibration::CalibratedClassifierCV>, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::calibration::CalibratedClassifierCV::predict_classes)
        .def("predict_proba", &ingenuityml::calibration::CalibratedClassifierCV::predict_proba)
        .def("classes", &ingenuityml::calibration::CalibratedClassifierCV::classes);
    
    // Isotonic module
    py::module_ isotonic_module = m.def_submodule("isotonic", "Isotonic regression");
    
    py::class_<ingenuityml::isotonic::IsotonicRegression, ingenuityml::Estimator, ingenuityml::Regressor>(isotonic_module, "IsotonicRegression")
        .def(py::init([](bool increasing, py::object y_min, py::object y_max, const std::string& out_of_bounds) {
                 const double lower = y_min.is_none() ? std::numeric_limits<double>::quiet_NaN() : y_min.cast<double>();
                 const double upper = y_max.is_none() ? std::numeric_limits<double>::quiet_NaN() : y_max.cast<double>();
                 return ingenuityml::isotonic::IsotonicRegression(increasing, lower, upper, out_of_bounds);
             }),
             py::arg("increasing") = true, py::arg("y_min") = py::none(), py::arg("y_max") = py::none(),
             py::arg("out_of_bounds") = "nan")
        .def("fit", [](ingenuityml::isotonic::IsotonicRegression& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::isotonic::IsotonicRegression& {
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("fit_transform", [](ingenuityml::isotonic::IsotonicRegression& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) {
                 if (sample_weight.is_none()) {
                     return self.fit_transform(X, y);
                 }
                 return self.fit_transform(X, y, sample_weight.cast<ingenuityml::VectorXd>());
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict", &ingenuityml::isotonic::IsotonicRegression::predict)
        .def("transform", &ingenuityml::isotonic::IsotonicRegression::transform);
    
    // Discriminant analysis module
    py::module_ discriminant_module = m.def_submodule("discriminant_analysis", "Discriminant analysis");
    
    auto covariance_callback = [](py::object estimator) {
        return [estimator](const ingenuityml::MatrixXd& data) {
            py::object fitted = estimator.attr("fit")(data);
            if (!py::hasattr(fitted, "covariance_")) {
                throw std::invalid_argument("covariance estimator does not have a covariance_ attribute");
            }
            return fitted.attr("covariance_").cast<ingenuityml::MatrixXd>();
        };
    };
    auto shrinkage_of = [](py::object shrinkage, int& mode, double& value) {
        mode = 0;
        value = 0.0;
        if (shrinkage.is_none()) {
            return;
        }
        if (py::isinstance<py::str>(shrinkage)) {
            if (shrinkage.cast<std::string>() != "auto") {
                throw std::invalid_argument("shrinkage must be 'auto', a float, or None");
            }
            mode = 1;
            return;
        }
        mode = 2;
        value = shrinkage.cast<double>();
    };

    py::class_<ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis, ingenuityml::Estimator, ingenuityml::Classifier>(discriminant_module, "LinearDiscriminantAnalysis")
        .def(py::init([shrinkage_of, covariance_callback](const std::string& solver, py::object shrinkage, py::object priors, py::object n_components, bool store_covariance, double tol, py::object covariance_estimator) {
            int mode = 0;
            double shrinkage_value = 0.0;
            shrinkage_of(shrinkage, mode, shrinkage_value);
            ingenuityml::VectorXd prior;
            const bool has_prior = !priors.is_none();
            if (has_prior) {
                prior = priors.cast<ingenuityml::VectorXd>();
            }
            const int components = n_components.is_none() ? -1 : n_components.cast<int>();
            auto model = ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis(
                solver, mode, shrinkage_value, prior, has_prior, components, store_covariance, tol);
            if (!covariance_estimator.is_none()) {
                model.set_covariance_estimator(covariance_callback(covariance_estimator));
            }
            return model;
        }), py::arg("solver") = "svd", py::arg("shrinkage") = py::none(), py::arg("priors") = py::none(), py::arg("n_components") = py::none(), py::arg("store_covariance") = false, py::arg("tol") = 1e-4, py::arg("covariance_estimator") = py::none())
        .def("fit", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::fit)
        .def("transform", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::transform)
        .def("fit_transform", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::fit_transform)
        .def("predict", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::predict_classes)
        .def("predict_proba", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::predict_proba)
        .def("predict_log_proba", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::predict_log_proba)
        .def("decision_function", [](const ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis& self, const ingenuityml::MatrixXd& X) {
            ingenuityml::MatrixXd scores = self.decision_scores(X);
            if (scores.cols() == 1) {
                return py::cast(ingenuityml::VectorXd(scores.col(0)));
            }
            return py::cast(scores);
        })
        .def("means", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::means)
        .def("priors", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::priors)
        .def("covariance", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::covariance)
        .def("explained_variance_ratio", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::explained_variance_ratio)
        .def("classes", &ingenuityml::discriminant_analysis::LinearDiscriminantAnalysis::classes);

    py::class_<ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis, ingenuityml::Estimator, ingenuityml::Classifier>(discriminant_module, "QuadraticDiscriminantAnalysis")
        .def(py::init([shrinkage_of, covariance_callback](const std::string& solver, py::object shrinkage, py::object priors, double reg_param, bool store_covariance, double tol, py::object covariance_estimator) {
            int mode = 0;
            double shrinkage_value = 0.0;
            shrinkage_of(shrinkage, mode, shrinkage_value);
            ingenuityml::VectorXd prior;
            const bool has_prior = !priors.is_none();
            if (has_prior) {
                prior = priors.cast<ingenuityml::VectorXd>();
            }
            auto model = ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis(
                solver, mode, shrinkage_value, prior, has_prior, reg_param, store_covariance, tol);
            if (!covariance_estimator.is_none()) {
                model.set_covariance_estimator(covariance_callback(covariance_estimator));
            }
            return model;
        }), py::arg("solver") = "svd", py::arg("shrinkage") = py::none(), py::arg("priors") = py::none(), py::arg("reg_param") = 0.0, py::arg("store_covariance") = false, py::arg("tol") = 1e-4, py::arg("covariance_estimator") = py::none())
        .def("fit", &ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis::fit)
        .def("predict", &ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis::predict_classes)
        .def("predict_proba", &ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis::predict_proba)
        .def("predict_log_proba", &ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis::predict_log_proba)
        .def("decision_function", [](const ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis& self, const ingenuityml::MatrixXd& X) {
            ingenuityml::MatrixXd scores = self.decision_scores(X);
            if (scores.cols() == 2) {
                return py::cast(ingenuityml::VectorXd(scores.col(1) - scores.col(0)));
            }
            return py::cast(scores);
        })
        .def("means", &ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis::means)
        .def("priors", &ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis::priors)
        .def("covariance", [](const ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis& self) {
            py::list matrices;
            for (const auto& matrix : self.covariance()) {
                matrices.append(matrix);
            }
            return matrices;
        })
        .def("classes", &ingenuityml::discriminant_analysis::QuadraticDiscriminantAnalysis::classes);
    
    // Additional Naive Bayes variants
    auto class_prior_of = [](py::object prior, ingenuityml::VectorXd& values) {
        if (prior.is_none()) {
            return false;
        }
        values = prior.cast<ingenuityml::VectorXd>();
        return true;
    };
    auto sample_weight_of = [](py::object weight, ingenuityml::VectorXd& values) {
        if (weight.is_none()) {
            return false;
        }
        values = weight.cast<ingenuityml::VectorXd>();
        return true;
    };

    py::class_<ingenuityml::naive_bayes::MultinomialNB, ingenuityml::Estimator, ingenuityml::Classifier>(nb_module, "MultinomialNB")
        .def(py::init([class_prior_of](double alpha, bool fit_prior, bool force_alpha, py::object class_prior) {
            ingenuityml::VectorXd prior;
            const bool has_prior = class_prior_of(class_prior, prior);
            return ingenuityml::naive_bayes::MultinomialNB(alpha, fit_prior, force_alpha, prior, has_prior);
        }), py::arg("alpha") = 1.0, py::arg("fit_prior") = true, py::arg("force_alpha") = true, py::arg("class_prior") = py::none())
        .def("fit", [sample_weight_of](ingenuityml::naive_bayes::MultinomialNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::naive_bayes::MultinomialNB& {
            ingenuityml::VectorXd weight;
            self.fit(X, y, weight, sample_weight_of(sample_weight, weight));
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [sample_weight_of](ingenuityml::naive_bayes::MultinomialNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object classes, py::object sample_weight) -> ingenuityml::naive_bayes::MultinomialNB& {
            ingenuityml::VectorXd weight;
            ingenuityml::VectorXi labels;
            const bool has_classes = !classes.is_none();
            if (has_classes) {
                labels = classes.cast<ingenuityml::VectorXi>();
            }
            self.partial_fit(X, y, labels, has_classes, weight, sample_weight_of(sample_weight, weight));
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("classes") = py::none(), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::naive_bayes::MultinomialNB::predict_classes)
        .def("predict_proba", &ingenuityml::naive_bayes::MultinomialNB::predict_proba)
        .def("predict_log_proba", &ingenuityml::naive_bayes::MultinomialNB::predict_log_proba)
        .def("classes", &ingenuityml::naive_bayes::MultinomialNB::classes);

    py::class_<ingenuityml::naive_bayes::BernoulliNB, ingenuityml::Estimator, ingenuityml::Classifier>(nb_module, "BernoulliNB")
        .def(py::init([class_prior_of](double alpha, py::object binarize, bool fit_prior, bool force_alpha, py::object class_prior) {
            ingenuityml::VectorXd prior;
            const bool has_prior = class_prior_of(class_prior, prior);
            const bool enabled = !binarize.is_none();
            const double threshold = enabled ? binarize.cast<double>() : 0.0;
            return ingenuityml::naive_bayes::BernoulliNB(alpha, threshold, fit_prior, force_alpha, enabled, prior, has_prior);
        }), py::arg("alpha") = 1.0, py::arg("binarize") = 0.0, py::arg("fit_prior") = true, py::arg("force_alpha") = true, py::arg("class_prior") = py::none())
        .def("fit", [sample_weight_of](ingenuityml::naive_bayes::BernoulliNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::naive_bayes::BernoulliNB& {
            ingenuityml::VectorXd weight;
            self.fit(X, y, weight, sample_weight_of(sample_weight, weight));
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [sample_weight_of](ingenuityml::naive_bayes::BernoulliNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object classes, py::object sample_weight) -> ingenuityml::naive_bayes::BernoulliNB& {
            ingenuityml::VectorXd weight;
            ingenuityml::VectorXi labels;
            const bool has_classes = !classes.is_none();
            if (has_classes) {
                labels = classes.cast<ingenuityml::VectorXi>();
            }
            self.partial_fit(X, y, labels, has_classes, weight, sample_weight_of(sample_weight, weight));
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("classes") = py::none(), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::naive_bayes::BernoulliNB::predict_classes)
        .def("predict_proba", &ingenuityml::naive_bayes::BernoulliNB::predict_proba)
        .def("predict_log_proba", &ingenuityml::naive_bayes::BernoulliNB::predict_log_proba)
        .def("classes", &ingenuityml::naive_bayes::BernoulliNB::classes);

    py::class_<ingenuityml::naive_bayes::ComplementNB, ingenuityml::Estimator, ingenuityml::Classifier>(nb_module, "ComplementNB")
        .def(py::init([class_prior_of](double alpha, bool fit_prior, bool force_alpha, bool norm, py::object class_prior) {
            ingenuityml::VectorXd prior;
            const bool has_prior = class_prior_of(class_prior, prior);
            return ingenuityml::naive_bayes::ComplementNB(alpha, fit_prior, force_alpha, norm, prior, has_prior);
        }), py::arg("alpha") = 1.0, py::arg("fit_prior") = true, py::arg("force_alpha") = true, py::arg("norm") = false, py::arg("class_prior") = py::none())
        .def("fit", [sample_weight_of](ingenuityml::naive_bayes::ComplementNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::naive_bayes::ComplementNB& {
            ingenuityml::VectorXd weight;
            self.fit(X, y, weight, sample_weight_of(sample_weight, weight));
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [sample_weight_of](ingenuityml::naive_bayes::ComplementNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object classes, py::object sample_weight) -> ingenuityml::naive_bayes::ComplementNB& {
            ingenuityml::VectorXd weight;
            ingenuityml::VectorXi labels;
            const bool has_classes = !classes.is_none();
            if (has_classes) {
                labels = classes.cast<ingenuityml::VectorXi>();
            }
            self.partial_fit(X, y, labels, has_classes, weight, sample_weight_of(sample_weight, weight));
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("classes") = py::none(), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::naive_bayes::ComplementNB::predict_classes)
        .def("predict_proba", &ingenuityml::naive_bayes::ComplementNB::predict_proba)
        .def("predict_log_proba", &ingenuityml::naive_bayes::ComplementNB::predict_log_proba)
        .def("classes", &ingenuityml::naive_bayes::ComplementNB::classes);

    py::class_<ingenuityml::naive_bayes::CategoricalNB, ingenuityml::Estimator, ingenuityml::Classifier>(nb_module, "CategoricalNB")
        .def(py::init([class_prior_of](double alpha, bool fit_prior, bool force_alpha, py::object min_categories, py::object class_prior) {
            ingenuityml::VectorXd prior;
            const bool has_prior = class_prior_of(class_prior, prior);
            int minimum = -1;
            std::vector<int> per_feature;
            if (py::isinstance<py::int_>(min_categories)) {
                minimum = min_categories.cast<int>();
            } else if (!min_categories.is_none()) {
                per_feature = min_categories.cast<std::vector<int>>();
            }
            return ingenuityml::naive_bayes::CategoricalNB(alpha, fit_prior, force_alpha, minimum, per_feature, prior, has_prior);
        }), py::arg("alpha") = 1.0, py::arg("fit_prior") = true, py::arg("force_alpha") = true, py::arg("min_categories") = py::none(), py::arg("class_prior") = py::none())
        .def("fit", [sample_weight_of](ingenuityml::naive_bayes::CategoricalNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::naive_bayes::CategoricalNB& {
            ingenuityml::VectorXd weight;
            self.fit(X, y, weight, sample_weight_of(sample_weight, weight));
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [sample_weight_of](ingenuityml::naive_bayes::CategoricalNB& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object classes, py::object sample_weight) -> ingenuityml::naive_bayes::CategoricalNB& {
            ingenuityml::VectorXd weight;
            ingenuityml::VectorXi labels;
            const bool has_classes = !classes.is_none();
            if (has_classes) {
                labels = classes.cast<ingenuityml::VectorXi>();
            }
            self.partial_fit(X, y, labels, has_classes, weight, sample_weight_of(sample_weight, weight));
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("classes") = py::none(), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::naive_bayes::CategoricalNB::predict_classes)
        .def("predict_proba", &ingenuityml::naive_bayes::CategoricalNB::predict_proba)
        .def("predict_log_proba", &ingenuityml::naive_bayes::CategoricalNB::predict_log_proba)
        .def("decision_function", &ingenuityml::naive_bayes::CategoricalNB::decision_function)
        .def("get_params", &ingenuityml::naive_bayes::CategoricalNB::get_params)
        .def("set_params", &ingenuityml::naive_bayes::CategoricalNB::set_params)
        .def("is_fitted", &ingenuityml::naive_bayes::CategoricalNB::is_fitted)
        .def("classes", &ingenuityml::naive_bayes::CategoricalNB::classes)
        .def("n_categories", &ingenuityml::naive_bayes::CategoricalNB::n_categories);
    
    // ExtraTree variants
    py::class_<ingenuityml::tree::ExtraTreeClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(tree_module, "ExtraTreeClassifier")
        .def(py::init<int, int, int, int, int, const std::string&, const std::string&, double, int, double, const std::string&,
                      const std::vector<int>&, const std::vector<double>&, double, const std::vector<int>&>(),
             py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("max_features") = -1, py::arg("random_state") = -1,
             py::arg("criterion") = "gini", py::arg("splitter") = "random",
             py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("min_impurity_decrease") = 0.0, py::arg("class_weight") = "none",
             py::arg("class_weight_labels") = std::vector<int>{}, py::arg("class_weight_values") = std::vector<double>{},
             py::arg("ccp_alpha") = 0.0, py::arg("monotonic_cst") = std::vector<int>{})
        .def("fit", [](ingenuityml::tree::ExtraTreeClassifier& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::tree::ExtraTreeClassifier& {
                 if (sample_weight.is_none()) self.fit(X, y);
                 else self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none())
        .def("predict", &ingenuityml::tree::ExtraTreeClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::tree::ExtraTreeClassifier::predict_proba)
        .def("predict_log_proba", &ingenuityml::tree::ExtraTreeClassifier::predict_log_proba)
        .def("apply", &ingenuityml::tree::ExtraTreeClassifier::apply)
        .def("decision_path", &ingenuityml::tree::ExtraTreeClassifier::decision_path)
        .def("classes", &ingenuityml::tree::ExtraTreeClassifier::classes)
        .def("get_params", &ingenuityml::tree::ExtraTreeClassifier::get_params)
        .def("set_params", &ingenuityml::tree::ExtraTreeClassifier::set_params);
    
    py::class_<ingenuityml::tree::ExtraTreeRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(tree_module, "ExtraTreeRegressor")
        .def(py::init<int, int, int, int, int, const std::string&, const std::string&, double, int, double, double, const std::vector<int>&>(),
             py::arg("max_depth") = -1, py::arg("min_samples_split") = 2,
             py::arg("min_samples_leaf") = 1, py::arg("max_features") = -1, py::arg("random_state") = -1,
             py::arg("criterion") = "mse", py::arg("splitter") = "random",
             py::arg("min_weight_fraction_leaf") = 0.0, py::arg("max_leaf_nodes") = -1,
             py::arg("min_impurity_decrease") = 0.0, py::arg("ccp_alpha") = 0.0,
             py::arg("monotonic_cst") = std::vector<int>{})
        .def("fit", static_cast<ingenuityml::Estimator& (ingenuityml::tree::ExtraTreeRegressor::*)(const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&)>(&ingenuityml::tree::ExtraTreeRegressor::fit))
        .def("fit", [](ingenuityml::tree::ExtraTreeRegressor& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, const ingenuityml::VectorXd& sample_weight) -> ingenuityml::tree::ExtraTreeRegressor& {
            self.fit(X, y, sample_weight);
            return self;
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight"))
        .def("predict", &ingenuityml::tree::ExtraTreeRegressor::predict)
        .def("apply", &ingenuityml::tree::ExtraTreeRegressor::apply)
        .def("decision_path", &ingenuityml::tree::ExtraTreeRegressor::decision_path)
        .def("get_params", &ingenuityml::tree::ExtraTreeRegressor::get_params)
        .def("set_params", &ingenuityml::tree::ExtraTreeRegressor::set_params);
    
    // Outlier detection module
    py::module_ outlier_module = m.def_submodule("outlier_detection", "Outlier detection");
    
    // Helper lambda for optional y parameter in IsolationForest
    auto isolation_forest_fit = [](ingenuityml::outlier_detection::IsolationForest& self, const ingenuityml::MatrixXd& X,
                                   py::object y_py, py::object sample_weight) -> ingenuityml::Estimator& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        if (sample_weight.is_none()) return self.fit(X, y);
        return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
    };
    
    py::class_<ingenuityml::outlier_detection::IsolationForest, ingenuityml::Estimator>(outlier_module, "IsolationForest")
        .def(py::init<int, int, double, int, double, bool, bool>(), 
             py::arg("n_estimators") = 100, py::arg("max_samples") = -1, 
             py::arg("contamination") = 0.1, py::arg("random_state") = -1,
             py::arg("max_features") = 1.0, py::arg("bootstrap") = false, py::arg("warm_start") = false)
        .def("fit", isolation_forest_fit, py::arg("X"), py::arg("y") = py::none(),
             py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::outlier_detection::IsolationForest::predict)
        .def("decision_function", &ingenuityml::outlier_detection::IsolationForest::decision_function)
        .def("score_samples", &ingenuityml::outlier_detection::IsolationForest::score_samples)
        .def("fit_predict", &ingenuityml::outlier_detection::IsolationForest::fit_predict);
    
    // Helper lambda for optional y parameter in LocalOutlierFactor
    auto lof_fit = [](ingenuityml::outlier_detection::LocalOutlierFactor& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::Estimator& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        return self.fit(X, y);
    };
    
    py::class_<ingenuityml::outlier_detection::LocalOutlierFactor, ingenuityml::Estimator>(outlier_module, "LocalOutlierFactor")
        .def(py::init([](int n_neighbors, const std::string& metric, py::object contamination, bool novelty, int p, py::object metric_params, const std::string& algorithm, int leaf_size) {
            bool automatic = false;
            double amount = 0.1;
            if (py::isinstance<py::str>(contamination)) {
                if (contamination.cast<std::string>() != "auto") {
                    throw std::invalid_argument("contamination must be 'auto' or a float in (0, 0.5]");
                }
                automatic = true;
            } else {
                amount = contamination.cast<double>();
            }
            int minkowski_p = p;
            std::vector<double> weights;
            if (!metric_params.is_none()) {
                py::dict params = metric_params.cast<py::dict>();
                if (params.contains("p")) {
                    minkowski_p = params["p"].cast<int>();
                }
                if (params.contains("w")) {
                    weights = params["w"].cast<std::vector<double>>();
                }
            }
            return ingenuityml::outlier_detection::LocalOutlierFactor(
                n_neighbors, metric, amount, novelty, minkowski_p, weights, algorithm, leaf_size, automatic
            );
        }), py::arg("n_neighbors") = 20, py::arg("metric") = "minkowski", py::arg("contamination") = "auto",
            py::arg("novelty") = false, py::arg("p") = 2, py::arg("metric_params") = py::none(),
            py::arg("algorithm") = "auto", py::arg("leaf_size") = 30)
        .def("fit", lof_fit, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::outlier_detection::LocalOutlierFactor::predict)
        .def("decision_function", &ingenuityml::outlier_detection::LocalOutlierFactor::decision_function)
        .def("score_samples", &ingenuityml::outlier_detection::LocalOutlierFactor::score_samples)
        .def("fit_predict", &ingenuityml::outlier_detection::LocalOutlierFactor::fit_predict)
        .def_property_readonly("negative_outlier_factor_", &ingenuityml::outlier_detection::LocalOutlierFactor::negative_outlier_factor)
        .def_property_readonly("offset_", &ingenuityml::outlier_detection::LocalOutlierFactor::offset);

    outlier_module.attr("EllipticEnvelope") = covariance_module.attr("EllipticEnvelope");

    // Meta-estimators
    py::module_ meta_module = m.def_submodule("meta", "Meta-estimators");

    auto classifier_factory_from_py = [](py::function factory) {
        return [factory]() -> std::shared_ptr<ingenuityml::Classifier> {
            py::gil_scoped_acquire gil;
            py::object obj = factory();
            auto* ptr = obj.cast<ingenuityml::Classifier*>();
            return std::shared_ptr<ingenuityml::Classifier>(ptr, [obj](ingenuityml::Classifier*) mutable {
                py::gil_scoped_acquire gil;
                obj = py::object();
            });
        };
    };

    auto regressor_factory_from_py = [](py::function factory) {
        return [factory]() -> std::shared_ptr<ingenuityml::Regressor> {
            py::gil_scoped_acquire gil;
            py::object obj = factory();
            auto* ptr = obj.cast<ingenuityml::Regressor*>();
            return std::shared_ptr<ingenuityml::Regressor>(ptr, [obj](ingenuityml::Regressor*) mutable {
                py::gil_scoped_acquire gil;
                obj = py::object();
            });
        };
    };
    auto clone_classifier_instance = [](py::object prototype) {
        return [prototype]() -> std::shared_ptr<ingenuityml::Classifier> {
            py::gil_scoped_acquire gil;
            py::object cloned = py::type::of(prototype)();
            if (py::hasattr(prototype, "get_params") && py::hasattr(cloned, "set_params")) {
                cloned.attr("set_params")(prototype.attr("get_params")());
            }
            auto* ptr = cloned.cast<ingenuityml::Classifier*>();
            return std::shared_ptr<ingenuityml::Classifier>(ptr, [cloned](ingenuityml::Classifier*) mutable {
                py::gil_scoped_acquire gil;
                cloned = py::object();
            });
        };
    };
    auto clone_regressor_instance = [](py::object prototype) {
        return [prototype]() -> std::shared_ptr<ingenuityml::Regressor> {
            py::gil_scoped_acquire gil;
            py::object cloned = py::type::of(prototype)();
            if (py::hasattr(prototype, "get_params") && py::hasattr(cloned, "set_params")) {
                cloned.attr("set_params")(prototype.attr("get_params")());
            }
            auto* ptr = cloned.cast<ingenuityml::Regressor*>();
            return std::shared_ptr<ingenuityml::Regressor>(ptr, [cloned](ingenuityml::Regressor*) mutable {
                py::gil_scoped_acquire gil;
                cloned = py::object();
            });
        };
    };
    auto classifier_from_estimator = [classifier_factory_from_py, clone_classifier_instance](py::object estimator)
        -> std::function<std::shared_ptr<ingenuityml::Classifier>()> {
        if (py::isinstance<py::function>(estimator)) {
            return classifier_factory_from_py(estimator.cast<py::function>());
        }
        return clone_classifier_instance(estimator);
    };
    auto regressor_from_estimator = [regressor_factory_from_py, clone_regressor_instance](py::object estimator)
        -> std::function<std::shared_ptr<ingenuityml::Regressor>()> {
        if (py::isinstance<py::function>(estimator)) {
            return regressor_factory_from_py(estimator.cast<py::function>());
        }
        return clone_regressor_instance(estimator);
    };

    py::class_<ingenuityml::meta::OneVsRestClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(meta_module, "OneVsRestClassifier")
        .def(py::init([classifier_from_estimator](py::object estimator, int n_jobs) {
            return new ingenuityml::meta::OneVsRestClassifier(classifier_from_estimator(estimator), n_jobs);
        }), py::arg("estimator"), py::arg("n_jobs") = 1)
        .def("fit", [](ingenuityml::meta::OneVsRestClassifier& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::object sample_weight, py::kwargs fit_params) -> ingenuityml::meta::OneVsRestClassifier& {
                 if (fit_params.size() != 0 || !sample_weight.is_none()) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to OneVsRestClassifier.fit is only supported if enable_metadata_routing=True");
                 }
                 self.fit(X, y);
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [](ingenuityml::meta::OneVsRestClassifier& self, const ingenuityml::MatrixXd& X,
                               const ingenuityml::VectorXd& y, py::object classes, py::kwargs fit_params) -> ingenuityml::meta::OneVsRestClassifier& {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to OneVsRestClassifier.partial_fit is only supported if enable_metadata_routing=True");
                 }
                 std::vector<int> class_list;
                 if (!classes.is_none()) {
                     const ingenuityml::VectorXd values = classes.cast<ingenuityml::VectorXd>();
                     class_list.reserve(static_cast<size_t>(values.size()));
                     for (int index = 0; index < values.size(); ++index) {
                         class_list.push_back(static_cast<int>(std::lround(values(index))));
                     }
                 }
                 self.partial_fit(X, y, class_list);
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("classes") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::OneVsRestClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::meta::OneVsRestClassifier::predict_proba)
        .def("decision_function", &ingenuityml::meta::OneVsRestClassifier::decision_function)
        .def("get_params", &ingenuityml::meta::OneVsRestClassifier::get_params)
        .def("set_params", &ingenuityml::meta::OneVsRestClassifier::set_params)
        .def("classes", &ingenuityml::meta::OneVsRestClassifier::classes)
        .def("is_fitted", &ingenuityml::meta::OneVsRestClassifier::is_fitted);

    py::class_<ingenuityml::meta::OneVsOneClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(meta_module, "OneVsOneClassifier")
        .def(py::init([classifier_from_estimator](py::object estimator, int n_jobs) {
            return new ingenuityml::meta::OneVsOneClassifier(classifier_from_estimator(estimator), n_jobs);
        }), py::arg("estimator"), py::arg("n_jobs") = 1)
        .def("fit", [](ingenuityml::meta::OneVsOneClassifier& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::VectorXd& y, py::object sample_weight, py::kwargs fit_params) -> ingenuityml::meta::OneVsOneClassifier& {
                 if (fit_params.size() != 0 || !sample_weight.is_none()) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to OneVsOneClassifier.fit is only supported if enable_metadata_routing=True");
                 }
                 self.fit(X, y);
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [](ingenuityml::meta::OneVsOneClassifier& self, const ingenuityml::MatrixXd& X,
                               const ingenuityml::VectorXd& y, py::object classes, py::kwargs fit_params) -> ingenuityml::meta::OneVsOneClassifier& {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to OneVsOneClassifier.partial_fit is only supported if enable_metadata_routing=True");
                 }
                 std::vector<int> class_list;
                 if (!classes.is_none()) {
                     const ingenuityml::VectorXd values = classes.cast<ingenuityml::VectorXd>();
                     class_list.reserve(static_cast<size_t>(values.size()));
                     for (int index = 0; index < values.size(); ++index) {
                         class_list.push_back(static_cast<int>(std::lround(values(index))));
                     }
                 }
                 self.partial_fit(X, y, class_list);
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("classes") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::OneVsOneClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::meta::OneVsOneClassifier::predict_proba)
        .def("decision_function", &ingenuityml::meta::OneVsOneClassifier::decision_function)
        .def("get_params", &ingenuityml::meta::OneVsOneClassifier::get_params)
        .def("set_params", &ingenuityml::meta::OneVsOneClassifier::set_params)
        .def("classes", &ingenuityml::meta::OneVsOneClassifier::classes)
        .def("is_fitted", &ingenuityml::meta::OneVsOneClassifier::is_fitted);

    py::class_<ingenuityml::meta::OutputCodeClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(meta_module, "OutputCodeClassifier")
        .def(py::init([classifier_factory_from_py](py::function factory, int code_size, int random_state) {
            return new ingenuityml::meta::OutputCodeClassifier(classifier_factory_from_py(factory), code_size, random_state);
        }), py::arg("estimator_factory"), py::arg("code_size") = 0, py::arg("random_state") = -1)
        .def("fit", &fit_with_sample_weight<ingenuityml::meta::OutputCodeClassifier>, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::OutputCodeClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::meta::OutputCodeClassifier::predict_proba)
        .def("decision_function", &ingenuityml::meta::OutputCodeClassifier::decision_function)
        .def("get_params", &ingenuityml::meta::OutputCodeClassifier::get_params)
        .def("set_params", &ingenuityml::meta::OutputCodeClassifier::set_params)
        .def("classes", &ingenuityml::meta::OutputCodeClassifier::classes)
        .def("code_book", &ingenuityml::meta::OutputCodeClassifier::code_book)
        .def("is_fitted", &ingenuityml::meta::OutputCodeClassifier::is_fitted);

    py::class_<ingenuityml::meta::MultiOutputClassifier, ingenuityml::Estimator>(meta_module, "MultiOutputClassifier")
        .def(py::init([classifier_from_estimator](py::object estimator) {
            return new ingenuityml::meta::MultiOutputClassifier(classifier_from_estimator(estimator));
        }), py::arg("estimator"))
        .def("fit", [](ingenuityml::meta::MultiOutputClassifier& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::MatrixXd& y, py::object sample_weight, py::kwargs fit_params) -> ingenuityml::meta::MultiOutputClassifier& {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to MultiOutputClassifier.fit is only supported if enable_metadata_routing=True");
                 }
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [](ingenuityml::meta::MultiOutputClassifier& self, const ingenuityml::MatrixXd& X,
                               const ingenuityml::MatrixXd& y, py::object classes, py::object sample_weight) -> ingenuityml::meta::MultiOutputClassifier& {
                 std::vector<std::vector<int>> class_lists;
                 if (!classes.is_none()) {
                     for (auto item : classes.cast<py::list>()) {
                         class_lists.push_back(item.cast<std::vector<int>>());
                     }
                 }
                 if (sample_weight.is_none()) {
                     self.partial_fit(X, y, ingenuityml::VectorXd(), class_lists);
                 } else {
                     self.partial_fit(X, y, sample_weight.cast<ingenuityml::VectorXd>(), class_lists);
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("classes") = py::none(), py::arg("sample_weight") = py::none(),
                py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::MultiOutputClassifier::predict)
        .def("predict_proba", &ingenuityml::meta::MultiOutputClassifier::predict_proba)
        .def("get_params", &ingenuityml::meta::MultiOutputClassifier::get_params)
        .def("set_params", &ingenuityml::meta::MultiOutputClassifier::set_params)
        .def("n_outputs", &ingenuityml::meta::MultiOutputClassifier::n_outputs)
        .def("is_fitted", &ingenuityml::meta::MultiOutputClassifier::is_fitted);

    py::class_<ingenuityml::meta::MultiOutputRegressor, ingenuityml::Estimator>(meta_module, "MultiOutputRegressor")
        .def(py::init([regressor_from_estimator](py::object estimator) {
            return new ingenuityml::meta::MultiOutputRegressor(regressor_from_estimator(estimator));
        }), py::arg("estimator"))
        .def("fit", [](ingenuityml::meta::MultiOutputRegressor& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::MatrixXd& y, py::object sample_weight, py::kwargs fit_params) -> ingenuityml::meta::MultiOutputRegressor& {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to MultiOutputRegressor.fit is only supported if enable_metadata_routing=True");
                 }
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::MultiOutputRegressor::predict)
        .def("get_params", &ingenuityml::meta::MultiOutputRegressor::get_params)
        .def("set_params", &ingenuityml::meta::MultiOutputRegressor::set_params)
        .def("n_outputs", &ingenuityml::meta::MultiOutputRegressor::n_outputs)
        .def("is_fitted", &ingenuityml::meta::MultiOutputRegressor::is_fitted);

    py::class_<ingenuityml::meta::ClassifierChain, ingenuityml::Estimator>(meta_module, "ClassifierChain")
        .def(py::init([classifier_from_estimator](py::object estimator, py::object order, py::object cv,
                                                   const std::string& chain_method, int random_state) {
            bool random_order = false;
            std::vector<int> order_values;
            if (!order.is_none()) {
                if (py::isinstance<py::str>(order)) {
                    if (order.cast<std::string>() != "random") {
                        throw std::invalid_argument("order must be None, 'random', or a permutation");
                    }
                    random_order = true;
                } else {
                    order_values = order.cast<std::vector<int>>();
                }
            }
            int folds = 0;
            if (!cv.is_none()) {
                folds = cv.cast<int>();
            }
            return new ingenuityml::meta::ClassifierChain(classifier_from_estimator(estimator), order_values, folds,
                                                          random_state, chain_method, ingenuityml::Params{}, random_order);
        }), py::arg("estimator"), py::arg("order") = py::none(), py::arg("cv") = py::none(),
           py::arg("chain_method") = "predict", py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::meta::ClassifierChain& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::MatrixXd& y, py::object sample_weight, py::kwargs fit_params) -> ingenuityml::meta::ClassifierChain& {
                 if (fit_params.size() != 0 || !sample_weight.is_none()) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to ClassifierChain.fit is only supported if enable_metadata_routing=True");
                 }
                 self.fit(X, y);
                 return self;
             }, py::arg("X"), py::arg("Y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::ClassifierChain::predict)
        .def("predict_proba", &ingenuityml::meta::ClassifierChain::predict_proba)
        .def("predict_log_proba", [](const ingenuityml::meta::ClassifierChain& self, const ingenuityml::MatrixXd& X) {
                 const std::vector<ingenuityml::MatrixXd> probabilities = self.predict_proba(X);
                 ingenuityml::MatrixXd logged(X.rows(), static_cast<int>(probabilities.size()));
                 for (size_t output = 0; output < probabilities.size(); ++output) {
                     if (probabilities[output].cols() < 2) {
                         throw std::runtime_error("predict_log_proba needs a binary predict_proba");
                     }
                     for (int row = 0; row < X.rows(); ++row) {
                         logged(row, static_cast<int>(output)) = std::log(std::max(probabilities[output](row, 1), 1e-300));
                     }
                 }
                 return logged;
             })
        .def("decision_function", &ingenuityml::meta::ClassifierChain::decision_function)
        .def("get_params", &ingenuityml::meta::ClassifierChain::get_params)
        .def("set_params", &ingenuityml::meta::ClassifierChain::set_params)
        .def("order", &ingenuityml::meta::ClassifierChain::order)
        .def("is_fitted", &ingenuityml::meta::ClassifierChain::is_fitted);

    py::class_<ingenuityml::meta::RegressorChain, ingenuityml::Estimator>(meta_module, "RegressorChain")
        .def(py::init([regressor_from_estimator](py::object estimator, py::object order, py::object cv, int random_state) {
            bool random_order = false;
            std::vector<int> order_values;
            if (!order.is_none()) {
                if (py::isinstance<py::str>(order)) {
                    if (order.cast<std::string>() != "random") {
                        throw std::invalid_argument("order must be None, 'random', or a permutation");
                    }
                    random_order = true;
                } else {
                    order_values = order.cast<std::vector<int>>();
                }
            }
            int folds = 0;
            if (!cv.is_none()) {
                folds = cv.cast<int>();
            }
            return new ingenuityml::meta::RegressorChain(regressor_from_estimator(estimator), order_values, folds,
                                                         random_state, ingenuityml::Params{}, random_order);
        }), py::arg("estimator"), py::arg("order") = py::none(), py::arg("cv") = py::none(), py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::meta::RegressorChain& self, const ingenuityml::MatrixXd& X,
                       const ingenuityml::MatrixXd& y, py::object sample_weight, py::kwargs fit_params) -> ingenuityml::meta::RegressorChain& {
                 if (fit_params.size() != 0) {
                     throw std::invalid_argument(
                         "Passing extra keyword arguments to RegressorChain.fit is only supported if enable_metadata_routing=True");
                 }
                 if (sample_weight.is_none()) {
                     self.fit(X, y);
                 } else {
                     self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
                 }
                 return self;
             }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::meta::RegressorChain::predict)
        .def("get_params", &ingenuityml::meta::RegressorChain::get_params)
        .def("set_params", &ingenuityml::meta::RegressorChain::set_params)
        .def("order", &ingenuityml::meta::RegressorChain::order)
        .def("is_fitted", &ingenuityml::meta::RegressorChain::is_fitted);

    // Mixture module
    py::module_ mixture_module = m.def_submodule("mixture", "Mixture models");
    
    // Helper lambda for optional y parameter in GaussianMixture
    auto gaussian_mixture_fit = [](ingenuityml::mixture::GaussianMixture& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::mixture::GaussianMixture& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    
    py::class_<ingenuityml::mixture::GaussianMixture, ingenuityml::Estimator>(mixture_module, "GaussianMixture")
        .def(py::init<int, int, double, int, const std::string&, double, int, const std::string&, bool,
                      const ingenuityml::VectorXd&, bool, const ingenuityml::MatrixXd&, bool, const ingenuityml::MatrixXd&, bool>(),
             py::arg("n_components") = 1, py::arg("max_iter") = 100, py::arg("tol") = 1e-3, py::arg("random_state") = -1,
             py::arg("covariance_type") = "full", py::arg("reg_covar") = 1e-6, py::arg("n_init") = 1,
             py::arg("init_params") = "kmeans", py::arg("has_weights_init") = false,
             py::arg("weights_init") = ingenuityml::VectorXd(), py::arg("has_means_init") = false,
             py::arg("means_init") = ingenuityml::MatrixXd(), py::arg("has_precisions_init") = false,
             py::arg("precisions_init") = ingenuityml::MatrixXd(), py::arg("warm_start") = false)
        .def("fit", gaussian_mixture_fit, py::arg("X"), py::arg("y") = py::none())
        .def("predict", &ingenuityml::mixture::GaussianMixture::predict)
        .def("predict_proba", &ingenuityml::mixture::GaussianMixture::predict_proba)
        .def("score_samples", &ingenuityml::mixture::GaussianMixture::score_samples)
        .def("means", &ingenuityml::mixture::GaussianMixture::means)
        .def("covariances", &ingenuityml::mixture::GaussianMixture::covariances)
        .def("weights", &ingenuityml::mixture::GaussianMixture::weights);

    py::class_<ingenuityml::mixture::BayesianGaussianMixture, ingenuityml::Estimator>(mixture_module, "BayesianGaussianMixture")
        .def(py::init<int, int, double, double, int>(),
             py::arg("n_components") = 1, py::arg("max_iter") = 100,
             py::arg("tol") = 1e-3, py::arg("weight_concentration_prior") = 1.0,
             py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::mixture::BayesianGaussianMixture& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::mixture::BayesianGaussianMixture& {
            ingenuityml::VectorXd y_vec = y_py.is_none() ? ingenuityml::VectorXd() : y_py.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::mixture::BayesianGaussianMixture&>(self.fit(X, y_vec));
        }, py::arg("X"), py::arg("y") = py::none())
        .def("predict", &ingenuityml::mixture::BayesianGaussianMixture::predict)
        .def("predict_proba", &ingenuityml::mixture::BayesianGaussianMixture::predict_proba)
        .def("score_samples", &ingenuityml::mixture::BayesianGaussianMixture::score_samples)
        .def("means", &ingenuityml::mixture::BayesianGaussianMixture::means)
        .def("covariances", &ingenuityml::mixture::BayesianGaussianMixture::covariances)
        .def("weights", &ingenuityml::mixture::BayesianGaussianMixture::weights)
        .def("get_params", &ingenuityml::mixture::BayesianGaussianMixture::get_params)
        .def("set_params", &ingenuityml::mixture::BayesianGaussianMixture::set_params)
        .def("is_fitted", &ingenuityml::mixture::BayesianGaussianMixture::is_fitted);

    // Manifold Learning
    py::module_ manifold_module = m.def_submodule("manifold", "Manifold learning algorithms");
    py::class_<ingenuityml::manifold::MDS, ingenuityml::Estimator, ingenuityml::Transformer>(manifold_module, "MDS")
        .def(py::init<int>(), py::arg("n_components") = 2)
        .def("fit", &ingenuityml::manifold::MDS::fit)
        .def("transform", &ingenuityml::manifold::MDS::transform)
        .def("inverse_transform", &ingenuityml::manifold::MDS::inverse_transform)
        .def("fit_transform", &ingenuityml::manifold::MDS::fit_transform)
        .def("get_params", &ingenuityml::manifold::MDS::get_params)
        .def("set_params", &ingenuityml::manifold::MDS::set_params)
        .def("is_fitted", &ingenuityml::manifold::MDS::is_fitted)
        .def("embedding", &ingenuityml::manifold::MDS::embedding);

    py::class_<ingenuityml::manifold::ClassicalMDS, ingenuityml::Estimator, ingenuityml::Transformer>(manifold_module, "ClassicalMDS")
        .def(py::init([](int n_components, const std::string& metric, py::object metric_params) {
                 std::map<std::string, double> params;
                 if (!metric_params.is_none()) {
                     params = metric_params.cast<std::map<std::string, double>>();
                 }
                 return ingenuityml::manifold::ClassicalMDS(n_components, metric, params);
             }),
             py::arg("n_components") = 2, py::arg("metric") = "euclidean", py::arg("metric_params") = py::none())
        .def("fit", &ingenuityml::manifold::ClassicalMDS::fit)
        .def("transform", &ingenuityml::manifold::ClassicalMDS::transform)
        .def("fit_transform", &ingenuityml::manifold::ClassicalMDS::fit_transform)
        .def("embedding", &ingenuityml::manifold::ClassicalMDS::embedding)
        .def("eigenvalues", &ingenuityml::manifold::ClassicalMDS::eigenvalues)
        .def("is_fitted", &ingenuityml::manifold::ClassicalMDS::is_fitted);

    py::class_<ingenuityml::manifold::Isomap, ingenuityml::Estimator, ingenuityml::Transformer>(manifold_module, "Isomap")
        .def(py::init<int, int>(), py::arg("n_components") = 2, py::arg("n_neighbors") = 5)
        .def("fit", &ingenuityml::manifold::Isomap::fit)
        .def("transform", &ingenuityml::manifold::Isomap::transform)
        .def("inverse_transform", &ingenuityml::manifold::Isomap::inverse_transform)
        .def("fit_transform", &ingenuityml::manifold::Isomap::fit_transform)
        .def("get_params", &ingenuityml::manifold::Isomap::get_params)
        .def("set_params", &ingenuityml::manifold::Isomap::set_params)
        .def("is_fitted", &ingenuityml::manifold::Isomap::is_fitted)
        .def("embedding", &ingenuityml::manifold::Isomap::embedding);

    py::class_<ingenuityml::manifold::LocallyLinearEmbedding, ingenuityml::Estimator, ingenuityml::Transformer>(manifold_module, "LocallyLinearEmbedding")
        .def(py::init<int, int>(), py::arg("n_components") = 2, py::arg("n_neighbors") = 5)
        .def("fit", &ingenuityml::manifold::LocallyLinearEmbedding::fit)
        .def("transform", &ingenuityml::manifold::LocallyLinearEmbedding::transform)
        .def("inverse_transform", &ingenuityml::manifold::LocallyLinearEmbedding::inverse_transform)
        .def("fit_transform", &ingenuityml::manifold::LocallyLinearEmbedding::fit_transform)
        .def("get_params", &ingenuityml::manifold::LocallyLinearEmbedding::get_params)
        .def("set_params", &ingenuityml::manifold::LocallyLinearEmbedding::set_params)
        .def("is_fitted", &ingenuityml::manifold::LocallyLinearEmbedding::is_fitted)
        .def("embedding", &ingenuityml::manifold::LocallyLinearEmbedding::embedding);

    py::class_<ingenuityml::manifold::SpectralEmbedding, ingenuityml::Estimator, ingenuityml::Transformer>(manifold_module, "SpectralEmbedding")
        .def(py::init<int, int, const std::string&, double>(),
             py::arg("n_components") = 2, py::arg("n_neighbors") = 5,
             py::arg("affinity") = "nearest_neighbors", py::arg("gamma") = -1.0)
        .def("fit", &ingenuityml::manifold::SpectralEmbedding::fit)
        .def("transform", &ingenuityml::manifold::SpectralEmbedding::transform)
        .def("inverse_transform", &ingenuityml::manifold::SpectralEmbedding::inverse_transform)
        .def("fit_transform", &ingenuityml::manifold::SpectralEmbedding::fit_transform)
        .def("get_params", &ingenuityml::manifold::SpectralEmbedding::get_params)
        .def("set_params", &ingenuityml::manifold::SpectralEmbedding::set_params)
        .def("is_fitted", &ingenuityml::manifold::SpectralEmbedding::is_fitted)
        .def("embedding", &ingenuityml::manifold::SpectralEmbedding::embedding);
    
    // Semi-supervised module
    py::module_ semi_supervised_module = m.def_submodule("semi_supervised", "Semi-supervised learning");
    
    py::class_<ingenuityml::semi_supervised::LabelPropagation, ingenuityml::Estimator, ingenuityml::Classifier>(semi_supervised_module, "LabelPropagation")
        .def(py::init<double, int, double, const std::string&, int>(), 
             py::arg("gamma") = 20.0, py::arg("max_iter") = 30, 
             py::arg("tol") = 1e-3, py::arg("kernel") = "rbf", py::arg("n_neighbors") = 7)
        .def("fit", &ingenuityml::semi_supervised::LabelPropagation::fit)
        .def("predict", &ingenuityml::semi_supervised::LabelPropagation::predict_classes)
        .def("predict_proba", &ingenuityml::semi_supervised::LabelPropagation::predict_proba)
        .def("classes", &ingenuityml::semi_supervised::LabelPropagation::classes);
    
    py::class_<ingenuityml::semi_supervised::LabelSpreading, ingenuityml::Estimator, ingenuityml::Classifier>(semi_supervised_module, "LabelSpreading")
        .def(py::init<double, double, int, double, const std::string&, int>(), 
             py::arg("alpha") = 0.2, py::arg("gamma") = 20.0, py::arg("max_iter") = 30, 
             py::arg("tol") = 1e-3, py::arg("kernel") = "rbf", py::arg("n_neighbors") = 7)
        .def("fit", &ingenuityml::semi_supervised::LabelSpreading::fit)
        .def("predict", &ingenuityml::semi_supervised::LabelSpreading::predict_classes)
        .def("predict_proba", &ingenuityml::semi_supervised::LabelSpreading::predict_proba)
        .def("classes", &ingenuityml::semi_supervised::LabelSpreading::classes);

    py::class_<ingenuityml::semi_supervised::SelfTrainingClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(semi_supervised_module, "SelfTrainingClassifier")
        .def(py::init<int, double, int>(),
             py::arg("n_neighbors") = 5, py::arg("threshold") = 0.75, py::arg("max_iter") = 10)
        .def("fit", &ingenuityml::semi_supervised::SelfTrainingClassifier::fit)
        .def("predict", &ingenuityml::semi_supervised::SelfTrainingClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::semi_supervised::SelfTrainingClassifier::predict_proba)
        .def("decision_function", &ingenuityml::semi_supervised::SelfTrainingClassifier::decision_function)
        .def("get_params", &ingenuityml::semi_supervised::SelfTrainingClassifier::get_params)
        .def("set_params", &ingenuityml::semi_supervised::SelfTrainingClassifier::set_params)
        .def("is_fitted", &ingenuityml::semi_supervised::SelfTrainingClassifier::is_fitted)
        .def("classes", &ingenuityml::semi_supervised::SelfTrainingClassifier::classes);
    
    // Additional preprocessing utilities
    // Helper lambda for optional y parameter in MaxAbsScaler
    auto maxabs_scaler_fit = [](ingenuityml::preprocessing::MaxAbsScaler& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::preprocessing::MaxAbsScaler& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto maxabs_scaler_fit_transform = [](ingenuityml::preprocessing::MaxAbsScaler& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        return self.fit_transform(X, y);
    };
    
    py::class_<ingenuityml::preprocessing::MaxAbsScaler, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "MaxAbsScaler")
        .def(py::init<bool>(), py::arg("clip") = false)
        .def("fit", maxabs_scaler_fit, py::arg("X"), py::arg("y") = py::none())
        .def("partial_fit", [](ingenuityml::preprocessing::MaxAbsScaler& self, const ingenuityml::MatrixXd& X, py::object y_py) -> ingenuityml::preprocessing::MaxAbsScaler& {
            ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
            self.partial_fit(X, y);
            return self;
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("transform", &ingenuityml::preprocessing::MaxAbsScaler::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::MaxAbsScaler::inverse_transform)
        .def("fit_transform", maxabs_scaler_fit_transform, py::arg("X"), py::arg("y") = py::none())
        .def("max_abs", &ingenuityml::preprocessing::MaxAbsScaler::max_abs);
    
    // Helper lambda for optional y parameter in Binarizer
    auto binarizer_fit = [](ingenuityml::preprocessing::Binarizer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) -> ingenuityml::preprocessing::Binarizer& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        self.fit(X, y);
        return self;
    };
    auto binarizer_fit_transform = [](ingenuityml::preprocessing::Binarizer& self, const ingenuityml::MatrixXd& X, py::object y_py = py::none()) {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        return self.fit_transform(X, y);
    };
    
    py::class_<ingenuityml::preprocessing::Binarizer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "Binarizer")
        .def(py::init<double>(), py::arg("threshold") = 0.0)
        .def("fit", binarizer_fit, py::arg("X"), py::arg("y") = py::none())
        .def("transform", &ingenuityml::preprocessing::Binarizer::transform)
        .def("fit_transform", binarizer_fit_transform, py::arg("X"), py::arg("y") = py::none());

    py::class_<ingenuityml::preprocessing::LabelBinarizer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "LabelBinarizer")
        .def(py::init<int, int, bool>(), py::arg("neg_label") = 0, py::arg("pos_label") = 1, py::arg("sparse_output") = false)
        .def("fit", &ingenuityml::preprocessing::LabelBinarizer::fit)
        .def("transform", [](const ingenuityml::preprocessing::LabelBinarizer& self, const ingenuityml::MatrixXd& X) {
            ingenuityml::MatrixXd encoded = self.transform(X);
            if (!self.sparse_output()) {
                return py::cast(encoded);
            }
            return py::module_::import("scipy.sparse").attr("csr_matrix")(py::cast(encoded));
        })
        .def("inverse_transform", &ingenuityml::preprocessing::LabelBinarizer::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::LabelBinarizer::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::LabelBinarizer::get_params)
        .def("set_params", &ingenuityml::preprocessing::LabelBinarizer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::LabelBinarizer::is_fitted)
        .def("classes", &ingenuityml::preprocessing::LabelBinarizer::classes);

    py::class_<ingenuityml::preprocessing::MultiLabelBinarizer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "MultiLabelBinarizer")
        .def(py::init([](py::object classes, bool sparse_output) {
                 std::vector<double> labels;
                 if (!classes.is_none()) {
                     labels = classes.cast<std::vector<double>>();
                 }
                 return ingenuityml::preprocessing::MultiLabelBinarizer(labels, sparse_output);
             }),
             py::arg("classes") = py::none(), py::arg("sparse_output") = false)
        .def("fit", &ingenuityml::preprocessing::MultiLabelBinarizer::fit)
        .def("transform", [](const ingenuityml::preprocessing::MultiLabelBinarizer& self, const ingenuityml::MatrixXd& X) {
            ingenuityml::MatrixXd encoded = self.transform(X);
            if (!self.sparse_output()) {
                return py::cast(encoded);
            }
            return py::module_::import("scipy.sparse").attr("csr_matrix")(py::cast(encoded));
        })
        .def("inverse_transform", &ingenuityml::preprocessing::MultiLabelBinarizer::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::MultiLabelBinarizer::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::MultiLabelBinarizer::get_params)
        .def("set_params", &ingenuityml::preprocessing::MultiLabelBinarizer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::MultiLabelBinarizer::is_fitted)
        .def("classes", &ingenuityml::preprocessing::MultiLabelBinarizer::classes);

    py::class_<ingenuityml::preprocessing::KBinsDiscretizer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "KBinsDiscretizer")
        .def(py::init([](py::object n_bins, const std::string& encode, const std::string& strategy, const std::string& quantile_method, py::object subsample, int random_state) {
            int bins = 5;
            std::vector<int> per_feature;
            if (py::isinstance<py::int_>(n_bins)) {
                bins = n_bins.cast<int>();
            } else {
                per_feature = n_bins.cast<std::vector<int>>();
                if (!per_feature.empty()) {
                    bins = per_feature.front();
                }
            }
            const int subsample_rows = subsample.is_none() ? -1 : subsample.cast<int>();
            return ingenuityml::preprocessing::KBinsDiscretizer(
                bins, encode, strategy, quantile_method, subsample_rows, random_state, per_feature);
        }), py::arg("n_bins") = 5, py::arg("encode") = "onehot", py::arg("strategy") = "quantile",
            py::arg("quantile_method") = "averaged_inverted_cdf", py::arg("subsample") = 200000, py::arg("random_state") = -1)
        .def("fit", [](ingenuityml::preprocessing::KBinsDiscretizer& self, const ingenuityml::MatrixXd& X, py::object y, py::object sample_weight) -> ingenuityml::preprocessing::KBinsDiscretizer& {
            ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : y.cast<ingenuityml::VectorXd>();
            if (sample_weight.is_none()) {
                self.fit(X, target);
            } else {
                self.fit(X, target, sample_weight.cast<ingenuityml::VectorXd>(), true);
            }
            return self;
        }, py::arg("X"), py::arg("y") = py::none(), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("bin_edges", [](const ingenuityml::preprocessing::KBinsDiscretizer& self) {
            py::list edges;
            for (const auto& edge : self.bin_edges()) {
                edges.append(edge);
            }
            return edges;
        })
        .def("transform", &ingenuityml::preprocessing::KBinsDiscretizer::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::KBinsDiscretizer::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::KBinsDiscretizer::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::KBinsDiscretizer::get_params)
        .def("set_params", &ingenuityml::preprocessing::KBinsDiscretizer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::KBinsDiscretizer::is_fitted)
        .def("output_dim", &ingenuityml::preprocessing::KBinsDiscretizer::output_dim);

    py::class_<ingenuityml::preprocessing::QuantileTransformer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "QuantileTransformer")
        .def(py::init([](int n_quantiles, const std::string& output_distribution, int random_state, py::object subsample,
                         bool ignore_implicit_zeros) {
                 int subsample_rows = -1;
                 if (!subsample.is_none()) {
                     subsample_rows = subsample.cast<int>();
                 }
                 return ingenuityml::preprocessing::QuantileTransformer(
                     n_quantiles, output_distribution, random_state, subsample_rows, ignore_implicit_zeros);
             }),
             py::arg("n_quantiles") = 1000, py::arg("output_distribution") = "uniform",
             py::arg("random_state") = -1, py::arg("subsample") = 10000,
             py::arg("ignore_implicit_zeros") = false)
        .def("fit", &ingenuityml::preprocessing::QuantileTransformer::fit)
        .def("transform", &ingenuityml::preprocessing::QuantileTransformer::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::QuantileTransformer::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::QuantileTransformer::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::QuantileTransformer::get_params)
        .def("set_params", &ingenuityml::preprocessing::QuantileTransformer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::QuantileTransformer::is_fitted);

    py::class_<ingenuityml::preprocessing::PowerTransformer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "PowerTransformer")
        .def(py::init<const std::string&, bool>(), py::arg("method") = "yeo-johnson", py::arg("standardize") = true)
        .def("fit", &ingenuityml::preprocessing::PowerTransformer::fit)
        .def("transform", &ingenuityml::preprocessing::PowerTransformer::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::PowerTransformer::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::PowerTransformer::fit_transform)
        .def("get_params", &ingenuityml::preprocessing::PowerTransformer::get_params)
        .def("set_params", &ingenuityml::preprocessing::PowerTransformer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::PowerTransformer::is_fitted)
        .def("lambdas", &ingenuityml::preprocessing::PowerTransformer::lambdas);

    py::class_<ingenuityml::preprocessing::FunctionTransformer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "FunctionTransformer")
        .def(py::init([](py::object func, py::object inverse_func, bool validate, bool accept_sparse, bool check_inverse,
                         py::object feature_names_out, py::object kw_args, py::object inv_kw_args) {
                 auto callable = [](const py::object& value) {
                     return !value.is_none() && !py::isinstance<py::str>(value) && py::hasattr(value, "__call__");
                 };
                 const bool func_callable = callable(func);
                 const bool inverse_callable = callable(inverse_func);
                 std::string func_name = "identity";
                 if (py::isinstance<py::str>(func)) {
                     func_name = func.cast<std::string>();
                 } else if (!func.is_none() && !func_callable) {
                     throw std::invalid_argument("func must be a string, a callable, or None");
                 }
                 std::string inverse_name = "identity";
                 if (inverse_func.is_none()) {
                     inverse_name = "none";
                 } else if (py::isinstance<py::str>(inverse_func)) {
                     inverse_name = inverse_func.cast<std::string>();
                 } else if (!inverse_callable) {
                     throw std::invalid_argument("inverse_func must be a string, a callable, or None");
                 }
                 std::string names_mode;
                 const bool names_callable = callable(feature_names_out);
                 if (py::isinstance<py::str>(feature_names_out)) {
                     names_mode = feature_names_out.cast<std::string>();
                 } else if (!feature_names_out.is_none() && !names_callable) {
                     throw std::invalid_argument("feature_names_out must be None, 'one-to-one', or a callable");
                 }
                 auto* transformer = new ingenuityml::preprocessing::FunctionTransformer(
                     func_name, inverse_name, validate, accept_sparse, check_inverse, names_mode);
                 auto as_dict = [](const py::object& value) {
                     return value.is_none() ? py::dict() : py::reinterpret_borrow<py::dict>(value);
                 };
                 if (func_callable) {
                     py::dict forward = as_dict(kw_args);
                     transformer->set_func([func, forward](const ingenuityml::MatrixXd& X,
                                                           const ingenuityml::preprocessing::FunctionTransformer::KwArgs&) {
                         py::object result = py::reinterpret_steal<py::object>(
                             PyObject_Call(func.ptr(), py::make_tuple(X).ptr(), forward.ptr()));
                         if (!result) {
                             throw py::error_already_set();
                         }
                         return result.cast<ingenuityml::MatrixXd>();
                     });
                 }
                 if (inverse_callable) {
                     py::dict backward = as_dict(inv_kw_args);
                     transformer->set_inverse_func(
                         [inverse_func, backward](const ingenuityml::MatrixXd& X,
                                                  const ingenuityml::preprocessing::FunctionTransformer::KwArgs&) {
                             py::object result = py::reinterpret_steal<py::object>(
                                 PyObject_Call(inverse_func.ptr(), py::make_tuple(X).ptr(), backward.ptr()));
                             if (!result) {
                                 throw py::error_already_set();
                             }
                             return result.cast<ingenuityml::MatrixXd>();
                         });
                 }
                 if (names_callable) {
                     transformer->set_feature_names_out_fn([feature_names_out, transformer](const std::vector<std::string>& names) {
                         py::object py_self = py::cast(transformer, py::return_value_policy::reference);
                         return feature_names_out(py_self, names).cast<std::vector<std::string>>();
                     });
                 }
                 return transformer;
             }),
             py::arg("func") = py::none(), py::arg("inverse_func") = "identity", py::arg("validate") = true,
             py::arg("accept_sparse") = false, py::arg("check_inverse") = true,
             py::arg("feature_names_out") = py::none(), py::arg("kw_args") = py::none(),
             py::arg("inv_kw_args") = py::none())
        .def("fit", &ingenuityml::preprocessing::FunctionTransformer::fit)
        .def("transform", &ingenuityml::preprocessing::FunctionTransformer::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::FunctionTransformer::inverse_transform)
        .def("fit_transform", &ingenuityml::preprocessing::FunctionTransformer::fit_transform)
        .def("get_feature_names_out", &ingenuityml::preprocessing::FunctionTransformer::get_feature_names_out,
             py::arg("input_features") = std::vector<std::string>{})
        .def("get_params", &ingenuityml::preprocessing::FunctionTransformer::get_params)
        .def("set_params", &ingenuityml::preprocessing::FunctionTransformer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::FunctionTransformer::is_fitted);

    py::class_<ingenuityml::preprocessing::SplineTransformer, ingenuityml::Estimator, ingenuityml::Transformer>(preprocessing_module, "SplineTransformer")
        .def(py::init([](int n_knots, int degree, bool include_bias, py::object knots, const std::string& extrapolation,
                         const std::string& order, const std::string& handle_missing, bool sparse_output) {
            if (py::isinstance<py::str>(knots)) {
                return new ingenuityml::preprocessing::SplineTransformer(
                    n_knots, degree, include_bias, knots.cast<std::string>(), extrapolation, order, handle_missing,
                    sparse_output);
            }
            return new ingenuityml::preprocessing::SplineTransformer(
                n_knots, degree, include_bias, knots.cast<ingenuityml::MatrixXd>(), extrapolation, order,
                handle_missing, sparse_output);
        }), py::arg("n_knots") = 5, py::arg("degree") = 3, py::arg("include_bias") = true, py::arg("knots") = "uniform",
             py::arg("extrapolation") = "constant", py::arg("order") = "C", py::arg("handle_missing") = "error",
             py::arg("sparse_output") = false)
        .def("fit", [](ingenuityml::preprocessing::SplineTransformer& self, const ingenuityml::MatrixXd& X, py::object y,
                       py::object sample_weight) -> ingenuityml::Estimator& {
                 ingenuityml::VectorXd target = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
                 if (sample_weight.is_none()) {
                     return self.fit(X, target);
                 }
                 return self.fit(X, target, sample_weight.cast<ingenuityml::VectorXd>());
             }, py::arg("X"), py::arg("y") = py::none(), py::arg("sample_weight") = py::none(),
             py::return_value_policy::reference)
        .def("transform", &ingenuityml::preprocessing::SplineTransformer::transform)
        .def("inverse_transform", &ingenuityml::preprocessing::SplineTransformer::inverse_transform)
        .def("fit_transform", static_cast<ingenuityml::MatrixXd (ingenuityml::preprocessing::SplineTransformer::*)(const ingenuityml::MatrixXd&, const ingenuityml::VectorXd&)>(&ingenuityml::preprocessing::SplineTransformer::fit_transform))
        .def("get_params", &ingenuityml::preprocessing::SplineTransformer::get_params)
        .def("set_params", &ingenuityml::preprocessing::SplineTransformer::set_params)
        .def("is_fitted", &ingenuityml::preprocessing::SplineTransformer::is_fitted)
        .def("output_dim", &ingenuityml::preprocessing::SplineTransformer::output_dim);
    
    // Additional clustering methods
    py::class_<ingenuityml::cluster::SpectralClustering, ingenuityml::Estimator>(cluster_module, "SpectralClustering")
        .def(py::init([](int n_clusters, const std::string& affinity, double gamma, int n_neighbors, int random_state,
                         const std::string& eigen_solver, int n_components, int n_init, double eigen_tol,
                         const std::string& assign_labels, double degree, double coef0, py::object kernel_params) {
                 double kernel_gamma = std::numeric_limits<double>::quiet_NaN();
                 if (!kernel_params.is_none()) {
                     py::dict params = kernel_params.cast<py::dict>();
                     if (params.contains("gamma")) kernel_gamma = params["gamma"].cast<double>();
                 }
                 return ingenuityml::cluster::SpectralClustering(
                     n_clusters, affinity, gamma, n_neighbors, random_state, eigen_solver, n_components, n_init,
                     eigen_tol, assign_labels, degree, coef0, kernel_gamma);
             }),
             py::arg("n_clusters") = 8, py::arg("affinity") = "rbf", py::arg("gamma") = 1.0,
             py::arg("n_neighbors") = 10, py::arg("random_state") = -1, py::arg("eigen_solver") = "",
             py::arg("n_components") = -1, py::arg("n_init") = 10, py::arg("eigen_tol") = -1.0,
             py::arg("assign_labels") = "kmeans", py::arg("degree") = 3.0, py::arg("coef0") = 1.0,
             py::arg("kernel_params") = py::none())
        .def("fit", &ingenuityml::cluster::SpectralClustering::fit)
        .def("fit_predict", &ingenuityml::cluster::SpectralClustering::fit_predict)
        .def("labels", &ingenuityml::cluster::SpectralClustering::labels)
        .def("embedding", &ingenuityml::cluster::SpectralClustering::embedding);
    
    // Helper lambda for optional y parameter in MiniBatchKMeans
    auto minibatch_kmeans_fit = [](ingenuityml::cluster::MiniBatchKMeans& self, const ingenuityml::MatrixXd& X,
                                   py::object y_py, py::object sample_weight) -> ingenuityml::Estimator& {
        ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
        if (sample_weight.is_none()) return self.fit(X, y);
        return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
    };
    
    py::class_<ingenuityml::cluster::MiniBatchKMeans, ingenuityml::Estimator>(cluster_module, "MiniBatchKMeans")
        .def(py::init<int, int, double, int, int, int, double, std::string, bool, int, int, const ingenuityml::VectorXd&>(),
             py::arg("n_clusters") = 8, py::arg("max_iter") = 100,
             py::arg("tol") = 0.0, py::arg("batch_size") = 1024, py::arg("random_state") = -1,
             py::arg("max_no_improvement") = 10, py::arg("reassignment_ratio") = 0.01,
             py::arg("init") = "k-means++", py::arg("compute_labels") = true, py::arg("init_size") = -1,
             py::arg("n_init") = -1, py::arg("sample_weight") = ingenuityml::VectorXd())
        .def("fit", minibatch_kmeans_fit, py::arg("X"), py::arg("y") = py::none(),
             py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [](ingenuityml::cluster::MiniBatchKMeans& self, const ingenuityml::MatrixXd& X, py::object y_py) -> ingenuityml::Estimator& {
            ingenuityml::VectorXd y = y_py.is_none() ? ingenuityml::VectorXd::Zero(X.rows()) : py::cast<ingenuityml::VectorXd>(y_py);
            return self.partial_fit(X, y);
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("fit_predict", &ingenuityml::cluster::MiniBatchKMeans::fit_predict)
        .def("predict", &ingenuityml::cluster::MiniBatchKMeans::predict)
        .def("cluster_centers", &ingenuityml::cluster::MiniBatchKMeans::cluster_centers)
        .def("labels", &ingenuityml::cluster::MiniBatchKMeans::labels);

    py::class_<ingenuityml::cluster::MeanShift, ingenuityml::Estimator>(cluster_module, "MeanShift")
        .def(py::init<double, const std::vector<ingenuityml::VectorXd>&, bool, int, bool, int>(), 
             py::arg("bandwidth") = -1.0, py::arg("seeds") = std::vector<ingenuityml::VectorXd>(), 
             py::arg("bin_seeding") = false, py::arg("min_bin_freq") = 1, 
             py::arg("cluster_all") = true, py::arg("max_iter") = 300)
        .def("fit", [](ingenuityml::cluster::MeanShift& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::cluster::MeanShift& {
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::cluster::MeanShift&>(self.fit(X, y_vec));
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("fit_predict", &ingenuityml::cluster::MeanShift::fit_predict)
        .def("predict", &ingenuityml::cluster::MeanShift::predict)
        .def("cluster_centers", &ingenuityml::cluster::MeanShift::cluster_centers)
        .def("labels", &ingenuityml::cluster::MeanShift::labels)
        .def("get_params", &ingenuityml::cluster::MeanShift::get_params)
        .def("set_params", &ingenuityml::cluster::MeanShift::set_params)
        .def("is_fitted", &ingenuityml::cluster::MeanShift::is_fitted);

    py::class_<ingenuityml::cluster::OPTICS, ingenuityml::Estimator>(cluster_module, "OPTICS")
        .def(py::init([](int min_samples, double max_eps, const std::string& metric, double eps,
                         const std::string& cluster_method, double xi, bool predecessor_correction, int min_cluster_size,
                         double p, py::object metric_params, const std::string& algorithm, int leaf_size) {
                 ingenuityml::VectorXd weights;
                 double effective_p = p;
                 if (!metric_params.is_none()) {
                     py::dict params = metric_params.cast<py::dict>();
                     if (params.contains("p")) {
                         effective_p = params["p"].cast<double>();
                     }
                     if (params.contains("w")) {
                         const std::vector<double> values = params["w"].cast<std::vector<double>>();
                         weights = ingenuityml::VectorXd::Map(values.data(), static_cast<Eigen::Index>(values.size()));
                     }
                 }
                 return ingenuityml::cluster::OPTICS(min_samples, max_eps, metric, eps, cluster_method, xi,
                                                     predecessor_correction, min_cluster_size, effective_p, weights,
                                                     algorithm, leaf_size);
             }),
             py::arg("min_samples") = 5, py::arg("max_eps") = std::numeric_limits<double>::infinity(),
             py::arg("metric") = "euclidean", py::arg("eps") = -1.0, py::arg("cluster_method") = "xi",
             py::arg("xi") = 0.05, py::arg("predecessor_correction") = true, py::arg("min_cluster_size") = -1,
             py::arg("p") = 2.0, py::arg("metric_params") = py::none(), py::arg("algorithm") = "auto",
             py::arg("leaf_size") = 30)
        .def("fit", [](ingenuityml::cluster::OPTICS& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::cluster::OPTICS& {
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::cluster::OPTICS&>(self.fit(X, y_vec));
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("fit_predict", &ingenuityml::cluster::OPTICS::fit_predict)
        .def("predict", &ingenuityml::cluster::OPTICS::predict)
        .def("labels", &ingenuityml::cluster::OPTICS::labels)
        .def("reachability", &ingenuityml::cluster::OPTICS::reachability)
        .def("ordering", &ingenuityml::cluster::OPTICS::ordering)
        .def("core_distances", &ingenuityml::cluster::OPTICS::core_distances)
        .def("predecessor", &ingenuityml::cluster::OPTICS::predecessor)
        .def("get_params", &ingenuityml::cluster::OPTICS::get_params)
        .def("set_params", &ingenuityml::cluster::OPTICS::set_params)
        .def("is_fitted", &ingenuityml::cluster::OPTICS::is_fitted);

    py::class_<ingenuityml::cluster::Birch, ingenuityml::Estimator>(cluster_module, "Birch")
        .def(py::init([](py::object n_clusters, double threshold, int branching_factor, bool compute_labels) {
                 int resolved = -1;
                 if (!n_clusters.is_none()) {
                     resolved = n_clusters.cast<int>();
                 }
                 return std::make_unique<ingenuityml::cluster::Birch>(resolved, threshold, branching_factor, compute_labels);
             }),
             py::arg("n_clusters") = 3, py::arg("threshold") = 0.5, py::arg("branching_factor") = 50,
             py::arg("compute_labels") = true)
        .def("fit", [](ingenuityml::cluster::Birch& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::cluster::Birch& {
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::cluster::Birch&>(self.fit(X, y_vec));
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("partial_fit", [](ingenuityml::cluster::Birch& self, py::object X, py::object y) -> ingenuityml::cluster::Birch& {
            if (X.is_none()) {
                return static_cast<ingenuityml::cluster::Birch&>(self.partial_fit());
            }
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::cluster::Birch&>(self.partial_fit(X.cast<ingenuityml::MatrixXd>(), y_vec));
        }, py::arg("X") = py::none(), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("transform", &ingenuityml::cluster::Birch::transform)
        .def("fit_transform", &ingenuityml::cluster::Birch::fit_transform)
        .def("fit_predict", &ingenuityml::cluster::Birch::fit_predict)
        .def("predict", &ingenuityml::cluster::Birch::predict)
        .def("labels", &ingenuityml::cluster::Birch::labels)
        .def("subcluster_centers", &ingenuityml::cluster::Birch::subcluster_centers)
        .def("subcluster_labels", &ingenuityml::cluster::Birch::subcluster_labels)
        .def("get_params", &ingenuityml::cluster::Birch::get_params)
        .def("set_params", &ingenuityml::cluster::Birch::set_params)
        .def("is_fitted", &ingenuityml::cluster::Birch::is_fitted);

    py::class_<ingenuityml::cluster::BisectingKMeans, ingenuityml::Estimator>(cluster_module, "BisectingKMeans")
        .def(py::init<int, int, double, const std::string&, int, int, const std::string&, const std::string&, const ingenuityml::VectorXd&>(),
             py::arg("n_clusters") = 8, py::arg("max_iter") = 300, py::arg("tol") = 1e-4,
             py::arg("init") = "k-means++", py::arg("random_state") = -1, py::arg("n_init") = 1,
             py::arg("algorithm") = "lloyd", py::arg("bisecting_strategy") = "biggest_inertia",
             py::arg("sample_weight") = ingenuityml::VectorXd())
        .def("fit", [](ingenuityml::cluster::BisectingKMeans& self, const ingenuityml::MatrixXd& X, py::object y,
                       py::object sample_weight) -> ingenuityml::cluster::BisectingKMeans& {
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            if (sample_weight.is_none()) {
                return static_cast<ingenuityml::cluster::BisectingKMeans&>(self.fit(X, y_vec));
            }
            return static_cast<ingenuityml::cluster::BisectingKMeans&>(
                self.fit(X, y_vec, sample_weight.cast<ingenuityml::VectorXd>()));
        }, py::arg("X"), py::arg("y") = py::none(), py::arg("sample_weight") = py::none(),
           py::return_value_policy::reference)
        .def("fit_predict", &ingenuityml::cluster::BisectingKMeans::fit_predict)
        .def("predict", &ingenuityml::cluster::BisectingKMeans::predict)
        .def("cluster_centers", &ingenuityml::cluster::BisectingKMeans::cluster_centers)
        .def("labels", &ingenuityml::cluster::BisectingKMeans::labels)
        .def("get_params", &ingenuityml::cluster::BisectingKMeans::get_params)
        .def("set_params", &ingenuityml::cluster::BisectingKMeans::set_params)
        .def("is_fitted", &ingenuityml::cluster::BisectingKMeans::is_fitted);

    py::class_<ingenuityml::cluster::AffinityPropagation, ingenuityml::Estimator>(cluster_module, "AffinityPropagation")
        .def(py::init<double, int, int, double, int, const std::string&>(),
             py::arg("damping") = 0.5, py::arg("max_iter") = 200, py::arg("convergence_iter") = 15,
             py::arg("preference") = std::numeric_limits<double>::quiet_NaN(), py::arg("random_state") = -1,
             py::arg("affinity") = "euclidean")
        .def("fit", [](ingenuityml::cluster::AffinityPropagation& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::cluster::AffinityPropagation& {
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::cluster::AffinityPropagation&>(self.fit(X, y_vec));
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("fit_predict", &ingenuityml::cluster::AffinityPropagation::fit_predict)
        .def("predict", &ingenuityml::cluster::AffinityPropagation::predict)
        .def("labels", &ingenuityml::cluster::AffinityPropagation::labels)
        .def("cluster_centers", &ingenuityml::cluster::AffinityPropagation::cluster_centers)
        .def("exemplar_indices", &ingenuityml::cluster::AffinityPropagation::exemplar_indices)
        .def("get_params", &ingenuityml::cluster::AffinityPropagation::get_params)
        .def("set_params", &ingenuityml::cluster::AffinityPropagation::set_params)
        .def("is_fitted", &ingenuityml::cluster::AffinityPropagation::is_fitted);

    py::class_<ingenuityml::cluster::FeatureAgglomeration, ingenuityml::Estimator, ingenuityml::Transformer>(cluster_module, "FeatureAgglomeration")
        .def(py::init([](py::object n_clusters, const std::string& linkage, const std::string& affinity,
                         const std::string& metric, const ingenuityml::MatrixXd& connectivity,
                         py::object compute_full_tree, py::object pooling_func,
                         py::object distance_threshold, bool compute_distances) {
                 int clusters = n_clusters.is_none() ? 0 : n_clusters.cast<int>();
                 double threshold = distance_threshold.is_none()
                                        ? std::numeric_limits<double>::quiet_NaN()
                                        : distance_threshold.cast<double>();
                 std::string tree = "auto";
                 if (py::isinstance<py::bool_>(compute_full_tree)) {
                     tree = compute_full_tree.cast<bool>() ? "true" : "false";
                 } else if (py::isinstance<py::str>(compute_full_tree)) {
                     tree = compute_full_tree.cast<std::string>();
                 } else {
                     throw std::invalid_argument("compute_full_tree must be auto, True, or False");
                 }
                 std::string pool = "mean";
                 if (py::isinstance<py::str>(pooling_func)) {
                     pool = pooling_func.cast<std::string>();
                 } else if (py::hasattr(pooling_func, "__name__")) {
                     pool = pooling_func.attr("__name__").cast<std::string>();
                     if (pool == "amax") pool = "max";
                     if (pool == "amin") pool = "min";
                 } else {
                     throw std::invalid_argument("pooling_func must be mean, median, max, min, or a matching callable");
                 }
                 return ingenuityml::cluster::FeatureAgglomeration(
                     clusters, linkage, affinity, metric, connectivity, tree, pool, threshold,
                     compute_distances);
             }),
             py::arg("n_clusters") = 2, py::arg("linkage") = "ward", py::arg("affinity") = "euclidean",
             py::arg("metric") = "", py::arg("connectivity") = ingenuityml::MatrixXd(),
             py::arg("compute_full_tree") = "auto", py::arg("pooling_func") = "mean",
             py::arg("distance_threshold") = py::none(), py::arg("compute_distances") = false)
        .def("fit", [](ingenuityml::cluster::FeatureAgglomeration& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::cluster::FeatureAgglomeration& {
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::cluster::FeatureAgglomeration&>(self.fit(X, y_vec));
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("transform", &ingenuityml::cluster::FeatureAgglomeration::transform)
        .def("inverse_transform", &ingenuityml::cluster::FeatureAgglomeration::inverse_transform)
        .def("fit_transform", &ingenuityml::cluster::FeatureAgglomeration::fit_transform)
        .def("labels", &ingenuityml::cluster::FeatureAgglomeration::labels)
        .def("distances", &ingenuityml::cluster::FeatureAgglomeration::distances)
        .def("get_params", &ingenuityml::cluster::FeatureAgglomeration::get_params)
        .def("set_params", &ingenuityml::cluster::FeatureAgglomeration::set_params)
        .def("is_fitted", &ingenuityml::cluster::FeatureAgglomeration::is_fitted);

    py::class_<ingenuityml::cluster::SpectralBiclustering, ingenuityml::Estimator>(cluster_module, "SpectralBiclustering")
        .def(py::init<int, int, const std::string&, int, int, const std::string&, int, bool, const std::string&, int, int, int>(),
             py::arg("n_clusters") = 3, py::arg("random_state") = -1, py::arg("method") = "bistochastic",
             py::arg("n_components") = 6, py::arg("n_best") = 3, py::arg("svd_method") = "randomized",
             py::arg("n_init") = 10, py::arg("mini_batch") = false, py::arg("init") = "k-means++",
             py::arg("n_svd_vecs") = -1, py::arg("n_row_clusters") = -1, py::arg("n_column_clusters") = -1)
        .def("fit", [](ingenuityml::cluster::SpectralBiclustering& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::cluster::SpectralBiclustering& {
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::cluster::SpectralBiclustering&>(self.fit(X, y_vec));
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("row_labels", &ingenuityml::cluster::SpectralBiclustering::row_labels)
        .def("column_labels", &ingenuityml::cluster::SpectralBiclustering::column_labels)
        .def("get_params", &ingenuityml::cluster::SpectralBiclustering::get_params)
        .def("set_params", &ingenuityml::cluster::SpectralBiclustering::set_params)
        .def("is_fitted", &ingenuityml::cluster::SpectralBiclustering::is_fitted);

    py::class_<ingenuityml::cluster::SpectralCoclustering, ingenuityml::Estimator>(cluster_module, "SpectralCoclustering")
        .def(py::init<int, int, const std::string&, int, bool, const std::string&, int>(),
             py::arg("n_clusters") = 3, py::arg("random_state") = -1, py::arg("svd_method") = "randomized",
             py::arg("n_svd_vecs") = -1, py::arg("mini_batch") = false, py::arg("init") = "k-means++",
             py::arg("n_init") = 10)
        .def("fit", [](ingenuityml::cluster::SpectralCoclustering& self, const ingenuityml::MatrixXd& X, py::object y) -> ingenuityml::cluster::SpectralCoclustering& {
            ingenuityml::VectorXd y_vec = y.is_none() ? ingenuityml::VectorXd() : y.cast<ingenuityml::VectorXd>();
            return static_cast<ingenuityml::cluster::SpectralCoclustering&>(self.fit(X, y_vec));
        }, py::arg("X"), py::arg("y") = py::none(), py::return_value_policy::reference)
        .def("row_labels", &ingenuityml::cluster::SpectralCoclustering::row_labels)
        .def("column_labels", &ingenuityml::cluster::SpectralCoclustering::column_labels)
        .def("get_params", &ingenuityml::cluster::SpectralCoclustering::get_params)
        .def("set_params", &ingenuityml::cluster::SpectralCoclustering::set_params)
        .def("is_fitted", &ingenuityml::cluster::SpectralCoclustering::is_fitted);

    // Neural Network
    py::module_ neural_network_module = m.def_submodule("neural_network", "Neural Network algorithms");
    
    py::enum_<ingenuityml::neural_network::ActivationFunction>(neural_network_module, "ActivationFunction")
        .value("RELU", ingenuityml::neural_network::ActivationFunction::RELU)
        .value("TANH", ingenuityml::neural_network::ActivationFunction::TANH)
        .value("LOGISTIC", ingenuityml::neural_network::ActivationFunction::LOGISTIC)
        .value("IDENTITY", ingenuityml::neural_network::ActivationFunction::IDENTITY);
        
    py::enum_<ingenuityml::neural_network::Solver>(neural_network_module, "Solver")
        .value("LBFGS", ingenuityml::neural_network::Solver::LBFGS)
        .value("SGD", ingenuityml::neural_network::Solver::SGD)
        .value("ADAM", ingenuityml::neural_network::Solver::ADAM);

    py::class_<ingenuityml::neural_network::MLPClassifier, ingenuityml::Estimator, ingenuityml::Classifier>(neural_network_module, "MLPClassifier")
        .def(py::init<const std::vector<int>&, ingenuityml::neural_network::ActivationFunction, ingenuityml::neural_network::Solver,
                      double, int, double, int, int, double, bool, bool, double, bool, bool, double, double, double, double, int>(),
             py::arg("hidden_layer_sizes") = std::vector<int>{100},
             py::arg("activation") = ingenuityml::neural_network::ActivationFunction::RELU,
             py::arg("solver") = ingenuityml::neural_network::Solver::ADAM,
             py::arg("alpha") = 0.0001,
             py::arg("batch_size") = 200,
             py::arg("learning_rate") = 0.001,
             py::arg("max_iter") = 200,
             py::arg("random_state") = -1,
             py::arg("tol") = 1e-4,
             py::arg("verbose") = false,
             py::arg("warm_start") = false,
             py::arg("momentum") = 0.9,
             py::arg("nesterovs_momentum") = true,
             py::arg("early_stopping") = false,
             py::arg("validation_fraction") = 0.1,
             py::arg("beta_1") = 0.9,
             py::arg("beta_2") = 0.999,
             py::arg("epsilon") = 1e-8,
             py::arg("n_iter_no_change") = 10)
        .def("fit", [](ingenuityml::neural_network::MLPClassifier& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::Estimator& {
            if (sample_weight.is_none()) return self.fit(X, y);
            return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::neural_network::MLPClassifier::predict_classes)
        .def("predict_proba", &ingenuityml::neural_network::MLPClassifier::predict_proba)
        .def("decision_function", &ingenuityml::neural_network::MLPClassifier::decision_function)
        .def("alpha", &ingenuityml::neural_network::MLPClassifier::alpha)
        .def("learning_rate", &ingenuityml::neural_network::MLPClassifier::learning_rate)
        .def("max_iter", &ingenuityml::neural_network::MLPClassifier::max_iter)
        .def("hidden_layer_sizes", &ingenuityml::neural_network::MLPClassifier::hidden_layer_sizes)
        .def("loss_curve", &ingenuityml::neural_network::MLPClassifier::loss_curve)
        .def("n_iter", &ingenuityml::neural_network::MLPClassifier::n_iter)
        .def("classes", &ingenuityml::neural_network::MLPClassifier::classes)
        .def("n_classes", &ingenuityml::neural_network::MLPClassifier::n_classes)
        .def("get_params", &ingenuityml::neural_network::MLPClassifier::get_params)
        .def("set_params", &ingenuityml::neural_network::MLPClassifier::set_params)
        .def("is_fitted", &ingenuityml::neural_network::MLPClassifier::is_fitted);

    py::class_<ingenuityml::neural_network::MLPRegressor, ingenuityml::Estimator, ingenuityml::Regressor>(neural_network_module, "MLPRegressor")
        .def(py::init<const std::vector<int>&, ingenuityml::neural_network::ActivationFunction, ingenuityml::neural_network::Solver,
                      double, int, double, int, int, double, bool, bool, double, bool, bool, double, double, double, double, int>(),
             py::arg("hidden_layer_sizes") = std::vector<int>{100},
             py::arg("activation") = ingenuityml::neural_network::ActivationFunction::RELU,
             py::arg("solver") = ingenuityml::neural_network::Solver::ADAM,
             py::arg("alpha") = 0.0001,
             py::arg("batch_size") = 200,
             py::arg("learning_rate") = 0.001,
             py::arg("max_iter") = 200,
             py::arg("random_state") = -1,
             py::arg("tol") = 1e-4,
             py::arg("verbose") = false,
             py::arg("warm_start") = false,
             py::arg("momentum") = 0.9,
             py::arg("nesterovs_momentum") = true,
             py::arg("early_stopping") = false,
             py::arg("validation_fraction") = 0.1,
             py::arg("beta_1") = 0.9,
             py::arg("beta_2") = 0.999,
             py::arg("epsilon") = 1e-8,
             py::arg("n_iter_no_change") = 10)
        .def("fit", [](ingenuityml::neural_network::MLPRegressor& self, const ingenuityml::MatrixXd& X, const ingenuityml::VectorXd& y, py::object sample_weight) -> ingenuityml::Estimator& {
            if (sample_weight.is_none()) return self.fit(X, y);
            return self.fit(X, y, sample_weight.cast<ingenuityml::VectorXd>());
        }, py::arg("X"), py::arg("y"), py::arg("sample_weight") = py::none(), py::return_value_policy::reference)
        .def("predict", &ingenuityml::neural_network::MLPRegressor::predict)
        .def("alpha", &ingenuityml::neural_network::MLPRegressor::alpha)
        .def("learning_rate", &ingenuityml::neural_network::MLPRegressor::learning_rate)
        .def("max_iter", &ingenuityml::neural_network::MLPRegressor::max_iter)
        .def("hidden_layer_sizes", &ingenuityml::neural_network::MLPRegressor::hidden_layer_sizes)
        .def("loss_curve", &ingenuityml::neural_network::MLPRegressor::loss_curve)
        .def("n_iter", &ingenuityml::neural_network::MLPRegressor::n_iter)
        .def("get_params", &ingenuityml::neural_network::MLPRegressor::get_params)
        .def("set_params", &ingenuityml::neural_network::MLPRegressor::set_params)
        .def("is_fitted", &ingenuityml::neural_network::MLPRegressor::is_fitted);

    py::class_<ingenuityml::neural_network::BernoulliRBM, ingenuityml::Estimator, ingenuityml::Transformer>(neural_network_module, "BernoulliRBM")
        .def(py::init<int,double,int,int,int,bool>(),
             py::arg("n_components") = 256, py::arg("learning_rate") = 0.1,
             py::arg("batch_size") = 10, py::arg("n_iter") = 10,
             py::arg("random_state") = -1, py::arg("verbose") = false)
        .def("fit", &ingenuityml::neural_network::BernoulliRBM::fit)
        .def("transform", &ingenuityml::neural_network::BernoulliRBM::transform)
        .def("inverse_transform", &ingenuityml::neural_network::BernoulliRBM::inverse_transform)
        .def("fit_transform", &ingenuityml::neural_network::BernoulliRBM::fit_transform)
        .def("get_params", &ingenuityml::neural_network::BernoulliRBM::get_params)
        .def("set_params", &ingenuityml::neural_network::BernoulliRBM::set_params)
        .def("is_fitted", &ingenuityml::neural_network::BernoulliRBM::is_fitted)
        .def("components", &ingenuityml::neural_network::BernoulliRBM::components)
        .def("intercept_visible", &ingenuityml::neural_network::BernoulliRBM::intercept_visible)
        .def("intercept_hidden", &ingenuityml::neural_network::BernoulliRBM::intercept_hidden)
        .def("n_iter", &ingenuityml::neural_network::BernoulliRBM::n_iter);

    {
        py::module_ util = py::module_::import("importlib.util");
        const std::string surface = std::string(INGENUITYML_SOURCE_DIR) + "/python/sklearn_surface.py";
        py::object spec = util.attr("spec_from_file_location")("ingenuityml._sklearn_surface", surface);
        py::object surface_mod = util.attr("module_from_spec")(spec);
        spec.attr("loader").attr("exec_module")(surface_mod);
        surface_mod.attr("install")(m);
    }
}
