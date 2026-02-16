#pragma once

#include "base.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ingenuityml {
namespace datasets {

std::pair<MatrixXd, MatrixXd> load_iris();
std::pair<MatrixXd, MatrixXd> load_wine();
std::pair<MatrixXd, MatrixXd> load_breast_cancer();
std::pair<MatrixXd, MatrixXd> load_diabetes();
std::pair<MatrixXd, MatrixXd> load_digits();
std::pair<MatrixXd, MatrixXd> load_linnerud();

// shuffle is false and noise is omitted, so the circles and moons match
// scikit-learn called with shuffle=False and noise=None.
std::pair<MatrixXd, VectorXd> make_circles(int n_samples = 100, double factor = 0.8);
std::pair<MatrixXd, VectorXd> make_moons(int n_samples = 100);

// Generators below use a NumPy RandomState seed, so a non-negative random_state
// matches scikit-learn's check_random_state(random_state).
std::pair<MatrixXd, VectorXd> make_blobs(int n_samples = 100, int n_features = 2, int centers = 3,
                                         double cluster_std = 1.0, double center_min = -10.0,
                                         double center_max = 10.0, bool shuffle = true,
                                         int random_state = 0);
std::pair<MatrixXd, VectorXd> make_friedman1(int n_samples = 100, int n_features = 10, double noise = 0.0,
                                             int random_state = 0);
std::pair<MatrixXd, VectorXd> make_friedman2(int n_samples = 100, double noise = 0.0, int random_state = 0);
std::pair<MatrixXd, VectorXd> make_friedman3(int n_samples = 100, double noise = 0.0, int random_state = 0);
std::pair<MatrixXd, VectorXd> make_hastie_10_2(int n_samples = 12000, int random_state = 0);
std::pair<MatrixXd, VectorXd> make_sparse_uncorrelated(int n_samples = 100, int n_features = 10,
                                                       int random_state = 0);
std::pair<MatrixXd, VectorXd> make_swiss_roll(int n_samples = 100, double noise = 0.0, int random_state = 0);
std::pair<MatrixXd, VectorXd> make_s_curve(int n_samples = 100, double noise = 0.0, int random_state = 0);
std::pair<MatrixXd, VectorXd> make_gaussian_quantiles(int n_samples = 100, int n_features = 2, int n_classes = 3,
                                                      double cov = 1.0, bool shuffle = true,
                                                      int random_state = 0);
std::pair<MatrixXd, MatrixXd> make_regression(int n_samples = 100, int n_features = 100, int n_informative = 10,
                                              int n_targets = 1, double bias = 0.0, double noise = 0.0,
                                              bool shuffle = true, int random_state = 0);
std::tuple<MatrixXd, MatrixXd, MatrixXd> make_sparse_coded_signal(int n_samples, int n_components, int n_features,
                                                                  int n_nonzero_coefs, int random_state = 0);
std::tuple<MatrixXd, MatrixXd, MatrixXd> make_biclusters(int n_rows, int n_cols, int n_clusters, double noise = 0.0,
                                                            double minval = 10.0, double maxval = 100.0,
                                                            bool shuffle = true, int random_state = 0);
std::pair<MatrixXd, MatrixXd> make_multilabel_classification(int n_samples = 100, int n_features = 20, int n_classes = 5,
                                                              double n_labels = 2.0, double length = 50.0,
                                                              bool allow_unlabeled = true, int random_state = 0);
std::tuple<MatrixXd, MatrixXd, MatrixXd> make_checkerboard(int n_rows, int n_cols, int n_clusters, double noise = 0.0,
                                                           double minval = 10.0, double maxval = 100.0,
                                                           bool shuffle = true, int random_state = 0);
MatrixXd make_spd_matrix(int n_dim, int random_state = 0);
MatrixXd make_sparse_spd_matrix(int n_dim = 1, double alpha = 0.95, bool norm_diag = false, double smallest_coef = 0.1,
                               double largest_coef = 0.9, int random_state = 0);
MatrixXd make_low_rank_matrix(int n_samples = 100, int n_features = 100, int effective_rank = 10,
                              double tail_strength = 0.5, int random_state = 0);
struct SvmLightData {
    MatrixXd features;
    VectorXd target;
    std::vector<std::vector<double>> multilabel;
    VectorXd query;
    bool is_multilabel = false;
    bool has_query = false;
};

std::vector<SvmLightData> load_svmlight_files(const std::vector<std::string>& paths, int n_features = -1,
                                              bool multilabel = false, const std::string& zero_based = "auto",
                                              bool query_id = false, long long offset = 0, long long length = -1);

struct SvmlightCsr {
    int rows = 0;
    int cols = 0;
    std::vector<double> data;
    std::vector<int> indices;
    std::vector<int> indptr;
    std::vector<double> target;
};

std::vector<SvmlightCsr> load_svmlight_csr(const std::vector<std::string>& paths, int n_features = -1,
                                           const std::string& zero_based = "auto");
std::vector<int> numpy_permutation(int count, int random_state);
// One RandomState stream: `count` draws from [0, high), then an optional Fisher-Yates
// permutation. Used when a later shuffle must continue the same generator.
void numpy_randint_then_permutation(int high, int count, int random_state, bool then_permute, int permute_count,
                                   std::vector<int>& draws, std::vector<int>& order);

std::string get_data_home(const std::string* data_home = nullptr);
void clear_data_home(const std::string* data_home = nullptr);

struct LoadedFiles {
    bool has_data = false;
    std::vector<std::string> data;
    std::vector<std::string> filenames;
    std::vector<std::string> target_names;
    std::vector<int> target;
    bool has_description = false;
    std::string description;
};

LoadedFiles load_files(const std::string& container_path, const std::string* description = nullptr,
                       const std::vector<std::string>* categories = nullptr, bool load_content = true,
                       bool shuffle = true, int random_state = 0,
                       const std::vector<std::string>* allowed_extensions = nullptr);

std::string fetch_file(const std::string& url, const std::string* folder = nullptr, const std::string* local_filename = nullptr,
                       const std::string* sha256 = nullptr, int n_retries = 3, double delay = 1.0);

struct CaliforniaHousing {
    MatrixXd data;
    VectorXd target;
    std::vector<std::string> feature_names;
    std::vector<std::string> target_names;
};

CaliforniaHousing fetch_california_housing(const std::string* data_home = nullptr, bool download_if_missing = true,
                                           int n_retries = 3, double delay = 1.0);

struct OlivettiFaces {
    std::vector<float> data;
    std::vector<float> images;
    std::vector<int> target;
    int n_samples = 0;
};

OlivettiFaces fetch_olivetti_faces(const std::string* data_home = nullptr, bool shuffle = false, int random_state = 0,
                                   bool download_if_missing = true, int n_retries = 3, double delay = 1.0);

struct TwentyNewsgroups {
    std::vector<std::string> data;
    std::vector<int> target;
    std::vector<std::string> filenames;
    std::vector<std::string> target_names;
};

// data holds the file bytes. latin1 decoding is a byte-to-code-point identity, so the
// binding decodes when it builds Python strings. The load_files shuffle (seed 0) runs
// before category filtering and the caller shuffle, matching sklearn's cached order.
TwentyNewsgroups fetch_20newsgroups(const std::string* data_home = nullptr, const std::string& subset = "train",
                                    const std::vector<std::string>* categories = nullptr, bool shuffle = true,
                                    int random_state = 42, const std::vector<std::string>& remove = {},
                                    bool download_if_missing = true, int n_retries = 3, double delay = 1.0);

struct CoverType {
    MatrixXd data;
    std::vector<int> target;
    std::vector<std::string> feature_names;
    std::vector<std::string> target_names;
};

// Unshuffled rows match np.genfromtxt on covtype.data.gz. shuffle uses the NumPy
// RandomState permutation of arange, so an integer random_state matches sklearn.
CoverType fetch_covtype(const std::string* data_home = nullptr, bool download_if_missing = true, bool shuffle = false,
                        int random_state = 0, int n_retries = 3, double delay = 1.0);

struct SpeciesPoint {
    std::array<char, 22> species{};
    float longitude = 0.0f;
    float latitude = 0.0f;
};

struct SpeciesDistributions {
    std::vector<std::int16_t> coverages;
    int n_coverages = 0;
    int nx = 1212;
    int ny = 1592;
    std::vector<SpeciesPoint> train;
    std::vector<SpeciesPoint> test;
    double x_left_lower_corner = -94.8;
    double y_left_lower_corner = -56.05;
    double grid_size = 0.05;
};

// Coverages follow NumPy's load of the zip member order. A NODATA value other than
// -9999 overwrites that row, including negative indexes, the same way M[nodata] does.
SpeciesDistributions fetch_species_distributions(const std::string* data_home = nullptr, bool download_if_missing = true,
                                                 int n_retries = 3, double delay = 1.0);

enum class KddKind { Integer, Real, Text };

struct KddColumn {
    KddKind kind = KddKind::Integer;
    std::string name;
    std::vector<std::int64_t> integers;
    std::vector<double> reals;
    std::vector<std::string> text;
};

struct KddCup {
    std::vector<KddColumn> features;
    KddColumn target;
};

// percent10 selects the 10% archive. subset is empty, "SA", "SF", "http", or "smtp".
// An integer random_state matches sklearn when shuffle or subset "SA" consumes it.
KddCup fetch_kddcup99(const std::string* data_home = nullptr, const std::string& subset = "", bool shuffle = false,
                      int random_state = 0, bool percent10 = true, bool download_if_missing = true, int n_retries = 3,
                      double delay = 1.0);

struct Rcv1 {
    int rows = 0;
    int n_features = 47236;
    int n_categories = 103;
    std::vector<double> data;
    std::vector<int> indices;
    std::vector<int> indptr;
    std::vector<std::uint8_t> target_data;
    std::vector<int> target_indices;
    std::vector<int> target_indptr;
    std::vector<std::uint32_t> sample_id;
    std::vector<std::string> target_names;
};

// data and target are CSR. Rows follow the LYRL2004 order: train, then the four test parts.
Rcv1 fetch_rcv1(const std::string* data_home = nullptr, const std::string& subset = "all", bool shuffle = false,
                int random_state = 0, bool download_if_missing = true, int n_retries = 3, double delay = 1.0);

struct LfwPeople {
    std::vector<std::string> paths;
    std::vector<int> target;
    std::vector<std::string> target_names;
};

struct LfwPairs {
    std::vector<std::string> paths;
    std::vector<int> target;
    std::vector<std::string> target_names;
};

// Paths are already in the order sklearn shuffles with RandomState(42) for people.
// Pair paths are two images per pair, in index-file order, with no extra shuffle.
LfwPeople fetch_lfw_people(const std::string* data_home = nullptr, bool funneled = true, int min_faces_per_person = 0,
                           bool download_if_missing = true, int n_retries = 3, double delay = 1.0);
LfwPairs fetch_lfw_pairs(const std::string* data_home = nullptr, const std::string& subset = "train", bool funneled = true,
                         bool download_if_missing = true, int n_retries = 3, double delay = 1.0);

// Dense ARFF rows follow the LIAC-ARFF nominal encoding used by sklearn's
// liac-arff parser: nominal features become category indices, missing fields
// become NaN, and nominal targets are returned as the category strings.
struct OpenMlData {
    MatrixXd data;
    MatrixXd target_numeric;
    std::vector<std::string> target_labels;
    bool target_nominal = false;
    int n_targets = 0;
    std::vector<std::string> feature_names;
    std::vector<std::string> target_names;
    std::vector<std::pair<std::string, std::vector<std::string>>> categories;
};

OpenMlData load_openml_arff(const std::string& text, const std::vector<int>& feature_indices,
                            const std::vector<int>& target_indices, const std::vector<std::string>& feature_names,
                            const std::vector<std::string>& target_names);

void dump_svmlight_file(const MatrixXd& features, const MatrixXd& target, const std::string& path,
                        bool zero_based = true, const std::string& comment = "", const VectorXd* query = nullptr,
                        bool multilabel = false);

std::pair<MatrixXd, VectorXd> make_classification(int n_samples = 100, int n_features = 20, int n_informative = 2,
                                                  int n_redundant = 2, int n_repeated = 0, int n_classes = 2,
                                                  int n_clusters_per_class = 2, double flip_y = 0.01,
                                                  double class_sep = 1.0, bool hypercube = true, double shift = 0.0,
                                                  double scale = 1.0, bool shuffle = true, int random_state = 0);

} // namespace datasets
} // namespace ingenuityml
