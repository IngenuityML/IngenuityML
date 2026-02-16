#include "ingenuityml/text.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ingenuityml {
namespace feature_extraction {

namespace {

std::uint32_t rotl32(std::uint32_t value, int shift) {
    return (value << shift) | (value >> (32 - shift));
}

bool is_token_char(unsigned char character) {
    return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
           (character >= '0' && character <= '9') || character == '_';
}

char to_lower_ascii(char character) {
    if (character >= 'A' && character <= 'Z') {
        return static_cast<char>(character - 'A' + 'a');
    }
    return character;
}

std::vector<std::string> word_tokens(const std::string& document, bool lowercase) {
    std::string text = document;
    if (lowercase) {
        for (char& character : text) {
            character = to_lower_ascii(character);
        }
    }
    std::vector<std::string> tokens;
    int start = -1;
    for (int i = 0; i <= static_cast<int>(text.size()); ++i) {
        bool token_char = i < static_cast<int>(text.size()) && is_token_char(static_cast<unsigned char>(text[static_cast<size_t>(i)]));
        if (token_char && start < 0) {
            start = i;
        }
        if (!token_char && start >= 0) {
            if (i - start >= 2) {
                tokens.emplace_back(text.substr(static_cast<size_t>(start), static_cast<size_t>(i - start)));
            }
            start = -1;
        }
    }
    return tokens;
}

std::vector<std::string> analyze(const std::string& document, bool lowercase, int min_n, int max_n) {
    if (min_n < 1 || max_n < min_n) {
        throw std::invalid_argument("ngram_range must satisfy 1 <= min_n <= max_n");
    }
    std::vector<std::string> tokens = word_tokens(document, lowercase);
    if (max_n == 1) {
        return tokens;
    }
    std::vector<std::string> ngrams;
    int n_tokens = static_cast<int>(tokens.size());
    int upper = std::min(max_n, n_tokens);
    for (int n = min_n; n <= upper; ++n) {
        for (int i = 0; i <= n_tokens - n; ++i) {
            std::string gram = tokens[static_cast<size_t>(i)];
            for (int j = 1; j < n; ++j) {
                gram.push_back(' ');
                gram += tokens[static_cast<size_t>(i + j)];
            }
            ngrams.push_back(std::move(gram));
        }
    }
    return ngrams;
}

int hash_bucket(std::int32_t hash, int n_features) {
    if (hash == std::numeric_limits<std::int32_t>::min()) {
        return static_cast<int>((2147483647LL - (static_cast<long long>(n_features) - 1)) % n_features);
    }
    std::int32_t magnitude = hash < 0 ? static_cast<std::int32_t>(-hash) : hash;
    return static_cast<int>(magnitude % n_features);
}

double hash_sign(std::int32_t hash, bool alternate_sign) {
    if (!alternate_sign) {
        return 1.0;
    }
    return hash >= 0 ? 1.0 : -1.0;
}

void l2_normalize_rows(MatrixXd& matrix) {
    for (int row = 0; row < matrix.rows(); ++row) {
        double norm = matrix.row(row).norm();
        if (norm > 0.0) {
            matrix.row(row) /= norm;
        }
    }
}

MatrixXd counts_from_documents(const std::vector<std::string>& documents, bool lowercase, bool binary,
                               int min_n, int max_n, std::map<std::string, int>& index, bool build_vocabulary) {
    if (documents.empty()) {
        throw std::invalid_argument("documents cannot be empty");
    }
    std::vector<std::map<int, double>> rows(documents.size());
    for (size_t row = 0; row < documents.size(); ++row) {
        for (const std::string& token : analyze(documents[row], lowercase, min_n, max_n)) {
            int column = -1;
            auto found = index.find(token);
            if (found == index.end()) {
                if (!build_vocabulary) {
                    continue;
                }
                column = static_cast<int>(index.size());
                index.emplace(token, column);
            } else {
                column = found->second;
            }
            rows[row][column] += 1.0;
        }
    }
    if (index.empty()) {
        throw std::invalid_argument("empty vocabulary; perhaps the documents only contain stop words");
    }
    MatrixXd matrix = MatrixXd::Zero(static_cast<int>(documents.size()), static_cast<int>(index.size()));
    for (size_t row = 0; row < rows.size(); ++row) {
        for (const auto& entry : rows[row]) {
            matrix(static_cast<int>(row), entry.first) = binary ? 1.0 : entry.second;
        }
    }
    return matrix;
}

MatrixXd apply_tfidf(const MatrixXd& counts, const VectorXd& idf, bool use_idf, bool sublinear_tf, bool norm_l2) {
    MatrixXd weighted = counts;
    if (sublinear_tf) {
        for (int row = 0; row < weighted.rows(); ++row) {
            for (int col = 0; col < weighted.cols(); ++col) {
                if (weighted(row, col) > 0.0) {
                    weighted(row, col) = std::log(weighted(row, col)) + 1.0;
                }
            }
        }
    }
    if (use_idf) {
        if (idf.size() != weighted.cols()) {
            throw std::invalid_argument("idf length does not match the number of features");
        }
        for (int col = 0; col < weighted.cols(); ++col) {
            weighted.col(col) *= idf(col);
        }
    }
    if (norm_l2) {
        l2_normalize_rows(weighted);
    }
    return weighted;
}

void sort_vocabulary(MatrixXd& matrix, std::map<std::string, int>& index, std::vector<std::string>& vocabulary) {
    vocabulary.assign(index.size(), std::string());
    for (const auto& entry : index) {
        vocabulary[static_cast<size_t>(entry.second)] = entry.first;
    }
    std::vector<std::string> sorted = vocabulary;
    std::sort(sorted.begin(), sorted.end());
    MatrixXd reordered(matrix.rows(), matrix.cols());
    std::map<std::string, int> sorted_index;
    for (int column = 0; column < static_cast<int>(sorted.size()); ++column) {
        int old_column = index.at(sorted[static_cast<size_t>(column)]);
        reordered.col(column) = matrix.col(old_column);
        sorted_index[sorted[static_cast<size_t>(column)]] = column;
    }
    matrix = std::move(reordered);
    index = std::move(sorted_index);
    vocabulary = std::move(sorted);
}

} // namespace

std::int32_t murmurhash3_bytes_s32(const std::string& key, std::uint32_t seed) {
    const auto* data = reinterpret_cast<const std::uint8_t*>(key.data());
    const int length = static_cast<int>(key.size());
    const int nblocks = length / 4;
    std::uint32_t hash = seed;
    const std::uint32_t c1 = 0xcc9e2d51U;
    const std::uint32_t c2 = 0x1b873593U;

    for (int block = 0; block < nblocks; ++block) {
        const std::uint8_t* bytes = data + block * 4;
        std::uint32_t k1 = static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
                           (static_cast<std::uint32_t>(bytes[2]) << 16) | (static_cast<std::uint32_t>(bytes[3]) << 24);
        k1 *= c1;
        k1 = rotl32(k1, 15);
        k1 *= c2;
        hash ^= k1;
        hash = rotl32(hash, 13);
        hash = hash * 5 + 0xe6546b64U;
    }

    const std::uint8_t* tail = data + nblocks * 4;
    std::uint32_t k1 = 0;
    int remaining = length & 3;
    if (remaining >= 3) {
        k1 ^= static_cast<std::uint32_t>(tail[2]) << 16;
    }
    if (remaining >= 2) {
        k1 ^= static_cast<std::uint32_t>(tail[1]) << 8;
    }
    if (remaining >= 1) {
        k1 ^= tail[0];
        k1 *= c1;
        k1 = rotl32(k1, 15);
        k1 *= c2;
        hash ^= k1;
    }

    hash ^= static_cast<std::uint32_t>(length);
    hash ^= hash >> 16;
    hash *= 0x85ebca6bU;
    hash ^= hash >> 13;
    hash *= 0xc2b2ae35U;
    hash ^= hash >> 16;
    return static_cast<std::int32_t>(hash);
}

CountVectorizer::CountVectorizer(bool lowercase, bool binary, int min_n, int max_n)
    : lowercase_(lowercase), binary_(binary), min_n_(min_n), max_n_(max_n) {}

CountVectorizer& CountVectorizer::fit_documents(const std::vector<std::string>& documents) {
    fit_transform_documents(documents);
    return *this;
}

MatrixXd CountVectorizer::transform_documents(const std::vector<std::string>& documents) const {
    if (!fitted_) {
        throw std::runtime_error("CountVectorizer must be fitted before transform");
    }
    std::map<std::string, int> fixed = index_;
    return counts_from_documents(documents, lowercase_, binary_, min_n_, max_n_, fixed, false);
}

MatrixXd CountVectorizer::fit_transform_documents(const std::vector<std::string>& documents) {
    index_.clear();
    MatrixXd matrix = counts_from_documents(documents, lowercase_, binary_, min_n_, max_n_, index_, true);
    sort_vocabulary(matrix, index_, vocabulary_);
    fitted_ = true;
    return matrix;
}

Estimator& CountVectorizer::fit(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("CountVectorizer.fit expects a list of documents");
}

MatrixXd CountVectorizer::transform(const MatrixXd&) const {
    throw std::invalid_argument("CountVectorizer.transform expects a list of documents");
}

MatrixXd CountVectorizer::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("CountVectorizer does not support inverse_transform");
}

MatrixXd CountVectorizer::fit_transform(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("CountVectorizer.fit_transform expects a list of documents");
}

Params CountVectorizer::get_params() const {
    return {{"lowercase", lowercase_ ? "true" : "false"},
            {"binary", binary_ ? "true" : "false"},
            {"min_n", std::to_string(min_n_)},
            {"max_n", std::to_string(max_n_)}};
}

Estimator& CountVectorizer::set_params(const Params& params) {
    lowercase_ = utils::get_param_bool(params, "lowercase", lowercase_);
    binary_ = utils::get_param_bool(params, "binary", binary_);
    min_n_ = utils::get_param_int(params, "min_n", min_n_);
    max_n_ = utils::get_param_int(params, "max_n", max_n_);
    return *this;
}

TfidfTransformer::TfidfTransformer(bool norm_l2, bool use_idf, bool smooth_idf, bool sublinear_tf)
    : norm_l2_(norm_l2), use_idf_(use_idf), smooth_idf_(smooth_idf), sublinear_tf_(sublinear_tf) {}

Estimator& TfidfTransformer::fit(const MatrixXd& X, const VectorXd&) {
    validation::check_X(X);
    idf_ = VectorXd::Ones(X.cols());
    if (use_idf_) {
        double n_samples = static_cast<double>(X.rows());
        for (int col = 0; col < X.cols(); ++col) {
            double df = 0.0;
            for (int row = 0; row < X.rows(); ++row) {
                if (X(row, col) != 0.0) {
                    df += 1.0;
                }
            }
            if (smooth_idf_) {
                df += 1.0;
            }
            double samples = n_samples + (smooth_idf_ ? 1.0 : 0.0);
            idf_(col) = std::log(samples / df) + 1.0;
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd TfidfTransformer::transform(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("TfidfTransformer must be fitted before transform");
    }
    validation::check_X(X);
    return apply_tfidf(X, idf_, use_idf_, sublinear_tf_, norm_l2_);
}

MatrixXd TfidfTransformer::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("TfidfTransformer does not support inverse_transform");
}

MatrixXd TfidfTransformer::fit_transform(const MatrixXd& X, const VectorXd& y) {
    fit(X, y);
    return transform(X);
}

Params TfidfTransformer::get_params() const {
    return {{"norm", norm_l2_ ? "l2" : "none"},
            {"use_idf", use_idf_ ? "true" : "false"},
            {"smooth_idf", smooth_idf_ ? "true" : "false"},
            {"sublinear_tf", sublinear_tf_ ? "true" : "false"}};
}

Estimator& TfidfTransformer::set_params(const Params& params) {
    use_idf_ = utils::get_param_bool(params, "use_idf", use_idf_);
    smooth_idf_ = utils::get_param_bool(params, "smooth_idf", smooth_idf_);
    sublinear_tf_ = utils::get_param_bool(params, "sublinear_tf", sublinear_tf_);
    auto norm = params.find("norm");
    if (norm != params.end()) {
        norm_l2_ = norm->second != "none";
    }
    return *this;
}

TfidfVectorizer::TfidfVectorizer(bool lowercase, bool binary, int min_n, int max_n, bool norm_l2, bool use_idf,
                                 bool smooth_idf, bool sublinear_tf)
    : counts_(lowercase, binary, min_n, max_n), tfidf_(norm_l2, use_idf, smooth_idf, sublinear_tf) {}

TfidfVectorizer& TfidfVectorizer::fit_documents(const std::vector<std::string>& documents) {
    MatrixXd counts = counts_.fit_transform_documents(documents);
    tfidf_.fit(counts, VectorXd());
    fitted_ = true;
    return *this;
}

MatrixXd TfidfVectorizer::transform_documents(const std::vector<std::string>& documents) const {
    if (!fitted_) {
        throw std::runtime_error("TfidfVectorizer must be fitted before transform");
    }
    return tfidf_.transform(counts_.transform_documents(documents));
}

MatrixXd TfidfVectorizer::fit_transform_documents(const std::vector<std::string>& documents) {
    fit_documents(documents);
    return transform_documents(documents);
}

Estimator& TfidfVectorizer::fit(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("TfidfVectorizer.fit expects a list of documents");
}

MatrixXd TfidfVectorizer::transform(const MatrixXd&) const {
    throw std::invalid_argument("TfidfVectorizer.transform expects a list of documents");
}

MatrixXd TfidfVectorizer::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("TfidfVectorizer does not support inverse_transform");
}

MatrixXd TfidfVectorizer::fit_transform(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("TfidfVectorizer.fit_transform expects a list of documents");
}

Params TfidfVectorizer::get_params() const {
    Params params = counts_.get_params();
    Params weights = tfidf_.get_params();
    params.insert(weights.begin(), weights.end());
    return params;
}

Estimator& TfidfVectorizer::set_params(const Params& params) {
    counts_.set_params(params);
    tfidf_.set_params(params);
    return *this;
}

HashingVectorizer::HashingVectorizer(int n_features, bool lowercase, bool binary, bool alternate_sign, bool norm_l2,
                                     int min_n, int max_n)
    : n_features_(n_features), lowercase_(lowercase), binary_(binary), alternate_sign_(alternate_sign),
      norm_l2_(norm_l2), min_n_(min_n), max_n_(max_n) {
    if (n_features_ < 1) {
        throw std::invalid_argument("n_features must be positive");
    }
}

MatrixXd HashingVectorizer::transform_documents(const std::vector<std::string>& documents) const {
    if (documents.empty()) {
        throw std::invalid_argument("documents cannot be empty");
    }
    MatrixXd hashed = MatrixXd::Zero(static_cast<int>(documents.size()), n_features_);
    for (size_t row = 0; row < documents.size(); ++row) {
        for (const std::string& token : analyze(documents[row], lowercase_, min_n_, max_n_)) {
            std::int32_t hash = murmurhash3_bytes_s32(token, 0);
            int column = hash_bucket(hash, n_features_);
            hashed(static_cast<int>(row), column) += hash_sign(hash, alternate_sign_);
        }
    }
    if (binary_) {
        for (int row = 0; row < hashed.rows(); ++row) {
            for (int col = 0; col < hashed.cols(); ++col) {
                if (hashed(row, col) != 0.0) {
                    hashed(row, col) = 1.0;
                }
            }
        }
    }
    if (norm_l2_) {
        l2_normalize_rows(hashed);
    }
    return hashed;
}

MatrixXd HashingVectorizer::fit_transform_documents(const std::vector<std::string>& documents) {
    return transform_documents(documents);
}

Estimator& HashingVectorizer::fit(const MatrixXd&, const VectorXd&) {
    return *this;
}

MatrixXd HashingVectorizer::transform(const MatrixXd&) const {
    throw std::invalid_argument("HashingVectorizer.transform expects a list of documents");
}

MatrixXd HashingVectorizer::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("HashingVectorizer does not support inverse_transform");
}

MatrixXd HashingVectorizer::fit_transform(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("HashingVectorizer.fit_transform expects a list of documents");
}

Params HashingVectorizer::get_params() const {
    return {{"n_features", std::to_string(n_features_)},
            {"lowercase", lowercase_ ? "true" : "false"},
            {"binary", binary_ ? "true" : "false"},
            {"alternate_sign", alternate_sign_ ? "true" : "false"},
            {"norm", norm_l2_ ? "l2" : "none"},
            {"min_n", std::to_string(min_n_)},
            {"max_n", std::to_string(max_n_)}};
}

Estimator& HashingVectorizer::set_params(const Params& params) {
    n_features_ = utils::get_param_int(params, "n_features", n_features_);
    lowercase_ = utils::get_param_bool(params, "lowercase", lowercase_);
    binary_ = utils::get_param_bool(params, "binary", binary_);
    alternate_sign_ = utils::get_param_bool(params, "alternate_sign", alternate_sign_);
    min_n_ = utils::get_param_int(params, "min_n", min_n_);
    max_n_ = utils::get_param_int(params, "max_n", max_n_);
    auto norm = params.find("norm");
    if (norm != params.end()) {
        norm_l2_ = norm->second != "none";
    }
    return *this;
}

DictVectorizer::DictVectorizer(bool sort) : sort_(sort) {}

DictVectorizer& DictVectorizer::fit_rows(const std::vector<std::map<std::string, double>>& rows) {
    feature_names_.clear();
    index_.clear();
    for (const auto& row : rows) {
        for (const auto& entry : row) {
            if (index_.find(entry.first) == index_.end()) {
                index_[entry.first] = static_cast<int>(feature_names_.size());
                feature_names_.push_back(entry.first);
            }
        }
    }
    if (sort_) {
        std::sort(feature_names_.begin(), feature_names_.end());
        index_.clear();
        for (int i = 0; i < static_cast<int>(feature_names_.size()); ++i) {
            index_[feature_names_[static_cast<size_t>(i)]] = i;
        }
    }
    fitted_ = true;
    return *this;
}

MatrixXd DictVectorizer::transform_rows(const std::vector<std::map<std::string, double>>& rows) const {
    if (!fitted_) {
        throw std::runtime_error("DictVectorizer must be fitted before transform");
    }
    MatrixXd matrix = MatrixXd::Zero(static_cast<int>(rows.size()), static_cast<int>(feature_names_.size()));
    for (size_t row = 0; row < rows.size(); ++row) {
        for (const auto& entry : rows[row]) {
            auto found = index_.find(entry.first);
            if (found != index_.end()) {
                matrix(static_cast<int>(row), found->second) = entry.second;
            }
        }
    }
    return matrix;
}

MatrixXd DictVectorizer::fit_transform_rows(const std::vector<std::map<std::string, double>>& rows) {
    fit_rows(rows);
    return transform_rows(rows);
}

Estimator& DictVectorizer::fit(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("DictVectorizer.fit expects a list of dictionaries");
}

MatrixXd DictVectorizer::transform(const MatrixXd&) const {
    throw std::invalid_argument("DictVectorizer.transform expects a list of dictionaries");
}

MatrixXd DictVectorizer::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("DictVectorizer does not support inverse_transform on matrices");
}

MatrixXd DictVectorizer::fit_transform(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("DictVectorizer.fit_transform expects a list of dictionaries");
}

Params DictVectorizer::get_params() const {
    return {{"sort", sort_ ? "true" : "false"}};
}

Estimator& DictVectorizer::set_params(const Params& params) {
    sort_ = utils::get_param_bool(params, "sort", sort_);
    return *this;
}

FeatureHasher::FeatureHasher(int n_features, bool alternate_sign)
    : n_features_(n_features), alternate_sign_(alternate_sign) {
    if (n_features_ < 1) {
        throw std::invalid_argument("n_features must be positive");
    }
}

MatrixXd FeatureHasher::transform_rows(const std::vector<std::map<std::string, double>>& rows) const {
    if (rows.empty()) {
        throw std::invalid_argument("FeatureHasher cannot transform an empty sequence");
    }
    MatrixXd hashed = MatrixXd::Zero(static_cast<int>(rows.size()), n_features_);
    for (size_t row = 0; row < rows.size(); ++row) {
        for (const auto& entry : rows[row]) {
            if (entry.second == 0.0) {
                continue;
            }
            std::int32_t hash = murmurhash3_bytes_s32(entry.first, 0);
            int column = hash_bucket(hash, n_features_);
            hashed(static_cast<int>(row), column) += entry.second * hash_sign(hash, alternate_sign_);
        }
    }
    return hashed;
}

Estimator& FeatureHasher::fit(const MatrixXd&, const VectorXd&) {
    return *this;
}

MatrixXd FeatureHasher::transform(const MatrixXd&) const {
    throw std::invalid_argument("FeatureHasher.transform expects a list of dictionaries");
}

MatrixXd FeatureHasher::inverse_transform(const MatrixXd&) const {
    throw std::runtime_error("FeatureHasher does not support inverse_transform");
}

MatrixXd FeatureHasher::fit_transform(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("FeatureHasher.fit_transform expects a list of dictionaries");
}

Params FeatureHasher::get_params() const {
    return {{"n_features", std::to_string(n_features_)},
            {"alternate_sign", alternate_sign_ ? "true" : "false"}};
}

Estimator& FeatureHasher::set_params(const Params& params) {
    n_features_ = utils::get_param_int(params, "n_features", n_features_);
    alternate_sign_ = utils::get_param_bool(params, "alternate_sign", alternate_sign_);
    return *this;
}

} // namespace feature_extraction
} // namespace ingenuityml
