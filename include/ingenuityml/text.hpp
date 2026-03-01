#pragma once

#include "base.hpp"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ingenuityml {
namespace feature_extraction {

// Signed MurmurHash3_x86_32, the hash used by scikit-learn feature hashing.
std::int32_t murmurhash3_bytes_s32(const std::string& key, std::uint32_t seed = 0);

class CountVectorizer : public Estimator, public Transformer {
private:
    bool lowercase_;
    bool binary_;
    int min_n_;
    int max_n_;
    std::string analyzer_;
    std::vector<std::string> stop_words_;
    std::string token_pattern_;
    double min_df_;
    double max_df_;
    int max_features_;
    bool fixed_vocabulary_;
    bool fitted_ = false;
    std::vector<std::string> vocabulary_;
    std::map<std::string, int> index_;

public:
    CountVectorizer(bool lowercase = true, bool binary = false, int min_n = 1, int max_n = 1,
                    const std::string& analyzer = "word", const std::vector<std::string>& stop_words = {},
                    const std::string& token_pattern = "(?u)\\b\\w\\w+\\b", double min_df = 1.0,
                    double max_df = 1.0, int max_features = -1,
                    const std::vector<std::string>& vocabulary = {});

    CountVectorizer& fit_documents(const std::vector<std::string>& documents);
    MatrixXd transform_documents(const std::vector<std::string>& documents) const;
    MatrixXd fit_transform_documents(const std::vector<std::string>& documents);
    const std::vector<std::string>& vocabulary() const { return vocabulary_; }

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    std::vector<std::vector<std::string>> inverse_documents(const MatrixXd& X) const;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

class TfidfTransformer : public Estimator, public Transformer {
private:
    std::string norm_;
    bool use_idf_;
    bool smooth_idf_;
    bool sublinear_tf_;
    bool fitted_ = false;
    VectorXd idf_;

public:
    TfidfTransformer(const std::string& norm = "l2", bool use_idf = true, bool smooth_idf = true, bool sublinear_tf = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    VectorXd idf() const { return idf_; }
};

class TfidfVectorizer : public Estimator, public Transformer {
private:
    CountVectorizer counts_;
    TfidfTransformer tfidf_;
    bool fitted_ = false;

public:
    TfidfVectorizer(bool lowercase = true, bool binary = false, int min_n = 1, int max_n = 1,
                    bool norm_l2 = true, bool use_idf = true, bool smooth_idf = true, bool sublinear_tf = false,
                    const std::string& analyzer = "word", const std::vector<std::string>& stop_words = {},
                    const std::string& token_pattern = "(?u)\\b\\w\\w+\\b", double min_df = 1.0,
                    double max_df = 1.0, int max_features = -1,
                    const std::vector<std::string>& vocabulary = {}, const std::string& norm = "");

    TfidfVectorizer& fit_documents(const std::vector<std::string>& documents);
    MatrixXd transform_documents(const std::vector<std::string>& documents) const;
    MatrixXd fit_transform_documents(const std::vector<std::string>& documents);
    const std::vector<std::string>& vocabulary() const { return counts_.vocabulary(); }
    std::vector<std::vector<std::string>> inverse_documents(const MatrixXd& X) const;
    VectorXd idf() const { return tfidf_.idf(); }

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

class HashingVectorizer : public Estimator, public Transformer {
private:
    int n_features_;
    bool lowercase_;
    bool binary_;
    bool alternate_sign_;
    bool norm_l2_;
    int min_n_;
    int max_n_;
    std::string analyzer_;
    std::vector<std::string> stop_words_;
    std::string token_pattern_;
    std::string norm_;

public:
    HashingVectorizer(int n_features = 1048576, bool lowercase = true, bool binary = false,
                      bool alternate_sign = true, bool norm_l2 = true, int min_n = 1, int max_n = 1,
                      const std::string& analyzer = "word", const std::vector<std::string>& stop_words = {},
                      const std::string& token_pattern = "(?u)\\b\\w\\w+\\b", const std::string& norm = "");

    MatrixXd transform_documents(const std::vector<std::string>& documents) const;
    MatrixXd fit_transform_documents(const std::vector<std::string>& documents);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return true; }
};

class DictVectorizer : public Estimator, public Transformer {
private:
    bool sort_;
    bool sparse_;
    std::string separator_;
    bool fitted_ = false;
    std::vector<std::string> feature_names_;
    std::map<std::string, int> index_;

public:
    explicit DictVectorizer(bool sort = true, const std::string& separator = "=", bool sparse = false);

    DictVectorizer& fit_rows(const std::vector<std::map<std::string, double>>& rows);
    MatrixXd transform_rows(const std::vector<std::map<std::string, double>>& rows) const;
    MatrixXd fit_transform_rows(const std::vector<std::map<std::string, double>>& rows);
    std::vector<std::map<std::string, double>> inverse_rows(const MatrixXd& encoded) const;
    const std::vector<std::string>& feature_names() const { return feature_names_; }
    const std::string& separator() const { return separator_; }
    bool sparse() const { return sparse_; }

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
};

class FeatureHasher : public Estimator, public Transformer {
private:
    int n_features_;
    bool alternate_sign_;
    std::string input_type_;

public:
    FeatureHasher(int n_features = 1048576, bool alternate_sign = true, const std::string& input_type = "dict");

    const std::string& input_type() const { return input_type_; }
    MatrixXd transform_rows(const std::vector<std::map<std::string, double>>& rows) const;
    MatrixXd transform_pairs(const std::vector<std::vector<std::pair<std::string, double>>>& rows) const;
    MatrixXd transform_tokens(const std::vector<std::vector<std::string>>& rows) const;

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    MatrixXd transform(const MatrixXd& X) const override;
    MatrixXd inverse_transform(const MatrixXd& X) const override;
    MatrixXd fit_transform(const MatrixXd& X, const VectorXd& y) override;
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return true; }
};

} // namespace feature_extraction
} // namespace ingenuityml
