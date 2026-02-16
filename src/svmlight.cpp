#include "ingenuityml/datasets.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ingenuityml {
namespace datasets {
namespace {

std::vector<std::string> split_whitespace(const std::string& line) {
    std::vector<std::string> parts;
    std::string current;
    for (unsigned char character : line) {
        if (std::isspace(character)) {
            if (!current.empty()) {
                parts.push_back(std::move(current));
                current.clear();
            }
        } else {
            current.push_back(static_cast<char>(character));
        }
    }
    if (!current.empty()) {
        parts.push_back(std::move(current));
    }
    return parts;
}

double parse_double(const std::string& text, const char* what) {
    try {
        size_t consumed = 0;
        const double value = std::stod(text, &consumed);
        if (consumed != text.size()) {
            throw std::invalid_argument("trailing");
        }
        return value;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("invalid ") + what + " in SVMlight/LibSVM data file");
    }
}

long long parse_index(const std::string& text) {
    try {
        size_t consumed = 0;
        const long long value = std::stoll(text, &consumed, 10);
        if (consumed != text.size()) {
            throw std::invalid_argument("trailing");
        }
        return value;
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("invalid feature index in SVMlight/LibSVM data file");
    }
}

struct ParsedFile {
    std::vector<double> data;
    std::vector<long long> indices;
    std::vector<long long> indptr{0};
    std::vector<double> labels;
    std::vector<std::vector<double>> multilabel;
    std::vector<long long> query;
};

ParsedFile parse_svmlight(std::istream& input, bool multilabel, bool zero_based, bool query_id, long long offset,
                          long long length) {
    if (offset > 0) {
        input.seekg(offset);
        std::string discarded;
        std::getline(input, discarded);
    }
    const long long offset_max = length > 0 ? offset + length : -1;
    ParsedFile parsed;
    std::string line;
    while (std::getline(input, line)) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) {
            line.resize(comment);
        }
        const std::vector<std::string> parts = split_whitespace(line);
        if (parts.empty()) {
            continue;
        }

        std::vector<std::string> features;
        if (multilabel) {
            if (parts[0].find(':') != std::string::npos) {
                features = parts;
                parsed.multilabel.emplace_back();
            } else {
                std::vector<double> labels;
                std::stringstream label_stream(parts[0]);
                std::string piece;
                while (std::getline(label_stream, piece, ',')) {
                    labels.push_back(parse_double(piece, "label"));
                }
                std::sort(labels.begin(), labels.end());
                parsed.multilabel.push_back(std::move(labels));
                features.assign(parts.begin() + 1, parts.end());
            }
        } else {
            parsed.labels.push_back(parse_double(parts[0], "label"));
            features.assign(parts.begin() + 1, parts.end());
        }

        if (!features.empty() && features[0].rfind("qid", 0) == 0) {
            const auto colon = features[0].find(':');
            if (colon == std::string::npos) {
                throw std::invalid_argument("invalid query id in SVMlight/LibSVM data file");
            }
            if (query_id) {
                parsed.query.push_back(static_cast<long long>(parse_double(features[0].substr(colon + 1), "query id")));
            }
            features.erase(features.begin());
        }

        long long previous = -1;
        for (const std::string& feature : features) {
            const auto colon = feature.find(':');
            if (colon == std::string::npos) {
                throw std::invalid_argument("invalid feature in SVMlight/LibSVM data file");
            }
            const long long index = parse_index(feature.substr(0, colon));
            if (index < 0 || (!zero_based && index == 0)) {
                throw std::invalid_argument("Invalid index " + std::to_string(index) +
                                            " in SVMlight/LibSVM data file.");
            }
            if (index <= previous) {
                throw std::invalid_argument(
                    "Feature indices in SVMlight/LibSVM data file should be sorted and unique.");
            }
            parsed.indices.push_back(index);
            parsed.data.push_back(parse_double(feature.substr(colon + 1), "feature value"));
            previous = index;
        }
        parsed.indptr.push_back(static_cast<long long>(parsed.data.size()));

        if (offset_max != -1 && static_cast<long long>(input.tellg()) > offset_max) {
            break;
        }
    }
    return parsed;
}

std::string format_double(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.16g", value);
    return buffer;
}

struct PreparedSvmlight {
    std::vector<ParsedFile> files;
    int n_features = 0;
};

PreparedSvmlight prepare_svmlight(const std::vector<std::string>& paths, int n_features, bool multilabel,
                                  const std::string& zero_based, bool query_id, long long offset, long long length) {
    if (paths.empty()) {
        throw std::invalid_argument("files must contain at least one path");
    }
    if (offset < 0) {
        throw std::invalid_argument("offset must be non-negative");
    }
    bool automatic = zero_based == "auto";
    bool parser_zero_based = true;
    if (zero_based == "true") {
        automatic = false;
        parser_zero_based = true;
    } else if (zero_based == "false") {
        automatic = false;
        parser_zero_based = false;
    } else if (zero_based != "auto") {
        throw std::invalid_argument("zero_based must be auto, true, or false");
    }
    if ((offset != 0 || length > 0) && automatic) {
        automatic = false;
        parser_zero_based = true;
    }
    if ((offset != 0 || length > 0) && n_features < 0) {
        throw std::invalid_argument("n_features is required when offset or length is specified.");
    }

    PreparedSvmlight prepared;
    prepared.files.reserve(paths.size());
    for (const std::string& path : paths) {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            throw std::invalid_argument("could not open SVMlight file " + path);
        }
        prepared.files.push_back(parse_svmlight(input, multilabel, parser_zero_based, query_id, offset, length));
    }

    bool subtract = !parser_zero_based;
    if (automatic) {
        subtract = true;
        for (const ParsedFile& file : prepared.files) {
            if (file.indices.empty() || *std::min_element(file.indices.begin(), file.indices.end()) <= 0) {
                subtract = false;
                break;
            }
        }
    }
    if (subtract) {
        for (ParsedFile& file : prepared.files) {
            for (long long& index : file.indices) {
                --index;
            }
        }
    }

    long long widest = 0;
    for (const ParsedFile& file : prepared.files) {
        if (!file.indices.empty()) {
            widest = std::max(widest, *std::max_element(file.indices.begin(), file.indices.end()));
        }
    }
    const long long inferred = widest + 1;
    if (n_features < 0) {
        n_features = static_cast<int>(inferred);
    } else if (static_cast<long long>(n_features) < inferred) {
        throw std::invalid_argument("n_features was set to " + std::to_string(n_features) +
                                    ", but input file contains " + std::to_string(inferred) + " features");
    }
    prepared.n_features = n_features;
    return prepared;
}

} // namespace

std::vector<SvmLightData> load_svmlight_files(const std::vector<std::string>& paths, int n_features, bool multilabel,
                                              const std::string& zero_based, bool query_id, long long offset,
                                              long long length) {
    PreparedSvmlight prepared = prepare_svmlight(paths, n_features, multilabel, zero_based, query_id, offset, length);
    std::vector<SvmLightData> loaded;
    loaded.reserve(prepared.files.size());
    for (ParsedFile& file : prepared.files) {
        const Eigen::Index n_samples = static_cast<Eigen::Index>(file.indptr.size() - 1);
        SvmLightData data;
        data.is_multilabel = multilabel;
        data.features = MatrixXd::Zero(n_samples, prepared.n_features);
        for (Eigen::Index sample = 0; sample < n_samples; ++sample) {
            for (long long cursor = file.indptr[static_cast<size_t>(sample)];
                 cursor < file.indptr[static_cast<size_t>(sample) + 1]; ++cursor) {
                data.features(sample, file.indices[static_cast<size_t>(cursor)]) = file.data[static_cast<size_t>(cursor)];
            }
        }
        if (multilabel) {
            data.multilabel = std::move(file.multilabel);
        } else {
            data.target = VectorXd::Map(file.labels.data(), static_cast<Eigen::Index>(file.labels.size()));
        }
        if (query_id) {
            data.has_query = true;
            data.query = VectorXd::Zero(static_cast<Eigen::Index>(file.query.size()));
            for (Eigen::Index index = 0; index < data.query.size(); ++index) {
                data.query(index) = static_cast<double>(file.query[static_cast<size_t>(index)]);
            }
        }
        loaded.push_back(std::move(data));
    }
    return loaded;
}

std::vector<SvmlightCsr> load_svmlight_csr(const std::vector<std::string>& paths, int n_features,
                                           const std::string& zero_based) {
    PreparedSvmlight prepared = prepare_svmlight(paths, n_features, false, zero_based, false, 0, -1);
    std::vector<SvmlightCsr> loaded;
    loaded.reserve(prepared.files.size());
    for (ParsedFile& file : prepared.files) {
        SvmlightCsr csr;
        csr.rows = static_cast<int>(file.indptr.size() - 1);
        csr.cols = prepared.n_features;
        csr.data = std::move(file.data);
        csr.target = std::move(file.labels);
        csr.indices.reserve(file.indices.size());
        for (long long index : file.indices) {
            if (index < 0 || index > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("SVMlight feature index does not fit in a CSR column");
            }
            csr.indices.push_back(static_cast<int>(index));
        }
        csr.indptr.reserve(file.indptr.size());
        for (long long pointer : file.indptr) {
            if (pointer < 0 || pointer > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("SVMlight CSR pointer does not fit in int32");
            }
            csr.indptr.push_back(static_cast<int>(pointer));
        }
        loaded.push_back(std::move(csr));
    }
    return loaded;
}

void dump_svmlight_file(const MatrixXd& features, const MatrixXd& target, const std::string& path, bool zero_based,
                        const std::string& comment, const VectorXd* query, bool multilabel) {
    if (features.rows() != target.rows()) {
        throw std::invalid_argument("X and y must have the same number of rows");
    }
    if (!multilabel && target.cols() != 1) {
        throw std::invalid_argument("expected y with one column");
    }
    if (query != nullptr && query->size() != features.rows()) {
        throw std::invalid_argument("expected query_id with one entry per sample");
    }
    if (comment.find('\0') != std::string::npos) {
        throw std::invalid_argument("comment string contains NUL byte");
    }
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::invalid_argument("could not open SVMlight file " + path);
    }
    if (!comment.empty()) {
        output << "# Generated by dump_svmlight_file from IngenuityML\n";
        output << "# Column indices are " << (zero_based ? "zero" : "one") << "-based\n#\n";
        std::stringstream lines(comment);
        std::string line;
        while (std::getline(lines, line)) {
            output << "# " << line << "\n";
        }
    }
    const int index_base = zero_based ? 0 : 1;
    for (Eigen::Index row = 0; row < features.rows(); ++row) {
        std::string labels;
        if (multilabel) {
            for (Eigen::Index column = 0; column < target.cols(); ++column) {
                if (target(row, column) != 0.0) {
                    if (!labels.empty()) {
                        labels.push_back(',');
                    }
                    labels += format_double(static_cast<double>(column));
                }
            }
        } else {
            labels = format_double(target(row, 0));
        }
        std::string entries;
        for (Eigen::Index column = 0; column < features.cols(); ++column) {
            const double value = features(row, column);
            if (value == 0.0) {
                continue;
            }
            if (!entries.empty()) {
                entries.push_back(' ');
            }
            entries += std::to_string(static_cast<int>(column) + index_base);
            entries.push_back(':');
            entries += format_double(value);
        }
        output << labels;
        if (query != nullptr) {
            output << " qid:" << static_cast<long long>(std::llround((*query)(row)));
        }
        output << ' ' << entries << '\n';
    }
}

} // namespace datasets
} // namespace ingenuityml
