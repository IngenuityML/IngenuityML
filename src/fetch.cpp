#include "ingenuityml/datasets.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <utility>
#include <vector>
#include <sys/wait.h>

namespace ingenuityml {
namespace datasets {
namespace {

std::string filter_filename(const std::string& input, bool keep_dots) {
    std::string replaced;
    replaced.reserve(input.size());
    for (unsigned char character : input) {
        const char lower = static_cast<char>(std::tolower(character));
        const bool word = std::isalnum(character) || lower == '_';
        const bool kept = word || lower == ' ' || lower == '-' || (keep_dots && lower == '.');
        replaced.push_back(kept ? lower : '_');
    }
    std::string collapsed;
    for (size_t index = 0; index < replaced.size();) {
        if (replaced[index] == ' ' || replaced[index] == '-') {
            collapsed.push_back('-');
            while (index < replaced.size() && (replaced[index] == ' ' || replaced[index] == '-')) {
                ++index;
            }
        } else {
            collapsed.push_back(replaced[index]);
            ++index;
        }
    }
    size_t begin = 0;
    while (begin < collapsed.size() &&
           (collapsed[begin] == '-' || collapsed[begin] == '_' || collapsed[begin] == '.')) {
        ++begin;
    }
    size_t end = collapsed.size();
    while (end > begin && (collapsed[end - 1] == '-' || collapsed[end - 1] == '_' || collapsed[end - 1] == '.')) {
        --end;
    }
    return collapsed.substr(begin, end - begin);
}

std::pair<std::string, std::string> folder_and_filename(const std::string& url) {
    const auto scheme = url.find("://");
    if (scheme == std::string::npos) {
        throw std::invalid_argument("Invalid URL: " + url);
    }
    const size_t host_begin = scheme + 3;
    const size_t host_end = url.find_first_of("/:?", host_begin);
    if (host_end == host_begin) {
        throw std::invalid_argument("Invalid URL: " + url);
    }
    const std::string host = url.substr(host_begin, (host_end == std::string::npos ? url.size() : host_end) - host_begin);
    if (host.empty()) {
        throw std::invalid_argument("Invalid URL: " + url);
    }
    std::string path;
    const size_t slash = url.find('/', host_begin);
    if (slash != std::string::npos) {
        path = url.substr(slash);
        const auto query = path.find('?');
        if (query != std::string::npos) {
            path.resize(query);
        }
    }
    std::string folder = filter_filename(host, true);
    std::string filename;
    if (path.find('/') != std::string::npos) {
        const auto split = path.rfind('/');
        const std::string base = filter_filename(path.substr(0, split), false);
        filename = filter_filename(path.substr(split + 1), true);
        if (!base.empty()) {
            folder += "/" + base;
        }
    } else {
        filename = filter_filename(path, true);
    }
    if (filename.empty()) {
        filename = "downloaded_file";
    }
    return {folder, filename};
}

std::string sha256_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not read " + path.string());
    }
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    char buffer[1 << 16];
    while (input) {
        input.read(buffer, sizeof(buffer));
        if (input.gcount() > 0) {
            CC_SHA256_Update(&context, buffer, static_cast<CC_LONG>(input.gcount()));
        }
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    std::string hex(CC_SHA256_DIGEST_LENGTH * 2, '0');
    static const char* digits = "0123456789abcdef";
    for (int index = 0; index < CC_SHA256_DIGEST_LENGTH; ++index) {
        hex[static_cast<size_t>(index) * 2] = digits[digest[index] >> 4];
        hex[static_cast<size_t>(index) * 2 + 1] = digits[digest[index] & 0x0f];
    }
    return hex;
}

bool checksum_matches(const std::string& actual, const std::string& expected) {
    if (actual.size() != expected.size()) {
        return false;
    }
    for (size_t index = 0; index < actual.size(); ++index) {
        if (std::tolower(static_cast<unsigned char>(actual[index])) !=
            std::tolower(static_cast<unsigned char>(expected[index]))) {
            return false;
        }
    }
    return true;
}

void download_url(const std::string& url, const std::filesystem::path& destination, int n_retries, double delay) {
    for (int attempt = 0;; ++attempt) {
        const pid_t child = fork();
        if (child < 0) {
            throw std::runtime_error("could not start curl");
        }
        if (child == 0) {
            execlp("curl", "curl", "-fsSL", "-o", destination.c_str(), url.c_str(), nullptr);
            _exit(127);
        }
        int status = 0;
        waitpid(child, &status, 0);
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            return;
        }
        if (attempt >= n_retries) {
            throw std::runtime_error("failed to download " + url);
        }
        std::this_thread::sleep_for(std::chrono::duration<double>(delay));
    }
}

std::vector<unsigned char> gunzip(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not read " + path.string());
    }
    std::vector<unsigned char> compressed((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    z_stream stream{};
    if (inflateInit2(&stream, 16 + MAX_WBITS) != Z_OK) {
        throw std::runtime_error("could not open gzip archive " + path.string());
    }
    if (compressed.size() > std::numeric_limits<uInt>::max()) {
        throw std::runtime_error("gzip archive is too large");
    }
    stream.next_in = compressed.data();
    stream.avail_in = static_cast<uInt>(compressed.size());
    std::vector<unsigned char> plain;
    unsigned char chunk[1 << 15];
    int result = Z_OK;
    while (result != Z_STREAM_END) {
        stream.next_out = chunk;
        stream.avail_out = sizeof(chunk);
        result = inflate(&stream, Z_NO_FLUSH);
        if (result != Z_OK && result != Z_STREAM_END) {
            inflateEnd(&stream);
            throw std::runtime_error("could not decompress " + path.string());
        }
        plain.insert(plain.end(), chunk, chunk + (sizeof(chunk) - stream.avail_out));
    }
    inflateEnd(&stream);
    return plain;
}

std::string tar_member(const std::vector<unsigned char>& archive, const std::string& suffix) {
    size_t offset = 0;
    while (offset + 512 <= archive.size()) {
        const unsigned char* header = archive.data() + offset;
        const bool empty = std::all_of(header, header + 512, [](unsigned char byte) { return byte == 0; });
        if (empty) {
            break;
        }
        std::string name(reinterpret_cast<const char*>(header), 100);
        name.resize(name.find('\0'));
        std::string prefix;
        if (std::memcmp(header + 257, "ustar", 5) == 0) {
            prefix.assign(reinterpret_cast<const char*>(header + 345), 155);
            prefix.resize(prefix.find('\0'));
        }
        if (!prefix.empty()) {
            name = prefix + "/" + name;
        }
        size_t size = 0;
        for (int index = 124; index < 136 && header[index] >= '0' && header[index] <= '7'; ++index) {
            size = size * 8 + static_cast<size_t>(header[index] - '0');
        }
        const char type = static_cast<char>(header[156]);
        offset += 512;
        if (offset + size > archive.size()) {
            throw std::runtime_error("truncated tar member " + name);
        }
        if ((type == '0' || type == '\0') && name.size() >= suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            return std::string(reinterpret_cast<const char*>(archive.data() + offset), size);
        }
        offset += (size + 511) / 512 * 512;
    }
    throw std::runtime_error("archive does not contain " + suffix);
}

MatrixXd read_housing_table(const std::string& text) {
    std::vector<double> values;
    std::istringstream lines(text);
    std::string line;
    int columns = 0;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        int count = 0;
        std::stringstream fields(line);
        std::string field;
        while (std::getline(fields, field, ',')) {
            size_t consumed = 0;
            values.push_back(std::stod(field, &consumed));
            ++count;
        }
        if (columns == 0) {
            columns = count;
        } else if (count != columns) {
            throw std::runtime_error("California housing rows do not have a constant width");
        }
    }
    if (columns != 9 || values.empty()) {
        throw std::runtime_error("California housing table does not have 9 columns");
    }
    const int rows = static_cast<int>(values.size() / static_cast<size_t>(columns));
    static const int order[] = {8, 7, 2, 3, 4, 5, 6, 1, 0};
    MatrixXd table(rows, 9);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < 9; ++column) {
            table(row, column) = values[static_cast<size_t>(row) * 9 + static_cast<size_t>(order[column])];
        }
    }
    return table;
}

CaliforniaHousing finish_housing(const MatrixXd& raw) {
    CaliforniaHousing housing;
    housing.target = raw.col(0) / 100000.0;
    housing.data = raw.rightCols(8);
    const VectorXd households = housing.data.col(5);
    housing.data.col(2).array() /= households.array();
    housing.data.col(3).array() /= households.array();
    housing.data.col(5) = housing.data.col(4).array() / households.array();
    housing.feature_names = {"MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude",
                             "Longitude"};
    housing.target_names = {"MedHouseVal"};
    return housing;
}

void write_table(const std::filesystem::path& path, const MatrixXd& table) {
    std::ofstream output(path, std::ios::binary);
    const int rows = static_cast<int>(table.rows());
    const int columns = static_cast<int>(table.cols());
    output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    output.write(reinterpret_cast<const char*>(&columns), sizeof(columns));
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const double value = table(row, column);
            output.write(reinterpret_cast<const char*>(&value), sizeof(value));
        }
    }
}

MatrixXd read_table(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    int rows = 0;
    int columns = 0;
    input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    input.read(reinterpret_cast<char*>(&columns), sizeof(columns));
    MatrixXd table(rows, columns);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            double value = 0.0;
            input.read(reinterpret_cast<char*>(&value), sizeof(value));
            table(row, column) = value;
        }
    }
    if (!input) {
        throw std::runtime_error("could not read California housing cache");
    }
    return table;
}

bool python_space(unsigned char character) {
    return character == 9 || character == 10 || character == 11 || character == 12 || character == 13 ||
           character == 28 || character == 29 || character == 30 || character == 31 || character == 32 ||
           character == 133 || character == 160;
}

std::string python_strip(const std::string& text) {
    size_t begin = 0;
    while (begin < text.size() && python_space(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && python_space(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(begin, end - begin);
}

std::string strip_hyphens(const std::string& text) {
    size_t begin = 0;
    while (begin < text.size() && text[begin] == '-') {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && text[end - 1] == '-') {
        --end;
    }
    return text.substr(begin, end - begin);
}

std::vector<std::string> split_newline(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (true) {
        const auto position = text.find('\n', start);
        if (position == std::string::npos) {
            lines.push_back(text.substr(start));
            break;
        }
        lines.push_back(text.substr(start, position - start));
        start = position + 1;
    }
    return lines;
}

std::string join_newline(const std::vector<std::string>& lines) {
    std::string joined;
    for (size_t index = 0; index < lines.size(); ++index) {
        if (index > 0) {
            joined.push_back('\n');
        }
        joined += lines[index];
    }
    return joined;
}

std::string strip_newsgroup_header(const std::string& text) {
    const auto position = text.find("\n\n");
    if (position == std::string::npos) {
        return "";
    }
    return text.substr(position + 2);
}

std::string strip_newsgroup_footer(const std::string& text) {
    const std::vector<std::string> lines = split_newline(python_strip(text));
    int line_number = 0;
    for (int index = static_cast<int>(lines.size()) - 1; index >= 0; --index) {
        line_number = index;
        if (strip_hyphens(python_strip(lines[static_cast<size_t>(index)])).empty()) {
            break;
        }
    }
    if (line_number > 0) {
        return join_newline(std::vector<std::string>(lines.begin(), lines.begin() + line_number));
    }
    return text;
}

bool quote_line(const std::string& line) {
    if (!line.empty() && (line[0] == '|' || line[0] == '>')) {
        return true;
    }
    if (line.rfind("In article", 0) == 0 || line.rfind("Quoted from", 0) == 0) {
        return true;
    }
    return line.find("writes in") != std::string::npos || line.find("writes:") != std::string::npos ||
           line.find("wrote:") != std::string::npos || line.find("says:") != std::string::npos ||
           line.find("said:") != std::string::npos;
}

std::string strip_newsgroup_quoting(const std::string& text) {
    const std::vector<std::string> lines = split_newline(text);
    std::vector<std::string> kept;
    kept.reserve(lines.size());
    for (const std::string& line : lines) {
        if (!quote_line(line)) {
            kept.push_back(line);
        }
    }
    return join_newline(kept);
}

bool safe_tar_name(const std::string& name) {
    if (name.empty() || name[0] == '/') {
        return false;
    }
    const std::filesystem::path path(name);
    for (const auto& part : path) {
        if (part == "..") {
            return false;
        }
    }
    return true;
}

void extract_tar_gz(const std::filesystem::path& archive_path, const std::filesystem::path& destination) {
    const std::vector<unsigned char> archive = gunzip(archive_path);
    size_t offset = 0;
    while (offset + 512 <= archive.size()) {
        const unsigned char* header = archive.data() + offset;
        const bool empty = std::all_of(header, header + 512, [](unsigned char byte) { return byte == 0; });
        if (empty) {
            break;
        }
        std::string name(reinterpret_cast<const char*>(header), 100);
        const auto name_end = name.find('\0');
        if (name_end != std::string::npos) {
            name.resize(name_end);
        }
        if (std::memcmp(header + 257, "ustar", 5) == 0) {
            std::string prefix(reinterpret_cast<const char*>(header + 345), 155);
            const auto prefix_end = prefix.find('\0');
            if (prefix_end != std::string::npos) {
                prefix.resize(prefix_end);
            }
            if (!prefix.empty()) {
                name = prefix + "/" + name;
            }
        }
        size_t size = 0;
        for (int index = 124; index < 136 && header[index] >= '0' && header[index] <= '7'; ++index) {
            size = size * 8 + static_cast<size_t>(header[index] - '0');
        }
        const char type = static_cast<char>(header[156]);
        offset += 512;
        if (offset + size > archive.size()) {
            throw std::runtime_error("truncated tar member " + name);
        }
        if (!safe_tar_name(name)) {
            throw std::runtime_error("tar member escapes the destination: " + name);
        }
        const std::filesystem::path output = destination / name;
        if (type == '5') {
            std::filesystem::create_directories(output);
        } else if (type == '0' || type == '\0') {
            std::filesystem::create_directories(output.parent_path());
            std::ofstream file(output, std::ios::binary);
            if (!file) {
                throw std::runtime_error("could not write " + output.string());
            }
            file.write(reinterpret_cast<const char*>(archive.data() + offset), static_cast<std::streamsize>(size));
            if (!file) {
                throw std::runtime_error("could not write " + output.string());
            }
        }
        offset += (size + 511) / 512 * 512;
    }
}

TwentyNewsgroups from_loaded(const LoadedFiles& loaded) {
    TwentyNewsgroups bunch;
    bunch.data = loaded.data;
    bunch.target = loaded.target;
    bunch.filenames = loaded.filenames;
    bunch.target_names = loaded.target_names;
    return bunch;
}

void keep(TwentyNewsgroups& bunch, const std::vector<int>& indices) {
    TwentyNewsgroups next;
    next.target_names = bunch.target_names;
    next.data.reserve(indices.size());
    next.target.reserve(indices.size());
    next.filenames.reserve(indices.size());
    for (int index : indices) {
        next.data.push_back(std::move(bunch.data[static_cast<size_t>(index)]));
        next.target.push_back(bunch.target[static_cast<size_t>(index)]);
        next.filenames.push_back(std::move(bunch.filenames[static_cast<size_t>(index)]));
    }
    bunch = std::move(next);
}

} // namespace

std::string fetch_file(const std::string& url, const std::string* folder, const std::string* local_filename,
                       const std::string* sha256, int n_retries, double delay) {
    if (n_retries < 1) {
        throw std::invalid_argument("n_retries must be at least 1");
    }
    if (!(delay > 0.0)) {
        throw std::invalid_argument("delay must be positive");
    }
    const auto derived = folder_and_filename(url);
    std::string filename = local_filename == nullptr ? derived.second : *local_filename;
    if (local_filename != nullptr) {
        const std::filesystem::path as_path(filename);
        if (filename.empty() || filename == ".." || as_path.filename() != filename) {
            throw std::invalid_argument("`local_filename` should be a filename, not a path, got " + filename);
        }
    }
    std::filesystem::path directory;
    if (folder == nullptr) {
        directory = std::filesystem::path(get_data_home(nullptr)) / derived.first;
        std::filesystem::create_directories(directory);
    } else {
        directory = *folder;
        std::filesystem::create_directories(directory);
    }
    const std::filesystem::path destination = directory / filename;
    if (std::filesystem::exists(destination)) {
        if (sha256 == nullptr || checksum_matches(sha256_file(destination), *sha256)) {
            return destination.string();
        }
    }
    std::string pattern = (directory / (filename + ".part_XXXXXX")).string();
    const int descriptor = mkstemp(pattern.data());
    if (descriptor < 0) {
        throw std::runtime_error("could not create a temporary download file");
    }
    close(descriptor);
    const std::filesystem::path temporary(pattern);
    try {
        download_url(url, temporary, n_retries, delay);
        if (sha256 != nullptr) {
            const std::string actual = sha256_file(temporary);
            if (!checksum_matches(actual, *sha256)) {
                throw std::runtime_error("The SHA256 checksum of " + filename + " (" + actual +
                                         ") differs from expected (" + *sha256 + ").");
            }
        }
        std::filesystem::rename(temporary, destination);
    } catch (...) {
        std::filesystem::remove(temporary);
        throw;
    }
    return destination.string();
}

CaliforniaHousing fetch_california_housing(const std::string* data_home, bool download_if_missing, int n_retries,
                                           double delay) {
    const std::filesystem::path home = get_data_home(data_home);
    const std::filesystem::path cache = home / "cal_housing.table";
    if (std::filesystem::exists(cache)) {
        return finish_housing(read_table(cache));
    }
    if (!download_if_missing) {
        throw std::runtime_error("Data not found and `download_if_missing` is False");
    }
    const std::string checksum = "aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681";
    const std::string filename = "cal_housing.tgz";
    const std::string home_string = home.string();
    const std::string archive = fetch_file("https://ndownloader.figshare.com/files/5976036", &home_string, &filename,
                                           &checksum, n_retries, delay);
    const MatrixXd table = read_housing_table(tar_member(gunzip(archive), "CaliforniaHousing/cal_housing.data"));
    write_table(cache, table);
    std::filesystem::remove(archive);
    return finish_housing(table);
}

namespace {

uint32_t read_uint32(const unsigned char* bytes, bool little_endian) {
    if (little_endian) {
        return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
               (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
    }
    return (static_cast<uint32_t>(bytes[0]) << 24) | (static_cast<uint32_t>(bytes[1]) << 16) |
           (static_cast<uint32_t>(bytes[2]) << 8) | static_cast<uint32_t>(bytes[3]);
}

struct MatTag {
    uint32_t type = 0;
    uint32_t size = 0;
    const unsigned char* data = nullptr;
    size_t next = 0;
};

MatTag read_mat_tag(const unsigned char* bytes, size_t length, size_t offset, bool little_endian) {
    if (offset + 8 > length) {
        throw std::runtime_error("truncated MATLAB element");
    }
    const uint32_t first = read_uint32(bytes + offset, little_endian);
    const uint32_t second = read_uint32(bytes + offset + 4, little_endian);
    MatTag tag;
    if (first >= 1 && first <= 18) {
        tag.type = first;
        tag.size = second;
        tag.data = bytes + offset + 8;
        if (offset + 8 + tag.size > length) {
            throw std::runtime_error("truncated MATLAB element");
        }
        tag.next = offset + 8 + ((static_cast<size_t>(tag.size) + 7) & ~size_t{7});
        return tag;
    }
    const uint32_t small_type = little_endian ? (first & 0xffff) : (first >> 16);
    const uint32_t small_size = little_endian ? (first >> 16) : (first & 0xffff);
    if (small_type < 1 || small_type > 18 || small_size > 4) {
        throw std::runtime_error("unrecognized MATLAB element");
    }
    tag.type = small_type;
    tag.size = small_size;
    tag.data = bytes + offset + 4;
    tag.next = offset + 8;
    return tag;
}

std::vector<uint8_t> read_faces_matrix(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::vector<unsigned char> file((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (file.size() < 128 || std::string(reinterpret_cast<const char*>(file.data()), 6) != "MATLAB") {
        throw std::runtime_error("Olivetti file is not a MATLAB 5 matrix");
    }
    const bool little_endian = file[126] == 'I' && file[127] == 'M';
    size_t offset = 128;
    while (offset + 8 <= file.size()) {
        const MatTag element = read_mat_tag(file.data(), file.size(), offset, little_endian);
        offset = element.next;
        if (element.type != 14) {
            continue;
        }
        size_t cursor = 0;
        const unsigned char* payload = element.data;
        const MatTag flags = read_mat_tag(payload, element.size, cursor, little_endian);
        cursor = flags.next;
        const MatTag dimensions = read_mat_tag(payload, element.size, cursor, little_endian);
        cursor = dimensions.next;
        const MatTag name = read_mat_tag(payload, element.size, cursor, little_endian);
        cursor = name.next;
        const MatTag values = read_mat_tag(payload, element.size, cursor, little_endian);
        const std::string array_name(reinterpret_cast<const char*>(name.data), name.size);
        if (array_name != "faces") {
            continue;
        }
        if (dimensions.size < 8) {
            throw std::runtime_error("Olivetti faces matrix does not have two dimensions");
        }
        const uint32_t rows = read_uint32(dimensions.data, little_endian);
        const uint32_t columns = read_uint32(dimensions.data + 4, little_endian);
        if (rows != 4096 || columns != 400 || values.type != 2 || values.size != rows * columns) {
            throw std::runtime_error("Olivetti faces matrix is not 4096 by 400 uint8 values");
        }
        return std::vector<uint8_t>(values.data, values.data + values.size);
    }
    throw std::runtime_error("Olivetti file does not contain the faces matrix");
}

OlivettiFaces scale_faces(const std::vector<uint8_t>& pixels, bool shuffle, int random_state) {
    float minimum = static_cast<float>(pixels.front());
    float maximum = minimum;
    for (uint8_t value : pixels) {
        const float sample = static_cast<float>(value);
        minimum = std::min(minimum, sample);
        maximum = std::max(maximum, sample);
    }
    constexpr int kImages = 400;
    constexpr int kSide = 64;
    OlivettiFaces faces;
    faces.n_samples = kImages;
    faces.images.resize(static_cast<size_t>(kImages) * kSide * kSide);
    faces.data.resize(faces.images.size());
    faces.target.resize(kImages);
    for (int image = 0; image < kImages; ++image) {
        faces.target[static_cast<size_t>(image)] = image / 10;
        for (int row = 0; row < kSide; ++row) {
            for (int column = 0; column < kSide; ++column) {
                const float value =
                    (static_cast<float>(pixels[static_cast<size_t>(row + column * kSide + image * kSide * kSide)]) -
                     minimum) /
                    maximum;
                const size_t image_index =
                    (static_cast<size_t>(image) * kSide + static_cast<size_t>(row)) * kSide + static_cast<size_t>(column);
                faces.images[image_index] = value;
                faces.data[image_index] = value;
            }
        }
    }
    if (shuffle) {
        const std::vector<int> order = numpy_permutation(kImages, random_state);
        OlivettiFaces shuffled = faces;
        for (int index = 0; index < kImages; ++index) {
            const int source = order[static_cast<size_t>(index)];
            shuffled.target[static_cast<size_t>(index)] = faces.target[static_cast<size_t>(source)];
            std::copy_n(faces.images.begin() + static_cast<std::ptrdiff_t>(source) * kSide * kSide, kSide * kSide,
                        shuffled.images.begin() + static_cast<std::ptrdiff_t>(index) * kSide * kSide);
            std::copy_n(faces.data.begin() + static_cast<std::ptrdiff_t>(source) * kSide * kSide, kSide * kSide,
                        shuffled.data.begin() + static_cast<std::ptrdiff_t>(index) * kSide * kSide);
        }
        faces = std::move(shuffled);
    }
    return faces;
}

} // namespace

OlivettiFaces fetch_olivetti_faces(const std::string* data_home, bool shuffle, int random_state, bool download_if_missing,
                                   int n_retries, double delay) {
    const std::filesystem::path home = get_data_home(data_home);
    const std::filesystem::path cache = home / "olivetti.u8";
    std::vector<uint8_t> pixels;
    if (std::filesystem::exists(cache)) {
        std::ifstream input(cache, std::ios::binary);
        pixels.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
        if (pixels.size() != 4096u * 400u) {
            throw std::runtime_error("Olivetti cache has an unexpected size");
        }
    } else {
        if (!download_if_missing) {
            throw std::runtime_error("Data not found and `download_if_missing` is False");
        }
        const std::string checksum = "b612fb967f2dc77c9c62d3e1266e0c73d5fca46a4b8906c18e454d41af987794";
        const std::string filename = "olivettifaces.mat";
        const std::string home_string = home.string();
        const std::string archive = fetch_file("https://ndownloader.figshare.com/files/5976027", &home_string, &filename,
                                               &checksum, n_retries, delay);
        pixels = read_faces_matrix(archive);
        std::ofstream output(cache, std::ios::binary);
        output.write(reinterpret_cast<const char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
        std::filesystem::remove(archive);
    }
    return scale_faces(pixels, shuffle, random_state);
}

TwentyNewsgroups fetch_20newsgroups(const std::string* data_home, const std::string& subset,
                                    const std::vector<std::string>* categories, bool shuffle, int random_state,
                                    const std::vector<std::string>& remove, bool download_if_missing, int n_retries,
                                    double delay) {
    if (n_retries < 1) {
        throw std::invalid_argument("n_retries must be at least 1");
    }
    if (!(delay > 0.0)) {
        throw std::invalid_argument("delay must be positive");
    }
    if (subset != "train" && subset != "test" && subset != "all") {
        throw std::invalid_argument("subset must be 'train', 'test', or 'all'");
    }
    const std::filesystem::path home = get_data_home(data_home);
    const std::filesystem::path root = home / "20news_home";
    const std::filesystem::path train_dir = root / "20news-bydate-train";
    const std::filesystem::path test_dir = root / "20news-bydate-test";
    if (!std::filesystem::is_directory(train_dir) || !std::filesystem::is_directory(test_dir)) {
        if (!download_if_missing) {
            throw std::runtime_error("20Newsgroups dataset not found");
        }
        const std::string checksum = "8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610";
        const std::string filename = "20news-bydate.tar.gz";
        const std::string home_string = home.string();
        const std::string archive = fetch_file("https://ndownloader.figshare.com/files/5975967", &home_string,
                                               &filename, &checksum, n_retries, delay);
        std::filesystem::remove_all(root);
        extract_tar_gz(archive, root);
        std::filesystem::remove(archive);
    }

    TwentyNewsgroups bunch;
    if (subset == "all") {
        const LoadedFiles train = load_files(train_dir.string(), nullptr, nullptr, true, true, 0, nullptr);
        const LoadedFiles test = load_files(test_dir.string(), nullptr, nullptr, true, true, 0, nullptr);
        bunch = from_loaded(train);
        bunch.data.insert(bunch.data.end(), test.data.begin(), test.data.end());
        bunch.target.insert(bunch.target.end(), test.target.begin(), test.target.end());
        bunch.filenames.insert(bunch.filenames.end(), test.filenames.begin(), test.filenames.end());
    } else {
        const std::filesystem::path& folder = subset == "train" ? train_dir : test_dir;
        bunch = from_loaded(load_files(folder.string(), nullptr, nullptr, true, true, 0, nullptr));
    }

    const bool drop_headers = std::find(remove.begin(), remove.end(), "headers") != remove.end();
    const bool drop_footers = std::find(remove.begin(), remove.end(), "footers") != remove.end();
    const bool drop_quotes = std::find(remove.begin(), remove.end(), "quotes") != remove.end();
    if (drop_headers || drop_footers || drop_quotes) {
        for (std::string& text : bunch.data) {
            if (drop_headers) {
                text = strip_newsgroup_header(text);
            }
            if (drop_footers) {
                text = strip_newsgroup_footer(text);
            }
            if (drop_quotes) {
                text = strip_newsgroup_quoting(text);
            }
        }
    }

    if (categories != nullptr) {
        std::vector<std::pair<int, std::string>> labels;
        labels.reserve(categories->size());
        for (const std::string& category : *categories) {
            const auto found = std::find(bunch.target_names.begin(), bunch.target_names.end(), category);
            if (found == bunch.target_names.end()) {
                throw std::invalid_argument(category + " is not a 20 newsgroups category");
            }
            labels.emplace_back(static_cast<int>(found - bunch.target_names.begin()), category);
        }
        std::sort(labels.begin(), labels.end());
        std::vector<int> label_ids;
        std::vector<std::string> ordered_names;
        label_ids.reserve(labels.size());
        for (const auto& label : labels) {
            label_ids.push_back(label.first);
            ordered_names.push_back(label.second);
        }
        std::vector<int> kept;
        for (size_t index = 0; index < bunch.target.size(); ++index) {
            if (std::binary_search(label_ids.begin(), label_ids.end(), bunch.target[index])) {
                kept.push_back(static_cast<int>(index));
            }
        }
        keep(bunch, kept);
        for (int& target : bunch.target) {
            target = static_cast<int>(std::lower_bound(label_ids.begin(), label_ids.end(), target) - label_ids.begin());
        }
        bunch.target_names = std::move(ordered_names);
    }

    if (shuffle && !bunch.target.empty()) {
        const std::vector<int> order = numpy_permutation(static_cast<int>(bunch.target.size()), random_state);
        keep(bunch, order);
    }
    return bunch;
}

namespace {

bool parse_integer_field(const char*& cursor, const char* end, double& value) {
    if (cursor >= end) {
        return false;
    }
    int sign = 1;
    if (*cursor == '+') {
        ++cursor;
    } else if (*cursor == '-') {
        sign = -1;
        ++cursor;
    }
    if (cursor >= end || *cursor < '0' || *cursor > '9') {
        return false;
    }
    std::int64_t magnitude = 0;
    while (cursor < end && *cursor >= '0' && *cursor <= '9') {
        magnitude = magnitude * 10 + (*cursor - '0');
        ++cursor;
    }
    value = static_cast<double>(sign < 0 ? -magnitude : magnitude);
    return true;
}

void parse_covtype_text(const std::string& text, std::vector<double>& values, std::vector<int>& target) {
    constexpr int kColumns = 55;
    const char* cursor = text.data();
    const char* end = cursor + text.size();
    values.clear();
    target.clear();
    values.reserve(581012u * 54u);
    target.reserve(581012u);
    while (cursor < end) {
        if (*cursor == '\n' || *cursor == '\r') {
            ++cursor;
            continue;
        }
        double fields[kColumns];
        for (int column = 0; column < kColumns; ++column) {
            if (!parse_integer_field(cursor, end, fields[column])) {
                throw std::runtime_error("covtype row is not 55 comma-separated integers");
            }
            if (column + 1 < kColumns) {
                if (cursor >= end || *cursor != ',') {
                    throw std::runtime_error("covtype row is not 55 comma-separated integers");
                }
                ++cursor;
            }
        }
        if (cursor < end && *cursor != '\n' && *cursor != '\r') {
            throw std::runtime_error("covtype row is not 55 comma-separated integers");
        }
        for (int column = 0; column < kColumns - 1; ++column) {
            values.push_back(fields[column]);
        }
        target.push_back(static_cast<int>(fields[kColumns - 1]));
    }
}

MatrixXd covtype_matrix(const std::vector<double>& values) {
    constexpr int kFeatures = 54;
    if (values.size() % static_cast<size_t>(kFeatures) != 0) {
        throw std::runtime_error("covtype cache has an unexpected width");
    }
    const Eigen::Index rows = static_cast<Eigen::Index>(values.size() / static_cast<size_t>(kFeatures));
    MatrixXd data(rows, kFeatures);
    for (Eigen::Index row = 0; row < rows; ++row) {
        for (int column = 0; column < kFeatures; ++column) {
            data(row, column) = values[static_cast<size_t>(row) * static_cast<size_t>(kFeatures) + static_cast<size_t>(column)];
        }
    }
    return data;
}

void write_covtype_cache(const std::filesystem::path& path, const MatrixXd& data, const std::vector<int>& target) {
    std::ofstream output(path, std::ios::binary);
    const int rows = static_cast<int>(data.rows());
    const int columns = static_cast<int>(data.cols());
    output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    output.write(reinterpret_cast<const char*>(&columns), sizeof(columns));
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const double value = data(row, column);
            output.write(reinterpret_cast<const char*>(&value), sizeof(value));
        }
    }
    output.write(reinterpret_cast<const char*>(target.data()), static_cast<std::streamsize>(target.size() * sizeof(int)));
    if (!output) {
        throw std::runtime_error("could not write covertype cache");
    }
}

CoverType read_covtype_cache(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    int rows = 0;
    int columns = 0;
    input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    input.read(reinterpret_cast<char*>(&columns), sizeof(columns));
    if (!input || rows < 0 || columns != 54) {
        throw std::runtime_error("covertype cache has an unexpected size");
    }
    CoverType cover;
    cover.data.resize(rows, columns);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            double value = 0.0;
            input.read(reinterpret_cast<char*>(&value), sizeof(value));
            cover.data(row, column) = value;
        }
    }
    cover.target.resize(static_cast<size_t>(rows));
    input.read(reinterpret_cast<char*>(cover.target.data()), static_cast<std::streamsize>(cover.target.size() * sizeof(int)));
    if (!input) {
        throw std::runtime_error("could not read covertype cache");
    }
    return cover;
}

std::vector<std::string> covertype_feature_names() {
    std::vector<std::string> names = {"Elevation",
                                      "Aspect",
                                      "Slope",
                                      "Horizontal_Distance_To_Hydrology",
                                      "Vertical_Distance_To_Hydrology",
                                      "Horizontal_Distance_To_Roadways",
                                      "Hillshade_9am",
                                      "Hillshade_Noon",
                                      "Hillshade_3pm",
                                      "Horizontal_Distance_To_Fire_Points"};
    for (int index = 0; index < 4; ++index) {
        names.push_back("Wilderness_Area_" + std::to_string(index));
    }
    for (int index = 0; index < 40; ++index) {
        names.push_back("Soil_Type_" + std::to_string(index));
    }
    return names;
}

} // namespace

CoverType fetch_covtype(const std::string* data_home, bool download_if_missing, bool shuffle, int random_state,
                        int n_retries, double delay) {
    if (n_retries < 1) {
        throw std::invalid_argument("n_retries must be at least 1");
    }
    if (!(delay > 0.0)) {
        throw std::invalid_argument("delay must be positive");
    }
    const std::filesystem::path home = get_data_home(data_home);
    const std::filesystem::path directory = home / "covertype";
    const std::filesystem::path cache = directory / "covtype.table";
    CoverType cover;
    if (std::filesystem::exists(cache)) {
        cover = read_covtype_cache(cache);
    } else {
        if (!download_if_missing) {
            throw std::runtime_error("Data not found and `download_if_missing` is False");
        }
        const std::string checksum = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771";
        const std::string filename = "covtype.data.gz";
        const std::string directory_string = directory.string();
        const std::string archive = fetch_file("https://ndownloader.figshare.com/files/5976039", &directory_string,
                                               &filename, &checksum, n_retries, delay);
        const std::vector<unsigned char> plain = gunzip(archive);
        const std::string text(reinterpret_cast<const char*>(plain.data()), plain.size());
        std::vector<double> values;
        parse_covtype_text(text, values, cover.target);
        cover.data = covtype_matrix(values);
        values.clear();
        values.shrink_to_fit();
        std::filesystem::create_directories(directory);
        const std::filesystem::path temporary = directory / "covtype.table.partial";
        write_covtype_cache(temporary, cover.data, cover.target);
        std::filesystem::rename(temporary, cache);
        std::filesystem::remove(archive);
    }
    cover.feature_names = covertype_feature_names();
    cover.target_names = {"Cover_Type"};
    if (shuffle) {
        const std::vector<int> order = numpy_permutation(static_cast<int>(cover.data.rows()), random_state);
        MatrixXd shuffled(cover.data.rows(), cover.data.cols());
        std::vector<int> shuffled_target(cover.target.size());
        for (Eigen::Index row = 0; row < cover.data.rows(); ++row) {
            const Eigen::Index source = order[static_cast<size_t>(row)];
            shuffled.row(row) = cover.data.row(source);
            shuffled_target[static_cast<size_t>(row)] = cover.target[static_cast<size_t>(source)];
        }
        cover.data = std::move(shuffled);
        cover.target = std::move(shuffled_target);
    }
    return cover;
}

namespace {

std::uint16_t read_le16(const unsigned char* data) {
    return static_cast<std::uint16_t>(data[0] | (data[1] << 8));
}

std::uint32_t read_le32(const unsigned char* data) {
    return static_cast<std::uint32_t>(data[0] | (data[1] << 8) | (data[2] << 16) | (data[3] << 24));
}

std::vector<unsigned char> inflate_raw(const unsigned char* data, std::uint32_t compressed, std::uint32_t uncompressed) {
    z_stream stream{};
    if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) {
        throw std::runtime_error("could not open a zip member");
    }
    stream.next_in = const_cast<unsigned char*>(data);
    stream.avail_in = compressed;
    std::vector<unsigned char> plain(uncompressed);
    stream.next_out = plain.data();
    stream.avail_out = uncompressed;
    const int result = inflate(&stream, Z_FINISH);
    inflateEnd(&stream);
    if (result != Z_STREAM_END || stream.total_out != uncompressed) {
        throw std::runtime_error("could not decompress a zip member");
    }
    return plain;
}

struct ZipMember {
    std::string name;
    std::vector<unsigned char> data;
};

std::vector<ZipMember> read_zip(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not read " + path.string());
    }
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    std::vector<ZipMember> members;
    size_t offset = 0;
    while (offset + 30 <= bytes.size()) {
        if (read_le32(bytes.data() + offset) != 0x04034b50u) {
            break;
        }
        const std::uint16_t flags = read_le16(bytes.data() + offset + 6);
        const std::uint16_t method = read_le16(bytes.data() + offset + 8);
        const std::uint32_t compressed = read_le32(bytes.data() + offset + 18);
        const std::uint32_t uncompressed = read_le32(bytes.data() + offset + 22);
        const std::uint16_t name_length = read_le16(bytes.data() + offset + 26);
        const std::uint16_t extra_length = read_le16(bytes.data() + offset + 28);
        offset += 30;
        if (flags & 0x8) {
            throw std::runtime_error("zip data descriptors are not supported");
        }
        if (offset + name_length + extra_length + compressed > bytes.size()) {
            throw std::runtime_error("truncated zip member");
        }
        std::string name(reinterpret_cast<const char*>(bytes.data() + offset), name_length);
        offset += static_cast<size_t>(name_length) + extra_length;
        std::vector<unsigned char> data;
        if (method == 0) {
            data.assign(bytes.begin() + static_cast<std::ptrdiff_t>(offset),
                        bytes.begin() + static_cast<std::ptrdiff_t>(offset + compressed));
        } else if (method == 8) {
            data = inflate_raw(bytes.data() + offset, compressed, uncompressed);
        } else {
            throw std::runtime_error("unsupported zip compression for " + name);
        }
        offset += compressed;
        if (!name.empty() && name.back() == '/') {
            continue;
        }
        members.push_back(ZipMember{std::move(name), std::move(data)});
    }
    return members;
}

std::string trim_ascii(const std::string& text) {
    size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(begin, end - begin);
}

float parse_float32(const std::string& text) {
    const std::string field = trim_ascii(text);
    char* end = nullptr;
    const double value = std::strtod(field.c_str(), &end);
    if (field.empty() || end != field.c_str() + field.size()) {
        throw std::runtime_error("could not parse species coordinate " + field);
    }
    return static_cast<float>(value);
}

std::vector<SpeciesPoint> parse_species_csv(const std::vector<unsigned char>& bytes) {
    const std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::vector<SpeciesPoint> points;
    size_t start = 0;
    bool header = true;
    while (start <= text.size()) {
        const size_t end = text.find('\n', start);
        std::string line = text.substr(start, (end == std::string::npos ? text.size() : end) - start);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (end == std::string::npos) {
            start = text.size() + 1;
        } else {
            start = end + 1;
        }
        if (header) {
            header = false;
            continue;
        }
        if (trim_ascii(line).empty()) {
            continue;
        }
        const size_t first = line.find(',');
        const size_t second = first == std::string::npos ? std::string::npos : line.find(',', first + 1);
        if (first == std::string::npos || second == std::string::npos || line.find(',', second + 1) != std::string::npos) {
            throw std::runtime_error("species record is not species,longitude,latitude");
        }
        SpeciesPoint point;
        const std::string species = trim_ascii(line.substr(0, first));
        const size_t count = std::min(species.size(), point.species.size());
        std::copy_n(species.begin(), count, point.species.begin());
        point.longitude = parse_float32(line.substr(first + 1, second - first - 1));
        point.latitude = parse_float32(line.substr(second + 1));
        points.push_back(point);
        if (end == std::string::npos) {
            break;
        }
    }
    return points;
}

std::vector<std::int16_t> parse_coverage_grid(const std::vector<unsigned char>& bytes) {
    const char* cursor = reinterpret_cast<const char*>(bytes.data());
    const char* end = cursor + bytes.size();
    int nodata = -9999;
    int nrows = 0;
    int ncols = 0;
    for (int line_index = 0; line_index < 6; ++line_index) {
        if (cursor >= end) {
            throw std::runtime_error("coverage header is truncated");
        }
        const char* line_end = cursor;
        while (line_end < end && *line_end != '\n') {
            ++line_end;
        }
        std::string line(cursor, line_end);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        cursor = line_end < end ? line_end + 1 : end;
        std::istringstream fields(line);
        std::string key;
        std::string value;
        fields >> key >> value;
        if (key == "ncols") {
            ncols = std::stoi(value);
        } else if (key == "nrows") {
            nrows = std::stoi(value);
        } else if (key == "NODATA_value") {
            nodata = static_cast<int>(std::strtod(value.c_str(), nullptr));
        }
    }
    if (nrows != 1592 || ncols != 1212) {
        throw std::runtime_error("coverage grid is not 1592 by 1212");
    }
    std::vector<std::int16_t> grid;
    grid.reserve(static_cast<size_t>(nrows) * static_cast<size_t>(ncols));
    while (cursor < end) {
        while (cursor < end && std::isspace(static_cast<unsigned char>(*cursor))) {
            ++cursor;
        }
        if (cursor >= end) {
            break;
        }
        int sign = 1;
        if (*cursor == '+' || *cursor == '-') {
            if (*cursor == '-') {
                sign = -1;
            }
            ++cursor;
        }
        if (cursor >= end || *cursor < '0' || *cursor > '9') {
            throw std::runtime_error("coverage value is not an integer");
        }
        int magnitude = 0;
        while (cursor < end && *cursor >= '0' && *cursor <= '9') {
            magnitude = magnitude * 10 + (*cursor - '0');
            ++cursor;
        }
        const int value = sign * magnitude;
        if (value < -32768 || value > 32767) {
            throw std::runtime_error("coverage value does not fit in int16");
        }
        grid.push_back(static_cast<std::int16_t>(value));
    }
    if (grid.size() != static_cast<size_t>(nrows) * static_cast<size_t>(ncols)) {
        throw std::runtime_error("coverage grid has an unexpected size");
    }
    if (nodata != -9999) {
        int row = nodata;
        if (row < 0) {
            row += nrows;
        }
        if (row < 0 || row >= nrows) {
            throw std::runtime_error("coverage NODATA row is outside the grid");
        }
        std::fill_n(grid.begin() + static_cast<std::ptrdiff_t>(row) * ncols, ncols, static_cast<std::int16_t>(-9999));
    }
    return grid;
}

void write_species_cache(const std::filesystem::path& path, const SpeciesDistributions& species) {
    std::ofstream output(path, std::ios::binary);
    const char magic[8] = {'I', 'M', 'L', 'S', 'P', '0', '1', '\n'};
    output.write(magic, sizeof(magic));
    const int counts[3] = {species.n_coverages, species.ny, species.nx};
    output.write(reinterpret_cast<const char*>(counts), sizeof(counts));
    output.write(reinterpret_cast<const char*>(species.coverages.data()),
                 static_cast<std::streamsize>(species.coverages.size() * sizeof(std::int16_t)));
    const int train_count = static_cast<int>(species.train.size());
    const int test_count = static_cast<int>(species.test.size());
    output.write(reinterpret_cast<const char*>(&train_count), sizeof(train_count));
    output.write(reinterpret_cast<const char*>(&test_count), sizeof(test_count));
    for (const SpeciesPoint& point : species.train) {
        output.write(point.species.data(), static_cast<std::streamsize>(point.species.size()));
        output.write(reinterpret_cast<const char*>(&point.longitude), sizeof(point.longitude));
        output.write(reinterpret_cast<const char*>(&point.latitude), sizeof(point.latitude));
    }
    for (const SpeciesPoint& point : species.test) {
        output.write(point.species.data(), static_cast<std::streamsize>(point.species.size()));
        output.write(reinterpret_cast<const char*>(&point.longitude), sizeof(point.longitude));
        output.write(reinterpret_cast<const char*>(&point.latitude), sizeof(point.latitude));
    }
    if (!output) {
        throw std::runtime_error("could not write species cache");
    }
}

SpeciesPoint read_species_point(std::ifstream& input) {
    SpeciesPoint point;
    input.read(point.species.data(), static_cast<std::streamsize>(point.species.size()));
    input.read(reinterpret_cast<char*>(&point.longitude), sizeof(point.longitude));
    input.read(reinterpret_cast<char*>(&point.latitude), sizeof(point.latitude));
    return point;
}

SpeciesDistributions read_species_cache(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    char magic[8];
    input.read(magic, sizeof(magic));
    int counts[3] = {0, 0, 0};
    input.read(reinterpret_cast<char*>(counts), sizeof(counts));
    if (!input || std::string(magic, sizeof(magic)) != "IMLSP01\n" || counts[0] < 1 || counts[1] != 1592 ||
        counts[2] != 1212) {
        throw std::runtime_error("species cache has an unexpected size");
    }
    SpeciesDistributions species;
    species.n_coverages = counts[0];
    species.ny = counts[1];
    species.nx = counts[2];
    species.coverages.resize(static_cast<size_t>(counts[0]) * static_cast<size_t>(counts[1]) * static_cast<size_t>(counts[2]));
    input.read(reinterpret_cast<char*>(species.coverages.data()),
               static_cast<std::streamsize>(species.coverages.size() * sizeof(std::int16_t)));
    int train_count = 0;
    int test_count = 0;
    input.read(reinterpret_cast<char*>(&train_count), sizeof(train_count));
    input.read(reinterpret_cast<char*>(&test_count), sizeof(test_count));
    if (!input || train_count < 0 || test_count < 0) {
        throw std::runtime_error("species cache has an unexpected size");
    }
    species.train.reserve(static_cast<size_t>(train_count));
    species.test.reserve(static_cast<size_t>(test_count));
    for (int index = 0; index < train_count; ++index) {
        species.train.push_back(read_species_point(input));
    }
    for (int index = 0; index < test_count; ++index) {
        species.test.push_back(read_species_point(input));
    }
    if (!input) {
        throw std::runtime_error("could not read species cache");
    }
    return species;
}

} // namespace

SpeciesDistributions fetch_species_distributions(const std::string* data_home, bool download_if_missing, int n_retries,
                                                 double delay) {
    if (n_retries < 1) {
        throw std::invalid_argument("n_retries must be at least 1");
    }
    if (!(delay > 0.0)) {
        throw std::invalid_argument("delay must be positive");
    }
    const std::filesystem::path home = get_data_home(data_home);
    const std::filesystem::path cache = home / "species_coverage.bin";
    if (std::filesystem::exists(cache)) {
        return read_species_cache(cache);
    }
    if (!download_if_missing) {
        throw std::runtime_error("Data not found and `download_if_missing` is False");
    }
    const std::string home_string = home.string();
    const std::string samples_checksum = "abb07ad284ac50d9e6d20f1c4211e0fd3c098f7f85955e89d321ee8efe37ac28";
    const std::string samples_name = "samples.zip";
    const std::string coverages_checksum = "4d862674d72e79d6cee77e63b98651ec7926043ba7d39dcb31329cf3f6073807";
    const std::string coverages_name = "coverages.zip";
    const std::string samples_path = fetch_file("https://ndownloader.figshare.com/files/5976075", &home_string,
                                                &samples_name, &samples_checksum, n_retries, delay);
    const std::string coverages_path = fetch_file("https://ndownloader.figshare.com/files/5976078", &home_string,
                                                  &coverages_name, &coverages_checksum, n_retries, delay);
    SpeciesDistributions species;
    for (const ZipMember& member : read_zip(samples_path)) {
        if (member.name.find("train") != std::string::npos) {
            species.train = parse_species_csv(member.data);
        }
        if (member.name.find("test") != std::string::npos) {
            species.test = parse_species_csv(member.data);
        }
    }
    for (const ZipMember& member : read_zip(coverages_path)) {
        const std::vector<std::int16_t> grid = parse_coverage_grid(member.data);
        species.coverages.insert(species.coverages.end(), grid.begin(), grid.end());
        ++species.n_coverages;
    }
    if (species.train.empty() || species.test.empty() || species.n_coverages == 0) {
        throw std::runtime_error("species archives did not contain train, test, and coverage grids");
    }
    const std::filesystem::path temporary = home / "species_coverage.bin.partial";
    write_species_cache(temporary, species);
    std::filesystem::rename(temporary, cache);
    std::filesystem::remove(samples_path);
    std::filesystem::remove(coverages_path);
    return species;
}

namespace {

const char* kdd_names[42] = {"duration",
                             "protocol_type",
                             "service",
                             "flag",
                             "src_bytes",
                             "dst_bytes",
                             "land",
                             "wrong_fragment",
                             "urgent",
                             "hot",
                             "num_failed_logins",
                             "logged_in",
                             "num_compromised",
                             "root_shell",
                             "su_attempted",
                             "num_root",
                             "num_file_creations",
                             "num_shells",
                             "num_access_files",
                             "num_outbound_cmds",
                             "is_host_login",
                             "is_guest_login",
                             "count",
                             "srv_count",
                             "serror_rate",
                             "srv_serror_rate",
                             "rerror_rate",
                             "srv_rerror_rate",
                             "same_srv_rate",
                             "diff_srv_rate",
                             "srv_diff_host_rate",
                             "dst_host_count",
                             "dst_host_srv_count",
                             "dst_host_same_srv_rate",
                             "dst_host_diff_srv_rate",
                             "dst_host_same_src_port_rate",
                             "dst_host_srv_diff_host_rate",
                             "dst_host_serror_rate",
                             "dst_host_srv_serror_rate",
                             "dst_host_rerror_rate",
                             "dst_host_srv_rerror_rate",
                             "labels"};

// 0 integer, 1 real, 2 text. Matches sklearn's per-column dtype before the object array.
const int kdd_kinds[42] = {0, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2};

int kdd_rows(const KddColumn& column) {
    if (column.kind == KddKind::Integer) {
        return static_cast<int>(column.integers.size());
    }
    if (column.kind == KddKind::Real) {
        return static_cast<int>(column.reals.size());
    }
    return static_cast<int>(column.text.size());
}

std::int64_t parse_kdd_integer(const char* begin, const char* end) {
    if (begin >= end) {
        throw std::runtime_error("empty KDD Cup integer");
    }
    int sign = 1;
    if (*begin == '+' || *begin == '-') {
        if (*begin == '-') {
            sign = -1;
        }
        ++begin;
    }
    if (begin >= end) {
        throw std::runtime_error("empty KDD Cup integer");
    }
    std::int64_t value = 0;
    while (begin < end) {
        if (*begin < '0' || *begin > '9') {
            throw std::runtime_error("KDD Cup integer is not decimal");
        }
        const int digit = *begin - '0';
        if (value > (std::numeric_limits<std::int64_t>::max() - digit) / 10) {
            throw std::runtime_error("KDD Cup integer overflows int64");
        }
        value = value * 10 + digit;
        ++begin;
    }
    return sign * value;
}

double parse_kdd_real(const char* begin, const char* end) {
    if (begin >= end || static_cast<size_t>(end - begin) >= 128) {
        throw std::runtime_error("KDD Cup real is empty or too long");
    }
    char buffer[128];
    const size_t length = static_cast<size_t>(end - begin);
    std::copy(begin, end, buffer);
    buffer[length] = '\0';
    char* stop = nullptr;
    const double value = std::strtod(buffer, &stop);
    if (stop != buffer + length) {
        throw std::runtime_error("KDD Cup real is not a float");
    }
    return value;
}

KddColumn empty_kdd_column(int kind, const std::string& name, size_t rows) {
    KddColumn column;
    column.name = name;
    if (kind == 0) {
        column.kind = KddKind::Integer;
        column.integers.reserve(rows);
    } else if (kind == 1) {
        column.kind = KddKind::Real;
        column.reals.reserve(rows);
    } else {
        column.kind = KddKind::Text;
        column.text.reserve(rows);
    }
    return column;
}

KddCup parse_kdd_text(const std::string& text) {
    size_t newlines = 0;
    for (char character : text) {
        if (character == '\n') {
            ++newlines;
        }
    }
    if (!text.empty() && text.back() != '\n') {
        ++newlines;
    }
    KddCup table;
    table.features.reserve(41);
    for (int column = 0; column < 41; ++column) {
        table.features.push_back(empty_kdd_column(kdd_kinds[column], kdd_names[column], newlines));
    }
    table.target = empty_kdd_column(2, "labels", newlines);
    const char* cursor = text.data();
    const char* end = cursor + text.size();
    while (cursor < end) {
        if (*cursor == '\n' || *cursor == '\r') {
            ++cursor;
            continue;
        }
        for (int column = 0; column < 42; ++column) {
            const char* field = cursor;
            while (cursor < end && *cursor != ',' && *cursor != '\n' && *cursor != '\r') {
                ++cursor;
            }
            KddColumn& destination = column == 41 ? table.target : table.features[static_cast<size_t>(column)];
            if (kdd_kinds[column] == 0) {
                destination.integers.push_back(parse_kdd_integer(field, cursor));
            } else if (kdd_kinds[column] == 1) {
                destination.reals.push_back(parse_kdd_real(field, cursor));
            } else {
                destination.text.emplace_back(field, cursor);
            }
            if (column < 41) {
                if (cursor >= end || *cursor != ',') {
                    throw std::runtime_error("KDD Cup row does not have 42 fields");
                }
                ++cursor;
            }
        }
        if (cursor < end && *cursor == '\r') {
            ++cursor;
        }
        if (cursor < end && *cursor == '\n') {
            ++cursor;
        } else if (cursor < end) {
            throw std::runtime_error("KDD Cup row does not have 42 fields");
        }
    }
    return table;
}

KddColumn take_kdd_rows(const KddColumn& column, const std::vector<int>& rows) {
    KddColumn taken;
    taken.kind = column.kind;
    taken.name = column.name;
    if (column.kind == KddKind::Integer) {
        taken.integers.resize(rows.size());
        for (size_t index = 0; index < rows.size(); ++index) {
            taken.integers[index] = column.integers[static_cast<size_t>(rows[index])];
        }
    } else if (column.kind == KddKind::Real) {
        taken.reals.resize(rows.size());
        for (size_t index = 0; index < rows.size(); ++index) {
            taken.reals[index] = column.reals[static_cast<size_t>(rows[index])];
        }
    } else {
        taken.text.resize(rows.size());
        for (size_t index = 0; index < rows.size(); ++index) {
            taken.text[index] = column.text[static_cast<size_t>(rows[index])];
        }
    }
    return taken;
}

KddCup take_kdd_rows(const KddCup& table, const std::vector<int>& rows) {
    KddCup taken;
    taken.features.reserve(table.features.size());
    for (const KddColumn& feature : table.features) {
        taken.features.push_back(take_kdd_rows(feature, rows));
    }
    taken.target = take_kdd_rows(table.target, rows);
    return taken;
}

void log_shift_column(KddColumn& column) {
    if (column.kind != KddKind::Integer) {
        throw std::runtime_error("KDD Cup log transform expects an integer column");
    }
    column.reals.resize(column.integers.size());
    for (size_t index = 0; index < column.integers.size(); ++index) {
        column.reals[index] = std::log(static_cast<double>(column.integers[index]) + 0.1);
    }
    column.integers.clear();
    column.kind = KddKind::Real;
}

KddCup keep_kdd_columns(const KddCup& table, const std::vector<int>& columns) {
    KddCup kept;
    kept.target = table.target;
    for (int column : columns) {
        kept.features.push_back(table.features[static_cast<size_t>(column)]);
    }
    return kept;
}

void write_kdd_column(std::ofstream& output, const KddColumn& column) {
    const int name_length = static_cast<int>(column.name.size());
    const int kind = column.kind == KddKind::Integer ? 0 : column.kind == KddKind::Real ? 1 : 2;
    const int rows = kdd_rows(column);
    output.write(reinterpret_cast<const char*>(&name_length), sizeof(name_length));
    output.write(column.name.data(), name_length);
    output.write(reinterpret_cast<const char*>(&kind), sizeof(kind));
    output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    if (kind == 0) {
        output.write(reinterpret_cast<const char*>(column.integers.data()),
                     static_cast<std::streamsize>(column.integers.size() * sizeof(std::int64_t)));
    } else if (kind == 1) {
        output.write(reinterpret_cast<const char*>(column.reals.data()),
                     static_cast<std::streamsize>(column.reals.size() * sizeof(double)));
    } else {
        for (const std::string& text : column.text) {
            const int length = static_cast<int>(text.size());
            output.write(reinterpret_cast<const char*>(&length), sizeof(length));
            output.write(text.data(), length);
        }
    }
}

KddColumn read_kdd_column(std::ifstream& input) {
    int name_length = 0;
    input.read(reinterpret_cast<char*>(&name_length), sizeof(name_length));
    if (!input || name_length < 0 || name_length > 256) {
        throw std::runtime_error("KDD Cup cache has an unexpected column");
    }
    std::string name(static_cast<size_t>(name_length), '\0');
    input.read(name.data(), name_length);
    int kind = 0;
    int rows = 0;
    input.read(reinterpret_cast<char*>(&kind), sizeof(kind));
    input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    if (!input || rows < 0 || kind < 0 || kind > 2) {
        throw std::runtime_error("KDD Cup cache has an unexpected column");
    }
    KddColumn column = empty_kdd_column(kind, name, static_cast<size_t>(rows));
    if (kind == 0) {
        column.integers.resize(static_cast<size_t>(rows));
        input.read(reinterpret_cast<char*>(column.integers.data()),
                   static_cast<std::streamsize>(column.integers.size() * sizeof(std::int64_t)));
    } else if (kind == 1) {
        column.reals.resize(static_cast<size_t>(rows));
        input.read(reinterpret_cast<char*>(column.reals.data()),
                   static_cast<std::streamsize>(column.reals.size() * sizeof(double)));
    } else {
        column.text.resize(static_cast<size_t>(rows));
        for (int index = 0; index < rows; ++index) {
            int length = 0;
            input.read(reinterpret_cast<char*>(&length), sizeof(length));
            if (!input || length < 0 || length > 1024) {
                throw std::runtime_error("KDD Cup cache has an unexpected string");
            }
            column.text[static_cast<size_t>(index)].resize(static_cast<size_t>(length));
            if (length > 0) {
                input.read(column.text[static_cast<size_t>(index)].data(), length);
            }
        }
    }
    if (!input) {
        throw std::runtime_error("could not read KDD Cup cache");
    }
    return column;
}

void write_kdd_cache(const std::filesystem::path& path, const KddCup& table) {
    std::ofstream output(path, std::ios::binary);
    const char magic[8] = {'I', 'M', 'L', 'K', 'D', 'D', '1', '\n'};
    output.write(magic, sizeof(magic));
    const int feature_count = static_cast<int>(table.features.size());
    const int rows = table.features.empty() ? 0 : kdd_rows(table.features[0]);
    output.write(reinterpret_cast<const char*>(&feature_count), sizeof(feature_count));
    output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    for (const KddColumn& feature : table.features) {
        write_kdd_column(output, feature);
    }
    write_kdd_column(output, table.target);
    if (!output) {
        throw std::runtime_error("could not write KDD Cup cache");
    }
}

KddCup read_kdd_cache(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    char magic[8];
    input.read(magic, sizeof(magic));
    int feature_count = 0;
    int rows = 0;
    input.read(reinterpret_cast<char*>(&feature_count), sizeof(feature_count));
    input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    if (!input || std::string(magic, sizeof(magic)) != "IMLKDD1\n" || feature_count != 41 || rows < 0) {
        throw std::runtime_error("KDD Cup cache has an unexpected size");
    }
    KddCup table;
    table.features.reserve(static_cast<size_t>(feature_count));
    for (int index = 0; index < feature_count; ++index) {
        table.features.push_back(read_kdd_column(input));
    }
    table.target = read_kdd_column(input);
    return table;
}

KddCup load_kdd_table(const std::filesystem::path& home, bool percent10, bool download_if_missing, int n_retries,
                      double delay) {
    const std::filesystem::path cache = home / (percent10 ? "kddcup99_10.bin" : "kddcup99.bin");
    if (std::filesystem::exists(cache)) {
        return read_kdd_cache(cache);
    }
    if (!download_if_missing) {
        throw std::runtime_error("Data not found and `download_if_missing` is False");
    }
    const std::string checksum = percent10 ? "8045aca0d84e70e622d1148d7df782496f6333bf6eb979a1b0837c42a9fd9561"
                                          : "3b6c942aa0356c0ca35b7b595a26c89d343652c9db428893e7494f837b274292";
    const std::string filename = percent10 ? "kddcup99_10_data" : "kddcup99_data";
    const std::string url = percent10 ? "https://ndownloader.figshare.com/files/5976042"
                                     : "https://ndownloader.figshare.com/files/5976045";
    const std::string home_string = home.string();
    const std::string archive = fetch_file(url, &home_string, &filename, &checksum, n_retries, delay);
    const std::vector<unsigned char> plain = gunzip(archive);
    const std::string text(reinterpret_cast<const char*>(plain.data()), plain.size());
    KddCup table = parse_kdd_text(text);
    const std::filesystem::path temporary = home / (percent10 ? "kddcup99_10.bin.partial" : "kddcup99.bin.partial");
    write_kdd_cache(temporary, table);
    std::filesystem::rename(temporary, cache);
    std::filesystem::remove(archive);
    return table;
}

} // namespace

KddCup fetch_kddcup99(const std::string* data_home, const std::string& subset, bool shuffle, int random_state,
                      bool percent10, bool download_if_missing, int n_retries, double delay) {
    if (n_retries < 1) {
        throw std::invalid_argument("n_retries must be at least 1");
    }
    if (!(delay > 0.0)) {
        throw std::invalid_argument("delay must be positive");
    }
    if (!subset.empty() && subset != "SA" && subset != "SF" && subset != "http" && subset != "smtp") {
        throw std::invalid_argument("subset must be None, 'SA', 'SF', 'http', or 'smtp'");
    }
    KddCup table = load_kdd_table(get_data_home(data_home), percent10, download_if_missing, n_retries, delay);
    const int rows = table.features.empty() ? 0 : kdd_rows(table.features[0]);
    if (subset == "SA") {
        std::vector<int> normal;
        std::vector<int> abnormal;
        for (int index = 0; index < rows; ++index) {
            if (table.target.text[static_cast<size_t>(index)] == "normal.") {
                normal.push_back(index);
            } else {
                abnormal.push_back(index);
            }
        }
        const int combined = static_cast<int>(normal.size()) + 3377;
        std::vector<int> draws;
        std::vector<int> order;
        numpy_randint_then_permutation(static_cast<int>(abnormal.size()), 3377, random_state, shuffle, combined, draws,
                                      order);
        std::vector<int> keep = std::move(normal);
        keep.reserve(static_cast<size_t>(combined));
        for (int draw : draws) {
            keep.push_back(abnormal[static_cast<size_t>(draw)]);
        }
        table = take_kdd_rows(table, keep);
        if (shuffle) {
            table = take_kdd_rows(table, order);
        }
        return table;
    }
    if (subset == "SF" || subset == "http" || subset == "smtp") {
        std::vector<int> logged_in;
        for (int index = 0; index < rows; ++index) {
            if (table.features[11].integers[static_cast<size_t>(index)] == 1) {
                logged_in.push_back(index);
            }
        }
        table = take_kdd_rows(table, logged_in);
        table.features.erase(table.features.begin() + 11);
        log_shift_column(table.features[0]);
        log_shift_column(table.features[4]);
        log_shift_column(table.features[5]);
        if (subset == "http" || subset == "smtp") {
            std::vector<int> matched;
            for (int index = 0; index < kdd_rows(table.features[2]); ++index) {
                if (table.features[2].text[static_cast<size_t>(index)] == subset) {
                    matched.push_back(index);
                }
            }
            table = keep_kdd_columns(take_kdd_rows(table, matched), {0, 4, 5});
        } else {
            table = keep_kdd_columns(table, {0, 2, 4, 5});
        }
    }
    if (shuffle) {
        const std::vector<int> order = numpy_permutation(kdd_rows(table.target), random_state);
        table = take_kdd_rows(table, order);
    }
    return table;
}

namespace {

constexpr int kRcv1Samples = 804414;
constexpr int kRcv1Features = 47236;
constexpr int kRcv1Categories = 103;
constexpr int kRcv1Train = 23149;

struct Rcv1Archive {
    const char* url;
    const char* checksum;
    const char* filename;
};

const Rcv1Archive kRcv1Files[5] = {
    {"https://ndownloader.figshare.com/files/5976069", "ed40f7e418d10484091b059703eeb95ae3199fe042891dcec4be6696b9968374",
     "lyrl2004_vectors_test_pt0.dat.gz"},
    {"https://ndownloader.figshare.com/files/5976066", "87700668ae45d45d5ca1ef6ae9bd81ab0f5ec88cc95dcef9ae7838f727a13aa6",
     "lyrl2004_vectors_test_pt1.dat.gz"},
    {"https://ndownloader.figshare.com/files/5976063", "48143ac703cbe33299f7ae9f4995db49a258690f60e5debbff8995c34841c7f5",
     "lyrl2004_vectors_test_pt2.dat.gz"},
    {"https://ndownloader.figshare.com/files/5976060", "dfcb0d658311481523c6e6ca0c3f5a3e1d3d12cde5d7a8ce629a9006ec7dbb39",
     "lyrl2004_vectors_test_pt3.dat.gz"},
    {"https://ndownloader.figshare.com/files/5976057", "5468f656d0ba7a83afc7ad44841cf9a53048a5c083eedc005dcdb5cc768924ae",
     "lyrl2004_vectors_train.dat.gz"},
};

std::uint32_t rcv1_sample_id(double label) {
    if (!(label >= 0.0) || label > 4294967295.0 || std::floor(label) != label) {
        throw std::runtime_error("RCV1 sample id is not an unsigned 32-bit integer");
    }
    return static_cast<std::uint32_t>(label);
}

std::vector<int> argsort_ids(const std::vector<std::uint32_t>& values) {
    std::vector<int> order(values.size());
    for (int index = 0; index < static_cast<int>(values.size()); ++index) {
        order[static_cast<size_t>(index)] = index;
    }
    std::sort(order.begin(), order.end(), [&](int left, int right) {
        const std::uint32_t left_value = values[static_cast<size_t>(left)];
        const std::uint32_t right_value = values[static_cast<size_t>(right)];
        if (left_value < right_value) {
            return true;
        }
        if (right_value < left_value) {
            return false;
        }
        return left < right;
    });
    return order;
}

std::vector<int> permutation_from_to(const std::vector<std::uint32_t>& source, const std::vector<std::uint32_t>& destination) {
    const std::vector<int> source_order = argsort_ids(source);
    const std::vector<int> destination_order = argsort_ids(destination);
    std::vector<int> inverse(destination_order.size());
    for (int index = 0; index < static_cast<int>(destination_order.size()); ++index) {
        inverse[static_cast<size_t>(destination_order[static_cast<size_t>(index)])] = index;
    }
    std::vector<int> permutation(destination.size());
    for (int index = 0; index < static_cast<int>(destination.size()); ++index) {
        permutation[static_cast<size_t>(index)] = source_order[static_cast<size_t>(inverse[static_cast<size_t>(index)])];
    }
    return permutation;
}

std::string write_plain(const std::filesystem::path& archive) {
    const std::vector<unsigned char> plain = gunzip(archive);
    const std::filesystem::path output_path = archive.string() + ".plain";
    std::ofstream output(output_path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(plain.data()), static_cast<std::streamsize>(plain.size()));
    if (!output) {
        throw std::runtime_error("could not write " + output_path.string());
    }
    return output_path.string();
}

template <typename Value>
void slice_csr_rows(const std::vector<Value>& data, const std::vector<int>& indices, const std::vector<int>& indptr, int start,
                    int stop, std::vector<Value>& out_data, std::vector<int>& out_indices, std::vector<int>& out_indptr) {
    const int begin = indptr[static_cast<size_t>(start)];
    const int end = indptr[static_cast<size_t>(stop)];
    out_data.assign(data.begin() + begin, data.begin() + end);
    out_indices.assign(indices.begin() + begin, indices.begin() + end);
    out_indptr.resize(static_cast<size_t>(stop - start + 1));
    for (int row = 0; row <= stop - start; ++row) {
        out_indptr[static_cast<size_t>(row)] = indptr[static_cast<size_t>(start + row)] - begin;
    }
}

template <typename Value>
void permute_csr_rows(const std::vector<Value>& data, const std::vector<int>& indices, const std::vector<int>& indptr,
                      const std::vector<int>& order, std::vector<Value>& out_data, std::vector<int>& out_indices,
                      std::vector<int>& out_indptr) {
    out_indptr.resize(order.size() + 1);
    out_indptr[0] = 0;
    int nonzero = 0;
    for (size_t row = 0; row < order.size(); ++row) {
        const int source = order[row];
        nonzero += indptr[static_cast<size_t>(source) + 1] - indptr[static_cast<size_t>(source)];
        out_indptr[row + 1] = nonzero;
    }
    out_data.resize(static_cast<size_t>(nonzero));
    out_indices.resize(static_cast<size_t>(nonzero));
    int cursor = 0;
    for (int source : order) {
        const int begin = indptr[static_cast<size_t>(source)];
        const int end = indptr[static_cast<size_t>(source) + 1];
        std::copy(data.begin() + begin, data.begin() + end, out_data.begin() + cursor);
        std::copy(indices.begin() + begin, indices.begin() + end, out_indices.begin() + cursor);
        cursor += end - begin;
    }
}

void write_rcv1_cache(const std::filesystem::path& path, const Rcv1& dataset) {
    std::ofstream output(path, std::ios::binary);
    const char magic[8] = {'I', 'M', 'L', 'R', 'C', 'V', '1', '\n'};
    output.write(magic, sizeof(magic));
    const int counts[3] = {dataset.rows, dataset.n_features, dataset.n_categories};
    output.write(reinterpret_cast<const char*>(counts), sizeof(counts));
    const int x_nnz = static_cast<int>(dataset.data.size());
    const int y_nnz = static_cast<int>(dataset.target_data.size());
    output.write(reinterpret_cast<const char*>(&x_nnz), sizeof(x_nnz));
    output.write(reinterpret_cast<const char*>(dataset.indptr.data()),
                 static_cast<std::streamsize>(dataset.indptr.size() * sizeof(int)));
    output.write(reinterpret_cast<const char*>(dataset.indices.data()),
                 static_cast<std::streamsize>(dataset.indices.size() * sizeof(int)));
    output.write(reinterpret_cast<const char*>(dataset.data.data()),
                 static_cast<std::streamsize>(dataset.data.size() * sizeof(double)));
    output.write(reinterpret_cast<const char*>(&y_nnz), sizeof(y_nnz));
    output.write(reinterpret_cast<const char*>(dataset.target_indptr.data()),
                 static_cast<std::streamsize>(dataset.target_indptr.size() * sizeof(int)));
    output.write(reinterpret_cast<const char*>(dataset.target_indices.data()),
                 static_cast<std::streamsize>(dataset.target_indices.size() * sizeof(int)));
    output.write(reinterpret_cast<const char*>(dataset.target_data.data()),
                 static_cast<std::streamsize>(dataset.target_data.size()));
    output.write(reinterpret_cast<const char*>(dataset.sample_id.data()),
                 static_cast<std::streamsize>(dataset.sample_id.size() * sizeof(std::uint32_t)));
    const int name_count = static_cast<int>(dataset.target_names.size());
    output.write(reinterpret_cast<const char*>(&name_count), sizeof(name_count));
    for (const std::string& name : dataset.target_names) {
        const int length = static_cast<int>(name.size());
        output.write(reinterpret_cast<const char*>(&length), sizeof(length));
        output.write(name.data(), length);
    }
    if (!output) {
        throw std::runtime_error("could not write RCV1 cache");
    }
}

Rcv1 read_rcv1_cache(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    char magic[8];
    input.read(magic, sizeof(magic));
    int counts[3] = {0, 0, 0};
    input.read(reinterpret_cast<char*>(counts), sizeof(counts));
    if (!input || std::string(magic, sizeof(magic)) != "IMLRCV1\n" || counts[0] != kRcv1Samples ||
        counts[1] != kRcv1Features || counts[2] != kRcv1Categories) {
        throw std::runtime_error("RCV1 cache has an unexpected size");
    }
    Rcv1 dataset;
    dataset.rows = counts[0];
    dataset.n_features = counts[1];
    dataset.n_categories = counts[2];
    int x_nnz = 0;
    input.read(reinterpret_cast<char*>(&x_nnz), sizeof(x_nnz));
    dataset.indptr.resize(static_cast<size_t>(dataset.rows) + 1);
    dataset.indices.resize(static_cast<size_t>(x_nnz));
    dataset.data.resize(static_cast<size_t>(x_nnz));
    input.read(reinterpret_cast<char*>(dataset.indptr.data()),
               static_cast<std::streamsize>(dataset.indptr.size() * sizeof(int)));
    input.read(reinterpret_cast<char*>(dataset.indices.data()),
               static_cast<std::streamsize>(dataset.indices.size() * sizeof(int)));
    input.read(reinterpret_cast<char*>(dataset.data.data()),
               static_cast<std::streamsize>(dataset.data.size() * sizeof(double)));
    int y_nnz = 0;
    input.read(reinterpret_cast<char*>(&y_nnz), sizeof(y_nnz));
    dataset.target_indptr.resize(static_cast<size_t>(dataset.rows) + 1);
    dataset.target_indices.resize(static_cast<size_t>(y_nnz));
    dataset.target_data.resize(static_cast<size_t>(y_nnz));
    input.read(reinterpret_cast<char*>(dataset.target_indptr.data()),
               static_cast<std::streamsize>(dataset.target_indptr.size() * sizeof(int)));
    input.read(reinterpret_cast<char*>(dataset.target_indices.data()),
               static_cast<std::streamsize>(dataset.target_indices.size() * sizeof(int)));
    input.read(reinterpret_cast<char*>(dataset.target_data.data()),
               static_cast<std::streamsize>(dataset.target_data.size()));
    dataset.sample_id.resize(static_cast<size_t>(dataset.rows));
    input.read(reinterpret_cast<char*>(dataset.sample_id.data()),
               static_cast<std::streamsize>(dataset.sample_id.size() * sizeof(std::uint32_t)));
    int name_count = 0;
    input.read(reinterpret_cast<char*>(&name_count), sizeof(name_count));
    if (!input || name_count != kRcv1Categories) {
        throw std::runtime_error("RCV1 cache has an unexpected size");
    }
    dataset.target_names.resize(static_cast<size_t>(name_count));
    for (int index = 0; index < name_count; ++index) {
        int length = 0;
        input.read(reinterpret_cast<char*>(&length), sizeof(length));
        if (!input || length < 0 || length > 256) {
            throw std::runtime_error("RCV1 cache has an unexpected topic name");
        }
        dataset.target_names[static_cast<size_t>(index)].resize(static_cast<size_t>(length));
        if (length > 0) {
            input.read(dataset.target_names[static_cast<size_t>(index)].data(), length);
        }
    }
    if (!input) {
        throw std::runtime_error("could not read RCV1 cache");
    }
    return dataset;
}

Rcv1 build_rcv1(const std::filesystem::path& directory, int n_retries, double delay) {
    std::vector<std::string> plain_paths;
    std::vector<std::string> archives;
    const std::string directory_string = directory.string();
    for (const Rcv1Archive& archive : kRcv1Files) {
        const std::string filename = archive.filename;
        const std::string checksum = archive.checksum;
        const std::string downloaded = fetch_file(archive.url, &directory_string, &filename, &checksum, n_retries, delay);
        archives.push_back(downloaded);
        plain_paths.push_back(write_plain(downloaded));
    }
    const std::vector<SvmlightCsr> parts = load_svmlight_csr(plain_paths, kRcv1Features, "auto");
    if (parts.size() != 5) {
        throw std::runtime_error("RCV1 vector archives did not parse into five files");
    }
    Rcv1 dataset;
    dataset.n_features = kRcv1Features;
    dataset.n_categories = kRcv1Categories;
    dataset.indptr.push_back(0);
    const int stack_order[5] = {4, 0, 1, 2, 3};
    for (int part_index : stack_order) {
        const SvmlightCsr& part = parts[static_cast<size_t>(part_index)];
        if (part.cols != kRcv1Features) {
            throw std::runtime_error("RCV1 vectors do not have 47236 features");
        }
        const int base = dataset.indptr.back();
        dataset.data.insert(dataset.data.end(), part.data.begin(), part.data.end());
        dataset.indices.insert(dataset.indices.end(), part.indices.begin(), part.indices.end());
        for (size_t pointer = 1; pointer < part.indptr.size(); ++pointer) {
            dataset.indptr.push_back(base + part.indptr[pointer]);
        }
        for (double label : part.target) {
            dataset.sample_id.push_back(rcv1_sample_id(label));
        }
        dataset.rows += part.rows;
    }
    if (dataset.rows != kRcv1Samples || static_cast<int>(dataset.sample_id.size()) != kRcv1Samples) {
        throw std::runtime_error("RCV1 vector files do not contain 804414 samples");
    }

    const std::string topics_name = "rcv1v2.topics.qrels.gz";
    const std::string topics_checksum = "2a98e5e5d8b770bded93afc8930d88299474317fe14181aee1466cc754d0d1c1";
    const std::string topics_archive =
        fetch_file("https://ndownloader.figshare.com/files/5976048", &directory_string, &topics_name, &topics_checksum,
                   n_retries, delay);
    const std::vector<unsigned char> topics_bytes = gunzip(topics_archive);
    const std::string topics_text(reinterpret_cast<const char*>(topics_bytes.data()), topics_bytes.size());
    std::vector<std::uint8_t> membership(static_cast<size_t>(kRcv1Samples) * static_cast<size_t>(kRcv1Categories), 0);
    std::vector<std::string> category_names;
    category_names.reserve(static_cast<size_t>(kRcv1Categories));
    std::vector<std::uint32_t> topic_ids(static_cast<size_t>(kRcv1Samples), 0);
    int document_index = -1;
    std::uint32_t previous_document = 0;
    bool have_document = false;
    size_t cursor = 0;
    while (cursor < topics_text.size()) {
        if (topics_text[cursor] == '\n' || topics_text[cursor] == '\r') {
            ++cursor;
            continue;
        }
        const size_t line_end = topics_text.find('\n', cursor);
        std::string line = topics_text.substr(cursor, (line_end == std::string::npos ? topics_text.size() : line_end) - cursor);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        cursor = line_end == std::string::npos ? topics_text.size() : line_end + 1;
        std::istringstream fields(line);
        std::string category;
        std::string document_text;
        std::string flag;
        if (!(fields >> category >> document_text >> flag)) {
            continue;
        }
        const std::uint32_t document = static_cast<std::uint32_t>(std::stoul(document_text));
        if (!have_document || document != previous_document) {
            ++document_index;
            if (document_index >= kRcv1Samples) {
                throw std::runtime_error("RCV1 topics contain more than 804414 documents");
            }
            topic_ids[static_cast<size_t>(document_index)] = document;
            previous_document = document;
            have_document = true;
        }
        auto found = std::find(category_names.begin(), category_names.end(), category);
        int index = 0;
        if (found == category_names.end()) {
            index = static_cast<int>(category_names.size());
            category_names.push_back(category);
        } else {
            index = static_cast<int>(found - category_names.begin());
        }
        membership[static_cast<size_t>(document_index) * static_cast<size_t>(kRcv1Categories) + static_cast<size_t>(index)] = 1;
    }
    if (document_index + 1 != kRcv1Samples || static_cast<int>(category_names.size()) != kRcv1Categories) {
        throw std::runtime_error("RCV1 topics do not contain 804414 documents and 103 categories");
    }
    const std::vector<int> row_permutation = permutation_from_to(topic_ids, dataset.sample_id);
    std::vector<int> name_order(category_names.size());
    for (int index = 0; index < static_cast<int>(name_order.size()); ++index) {
        name_order[static_cast<size_t>(index)] = index;
    }
    std::sort(name_order.begin(), name_order.end(), [&](int left, int right) {
        return category_names[static_cast<size_t>(left)] < category_names[static_cast<size_t>(right)];
    });
    dataset.target_names.resize(category_names.size());
    dataset.target_indptr.assign(static_cast<size_t>(kRcv1Samples) + 1, 0);
    for (int row = 0; row < kRcv1Samples; ++row) {
        const int source = row_permutation[static_cast<size_t>(row)];
        int count = 0;
        for (int column : name_order) {
            if (membership[static_cast<size_t>(source) * static_cast<size_t>(kRcv1Categories) + static_cast<size_t>(column)] != 0) {
                ++count;
            }
        }
        dataset.target_indptr[static_cast<size_t>(row) + 1] = dataset.target_indptr[static_cast<size_t>(row)] + count;
    }
    dataset.target_indices.resize(static_cast<size_t>(dataset.target_indptr.back()));
    dataset.target_data.assign(dataset.target_indices.size(), 1);
    for (int row = 0; row < kRcv1Samples; ++row) {
        const int source = row_permutation[static_cast<size_t>(row)];
        int cursor_index = dataset.target_indptr[static_cast<size_t>(row)];
        int new_column = 0;
        for (int column : name_order) {
            if (membership[static_cast<size_t>(source) * static_cast<size_t>(kRcv1Categories) + static_cast<size_t>(column)] != 0) {
                dataset.target_indices[static_cast<size_t>(cursor_index)] = new_column;
                ++cursor_index;
            }
            ++new_column;
        }
    }
    for (int index = 0; index < static_cast<int>(name_order.size()); ++index) {
        dataset.target_names[static_cast<size_t>(index)] = category_names[static_cast<size_t>(name_order[static_cast<size_t>(index)])];
    }
    for (const std::string& path : plain_paths) {
        std::filesystem::remove(path);
    }
    for (const std::string& path : archives) {
        std::filesystem::remove(path);
    }
    std::filesystem::remove(topics_archive);
    return dataset;
}

} // namespace

Rcv1 fetch_rcv1(const std::string* data_home, const std::string& subset, bool shuffle, int random_state,
                bool download_if_missing, int n_retries, double delay) {
    if (n_retries < 1) {
        throw std::invalid_argument("n_retries must be at least 1");
    }
    if (!(delay > 0.0)) {
        throw std::invalid_argument("delay must be positive");
    }
    if (subset != "all" && subset != "train" && subset != "test") {
        throw std::invalid_argument("subset must be 'all', 'train', or 'test'");
    }
    const std::filesystem::path home = std::filesystem::path(get_data_home(data_home)) / "RCV1";
    const std::filesystem::path cache = home / "rcv1.csr";
    Rcv1 dataset;
    if (std::filesystem::exists(cache)) {
        dataset = read_rcv1_cache(cache);
    } else {
        if (!download_if_missing) {
            throw std::runtime_error("Data not found and `download_if_missing` is False");
        }
        std::filesystem::create_directories(home);
        dataset = build_rcv1(home, n_retries, delay);
        const std::filesystem::path temporary = home / "rcv1.csr.partial";
        write_rcv1_cache(temporary, dataset);
        std::filesystem::rename(temporary, cache);
    }
    int start = 0;
    int stop = dataset.rows;
    if (subset == "train") {
        stop = kRcv1Train;
    } else if (subset == "test") {
        start = kRcv1Train;
    }
    if (start != 0 || stop != dataset.rows) {
        Rcv1 sliced;
        sliced.n_features = dataset.n_features;
        sliced.n_categories = dataset.n_categories;
        sliced.rows = stop - start;
        sliced.target_names = dataset.target_names;
        slice_csr_rows(dataset.data, dataset.indices, dataset.indptr, start, stop, sliced.data, sliced.indices, sliced.indptr);
        slice_csr_rows(dataset.target_data, dataset.target_indices, dataset.target_indptr, start, stop, sliced.target_data,
                       sliced.target_indices, sliced.target_indptr);
        sliced.sample_id.assign(dataset.sample_id.begin() + start, dataset.sample_id.begin() + stop);
        dataset = std::move(sliced);
    }
    if (shuffle) {
        const std::vector<int> order = numpy_permutation(dataset.rows, random_state);
        Rcv1 shuffled;
        shuffled.n_features = dataset.n_features;
        shuffled.n_categories = dataset.n_categories;
        shuffled.rows = dataset.rows;
        shuffled.target_names = dataset.target_names;
        permute_csr_rows(dataset.data, dataset.indices, dataset.indptr, order, shuffled.data, shuffled.indices, shuffled.indptr);
        permute_csr_rows(dataset.target_data, dataset.target_indices, dataset.target_indptr, order, shuffled.target_data,
                         shuffled.target_indices, shuffled.target_indptr);
        shuffled.sample_id.resize(static_cast<size_t>(dataset.rows));
        for (int index = 0; index < dataset.rows; ++index) {
            shuffled.sample_id[static_cast<size_t>(index)] = dataset.sample_id[static_cast<size_t>(order[static_cast<size_t>(index)])];
        }
        dataset = std::move(shuffled);
    }
    return dataset;
}

namespace {

std::vector<std::string> list_sorted_names(const std::filesystem::path& directory) {
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

std::filesystem::path ensure_lfw_home(const std::string* data_home, bool funneled, bool download_if_missing, int n_retries,
                                      double delay) {
    const std::filesystem::path home = std::filesystem::path(get_data_home(data_home)) / "lfw_home";
    std::filesystem::create_directories(home);
    const char* metadata_urls[3] = {"https://ndownloader.figshare.com/files/5976012",
                                    "https://ndownloader.figshare.com/files/5976009",
                                    "https://ndownloader.figshare.com/files/5976006"};
    const char* metadata_checksums[3] = {"1d454dada7dfeca0e7eab6f65dc4e97a6312d44cf142207be28d688be92aabfa",
                                         "7cb06600ea8b2814ac26e946201cdb304296262aad67d046a16a7ec85d0ff87c",
                                         "ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592"};
    const char* metadata_names[3] = {"pairsDevTrain.txt", "pairsDevTest.txt", "pairs.txt"};
    const std::string home_string = home.string();
    for (int index = 0; index < 3; ++index) {
        if (!std::filesystem::exists(home / metadata_names[index])) {
            if (!download_if_missing) {
                throw std::runtime_error(std::string(metadata_names[index]) + " is missing");
            }
            const std::string filename = metadata_names[index];
            const std::string checksum = metadata_checksums[index];
            fetch_file(metadata_urls[index], &home_string, &filename, &checksum, n_retries, delay);
        }
    }
    const std::filesystem::path images = home / (funneled ? "lfw_funneled" : "lfw");
    if (!std::filesystem::is_directory(images)) {
        if (!download_if_missing) {
            throw std::runtime_error(images.string() + " is missing");
        }
        const std::string filename = funneled ? "lfw-funneled.tgz" : "lfw.tgz";
        const std::string checksum = funneled ? "b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a"
                                              : "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0";
        const char* url = funneled ? "https://ndownloader.figshare.com/files/5976015"
                                   : "https://ndownloader.figshare.com/files/5976018";
        const std::string archive = fetch_file(url, &home_string, &filename, &checksum, n_retries, delay);
        extract_tar_gz(archive, home);
        std::filesystem::remove(archive);
        if (!std::filesystem::is_directory(images)) {
            throw std::runtime_error("LFW archive did not contain " + images.filename().string());
        }
    }
    return images;
}

std::string trim_line(std::string line) {
    while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) {
        line.pop_back();
    }
    size_t begin = 0;
    while (begin < line.size() && std::isspace(static_cast<unsigned char>(line[begin]))) {
        ++begin;
    }
    return line.substr(begin);
}

std::vector<std::string> split_tab(const std::string& line) {
    std::vector<std::string> parts;
    std::string current;
    for (char character : line) {
        if (character == '\t') {
            parts.push_back(std::move(current));
            current.clear();
        } else {
            current.push_back(character);
        }
    }
    parts.push_back(std::move(current));
    return parts;
}

} // namespace

LfwPeople fetch_lfw_people(const std::string* data_home, bool funneled, int min_faces_per_person, bool download_if_missing,
                           int n_retries, double delay) {
    if (n_retries < 1) {
        throw std::invalid_argument("n_retries must be at least 1");
    }
    if (!(delay > 0.0)) {
        throw std::invalid_argument("delay must be positive");
    }
    if (min_faces_per_person < 0) {
        throw std::invalid_argument("min_faces_per_person must be non-negative");
    }
    const std::filesystem::path images = ensure_lfw_home(data_home, funneled, download_if_missing, n_retries, delay);
    LfwPeople people;
    std::vector<std::string> folders;
    for (const auto& entry : std::filesystem::directory_iterator(images)) {
        if (entry.is_directory()) {
            folders.push_back(entry.path().filename().string());
        }
    }
    std::sort(folders.begin(), folders.end());
    for (const std::string& folder : folders) {
        const std::vector<std::string> files = list_sorted_names(images / folder);
        if (static_cast<int>(files.size()) < min_faces_per_person) {
            continue;
        }
        std::string display = folder;
        for (char& character : display) {
            if (character == '_') {
                character = ' ';
            }
        }
        for (const std::string& file : files) {
            people.paths.push_back((images / folder / file).string());
            people.target.push_back(0);
            people.target_names.push_back(display);
        }
    }
    if (people.paths.empty()) {
        throw std::invalid_argument("min_faces_per_person=" + std::to_string(min_faces_per_person) + " is too restrictive");
    }
    std::vector<std::string> names = people.target_names;
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (size_t index = 0; index < people.target_names.size(); ++index) {
        const auto found = std::lower_bound(names.begin(), names.end(), people.target_names[index]);
        people.target[index] = static_cast<int>(found - names.begin());
    }
    people.target_names = std::move(names);
    const std::vector<int> order = numpy_permutation(static_cast<int>(people.paths.size()), 42);
    LfwPeople shuffled;
    shuffled.target_names = people.target_names;
    shuffled.paths.resize(order.size());
    shuffled.target.resize(order.size());
    for (size_t index = 0; index < order.size(); ++index) {
        const size_t source = static_cast<size_t>(order[index]);
        shuffled.paths[index] = std::move(people.paths[source]);
        shuffled.target[index] = people.target[source];
    }
    return shuffled;
}

LfwPairs fetch_lfw_pairs(const std::string* data_home, const std::string& subset, bool funneled, bool download_if_missing,
                         int n_retries, double delay) {
    if (n_retries < 1) {
        throw std::invalid_argument("n_retries must be at least 1");
    }
    if (!(delay > 0.0)) {
        throw std::invalid_argument("delay must be positive");
    }
    const char* filename = nullptr;
    if (subset == "train") {
        filename = "pairsDevTrain.txt";
    } else if (subset == "test") {
        filename = "pairsDevTest.txt";
    } else if (subset == "10_folds") {
        filename = "pairs.txt";
    } else {
        throw std::invalid_argument("subset must be 'train', 'test', or '10_folds'");
    }
    const std::filesystem::path images = ensure_lfw_home(data_home, funneled, download_if_missing, n_retries, delay);
    const std::filesystem::path index_path = images.parent_path() / filename;
    std::ifstream input(index_path);
    if (!input) {
        throw std::runtime_error("could not read " + index_path.string());
    }
    LfwPairs pairs;
    pairs.target_names = {"Different persons", "Same person"};
    std::string line;
    while (std::getline(input, line)) {
        const std::vector<std::string> parts = split_tab(trim_line(line));
        if (parts.size() <= 2) {
            continue;
        }
        std::string first_name;
        std::string second_name;
        int first_index = 0;
        int second_index = 0;
        if (parts.size() == 3) {
            pairs.target.push_back(1);
            first_name = parts[0];
            second_name = parts[0];
            first_index = std::stoi(parts[1]) - 1;
            second_index = std::stoi(parts[2]) - 1;
        } else if (parts.size() == 4) {
            pairs.target.push_back(0);
            first_name = parts[0];
            second_name = parts[2];
            first_index = std::stoi(parts[1]) - 1;
            second_index = std::stoi(parts[3]) - 1;
        } else {
            throw std::invalid_argument("invalid LFW pair line");
        }
        const std::pair<std::string, int> spec[2] = {{first_name, first_index}, {second_name, second_index}};
        for (const auto& item : spec) {
            const std::vector<std::string> files = list_sorted_names(images / item.first);
            if (item.second < 0 || item.second >= static_cast<int>(files.size())) {
                throw std::invalid_argument("LFW pair index is outside the person's photos");
            }
            pairs.paths.push_back((images / item.first / files[static_cast<size_t>(item.second)]).string());
        }
    }
    return pairs;
}

namespace {

std::string trim_copy(std::string value) {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) {
        value.erase(value.begin());
    }
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
        value.pop_back();
    }
    return value;
}

std::string upper_copy(std::string value) {
    for (char& character : value) {
        character = static_cast<char>(std::toupper(static_cast<unsigned char>(character)));
    }
    return value;
}

std::string unquote_token(std::string value) {
    value = trim_copy(std::move(value));
    if (value.size() >= 2 && ((value.front() == '"' && value.back() == '"') || (value.front() == '\'' && value.back() == '\''))) {
        return value.substr(1, value.size() - 2);
    }
    return value;
}

std::vector<std::string> split_fields(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    char quote = '\0';
    for (size_t index = 0; index < line.size(); ++index) {
        const char character = line[index];
        if (quote != '\0') {
            if (character == quote) {
                if (index + 1 < line.size() && line[index + 1] == quote) {
                    current.push_back(quote);
                    ++index;
                } else {
                    quote = '\0';
                }
            } else {
                current.push_back(character);
            }
            continue;
        }
        if (character == '"' || character == '\'') {
            quote = character;
            continue;
        }
        if (character == ',') {
            fields.push_back(current);
            current.clear();
            continue;
        }
        current.push_back(character);
    }
    fields.push_back(std::move(current));
    return fields;
}

enum class ArffKind { Numeric, Integer, Nominal, String };

struct ArffColumn {
    std::string name;
    ArffKind kind = ArffKind::Numeric;
    std::vector<std::string> categories;
    std::unordered_map<std::string, int> category_index;
};

double convert_field(const ArffColumn& column, const std::string& raw) {
    const std::string field = trim_copy(raw);
    if (field.empty() || field == "?") {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (column.kind == ArffKind::Nominal) {
        const auto found = column.category_index.find(field);
        if (found == column.category_index.end()) {
            throw std::invalid_argument("unknown nominal value '" + field + "' for attribute " + column.name);
        }
        return static_cast<double>(found->second);
    }
    if (column.kind == ArffKind::String) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double number = std::stod(field);
    if (column.kind == ArffKind::Integer) {
        return static_cast<double>(static_cast<long long>(std::trunc(number)));
    }
    return number;
}

ArffColumn parse_attribute(const std::string& line) {
    const auto space = line.find_first_of(" \t");
    if (space == std::string::npos) {
        throw std::invalid_argument("invalid ARFF attribute: " + line);
    }
    std::string rest = trim_copy(line.substr(space + 1));
    ArffColumn column;
    if (!rest.empty() && (rest.front() == '\'' || rest.front() == '"')) {
        const char quote = rest.front();
        const auto end = rest.find(quote, 1);
        if (end == std::string::npos) {
            throw std::invalid_argument("invalid ARFF attribute name: " + line);
        }
        column.name = rest.substr(1, end - 1);
        rest = trim_copy(rest.substr(end + 1));
    } else {
        const auto split = rest.find_first_of(" \t");
        if (split == std::string::npos) {
            throw std::invalid_argument("invalid ARFF attribute: " + line);
        }
        column.name = rest.substr(0, split);
        rest = trim_copy(rest.substr(split + 1));
    }
    if (!rest.empty() && rest.front() == '{') {
        if (rest.back() != '}') {
            throw std::invalid_argument("invalid nominal attribute: " + column.name);
        }
        const std::string inner = rest.substr(1, rest.size() - 2);
        for (std::string& value : split_fields(inner)) {
            value = unquote_token(value);
            column.category_index.emplace(value, static_cast<int>(column.categories.size()));
            column.categories.push_back(value);
        }
        column.kind = ArffKind::Nominal;
        return column;
    }
    const std::string kind = upper_copy(rest);
    if (kind == "NUMERIC" || kind == "REAL") {
        column.kind = ArffKind::Numeric;
    } else if (kind == "INTEGER") {
        column.kind = ArffKind::Integer;
    } else if (kind == "STRING") {
        column.kind = ArffKind::String;
    } else {
        throw std::invalid_argument("unsupported ARFF attribute type for " + column.name);
    }
    return column;
}

std::vector<double> parse_dense_row(const std::string& line, const std::vector<ArffColumn>& columns) {
    const std::vector<std::string> fields = split_fields(line);
    if (fields.size() != columns.size()) {
        throw std::invalid_argument("ARFF row has " + std::to_string(fields.size()) + " values, expected " +
                                    std::to_string(columns.size()));
    }
    std::vector<double> row(columns.size());
    for (size_t index = 0; index < columns.size(); ++index) {
        row[index] = convert_field(columns[index], fields[index]);
    }
    return row;
}

std::vector<double> parse_sparse_row(const std::string& line, const std::vector<ArffColumn>& columns) {
    std::string body = trim_copy(line);
    if (body.empty() || body.front() != '{' || body.back() != '}') {
        throw std::invalid_argument("invalid sparse ARFF row");
    }
    body = body.substr(1, body.size() - 2);
    std::vector<double> row(columns.size(), 0.0);
    if (trim_copy(body).empty()) {
        return row;
    }
    for (const std::string& piece : split_fields(body)) {
        const std::string item = trim_copy(piece);
        if (item.empty()) {
            continue;
        }
        const auto split = item.find_first_of(" \t");
        if (split == std::string::npos) {
            throw std::invalid_argument("invalid sparse ARFF entry: " + item);
        }
        const int column = std::stoi(item.substr(0, split));
        if (column < 0 || column >= static_cast<int>(columns.size())) {
            throw std::invalid_argument("sparse ARFF column is outside the attribute list");
        }
        const std::string value = trim_copy(item.substr(split + 1));
        if (value.empty() || value == "?") {
            row[static_cast<size_t>(column)] = std::numeric_limits<double>::quiet_NaN();
        } else {
            row[static_cast<size_t>(column)] = convert_field(columns[static_cast<size_t>(column)], value);
        }
    }
    return row;
}

} // namespace

OpenMlData load_openml_arff(const std::string& text, const std::vector<int>& feature_indices,
                            const std::vector<int>& target_indices, const std::vector<std::string>& feature_names,
                            const std::vector<std::string>& target_names) {
    if (feature_indices.size() != feature_names.size() || target_indices.size() != target_names.size()) {
        throw std::invalid_argument("OpenML column names and indices do not match");
    }
    std::vector<ArffColumn> columns;
    std::vector<std::vector<double>> rows;
    bool data_section = false;
    std::istringstream input(text);
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const std::string stripped = trim_copy(line);
        if (stripped.empty() || stripped.front() == '%') {
            continue;
        }
        const std::string upper = upper_copy(stripped);
        if (!data_section) {
            if (upper.rfind("@ATTRIBUTE", 0) == 0) {
                columns.push_back(parse_attribute(stripped));
            } else if (upper.rfind("@DATA", 0) == 0) {
                if (columns.empty()) {
                    throw std::invalid_argument("ARFF data section has no attributes");
                }
                data_section = true;
            }
            continue;
        }
        rows.push_back(stripped.front() == '{' ? parse_sparse_row(stripped, columns) : parse_dense_row(stripped, columns));
    }
    if (!data_section) {
        throw std::invalid_argument("ARFF file has no data section");
    }
    const auto column_at = [&](int index, const std::string& name) -> const ArffColumn& {
        if (index < 0 || index >= static_cast<int>(columns.size()) || columns[static_cast<size_t>(index)].name != name) {
            throw std::invalid_argument("OpenML feature '" + name + "' is not attribute " + std::to_string(index));
        }
        return columns[static_cast<size_t>(index)];
    };
    OpenMlData result;
    result.feature_names = feature_names;
    result.target_names = target_names;
    result.n_targets = static_cast<int>(target_names.size());
    result.data = MatrixXd(static_cast<Eigen::Index>(rows.size()), static_cast<Eigen::Index>(feature_indices.size()));
    for (size_t row = 0; row < rows.size(); ++row) {
        for (size_t column = 0; column < feature_indices.size(); ++column) {
            const ArffColumn& attribute = column_at(feature_indices[column], feature_names[column]);
            if (attribute.kind == ArffKind::String) {
                throw std::invalid_argument("STRING attributes are not supported for array representation. Try as_frame=True");
            }
            result.data(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) = rows[row][static_cast<size_t>(feature_indices[column])];
        }
    }
    std::vector<const ArffColumn*> targets;
    targets.reserve(target_indices.size());
    for (size_t column = 0; column < target_indices.size(); ++column) {
        targets.push_back(&column_at(target_indices[column], target_names[column]));
    }
    result.target_nominal = !targets.empty() && targets.front()->kind == ArffKind::Nominal;
    for (const ArffColumn* target : targets) {
        const bool nominal = target->kind == ArffKind::Nominal;
        if (nominal != result.target_nominal) {
            throw std::invalid_argument("Mix of nominal and non-nominal targets is not currently supported");
        }
    }
    if (result.target_nominal) {
        result.target_labels.reserve(rows.size() * targets.size());
        for (size_t row = 0; row < rows.size(); ++row) {
            for (size_t column = 0; column < targets.size(); ++column) {
                const double code = rows[row][static_cast<size_t>(target_indices[column])];
                if (!std::isfinite(code)) {
                    throw std::invalid_argument("missing values are not supported for target columns");
                }
                const int index = static_cast<int>(code);
                result.target_labels.push_back(targets[column]->categories.at(static_cast<size_t>(index)));
            }
        }
    } else if (!targets.empty()) {
        result.target_numeric = MatrixXd(static_cast<Eigen::Index>(rows.size()), static_cast<Eigen::Index>(targets.size()));
        for (size_t row = 0; row < rows.size(); ++row) {
            for (size_t column = 0; column < targets.size(); ++column) {
                result.target_numeric(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    rows[row][static_cast<size_t>(target_indices[column])];
            }
        }
    }
    for (size_t column = 0; column < feature_indices.size(); ++column) {
        const ArffColumn& attribute = columns[static_cast<size_t>(feature_indices[column])];
        if (attribute.kind == ArffKind::Nominal) {
            result.categories.emplace_back(attribute.name, attribute.categories);
        }
    }
    return result;
}

} // namespace datasets
} // namespace ingenuityml
