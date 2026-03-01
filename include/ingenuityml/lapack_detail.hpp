#pragma once

#include "ingenuityml/base.hpp"

#include <Eigen/Dense>
#include <Eigen/Cholesky>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace ingenuityml {
namespace lapack_detail {


class NumpyStream {
public:
    explicit NumpyStream(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    double random() {
        const double high = static_cast<double>(next() >> 5) * 67108864.0;
        const double low = static_cast<double>(next() >> 6);
        return (high + low) / 9007199254740992.0;
    }

    // Numpy RandomState.randint(high): mask rejection on one MT word.
    uint32_t randint(uint32_t high) {
        if (high <= 1u) {
            return 0u;
        }
        const uint32_t limit = high - 1u;
        uint32_t mask = limit;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        uint32_t draw = 0;
        do {
            draw = next() & mask;
        } while (draw > limit);
        return draw;
    }

    double standard_normal() {
        if (has_gauss_) {
            has_gauss_ = false;
            return cached_gauss_;
        }
        double x1 = 0.0;
        double x2 = 0.0;
        double radius = 0.0;
        do {
            x1 = 2.0 * random() - 1.0;
            x2 = 2.0 * random() - 1.0;
            radius = x1 * x1 + x2 * x2;
        } while (radius >= 1.0 || radius == 0.0);
        const double factor = std::sqrt(-2.0 * std::log(radius) / radius);
        cached_gauss_ = factor * x1;
        has_gauss_ = true;
        return factor * x2;
    }

    VectorXd uniform_signed(int size) {
        VectorXd draw(size);
        for (int index = 0; index < size; ++index) {
            draw(index) = -1.0 + 2.0 * random();
        }
        return draw;
    }

private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;
    bool has_gauss_ = false;
    double cached_gauss_ = 0.0;

    void twist() {
        for (int index = 0; index < 227; ++index) {
            const uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                                   (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index + 397)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        for (int index = 227; index < 623; ++index) {
            const uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                                   (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index - 227)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        const uint32_t mixed = (key_[623] & 0x80000000u) | (key_[0] & 0x7fffffffu);
        key_[623] = key_[396] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        position_ = 0;
    }

    uint32_t next() {
        if (position_ >= 624) {
            twist();
        }
        uint32_t value = key_[static_cast<size_t>(position_++)];
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680u;
        value ^= (value << 15) & 0xefc60000u;
        value ^= value >> 18;
        return value;
    }
};

inline MatrixXd permuted_lower(const MatrixXd& input) {
    const int rows = static_cast<int>(input.rows());
    const int cols = static_cast<int>(input.cols());
    const int rank = std::min(rows, cols);
    MatrixXd factor = input;
    std::vector<int> permutation(static_cast<size_t>(rows));
    std::iota(permutation.begin(), permutation.end(), 0);
    for (int column = 0; column < rank; ++column) {
        int pivot = column;
        double best = std::abs(factor(column, column));
        for (int row = column + 1; row < rows; ++row) {
            const double value = std::abs(factor(row, column));
            if (value > best) {
                best = value;
                pivot = row;
            }
        }
        if (pivot != column) {
            factor.row(column).swap(factor.row(pivot));
            std::swap(permutation[static_cast<size_t>(column)], permutation[static_cast<size_t>(pivot)]);
        }
        if (factor(column, column) != 0.0) {
            for (int row = column + 1; row < rows; ++row) {
                factor(row, column) /= factor(column, column);
                for (int next = column + 1; next < cols; ++next) {
                    factor(row, next) -= factor(row, column) * factor(column, next);
                }
            }
        }
    }
    MatrixXd lower = MatrixXd::Zero(rows, rank);
    for (int column = 0; column < rank; ++column) {
        lower(column, column) = 1.0;
        for (int row = column + 1; row < rows; ++row) {
            lower(row, column) = factor(row, column);
        }
    }
    MatrixXd permuted = MatrixXd::Zero(rows, rank);
    for (int row = 0; row < rows; ++row) {
        permuted.row(permutation[static_cast<size_t>(row)]) = lower.row(row);
    }
    return permuted;
}

struct LapackSvd {
    VectorXd singular;
    MatrixXd left;
    MatrixXd vt;
};

inline LapackSvd lapack_svd(const MatrixXd& input) {
    const int rows = static_cast<int>(input.rows());
    const int cols = static_cast<int>(input.cols());
    const int rank = std::min(rows, cols);
    LapackSvd result;
    result.singular = VectorXd::Zero(rank);
    result.left = MatrixXd::Zero(rows, rank);
    result.vt = MatrixXd::Zero(rank, cols);
#ifdef __APPLE__
    std::vector<double> matrix(static_cast<size_t>(rows * cols));
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < cols; ++column) {
            matrix[static_cast<size_t>(column * rows + row)] = input(row, column);
        }
    }
    std::vector<double> singular(static_cast<size_t>(rank));
    std::vector<double> left(static_cast<size_t>(rows * rank), 0.0);
    std::vector<double> right(static_cast<size_t>(rank * cols), 0.0);
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(8 * std::max(rank, 1)));
    char job = 'S';
    __LAPACK_int m = rows;
    __LAPACK_int n = cols;
    __LAPACK_int lda = std::max(rows, 1);
    __LAPACK_int ldu = std::max(rows, 1);
    __LAPACK_int ldvt = std::max(rank, 1);
    __LAPACK_int info = 0;
    __LAPACK_int lwork = -1;
    double query = 0.0;
    std::vector<double> original = matrix;
    dgesdd_(&job, &m, &n, matrix.data(), &lda, singular.data(), left.data(), &ldu, right.data(), &ldvt, &query,
            &lwork, iwork.data(), &info);
    lwork = static_cast<__LAPACK_int>(query);
    std::vector<double> work(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})));
    dgesdd_(&job, &m, &n, original.data(), &lda, singular.data(), left.data(), &ldu, right.data(), &ldvt, work.data(),
            &lwork, iwork.data(), &info);
    for (int index = 0; index < rank; ++index) {
        result.singular(index) = singular[static_cast<size_t>(index)];
        for (int row = 0; row < rows; ++row) {
            result.left(row, index) = left[static_cast<size_t>(index * rows + row)];
        }
        for (int column = 0; column < cols; ++column) {
            result.vt(index, column) = right[static_cast<size_t>(index + column * rank)];
        }
    }
#else
    Eigen::JacobiSVD<MatrixXd> svd(input, Eigen::ComputeThinU | Eigen::ComputeThinV);
    result.singular = svd.singularValues();
    result.left = svd.matrixU();
    result.vt = svd.matrixV().transpose();
#endif
    return result;
}

inline MatrixXd thin_q(const MatrixXd& input) {
    const int rows = static_cast<int>(input.rows());
    const int cols = static_cast<int>(input.cols());
    const int rank = std::min(rows, cols);
    if (rank == 0) {
        return MatrixXd::Zero(rows, 0);
    }
#ifdef __APPLE__
    std::vector<double> matrix(static_cast<size_t>(rows * cols));
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < cols; ++column) {
            matrix[static_cast<size_t>(column * rows + row)] = input(row, column);
        }
    }
    std::vector<double> tau(static_cast<size_t>(rank));
    __LAPACK_int m = rows;
    __LAPACK_int n = cols;
    __LAPACK_int lda = std::max(rows, 1);
    __LAPACK_int info = 0;
    __LAPACK_int lwork = -1;
    double query = 0.0;
    dgeqrf_(&m, &n, matrix.data(), &lda, tau.data(), &query, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(query);
    std::vector<double> work(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})));
    dgeqrf_(&m, &n, matrix.data(), &lda, tau.data(), work.data(), &lwork, &info);
    __LAPACK_int columns = rank;
    __LAPACK_int reflectors = rank;
    lwork = -1;
    dorgqr_(&m, &columns, &reflectors, matrix.data(), &lda, tau.data(), &query, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(query);
    work.assign(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})), 0.0);
    dorgqr_(&m, &columns, &reflectors, matrix.data(), &lda, tau.data(), work.data(), &lwork, &info);
    MatrixXd basis(rows, rank);
    for (int column = 0; column < rank; ++column) {
        for (int row = 0; row < rows; ++row) {
            basis(row, column) = matrix[static_cast<size_t>(column * rows + row)];
        }
    }
    return basis;
#else
    Eigen::HouseholderQR<MatrixXd> qr(input);
    return qr.householderQ() * MatrixXd::Identity(rows, rank);
#endif
}

inline void svd_flip(MatrixXd& left, MatrixXd& right) {
    const int count = static_cast<int>(right.rows());
    for (int index = 0; index < count; ++index) {
        int best = 0;
        double magnitude = 0.0;
        for (int entry = 0; entry < right.cols(); ++entry) {
            const double value = std::abs(right(index, entry));
            if (value > magnitude) {
                magnitude = value;
                best = entry;
            }
        }
        const double chosen = right(index, best);
        const double sign = chosen > 0.0 ? 1.0 : (chosen < 0.0 ? -1.0 : 0.0);
        right.row(index) *= sign;
        if (left.cols() == count) {
            left.col(index) *= sign;
        }
    }
}

inline VectorXd population_variance(const MatrixXd& matrix) {
    VectorXd variance(matrix.cols());
    if (matrix.rows() == 0) {
        variance.setZero();
        return variance;
    }
    const double scale = 1.0 / static_cast<double>(matrix.rows());
    for (int column = 0; column < matrix.cols(); ++column) {
        const double mean = matrix.col(column).mean();
        variance(column) = (matrix.col(column).array() - mean).square().sum() * scale;
    }
    return variance;
}

struct RandomizedParts {
    MatrixXd left;
    MatrixXd vt;
    VectorXd singular;
};

inline RandomizedParts randomized_svd(const MatrixXd& input, int n_components, int n_iter, int n_oversamples,
                               const std::string& normalizer, NumpyStream& stream) {
    MatrixXd working = input;
    const bool transpose = working.rows() < working.cols();
    if (transpose) {
        working.transposeInPlace();
    }
    const int samples = static_cast<int>(working.rows());
    const int features = static_cast<int>(working.cols());
    const int size = n_components + n_oversamples;
    MatrixXd basis(features, size);
    for (int row = 0; row < features; ++row) {
        for (int column = 0; column < size; ++column) {
            basis(row, column) = stream.standard_normal();
        }
    }
    const std::string mode = normalizer == "auto" ? (n_iter <= 2 ? "none" : "LU") : normalizer;
    auto normalize = [&](const MatrixXd& value) {
        if (mode == "QR") {
            return thin_q(value);
        }
        if (mode == "LU") {
            return permuted_lower(value);
        }
        if (mode != "none") {
            throw std::invalid_argument("power_iteration_normalizer must be auto, QR, LU, or none");
        }
        return value;
    };
    for (int iteration = 0; iteration < n_iter; ++iteration) {
        basis = normalize(working * basis);
        basis = normalize(working.transpose() * basis);
    }
    basis = thin_q(working * basis);
    const LapackSvd svd = lapack_svd(basis.transpose() * working);
    const int kept = std::min(n_components, static_cast<int>(svd.singular.size()));
    RandomizedParts parts;
    parts.singular = svd.singular.head(kept);
    if (transpose) {
        parts.left = svd.vt.topRows(kept).transpose();
        parts.vt = (basis * svd.left).leftCols(kept).transpose();
    } else {
        parts.left = (basis * svd.left).leftCols(kept);
        parts.vt = svd.vt.topRows(kept);
    }
    svd_flip(parts.left, parts.vt);
    return parts;
}


inline LapackSvd symmetric_eigh(MatrixXd gram) {
    const int size = static_cast<int>(gram.rows());
    LapackSvd result;
    result.singular = VectorXd::Zero(size);
    result.left = MatrixXd::Zero(size, size);
    result.vt = MatrixXd();
#ifdef __APPLE__
    std::vector<double> matrix(static_cast<size_t>(size * size));
    for (int row = 0; row < size; ++row) {
        for (int column = 0; column < size; ++column) {
            matrix[static_cast<size_t>(column * size + row)] = gram(row, column);
        }
    }
    std::vector<double> values(static_cast<size_t>(size));
    char job = 'V';
    char uplo = 'U';
    __LAPACK_int n = size;
    __LAPACK_int lda = std::max(size, 1);
    __LAPACK_int info = 0;
    __LAPACK_int lwork = -1;
    __LAPACK_int liwork = -1;
    double work_query = 0.0;
    __LAPACK_int iwork_query = 0;
    dsyevd_(&job, &uplo, &n, matrix.data(), &lda, values.data(), &work_query, &lwork, &iwork_query, &liwork, &info);
    lwork = static_cast<__LAPACK_int>(work_query);
    liwork = iwork_query;
    std::vector<double> work(static_cast<size_t>(std::max(lwork, __LAPACK_int{1})));
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(std::max(liwork, __LAPACK_int{1})));
    dsyevd_(&job, &uplo, &n, matrix.data(), &lda, values.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    for (int index = 0; index < size; ++index) {
        const int source = size - 1 - index;
        result.singular(index) = std::max(0.0, values[static_cast<size_t>(source)]);
        for (int row = 0; row < size; ++row) {
            result.left(row, index) = matrix[static_cast<size_t>(source * size + row)];
        }
    }
#else
    Eigen::SelfAdjointEigenSolver<MatrixXd> solver(gram);
    for (int index = 0; index < size; ++index) {
        const int source = size - 1 - index;
        result.singular(index) = std::max(0.0, solver.eigenvalues()(source));
        result.left.col(index) = solver.eigenvectors().col(source);
    }
#endif
    return result;
}

struct EigenPairs {
    VectorXd values;
    MatrixXd vectors;
};

inline MatrixXd orthonormal_basis(const MatrixXd& input) {
    if (input.cols() == 0 || input.rows() == 0) {
        return input;
    }
    return thin_q(input);
}

inline void flip_eigen_signs(MatrixXd& vectors) {
    for (int column = 0; column < vectors.cols(); ++column) {
        int pivot = 0;
        double magnitude = 0.0;
        for (int row = 0; row < vectors.rows(); ++row) {
            const double value = std::abs(vectors(row, column));
            if (value > magnitude) {
                magnitude = value;
                pivot = row;
            }
        }
        if (vectors(pivot, column) < 0.0) {
            vectors.col(column) *= -1.0;
        }
    }
}

inline VectorXd clip_psd_eigenvalues(const VectorXd& values) {
    double largest = 0.0;
    for (int index = 0; index < values.size(); ++index) {
        largest = std::max(largest, values(index));
    }
    if (values.size() > 0 && largest == 0.0 && values.maxCoeff() < 0.0) {
        throw std::invalid_argument("All eigenvalues of the kernel matrix are negative");
    }
    const double negative_tol = std::max(1e-10, 1e-5 * largest);
    VectorXd clipped = values;
    for (int index = 0; index < clipped.size(); ++index) {
        if (clipped(index) < 0.0) {
            if (std::abs(clipped(index)) > negative_tol) {
                throw std::invalid_argument("Kernel matrix has a significant negative eigenvalue");
            }
            clipped(index) = 0.0;
        } else if (largest > 0.0 && clipped(index) < largest * 1e-12) {
            clipped(index) = 0.0;
        }
    }
    return clipped;
}

inline EigenPairs dense_extremal_eigen(const MatrixXd& matrix, int count, bool largest) {
    Eigen::SelfAdjointEigenSolver<MatrixXd> solver(matrix);
    if (solver.info() != Eigen::Success) {
        throw std::invalid_argument("Eigen decomposition failed");
    }
    const int size = static_cast<int>(matrix.rows());
    const int kept = std::max(0, std::min(count, size));
    EigenPairs pairs;
    pairs.values = VectorXd::Zero(kept);
    pairs.vectors = MatrixXd::Zero(size, kept);
    for (int index = 0; index < kept; ++index) {
        const int source = largest ? size - 1 - index : index;
        pairs.values(index) = solver.eigenvalues()(source);
        pairs.vectors.col(index) = solver.eigenvectors().col(source);
    }
    return pairs;
}

inline EigenPairs lanczos_largest_eigen(const MatrixXd& matrix, int count, double tol, int max_iter, const VectorXd& start) {
    const int size = static_cast<int>(matrix.rows());
    const int kept = std::max(1, std::min(count, size));
    int limit = max_iter > 0 ? max_iter : size * 10;
    limit = std::min(limit, size);
    VectorXd direction = start.size() == size ? start : VectorXd::Ones(size);
    const double norm = direction.norm();
    if (norm > 0.0) {
        direction /= norm;
    } else {
        direction = VectorXd::Ones(size) / std::sqrt(static_cast<double>(size));
    }
    MatrixXd basis(size, limit);
    std::vector<double> diagonal;
    std::vector<double> off;
    diagonal.reserve(static_cast<size_t>(limit));
    off.reserve(static_cast<size_t>(limit));
    const double relative = tol > 0.0 ? tol : std::numeric_limits<double>::epsilon() * std::max(1.0, matrix.norm());
    EigenPairs pairs;
    pairs.values = VectorXd::Zero(kept);
    pairs.vectors = MatrixXd::Zero(size, kept);
    VectorXd previous = VectorXd::Zero(size);
    double previous_beta = 0.0;
    for (int step = 0; step < limit; ++step) {
        VectorXd product = matrix * direction;
        if (step > 0) {
            product -= previous_beta * previous;
        }
        const double alpha = direction.dot(product);
        product -= alpha * direction;
        basis.col(step) = direction;
        for (int column = 0; column <= step; ++column) {
            product -= basis.col(column).dot(product) * basis.col(column);
        }
        const double beta = product.norm();
        diagonal.push_back(alpha);
        off.push_back(beta);
        const int length = step + 1;
        MatrixXd tridiagonal = MatrixXd::Zero(length, length);
        for (int index = 0; index < length; ++index) {
            tridiagonal(index, index) = diagonal[static_cast<size_t>(index)];
            if (index + 1 < length) {
                tridiagonal(index, index + 1) = off[static_cast<size_t>(index)];
                tridiagonal(index + 1, index) = off[static_cast<size_t>(index)];
            }
        }
        Eigen::SelfAdjointEigenSolver<MatrixXd> small(tridiagonal);
        const int available = std::min(kept, length);
        pairs.values = VectorXd::Zero(kept);
        pairs.vectors = MatrixXd::Zero(size, kept);
        double worst = 0.0;
        for (int column = 0; column < available; ++column) {
            const int source = length - 1 - column;
            const VectorXd coordinate = small.eigenvectors().col(source);
            pairs.values(column) = small.eigenvalues()(source);
            pairs.vectors.col(column) = basis.leftCols(length) * coordinate;
            const double scale = std::max(1.0, std::abs(pairs.values(column)));
            worst = std::max(worst, std::abs(beta * coordinate(length - 1)) / scale);
        }
        for (int column = 0; column < available; ++column) {
            const double column_norm = pairs.vectors.col(column).norm();
            if (column_norm > 0.0) {
                pairs.vectors.col(column) /= column_norm;
            }
        }
        if (length >= kept && (beta <= 1e-14 || worst <= relative)) {
            break;
        }
        if (beta <= 1e-14) {
            break;
        }
        previous = direction;
        previous_beta = beta;
        direction = product / beta;
    }
    return pairs;
}

inline EigenPairs shift_invert_smallest_eigen(const MatrixXd& matrix, int count, double tol, int max_iter,
                                              NumpyStream& stream) {
    const int size = static_cast<int>(matrix.rows());
    const int kept = std::max(1, std::min(count, size));
    if (kept >= size) {
        return dense_extremal_eigen(matrix, kept, false);
    }
    const double sigma = -1e-5;
    MatrixXd shifted = matrix;
    for (int index = 0; index < size; ++index) {
        shifted(index, index) -= sigma;
    }
    Eigen::LDLT<MatrixXd> factor(shifted);
    if (factor.info() != Eigen::Success) {
        return dense_extremal_eigen(matrix, kept, false);
    }
    MatrixXd basis(size, kept);
    basis.col(0) = stream.uniform_signed(size);
    for (int column = 1; column < kept; ++column) {
        for (int row = 0; row < size; ++row) {
            basis(row, column) = stream.standard_normal();
        }
    }
    basis = orthonormal_basis(basis);
    const double relative = tol > 0.0 ? tol : std::numeric_limits<double>::epsilon() * std::max(1.0, matrix.norm());
    EigenPairs pairs = dense_extremal_eigen(matrix, kept, false);
    const int iterations = max_iter > 0 ? std::min(max_iter, size) : size;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        MatrixXd solved(size, kept);
        for (int column = 0; column < kept; ++column) {
            solved.col(column) = factor.solve(basis.col(column));
        }
        basis = orthonormal_basis(solved);
        const MatrixXd product = matrix * basis;
        MatrixXd gram = basis.transpose() * product;
        gram = 0.5 * (gram + gram.transpose());
        Eigen::SelfAdjointEigenSolver<MatrixXd> small(gram);
        pairs.values = small.eigenvalues().head(kept);
        pairs.vectors = basis * small.eigenvectors().leftCols(kept);
        MatrixXd residual = matrix * pairs.vectors - pairs.vectors * pairs.values.asDiagonal();
        double worst = 0.0;
        for (int column = 0; column < kept; ++column) {
            const double scale = std::max(1.0, std::abs(pairs.values(column)));
            worst = std::max(worst, residual.col(column).norm() / scale);
        }
        if (worst <= relative) {
            break;
        }
    }
    return pairs;
}

inline EigenPairs lobpcg_smallest_eigen(const MatrixXd& matrix, int count, double tol, int max_iter, NumpyStream& stream,
                                        const VectorXd* first_column, bool jacobi) {
    const int size = static_cast<int>(matrix.rows());
    const int kept = std::max(1, std::min(count, size));
    if (size < 5 * kept + 1) {
        return dense_extremal_eigen(matrix, kept, false);
    }
    MatrixXd current(size, kept);
    for (int column = 0; column < kept; ++column) {
        for (int row = 0; row < size; ++row) {
            current(row, column) = stream.standard_normal();
        }
    }
    if (first_column != nullptr && first_column->size() == size) {
        current.col(0) = *first_column;
    }
    current = orthonormal_basis(current);
    MatrixXd search = MatrixXd::Zero(size, kept);
    const VectorXd diagonal = matrix.diagonal().cwiseAbs().cwiseMax(1e-12);
    const double relative =
        tol > 0.0 ? tol : std::sqrt(static_cast<double>(size)) * std::numeric_limits<double>::epsilon();
    const int iterations = max_iter > 0 ? max_iter : 2000;
    EigenPairs pairs;
    pairs.values = VectorXd::Zero(kept);
    pairs.vectors = current;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const MatrixXd product = matrix * current;
        MatrixXd gram = current.transpose() * product;
        gram = 0.5 * (gram + gram.transpose());
        MatrixXd residual = product - current * gram;
        double worst = 0.0;
        for (int column = 0; column < kept; ++column) {
            const double scale = std::max(1.0, std::sqrt(std::abs(gram(column, column))));
            worst = std::max(worst, residual.col(column).norm() / scale);
        }
        if (jacobi) {
            for (int column = 0; column < kept; ++column) {
                residual.col(column).array() /= diagonal.array();
            }
        }
        const bool use_search = iteration > 0;
        MatrixXd block(size, use_search ? 3 * kept : 2 * kept);
        block.leftCols(kept) = current;
        block.middleCols(kept, kept) = residual;
        if (use_search) {
            block.rightCols(kept) = search;
        }
        block = orthonormal_basis(block);
        const MatrixXd projected = block.transpose() * (matrix * block);
        MatrixXd symmetric = 0.5 * (projected + projected.transpose());
        Eigen::SelfAdjointEigenSolver<MatrixXd> small(symmetric);
        const MatrixXd updated = block * small.eigenvectors().leftCols(kept);
        search = updated - current;
        current = updated;
        pairs.values = small.eigenvalues().head(kept);
        pairs.vectors = current;
        if (worst <= relative) {
            break;
        }
    }
    return pairs;
}

inline EigenPairs randomized_module_eigen(const MatrixXd& matrix, int count, int n_iter, NumpyStream& stream) {
    const int size = static_cast<int>(matrix.rows());
    const int kept = std::max(1, std::min(count, size));
    int power = n_iter;
    if (power < 0) {
        power = kept < 0.1 * static_cast<double>(size) ? 7 : 4;
    }
    const int oversample = std::min(10, std::max(0, size - kept));
    const int width = std::min(size, kept + oversample);
    MatrixXd basis(size, width);
    for (int column = 0; column < width; ++column) {
        for (int row = 0; row < size; ++row) {
            basis(row, column) = stream.standard_normal();
        }
    }
    for (int iteration = 0; iteration < power; ++iteration) {
        basis = thin_q(matrix * basis);
        basis = thin_q(matrix.transpose() * basis);
    }
    basis = thin_q(matrix * basis);
    const MatrixXd projected = basis.transpose() * matrix;
    Eigen::JacobiSVD<MatrixXd> svd(projected, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int available = std::min(kept, static_cast<int>(svd.singularValues().size()));
    EigenPairs pairs;
    pairs.values = VectorXd::Zero(available);
    pairs.vectors = MatrixXd::Zero(size, available);
    const MatrixXd left = basis * svd.matrixU().leftCols(available);
    const MatrixXd right = svd.matrixV().leftCols(available);
    for (int column = 0; column < available; ++column) {
        const double alignment = right.col(column).dot(left.col(column));
        const double sign = alignment > 0.0 ? 1.0 : (alignment < 0.0 ? -1.0 : 0.0);
        pairs.values(column) = svd.singularValues()(column) * sign;
        pairs.vectors.col(column) = left.col(column);
        const double column_norm = pairs.vectors.col(column).norm();
        if (column_norm > 0.0) {
            pairs.vectors.col(column) /= column_norm;
        }
    }
    return pairs;
}

}  // namespace lapack_detail
}  // namespace ingenuityml
