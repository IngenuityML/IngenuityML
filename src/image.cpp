#include "ingenuityml/image.hpp"
#include <array>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

namespace ingenuityml {
namespace feature_extraction {

namespace {

// NumPy RandomState: MT19937 seeded by rk_seed and randint via rk_interval.
class NumpyRandomState {
private:
    std::array<uint32_t, 624> key_{};
    int position_ = 624;

    void twist() {
        for (int index = 0; index < 227; ++index) {
            uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                             (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index + 397)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        for (int index = 227; index < 623; ++index) {
            uint32_t mixed = (key_[static_cast<size_t>(index)] & 0x80000000u) |
                             (key_[static_cast<size_t>(index + 1)] & 0x7fffffffu);
            key_[static_cast<size_t>(index)] =
                key_[static_cast<size_t>(index - 227)] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        }
        uint32_t mixed = (key_[623] & 0x80000000u) | (key_[0] & 0x7fffffffu);
        key_[623] = key_[396] ^ (mixed >> 1) ^ (mixed & 1u ? 0x9908b0dfu : 0u);
        position_ = 0;
    }

    uint32_t next() {
        if (position_ == 624) {
            twist();
        }
        uint32_t value = key_[static_cast<size_t>(position_++)];
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680u;
        value ^= (value << 15) & 0xefc60000u;
        value ^= value >> 18;
        return value;
    }

public:
    explicit NumpyRandomState(uint32_t seed) {
        uint32_t state = seed;
        for (int index = 0; index < 624; ++index) {
            key_[static_cast<size_t>(index)] = state;
            state = 1812433253u * (state ^ (state >> 30)) + static_cast<uint32_t>(index) + 1u;
        }
    }

    uint32_t randint(uint32_t high) {
        if (high <= 1) {
            return 0;
        }
        uint32_t max_value = high - 1;
        uint32_t mask = max_value;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        uint32_t draw;
        do {
            draw = next() & mask;
        } while (draw > max_value);
        return draw;
    }
};

int patch_count(int all_patches, bool limit, bool proportion, int maximum, double fraction) {
    if (!limit) {
        return all_patches;
    }
    if (proportion) {
        if (!(fraction > 0.0 && fraction < 1.0)) {
            throw std::invalid_argument("max_patches as a fraction must be between 0 and 1");
        }
        return static_cast<int>(fraction * static_cast<double>(all_patches));
    }
    if (maximum < 1) {
        throw std::invalid_argument("max_patches must be at least 1");
    }
    return std::min(maximum, all_patches);
}

} // namespace

PatchExtractor::PatchExtractor(int patch_height, int patch_width, bool limit_patches,
                               bool max_patches_is_proportion, int max_patches,
                               double max_patches_proportion, int random_state)
    : patch_height_(patch_height), patch_width_(patch_width), limit_patches_(limit_patches),
      max_patches_is_proportion_(max_patches_is_proportion), max_patches_(max_patches),
      max_patches_proportion_(max_patches_proportion), random_state_(random_state) {}

PatchBatch PatchExtractor::extract(const double* images, int n_images, int height, int width, int channels) const {
    if (images == nullptr || n_images < 1 || height < 1 || width < 1 || channels < 1) {
        throw std::invalid_argument("PatchExtractor expects a non-empty image batch");
    }
    const int patch_height = patch_height_ < 0 ? height / 10 : patch_height_;
    const int patch_width = patch_width_ < 0 ? width / 10 : patch_width_;
    if (patch_height < 1 || patch_width < 1) {
        throw std::invalid_argument("patch size must be at least 1 in each dimension");
    }
    if (patch_height > height || patch_width > width) {
        throw std::invalid_argument("patch size cannot exceed the image size");
    }
    const int rows = height - patch_height + 1;
    const int cols = width - patch_width + 1;
    const int count = patch_count(rows * cols, limit_patches_, max_patches_is_proportion_, max_patches_,
                                  max_patches_proportion_);
    const bool keep_channels = channels > 1;
    const size_t patch_values = static_cast<size_t>(patch_height) * static_cast<size_t>(patch_width) *
                                static_cast<size_t>(keep_channels ? channels : 1);
    PatchBatch batch;
    batch.values.assign(static_cast<size_t>(n_images) * static_cast<size_t>(count) * patch_values, 0.0);
    if (keep_channels) {
        batch.shape = {n_images * count, patch_height, patch_width, channels};
    } else {
        batch.shape = {n_images * count, patch_height, patch_width};
    }
    if (count == 0) {
        return batch;
    }

    std::unique_ptr<NumpyRandomState> rng;
    if (limit_patches_) {
        uint32_t seed = random_state_ >= 0 ? static_cast<uint32_t>(random_state_) : std::random_device{}();
        rng = std::make_unique<NumpyRandomState>(seed);
    }
    size_t cursor = 0;
    for (int image = 0; image < n_images; ++image) {
        std::vector<int> row_index(static_cast<size_t>(count));
        std::vector<int> col_index(static_cast<size_t>(count));
        if (!limit_patches_) {
            int slot = 0;
            for (int row = 0; row < rows; ++row) {
                for (int col = 0; col < cols; ++col) {
                    row_index[static_cast<size_t>(slot)] = row;
                    col_index[static_cast<size_t>(slot)] = col;
                    ++slot;
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                row_index[static_cast<size_t>(slot)] = static_cast<int>(rng->randint(static_cast<uint32_t>(rows)));
            }
            for (int slot = 0; slot < count; ++slot) {
                col_index[static_cast<size_t>(slot)] = static_cast<int>(rng->randint(static_cast<uint32_t>(cols)));
            }
        }
        for (int slot = 0; slot < count; ++slot) {
            const int origin_row = row_index[static_cast<size_t>(slot)];
            const int origin_col = col_index[static_cast<size_t>(slot)];
            for (int row = 0; row < patch_height; ++row) {
                for (int col = 0; col < patch_width; ++col) {
                    const size_t pixel = (((static_cast<size_t>(image) * static_cast<size_t>(height) +
                                            static_cast<size_t>(origin_row + row)) *
                                           static_cast<size_t>(width)) +
                                          static_cast<size_t>(origin_col + col)) *
                                         static_cast<size_t>(channels);
                    if (keep_channels) {
                        for (int channel = 0; channel < channels; ++channel) {
                            batch.values[cursor++] = images[pixel + static_cast<size_t>(channel)];
                        }
                    } else {
                        batch.values[cursor++] = images[pixel];
                    }
                }
            }
        }
    }
    return batch;
}

Estimator& PatchExtractor::fit(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("PatchExtractor.fit expects an image batch");
}

MatrixXd PatchExtractor::transform(const MatrixXd&) const {
    throw std::invalid_argument("PatchExtractor.transform expects an image batch");
}

MatrixXd PatchExtractor::inverse_transform(const MatrixXd&) const {
    throw std::invalid_argument("PatchExtractor does not support inverse_transform");
}

MatrixXd PatchExtractor::fit_transform(const MatrixXd&, const VectorXd&) {
    throw std::invalid_argument("PatchExtractor.fit_transform expects an image batch");
}

Params PatchExtractor::get_params() const {
    return {{"patch_height", std::to_string(patch_height_)},
            {"patch_width", std::to_string(patch_width_)},
            {"limit_patches", limit_patches_ ? "true" : "false"},
            {"max_patches", std::to_string(max_patches_)},
            {"max_patches_proportion", std::to_string(max_patches_proportion_)},
            {"random_state", std::to_string(random_state_)}};
}

Estimator& PatchExtractor::set_params(const Params& params) {
    patch_height_ = utils::get_param_int(params, "patch_height", patch_height_);
    patch_width_ = utils::get_param_int(params, "patch_width", patch_width_);
    limit_patches_ = utils::get_param_bool(params, "limit_patches", limit_patches_);
    max_patches_ = utils::get_param_int(params, "max_patches", max_patches_);
    max_patches_proportion_ = utils::get_param_double(params, "max_patches_proportion", max_patches_proportion_);
    max_patches_is_proportion_ = max_patches_proportion_ > 0.0 && max_patches_proportion_ < 1.0 && max_patches_ == 0;
    random_state_ = utils::get_param_int(params, "random_state", random_state_);
    return *this;
}

} // namespace feature_extraction
} // namespace ingenuityml
