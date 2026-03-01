#include "ingenuityml/isotonic.hpp"
#include "ingenuityml/base.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ingenuityml {
namespace isotonic {

IsotonicRegression::IsotonicRegression(bool increasing, double y_min, double y_max, const std::string& out_of_bounds)
    : increasing_(increasing), fitted_(false), has_y_min_(std::isfinite(y_min)), has_y_max_(std::isfinite(y_max)),
      lower_bound_(y_min), upper_bound_(y_max), out_of_bounds_(out_of_bounds) {
    if (out_of_bounds_ != "nan" && out_of_bounds_ != "clip" && out_of_bounds_ != "raise") {
        throw std::invalid_argument("out_of_bounds must be 'nan', 'clip', or 'raise'");
    }
    if (has_y_min_ && has_y_max_ && lower_bound_ > upper_bound_) {
        throw std::invalid_argument("y_min must be less than or equal to y_max");
    }
}

Estimator& IsotonicRegression::fit(const MatrixXd& X, const VectorXd& y) {
    return fit(X, y, VectorXd());
}

Estimator& IsotonicRegression::fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    validation::check_X_y(X, y);
    
    if (X.cols() != 1) {
        throw std::invalid_argument("IsotonicRegression requires 1D input");
    }
    if (sample_weight.size() != 0 && sample_weight.size() != X.rows()) {
        throw std::invalid_argument("sample_weight must have one value per sample");
    }
    
    // Weighted pool-adjacent-violators. Decreasing fits are an increasing fit on -y.
    std::vector<std::tuple<double, double, double>> points;
    points.reserve(static_cast<size_t>(X.rows()));
    const double y_sign = increasing_ ? 1.0 : -1.0;
    for (int i = 0; i < X.rows(); ++i) {
        const double weight = sample_weight.size() == 0 ? 1.0 : sample_weight(i);
        if (weight < 0.0) {
            throw std::invalid_argument("sample_weight must be non-negative");
        }
        if (weight == 0.0) {
            continue;
        }
        points.push_back({X(i, 0), y_sign * y(i), weight});
    }
    if (points.empty()) {
        throw std::invalid_argument("sample_weight must contain at least one positive value");
    }
    std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return std::get<0>(a) < std::get<0>(b);
    });

    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<double> ws;
    for (const auto& point : points) {
        if (!xs.empty() && xs.back() == std::get<0>(point)) {
            ys.back() += std::get<2>(point) * std::get<1>(point);
            ws.back() += std::get<2>(point);
        } else {
            xs.push_back(std::get<0>(point));
            ys.push_back(std::get<2>(point) * std::get<1>(point));
            ws.push_back(std::get<2>(point));
        }
    }
    for (size_t i = 0; i < ys.size(); ++i) {
        ys[i] /= ws[i];
    }

    struct Block {
        double y;
        double w;
        int start;
        int end;
    };
    std::vector<Block> blocks;
    blocks.reserve(xs.size());
    for (int i = 0; i < static_cast<int>(xs.size()); ++i) {
        blocks.push_back(Block{ys[static_cast<size_t>(i)], ws[static_cast<size_t>(i)], i, i});
        while (blocks.size() >= 2 && blocks[blocks.size() - 2].y > blocks.back().y) {
            Block right = blocks.back();
            blocks.pop_back();
            Block left = blocks.back();
            blocks.pop_back();
            double w = left.w + right.w;
            double level = (left.y * left.w + right.y * right.w) / w;
            blocks.push_back(Block{level, w, left.start, right.end});
        }
    }

    thresholds_.clear();
    thresholds_.reserve(xs.size());
    for (const Block& block : blocks) {
        for (int i = block.start; i <= block.end; ++i) {
            double level = y_sign * block.y;
            if (has_y_min_) {
                level = std::max(level, lower_bound_);
            }
            if (has_y_max_) {
                level = std::min(level, upper_bound_);
            }
            thresholds_.push_back({xs[static_cast<size_t>(i)], level});
        }
    }

    X_min_ = VectorXd::Constant(1, thresholds_.front().first);
    X_max_ = VectorXd::Constant(1, thresholds_.back().first);
    y_min_ = VectorXd::Constant(1, thresholds_.front().second);
    y_max_ = VectorXd::Constant(1, thresholds_.back().second);
    
    fitted_ = true;
    return *this;
}

VectorXd IsotonicRegression::predict(const MatrixXd& X) const {
    if (!fitted_) {
        throw std::runtime_error("IsotonicRegression must be fitted before predict");
    }
    
    VectorXd predictions = VectorXd::Zero(X.rows());
    
    const bool single_point = thresholds_.size() == 1;
    for (int i = 0; i < X.rows(); ++i) {
        double x_val = X(i, 0);
        double prediction = thresholds_.front().second;
        const bool below = x_val < thresholds_.front().first;
        const bool above = x_val > thresholds_.back().first;
        if (!single_point && (below || above)) {
            if (out_of_bounds_ == "raise") {
                throw std::invalid_argument("X contains values outside the interpolation range");
            }
            if (out_of_bounds_ == "nan") {
                predictions(i) = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            x_val = std::min(std::max(x_val, thresholds_.front().first), thresholds_.back().first);
        }
        if (single_point || x_val <= thresholds_.front().first) {
            prediction = thresholds_.front().second;
        } else if (x_val >= thresholds_.back().first) {
            prediction = thresholds_.back().second;
        } else {
            for (size_t j = 0; j + 1 < thresholds_.size(); ++j) {
                double x0 = thresholds_[j].first;
                double x1 = thresholds_[j + 1].first;
                if (x_val >= x0 && x_val <= x1) {
                    double span = x1 - x0;
                    double t = span > 0.0 ? (x_val - x0) / span : 0.0;
                    prediction = thresholds_[j].second + t * (thresholds_[j + 1].second - thresholds_[j].second);
                    break;
                }
            }
        }
        predictions(i) = prediction;
    }
    
    return predictions;
}

VectorXd IsotonicRegression::fit_transform(const MatrixXd& X, const VectorXd& y) {
    return fit_transform(X, y, VectorXd());
}

VectorXd IsotonicRegression::fit_transform(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight) {
    fit(X, y, sample_weight);
    return predict(X);
}

VectorXd IsotonicRegression::transform(const VectorXd& X) const {
    MatrixXd X_mat = X;
    return predict(X_mat);
}

Params IsotonicRegression::get_params() const {
    Params params;
    params["increasing"] = increasing_ ? "true" : "false";
    params["y_min"] = has_y_min_ ? std::to_string(lower_bound_) : "None";
    params["y_max"] = has_y_max_ ? std::to_string(upper_bound_) : "None";
    params["out_of_bounds"] = out_of_bounds_;
    return params;
}

Estimator& IsotonicRegression::set_params(const Params& params) {
    increasing_ = utils::get_param_bool(params, "increasing", increasing_);
    auto lower = params.find("y_min");
    if (lower != params.end() && lower->second != "None") {
        lower_bound_ = std::stod(lower->second);
        has_y_min_ = true;
    }
    auto upper = params.find("y_max");
    if (upper != params.end() && upper->second != "None") {
        upper_bound_ = std::stod(upper->second);
        has_y_max_ = true;
    }
    auto bounds = params.find("out_of_bounds");
    if (bounds != params.end()) {
        out_of_bounds_ = bounds->second;
    }
    return *this;
}

} // namespace isotonic
} // namespace ingenuityml

