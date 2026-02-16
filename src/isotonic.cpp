#include "ingenuityml/isotonic.hpp"
#include "ingenuityml/base.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace ingenuityml {
namespace isotonic {

IsotonicRegression::IsotonicRegression(bool increasing)
    : increasing_(increasing), fitted_(false) {
}

Estimator& IsotonicRegression::fit(const MatrixXd& X, const VectorXd& y) {
    validation::check_X_y(X, y);
    
    if (X.cols() != 1) {
        throw std::invalid_argument("IsotonicRegression requires 1D input");
    }
    
    // Weighted pool-adjacent-violators. Decreasing fits are an increasing fit on -y.
    std::vector<std::pair<double, double>> points;
    points.reserve(static_cast<size_t>(X.rows()));
    const double y_sign = increasing_ ? 1.0 : -1.0;
    for (int i = 0; i < X.rows(); ++i) {
        points.push_back({X(i, 0), y_sign * y(i)});
    }
    std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<double> ws;
    for (const auto& point : points) {
        if (!xs.empty() && xs.back() == point.first) {
            ys.back() += point.second;
            ws.back() += 1.0;
        } else {
            xs.push_back(point.first);
            ys.push_back(point.second);
            ws.push_back(1.0);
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
            thresholds_.push_back({xs[static_cast<size_t>(i)], y_sign * block.y});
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
    
    for (int i = 0; i < X.rows(); ++i) {
        double x_val = X(i, 0);
        double prediction = thresholds_.front().second;
        if (x_val <= thresholds_.front().first) {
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

VectorXd IsotonicRegression::transform(const VectorXd& X) const {
    MatrixXd X_mat = X;
    return predict(X_mat);
}

Params IsotonicRegression::get_params() const {
    Params params;
    params["increasing"] = increasing_ ? "true" : "false";
    return params;
}

Estimator& IsotonicRegression::set_params(const Params& params) {
    increasing_ = utils::get_param_bool(params, "increasing", increasing_);
    return *this;
}

} // namespace isotonic
} // namespace ingenuityml

