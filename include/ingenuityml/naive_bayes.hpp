/**
 * Gaussian Naive Bayes classifier
 */
#ifndef CXML_NAIVE_BAYES_HPP
#define CXML_NAIVE_BAYES_HPP

#include "base.hpp"
#include <map>
#include <set>
#include <string>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace ingenuityml {
namespace naive_bayes {

class GaussianNB : public Estimator, public Classifier {
private:
    // class -> prior
    std::map<int, double> class_prior_;
    std::map<int, double> class_count_;
    // class -> mean vector
    std::map<int, VectorXd> theta_;
    // class -> variance vector, including epsilon_
    std::map<int, VectorXd> sigma_;
    std::vector<int> classes_;
    bool fitted_ = false;
    bool use_priors_ = false;
    double var_smoothing_ = 1e-9;
    double epsilon_ = 0.0;
    VectorXd priors_;

public:
    GaussianNB(double var_smoothing = 1e-9) : var_smoothing_(var_smoothing) {}

    void set_priors(const VectorXd& priors);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    Estimator& fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight);
    Estimator& partial_fit(const MatrixXd& X, const VectorXd& y, const VectorXd& sample_weight = VectorXd(),
                           const std::vector<int>& classes = {});
    VectorXi predict_classes(const MatrixXd& X) const override;
    MatrixXd predict_proba(const MatrixXd& X) const override;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const override;
    Params get_params() const override {
        std::ostringstream text;
        text << std::setprecision(std::numeric_limits<double>::max_digits10) << var_smoothing_;
        Params p; p["var_smoothing"] = text.str(); return p;
    }
    Estimator& set_params(const Params& params) override {
        var_smoothing_ = utils::get_param_double(params, "var_smoothing", 1e-9);
        return *this;
    }
    bool is_fitted() const override { return fitted_; }
    
    // Model persistence
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);

private:
    double log_gaussian_likelihood(double x, double mean, double var) const;
};

} // namespace naive_bayes
} // namespace ingenuityml

#endif // CXML_NAIVE_BAYES_HPP


