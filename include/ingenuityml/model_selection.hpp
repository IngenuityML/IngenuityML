#pragma once

#include "base.hpp"
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <tuple>
#include <random>
#include <map>
#include <memory>
#include <cmath>
#include <limits>

namespace ingenuityml {
namespace model_selection {

/**
 * Split arrays or matrices into random train and test subsets
 */
std::tuple<MatrixXd, MatrixXd, VectorXd, VectorXd> train_test_split(
    const MatrixXd& X, const VectorXd& y, double test_size = 0.25, 
    double train_size = -1, int random_state = -1, bool shuffle = true, 
    const VectorXd& stratify = VectorXd());

/**
 * Base class for cross-validators
 */
class BaseCrossValidator {
public:
    virtual ~BaseCrossValidator() = default;
    virtual std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const = 0;
    virtual int get_n_splits() const = 0;
};

/**
 * ParameterGrid - Generate parameter combinations from a grid
 */
class ParameterGrid {
private:
    std::vector<Params> grid_;

public:
    ParameterGrid(const std::map<std::string, std::vector<std::string>>& param_grid);
    const std::vector<Params>& grid() const { return grid_; }
    size_t size() const { return grid_.size(); }
};

/**
 * ParameterSampler - Randomly sample parameter combinations
 */
class ParameterSampler {
private:
    std::vector<Params> samples_;

public:
    ParameterSampler(const std::map<std::string, std::vector<std::string>>& param_distributions,
                     int n_iter, int random_state = -1);
    const std::vector<Params>& samples() const { return samples_; }
    size_t size() const { return samples_.size(); }
};

/**
 * K-Fold cross-validator
 */
class KFold : public BaseCrossValidator {
private:
    int n_splits_;
    bool shuffle_;
    int random_state_;

public:
    KFold(int n_splits = 5, bool shuffle = false, int random_state = -1);
    
    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_; }
    
    // Parameter management
    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * Repeated K-Fold cross-validator
 */
class RepeatedKFold : public BaseCrossValidator {
private:
    int n_splits_;
    int n_repeats_;
    int random_state_;

public:
    RepeatedKFold(int n_splits = 5, int n_repeats = 10, int random_state = -1);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_ * n_repeats_; }

    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * Stratified K-Fold cross-validator
 */
class StratifiedKFold : public BaseCrossValidator {
private:
    int n_splits_;
    bool shuffle_;
    int random_state_;

public:
    StratifiedKFold(int n_splits = 5, bool shuffle = false, int random_state = -1);
    
    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_; }
    
    // Parameter management
    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * Repeated Stratified K-Fold cross-validator
 */
class RepeatedStratifiedKFold : public BaseCrossValidator {
private:
    int n_splits_;
    int n_repeats_;
    int random_state_;

public:
    RepeatedStratifiedKFold(int n_splits = 5, int n_repeats = 10, int random_state = -1);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_ * n_repeats_; }

    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * Group K-Fold cross-validator
 */
class GroupKFold {
private:
    int n_splits_;

public:
    GroupKFold(int n_splits = 5);
    
    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const;
    int get_n_splits() const { return n_splits_; }
    
    // Parameter management
    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * Stratified Group K-Fold. Groups do not overlap across test folds.
 * shuffle matches scikit-learn's per-group permutation.
 */
class StratifiedGroupKFold {
private:
    int n_splits_;
    bool shuffle_;
    int random_state_;

public:
    StratifiedGroupKFold(int n_splits = 5, bool shuffle = false, int random_state = -1);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(
        const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const;
    int get_n_splits() const { return n_splits_; }
    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * Leave-One-Group-Out. One split per distinct group, groups in sorted order.
 */
class LeaveOneGroupOut {
private:
    mutable int n_splits_ = 0;

public:
    LeaveOneGroupOut() = default;

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(
        const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const;
    int get_n_splits() const { return n_splits_; }
    int get_n_splits(const VectorXd& groups) const;
};

/**
 * Leave-P-Groups-Out. Test sets are combinations of p distinct groups.
 */
class LeavePGroupsOut {
private:
    int n_groups_;
    mutable int n_splits_ = 0;

public:
    explicit LeavePGroupsOut(int n_groups = 2);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(
        const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const;
    int get_n_splits() const { return n_splits_; }
    int get_n_splits(const VectorXd& groups) const;
    Params get_params() const;
};

/**
 * ShuffleSplit cross-validator
 */
class ShuffleSplit : public BaseCrossValidator {
private:
    int n_splits_;
    double test_size_;
    double train_size_;
    int random_state_;

public:
    ShuffleSplit(int n_splits = 10, double test_size = 0.1, double train_size = -1.0, int random_state = -1);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_; }

    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * StratifiedShuffleSplit cross-validator
 */
class StratifiedShuffleSplit : public BaseCrossValidator {
private:
    int n_splits_;
    double test_size_;
    double train_size_;
    int random_state_;

public:
    StratifiedShuffleSplit(int n_splits = 10, double test_size = 0.1, double train_size = -1.0, int random_state = -1);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_; }

    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * GroupShuffleSplit cross-validator
 */
class GroupShuffleSplit {
private:
    int n_splits_;
    double test_size_;
    double train_size_;
    int random_state_;

public:
    GroupShuffleSplit(int n_splits = 5, double test_size = 0.2, double train_size = -1.0, int random_state = -1);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y, const VectorXd& groups) const;
    int get_n_splits() const { return n_splits_; }

    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * PredefinedSplit cross-validator
 */
class PredefinedSplit : public BaseCrossValidator {
private:
    std::vector<int> test_fold_;
    int n_splits_;

public:
    PredefinedSplit(const std::vector<int>& test_fold);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_; }

    const std::vector<int>& test_fold() const { return test_fold_; }
};

/**
 * Leave-One-Out cross-validator
 */
class LeaveOneOut : public BaseCrossValidator {
private:
    mutable int n_splits_ = 0;

public:
    LeaveOneOut() = default;

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_; }
};

/**
 * Leave-P-Out cross-validator
 */
class LeavePOut : public BaseCrossValidator {
private:
    int p_;
    mutable int n_splits_ = 0;

public:
    LeavePOut(int p = 2);

    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_; }

    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * Cross-validation score
 */
VectorXd cross_val_score(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                        const BaseCrossValidator& cv, const std::string& scoring = "accuracy");

struct CrossValidateResult {
    VectorXd test_score;
    VectorXd train_score;
    VectorXd fit_time;
    VectorXd score_time;
};

CrossValidateResult cross_validate(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                                   const BaseCrossValidator& cv, const std::string& scoring = "r2",
                                   bool return_train_score = false);

VectorXd cross_val_predict(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                           const BaseCrossValidator& cv);

struct LearningCurveResult {
    VectorXd train_sizes;
    MatrixXd train_scores;
    MatrixXd test_scores;
};

LearningCurveResult learning_curve(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                                   const BaseCrossValidator& cv, const VectorXd& train_sizes,
                                   const std::string& scoring = "r2", bool fractions = true);

struct ValidationCurveResult {
    MatrixXd train_scores;
    MatrixXd test_scores;
};

ValidationCurveResult validation_curve(Estimator& estimator, const MatrixXd& X, const VectorXd& y,
                                       const std::string& param_name, const VectorXd& param_range,
                                       const BaseCrossValidator& cv, const std::string& scoring = "r2");

struct SearchCvResults {
    std::vector<Params> params;
    MatrixXd split_test_score;
    VectorXd mean_test_score;
    MatrixXd split_train_score;
    VectorXd mean_train_score;
};

/**
 * Grid search cross-validation.
 * refit selects whether the best parameters are fit on the full data.
 * error_score replaces a failed fold unless raise_on_error is set.
 * return_train_score records training-fold scores in cv_results.
 * Prediction helpers delegate to the refitted estimator.
 */
class GridSearchCV {
private:
    Estimator& estimator_;
    std::vector<Params> param_grid_;
    const BaseCrossValidator& cv_;
    std::string scoring_;
    int n_jobs_;
    bool verbose_;
    bool refit_;
    double error_score_;
    bool return_train_score_;
    bool raise_on_error_;
    bool searched_ = false;
    Params best_params_;
    double best_score_ = -std::numeric_limits<double>::infinity();
    SearchCvResults cv_results_;

    void require_refit(const char* method) const;
    double evaluate_candidate(const Params& params, const MatrixXd& X, const VectorXd& y, int candidate);

public:
    GridSearchCV(Estimator& estimator, const std::vector<Params>& param_grid,
                const BaseCrossValidator& cv, const std::string& scoring = "accuracy",
                int n_jobs = 1, bool verbose = false, bool refit = true,
                double error_score = std::numeric_limits<double>::quiet_NaN(),
                bool return_train_score = false, bool raise_on_error = false);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y);
    VectorXd predict(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const;
    MatrixXd predict_proba(const MatrixXd& X) const;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    MatrixXd transform(const MatrixXd& X) const;
    MatrixXd inverse_transform(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params best_params() const;
    double best_score() const;
    const SearchCvResults& cv_results() const { return cv_results_; }
    bool refit() const { return refit_; }
    
    // Parameter management
    Params get_params() const;
    void set_params(const Params& params);
    int get_n_splits() const;
};

/**
 * Random search cross-validation.
 * A map of parameter lists is expanded like sklearn ParameterGrid and then
 * sampled with NumPy RandomState via sklearn's sample_without_replacement.
 */
class RandomizedSearchCV {
private:
    Estimator& estimator_;
    std::vector<Params> param_distributions_;
    std::map<std::string, std::vector<std::string>> distribution_lists_;
    bool lists_mode_ = false;
    const BaseCrossValidator& cv_;
    std::string scoring_;
    int n_iter_;
    int n_jobs_;
    bool verbose_;
    int random_state_;
    bool refit_;
    double error_score_;
    bool return_train_score_;
    bool raise_on_error_;
    bool searched_ = false;
    Params best_params_;
    double best_score_ = -std::numeric_limits<double>::infinity();
    SearchCvResults cv_results_;
    std::vector<Params> sampled_;

    void require_refit(const char* method) const;
    std::vector<Params> draw_candidates() const;

public:
    RandomizedSearchCV(Estimator& estimator, const std::vector<Params>& param_distributions,
                      const BaseCrossValidator& cv, const std::string& scoring = "accuracy",
                      int n_iter = 10, int n_jobs = 1, bool verbose = false, int random_state = -1,
                      bool refit = true, double error_score = std::numeric_limits<double>::quiet_NaN(),
                      bool return_train_score = false, bool raise_on_error = false);
    RandomizedSearchCV(Estimator& estimator, const std::map<std::string, std::vector<std::string>>& param_distributions,
                      const BaseCrossValidator& cv, const std::string& scoring = "accuracy",
                      int n_iter = 10, int n_jobs = 1, bool verbose = false, int random_state = -1,
                      bool refit = true, double error_score = std::numeric_limits<double>::quiet_NaN(),
                      bool return_train_score = false, bool raise_on_error = false);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y);
    VectorXd predict(const MatrixXd& X) const;
    VectorXd decision_function(const MatrixXd& X) const;
    MatrixXd predict_proba(const MatrixXd& X) const;
    MatrixXd predict_log_proba(const MatrixXd& X) const;
    MatrixXd transform(const MatrixXd& X) const;
    MatrixXd inverse_transform(const MatrixXd& X) const;
    VectorXd score_samples(const MatrixXd& X) const;
    Params best_params() const;
    double best_score() const;
    const std::vector<Params>& sampled_params() const { return sampled_; }
    const SearchCvResults& cv_results() const { return cv_results_; }
    
    // Parameter management
    Params get_params() const;
    void set_params(const Params& params);
    int get_n_splits() const;
};

/**
 * Time Series cross-validator
 * Provides train/test indices for time series data
 */
class TimeSeriesSplit : public BaseCrossValidator {
private:
    int n_splits_;
    int max_train_size_;
    int test_size_;
    int gap_;

public:
    TimeSeriesSplit(int n_splits = 5, int max_train_size = -1, int test_size = -1, int gap = 0);
    
    std::vector<std::pair<std::vector<int>, std::vector<int>>> split(const MatrixXd& X, const VectorXd& y = VectorXd()) const override;
    int get_n_splits() const override { return n_splits_; }
    
    // Parameter management
    Params get_params() const;
    void set_params(const Params& params);
};

/**
 * HalvingGridSearchCV - Successive Halving Grid Search Cross-Validation
 * 
 * Performs grid search with successive halving for efficient hyperparameter optimization.
 */
class HalvingGridSearchCV : public Estimator {
private:
    Estimator& estimator_;
    std::vector<Params> param_grid_;
    BaseCrossValidator& cv_;
    std::string scoring_;
    int factor_;
    int min_resources_;
    bool aggressive_elimination_;
    int n_jobs_;
    bool verbose_;
    Params best_params_;
    double best_score_;
    bool fitted_;

public:
    HalvingGridSearchCV(Estimator& estimator, const std::vector<Params>& param_grid,
                        BaseCrossValidator& cv, const std::string& scoring = "accuracy",
                        int factor = 3, int min_resources = 1, bool aggressive_elimination = false,
                        int n_jobs = 1, bool verbose = false);
    
    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd predict(const MatrixXd& X) const;
    Params best_params() const;
    double best_score() const;
    
    // Parameter management
    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    int get_n_splits() const;

private:
    std::vector<std::pair<Params, double>> evaluate_candidates(
        const std::vector<Params>& candidates, const MatrixXd& X, const VectorXd& y, int n_resources);
};

/**
 * HalvingRandomSearchCV - Successive Halving Randomized Search
 */
class HalvingRandomSearchCV : public Estimator {
private:
    Estimator& estimator_;
    std::map<std::string, std::vector<std::string>> param_distributions_;
    BaseCrossValidator& cv_;
    std::string scoring_;
    int n_candidates_;
    int factor_;
    int min_resources_;
    bool aggressive_elimination_;
    int random_state_;
    int n_jobs_;
    bool verbose_;
    Params best_params_;
    double best_score_;
    bool fitted_;

public:
    HalvingRandomSearchCV(Estimator& estimator, const std::map<std::string, std::vector<std::string>>& param_distributions,
                          BaseCrossValidator& cv, const std::string& scoring = "accuracy",
                          int n_candidates = 10, int factor = 3, int min_resources = 1,
                          bool aggressive_elimination = false, int random_state = -1,
                          int n_jobs = 1, bool verbose = false);

    Estimator& fit(const MatrixXd& X, const VectorXd& y) override;
    VectorXd predict(const MatrixXd& X) const;
    Params best_params() const;
    double best_score() const;

    Params get_params() const override;
    Estimator& set_params(const Params& params) override;
    bool is_fitted() const override { return fitted_; }
    int get_n_splits() const;

private:
    std::vector<std::pair<Params, double>> evaluate_candidates(
        const std::vector<Params>& candidates, const MatrixXd& X, const VectorXd& y, int n_resources);
};

} // namespace model_selection
} // namespace ingenuityml
