//! Cross-conformal (CV+) and jackknife+ prediction methods.

use crate::cv::{create_folds, fold_indices, subset_rows, subset_vec};
use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::new_data::check_grid_length;

use super::{
    argmax, build_classification_result, build_regression_result, ceil_rank,
    check_scalar_covariates, compute_cal_scores, conformal_quantile, conformal_rank,
    empirical_coverage, subset_vec_usize, vstack, vstack_opt, ClassificationScore,
    ConformalClassificationResult, ConformalMethod, ConformalRegressionResult,
};

/// Require test curves on the training grid and matching scalar covariates.
fn check_test_input(
    data: &FdMatrix,
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
) -> Result<(), FdarError> {
    check_grid_length(test_data, data.ncols(), "test_data")?;
    check_scalar_covariates(scalar_train, data.nrows(), scalar_test, test_data.nrows())
}

/// Reject the output of a user closure if it has the wrong length or is all NaN.
///
/// The infallible `predict_*` functions return NaN for every curve if the input does not match
/// the fit. `argmax` and the averages over folds would hide that.
fn check_closure_output(
    len: usize,
    expected: usize,
    all_nan: bool,
    operation: &'static str,
) -> Result<(), FdarError> {
    if len != expected {
        return Err(FdarError::ComputationFailed {
            operation,
            detail: format!("the closure returned {len} predictions for {expected} curves"),
        });
    }
    if all_nan {
        return Err(FdarError::ComputationFailed {
            operation,
            detail: "the closure returned only NaN; check that the curves and covariates it \
                     predicts for match those it fits on"
                .to_string(),
        });
    }
    Ok(())
}

/// [`check_closure_output`] for one prediction per curve.
fn check_predictions(
    preds: &[f64],
    expected: usize,
    operation: &'static str,
) -> Result<(), FdarError> {
    let all_nan = preds.iter().all(|p| p.is_nan());
    check_closure_output(preds.len(), expected, all_nan, operation)
}

/// Validate inputs for `cv_conformal_regression`.
fn validate_cv_regression_inputs(
    n: usize,
    n_test: usize,
    y_len: usize,
    alpha: f64,
) -> Result<(), FdarError> {
    if n < 4 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 4 observations".to_string(),
            actual: format!("{n}"),
        });
    }
    if n_test == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "test_data",
            expected: "at least 1 observation".to_string(),
            actual: "0".to_string(),
        });
    }
    if y_len != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n}"),
            actual: format!("{y_len}"),
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "alpha",
            message: format!("must be in (0, 1), got {alpha}"),
        });
    }
    Ok(())
}

/// Run one fold of cross-conformal regression.
///
/// Fits the model on train indices, predicts on calibration + test combined,
/// stores calibration residuals at original indices, and accumulates test predictions.
/// Returns `Err` if `fit_predict` returns `None`; returns `Ok(false)` for empty folds.
#[allow(clippy::too_many_arguments)]
fn run_cv_regression_fold(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
    train_idx: &[usize],
    test_idx: &[usize],
    fold: usize,
    n_test: usize,
    all_cal_residuals: &mut [f64],
    test_preds_sum: &mut [f64],
    fit_predict: &dyn Fn(
        &FdMatrix,
        &[f64],
        Option<&FdMatrix>,
        &FdMatrix,
        Option<&FdMatrix>,
    ) -> Option<(Vec<f64>, Vec<f64>)>,
) -> Result<bool, FdarError> {
    if train_idx.is_empty() || test_idx.is_empty() {
        return Ok(false);
    }

    let train_data = subset_rows(data, train_idx);
    let train_y = subset_vec(y, train_idx);
    let train_sc = scalar_train.map(|sc| subset_rows(sc, train_idx));
    let cal_data = subset_rows(data, test_idx);
    let cal_sc = scalar_train.map(|sc| subset_rows(sc, test_idx));

    // Single call: predict on combined [cal_data; test_data] to avoid double model fit
    let n_cal_fold = cal_data.nrows();
    let combined = vstack(&cal_data, test_data);
    let combined_sc = vstack_opt(cal_sc.as_ref(), scalar_test);
    let (all_preds, _) = fit_predict(
        &train_data,
        &train_y,
        train_sc.as_ref(),
        &combined,
        combined_sc.as_ref(),
    )
    .ok_or_else(|| FdarError::ComputationFailed {
        operation: "cv_conformal_regression",
        detail: format!("fit_predict closure returned None on fold {fold}"),
    })?;

    check_predictions(&all_preds, combined.nrows(), "cv_conformal_regression")?;

    // Split predictions: first n_cal_fold are calibration, rest are test
    let cal_preds = &all_preds[..n_cal_fold];
    let test_preds_fold = &all_preds[n_cal_fold..];

    // Store calibration residuals at their original positions
    for (local_i, &orig_i) in test_idx.iter().enumerate() {
        if local_i < cal_preds.len() {
            all_cal_residuals[orig_i] = (y[orig_i] - cal_preds[local_i]).abs();
        }
    }

    for j in 0..n_test {
        test_preds_sum[j] += test_preds_fold[j];
    }
    Ok(true)
}

/// Cross-conformal (CV+) prediction intervals for regression.
///
/// Uses K-fold CV: each fold produces out-of-fold predictions that serve
/// as calibration residuals, so no data is "wasted" on calibration.
///
/// The `fit_predict` closure takes `(train_data, train_y, train_sc, predict_data, predict_sc)`,
/// fits a model on `train_data`/`train_y`, and returns `Some((preds, _))` — predictions on
/// `predict_data`. Only the first element of the tuple is used; the second is ignored.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 observations,
/// `test_data` is empty or not on the grid of `data`, `y` length differs from the number of
/// rows in `data`, or the scalar covariates are given for only one of the two data sets, have
/// different columns, or do not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `alpha` is not in (0, 1).
/// Returns [`FdarError::ComputationFailed`] if the `fit_predict` closure returns `None`,
/// only NaN, or a wrong number of predictions on any fold, or no valid folds are produced.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn cv_conformal_regression(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
    fit_predict: impl Fn(
        &FdMatrix,
        &[f64],
        Option<&FdMatrix>,
        &FdMatrix,
        Option<&FdMatrix>,
    ) -> Option<(Vec<f64>, Vec<f64>)>,
    n_folds: usize,
    alpha: f64,
    seed: u64,
) -> Result<ConformalRegressionResult, FdarError> {
    let n = data.nrows();
    let n_test = test_data.nrows();
    validate_cv_regression_inputs(n, n_test, y.len(), alpha)?;
    check_test_input(data, test_data, scalar_train, scalar_test)?;
    let n_folds = n_folds.max(2).min(n);

    let folds = create_folds(n, n_folds, seed);
    let mut all_cal_residuals = vec![0.0; n];
    let mut test_preds_sum = vec![0.0; n_test];
    let mut n_models = 0usize;

    for fold in 0..n_folds {
        let (train_idx, test_idx) = fold_indices(&folds, fold);
        let advanced = run_cv_regression_fold(
            data,
            y,
            test_data,
            scalar_train,
            scalar_test,
            &train_idx,
            &test_idx,
            fold,
            n_test,
            &mut all_cal_residuals,
            &mut test_preds_sum,
            &fit_predict,
        )?;
        if advanced {
            n_models += 1;
        }
    }

    if n_models == 0 {
        return Err(FdarError::ComputationFailed {
            operation: "cv_conformal_regression",
            detail: "no valid folds produced".to_string(),
        });
    }

    // Average test predictions across folds
    let test_predictions: Vec<f64> = test_preds_sum
        .iter()
        .map(|&s| s / n_models as f64)
        .collect();

    Ok(build_regression_result(
        all_cal_residuals,
        test_predictions,
        alpha,
        ConformalMethod::CrossConformal { n_folds },
    ))
}

/// Run one fold of cross-conformal classification.
///
/// Fits the model on train indices, predicts on calibration + test combined,
/// and returns `(cal_scores_with_indices, test_probs)`.
fn conformal_classif_fold(
    data: &FdMatrix,
    y: &[usize],
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
    train_idx: &[usize],
    test_idx: &[usize],
    fold: usize,
    score_type: ClassificationScore,
    fit_predict_probs: &dyn Fn(
        &FdMatrix,
        &[usize],
        Option<&FdMatrix>,
        &FdMatrix,
        Option<&FdMatrix>,
    ) -> Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)>,
) -> Result<(Vec<(usize, f64)>, Vec<Vec<f64>>), FdarError> {
    let train_data = subset_rows(data, train_idx);
    let train_y = subset_vec_usize(y, train_idx);
    let train_sc = scalar_train.map(|sc| subset_rows(sc, train_idx));
    let cal_data = subset_rows(data, test_idx);
    let cal_sc = scalar_train.map(|sc| subset_rows(sc, test_idx));

    // Single call: predict on combined [cal_data; test_data] to avoid double model fit
    let n_cal_fold = cal_data.nrows();
    let combined = vstack(&cal_data, test_data);
    let combined_sc = vstack_opt(cal_sc.as_ref(), scalar_test);
    let (all_probs, _) = fit_predict_probs(
        &train_data,
        &train_y,
        train_sc.as_ref(),
        &combined,
        combined_sc.as_ref(),
    )
    .ok_or_else(|| FdarError::ComputationFailed {
        operation: "cv_conformal_classification",
        detail: format!("fit_predict_probs closure returned None on fold {fold}"),
    })?;

    let all_nan = all_probs.iter().flatten().all(|p| p.is_nan());
    check_closure_output(
        all_probs.len(),
        combined.nrows(),
        all_nan,
        "cv_conformal_classification",
    )?;

    // Split predictions: first n_cal_fold are calibration, rest are test
    let cal_probs: Vec<Vec<f64>> = all_probs[..n_cal_fold].to_vec();
    let test_probs: Vec<Vec<f64>> = all_probs[n_cal_fold..].to_vec();

    // Calibration scores paired with original indices
    let cal_true = subset_vec_usize(y, test_idx);
    let cal_scores = compute_cal_scores(&cal_probs, &cal_true, score_type);
    let indexed_scores: Vec<(usize, f64)> = test_idx
        .iter()
        .enumerate()
        .filter(|&(local_i, _)| local_i < cal_scores.len())
        .map(|(local_i, &orig_i)| (orig_i, cal_scores[local_i]))
        .collect();

    Ok((indexed_scores, test_probs))
}

/// Aggregate per-fold conformal classification results into a final prediction.
///
/// Averages test probabilities across folds, determines predicted classes, and
/// builds the final [`ConformalClassificationResult`].
fn aggregate_conformal_results(
    all_cal_scores: Vec<f64>,
    test_probs_sum: &[Vec<f64>],
    n_models: usize,
    n_folds: usize,
    alpha: f64,
    score_type: ClassificationScore,
) -> Result<ConformalClassificationResult, FdarError> {
    if n_models == 0 {
        return Err(FdarError::ComputationFailed {
            operation: "cv_conformal_classification",
            detail: "no valid folds produced".to_string(),
        });
    }

    let test_probs_avg: Vec<Vec<f64>> = test_probs_sum
        .iter()
        .map(|probs| probs.iter().map(|&p| p / n_models as f64).collect())
        .collect();
    let test_pred_classes: Vec<usize> = test_probs_avg.iter().map(|p| argmax(p)).collect();

    Ok(build_classification_result(
        all_cal_scores,
        &test_probs_avg,
        test_pred_classes,
        alpha,
        ConformalMethod::CrossConformal { n_folds },
        score_type,
    ))
}

/// Validate inputs and resolve n_classes for `cv_conformal_classification`.
///
/// Returns `n_classes` on success.
fn validate_cv_classif_inputs(
    n: usize,
    n_test: usize,
    y: &[usize],
    alpha: f64,
) -> Result<usize, FdarError> {
    if n < 4 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 4 observations".to_string(),
            actual: format!("{n}"),
        });
    }
    if n_test == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "test_data",
            expected: "at least 1 observation".to_string(),
            actual: "0".to_string(),
        });
    }
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n}"),
            actual: format!("{}", y.len()),
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "alpha",
            message: format!("must be in (0, 1), got {alpha}"),
        });
    }
    let n_classes = y
        .iter()
        .copied()
        .max()
        .ok_or_else(|| FdarError::InvalidDimension {
            parameter: "y",
            expected: "non-empty label vector".to_string(),
            actual: "empty".to_string(),
        })?
        + 1;
    Ok(n_classes)
}

/// Require a probability for the largest label, `n_classes - 1`, in at least one fold.
///
/// Every class has training curves in some fold, so labels such as `1..=G` for a classifier that
/// numbers its classes from 0 are the reason if it is missing in all of them.
fn check_label_probabilities(
    n_classes: usize,
    n_probs: usize,
    n_models: usize,
) -> Result<(), FdarError> {
    if n_models == 0 || n_probs >= n_classes {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter: "y",
        message: format!(
            "labels must be indices into the class probabilities, got {} but at most {n_probs} \
             probabilities per curve",
            n_classes - 1
        ),
    })
}

/// Cross-conformal (CV+) prediction sets for classification.
///
/// The labels `y` are indices into the probability vectors: `0, 1, ..., G - 1` for `G` classes.
///
/// The `fit_predict_probs` closure takes `(train_data, train_y, train_sc, predict_data, predict_sc)`,
/// fits on `train_data`/`train_y`, and returns `Some((probs, _))` — probability vectors on
/// `predict_data`. Only the first element of the tuple is used.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 observations,
/// `test_data` is empty or not on the grid of `data`, `y` length differs from the number of
/// rows in `data`, `y` is empty (no classes can be determined), or the scalar covariates are
/// given for only one of the two data sets, have different columns, or do not have one row per
/// curve.
/// Returns [`FdarError::InvalidParameter`] if `alpha` is not in (0, 1), or if no fold has a
/// probability for the largest label.
/// Returns [`FdarError::ComputationFailed`] if the `fit_predict_probs` closure returns
/// `None`, only NaN, or a wrong number of predictions on any fold, or no valid folds are produced.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn cv_conformal_classification(
    data: &FdMatrix,
    y: &[usize],
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
    fit_predict_probs: impl Fn(
        &FdMatrix,
        &[usize],
        Option<&FdMatrix>,
        &FdMatrix,
        Option<&FdMatrix>,
    ) -> Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)>,
    n_folds: usize,
    score_type: ClassificationScore,
    alpha: f64,
    seed: u64,
) -> Result<ConformalClassificationResult, FdarError> {
    let n = data.nrows();
    let n_test = test_data.nrows();
    let n_classes = validate_cv_classif_inputs(n, n_test, y, alpha)?;
    check_test_input(data, test_data, scalar_train, scalar_test)?;
    let n_folds = n_folds.max(2).min(n);

    let folds = create_folds(n, n_folds, seed);
    let mut all_cal_scores = vec![0.0; n];
    let mut test_probs_sum: Vec<Vec<f64>> = vec![vec![0.0; n_classes]; n_test];
    let mut n_models = 0usize;
    let mut n_probs = 0usize;

    for fold in 0..n_folds {
        let (train_idx, test_idx) = fold_indices(&folds, fold);
        if train_idx.is_empty() || test_idx.is_empty() {
            continue;
        }

        let (indexed_scores, test_probs) = conformal_classif_fold(
            data,
            y,
            test_data,
            scalar_train,
            scalar_test,
            &train_idx,
            &test_idx,
            fold,
            score_type,
            &fit_predict_probs,
        )?;

        for (orig_i, score) in indexed_scores {
            all_cal_scores[orig_i] = score;
        }
        n_probs = test_probs.iter().map(Vec::len).fold(n_probs, usize::max);
        for j in 0..n_test.min(test_probs.len()) {
            for c in 0..n_classes.min(test_probs[j].len()) {
                test_probs_sum[j][c] += test_probs[j][c];
            }
        }
        n_models += 1;
    }
    check_label_probabilities(n_classes, n_probs, n_models)?;

    aggregate_conformal_results(
        all_cal_scores,
        &test_probs_sum,
        n_models,
        n_folds,
        alpha,
        score_type,
    )
}

// ═══════════════════════════════════════════════════════════════════════════
// Jackknife+
// ═══════════════════════════════════════════════════════════════════════════

/// Jackknife+ prediction intervals for regression.
///
/// LOO-based conformal: for each i = 1..n, fits model on all data except i,
/// computes LOO residual and test predictions. Constructs intervals from the
/// distribution of signed residuals.
///
/// Each bound needs at least `2 / alpha - 1` curves, 19 for `alpha = 0.1`. With fewer, the lower bound is `-∞` and
/// the upper bound is the largest value, for which the coverage is not guaranteed.
/// [`jackknife_plus_regression_strict`] returns an error then.
///
/// Requires n refits, so this is the most sample-efficient but most expensive method.
///
/// The `fit_predict` closure takes `(train_data, train_y, train_sc, predict_data, predict_sc)`
/// and returns `Some((predictions, _))` — predictions on `predict_data`.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 observations,
/// `test_data` is empty or not on the grid of `data`, `y` length differs from the number of
/// rows in `data`, or the scalar covariates are given for only one of the two data sets, have
/// different columns, or do not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `alpha` is not in (0, 1).
/// Returns [`FdarError::ComputationFailed`] if the `fit_predict` closure returns `None`,
/// only NaN, or a wrong number of predictions on any leave-one-out iteration.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn jackknife_plus_regression(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
    fit_predict: impl Fn(
        &FdMatrix,
        &[f64],
        Option<&FdMatrix>,
        &FdMatrix,
        Option<&FdMatrix>,
    ) -> Option<(Vec<f64>, Vec<f64>)>,
    alpha: f64,
) -> Result<ConformalRegressionResult, FdarError> {
    let n = data.nrows();
    let n_test = test_data.nrows();
    if n < 4 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 4 observations".to_string(),
            actual: format!("{n}"),
        });
    }
    if n_test == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "test_data",
            expected: "at least 1 observation".to_string(),
            actual: "0".to_string(),
        });
    }
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n}"),
            actual: format!("{}", y.len()),
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "alpha",
            message: format!("must be in (0, 1), got {alpha}"),
        });
    }

    check_test_input(data, test_data, scalar_train, scalar_test)?;

    let mut loo_residuals = vec![0.0; n];
    // For each test point, store predictions from all n LOO models
    let mut test_preds_all = vec![vec![0.0; n]; n_test];

    for i in 0..n {
        let train_idx: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        let loo_idx = vec![i];

        let train_data = subset_rows(data, &train_idx);
        let train_y = subset_vec(y, &train_idx);
        let train_sc = scalar_train.map(|sc| subset_rows(sc, &train_idx));
        let loo_data = subset_rows(data, &loo_idx);
        let loo_sc = scalar_train.map(|sc| subset_rows(sc, &loo_idx));

        // Predict on LOO observation
        let (loo_pred, _) = fit_predict(
            &train_data,
            &train_y,
            train_sc.as_ref(),
            &loo_data,
            loo_sc.as_ref(),
        )
        .ok_or_else(|| FdarError::ComputationFailed {
            operation: "jackknife_plus_regression",
            detail: format!("fit_predict closure returned None on LOO iteration {i}"),
        })?;

        check_predictions(&loo_pred, 1, "jackknife_plus_regression")?;
        loo_residuals[i] = (y[i] - loo_pred[0]).abs();

        // Predict on test data
        let (test_preds, _) = fit_predict(
            &train_data,
            &train_y,
            train_sc.as_ref(),
            test_data,
            scalar_test,
        )
        .ok_or_else(|| FdarError::ComputationFailed {
            operation: "jackknife_plus_regression",
            detail: format!(
                "fit_predict closure returned None on test prediction for LOO iteration {i}"
            ),
        })?;

        check_predictions(&test_preds, n_test, "jackknife_plus_regression")?;
        for j in 0..n_test {
            test_preds_all[j][i] = test_preds[j];
        }
    }

    // For each test point: construct interval from the distribution of
    // y_{-i}(x_test) +/- R_i across all i
    let q_hi = 1.0 - alpha / 2.0;

    let mut predictions = vec![0.0; n_test];
    let mut lower = vec![0.0; n_test];
    let mut upper = vec![0.0; n_test];

    for j in 0..n_test {
        // Mean prediction
        predictions[j] = test_preds_all[j].iter().sum::<f64>() / n as f64;

        // Lower bounds: y_{-i}(x_test) - R_i
        let mut lower_vals: Vec<f64> = (0..n)
            .map(|i| test_preds_all[j][i] - loo_residuals[i])
            .collect();
        // A NaN counts as the smallest value here and as the largest one below, so that the interval gets
        // wider or NaN, never narrower.
        lower_vals.sort_by(|a, b| {
            a.partial_cmp(b)
                .unwrap_or_else(|| b.is_nan().cmp(&a.is_nan()))
        });
        // Lower bound: floor((n+1)*q_lo) as rank (Barber et al. 2021, Corollary 2)
        // The mirror image of the upper rank
        let lo_k = (n + 1) - ceil_rank((n + 1) as f64 * q_hi);
        if lo_k == 0 {
            lower[j] = f64::NEG_INFINITY;
        } else {
            lower[j] = lower_vals[(lo_k - 1).min(n.saturating_sub(1))];
        }

        // Upper bounds: y_{-i}(x_test) + R_i
        let mut upper_vals: Vec<f64> = (0..n)
            .map(|i| test_preds_all[j][i] + loo_residuals[i])
            .collect();
        crate::helpers::sort_nan_safe(&mut upper_vals);
        let hi_k = ceil_rank((n + 1) as f64 * q_hi);
        let hi_idx = if hi_k > n {
            n.saturating_sub(1)
        } else {
            (hi_k - 1).min(n.saturating_sub(1))
        };
        upper[j] = upper_vals[hi_idx];
    }

    // Coverage on LOO (using mean prediction)
    let residual_quantile = {
        let mut r = loo_residuals.clone();
        conformal_quantile(&mut r, alpha)
    };
    let coverage = empirical_coverage(&loo_residuals, residual_quantile);

    Ok(ConformalRegressionResult {
        predictions,
        lower,
        upper,
        residual_quantile,
        coverage,
        calibration_scores: loo_residuals,
        method: ConformalMethod::JackknifePlus,
    })
}

/// [`jackknife_plus_regression`] with an error if there are too few curves for the coverage. Otherwise the results
/// are the same.
///
/// The interval leaves out `alpha / 2` on each side, so at least `2 / alpha - 1` curves are needed, for example 19
/// for `alpha = 0.1`. The check comes before the first fit.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are too few curves, and the errors of [`jackknife_plus_regression`].
///
/// # Examples
///
/// ```
/// use fdars_core::conformal::{jackknife_plus_regression, jackknife_plus_regression_strict};
/// use fdars_core::FdMatrix;
///
/// // The model predicts the mean response of the training curves.
/// let mean = |_: &FdMatrix, y: &[f64], _: Option<&FdMatrix>, new: &FdMatrix, _: Option<&FdMatrix>| {
///     let mean = y.iter().sum::<f64>() / y.len() as f64;
///     Some((vec![mean; new.nrows()], vec![]))
/// };
/// let y: Vec<f64> = (0..10).map(|i| i as f64).collect();
/// let data = FdMatrix::zeros(10, 5);
/// let test = FdMatrix::zeros(1, 5);
///
/// // Ten curves are enough for 80 %, not for 90 %.
/// let fit = jackknife_plus_regression_strict(&data, &y, &test, None, None, mean, 0.2).unwrap();
/// assert!(fit.lower[0].is_finite() && fit.lower[0] < 4.5 && fit.upper[0] > 4.5);
/// assert!(jackknife_plus_regression_strict(&data, &y, &test, None, None, mean, 0.1).is_err());
/// let fit = jackknife_plus_regression(&data, &y, &test, None, None, mean, 0.1).unwrap();
/// assert!(fit.lower[0].is_infinite() && fit.upper[0].is_finite());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn jackknife_plus_regression_strict(
    data: &FdMatrix,
    y: &[f64],
    test_data: &FdMatrix,
    scalar_train: Option<&FdMatrix>,
    scalar_test: Option<&FdMatrix>,
    fit_predict: impl Fn(
        &FdMatrix,
        &[f64],
        Option<&FdMatrix>,
        &FdMatrix,
        Option<&FdMatrix>,
    ) -> Option<(Vec<f64>, Vec<f64>)>,
    alpha: f64,
) -> Result<ConformalRegressionResult, FdarError> {
    let n = data.nrows();
    if alpha > 0.0 && alpha < 1.0 && conformal_rank(n, alpha / 2.0).is_err() {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("at least 2 / alpha - 1 curves for alpha = {alpha}"),
            actual: format!("{n} curves"),
        });
    }
    jackknife_plus_regression(
        data,
        y,
        test_data,
        scalar_train,
        scalar_test,
        fit_predict,
        alpha,
    )
}
