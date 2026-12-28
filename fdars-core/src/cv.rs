//! Cross-validation utilities and unified CV framework.
//!
//! This module provides:
//! - Shared fold assignment utilities used across all CV functions
//! - [`cv_fdata`]: Generic k-fold + repeated CV framework (R's `cv.fdata`)

use crate::error::FdarError;
use crate::linalg::{check_finite_input, r_squared_or_zero};
use crate::matrix::FdMatrix;
use crate::utility::{check_length, check_not_zero};
use rand::prelude::*;
use std::any::Any;
use std::collections::{BTreeMap, HashMap};

// ─── Fold Utilities ─────────────────────────────────────────────────────────

/// Assign observations to folds (deterministic given seed).
///
/// Returns a vector of length `n` where element `i` is the fold index (0..n_folds)
/// that observation `i` belongs to.
pub fn create_folds(n: usize, n_folds: usize, seed: u64) -> Vec<usize> {
    let n_folds = n_folds.max(1);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..n).collect();
    indices.shuffle(&mut rng);

    let mut folds = vec![0usize; n];
    for (rank, &idx) in indices.iter().enumerate() {
        folds[idx] = rank % n_folds;
    }
    folds
}

/// Fold of an observation that could not be assigned to one. No fold has this number, so such an
/// observation is never in a test set.
const NO_FOLD: usize = usize::MAX;

/// Assign observations to stratified folds (classification).
///
/// Ensures each fold has approximately the same class distribution.
///
/// If `y` does not have `n` labels, every fold is `usize::MAX`, so that no observation is in a test set.
/// [`try_create_stratified_folds`] returns an error instead.
pub fn create_stratified_folds(n: usize, y: &[usize], n_folds: usize, seed: u64) -> Vec<usize> {
    if y.len() != n {
        return vec![NO_FOLD; n];
    }
    let n_folds = n_folds.max(1);
    let mut rng = StdRng::seed_from_u64(seed);

    let mut folds = vec![0usize; n];

    // Group indices by class
    let mut class_indices: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        class_indices.entry(y[i]).or_default().push(i);
    }

    // Shuffle within each class, then assign folds round-robin
    for indices in class_indices.values_mut() {
        indices.shuffle(&mut rng);
        for (rank, &idx) in indices.iter().enumerate() {
            folds[idx] = rank % n_folds;
        }
    }

    folds
}

/// Fallible counterpart of [`create_stratified_folds`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y` does not have `n` labels or `n_folds` is zero.
pub fn try_create_stratified_folds(
    n: usize,
    y: &[usize],
    n_folds: usize,
    seed: u64,
) -> Result<Vec<usize>, FdarError> {
    check_length(y.len(), n, "y")?;
    check_not_zero(n_folds, "n_folds")?;
    Ok(create_stratified_folds(n, y, n_folds, seed))
}

/// Split indices into train and test sets for a given fold.
///
/// Returns `(train_indices, test_indices)`.
pub fn fold_indices(folds: &[usize], fold: usize) -> (Vec<usize>, Vec<usize>) {
    let train: Vec<usize> = (0..folds.len()).filter(|&i| folds[i] != fold).collect();
    let test: Vec<usize> = (0..folds.len()).filter(|&i| folds[i] == fold).collect();
    (train, test)
}

/// Extract a sub-matrix from an FdMatrix by selecting specific row indices.
pub fn subset_rows(data: &FdMatrix, indices: &[usize]) -> FdMatrix {
    let m = data.ncols();
    let n_sub = indices.len();
    let mut sub = FdMatrix::zeros(n_sub, m);
    for (new_i, &orig_i) in indices.iter().enumerate() {
        for j in 0..m {
            sub[(new_i, j)] = data[(orig_i, j)];
        }
    }
    sub
}

/// Extract elements from a slice by indices.
pub fn subset_vec(v: &[f64], indices: &[usize]) -> Vec<f64> {
    indices.iter().map(|&i| v[i]).collect()
}

// ─── CV Metrics ─────────────────────────────────────────────────────────────

/// Type of cross-validation task.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CvType {
    Regression,
    Classification,
}

/// Cross-validation metrics.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CvMetrics {
    /// Regression metrics.
    Regression { rmse: f64, mae: f64, r_squared: f64 },
    /// Classification metrics. `confusion[t][p]` counts the curves of class `t` with the prediction `p`. It
    /// is empty if the accuracy is NaN or a class is above 4095: the matrix has a row and a column for
    /// every class from 0 to the largest one, so it would need too much memory.
    Classification {
        accuracy: f64,
        confusion: Vec<Vec<usize>>,
    },
}

/// A named metric function: `(name, fn(y_true, y_pred) -> f64)`.
pub type MetricFn = (&'static str, fn(&[f64], &[f64]) -> f64);

// ─── Built-in Regression Metrics ────────────────────────────────────────────

/// Require at least one finite observation and a finite prediction for each.
fn check_predictions(y_true: &[f64], y_pred: &[f64]) -> Result<(), FdarError> {
    check_not_zero(y_true.len(), "y_true")?;
    check_length(y_pred.len(), y_true.len(), "y_pred")?;
    check_finite_input(y_true, "y_true")?;
    check_finite_input(y_pred, "y_pred")
}

/// Root Mean Squared Error.
///
/// NaN if there are no observations, the lengths differ or a value is NaN or infinite.
/// [`try_metric_rmse`] returns an error instead.
pub fn metric_rmse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if check_predictions(y_true, y_pred).is_err() {
        return f64::NAN;
    }
    let n = y_true.len();
    let mse: f64 = (0..n).map(|i| (y_true[i] - y_pred[i]).powi(2)).sum::<f64>() / n as f64;
    mse.sqrt()
}

/// Fallible counterpart of [`metric_rmse`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite.
///
/// # Examples
///
/// ```
/// use fdars_core::cv::{metric_rmse, try_metric_rmse};
///
/// assert_eq!(try_metric_rmse(&[1.0, 2.0], &[1.0, 2.0]).unwrap(), 0.0);
/// assert!(metric_rmse(&[1.0, 2.0], &[1.0]).is_nan());
/// assert!(try_metric_rmse(&[1.0, 2.0], &[1.0]).is_err());
/// ```
pub fn try_metric_rmse(y_true: &[f64], y_pred: &[f64]) -> Result<f64, FdarError> {
    check_predictions(y_true, y_pred)?;
    Ok(metric_rmse(y_true, y_pred))
}

/// Mean Absolute Error.
///
/// NaN if there are no observations, the lengths differ or a value is NaN or infinite.
/// [`try_metric_mae`] returns an error instead.
pub fn metric_mae(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if check_predictions(y_true, y_pred).is_err() {
        return f64::NAN;
    }
    let n = y_true.len();
    (0..n).map(|i| (y_true[i] - y_pred[i]).abs()).sum::<f64>() / n as f64
}

/// Fallible counterpart of [`metric_mae`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite.
pub fn try_metric_mae(y_true: &[f64], y_pred: &[f64]) -> Result<f64, FdarError> {
    check_predictions(y_true, y_pred)?;
    Ok(metric_mae(y_true, y_pred))
}

/// Coefficient of determination (R-squared).
///
/// NaN if there are no observations, the lengths differ or a value is NaN or infinite.
/// [`try_metric_r_squared`] returns an error instead.
pub fn metric_r_squared(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if check_predictions(y_true, y_pred).is_err() {
        return f64::NAN;
    }
    let n = y_true.len();
    let mean = y_true.iter().sum::<f64>() / n as f64;
    let ss_res: f64 = (0..n).map(|i| (y_true[i] - y_pred[i]).powi(2)).sum();
    let ss_tot: f64 = (0..n).map(|i| (y_true[i] - mean).powi(2)).sum();
    let raw: f64 = y_true.iter().map(|y| y * y).sum();
    r_squared_or_zero(ss_res, ss_tot, raw)
}

/// Fallible counterpart of [`metric_r_squared`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite.
pub fn try_metric_r_squared(y_true: &[f64], y_pred: &[f64]) -> Result<f64, FdarError> {
    check_predictions(y_true, y_pred)?;
    Ok(metric_r_squared(y_true, y_pred))
}

/// Default regression metric set: RMSE, MAE, R-squared.
pub fn regression_metrics() -> Vec<MetricFn> {
    vec![
        ("rmse", metric_rmse as fn(&[f64], &[f64]) -> f64),
        ("mae", metric_mae),
        ("r_squared", metric_r_squared),
    ]
}

// ─── Built-in Classification Metrics ────────────────────────────────────────

/// Class label `0, 1, 2, ...` as an integer. `None` for negative, fractional or non-finite values and
/// from 2^53 on, where `f64` no longer has every integer.
fn class_label(value: f64) -> Option<usize> {
    let valid = (0.0..9_007_199_254_740_992.0).contains(&value) && value.fract() == 0.0;
    valid.then_some(value as usize)
}

/// Class labels of all values. The error names the first value that is not a label.
fn class_labels(values: &[f64], parameter: &'static str) -> Result<Vec<usize>, FdarError> {
    values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            class_label(v).ok_or_else(|| FdarError::InvalidParameter {
                parameter,
                message: format!("class labels must be 0, 1, 2, ..., got {v} at index {i}"),
            })
        })
        .collect()
}

/// True and predicted class of every observation. Predictions are rounded to the nearest class.
fn check_classes(y_true: &[f64], y_pred: &[f64]) -> Result<(Vec<usize>, Vec<usize>), FdarError> {
    check_predictions(y_true, y_pred)?;
    let rounded: Vec<f64> = y_pred.iter().map(|v| v.round()).collect();
    Ok((
        class_labels(y_true, "y_true")?,
        class_labels(&rounded, "y_pred")?,
    ))
}

/// Classification accuracy. Predictions are rounded to the nearest class.
///
/// NaN if there are no observations, the lengths differ, a value is NaN or infinite, or a label is
/// not one of 0, 1, 2, ... (labels -1 and 1 have to be recoded).
/// [`try_metric_accuracy`] returns an error instead.
pub fn metric_accuracy(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let Ok((truth, pred)) = check_classes(y_true, y_pred) else {
        return f64::NAN;
    };
    let correct = truth.iter().zip(&pred).filter(|(t, p)| t == p).count();
    correct as f64 / truth.len() as f64
}

/// Fallible counterpart of [`metric_accuracy`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or a label is not one
/// of 0, 1, 2, ...
///
/// # Examples
///
/// ```
/// use fdars_core::cv::{metric_accuracy, try_metric_accuracy};
///
/// assert_eq!(try_metric_accuracy(&[0.0, 1.0], &[0.2, 1.0]).unwrap(), 1.0);
/// // -1 is not a class.
/// assert!(metric_accuracy(&[-1.0, 1.0], &[0.0, 1.0]).is_nan());
/// assert!(try_metric_accuracy(&[-1.0, 1.0], &[0.0, 1.0]).is_err());
/// ```
pub fn try_metric_accuracy(y_true: &[f64], y_pred: &[f64]) -> Result<f64, FdarError> {
    check_classes(y_true, y_pred)?;
    Ok(metric_accuracy(y_true, y_pred))
}

/// Macro (binary) precision: TP / (TP + FP).
///
/// NaN if there are no observations, the lengths differ, a value is NaN or infinite, or a label is
/// not one of 0, 1, 2, ... after rounding the predictions.
/// [`try_metric_precision`] returns an error instead.
pub fn metric_precision(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let Ok((truth, preds)) = check_classes(y_true, y_pred) else {
        return f64::NAN;
    };
    let mut tp = 0usize;
    let mut fp = 0usize;
    for (&true_c, &pred) in truth.iter().zip(&preds) {
        if pred == 1 {
            if true_c == 1 {
                tp += 1;
            } else {
                fp += 1;
            }
        }
    }
    if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        0.0
    }
}

/// Fallible counterpart of [`metric_precision`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or a label is not one
/// of 0, 1, 2, ...
pub fn try_metric_precision(y_true: &[f64], y_pred: &[f64]) -> Result<f64, FdarError> {
    check_classes(y_true, y_pred)?;
    Ok(metric_precision(y_true, y_pred))
}

/// Macro (binary) recall: TP / (TP + FN).
///
/// NaN if there are no observations, the lengths differ, a value is NaN or infinite, or a label is
/// not one of 0, 1, 2, ... after rounding the predictions.
/// [`try_metric_recall`] returns an error instead.
pub fn metric_recall(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let Ok((truth, preds)) = check_classes(y_true, y_pred) else {
        return f64::NAN;
    };
    let mut tp = 0usize;
    let mut fn_ = 0usize;
    for (&true_c, &pred) in truth.iter().zip(&preds) {
        if true_c == 1 {
            if pred == 1 {
                tp += 1;
            } else {
                fn_ += 1;
            }
        }
    }
    if tp + fn_ > 0 {
        tp as f64 / (tp + fn_) as f64
    } else {
        0.0
    }
}

/// Fallible counterpart of [`metric_recall`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or a label is not one
/// of 0, 1, 2, ...
pub fn try_metric_recall(y_true: &[f64], y_pred: &[f64]) -> Result<f64, FdarError> {
    check_classes(y_true, y_pred)?;
    Ok(metric_recall(y_true, y_pred))
}

/// F1 score (harmonic mean of precision and recall).
///
/// NaN if there are no observations, the lengths differ, a value is NaN or infinite, or a label is
/// not one of 0, 1, 2, ... after rounding the predictions.
/// [`try_metric_f1`] returns an error instead.
pub fn metric_f1(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let p = metric_precision(y_true, y_pred);
    let r = metric_recall(y_true, y_pred);
    if p + r > 0.0 {
        2.0 * p * r / (p + r)
    } else if p.is_nan() {
        f64::NAN
    } else {
        0.0
    }
}

/// Fallible counterpart of [`metric_f1`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `y_true` is empty or the lengths differ, and
/// [`FdarError::InvalidParameter`] if a value is not finite or a label is not one
/// of 0, 1, 2, ...
pub fn try_metric_f1(y_true: &[f64], y_pred: &[f64]) -> Result<f64, FdarError> {
    check_classes(y_true, y_pred)?;
    Ok(metric_f1(y_true, y_pred))
}

/// Default classification metric set: accuracy, precision, recall, F1.
pub fn classification_metrics() -> Vec<MetricFn> {
    vec![
        ("accuracy", metric_accuracy as fn(&[f64], &[f64]) -> f64),
        ("precision", metric_precision),
        ("recall", metric_recall),
        ("f1", metric_f1),
    ]
}

/// Evaluate a set of metric functions on (y_true, y_pred).
fn evaluate_metrics(
    y_true: &[f64],
    y_pred: &[f64],
    metric_fns: &[MetricFn],
) -> HashMap<String, f64> {
    metric_fns
        .iter()
        .map(|(name, f)| ((*name).to_string(), f(y_true, y_pred)))
        .collect()
}

/// Result of unified cross-validation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CvFdataResult {
    /// Out-of-fold predictions (length n); for repeated CV, averaged across reps.
    pub oof_predictions: Vec<f64>,
    /// Overall metrics (built-in).
    pub metrics: CvMetrics,
    /// Per-fold metrics (built-in).
    pub fold_metrics: Vec<CvMetrics>,
    /// Fold assignments from the last (or only) repetition.
    pub folds: Vec<usize>,
    /// Type of CV task.
    pub cv_type: CvType,
    /// Number of repetitions.
    pub nrep: usize,
    /// Standard deviation of OOF predictions across repetitions (only when nrep > 1).
    pub oof_sd: Option<Vec<f64>>,
    /// Per-repetition overall metrics (only when nrep > 1).
    pub rep_metrics: Option<Vec<CvMetrics>>,
    /// Custom metrics evaluated on OOF predictions (name -> value).
    pub custom_metrics: HashMap<String, f64>,
    /// Per-fold custom metrics.
    pub fold_custom_metrics: Vec<HashMap<String, f64>>,
}

// ─── Unified CV Framework ────────────────────────────────────────────────────

/// Create CV folds based on strategy (stratified or random).
fn create_cv_folds(
    n: usize,
    y: &[f64],
    n_folds: usize,
    cv_type: CvType,
    stratified: bool,
    seed: u64,
) -> Vec<usize> {
    if stratified {
        match cv_type {
            CvType::Classification => {
                let y_class: Vec<usize> = y
                    .iter()
                    .map(|&v| crate::utility::f64_to_usize_clamped(v))
                    .collect();
                create_stratified_folds(n, &y_class, n_folds, seed)
            }
            CvType::Regression => {
                let mut sorted_y: Vec<(usize, f64)> = y.iter().copied().enumerate().collect();
                sorted_y.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                let n_bins = n_folds.min(n);
                let bin_labels: Vec<usize> = {
                    let mut labels = vec![0usize; n];
                    for (rank, &(orig_i, _)) in sorted_y.iter().enumerate() {
                        labels[orig_i] = (rank * n_bins / n).min(n_bins - 1);
                    }
                    labels
                };
                create_stratified_folds(n, &bin_labels, n_folds, seed)
            }
        }
    } else {
        create_folds(n, n_folds, seed)
    }
}

/// Aggregate out-of-fold predictions across repetitions (mean and SD).
fn aggregate_oof_predictions(all_oof: Vec<Vec<f64>>, n: usize) -> (Vec<f64>, Option<Vec<f64>>) {
    let nrep = all_oof.len();
    if nrep == 1 {
        return (
            all_oof.into_iter().next().expect("non-empty iterator"),
            None,
        );
    }
    let mut mean_oof = vec![0.0; n];
    for oof in &all_oof {
        for i in 0..n {
            mean_oof[i] += oof[i];
        }
    }
    for v in &mut mean_oof {
        *v /= nrep as f64;
    }

    let mut sd_oof = vec![0.0; n];
    for oof in &all_oof {
        for i in 0..n {
            let diff = oof[i] - mean_oof[i];
            sd_oof[i] += diff * diff;
        }
    }
    for v in &mut sd_oof {
        *v = (*v / (nrep as f64 - 1.0).max(1.0)).sqrt();
    }

    (mean_oof, Some(sd_oof))
}

/// Generic k-fold + repeated cross-validation framework (R's `cv.fdata`).
///
/// Uses built-in metrics (RMSE/MAE/R² for regression, accuracy/confusion for
/// classification). For custom metrics, use [`cv_fdata_with_metrics`].
///
/// A curve without a prediction gets NaN: every curve if there are fewer than two, or `y` has the
/// wrong length or a value that is not finite; those of a fold if `predict_fn` does not return one
/// prediction per curve or no curves are left for training. The metrics that depend on them are
/// NaN, and the confusion matrix is empty. So they are for a classification if a label in `y` or a
/// rounded prediction is not one of 0, 1, 2, ...; the fallible version does not reject such a
/// prediction. [`try_cv_fdata`] returns an error instead. NaN in
/// `data` is passed on to `fit_fn` and `predict_fn`.
pub fn cv_fdata<F, P>(
    data: &FdMatrix,
    y: &[f64],
    fit_fn: F,
    predict_fn: P,
    n_folds: usize,
    nrep: usize,
    cv_type: CvType,
    stratified: bool,
    seed: u64,
) -> CvFdataResult
where
    F: Fn(&FdMatrix, &[f64]) -> Box<dyn Any>,
    P: Fn(&dyn Any, &FdMatrix) -> Vec<f64>,
{
    cv_fdata_with_metrics(
        data,
        y,
        fit_fn,
        predict_fn,
        n_folds,
        nrep,
        cv_type,
        stratified,
        seed,
        &[],
    )
}

/// Fallible counterpart of [`cv_fdata`]: same result on valid input.
///
/// # Errors
///
/// As for [`try_cv_fdata_with_metrics`].
pub fn try_cv_fdata<F, P>(
    data: &FdMatrix,
    y: &[f64],
    fit_fn: F,
    predict_fn: P,
    n_folds: usize,
    nrep: usize,
    cv_type: CvType,
    stratified: bool,
    seed: u64,
) -> Result<CvFdataResult, FdarError>
where
    F: Fn(&FdMatrix, &[f64]) -> Box<dyn Any>,
    P: Fn(&dyn Any, &FdMatrix) -> Vec<f64>,
{
    try_cv_fdata_with_metrics(
        data,
        y,
        fit_fn,
        predict_fn,
        n_folds,
        nrep,
        cv_type,
        stratified,
        seed,
        &[],
    )
}

/// Metrics of one fold, and the reason if some of its curves have no prediction.
struct FoldOutcome {
    metrics: Option<(CvMetrics, HashMap<String, f64>)>,
    error: Option<FdarError>,
}

/// Run one fold: fit + predict + fill oof_preds + return fold metrics.
fn run_one_fold<F, P>(
    data: &FdMatrix,
    y: &[f64],
    fit_fn: &F,
    predict_fn: &P,
    folds: &[usize],
    fold: usize,
    cv_type: CvType,
    metric_fns: &[MetricFn],
    oof_preds: &mut [f64],
) -> Option<FoldOutcome>
where
    F: Fn(&FdMatrix, &[f64]) -> Box<dyn Any>,
    P: Fn(&dyn Any, &FdMatrix) -> Vec<f64>,
{
    let (train_idx, test_idx) = fold_indices(folds, fold);
    if test_idx.is_empty() {
        return None;
    }
    if train_idx.is_empty() {
        return Some(FoldOutcome {
            metrics: None,
            error: Some(FdarError::ComputationFailed {
                operation: "cross-validation",
                detail: format!("fold {fold} leaves no curves for training"),
            }),
        });
    }
    let train_data = subset_rows(data, &train_idx);
    let train_y = subset_vec(y, &train_idx);
    let test_data = subset_rows(data, &test_idx);
    let test_y = subset_vec(y, &test_idx);

    let model = fit_fn(&train_data, &train_y);
    let preds = predict_fn(&*model, &test_data);

    if let Err(e) = check_length(preds.len(), test_idx.len(), "predict_fn") {
        let nan = vec![f64::NAN; test_idx.len()];
        let fold_metric = compute_metrics(&test_y, &nan, cv_type);
        return Some(FoldOutcome {
            metrics: Some((fold_metric, nan_metrics(metric_fns))),
            error: Some(e),
        });
    }
    for (&orig_i, &pred) in test_idx.iter().zip(&preds) {
        oof_preds[orig_i] = pred;
    }

    let fold_metric = compute_metrics(&test_y, &preds, cv_type);
    let fold_custom = evaluate_metrics(&test_y, &preds, metric_fns);
    Some(FoldOutcome {
        metrics: Some((fold_metric, fold_custom)),
        error: None,
    })
}

/// NaN for every metric.
fn nan_metrics(metric_fns: &[MetricFn]) -> HashMap<String, f64> {
    metric_fns
        .iter()
        .map(|(name, _)| ((*name).to_string(), f64::NAN))
        .collect()
}

/// Generic k-fold + repeated CV with user-defined metrics.
///
/// Same as [`cv_fdata`] but accepts a slice of [`MetricFn`] that are evaluated
/// on each fold's (y_true, y_pred) and on the overall OOF predictions.
///
/// A curve without a prediction gets NaN: every curve if there are fewer than two, or `y` has the
/// wrong length or a value that is not finite; those of a fold if `predict_fn` does not return one
/// prediction per curve or no curves are left for training. The metrics that depend on them are
/// NaN, and the confusion matrix is empty. So they are for a classification if a label in `y` or a
/// rounded prediction is not one of 0, 1, 2, ...; the fallible version does not reject such a
/// prediction. [`try_cv_fdata_with_metrics`] returns an error instead. NaN in
/// `data` is passed on to `fit_fn` and `predict_fn`.
///
/// # Examples
///
/// ```
/// use fdars_core::cv::*;
/// use fdars_core::matrix::FdMatrix;
/// use std::any::Any;
///
/// let data = FdMatrix::zeros(20, 5);
/// let y: Vec<f64> = (0..20).map(|i| i as f64).collect();
///
/// // Custom metric: median absolute error
/// fn median_ae(y_true: &[f64], y_pred: &[f64]) -> f64 {
///     let mut errs: Vec<f64> = y_true.iter().zip(y_pred)
///         .map(|(&a, &b)| (a - b).abs()).collect();
///     errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
///     errs[errs.len() / 2]
/// }
///
/// let mut metrics = regression_metrics();
/// metrics.push(("median_ae", median_ae));
///
/// let result = cv_fdata_with_metrics(
///     &data, &y,
///     |_d, y| Box::new(y.iter().sum::<f64>() / y.len() as f64),
///     |m, td| { let v = *m.downcast_ref::<f64>().unwrap(); vec![v; td.nrows()] },
///     5, 1, CvType::Regression, false, 42,
///     &metrics,
/// );
/// assert!(result.custom_metrics.contains_key("rmse"));
/// assert!(result.custom_metrics.contains_key("median_ae"));
/// ```
pub fn cv_fdata_with_metrics<F, P>(
    data: &FdMatrix,
    y: &[f64],
    fit_fn: F,
    predict_fn: P,
    n_folds: usize,
    nrep: usize,
    cv_type: CvType,
    stratified: bool,
    seed: u64,
    metric_fns: &[MetricFn],
) -> CvFdataResult
where
    F: Fn(&FdMatrix, &[f64]) -> Box<dyn Any>,
    P: Fn(&dyn Any, &FdMatrix) -> Vec<f64>,
{
    if check_cv_input(data, y).is_err() {
        return unusable_cv(data.nrows(), nrep.max(1), cv_type, metric_fns);
    }
    compute_cv(
        data, y, fit_fn, predict_fn, n_folds, nrep, cv_type, stratified, seed, metric_fns,
    )
    .0
}

/// Fallible counterpart of [`cv_fdata_with_metrics`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than two curves, `y` does not have one value
/// per curve or `predict_fn` does not return one prediction per curve,
/// [`FdarError::InvalidParameter`] if `y` is not finite or, for a classification, not one of 0, 1,
/// 2, ..., and [`FdarError::ComputationFailed`] if a fold leaves no curves for training.
pub fn try_cv_fdata_with_metrics<F, P>(
    data: &FdMatrix,
    y: &[f64],
    fit_fn: F,
    predict_fn: P,
    n_folds: usize,
    nrep: usize,
    cv_type: CvType,
    stratified: bool,
    seed: u64,
    metric_fns: &[MetricFn],
) -> Result<CvFdataResult, FdarError>
where
    F: Fn(&FdMatrix, &[f64]) -> Box<dyn Any>,
    P: Fn(&dyn Any, &FdMatrix) -> Vec<f64>,
{
    check_cv_input(data, y)?;
    if cv_type == CvType::Classification {
        class_labels(y, "y")?;
    }
    let (result, error) = compute_cv(
        data, y, fit_fn, predict_fn, n_folds, nrep, cv_type, stratified, seed, metric_fns,
    );
    error.map_or(Ok(result), Err)
}

/// Require at least two curves and a finite response for each. The curves are not checked, because
/// the model may accept missing values.
fn check_cv_input(data: &FdMatrix, y: &[f64]) -> Result<(), FdarError> {
    if data.nrows() < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 2 curves".to_string(),
            actual: data.nrows().to_string(),
        });
    }
    check_length(y.len(), data.nrows(), "y")?;
    check_finite_input(y, "y")
}

/// Result for input that cannot be cross-validated: NaN predictions and metrics, no folds.
fn unusable_cv(n: usize, nrep: usize, cv_type: CvType, metric_fns: &[MetricFn]) -> CvFdataResult {
    let metrics = compute_metrics(&[], &[], cv_type);
    let repeated = nrep > 1;
    CvFdataResult {
        oof_predictions: vec![f64::NAN; n],
        fold_metrics: Vec::new(),
        folds: vec![NO_FOLD; n],
        cv_type,
        nrep,
        oof_sd: repeated.then(|| vec![f64::NAN; n]),
        rep_metrics: repeated.then(|| vec![metrics.clone(); nrep]),
        metrics,
        custom_metrics: nan_metrics(metric_fns),
        fold_custom_metrics: Vec::new(),
    }
}

/// Cross-validation, and the reason if some curves have no prediction.
fn compute_cv<F, P>(
    data: &FdMatrix,
    y: &[f64],
    fit_fn: F,
    predict_fn: P,
    n_folds: usize,
    nrep: usize,
    cv_type: CvType,
    stratified: bool,
    seed: u64,
    metric_fns: &[MetricFn],
) -> (CvFdataResult, Option<FdarError>)
where
    F: Fn(&FdMatrix, &[f64]) -> Box<dyn Any>,
    P: Fn(&dyn Any, &FdMatrix) -> Vec<f64>,
{
    let n = data.nrows();
    let nrep = nrep.max(1);
    let n_folds = n_folds.max(2).min(n);

    let mut all_oof: Vec<Vec<f64>> = Vec::with_capacity(nrep);
    let mut all_rep_metrics: Vec<CvMetrics> = Vec::with_capacity(nrep);
    let mut last_folds = vec![0usize; n];
    let mut last_fold_metrics = Vec::new();
    let mut last_fold_custom = Vec::new();
    let mut error = None;

    for r in 0..nrep {
        let rep_seed = seed.wrapping_add(r as u64);
        let folds = create_cv_folds(n, y, n_folds, cv_type, stratified, rep_seed);

        let mut oof_preds = vec![f64::NAN; n];
        let mut fold_metrics = Vec::with_capacity(n_folds);
        let mut fold_custom = Vec::with_capacity(n_folds);

        for fold in 0..n_folds {
            let outcome = run_one_fold(
                data,
                y,
                &fit_fn,
                &predict_fn,
                &folds,
                fold,
                cv_type,
                metric_fns,
                &mut oof_preds,
            );
            let Some(outcome) = outcome else { continue };
            if let Some((fm, fc)) = outcome.metrics {
                fold_metrics.push(fm);
                if !metric_fns.is_empty() {
                    fold_custom.push(fc);
                }
            }
            error = error.or(outcome.error);
        }

        let rep_metric = compute_metrics(y, &oof_preds, cv_type);
        all_oof.push(oof_preds);
        all_rep_metrics.push(rep_metric);
        last_folds = folds;
        last_fold_metrics = fold_metrics;
        last_fold_custom = fold_custom;
    }

    let (final_oof, oof_sd) = aggregate_oof_predictions(all_oof, n);
    let overall_metrics = compute_metrics(y, &final_oof, cv_type);
    let custom_metrics = if error.is_some() {
        nan_metrics(metric_fns)
    } else {
        evaluate_metrics(y, &final_oof, metric_fns)
    };

    let result = CvFdataResult {
        oof_predictions: final_oof,
        metrics: overall_metrics,
        fold_metrics: last_fold_metrics,
        folds: last_folds,
        cv_type,
        nrep,
        oof_sd,
        rep_metrics: if nrep > 1 {
            Some(all_rep_metrics)
        } else {
            None
        },
        custom_metrics,
        fold_custom_metrics: last_fold_custom,
    };
    (result, error)
}

/// Classes in a confusion matrix, at most: 128 MB of counts.
const MAX_CONFUSION_CLASSES: usize = 4096;

/// Compute metrics from true and predicted values.
fn compute_metrics(y_true: &[f64], y_pred: &[f64], cv_type: CvType) -> CvMetrics {
    let n = y_true.len();
    let valid = match cv_type {
        CvType::Regression => check_predictions(y_true, y_pred).map(|()| None),
        CvType::Classification => check_classes(y_true, y_pred).map(Some),
    };
    let Ok(classes) = valid else {
        return match cv_type {
            CvType::Regression => CvMetrics::Regression {
                rmse: f64::NAN,
                mae: f64::NAN,
                r_squared: f64::NAN,
            },
            CvType::Classification => CvMetrics::Classification {
                accuracy: f64::NAN,
                confusion: Vec::new(),
            },
        };
    };

    match classes {
        None => {
            let mean_y = y_true.iter().sum::<f64>() / n as f64;
            let mut ss_res = 0.0;
            let mut ss_tot = 0.0;
            let mut mae_sum = 0.0;
            for i in 0..n {
                let resid = y_true[i] - y_pred[i];
                ss_res += resid * resid;
                ss_tot += (y_true[i] - mean_y).powi(2);
                mae_sum += resid.abs();
            }
            let rmse = (ss_res / n as f64).sqrt();
            let mae = mae_sum / n as f64;
            let raw = y_true.iter().map(|y| y * y).sum();
            let r_squared = r_squared_or_zero(ss_res, ss_tot, raw);
            CvMetrics::Regression {
                rmse,
                mae,
                r_squared,
            }
        }
        Some((truth, preds)) => {
            let n_classes = truth.iter().chain(&preds).max().map_or(0, |&c| c + 1);
            let correct = truth.iter().zip(&preds).filter(|(t, p)| t == p).count();
            let mut confusion = Vec::new();
            if n_classes <= MAX_CONFUSION_CLASSES {
                confusion = vec![vec![0usize; n_classes]; n_classes];
                for (&true_c, &pred_c) in truth.iter().zip(&preds) {
                    confusion[true_c][pred_c] += 1;
                }
            }
            let accuracy = correct as f64 / n as f64;
            CvMetrics::Classification {
                accuracy,
                confusion,
            }
        }
    }
}

// ─── Generic CV Selection Result ────────────────────────────────────────────

/// Generic cross-validation result for hyperparameter selection.
///
/// Provides a type-safe way to represent the outcome of any CV-based parameter
/// search. Existing specialised types ([`super::scalar_on_function::FregreCvResult`],
/// etc.) remain unchanged; new code can use `CvSelectionResult<f64>` for lambda
/// or bandwidth CV, `CvSelectionResult<usize>` for component-count CV, and so on.
///
/// # Examples
///
/// ```
/// use fdars_core::cv::CvSelectionResult;
///
/// let candidates: Vec<f64> = vec![0.01, 0.1, 1.0, 10.0];
/// let cv_errors = vec![2.5, 1.2, 0.8, 1.5];
/// let result = CvSelectionResult::from_search(candidates, cv_errors).unwrap();
/// assert!((result.optimal - 1.0_f64).abs() < 1e-15);
/// assert!((result.min_error - 0.8).abs() < 1e-15);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CvSelectionResult<T: Clone> {
    /// Candidate parameter values tested.
    pub candidates: Vec<T>,
    /// CV error (e.g., MSE) for each candidate.
    pub cv_errors: Vec<f64>,
    /// Optimal parameter value (minimising CV error).
    pub optimal: T,
    /// Minimum CV error.
    pub min_error: f64,
}

impl<T: Clone + PartialOrd> CvSelectionResult<T> {
    /// Create from candidates and errors, selecting the minimum.
    ///
    /// Returns `None` if `candidates` is empty or lengths differ.
    #[must_use]
    pub fn from_search(candidates: Vec<T>, cv_errors: Vec<f64>) -> Option<Self> {
        if candidates.is_empty() || candidates.len() != cv_errors.len() {
            return None;
        }
        let (idx, &min_error) = cv_errors
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))?;
        Some(Self {
            optimal: candidates[idx].clone(),
            candidates,
            cv_errors,
            min_error,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FdarError;

    #[test]
    fn test_create_folds_basic() {
        let folds = create_folds(10, 5, 42);
        assert_eq!(folds.len(), 10);
        // Each fold should have 2 members
        for f in 0..5 {
            let count = folds.iter().filter(|&&x| x == f).count();
            assert_eq!(count, 2);
        }
    }

    #[test]
    fn test_create_folds_deterministic() {
        let f1 = create_folds(20, 5, 123);
        let f2 = create_folds(20, 5, 123);
        assert_eq!(f1, f2);
    }

    #[test]
    fn test_stratified_folds() {
        let y = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
        let folds = create_stratified_folds(10, &y, 5, 42);
        assert_eq!(folds.len(), 10);
        // Each fold should have 1 from each class
        for f in 0..5 {
            let class0_count = (0..10).filter(|&i| folds[i] == f && y[i] == 0).count();
            let class1_count = (0..10).filter(|&i| folds[i] == f && y[i] == 1).count();
            assert_eq!(class0_count, 1);
            assert_eq!(class1_count, 1);
        }
    }

    #[test]
    fn test_fold_indices() {
        let folds = vec![0, 1, 2, 0, 1, 2];
        let (train, test) = fold_indices(&folds, 1);
        assert_eq!(test, vec![1, 4]);
        assert_eq!(train, vec![0, 2, 3, 5]);
    }

    #[test]
    fn test_subset_rows() {
        let mut data = FdMatrix::zeros(4, 3);
        for i in 0..4 {
            for j in 0..3 {
                data[(i, j)] = (i * 10 + j) as f64;
            }
        }
        let sub = subset_rows(&data, &[1, 3]);
        assert_eq!(sub.nrows(), 2);
        assert_eq!(sub.ncols(), 3);
        assert!((sub[(0, 0)] - 10.0).abs() < 1e-10);
        assert!((sub[(1, 0)] - 30.0).abs() < 1e-10);
    }

    #[test]
    fn test_cv_fdata_regression() -> Result<(), FdarError> {
        // Simple test: predict mean
        let n = 20;
        let m = 5;
        let mut data = FdMatrix::zeros(n, m);
        let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
        for i in 0..n {
            for j in 0..m {
                data[(i, j)] = y[i] + j as f64 * 0.1;
            }
        }

        let result = cv_fdata(
            &data,
            &y,
            |_train_data, train_y| {
                let mean = train_y.iter().sum::<f64>() / train_y.len() as f64;
                Box::new(mean)
            },
            |model, test_data| {
                let mean = model.downcast_ref::<f64>().unwrap();
                vec![*mean; test_data.nrows()]
            },
            5,
            1,
            CvType::Regression,
            false,
            42,
        );

        assert_eq!(result.oof_predictions.len(), n);
        assert_eq!(result.nrep, 1);
        assert!(result.oof_sd.is_none());
        match &result.metrics {
            CvMetrics::Regression { rmse, .. } => assert!(*rmse > 0.0),
            _ => {
                return Err(FdarError::ComputationFailed {
                    operation: "cv_fdata_regression",
                    detail: "expected regression metrics".into(),
                });
            }
        }
        Ok(())
    }

    #[test]
    fn test_cv_fdata_repeated() {
        let n = 20;
        let m = 3;
        let data = FdMatrix::zeros(n, m);
        let y: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();

        let result = cv_fdata(
            &data,
            &y,
            |_d, _y| Box::new(0.5_f64),
            |_model, test_data| vec![0.5; test_data.nrows()],
            5,
            3,
            CvType::Regression,
            false,
            42,
        );

        assert_eq!(result.nrep, 3);
        assert!(result.oof_sd.is_some());
        assert!(result.rep_metrics.is_some());
        assert_eq!(result.rep_metrics.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn test_custom_metrics() {
        let n = 20;
        let m = 3;
        let data = FdMatrix::zeros(n, m);
        let y: Vec<f64> = (0..n).map(|i| i as f64).collect();

        let metrics = regression_metrics();
        let result = cv_fdata_with_metrics(
            &data,
            &y,
            |_d, train_y| {
                let mean = train_y.iter().sum::<f64>() / train_y.len() as f64;
                Box::new(mean)
            },
            |model, test_data| {
                let mean = model.downcast_ref::<f64>().unwrap();
                vec![*mean; test_data.nrows()]
            },
            5,
            1,
            CvType::Regression,
            false,
            42,
            &metrics,
        );

        assert!(result.custom_metrics.contains_key("rmse"));
        assert!(result.custom_metrics.contains_key("mae"));
        assert!(result.custom_metrics.contains_key("r_squared"));
        assert!(*result.custom_metrics.get("rmse").unwrap() > 0.0);
        assert_eq!(result.fold_custom_metrics.len(), 5);
    }

    #[test]
    fn test_classification_metrics_standalone() {
        let y_true = vec![0.0, 0.0, 1.0, 1.0, 1.0];
        let y_pred = vec![0.0, 1.0, 1.0, 1.0, 0.0];
        assert!((metric_accuracy(&y_true, &y_pred) - 0.6).abs() < 1e-10);
        assert!((metric_precision(&y_true, &y_pred) - 2.0 / 3.0).abs() < 1e-10); // TP=2, FP=1
        assert!((metric_recall(&y_true, &y_pred) - 2.0 / 3.0).abs() < 1e-10); // TP=2, FN=1
        let f1 = metric_f1(&y_true, &y_pred);
        assert!((f1 - 2.0 / 3.0).abs() < 1e-10); // P=R => F1=P=R
    }

    #[test]
    fn test_compute_metrics_classification() -> Result<(), FdarError> {
        let y_true = vec![0.0, 0.0, 1.0, 1.0];
        let y_pred = vec![0.0, 1.0, 1.0, 1.0]; // 1 misclassification
        let m = compute_metrics(&y_true, &y_pred, CvType::Classification);
        match m {
            CvMetrics::Classification {
                accuracy,
                confusion,
            } => {
                assert!((accuracy - 0.75).abs() < 1e-10);
                assert_eq!(confusion[0][0], 1); // true 0, pred 0
                assert_eq!(confusion[0][1], 1); // true 0, pred 1
                assert_eq!(confusion[1][1], 2); // true 1, pred 1
            }
            _ => {
                return Err(FdarError::ComputationFailed {
                    operation: "compute_metrics_classification",
                    detail: "expected classification metrics".into(),
                });
            }
        }
        Ok(())
    }

    // ── CvSelectionResult ───────────────────────────────────────────────

    #[test]
    fn cv_selection_basic() {
        let candidates: Vec<f64> = vec![0.01, 0.1, 1.0, 10.0];
        let cv_errors = vec![2.5, 1.2, 0.8, 1.5];
        let result = CvSelectionResult::from_search(candidates, cv_errors).unwrap();
        assert!((result.optimal - 1.0_f64).abs() < 1e-15);
        assert!((result.min_error - 0.8).abs() < 1e-15);
        assert_eq!(result.candidates.len(), 4);
        assert_eq!(result.cv_errors.len(), 4);
    }

    #[test]
    fn cv_selection_usize() {
        let candidates = vec![1usize, 2, 3, 4, 5];
        let cv_errors = vec![3.0, 2.0, 1.0, 1.5, 2.5];
        let result = CvSelectionResult::from_search(candidates, cv_errors).unwrap();
        assert_eq!(result.optimal, 3);
        assert!((result.min_error - 1.0).abs() < 1e-15);
    }

    #[test]
    fn cv_selection_empty() {
        let result = CvSelectionResult::<f64>::from_search(vec![], vec![]);
        assert!(result.is_none());
    }

    #[test]
    fn cv_selection_length_mismatch() {
        let result = CvSelectionResult::<f64>::from_search(vec![1.0, 2.0], vec![1.0]);
        assert!(result.is_none());
    }

    #[test]
    fn cv_selection_nan_handling() {
        // NaN errors should be ordered after finite values
        let candidates: Vec<f64> = vec![1.0, 2.0, 3.0];
        let cv_errors = vec![f64::NAN, 0.5, f64::NAN];
        let result = CvSelectionResult::from_search(candidates, cv_errors).unwrap();
        assert!((result.optimal - 2.0_f64).abs() < 1e-15);
        assert!((result.min_error - 0.5).abs() < 1e-15);
    }
}
