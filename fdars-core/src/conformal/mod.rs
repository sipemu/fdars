//! Conformal prediction intervals and prediction sets.
//!
//! Provides distribution-free uncertainty quantification for all regression and
//! classification frameworks in fdars:
//!
//! **Regression** (prediction intervals):
//! - [`conformal_fregre_lm`] — Linear functional regression
//! - [`conformal_fregre_np`] — Nonparametric kernel regression
//! - [`conformal_elastic_regression`] — Elastic alignment regression
//! - [`conformal_elastic_pcr`] — Elastic principal component regression
//! - [`conformal_generic_regression`] — Any [`FpcPredictor`](crate::explain_generic::FpcPredictor) model
//! - [`cv_conformal_regression`] — Cross-conformal (CV+) with closure
//! - [`jackknife_plus_regression`] — Jackknife+ with closure
//!
//! **Partially observed curves** (joint registration + amplitude / phase sets):
//! - [`partial_conformal_fit`] / [`partial_conformal_predict`] — Wang, Kurtek & Zhang (2026)
//!   (pointwise or simultaneous bands, held-out bandwidth tuning via
//!   [`partial_conformal_select_bandwidth`], fragmented / sparse observation via
//!   [`partial_conformal_predict_observed`], opt-in fragmented / sparse reference curves via
//!   [`PartialReferenceMissing::ObservedSupport`])
//!
//! **Classification** (prediction sets):
//! - [`conformal_classif`] — LDA / QDA / kNN / naive Bayes classifiers
//! - [`conformal_logistic`] — Functional logistic regression
//! - [`conformal_elastic_logistic`] — Elastic logistic regression
//! - [`conformal_generic_classification`] — Any [`FpcPredictor`](crate::explain_generic::FpcPredictor) model
//! - [`cv_conformal_classification`] — Cross-conformal (CV+) with closure
//!
//! # Small calibration sets
//!
//! A bound for the coverage `1 - alpha` is the `k`-th smallest of the `n_cal` calibration scores, with
//! `k = ⌈(n_cal + 1) (1 - alpha)⌉`. If `k > n_cal`, that is with fewer than `1 / alpha - 1` calibration curves
//! (9 for 90 %, 19 for 95 %), no finite bound has this coverage. [`conformal_rank`] gives `k` or an error. What the
//! functions do then:
//!
//! - All functions of this module with a calibration set or folds: `residual_quantile` or `score_quantile` is
//!   infinite, the intervals are infinite, and the prediction sets hold all classes. This is honest, but says
//!   nothing. The field `coverage` is 1 there.
//! - [`jackknife_plus_regression`]: with fewer than `2 / alpha - 1` curves the lower bound is `-∞`, but the upper
//!   one is the largest value, for which the guarantee does not hold. [`jackknife_plus_regression_strict`] returns
//!   an error.
//! - [`conformal_prediction_band`](crate::tolerance::conformal_prediction_band) and
//!   [`conformal_prediction_residuals`](crate::explain::conformal_prediction_residuals) use the largest score; the
//!   guarantee does not hold.
//!   [`conformal_prediction_band_strict`](crate::tolerance::conformal_prediction_band_strict) and
//!   [`conformal_prediction_residuals_strict`](crate::explain::conformal_prediction_residuals_strict) return an error.
//! - The functions for partially observed curves return an error.
//!
//! The default [`ConformalConfig`] (`cal_fraction` 0.25, `alpha` 0.1) needs 34 curves.

use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::{check_covariate_pair, NO_LABEL};

pub mod classification;
pub mod cv;
pub mod elastic;
pub mod generic;
pub mod partial;
pub mod regression;

#[cfg(test)]
mod definition_tests;
#[cfg(test)]
mod tests;

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

/// Split-conformal method variant.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum ConformalMethod {
    /// Random split into proper-training and calibration.
    Split,
    /// K-fold cross-conformal (CV+).
    CrossConformal { n_folds: usize },
    /// Leave-one-out jackknife+.
    JackknifePlus,
}

/// Non-conformity score type for classification.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum ClassificationScore {
    /// Least Ambiguous set-valued Classifier: `s = 1 - P(true class)`.
    Lac,
    /// Adaptive Prediction Sets: cumulative sorted probabilities.
    Aps,
}

/// Conformal prediction intervals for regression.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ConformalRegressionResult {
    /// Point predictions on test data.
    pub predictions: Vec<f64>,
    /// Lower bounds of prediction intervals.
    pub lower: Vec<f64>,
    /// Upper bounds of prediction intervals.
    pub upper: Vec<f64>,
    /// Quantile of calibration residuals. Infinite if there are too few of them for the coverage,
    /// see [`conformal_rank`].
    pub residual_quantile: f64,
    /// Empirical coverage on calibration set.
    pub coverage: f64,
    /// Absolute residuals on calibration set.
    pub calibration_scores: Vec<f64>,
    /// Method used.
    pub method: ConformalMethod,
}

/// Conformal prediction sets for classification.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ConformalClassificationResult {
    /// Argmax predictions for each test observation (`usize::MAX` if a probability is NaN).
    pub predicted_classes: Vec<usize>,
    /// Set of plausible classes per test observation.
    pub prediction_sets: Vec<Vec<usize>>,
    /// Size of each prediction set.
    pub set_sizes: Vec<usize>,
    /// Mean prediction set size.
    pub average_set_size: f64,
    /// Empirical coverage on calibration set.
    pub coverage: f64,
    /// Non-conformity scores on calibration set.
    pub calibration_scores: Vec<f64>,
    /// Quantile of calibration scores. Infinite if there are too few of them for the coverage,
    /// see [`conformal_rank`].
    pub score_quantile: f64,
    /// Method used.
    pub method: ConformalMethod,
    /// Score type used.
    pub score_type: ClassificationScore,
}

/// Configuration for split-conformal prediction.
///
/// Collects the common tuning parameters shared by all conformal prediction
/// functions, with sensible defaults obtained via [`ConformalConfig::default()`].
///
/// # Example
/// ```no_run
/// use fdars_core::conformal::ConformalConfig;
///
/// let mut config = ConformalConfig::default();
/// config.alpha = 0.05; // 95% coverage
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ConformalConfig {
    /// Fraction of data reserved for calibration (default: 0.25).
    pub cal_fraction: f64,
    /// Miscoverage level, e.g. 0.1 for 90% intervals (default: 0.1).
    pub alpha: f64,
    /// Random seed for the calibration/training split (default: 42).
    pub seed: u64,
}

impl Default for ConformalConfig {
    fn default() -> Self {
        Self {
            cal_fraction: 0.25,
            alpha: 0.1,
            seed: 42,
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Core helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Split indices into proper-training and calibration sets.
pub(super) fn conformal_split(n: usize, cal_fraction: f64, seed: u64) -> (Vec<usize>, Vec<usize>) {
    use rand::prelude::*;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut all_idx: Vec<usize> = (0..n).collect();
    all_idx.shuffle(&mut rng);
    let n_cal = ((n as f64 * cal_fraction).round() as usize)
        .max(2)
        .min(n - 2);
    let n_proper = n - n_cal;
    let proper_idx = all_idx[..n_proper].to_vec();
    let cal_idx = all_idx[n_proper..].to_vec();
    (proper_idx, cal_idx)
}

/// `⌈x⌉` as a rank, without the last digits of `x`, so that rounding does not lift an integer to the next one.
pub(crate) fn ceil_rank(x: f64) -> usize {
    (x * (1.0 - 4.0 * f64::EPSILON)).ceil() as usize
}

/// Rank of the calibration score that bounds a conformal prediction: `k = ⌈(n_cal + 1) (1 - alpha)⌉`.
///
/// The `k`-th smallest of `n_cal` calibration scores covers a new score with a probability of at least `1 - alpha`
/// if all are exchangeable. Use it to see if a calibration set is large enough, before a fit or with
/// `calibration_scores.len()` of a result.
///
/// # Errors
///
/// [`FdarError::InvalidParameter`] if `alpha` is not in (0, 1), and [`FdarError::InvalidDimension`] if
/// `k > n_cal`: then no finite bound has this coverage. The message says how many curves are needed.
///
/// # Examples
///
/// ```
/// use fdars_core::conformal::conformal_rank;
///
/// // For 90 %, the largest of 9 scores or the 18th of 19.
/// assert_eq!(conformal_rank(9, 0.1).unwrap(), 9);
/// assert_eq!(conformal_rank(19, 0.1).unwrap(), 18);
/// // The largest of 8 scores covers a new one with probability 8/9 only.
/// assert!(conformal_rank(8, 0.1).is_err());
/// ```
pub fn conformal_rank(n_cal: usize, alpha: f64) -> Result<usize, FdarError> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(FdarError::InvalidParameter {
            parameter: "alpha",
            message: format!("must be in (0, 1), got {alpha}"),
        });
    }
    let k = ceil_rank((n_cal as f64 + 1.0) * (1.0 - alpha)).max(1);
    if k <= n_cal {
        return Ok(k);
    }
    Err(FdarError::InvalidDimension {
        parameter: "data",
        expected: format!(
            "at least {} calibration curves for a coverage of {}",
            ceil_rank(1.0 / alpha - 1.0).max(1),
            1.0 - alpha
        ),
        actual: format!("{n_cal} calibration curves"),
    })
}

/// Reject NaN calibration scores. `rows` are the rows of the data they belong to.
pub(crate) fn check_calibration_scores(scores: &[f64], rows: &[usize]) -> Result<(), FdarError> {
    match scores.iter().zip(rows).find(|(s, _)| s.is_nan()) {
        None => Ok(()),
        Some((_, row)) => Err(FdarError::InvalidParameter {
            parameter: "data",
            message: format!("the residual of calibration curve {row} is NaN"),
        }),
    }
}

/// The `k`-th smallest score with `k = ⌈(n + 1) coverage⌉`, or the largest if `k > n`. Sorts the scores, NaN last.
///
/// `coverage` must be positive and `scores` not empty.
pub(crate) fn finite_conformal_quantile(scores: &mut [f64], coverage: f64) -> f64 {
    crate::helpers::sort_nan_safe(scores);
    let n = scores.len();
    scores[ceil_rank((n + 1) as f64 * coverage).min(n) - 1]
}

/// Compute conformal quantile: the k-th smallest score where k = ceil((n+1)*(1-alpha)).
///
/// Uses exact order statistic (no interpolation) to preserve the finite-sample
/// coverage guarantee. Returns `f64::INFINITY` when k > n (conservative: infinite
/// interval gives 100% coverage). A NaN score counts as the largest, which is conservative too.
pub(super) fn conformal_quantile(scores: &mut [f64], alpha: f64) -> f64 {
    let n = scores.len();
    if n == 0 {
        return 0.0;
    }
    crate::helpers::sort_nan_safe(scores);
    let k = ceil_rank((n + 1) as f64 * (1.0 - alpha));
    if k > n {
        return f64::INFINITY;
    }
    scores[k.saturating_sub(1)]
}

/// Empirical coverage: fraction of scores <= quantile.
pub(super) fn empirical_coverage(scores: &[f64], quantile: f64) -> f64 {
    let n = scores.len();
    if n == 0 {
        return 0.0;
    }
    scores.iter().filter(|&&s| s <= quantile).count() as f64 / n as f64
}

// Re-export canonical quantile from helpers (removes dead code duplicate).
#[allow(unused_imports)]
pub(super) use crate::helpers::quantile_sorted;

/// Build regression result from calibration residuals and test predictions.
pub(super) fn build_regression_result(
    mut cal_residuals: Vec<f64>,
    test_predictions: Vec<f64>,
    alpha: f64,
    method: ConformalMethod,
) -> ConformalRegressionResult {
    let residual_quantile = conformal_quantile(&mut cal_residuals, alpha);
    let coverage = empirical_coverage(&cal_residuals, residual_quantile);
    let lower = test_predictions
        .iter()
        .map(|&p| p - residual_quantile)
        .collect();
    let upper = test_predictions
        .iter()
        .map(|&p| p + residual_quantile)
        .collect();
    ConformalRegressionResult {
        predictions: test_predictions,
        lower,
        upper,
        residual_quantile,
        coverage,
        calibration_scores: cal_residuals,
        method,
    }
}

/// Compute LAC non-conformity score: 1 - P(true class).
pub(super) fn lac_score(probs: &[f64], true_class: usize) -> f64 {
    if true_class < probs.len() {
        1.0 - probs[true_class]
    } else {
        1.0
    }
}

/// Compute APS non-conformity score: cumulative probability until true class is included.
pub(super) fn aps_score(probs: &[f64], true_class: usize) -> f64 {
    let g = probs.len();
    let mut order: Vec<usize> = (0..g).collect();
    order.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cum = 0.0;
    for &c in &order {
        cum += probs[c];
        if c == true_class {
            return cum;
        }
    }
    1.0
}

/// Build LAC prediction set: include class k if 1 - P(k) <= quantile.
pub(super) fn lac_prediction_set(probs: &[f64], quantile: f64) -> Vec<usize> {
    (0..probs.len())
        .filter(|&k| 1.0 - probs[k] <= quantile)
        .collect()
}

/// Build APS prediction set: include classes in descending probability order until cumulative >= quantile.
///
/// The APS non-conformity score is the cumulative probability until the true class
/// is included. A class k is in the prediction set if its APS score <= the calibration
/// quantile, which means we include classes until cumulative probability reaches the quantile.
pub(super) fn aps_prediction_set(probs: &[f64], quantile: f64) -> Vec<usize> {
    let g = probs.len();
    let mut order: Vec<usize> = (0..g).collect();
    order.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cum = 0.0;
    let mut set = Vec::new();
    for &c in &order {
        set.push(c);
        cum += probs[c];
        if cum >= quantile {
            break;
        }
    }
    if set.is_empty() && g > 0 {
        set.push(order[0]);
    }
    set
}

/// Build classification result from calibration scores and test probabilities.
pub(super) fn build_classification_result(
    mut cal_scores: Vec<f64>,
    test_probs: &[Vec<f64>],
    test_pred_classes: Vec<usize>,
    alpha: f64,
    method: ConformalMethod,
    score_type: ClassificationScore,
) -> ConformalClassificationResult {
    let score_quantile = conformal_quantile(&mut cal_scores, alpha);
    let coverage = empirical_coverage(&cal_scores, score_quantile);

    let prediction_sets: Vec<Vec<usize>> = test_probs
        .iter()
        .map(|probs| match score_type {
            ClassificationScore::Lac => lac_prediction_set(probs, score_quantile),
            ClassificationScore::Aps => aps_prediction_set(probs, score_quantile),
        })
        .collect();

    let set_sizes: Vec<usize> = prediction_sets.iter().map(std::vec::Vec::len).collect();
    let average_set_size = if set_sizes.is_empty() {
        0.0
    } else {
        set_sizes.iter().sum::<usize>() as f64 / set_sizes.len() as f64
    };

    ConformalClassificationResult {
        predicted_classes: test_pred_classes,
        prediction_sets,
        set_sizes,
        average_set_size,
        coverage,
        calibration_scores: cal_scores,
        score_quantile,
        method,
        score_type,
    }
}

/// Compute non-conformity scores for classification calibration.
pub(super) fn compute_cal_scores(
    probs: &[Vec<f64>],
    true_classes: &[usize],
    score_type: ClassificationScore,
) -> Vec<f64> {
    probs
        .iter()
        .zip(true_classes.iter())
        .map(|(p, &y)| match score_type {
            ClassificationScore::Lac => lac_score(p, y),
            ClassificationScore::Aps => aps_score(p, y),
        })
        .collect()
}

/// Vertically stack two matrices with the same number of columns.
pub(super) fn vstack(a: &FdMatrix, b: &FdMatrix) -> FdMatrix {
    let m = a.ncols();
    debug_assert_eq!(m, b.ncols());
    let na = a.nrows();
    let nb = b.nrows();
    let mut out = FdMatrix::zeros(na + nb, m);
    for j in 0..m {
        for i in 0..na {
            out[(i, j)] = a[(i, j)];
        }
        for i in 0..nb {
            out[(na + i, j)] = b[(i, j)];
        }
    }
    out
}

/// Vertically stack two optional matrices.
pub(super) fn vstack_opt(a: Option<&FdMatrix>, b: Option<&FdMatrix>) -> Option<FdMatrix> {
    match (a, b) {
        (Some(a), Some(b)) => Some(vstack(a, b)),
        _ => None,
    }
}

/// Subset a usize vector by indices.
pub(super) fn subset_vec_usize(v: &[usize], indices: &[usize]) -> Vec<usize> {
    indices.iter().map(|&i| v[i]).collect()
}

/// Subset an i8 vector by indices.
pub(super) fn subset_vec_i8(v: &[i8], indices: &[usize]) -> Vec<i8> {
    indices.iter().map(|&i| v[i]).collect()
}

/// Argmax of a probability vector, [`NO_LABEL`] if a probability is NaN.
pub(super) fn argmax(probs: &[f64]) -> usize {
    if probs.iter().any(|p| p.is_nan()) {
        return NO_LABEL;
    }
    probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map_or(0, |(i, _)| i)
}

/// Require finite curves and covariates in the training and test data. NaN has no class.
pub(super) fn check_finite_curves(
    train: (&FdMatrix, Option<&FdMatrix>, &'static str),
    test: (&FdMatrix, Option<&FdMatrix>, &'static str),
) -> Result<(), FdarError> {
    for ((x, z, z_name), x_name) in [(train, "data"), (test, "test_data")] {
        check_finite_input(x.as_slice(), x_name)?;
        if let Some(z) = z {
            check_finite_input(z.as_slice(), z_name)?;
        }
    }
    Ok(())
}

/// Error for a label that is not a class of a binary model.
pub(super) fn not_binary(label: impl std::fmt::Display, i: usize) -> FdarError {
    FdarError::InvalidParameter {
        parameter: "y",
        message: format!("labels must be 0 or 1, got {label} at index {i}"),
    }
}

/// Check the scalar covariates of the training and test curves against each other.
pub(super) fn check_scalar_covariates(
    scalar_train: Option<&FdMatrix>,
    n: usize,
    scalar_test: Option<&FdMatrix>,
    n_test: usize,
) -> Result<(), FdarError> {
    check_covariate_pair(
        (scalar_train, n, "scalar_train"),
        (scalar_test, n_test, "scalar_test"),
    )
}

/// Validate common inputs for split conformal.
pub(super) fn validate_split_inputs(
    n: usize,
    n_test: usize,
    cal_fraction: f64,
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
    if cal_fraction <= 0.0 || cal_fraction >= 1.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "cal_fraction",
            message: format!("must be in (0, 1), got {cal_fraction}"),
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

// ═══════════════════════════════════════════════════════════════════════════
// Re-exports — preserves the external API
// ═══════════════════════════════════════════════════════════════════════════

pub use classification::{
    conformal_classif, conformal_classif_with_argvals, conformal_elastic_logistic,
    conformal_logistic, conformal_logistic_with_argvals,
};
pub use cv::{
    cv_conformal_classification, cv_conformal_regression, jackknife_plus_regression,
    jackknife_plus_regression_strict,
};
pub use elastic::{
    conformal_elastic_pcr, conformal_elastic_pcr_with_config, conformal_elastic_regression,
    conformal_elastic_regression_with_config,
};
pub use generic::{conformal_generic_classification, conformal_generic_regression};
pub use partial::{
    partial_conformal_fit, partial_conformal_fit_with_template, partial_conformal_predict,
    partial_conformal_predict_observed, partial_conformal_select_bandwidth, PartialAmplitudeBand,
    PartialBandScale, PartialBandwidthSelection, PartialConformalConfig, PartialConformalModel,
    PartialConformalPrediction, PartialObservation, PartialPredictorDistance,
    PartialReferenceMissing,
};
pub use regression::{conformal_fregre_lm, conformal_fregre_lm_with_argvals, conformal_fregre_np};
