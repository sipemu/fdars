//! Permutation importance, pointwise importance, and conditional permutation importance.

use super::helpers::{
    check_logistic_labels, clone_scores_matrix, compute_conditioning_bins, compute_score_variance,
    logistic_accuracy_from_scores, permute_component, project_scores, shuffle_global,
    LinearPredictions,
};
use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::new_data::check_covariates;
use crate::scalar_on_function::{FregreLmResult, FunctionalLogisticResult};
use rand::prelude::*;

// ===========================================================================
// FPC Permutation Importance
// ===========================================================================

/// Result of FPC permutation importance.
#[derive(Debug, Clone, PartialEq)]
pub struct FpcPermutationImportance {
    /// R^2 (or accuracy) drop per component (length ncomp).
    pub importance: Vec<f64>,
    /// Baseline metric (R^2 or accuracy).
    pub baseline_metric: f64,
    /// Mean metric after permuting each component.
    pub permuted_metric: Vec<f64>,
}

/// Permutation importance for a linear functional regression (metric = R^2).
///
/// For a model without scalar covariates. With covariates, use
/// [`fpc_permutation_importance_with_covariates`]: the R^2 without the covariate terms is not that
/// of the model, and their effect does not cancel in the difference if they are correlated with the
/// scores.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, its column
/// count does not match `fit.fpca.mean`, or `y.len()` does not match the row
/// count.
/// Returns [`FdarError::InvalidDimension`] if the model was fitted with scalar covariates.
/// Returns [`FdarError::InvalidParameter`] if `n_perm` is zero.
/// Returns [`FdarError::ComputationFailed`] if the total sum of squares is zero.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::fregre_lm;
/// use fdars_core::explain::fpc_permutation_importance;
///
/// let (n, m) = (20, 30);
/// let data = FdMatrix::from_column_major(
///     (0..n * m).map(|k| {
///         let i = (k % n) as f64;
///         let j = (k / n) as f64;
///         ((i + 1.0) * j * 0.2).sin()
///     }).collect(),
///     n, m,
/// ).unwrap();
/// let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.5).sin()).collect();
/// let fit = fregre_lm(&data, &y, None, 3).unwrap();
/// let imp = fpc_permutation_importance(&fit, &data, &y, 10, 42).unwrap();
/// assert_eq!(imp.importance.len(), 3);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fpc_permutation_importance(
    fit: &FregreLmResult,
    data: &FdMatrix,
    y: &[f64],
    n_perm: usize,
    seed: u64,
) -> Result<FpcPermutationImportance, FdarError> {
    fpc_permutation_importance_with_covariates(fit, data, y, None, n_perm, seed)
}

/// [`fpc_permutation_importance`] for a model with scalar covariates.
///
/// Only the scores are permuted; each curve keeps its covariates. For a model without covariates and
/// `scalar_covariates = None`, the result is that of [`fpc_permutation_importance`], bit for bit.
///
/// # Errors
///
/// The errors of [`fpc_permutation_importance`], except that a model with covariates is valid.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` does not have one row per curve
/// and one column per covariate of the fit, or is `None` for a fit with covariates.
///
/// # Examples
///
/// ```
/// use fdars_core::explain::fpc_permutation_importance_with_covariates;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::fregre_lm;
///
/// let (n, m) = (20, 30);
/// let data = FdMatrix::from_column_major(
///     (0..n * m).map(|k| (((k % n) as f64 + 1.0) * (k / n) as f64 * 0.2).sin()).collect(),
///     n, m,
/// ).unwrap();
/// let age: Vec<f64> = (0..n).map(|i| (i as f64 * 0.9).cos()).collect();
/// let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.5).sin() + 2.0 * age[i]).collect();
/// let z = FdMatrix::from_column_major(age, n, 1).unwrap();
/// let fit = fregre_lm(&data, &y, Some(&z), 3).unwrap();
///
/// let imp = fpc_permutation_importance_with_covariates(&fit, &data, &y, Some(&z), 10, 42).unwrap();
/// assert!((imp.baseline_metric - fit.r_squared).abs() < 1e-10);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fpc_permutation_importance_with_covariates(
    fit: &FregreLmResult,
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    n_perm: usize,
    seed: u64,
) -> Result<FpcPermutationImportance, FdarError> {
    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: ">0 rows".into(),
            actual: "0".into(),
        });
    }
    if n != y.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n} (matching data rows)"),
            actual: format!("{}", y.len()),
        });
    }
    if m != fit.fpca.mean.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("{} columns", fit.fpca.mean.len()),
            actual: format!("{m}"),
        });
    }
    if n_perm == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_perm",
            message: "must be > 0".into(),
        });
    }
    check_covariates(scalar_covariates, n, fit.gamma.len(), "scalar_covariates")?;
    let ncomp = fit.ncomp;
    let scores = project_scores(
        data,
        &fit.fpca.mean,
        &fit.fpca.rotation,
        ncomp,
        &fit.fpca.weights,
    );

    // Baseline and permuted R^2 come from the same prediction function.
    let y_mean: f64 = y.iter().sum::<f64>() / n as f64;
    let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
    if crate::linalg::is_constant(ss_tot, crate::linalg::sum_of_squares(y)) {
        return Err(FdarError::ComputationFailed {
            operation: "fpc_permutation_importance",
            detail: "total sum of squares is zero; all response values may be identical — check your data".into(),
        });
    }
    let identity_idx: Vec<usize> = (0..n).collect();
    let ss_res_base = permuted_ss_res_linear(
        &scores,
        &fit.coefficients,
        &fit.gamma,
        scalar_covariates,
        y,
        n,
        ncomp,
        ncomp,
        &identity_idx,
    );
    let baseline = 1.0 - ss_res_base / ss_tot;

    // NOT migrated to permutation_test::permutation_pvalue — uses a single ADVANCING StdRng across ALL
    // components; per-perm reseed would change the importances (Phase-49 CONS-02 Plan A). The Phase-48
    // hand-off "fold into the already-parallel generic path" is behavior-CHANGING (generic path reseeds
    // per-component seed+k; this advances one RNG) → DEFERRED to a future behavior-changing phase with a
    // re-baselined golden, NOT done here.
    let mut rng = StdRng::seed_from_u64(seed);
    let mut importance = vec![0.0; ncomp];
    let mut permuted_metric = vec![0.0; ncomp];

    for k in 0..ncomp {
        let mut sum_r2 = 0.0;
        for _ in 0..n_perm {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.shuffle(&mut rng);
            let ss_res_perm = permuted_ss_res_linear(
                &scores,
                &fit.coefficients,
                &fit.gamma,
                scalar_covariates,
                y,
                n,
                ncomp,
                k,
                &idx,
            );
            sum_r2 += 1.0 - ss_res_perm / ss_tot;
        }
        let mean_perm = sum_r2 / n_perm as f64;
        permuted_metric[k] = mean_perm;
        importance[k] = baseline - mean_perm;
    }

    Ok(FpcPermutationImportance {
        importance,
        baseline_metric: baseline,
        permuted_metric,
    })
}

/// Permutation importance for functional logistic regression (metric = accuracy).
///
/// For a model without scalar covariates. With covariates, use
/// [`fpc_permutation_importance_logistic_with_covariates`].
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, its column
/// count does not match `fit.fpca.mean`, or `y.len()` does not match the row
/// count.
/// Returns [`FdarError::InvalidDimension`] if the model was fitted with scalar covariates.
/// Returns [`FdarError::InvalidParameter`] if `n_perm` is zero, `data` has NaN or infinite values, or
/// a label is not 0 or 1.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fpc_permutation_importance_logistic(
    fit: &FunctionalLogisticResult,
    data: &FdMatrix,
    y: &[f64],
    n_perm: usize,
    seed: u64,
) -> Result<FpcPermutationImportance, FdarError> {
    fpc_permutation_importance_logistic_with_covariates(fit, data, y, None, n_perm, seed)
}

/// [`fpc_permutation_importance_logistic`] for a model with scalar covariates.
///
/// Only the scores are permuted; each curve keeps its covariates. For a model without covariates and
/// `scalar_covariates = None`, the result is that of [`fpc_permutation_importance_logistic`].
///
/// # Errors
///
/// The errors of [`fpc_permutation_importance_logistic`], except that a model with covariates is
/// valid.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` does not have one row per curve
/// and one column per covariate of the fit, or is `None` for a fit with covariates.
/// Returns [`FdarError::InvalidParameter`] if `scalar_covariates` has NaN or infinite values.
///
/// # Examples
///
/// ```
/// use fdars_core::explain::fpc_permutation_importance_logistic_with_covariates;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::functional_logistic;
///
/// let (n, m) = (20, 30);
/// let data = FdMatrix::from_column_major(
///     (0..n * m).map(|k| (((k % n) as f64 + 1.0) * (k / n) as f64 * 0.2).sin()).collect(),
///     n, m,
/// ).unwrap();
/// let z = FdMatrix::from_column_major((0..n).map(|i| (i as f64 * 0.9).cos()).collect(), n, 1)
///     .unwrap();
/// let y: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
/// let fit = functional_logistic(&data, &y, Some(&z), 2, 25, 1e-6).unwrap();
///
/// let imp =
///     fpc_permutation_importance_logistic_with_covariates(&fit, &data, &y, Some(&z), 10, 42)
///         .unwrap();
/// assert_eq!(imp.baseline_metric, fit.accuracy);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fpc_permutation_importance_logistic_with_covariates(
    fit: &FunctionalLogisticResult,
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    n_perm: usize,
    seed: u64,
) -> Result<FpcPermutationImportance, FdarError> {
    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: ">0 rows".into(),
            actual: "0".into(),
        });
    }
    if n != y.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n} (matching data rows)"),
            actual: format!("{}", y.len()),
        });
    }
    if m != fit.fpca.mean.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("{} columns", fit.fpca.mean.len()),
            actual: format!("{m}"),
        });
    }
    if n_perm == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_perm",
            message: "must be > 0".into(),
        });
    }
    check_covariates(scalar_covariates, n, fit.gamma.len(), "scalar_covariates")?;
    check_logistic_labels(data, scalar_covariates, y)?;
    let ncomp = fit.ncomp;
    let scores = project_scores(
        data,
        &fit.fpca.mean,
        &fit.fpca.rotation,
        ncomp,
        &fit.fpca.weights,
    );

    let predict_acc = |score_mat: &FdMatrix| -> f64 {
        logistic_accuracy_from_scores(
            score_mat,
            fit.intercept,
            &fit.coefficients,
            &fit.gamma,
            scalar_covariates,
            y,
            n,
            ncomp,
        )
    };
    let baseline = predict_acc(&scores);

    // NOT migrated to permutation_test::permutation_pvalue — uses a single ADVANCING StdRng across ALL
    // components; per-perm reseed would change the importances (Phase-49 CONS-02 Plan A). The Phase-48
    // hand-off "fold into the already-parallel generic path" is behavior-CHANGING (generic path reseeds
    // per-component seed+k; this advances one RNG) → DEFERRED to a future behavior-changing phase with a
    // re-baselined golden, NOT done here.
    let mut rng = StdRng::seed_from_u64(seed);
    let mut importance = vec![0.0; ncomp];
    let mut permuted_metric = vec![0.0; ncomp];

    for k in 0..ncomp {
        let mut sum_acc = 0.0;
        for _ in 0..n_perm {
            let mut perm_scores = clone_scores_matrix(&scores, n, ncomp);
            shuffle_global(&mut perm_scores, &scores, k, n, &mut rng);
            sum_acc += predict_acc(&perm_scores);
        }
        let mean_acc = sum_acc / n_perm as f64;
        permuted_metric[k] = mean_acc;
        importance[k] = baseline - mean_acc;
    }

    Ok(FpcPermutationImportance {
        importance,
        baseline_metric: baseline,
        permuted_metric,
    })
}

/// Compute SS_res with component k shuffled by given index permutation.
fn permuted_ss_res_linear(
    scores: &FdMatrix,
    coefficients: &[f64],
    gamma: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    y: &[f64],
    n: usize,
    ncomp: usize,
    k: usize,
    perm_idx: &[usize],
) -> f64 {
    (0..n)
        .map(|i| {
            let mut yhat = coefficients[0];
            for c in 0..ncomp {
                let s = if c == k {
                    scores[(perm_idx[i], c)]
                } else {
                    scores[(i, c)]
                };
                yhat += coefficients[1 + c] * s;
            }
            if let Some(z) = scalar_covariates {
                for (j, g) in gamma.iter().enumerate() {
                    yhat += g * z[(i, j)];
                }
            }
            (y[i] - yhat).powi(2)
        })
        .sum()
}

// ===========================================================================
// Pointwise Variable Importance
// ===========================================================================

/// Result of pointwise variable importance analysis.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PointwiseImportanceResult {
    /// Importance at each grid point (length m).
    pub importance: Vec<f64>,
    /// Normalized importance summing to 1 (length m).
    pub importance_normalized: Vec<f64>,
    /// Per-component importance (ncomp x m).
    pub component_importance: FdMatrix,
    /// Variance of each FPC score (length ncomp).
    pub score_variance: Vec<f64>,
}

/// Pointwise variable importance for a linear functional regression model.
///
/// Measures how much X(t_j) contributes to prediction variance via the FPC decomposition.
///
/// # Errors
///
/// Returns [`FdarError::InvalidParameter`] if `fit.ncomp` is zero.
/// Returns [`FdarError::InvalidDimension`] if the rotation matrix has zero rows
/// or the scores matrix has fewer than 2 rows.
///
/// # Examples
///
/// ```
/// use fdars_core::explain::pointwise_importance;
/// use fdars_core::scalar_on_function::fregre_lm;
/// use fdars_core::FdMatrix;
///
/// // The curves differ only between 0.25 and 0.75, and the responses follow the height there.
/// let n = 20;
/// let mut data = FdMatrix::zeros(n, 41);
/// let mut y = vec![0.0; n];
/// for i in 0..n {
///     y[i] = (1.3 * i as f64).sin();
///     for j in 11..30 {
///         data[(i, j)] = y[i];
///     }
/// }
/// let fit = fregre_lm(&data, &y, None, 1).unwrap();
/// let r = pointwise_importance(&fit).unwrap();
/// assert!(r.importance[..11].iter().chain(&r.importance[30..]).all(|v| v.abs() < 1e-12));
/// assert!((r.importance_normalized[11..30].iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn pointwise_importance(fit: &FregreLmResult) -> Result<PointwiseImportanceResult, FdarError> {
    let ncomp = fit.ncomp;
    let m = fit.fpca.rotation.nrows();
    let n = fit.fpca.scores.nrows();
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "must be > 0".into(),
        });
    }
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "rotation",
            expected: ">0 rows".into(),
            actual: "0".into(),
        });
    }
    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "scores",
            expected: ">=2 rows".into(),
            actual: format!("{n}"),
        });
    }

    let score_variance = compute_score_variance(&fit.fpca.scores, n, ncomp);
    let (component_importance, importance, importance_normalized) =
        compute_pointwise_importance_core(
            &fit.coefficients,
            &fit.fpca.rotation,
            &score_variance,
            ncomp,
            m,
        );

    Ok(PointwiseImportanceResult {
        importance,
        importance_normalized,
        component_importance,
        score_variance,
    })
}

/// Pointwise variable importance for a functional logistic regression model.
///
/// # Errors
///
/// Returns [`FdarError::InvalidParameter`] if `fit.ncomp` is zero.
/// Returns [`FdarError::InvalidDimension`] if the rotation matrix has zero rows
/// or the scores matrix has fewer than 2 rows.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn pointwise_importance_logistic(
    fit: &FunctionalLogisticResult,
) -> Result<PointwiseImportanceResult, FdarError> {
    let ncomp = fit.ncomp;
    let m = fit.fpca.rotation.nrows();
    let n = fit.fpca.scores.nrows();
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "must be > 0".into(),
        });
    }
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "rotation",
            expected: ">0 rows".into(),
            actual: "0".into(),
        });
    }
    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "scores",
            expected: ">=2 rows".into(),
            actual: format!("{n}"),
        });
    }

    let score_variance = compute_score_variance(&fit.fpca.scores, n, ncomp);
    let (component_importance, importance, importance_normalized) =
        compute_pointwise_importance_core(
            &fit.coefficients,
            &fit.fpca.rotation,
            &score_variance,
            ncomp,
            m,
        );

    Ok(PointwiseImportanceResult {
        importance,
        importance_normalized,
        component_importance,
        score_variance,
    })
}

/// Compute component importance matrix and aggregated importance.
fn compute_pointwise_importance_core(
    coefficients: &[f64],
    rotation: &FdMatrix,
    score_variance: &[f64],
    ncomp: usize,
    m: usize,
) -> (FdMatrix, Vec<f64>, Vec<f64>) {
    let mut component_importance = FdMatrix::zeros(ncomp, m);
    for k in 0..ncomp {
        let ck = coefficients[1 + k];
        for j in 0..m {
            component_importance[(k, j)] = (ck * rotation[(j, k)]).powi(2) * score_variance[k];
        }
    }

    let mut importance = vec![0.0; m];
    for j in 0..m {
        for k in 0..ncomp {
            importance[j] += component_importance[(k, j)];
        }
    }

    let total: f64 = importance.iter().sum();
    let importance_normalized = if total > 0.0 {
        importance.iter().map(|&v| v / total).collect()
    } else {
        vec![0.0; m]
    };

    (component_importance, importance, importance_normalized)
}

// ===========================================================================
// Conditional Permutation Importance
// ===========================================================================

/// Result of conditional permutation importance.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ConditionalPermutationImportanceResult {
    /// Conditional importance per FPC component, length ncomp.
    pub importance: Vec<f64>,
    /// Baseline metric (R^2 or accuracy).
    pub baseline_metric: f64,
    /// Mean metric after conditional permutation, length ncomp.
    pub permuted_metric: Vec<f64>,
    /// Unconditional (standard) permutation importance for comparison, length ncomp.
    pub unconditional_importance: Vec<f64>,
}

/// Conditional permutation importance for a linear functional regression model.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, its column
/// count does not match `fit.fpca.mean`, or `y.len()` does not match the row
/// count.
/// Returns [`FdarError::InvalidParameter`] if `n_perm` or `n_bins` is zero.
/// Returns [`FdarError::ComputationFailed`] if the total sum of squares is zero.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` does not have one row per curve
/// and one column per covariate of the fit, or is `None` for a fit with covariates.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conditional_permutation_importance(
    fit: &FregreLmResult,
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    n_bins: usize,
    n_perm: usize,
    seed: u64,
) -> Result<ConditionalPermutationImportanceResult, FdarError> {
    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: ">0 rows".into(),
            actual: "0".into(),
        });
    }
    if n != y.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n} (matching data rows)"),
            actual: format!("{}", y.len()),
        });
    }
    if m != fit.fpca.mean.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("{} columns", fit.fpca.mean.len()),
            actual: format!("{m}"),
        });
    }
    if n_perm == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_perm",
            message: "must be > 0".into(),
        });
    }
    if n_bins == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_bins",
            message: "must be > 0".into(),
        });
    }
    check_covariates(scalar_covariates, n, fit.gamma.len(), "scalar_covariates")?;
    let ncomp = fit.ncomp;
    let scores = project_scores(
        data,
        &fit.fpca.mean,
        &fit.fpca.rotation,
        ncomp,
        &fit.fpca.weights,
    );

    let y_mean: f64 = y.iter().sum::<f64>() / n as f64;
    let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
    if crate::linalg::is_constant(ss_tot, crate::linalg::sum_of_squares(y)) {
        return Err(FdarError::ComputationFailed {
            operation: "conditional_permutation_importance",
            detail: "total sum of squares is zero; all response values may be identical — check your data".into(),
        });
    }
    let predictions = LinearPredictions::new(fit, &scores, scalar_covariates).all()?;
    let ss_res_base: f64 = y
        .iter()
        .zip(&predictions)
        .map(|(yi, p)| (yi - p) * (yi - p))
        .sum();
    let baseline = 1.0 - ss_res_base / ss_tot;

    let predict_r2 = |score_mat: &FdMatrix| -> f64 {
        let ss_res: f64 = (0..n)
            .map(|i| {
                let mut yhat = fit.coefficients[0];
                for c in 0..ncomp {
                    yhat += fit.coefficients[1 + c] * score_mat[(i, c)];
                }
                if let Some(z) = scalar_covariates {
                    for (j, g) in fit.gamma.iter().enumerate() {
                        yhat += g * z[(i, j)];
                    }
                }
                (y[i] - yhat).powi(2)
            })
            .sum();
        1.0 - ss_res / ss_tot
    };

    // NOT migrated to permutation_test::permutation_pvalue — uses a single ADVANCING StdRng across ALL
    // components; per-perm reseed would change the importances (Phase-49 CONS-02 Plan A). The Phase-48
    // hand-off "fold into the already-parallel generic path" is behavior-CHANGING (generic path reseeds
    // per-component seed+k; this advances one RNG) → DEFERRED to a future behavior-changing phase with a
    // re-baselined golden, NOT done here.
    let mut rng = StdRng::seed_from_u64(seed);
    let mut importance = vec![0.0; ncomp];
    let mut permuted_metric = vec![0.0; ncomp];
    let mut unconditional_importance = vec![0.0; ncomp];

    for k in 0..ncomp {
        let bins = compute_conditioning_bins(&scores, ncomp, k, n, n_bins);
        let (mean_cond, mean_uncond) =
            permute_component(&scores, &bins, k, n, ncomp, n_perm, &mut rng, &predict_r2);
        permuted_metric[k] = mean_cond;
        importance[k] = baseline - mean_cond;
        unconditional_importance[k] = baseline - mean_uncond;
    }

    Ok(ConditionalPermutationImportanceResult {
        importance,
        baseline_metric: baseline,
        permuted_metric,
        unconditional_importance,
    })
}

/// Conditional permutation importance for a functional logistic regression model.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, its column
/// count does not match `fit.fpca.mean`, or `y.len()` does not match the row
/// count.
/// Returns [`FdarError::InvalidParameter`] if `n_perm` or `n_bins` is zero, `data` or
/// `scalar_covariates` has NaN or infinite values, or a label is not 0 or 1.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` does not have one row per curve
/// and one column per covariate of the fit, or is `None` for a fit with covariates.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn conditional_permutation_importance_logistic(
    fit: &FunctionalLogisticResult,
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    n_bins: usize,
    n_perm: usize,
    seed: u64,
) -> Result<ConditionalPermutationImportanceResult, FdarError> {
    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: ">0 rows".into(),
            actual: "0".into(),
        });
    }
    if n != y.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n} (matching data rows)"),
            actual: format!("{}", y.len()),
        });
    }
    if m != fit.fpca.mean.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("{} columns", fit.fpca.mean.len()),
            actual: format!("{m}"),
        });
    }
    if n_perm == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_perm",
            message: "must be > 0".into(),
        });
    }
    if n_bins == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_bins",
            message: "must be > 0".into(),
        });
    }
    check_covariates(scalar_covariates, n, fit.gamma.len(), "scalar_covariates")?;
    check_logistic_labels(data, scalar_covariates, y)?;
    let ncomp = fit.ncomp;
    let scores = project_scores(
        data,
        &fit.fpca.mean,
        &fit.fpca.rotation,
        ncomp,
        &fit.fpca.weights,
    );

    let predict_acc = |score_mat: &FdMatrix| -> f64 {
        logistic_accuracy_from_scores(
            score_mat,
            fit.intercept,
            &fit.coefficients,
            &fit.gamma,
            scalar_covariates,
            y,
            n,
            ncomp,
        )
    };
    let baseline = predict_acc(&scores);

    // NOT migrated to permutation_test::permutation_pvalue — uses a single ADVANCING StdRng across ALL
    // components; per-perm reseed would change the importances (Phase-49 CONS-02 Plan A). The Phase-48
    // hand-off "fold into the already-parallel generic path" is behavior-CHANGING (generic path reseeds
    // per-component seed+k; this advances one RNG) → DEFERRED to a future behavior-changing phase with a
    // re-baselined golden, NOT done here.
    let mut rng = StdRng::seed_from_u64(seed);
    let mut importance = vec![0.0; ncomp];
    let mut permuted_metric = vec![0.0; ncomp];
    let mut unconditional_importance = vec![0.0; ncomp];

    for k in 0..ncomp {
        let bins = compute_conditioning_bins(&scores, ncomp, k, n, n_bins);
        let (mean_cond, mean_uncond) =
            permute_component(&scores, &bins, k, n, ncomp, n_perm, &mut rng, &predict_acc);
        permuted_metric[k] = mean_cond;
        importance[k] = baseline - mean_cond;
        unconditional_importance[k] = baseline - mean_uncond;
    }

    Ok(ConditionalPermutationImportanceResult {
        importance,
        baseline_metric: baseline,
        permuted_metric,
        unconditional_importance,
    })
}
