use crate::error::FdarError;
use crate::explain::{
    clone_scores_matrix, compute_conditioning_bins, permute_component,
    ConditionalPermutationImportanceResult, FpcPermutationImportance,
};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use rand::prelude::*;

use super::{
    check_class_labels, check_metric_covariates, compute_baseline_metric,
    compute_metric_from_score_matrix, FpcPredictor,
};

/// Generic permutation importance for any FPC-based model.
///
/// Uses R² for regression, accuracy for classification. For a model without scalar covariates. With
/// covariates, use [`generic_permutation_importance_with_covariates`].
///
/// If [`n_scalar_covariates`](FpcPredictor::n_scalar_covariates) is `None`, the model does not say
/// whether it has covariates, and it is evaluated without them.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, its
/// column count does not match the model, or `y.len() != n`.
/// Returns [`FdarError::InvalidDimension`] if the model has scalar covariates.
/// Returns [`FdarError::InvalidParameter`] if `n_perm` is zero, or the model is a classifier and `data`
/// has NaN or infinite values or a label is not a class of the model: 0 or 1, or `0..g` for `g`
/// classes. A classifier fitted to other labels numbers its classes in ascending order.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_permutation_importance(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    y: &[f64],
    n_perm: usize,
    seed: u64,
) -> Result<FpcPermutationImportance, FdarError> {
    generic_permutation_importance_with_covariates(model, data, y, None, n_perm, seed)
}

/// [`generic_permutation_importance`] for a model with scalar covariates.
///
/// Only the scores are permuted; each curve keeps its covariates. For a model without covariates and
/// `scalar_covariates = None`, the result is that of [`generic_permutation_importance`], bit for bit.
///
/// # Errors
///
/// The errors of [`generic_permutation_importance`], except that a model with covariates is valid.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` does not have one row per curve
/// and the columns of the model, or is `None` for a model with covariates.
/// Returns [`FdarError::InvalidParameter`] if `scalar_covariates` has NaN or infinite values and the
/// model is a classifier.
///
/// # Examples
///
/// ```
/// use fdars_core::classification::fclassif_lda_fit;
/// use fdars_core::explain_generic::generic_permutation_importance_with_covariates;
/// use fdars_core::matrix::FdMatrix;
///
/// let (n, m) = (20, 30);
/// let data = FdMatrix::from_column_major(
///     (0..n * m).map(|k| (((k % n) as f64 + 1.0) * (k / n) as f64 * 0.2).sin()).collect(),
///     n, m,
/// ).unwrap();
/// let z = FdMatrix::from_column_major((0..n).map(|i| (i as f64 * 0.9).cos()).collect(), n, 1)
///     .unwrap();
/// let labels: Vec<usize> = (0..n).map(|i| usize::from(z[(i, 0)] > 0.0)).collect();
/// let y: Vec<f64> = labels.iter().map(|&c| c as f64).collect();
/// let fit = fclassif_lda_fit(&data, &labels, Some(&z), 2).unwrap();
///
/// let imp = generic_permutation_importance_with_covariates(&fit, &data, &y, Some(&z), 10, 42)
///     .unwrap();
/// assert_eq!(imp.baseline_metric, fit.result.accuracy);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_permutation_importance_with_covariates(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    n_perm: usize,
    seed: u64,
) -> Result<FpcPermutationImportance, FdarError> {
    #[cfg(feature = "parallel")]
    use rayon::iter::ParallelIterator;

    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "n > 0".into(),
            actual: "0 rows".into(),
        });
    }
    if n != y.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: n.to_string(),
            actual: y.len().to_string(),
        });
    }
    if m != model.fpca_mean().len() {
        return Err(FdarError::InvalidDimension {
            parameter: "data columns",
            expected: model.fpca_mean().len().to_string(),
            actual: m.to_string(),
        });
    }
    if n_perm == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_perm",
            message: "n_perm must be > 0".into(),
        });
    }
    check_metric_covariates(model, scalar_covariates, n)?;
    check_class_labels(model, data, scalar_covariates, y)?;
    let ncomp = model.ncomp();
    let scores = model.project(data);
    let baseline = compute_baseline_metric(model, &scores, scalar_covariates, y, n);

    let results: Vec<(f64, f64)> = iter_maybe_parallel!(0..ncomp)
        .map(|k| {
            let mut rng_k = crate::helpers::seed_for_thread(seed, k);
            let mut sum_metric = 0.0;
            for _ in 0..n_perm {
                let mut perm_scores = clone_scores_matrix(&scores, n, ncomp);
                let mut idx: Vec<usize> = (0..n).collect();
                idx.shuffle(&mut rng_k);
                for i in 0..n {
                    perm_scores[(i, k)] = scores[(idx[i], k)];
                }
                sum_metric +=
                    compute_metric_from_score_matrix(model, &perm_scores, scalar_covariates, y, n);
            }
            let mean_perm = sum_metric / n_perm as f64;
            (baseline - mean_perm, mean_perm)
        })
        .collect();

    let importance: Vec<f64> = results.iter().map(|&(imp, _)| imp).collect();
    let permuted_metric: Vec<f64> = results.iter().map(|&(_, pm)| pm).collect();

    Ok(FpcPermutationImportance {
        importance,
        baseline_metric: baseline,
        permuted_metric,
    })
}

/// Generic conditional permutation importance for any FPC-based model.
///
/// Only the scores are permuted; each curve keeps its scalar covariates.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows, its
/// column count does not match the model, `y.len() != n`, or
/// `scalar_covariates` does not have one row per curve and the columns of
/// the model, or is `None` for a model with covariates.
/// Returns [`FdarError::InvalidParameter`] if `n_perm` or `n_bins` is zero, or the model is
/// a classifier and `data` or `scalar_covariates` has NaN or infinite values or a label is not a
/// class of the model, as in [`generic_permutation_importance`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_conditional_permutation_importance(
    model: &dyn FpcPredictor,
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
            expected: "n > 0".into(),
            actual: "0 rows".into(),
        });
    }
    if n != y.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: n.to_string(),
            actual: y.len().to_string(),
        });
    }
    if m != model.fpca_mean().len() {
        return Err(FdarError::InvalidDimension {
            parameter: "data columns",
            expected: model.fpca_mean().len().to_string(),
            actual: m.to_string(),
        });
    }
    if n_perm == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_perm",
            message: "n_perm must be > 0".into(),
        });
    }
    if n_bins == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_bins",
            message: "n_bins must be > 0".into(),
        });
    }
    check_metric_covariates(model, scalar_covariates, n)?;
    check_class_labels(model, data, scalar_covariates, y)?;
    let ncomp = model.ncomp();
    let scores = model.project(data);

    let baseline = compute_baseline_metric(model, &scores, scalar_covariates, y, n);

    let metric_fn = |score_mat: &FdMatrix| -> f64 {
        compute_metric_from_score_matrix(model, score_mat, scalar_covariates, y, n)
    };

    let mut rng = StdRng::seed_from_u64(seed);
    let mut importance = vec![0.0; ncomp];
    let mut permuted_metric = vec![0.0; ncomp];
    let mut unconditional_importance = vec![0.0; ncomp];

    for k in 0..ncomp {
        let bins = compute_conditioning_bins(&scores, ncomp, k, n, n_bins);
        let (mean_cond, mean_uncond) =
            permute_component(&scores, &bins, k, n, ncomp, n_perm, &mut rng, &metric_fn);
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
