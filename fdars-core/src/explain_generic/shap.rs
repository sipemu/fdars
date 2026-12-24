use crate::error::FdarError;
use crate::explain::{
    compute_column_means, compute_mean_scalar, exact_shapley, sampled_shapley, FpcShapValues,
    MAX_EXACT_SHAP_COMPONENTS,
};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;

use super::{check_metric_covariates, check_prediction_covariates, covariate_row, FpcPredictor};

/// Sampled Shapley values of curves with given scores. The input has been checked.
pub(crate) fn shap_values_from_scores(
    model: &dyn FpcPredictor,
    scores: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    n_samples: usize,
    seed: u64,
) -> FpcShapValues {
    #[cfg(feature = "parallel")]
    use rayon::iter::ParallelIterator;

    let (n, ncomp) = (scores.nrows(), model.ncomp());
    let scalar_covariates = scalar_covariates.filter(|z| z.ncols() > 0);
    let mean_scores = compute_column_means(scores, ncomp);
    let mean_z = scalar_covariates.map(|z| compute_mean_scalar(Some(z), z.ncols(), n));
    let base_value = model.predict_from_scores(&mean_scores, mean_z.as_deref());

    let rows: Vec<Vec<f64>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let z = covariate_row(scalar_covariates, i);
            let predict = |s: &[f64]| model.predict_from_scores(s, z.as_deref());
            let mut rng = crate::helpers::seed_for_thread(seed, i);
            sampled_shapley(&predict, &scores.row(i), &mean_scores, n_samples, &mut rng)
        })
        .collect();

    let mut values = FdMatrix::zeros(n, ncomp);
    for (i, row) in rows.iter().enumerate() {
        for (k, &v) in row.iter().enumerate() {
            values[(i, k)] = v;
        }
    }
    FpcShapValues {
        values,
        base_value,
        mean_scores,
    }
}

/// Sampled SHAP values for any FPC-based model.
///
/// The value of a coalition of components is the prediction with the scores of the curve for these
/// components and the mean scores for the others. With `n_samples >= 2^ncomp`, all coalitions are
/// evaluated, and the values are the Shapley values of [`generic_exact_shap_values`]; `seed` then has
/// no effect. Otherwise they are means over random orders of the components, without bias, that
/// converge to the Shapley values. For models that are linear in the scores they are exact for any
/// `n_samples`.
///
/// `n_samples` is the number of predictions per curve, and at least `ncomp + 1` are used.
///
/// For a model without scalar covariates, `base_value` plus the values of a curve is its prediction,
/// up to rounding and for any `n_samples`.
///
/// If the model has scalar covariates, the values of a curve add up to the difference between its
/// prediction and that at the mean scores and *its own* covariates, while `base_value` is the
/// prediction at the mean covariates: a single base value cannot fit all curves. Use
/// [`generic_exact_shap_values`] for one base value per curve. If `scalar_covariates` is `None`, the
/// covariate terms are left out everywhere.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows or its
/// column count does not match the model.
/// Returns [`FdarError::InvalidParameter`] if `n_samples` is zero or the
/// model has zero components.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` is given but does not have one
/// row per curve, or not the columns the model was fitted with.
///
/// # Examples
///
/// ```
/// use fdars_core::explain_generic::generic_shap_values;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::functional_logistic;
///
/// let (n, m) = (20, 30);
/// let data = FdMatrix::from_column_major(
///     (0..n * m).map(|k| (((k % n) as f64 + 1.0) * (k / n) as f64 * 0.2).sin()).collect(),
///     n, m,
/// ).unwrap();
/// let y: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
/// let fit = functional_logistic(&data, &y, None, 4, 25, 1e-6).unwrap();
///
/// // 10 samples are not enough for all 16 coalitions, but the sum is always right.
/// let shap = generic_shap_values(&fit, &data, None, 10, 42).unwrap();
/// for i in 0..n {
///     let sum = shap.base_value + shap.values.row(i).iter().sum::<f64>();
///     assert!((sum - fit.probabilities[i]).abs() < 1e-10);
/// }
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_shap_values(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    n_samples: usize,
    seed: u64,
) -> Result<FpcShapValues, FdarError> {
    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "n > 0".into(),
            actual: "0 rows".into(),
        });
    }
    if m != model.fpca_mean().len() {
        return Err(FdarError::InvalidDimension {
            parameter: "data columns",
            expected: model.fpca_mean().len().to_string(),
            actual: m.to_string(),
        });
    }
    if n_samples == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_samples",
            message: "n_samples must be > 0".into(),
        });
    }
    if model.ncomp() == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "model has 0 components".into(),
        });
    }
    check_prediction_covariates(model, scalar_covariates, n)?;
    let scores = model.project(data);
    Ok(shap_values_from_scores(
        model,
        &scores,
        scalar_covariates,
        n_samples,
        seed,
    ))
}

/// Exact Shapley values of the FPC scores, from [`generic_exact_shap_values`].
///
/// For each curve `i`, `base_values[i] + sum_k values[(i, k)] = predictions[i]` up to rounding.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ExactShapValues {
    /// Shapley values (n x ncomp).
    pub values: FdMatrix,
    /// Prediction at the mean scores and the covariates of each curve (length n). All are equal if the
    /// model has no scalar covariates.
    pub base_values: Vec<f64>,
    /// Prediction of each curve (length n).
    pub predictions: Vec<f64>,
    /// Mean FPC scores (length ncomp).
    pub mean_scores: Vec<f64>,
}

/// Exact Shapley values of the FPC scores for any FPC-based model.
///
/// The value of a coalition of components is the prediction with the scores of the curve for these
/// components, the mean scores for the others, and the scalar covariates of the curve. All `2^ncomp`
/// coalitions are evaluated, so there is no sampling and no seed. With up to about 10 components this
/// is as fast as [`generic_shap_values`] with 1000 samples.
///
/// For each curve, `base_values[i] + sum_k values[(i, k)] = predictions[i]` up to rounding, for
/// nonlinear models and models with covariates too. The covariates get no value of their own: their
/// effect is in `base_values`.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows or its
/// column count does not match the model.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` does not have one row per curve
/// and the columns of the model, or is `None` for a model with covariates.
/// Returns [`FdarError::InvalidParameter`] if the model has zero or more than 20 components.
///
/// # Examples
///
/// ```
/// use fdars_core::explain_generic::generic_exact_shap_values;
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
/// let shap = generic_exact_shap_values(&fit, &data, Some(&z)).unwrap();
/// for i in 0..n {
///     let sum = shap.base_values[i] + shap.values.row(i).iter().sum::<f64>();
///     assert!((sum - fit.probabilities[i]).abs() < 1e-10);
/// }
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_exact_shap_values(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
) -> Result<ExactShapValues, FdarError> {
    #[cfg(feature = "parallel")]
    use rayon::iter::ParallelIterator;

    let n = data.nrows();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "n > 0".into(),
            actual: "0 rows".into(),
        });
    }
    let ncomp = model.ncomp();
    if ncomp == 0 || ncomp > MAX_EXACT_SHAP_COMPONENTS {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: format!(
                "the model must have 1 to {MAX_EXACT_SHAP_COMPONENTS} components, got {ncomp}"
            ),
        });
    }
    check_metric_covariates(model, scalar_covariates, n)?;
    let scores = model.try_project(data)?;
    let mean_scores = compute_column_means(&scores, ncomp);

    let rows: Vec<(Vec<f64>, f64, f64)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let z = covariate_row(scalar_covariates, i);
            let predict = |s: &[f64]| model.predict_from_scores(s, z.as_deref());
            exact_shapley(&predict, &scores.row(i), &mean_scores)
        })
        .collect();

    let mut values = FdMatrix::zeros(n, ncomp);
    for (i, (phi, _, _)) in rows.iter().enumerate() {
        for (k, &v) in phi.iter().enumerate() {
            values[(i, k)] = v;
        }
    }
    Ok(ExactShapValues {
        values,
        base_values: rows.iter().map(|r| r.1).collect(),
        predictions: rows.iter().map(|r| r.2).collect(),
        mean_scores,
    })
}
