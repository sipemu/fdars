use crate::error::FdarError;
use crate::explain::{
    accumulate_kernel_shap_sample, compute_column_means, compute_mean_scalar, get_obs_scalar,
    sample_random_coalition, shapley_kernel_weight, solve_kernel_shap_obs, FpcShapValues,
};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;

use super::{check_metric_covariates, check_prediction_covariates, covariate_row, FpcPredictor};

/// Compute Kernel SHAP row for a single observation.
#[allow(clippy::too_many_arguments)]
fn shap_row_for_obs(
    model: &dyn FpcPredictor,
    scores: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    mean_scores: &[f64],
    mean_z: &[f64],
    p_scalar: usize,
    ncomp: usize,
    n_samples: usize,
    seed: u64,
    i: usize,
) -> Vec<f64> {
    let mut rng_i = crate::helpers::seed_for_thread(seed, i);
    let obs_scores: Vec<f64> = (0..ncomp).map(|k| scores[(i, k)]).collect();
    let obs_z = get_obs_scalar(scalar_covariates, i, p_scalar, mean_z);

    let mut ata = vec![0.0; ncomp * ncomp];
    let mut atb = vec![0.0; ncomp];
    let mut coal_scores = vec![0.0; ncomp];

    let f_base = model.predict_from_scores(
        mean_scores,
        if obs_z.is_empty() { None } else { Some(&obs_z) },
    );

    accumulate_shap_samples(
        model,
        mean_scores,
        &obs_scores,
        &obs_z,
        ncomp,
        n_samples,
        &mut rng_i,
        f_base,
        &mut coal_scores,
        &mut ata,
        &mut atb,
    );

    let mut local_values = FdMatrix::zeros(1, ncomp);
    solve_kernel_shap_obs(&mut ata, &atb, ncomp, &mut local_values, 0);
    (0..ncomp).map(|k| local_values[(0, k)]).collect()
}

/// Accumulate kernel SHAP samples for one observation.
#[allow(clippy::too_many_arguments)]
fn accumulate_shap_samples(
    model: &dyn FpcPredictor,
    mean_scores: &[f64],
    obs_scores: &[f64],
    obs_z: &[f64],
    ncomp: usize,
    n_samples: usize,
    rng_i: &mut rand::prelude::StdRng,
    f_base: f64,
    coal_scores: &mut [f64],
    ata: &mut [f64],
    atb: &mut [f64],
) {
    for _ in 0..n_samples {
        let (coalition, s_size) = sample_random_coalition(rng_i, ncomp);
        let weight = shapley_kernel_weight(ncomp, s_size);
        for (k, &in_coal) in coalition.iter().enumerate() {
            coal_scores[k] = if in_coal {
                obs_scores[k]
            } else {
                mean_scores[k]
            };
        }
        let f_coal = model.predict_from_scores(
            coal_scores,
            if obs_z.is_empty() { None } else { Some(obs_z) },
        );
        let y_val = f_coal - f_base;
        accumulate_kernel_shap_sample(ata, atb, &coalition, weight, y_val, ncomp);
    }
}

/// Generic Kernel SHAP values for any FPC-based model.
///
/// Uses sampling-based Kernel SHAP. The values are exact for models that are linear in the scores,
/// if there are enough samples. For other models they are an approximation that does not converge to
/// the Shapley values: `base_value` plus the values of a curve is not exactly its prediction.
///
/// If the model has scalar covariates, the values of a curve explain the difference between its
/// prediction and that at the mean scores and *its own* covariates, while `base_value` is the
/// prediction at the mean covariates. Use [`generic_exact_shap_values`] for values with one base value
/// per curve that add up to the predictions. If `scalar_covariates` is `None`, the covariate terms are
/// left out everywhere.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows or its
/// column count does not match the model.
/// Returns [`FdarError::InvalidParameter`] if `n_samples` is zero or the
/// model has zero components.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` is given but does not have one
/// row per curve, or not the columns the model was fitted with.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_shap_values(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    n_samples: usize,
    seed: u64,
) -> Result<FpcShapValues, FdarError> {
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
    let ncomp = model.ncomp();
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "model has 0 components".into(),
        });
    }
    let p_scalar = scalar_covariates.map_or(0, crate::matrix::FdMatrix::ncols);
    check_prediction_covariates(model, scalar_covariates, n)?;
    let scores = model.project(data);
    let mean_scores = compute_column_means(&scores, ncomp);
    let mean_z = compute_mean_scalar(scalar_covariates, p_scalar, n);

    let base_value = model.predict_from_scores(
        &mean_scores,
        if mean_z.is_empty() {
            None
        } else {
            Some(&mean_z)
        },
    );

    let rows: Vec<Vec<f64>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            shap_row_for_obs(
                model,
                &scores,
                scalar_covariates,
                &mean_scores,
                &mean_z,
                p_scalar,
                ncomp,
                n_samples,
                seed,
                i,
            )
        })
        .collect();

    let mut values = FdMatrix::zeros(n, ncomp);
    for (i, row) in rows.iter().enumerate() {
        for (k, &v) in row.iter().enumerate() {
            values[(i, k)] = v;
        }
    }

    Ok(FpcShapValues {
        values,
        base_value,
        mean_scores,
    })
}

/// Largest number of components for [`generic_exact_shap_values`]: about 10^6 predictions per curve.
const MAX_EXACT_SHAP_COMPONENTS: usize = 20;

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

/// Weights `|S|! (ncomp - |S| - 1)! / ncomp!` of a coalition S without the component, by size.
fn shapley_weights(ncomp: usize) -> Vec<f64> {
    // 1 / (ncomp * C(ncomp - 1, s))
    let mut binomial = 1.0;
    (0..ncomp)
        .map(|s| {
            if s > 0 {
                binomial *= (ncomp - s) as f64 / s as f64;
            }
            1.0 / (ncomp as f64 * binomial)
        })
        .collect()
}

/// Predictions of all coalitions: bit `k` of the index says whether score `k` is that of the
/// curve or the mean.
fn coalition_predictions(
    model: &dyn FpcPredictor,
    obs_scores: &[f64],
    mean_scores: &[f64],
    z: Option<&[f64]>,
) -> Vec<f64> {
    let mut s = vec![0.0; obs_scores.len()];
    (0..1usize << obs_scores.len())
        .map(|mask| {
            for (k, v) in s.iter_mut().enumerate() {
                *v = if mask >> k & 1 == 1 {
                    obs_scores[k]
                } else {
                    mean_scores[k]
                };
            }
            model.predict_from_scores(&s, z)
        })
        .collect()
}

/// Shapley value of component `k` from the predictions of all coalitions.
fn shapley_value(f: &[f64], weights: &[f64], k: usize) -> f64 {
    let bit = 1usize << k;
    (0..f.len())
        .filter(|mask| mask & bit == 0)
        .map(|mask| weights[mask.count_ones() as usize] * (f[mask | bit] - f[mask]))
        .sum()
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
    let weights = shapley_weights(ncomp);

    let rows: Vec<(Vec<f64>, f64, f64)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let z = covariate_row(scalar_covariates, i);
            let f = coalition_predictions(model, &scores.row(i), &mean_scores, z.as_deref());
            let phi = (0..ncomp).map(|k| shapley_value(&f, &weights, k)).collect();
            (phi, f[0], f[f.len() - 1])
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
