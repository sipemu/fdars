use crate::error::FdarError;
use crate::explain::{
    compute_column_means, compute_domain_selection, mean_absolute_column, DomainSelectionResult,
    FunctionalSaliencyResult,
};
use crate::matrix::FdMatrix;

use super::shap::generic_shap_values;
use super::FpcPredictor;

/// Generic functional saliency maps via SHAP-weighted rotation.
///
/// Lifts FPC-level attributions to the function domain: the saliency of curve `i` at grid point `j`
/// is `sum_k shap[(i, k)] * rotation[(j, k)]`, with the values of [`generic_shap_values`]. It has the
/// sign of the contribution to the prediction, also for nonlinear models, and is exact if
/// `n_samples >= 2^ncomp`.
///
/// For a linear model this is [`functional_saliency`](crate::explain::functional_saliency). For a
/// logistic model it is not
/// [`functional_saliency_logistic`](crate::explain::functional_saliency_logistic), which is the gradient
/// of the probability.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows or its
/// column count does not match the model.
/// Returns [`FdarError::InvalidParameter`] if the model has zero components
/// or `n_samples` is zero (propagated from [`generic_shap_values`]).
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` is given but does not have one
/// row per curve, or not the columns the model was fitted with.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_saliency(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    n_samples: usize,
    seed: u64,
) -> Result<FunctionalSaliencyResult, FdarError> {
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
    let ncomp = model.ncomp();
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "model has 0 components".into(),
        });
    }

    let shap = generic_shap_values(model, data, scalar_covariates, n_samples, seed)?;
    let rotation = model.fpca_rotation();
    let mut saliency_map = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            saliency_map[(i, j)] = (0..ncomp)
                .map(|k| shap.values[(i, k)] * rotation[(j, k)])
                .sum();
        }
    }
    let mean_absolute_saliency = mean_absolute_column(&saliency_map, n, m);

    Ok(FunctionalSaliencyResult {
        saliency_map,
        mean_absolute_saliency,
    })
}

/// Generic domain selection using SHAP-based functional importance.
///
/// Computes pointwise importance from the model's effective β(t) reconstruction
/// via SHAP weights, then finds important intervals via sliding window.
///
/// The effective β(t) is `sum_k w_k * rotation[(t, k)]`. The size of `w_k` is the mean absolute SHAP value
/// of component `k` per mean absolute deviation of its score. Its sign says whether the SHAP values
/// increase or decrease with the score over the given curves (that of `sum_i shap[(i, k)] * (score_i_k -
/// mean_k)`). For a linear model `w_k` is the coefficient, and the result is that of
/// [`domain_selection`](crate::explain::domain_selection). For a component whose effect changes its
/// direction, such as a quadratic one, the sign is that of the overall trend and says little, but the
/// component keeps its size.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows or its
/// column count does not match the model.
/// Returns [`FdarError::InvalidParameter`] if the model has zero components
/// or `n_samples` is zero (propagated from [`generic_shap_values`]).
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` is given but does not have one
/// row per curve, or not the columns the model was fitted with.
/// Returns [`FdarError::ComputationFailed`] if the domain selection
/// computation fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_domain_selection(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
    window_width: usize,
    threshold: f64,
    n_samples: usize,
    seed: u64,
) -> Result<DomainSelectionResult, FdarError> {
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
    let ncomp = model.ncomp();
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "model has 0 components".into(),
        });
    }

    // Reconstruct effective β(t) = Σ_k w_k × φ_k(t) using SHAP-derived weights
    let shap = generic_shap_values(model, data, scalar_covariates, n_samples, seed)?;
    let scores = model.project(data);
    let mean_scores = compute_column_means(&scores, ncomp);

    let effective_weights: Vec<f64> = (0..ncomp)
        .map(|k| effective_weight(shap.values.column(k), scores.column(k), mean_scores[k]))
        .collect();

    // Reconstruct β(t) = Σ_k w_k × φ_k(t)
    let rotation = model.fpca_rotation();
    let mut beta_t = vec![0.0; m];
    for j in 0..m {
        for k in 0..ncomp {
            beta_t[j] += effective_weights[k] * rotation[(j, k)];
        }
    }

    compute_domain_selection(&beta_t, model.argvals(), window_width, threshold).ok_or_else(|| {
        FdarError::ComputationFailed {
            operation: "generic_domain_selection",
            detail: "domain selection failed; the effective beta curve may be near-zero — check that the model has predictive signal".into(),
        }
    })
}

/// Mean absolute SHAP value per mean absolute deviation of the score, with the sign of their
/// association. This is the coefficient of a linear model.
fn effective_weight(shap: &[f64], scores: &[f64], mean_score: f64) -> f64 {
    let (mut sum_shap, mut sum_score_dev, mut association) = (0.0, 0.0, 0.0);
    for (phi, s) in shap.iter().zip(scores) {
        let dev = s - mean_score;
        sum_shap += phi.abs();
        sum_score_dev += dev.abs();
        association += phi * dev;
    }
    if sum_score_dev <= 1e-15 {
        0.0
    } else if association < 0.0 {
        -sum_shap / sum_score_dev
    } else {
        sum_shap / sum_score_dev
    }
}
