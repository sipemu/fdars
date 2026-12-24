use crate::error::FdarError;
use crate::explain::{
    build_stability_result, compute_vif_from_scores, subsample_rows, StabilityAnalysisResult,
    VifResult,
};
use crate::grid::{unit_grid, validate_argvals};
use crate::matrix::FdMatrix;
use crate::new_data::check_covariate_rows;
use crate::scalar_on_function::{fregre_lm_with_argvals, functional_logistic_with_argvals};
use rand::prelude::*;

use super::{FpcPredictor, TaskType};

/// Bootstrap loop for regression stability: refits `fregre_lm` on each resample.
#[allow(clippy::too_many_arguments)]
fn boot_regression(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    n_boot: usize,
    n: usize,
    rng: &mut StdRng,
    all_beta_t: &mut Vec<Vec<f64>>,
    all_coefs: &mut Vec<Vec<f64>>,
    all_abs_coefs: &mut Vec<Vec<f64>>,
    all_metrics: &mut Vec<f64>,
) {
    for _ in 0..n_boot {
        let idx: Vec<usize> = (0..n).map(|_| rng.gen_range(0..n)).collect();
        let boot_data = subsample_rows(data, &idx);
        let boot_y: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
        let boot_sc = scalar_covariates.map(|sc| subsample_rows(sc, &idx));
        if let Ok(refit) =
            fregre_lm_with_argvals(&boot_data, &boot_y, argvals, boot_sc.as_ref(), ncomp)
        {
            all_beta_t.push(refit.beta_t.clone());
            let coefs: Vec<f64> = (0..ncomp).map(|k| refit.coefficients[1 + k]).collect();
            all_abs_coefs.push(coefs.iter().map(|c| c.abs()).collect());
            all_coefs.push(coefs);
            all_metrics.push(refit.r_squared);
        }
    }
}

/// Bootstrap loop for binary-classification stability: refits `functional_logistic` on each resample.
#[allow(clippy::too_many_arguments)]
fn boot_logistic(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    n_boot: usize,
    n: usize,
    rng: &mut StdRng,
    all_beta_t: &mut Vec<Vec<f64>>,
    all_coefs: &mut Vec<Vec<f64>>,
    all_abs_coefs: &mut Vec<Vec<f64>>,
    all_metrics: &mut Vec<f64>,
) {
    for _ in 0..n_boot {
        let idx: Vec<usize> = (0..n).map(|_| rng.gen_range(0..n)).collect();
        let boot_data = subsample_rows(data, &idx);
        let boot_y: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
        let boot_sc = scalar_covariates.map(|sc| subsample_rows(sc, &idx));
        let has_both = boot_y.iter().any(|&v| v < 0.5) && boot_y.iter().any(|&v| v >= 0.5);
        if !has_both {
            continue;
        }
        if let Ok(refit) = functional_logistic_with_argvals(
            &boot_data,
            &boot_y,
            argvals,
            boot_sc.as_ref(),
            ncomp,
            25,
            1e-6,
        ) {
            all_beta_t.push(refit.beta_t.clone());
            let coefs: Vec<f64> = (0..ncomp).map(|k| refit.coefficients[1 + k]).collect();
            all_abs_coefs.push(coefs.iter().map(|c| c.abs()).collect());
            all_coefs.push(coefs);
            all_metrics.push(refit.accuracy);
        }
    }
}

/// Generic explanation stability via bootstrap resampling.
///
/// Refits the model on bootstrap samples and measures variability of
/// coefficients, β(t), and metric (R² or accuracy).
///
/// Note: This only works for regression and logistic models since it requires
/// refitting. For classification models, bootstrap refitting is not yet supported.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`; use
/// [`generic_stability_with_argvals`] for any other grid.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 4 rows,
/// zero columns, `y.len() != n`, or `scalar_covariates` does not have one row per curve.
/// Returns [`FdarError::InvalidParameter`] if `n_boot < 2`, `ncomp` is
/// zero, or `task_type` is `MulticlassClassification`.
/// Returns [`FdarError::ComputationFailed`] if not enough bootstrap refits
/// succeed.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_stability(
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    n_boot: usize,
    seed: u64,
    task_type: TaskType,
) -> Result<StabilityAnalysisResult, FdarError> {
    generic_stability_with_argvals(
        data,
        y,
        &unit_grid(data.ncols()),
        scalar_covariates,
        ncomp,
        n_boot,
        seed,
        task_type,
    )
}

/// [`generic_stability`] for curves observed on the grid `argvals`.
///
/// Every bootstrap refit uses `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`generic_stability`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`generic_stability`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_stability_with_argvals(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    n_boot: usize,
    seed: u64,
    task_type: TaskType,
) -> Result<StabilityAnalysisResult, FdarError> {
    let (n, m) = data.shape();
    if n < 4 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "n >= 4".into(),
            actual: format!("{n} rows"),
        });
    }
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "m > 0".into(),
            actual: "0 columns".into(),
        });
    }
    if n != y.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: n.to_string(),
            actual: y.len().to_string(),
        });
    }
    if n_boot < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_boot",
            message: format!("n_boot must be >= 2, got {n_boot}"),
        });
    }
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "ncomp must be > 0".into(),
        });
    }

    check_covariate_rows(scalar_covariates, n, "scalar_covariates")?;
    crate::linalg::check_finite_regression(data, y, scalar_covariates)?;
    validate_argvals(argvals, m)?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut all_beta_t: Vec<Vec<f64>> = Vec::new();
    let mut all_coefs: Vec<Vec<f64>> = Vec::new();
    let mut all_metrics: Vec<f64> = Vec::new();
    let mut all_abs_coefs: Vec<Vec<f64>> = Vec::new();

    match task_type {
        TaskType::Regression => {
            boot_regression(
                data,
                y,
                argvals,
                scalar_covariates,
                ncomp,
                n_boot,
                n,
                &mut rng,
                &mut all_beta_t,
                &mut all_coefs,
                &mut all_abs_coefs,
                &mut all_metrics,
            );
        }
        TaskType::BinaryClassification => {
            boot_logistic(
                data,
                y,
                argvals,
                scalar_covariates,
                ncomp,
                n_boot,
                n,
                &mut rng,
                &mut all_beta_t,
                &mut all_coefs,
                &mut all_abs_coefs,
                &mut all_metrics,
            );
        }
        TaskType::MulticlassClassification(_) => {
            return Err(FdarError::InvalidParameter {
                parameter: "task_type",
                message: "stability analysis not supported for multiclass".into(),
            });
        }
    }

    build_stability_result(
        &all_beta_t,
        &all_coefs,
        &all_abs_coefs,
        &all_metrics,
        m,
        ncomp,
    )
    .ok_or_else(|| FdarError::ComputationFailed {
        operation: "generic_stability",
        detail: "not enough successful bootstrap refits; try increasing n_boot or check that the model fits reliably on subsampled data".into(),
    })
}

/// Generic VIF for any FPC-based model (only depends on the scores and covariates).
///
/// `1 / (1 - R²)` for each predictor, with the R² of its regression on the other predictors and an
/// intercept, as in `vif` of the R package car.
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero rows or its
/// column count does not match the model.
/// Returns [`FdarError::InvalidDimension`] if `scalar_covariates` is given but does not have one
/// row per curve, or not the columns the model was fitted with.
/// Returns [`FdarError::ComputationFailed`] if a predictor is constant or the predictors are
/// collinear.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn generic_vif(
    model: &dyn FpcPredictor,
    data: &FdMatrix,
    scalar_covariates: Option<&FdMatrix>,
) -> Result<VifResult, FdarError> {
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
    super::check_model_covariates(model, scalar_covariates, n)?;
    let scores = model.project(data);
    compute_vif_from_scores(&scores, ncomp, scalar_covariates, n)
}
