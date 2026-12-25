//! PLS-based scalar-on-function regression.

use crate::error::FdarError;
use crate::linalg::check_finite_regression;
use crate::matrix::FdMatrix;
use crate::new_data::check_covariates;
use crate::regression::fdata_to_pls;

use super::{
    build_design_matrix, compute_fitted, compute_r_squared, ols_solve, PlsRegressionResult,
};

/// Fit scalar-on-function regression using PLS components.
///
/// Extracts PLS components from the functional predictor, then regresses the
/// scalar response on the PLS scores via OLS. This is useful when the predictor
/// has many correlated features, as PLS selects components that maximize
/// covariance with the response (unlike FPCA, which maximizes variance).
///
/// `intercept`, `beta_t` and `gamma` describe the same model as the scores: the fitted values are
/// `intercept + ∫ β(t) (x(t) - mean(t)) dt + z'γ`, with the mean curve and the integration weights in
/// `pls.x_means` and `pls.integration_weights`.
///
/// If the curves or the response are used up before `ncomp` components are found, the remaining
/// components are zero (see [`fdata_to_pls`]). Their coefficients are 0, and they do not count as
/// parameters in `r_squared_adj`, `residual_se`, `aic` and `bic`.
///
/// # Arguments
/// * `data` - Functional predictor matrix (n x m)
/// * `y` - Scalar response vector (length n)
/// * `argvals` - Evaluation grid points (length m)
/// * `ncomp` - Number of PLS components to extract
/// * `scalar_covariates` - Optional scalar covariates (n x p)
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` is empty or `y`, `argvals` or
/// `scalar_covariates` do not match it, and [`FdarError::InvalidParameter`] if `ncomp` is 0, a value is
/// not finite, or `argvals` is not increasing or has no valid integration weights.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::fregre_pls;
///
/// let n = 30;
/// let m = 50;
/// let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
/// let vals: Vec<f64> = (0..n).flat_map(|i| {
///     t.iter().map(move |&tj| (2.0 * std::f64::consts::PI * tj).sin() + 0.1 * i as f64)
/// }).collect();
/// let data = FdMatrix::from_column_major(vals, n, m).unwrap();
/// let y: Vec<f64> = (0..n).map(|i| 2.0 + 0.5 * i as f64).collect();
///
/// let fit = fregre_pls(&data, &y, &t, 3, None).unwrap();
/// assert!(fit.r_squared >= 0.0);
/// assert_eq!(fit.fitted_values.len(), n);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_pls(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    ncomp: usize,
    scalar_covariates: Option<&FdMatrix>,
) -> Result<PlsRegressionResult, FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "n > 0 rows, m > 0 columns".to_string(),
            actual: format!("{n} rows, {m} columns"),
        });
    }
    if y.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "y",
            expected: format!("{n} elements"),
            actual: format!("{} elements", y.len()),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m} elements"),
            actual: format!("{} elements", argvals.len()),
        });
    }
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "ncomp must be >= 1".to_string(),
        });
    }
    if let Some(sc) = scalar_covariates {
        if sc.nrows() != n {
            return Err(FdarError::InvalidDimension {
                parameter: "scalar_covariates",
                expected: format!("{n} rows"),
                actual: format!("{} rows", sc.nrows()),
            });
        }
    }

    check_finite_regression(data, y, scalar_covariates)?;

    let ncomp = ncomp.min(n).min(m);
    let pls = fdata_to_pls(data, y, ncomp, argvals)?;

    // Design matrix: [1, PLS scores, scalar covariates], without components that are zero. Scores
    // are scaled to length 1, so that the check for a singular matrix does not depend on their unit.
    let used = pls.n_used();
    let mut unit_scores = FdMatrix::zeros(n, used);
    let mut lengths = vec![0.0; used];
    for k in 0..used {
        let score = pls.scores.column(k);
        lengths[k] = score.iter().map(|t| t * t).sum::<f64>().sqrt();
        for (unit, t) in unit_scores.column_mut(k).iter_mut().zip(score) {
            *unit = t / lengths[k];
        }
    }
    let design = build_design_matrix(&unit_scores, used, scalar_covariates, n);
    let p_total = design.ncols();
    let (unit_coeffs, _hat_diag) = ols_solve(&design, y)?;

    let fitted_values = compute_fitted(&design, &unit_coeffs);
    let residuals: Vec<f64> = y
        .iter()
        .zip(&fitted_values)
        .map(|(&yi, &yh)| yi - yh)
        .collect();
    let (r_squared, r_squared_adj) = compute_r_squared(y, &residuals, p_total);

    let ss_res: f64 = residuals.iter().map(|r| r * r).sum();
    let df_resid = (n as f64 - p_total as f64).max(1.0);
    let residual_se = (ss_res / df_resid).sqrt();

    let gamma: Vec<f64> = unit_coeffs[1 + used..].to_vec();
    let mut coeffs = vec![0.0; 1 + ncomp];
    coeffs[0] = unit_coeffs[0];
    for k in 0..used {
        coeffs[1 + k] = unit_coeffs[1 + k] / lengths[k];
    }
    let beta_t = pls.coefficient_function(&coeffs[1..=used]);
    coeffs.extend_from_slice(&gamma);

    let nf = n as f64;
    let aic = nf * (ss_res / nf).ln() + 2.0 * p_total as f64;
    let bic = nf * (ss_res / nf).ln() + nf.ln() * p_total as f64;

    Ok(PlsRegressionResult {
        intercept: coeffs[0],
        beta_t,
        gamma,
        fitted_values,
        residuals,
        r_squared,
        r_squared_adj,
        ncomp,
        pls,
        coefficients: coeffs,
        residual_se,
        aic,
        bic,
    })
}

/// Predict scalar responses for new functional data using a fitted PLS regression.
///
/// # Arguments
/// * `fit` - Fitted PLS regression result
/// * `new_data` - New functional observations (n_new x m)
/// * `new_scalar` - Optional new scalar covariates (n_new x p)
///
/// The new curves must be on the grid of the fit; only the number of points is checked. For curves on
/// another grid use [`predict_with_argvals`](crate::scalar_on_function::PlsRegressionResult::predict_with_argvals).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `new_data` does not have the training grid length,
/// or if `new_scalar` is missing although the model has scalar covariates, is given although it
/// has none, or has the wrong number of rows or columns.
pub fn predict_fregre_pls(
    fit: &PlsRegressionResult,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
) -> Result<Vec<f64>, FdarError> {
    let (n_new, _m) = new_data.shape();
    let scores = fit.pls.project(new_data)?;
    let ncomp = fit.ncomp;

    check_covariates(new_scalar, n_new, fit.gamma.len(), "new_scalar")?;

    let mut predictions = vec![fit.intercept; n_new];
    for i in 0..n_new {
        for k in 0..ncomp {
            predictions[i] += scores[(i, k)] * fit.coefficients[1 + k];
        }
    }

    if let Some(sc) = new_scalar {
        let p_scalar = sc.ncols();
        for i in 0..n_new {
            for j in 0..p_scalar {
                predictions[i] += sc[(i, j)] * fit.gamma[j];
            }
        }
    }

    Ok(predictions)
}
