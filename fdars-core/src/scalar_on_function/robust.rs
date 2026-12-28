use super::{
    build_design_matrix, cholesky_solve, compute_fitted, compute_r_squared, recover_beta_t,
    resolve_ncomp, validate_fregre_inputs, FregreRobustResult,
};
use crate::error::FdarError;
use crate::grid::{unit_grid, validate_argvals};
use crate::linalg::{check_finite_regression, varies};
use crate::matrix::FdMatrix;
use crate::new_data::{check_covariates, check_grid_length};
use crate::regression::fdata_to_pc;

/// Maximum number of IRLS iterations.
const MAX_ITER: usize = 100;
/// Convergence tolerance on relative coefficient change.
const CONV_TOL: f64 = 1e-6;
/// Smallest absolute residual in the L1 weights, relative to the standard deviation of the response.
const L1_EPS: f64 = 1e-6;

// ---------------------------------------------------------------------------
// Weighted least squares helper
// ---------------------------------------------------------------------------

/// Compute X'WX (symmetric, p×p stored flat row-major).
fn compute_xtwx(x: &FdMatrix, w: &[f64]) -> Vec<f64> {
    let (n, p) = x.shape();
    let mut xtwx = vec![0.0; p * p];
    for k in 0..p {
        for j in k..p {
            let mut s = 0.0;
            for i in 0..n {
                s += w[i] * x[(i, k)] * x[(i, j)];
            }
            xtwx[k * p + j] = s;
            xtwx[j * p + k] = s;
        }
    }
    xtwx
}

/// Compute X'Wy (length p).
fn compute_xtwy(x: &FdMatrix, y: &[f64], w: &[f64]) -> Vec<f64> {
    let (n, p) = x.shape();
    (0..p)
        .map(|k| {
            let mut s = 0.0;
            for i in 0..n {
                s += w[i] * x[(i, k)] * y[i];
            }
            s
        })
        .collect()
}

/// Solve weighted least squares: min Σ w_i (y_i - x_i'β)² via normal equations.
fn wls_solve(x: &FdMatrix, y: &[f64], w: &[f64]) -> Result<Vec<f64>, FdarError> {
    let p = x.ncols();
    let xtwx = compute_xtwx(x, w);
    let xtwy = compute_xtwy(x, y, w);
    cholesky_solve(&xtwx, &xtwy, p)
}

/// Solve unweighted OLS via Cholesky (for initialization).
fn ols_init(x: &FdMatrix, y: &[f64]) -> Result<Vec<f64>, FdarError> {
    let n = x.nrows();
    let w = vec![1.0; n];
    wls_solve(x, y, &w)
}

/// Relative change in the coefficients: ||β_new - β_old|| / (||β_old|| + ε), each coefficient times the
/// size of its column, so that all of them are in the units of the response.
///
/// `y_size` is the size of the response.
fn relative_change(beta_new: &[f64], beta_old: &[f64], sizes: &[f64], y_size: f64) -> f64 {
    let norm = |terms: &mut dyn Iterator<Item = f64>| terms.map(|v| v * v).sum::<f64>().sqrt();
    let mut changes = beta_new
        .iter()
        .zip(beta_old)
        .zip(sizes)
        .map(|((a, b), size)| (a - b) * size);
    let mut old = beta_old.iter().zip(sizes).map(|(b, size)| b * size);
    norm(&mut changes) / (norm(&mut old) + 1e-12 * y_size)
}

/// Root mean square, or 1 if all values are 0.
fn size(values: &[f64]) -> f64 {
    let mean_square = values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64;
    if mean_square > 0.0 {
        mean_square.sqrt()
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------
// L1 (Least Absolute Deviations) regression
// ---------------------------------------------------------------------------

/// L1 (median) functional regression via FPCA + IRLS.
///
/// Uses iteratively reweighted least squares to minimise
/// `Σ|y_i - x_i'β|` instead of `Σ(y_i - x_i'β)²`.
/// More robust to outliers than OLS. The minimum is approximate; [`fregre_quantile`](super::fregre_quantile) with
/// the level 0.5 finds the exact one.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`. On another domain
/// `beta_t` is off by the length of the domain, and on a non-uniform grid the
/// components differ too; use [`fregre_l1_with_argvals`] there.
///
/// # Arguments
/// * `data` - Functional predictor matrix (n × m)
/// * `y` - Scalar response vector (length n)
/// * `scalar_covariates` - Optional scalar covariates matrix (n × p)
/// * `ncomp` - Number of FPC components (if 0, selected by GCV)
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows,
/// zero columns, `y.len() != n`, or `scalar_covariates` row count differs from `n`.
/// Returns [`FdarError::InvalidParameter`] if `data`, `y` or `scalar_covariates` has NaN or infinite
/// values.
/// Returns [`FdarError::InvalidParameter`] if auto-selected `ncomp` via CV fails.
/// Returns [`FdarError::ComputationFailed`] if FPCA fails or the normal equations
/// are singular.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::fregre_l1;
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
/// let fit = fregre_l1(&data, &y, None, 3).unwrap();
/// assert_eq!(fit.fitted_values.len(), 20);
/// assert_eq!(fit.beta_t.len(), 30);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_l1(
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<FregreRobustResult, FdarError> {
    fregre_l1_with_argvals(data, y, &unit_grid(data.ncols()), scalar_covariates, ncomp)
}

/// [`fregre_l1`] for curves observed on the grid `argvals`.
///
/// The FPCA, the choice of `ncomp` (if 0) and `beta_t` use the inner product `∫ f(t) g(t) dt`
/// over `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fregre_l1`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fregre_l1`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_l1_with_argvals(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
) -> Result<FregreRobustResult, FdarError> {
    fregre_robust_irls(data, y, argvals, scalar_covariates, ncomp, RobustType::L1)
}

// ---------------------------------------------------------------------------
// Huber M-estimation
// ---------------------------------------------------------------------------

/// Huber M-estimation functional regression via FPCA + IRLS.
///
/// Uses the Huber loss: `L(r) = r²/2` for `|r| ≤ k`, `k|r| - k²/2` for `|r| > k`.
/// Combines the efficiency of OLS for small residuals with the robustness of L1
/// for large residuals.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`. On another domain
/// `beta_t` is off by the length of the domain, and on a non-uniform grid the
/// components differ too; use [`fregre_huber_with_argvals`] there.
///
/// # Arguments
/// * `data` - Functional predictor matrix (n × m)
/// * `y` - Scalar response vector (length n)
/// * `scalar_covariates` - Optional scalar covariates matrix (n × p)
/// * `ncomp` - Number of FPC components (if 0, selected by GCV)
/// * `k` - Residual, in the units of `y`, beyond which an observation is downweighted. It is not
///   multiplied by a scale estimate: for 95% efficiency under Gaussian errors use 1.345 times the
///   standard deviation of the errors
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has fewer than 3 rows,
/// zero columns, `y.len() != n`, or `scalar_covariates` row count differs from `n`.
/// Returns [`FdarError::InvalidParameter`] if `data`, `y` or `scalar_covariates` has NaN or infinite
/// values.
/// Returns [`FdarError::InvalidParameter`] if `k <= 0`, `k` is NaN, or auto-selected `ncomp`
/// via CV fails.
/// Returns [`FdarError::ComputationFailed`] if FPCA fails or the normal equations
/// are singular.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::fregre_huber;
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
/// let fit = fregre_huber(&data, &y, None, 3, 1.345).unwrap();
/// assert_eq!(fit.fitted_values.len(), 20);
/// assert!(fit.converged);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_huber(
    data: &FdMatrix,
    y: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    k: f64,
) -> Result<FregreRobustResult, FdarError> {
    fregre_huber_with_argvals(
        data,
        y,
        &unit_grid(data.ncols()),
        scalar_covariates,
        ncomp,
        k,
    )
}

/// [`fregre_huber`] for curves observed on the grid `argvals`.
///
/// The FPCA, the choice of `ncomp` (if 0) and `beta_t` use the inner product `∫ f(t) g(t) dt`
/// over `argvals`.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fregre_huber`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fregre_huber`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_huber_with_argvals(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    k: f64,
) -> Result<FregreRobustResult, FdarError> {
    if k.is_nan() || k <= 0.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: format!("Huber tuning constant must be positive, got {k}"),
        });
    }
    fregre_robust_irls(
        data,
        y,
        argvals,
        scalar_covariates,
        ncomp,
        RobustType::Huber(k),
    )
}

// ---------------------------------------------------------------------------
// Unified IRLS engine
// ---------------------------------------------------------------------------

/// Internal enum to select the robust weight function.
enum RobustType {
    L1,
    Huber(f64),
}

/// Compute IRLS weights from residuals.
///
/// `l1_floor` is the smallest absolute residual of [`RobustType::L1`].
fn compute_weights(residuals: &[f64], robust_type: &RobustType, l1_floor: f64) -> Vec<f64> {
    match robust_type {
        RobustType::L1 => residuals
            .iter()
            .map(|&r| 1.0 / r.abs().max(l1_floor))
            .collect(),
        RobustType::Huber(k) => residuals
            .iter()
            .map(|&r| {
                let abs_r = r.abs();
                if abs_r <= *k {
                    1.0
                } else {
                    *k / abs_r
                }
            })
            .collect(),
    }
}

/// Unified IRLS implementation for L1 and Huber robust regression.
fn fregre_robust_irls(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    robust_type: RobustType,
) -> Result<FregreRobustResult, FdarError> {
    let (n, m) = data.shape();
    validate_fregre_inputs(n, m, y, scalar_covariates)?;
    check_finite_regression(data, y, scalar_covariates)?;
    validate_argvals(argvals, m)?;

    let ncomp = resolve_ncomp(ncomp, data, y, argvals, scalar_covariates, n, m)?;

    // Step 1: FPCA
    let fpca = fdata_to_pc(data, ncomp, argvals)?;

    // Step 2: Build design matrix [1, scores, scalar_covariates]
    let mut design = build_design_matrix(&fpca.scores, ncomp, scalar_covariates, n);
    super::clear_rounding_scores(&mut design, 1, &fpca, ncomp);
    let p_total = design.ncols();

    // Step 3: Initialize with OLS solution
    let mut coeffs = ols_init(&design, y)?;

    // Step 4: IRLS loop
    let y_mean = y.iter().sum::<f64>() / n as f64;
    let y_size = size(y);
    let y_centered: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
    let y_ss: f64 = y_centered.iter().map(|v| v * v).sum();
    let l1_floor = L1_EPS
        * if varies(y_ss, n as f64 * y_size * y_size) {
            size(&y_centered)
        } else {
            y_size
        };
    let sizes: Vec<f64> = (0..p_total).map(|j| size(design.column(j))).collect();
    let mut iterations = 0;
    let mut converged = false;
    let mut weights = vec![1.0; n];

    for iter in 0..MAX_ITER {
        // Compute residuals
        let fitted = compute_fitted(&design, &coeffs);
        let residuals: Vec<f64> = y.iter().zip(&fitted).map(|(&yi, &yh)| yi - yh).collect();

        // Compute weights
        weights = compute_weights(&residuals, &robust_type, l1_floor);

        // Solve weighted least squares
        let new_coeffs = wls_solve(&design, y, &weights)?;

        // Check convergence
        let rel_change = relative_change(&new_coeffs, &coeffs, &sizes, y_size);
        coeffs = new_coeffs;
        iterations = iter + 1;

        if rel_change < CONV_TOL {
            converged = true;
            break;
        }
    }

    // Step 5: Compute final fitted values and residuals
    let fitted_values = compute_fitted(&design, &coeffs);
    let residuals: Vec<f64> = y
        .iter()
        .zip(&fitted_values)
        .map(|(&yi, &yh)| yi - yh)
        .collect();

    // Recompute final weights from final residuals
    weights = compute_weights(&residuals, &robust_type, l1_floor);

    let (r_squared, _) = compute_r_squared(y, &residuals, p_total);

    // Recover β(t) from FPC coefficients
    let beta_t = recover_beta_t(&coeffs[1..=ncomp], &fpca.rotation, m);

    Ok(FregreRobustResult {
        intercept: coeffs[0],
        beta_t,
        fitted_values,
        residuals,
        coefficients: coeffs,
        ncomp,
        fpca,
        iterations,
        converged,
        weights,
        r_squared,
    })
}

// ---------------------------------------------------------------------------
// Prediction
// ---------------------------------------------------------------------------

/// Predict new responses using a fitted robust functional regression model.
///
/// Projects `new_data` onto the FPCA basis stored in `fit`, then applies
/// the estimated coefficients.
///
/// # Arguments
/// * `fit` - A fitted [`FregreRobustResult`]
/// * `new_data` - New functional predictor matrix (n_new × m)
/// * `new_scalar` - Optional new scalar covariates (n_new × p)
///
/// The new curves must be on the grid of the fit; only the number of points is checked. For curves on
/// another grid use [`predict_with_argvals`](crate::scalar_on_function::FregreRobustResult::predict_with_argvals).
///
/// # Invalid input
///
/// If `new_data` does not have the training grid length, or `new_scalar` does not have the shape
/// the model was fitted with (missing, extra, or a wrong number of rows or columns), every
/// prediction is NaN. Use [`try_predict_fregre_robust`] to get an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{fregre_l1, predict_fregre_robust};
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
/// let fit = fregre_l1(&data, &y, None, 3).unwrap();
/// let preds = predict_fregre_robust(&fit, &data, None);
/// assert_eq!(preds.len(), 20);
/// ```
pub fn predict_fregre_robust(
    fit: &FregreRobustResult,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
) -> Vec<f64> {
    try_predict_fregre_robust(fit, new_data, new_scalar)
        .unwrap_or_else(|_| vec![f64::NAN; new_data.nrows()])
}

/// Fallible counterpart of [`predict_fregre_robust`].
///
/// On valid input it returns exactly the same predictions as [`predict_fregre_robust`] (bit for bit).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `new_data` does not have the training grid length,
/// or if `new_scalar` is missing although the model has scalar covariates, is given although it
/// has none, or has the wrong number of rows or columns.
#[must_use = "prediction result should not be discarded"]
pub fn try_predict_fregre_robust(
    fit: &FregreRobustResult,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
) -> Result<Vec<f64>, FdarError> {
    let (n_new, m) = new_data.shape();
    let ncomp = fit.ncomp;
    let p_scalar = fit.coefficients.len() - 1 - ncomp;
    check_grid_length(new_data, fit.fpca.mean.len(), "new_data")?;
    check_covariates(new_scalar, n_new, p_scalar, "new_scalar")?;

    let mut predictions = vec![0.0; n_new];
    for i in 0..n_new {
        let mut yhat = fit.intercept;
        // Project onto FPC basis: ξ_k = Σ_j (x(t_j) - μ(t_j)) · φ_k(t_j) · w_j
        for k in 0..ncomp {
            let mut s = 0.0;
            for j in 0..m {
                s += (new_data[(i, j)] - fit.fpca.mean[j])
                    * fit.fpca.rotation[(j, k)]
                    * fit.fpca.weights[j];
            }
            yhat += fit.coefficients[1 + k] * s;
        }
        // Add scalar covariates
        if let Some(sc) = new_scalar {
            for j in 0..p_scalar {
                yhat += fit.coefficients[1 + ncomp + j] * sc[(i, j)];
            }
        }
        predictions[i] = yhat;
    }
    Ok(predictions)
}
