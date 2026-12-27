//! Elastic scalar-on-function regression.

use crate::alignment::{dp_alignment_core, reparameterize_curve_unchecked};
use crate::basis::bspline_basis;
use crate::grid::{fpca_weights, validate_argvals};
use crate::linalg::{check_finite, check_finite_input, svd_checked};
use crate::matrix::FdMatrix;
use crate::smooth_basis::bspline_penalty_matrix;
use crate::utility::check_finite_value;
use nalgebra::{DMatrix, DVector};

use super::{
    align_new_curves, apply_warps_to_srsfs, beta_converged, init_identity_warps,
    srsf_fitted_values, ElasticConfig,
};

use crate::alignment::srsf_transform;

/// Result of elastic scalar-on-function regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ElasticRegressionResult {
    /// Intercept.
    pub alpha: f64,
    /// Regression function β(t), length m.
    pub beta: Vec<f64>,
    /// Fitted values, length n.
    pub fitted_values: Vec<f64>,
    /// Residuals, length n.
    pub residuals: Vec<f64>,
    /// Residual sum of squares.
    pub sse: f64,
    /// Coefficient of determination.
    pub r_squared: f64,
    /// Final warping functions (n × m).
    pub gammas: FdMatrix,
    /// Aligned SRSFs (n × m).
    pub aligned_srsfs: FdMatrix,
    /// Number of iterations used.
    pub n_iter: usize,
    /// SRSFs of the unaligned training curves (n × m). Predictions use them to find the training curve
    /// closest to a new one. `None` in a result saved by a version without this field: predictions
    /// then fail (`try_*`) or give NaN, and the model has to be fitted again.
    pub training_srsfs: Option<FdMatrix>,
    /// Evaluation points of the fit (length m).
    pub argvals: Vec<f64>,
}

/// Alternating alignment + penalized regression for scalar-on-function.
///
/// Iterates:
/// 1. Align SRSFs by current warps
/// 2. Build basis inner products Φ\[i,j\] = ∫ q_aligned_i · B_j dt
/// 3. Penalized OLS for β
/// 4. Find optimal warps via `regression_warp`
/// 5. Check convergence
///
/// Step 4 uses the responses: each curve is warped so that its fitted value is its response, if a warp
/// can do that. The residuals are therefore close to 0 for most data and say little about the error
/// for new curves. The warps are not centred: that would change the fitted values unless β moved along,
/// which costs accuracy on a grid.
///
/// # Arguments
/// * `data` — Functional data (n × m)
/// * `y` — Scalar responses (length n)
/// * `argvals` — Evaluation points (length m)
/// * `ncomp_beta` — Number of B-spline basis functions for β
/// * `lambda` — Roughness penalty on β. Its effect depends on the unit of time: on a domain that is `c`
///   times as long, the same `lambda` smooths `c⁴` times less. With `lambda = 0` the unit does not matter.
/// * `max_iter` — Maximum iterations (default: 20)
/// * `tol` — Convergence tolerance (default: 1e-4)
///
/// # Errors
///
/// Returns [`crate::FdarError::InvalidDimension`] if `n < 2`, `m < 2`,
/// `y.len() != n`, `argvals.len() != m`, or `ncomp_beta < 2`.
/// Returns [`crate::FdarError::InvalidParameter`] if `data`, `y` or `argvals` have NaN
/// or infinite values, `argvals` is not strictly increasing or `lambda` is not finite.
/// Returns [`crate::FdarError::ComputationFailed`] if a regression iteration fails
/// to converge (e.g., singular penalized system).
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_regression(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    ncomp_beta: usize,
    lambda: f64,
    max_iter: usize,
    tol: f64,
) -> Result<ElasticRegressionResult, crate::FdarError> {
    let (n, m) = data.shape();
    if n < 2 || m < 2 || y.len() != n || argvals.len() != m || ncomp_beta < 2 {
        return Err(crate::FdarError::InvalidDimension {
            parameter: "data/y/argvals",
            expected: "n >= 2, m >= 2, y.len() == n, argvals.len() == m, ncomp_beta >= 2"
                .to_string(),
            actual: format!(
                "n={}, m={}, y.len()={}, argvals.len()={}, ncomp_beta={}",
                n,
                m,
                y.len(),
                argvals.len(),
                ncomp_beta
            ),
        });
    }

    check_finite_input(data.as_slice(), "data")?;
    check_finite_input(y, "y")?;
    validate_argvals(argvals, m)?;
    check_finite_value(lambda, "lambda")?;

    let weights = fpca_weights(argvals);
    let q_all = srsf_transform(data, argvals);

    let (b_mat, r_trimmed, actual_nbasis) = build_basis_and_penalty(argvals, ncomp_beta, m);

    // The fit runs on y times a power of 2, which changes no bit of a result and makes the limits of
    // this function and of the alignment relative to y. `unit` is then between 1 and 2.
    let unit = response_unit(y);
    let to_y = 2.0_f64.powi(unit.log2().floor() as i32);
    let unit = unit / to_y;
    let y_fit: Vec<f64> = y.iter().map(|v| v / to_y).collect();

    let mut gammas = init_identity_warps(n, argvals);
    let y_mean: f64 = y_fit.iter().sum::<f64>() / n as f64;
    let mut beta = vec![0.0; m];
    let mut alpha = y_mean;
    let mut n_iter = 0;

    for iter in 0..max_iter {
        n_iter = iter + 1;

        let (beta_new, alpha_new) = regression_iteration_step(
            &q_all,
            &gammas,
            argvals,
            &b_mat,
            &r_trimmed,
            &weights,
            &y_fit,
            alpha,
            lambda,
            n,
            m,
            actual_nbasis,
        )
        .ok_or_else(|| crate::FdarError::ComputationFailed {
            operation: "regression_iteration",
            detail: format!(
                "iteration {} failed; try increasing lambda or reducing nbasis",
                iter + 1
            ),
        })?;

        if beta_converged(&beta_new, &beta, tol) && iter > 0 {
            beta = beta_new;
            alpha = alpha_new;
            break;
        }

        beta = beta_new;
        alpha = alpha_new;

        update_regression_warps(
            &mut gammas,
            &q_all,
            &beta,
            argvals,
            alpha,
            &y_fit,
            lambda * 0.01,
            unit,
        );
    }

    alpha *= to_y;
    beta.iter_mut().for_each(|b| *b *= to_y);

    // Final fitted values
    let aligned_srsfs = apply_warps_to_srsfs(&q_all, &gammas, argvals);
    let fitted_values = srsf_fitted_values(&aligned_srsfs, &beta, &weights, alpha);
    let (residuals, sse, r_squared) =
        compute_regression_residuals(y, &fitted_values, y_mean * to_y);

    Ok(ElasticRegressionResult {
        alpha,
        beta,
        fitted_values,
        residuals,
        sse,
        r_squared,
        gammas,
        aligned_srsfs,
        n_iter,
        training_srsfs: Some(q_all),
        argvals: argvals.to_vec(),
    })
}

/// Elastic scalar-on-function regression using a configuration struct.
///
/// Equivalent to [`elastic_regression`] but bundles method parameters in [`ElasticConfig`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_regression_with_config(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    config: &ElasticConfig,
) -> Result<ElasticRegressionResult, crate::FdarError> {
    elastic_regression(
        data,
        y,
        argvals,
        config.ncomp_beta,
        config.lambda,
        config.max_iter,
        config.tol,
    )
}

/// Predict new responses using a fitted elastic regression model.
///
/// Transforms new curves to SRSFs, gives each the warp of the training curve with the closest SRSF, as
/// `elastic.prediction` of fdasrvf does, then applies the fitted regression coefficients. The
/// predictions for the training curves are the fitted values, unless identical curves have different
/// responses.
///
/// # Arguments
/// * `fit` — A fitted [`ElasticRegressionResult`]
/// * `new_data` — New functional data (n_new × m)
/// * `argvals` — Evaluation points (length m), same grid used for fitting
///
/// `argvals` must be the grid of the fit. Only its length is checked: another grid with as many points
/// gives wrong results. Move curves on another grid to that of the fit with
/// [`FitGrid::curves_on_fit_grid`](crate::fit_grid::FitGrid::curves_on_fit_grid).
///
/// # Invalid input
///
/// If `new_data` or `argvals` does not have the training grid length, or `argvals` is not finite and
/// strictly increasing, every prediction is NaN.
/// The same holds if `fit` has no [`training_srsfs`](ElasticRegressionResult::training_srsfs).
/// Use [`try_predict_elastic_regression`] to get an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::elastic_regression::{elastic_regression, predict_elastic_regression};
/// use fdars_core::matrix::FdMatrix;
///
/// // One peak whose height is the response and whose position is random.
/// let t: Vec<f64> = (0..31).map(|j| j as f64 / 30.0).collect();
/// let mut x = FdMatrix::zeros(12, 31);
/// let y: Vec<f64> = (0..12).map(|i| 1.0 + (i % 4) as f64).collect();
/// for i in 0..12 {
///     let centre = 0.5 + 0.1 * (2.0 * i as f64).sin();
///     for j in 0..31 {
///         x[(i, j)] = y[i] * (-50.0 * (t[j] - centre).powi(2)).exp();
///     }
/// }
/// let fit = elastic_regression(&x, &y, &t, 8, 0.01, 5, 1e-4).unwrap();
///
/// // The training curves are their own nearest curves, so they get back their fitted values.
/// let p = predict_elastic_regression(&fit, &x, &t);
/// assert!(p.iter().zip(&fit.fitted_values).all(|(a, b)| (a - b).abs() < 1e-10));
/// ```
pub fn predict_elastic_regression(
    fit: &ElasticRegressionResult,
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Vec<f64> {
    try_predict_elastic_regression(fit, new_data, argvals)
        .unwrap_or_else(|_| vec![f64::NAN; new_data.nrows()])
}

/// Fallible counterpart of [`predict_elastic_regression`].
///
/// On valid input it returns exactly the same predictions as [`predict_elastic_regression`] (bit for bit).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`](crate::FdarError::InvalidDimension) if `new_data` or
/// `argvals` does not have the training grid length, and
/// [`FdarError::InvalidParameter`](crate::FdarError::InvalidParameter) if `argvals` is not finite and
/// strictly increasing or `fit` has no
/// [`training_srsfs`](ElasticRegressionResult::training_srsfs).
#[must_use = "prediction result should not be discarded"]
pub fn try_predict_elastic_regression(
    fit: &ElasticRegressionResult,
    new_data: &FdMatrix,
    argvals: &[f64],
) -> Result<Vec<f64>, crate::FdarError> {
    let q = align_new_curves(fit.training_srsfs.as_ref(), &fit.gammas, new_data, argvals)?;
    let weights = fpca_weights(argvals);
    Ok(srsf_fitted_values(&q, &fit.beta, &weights, fit.alpha))
}

impl ElasticRegressionResult {
    /// Predict responses for new data. Delegates to [`predict_elastic_regression`].
    pub fn predict(&self, new_data: &FdMatrix, argvals: &[f64]) -> Vec<f64> {
        predict_elastic_regression(self, new_data, argvals)
    }

    /// Fallible counterpart of [`predict`](Self::predict). Delegates to
    /// [`try_predict_elastic_regression`].
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`](crate::FdarError::InvalidDimension) if `new_data`
    /// or `argvals` does not have the training grid length, and
    /// [`FdarError::InvalidParameter`](crate::FdarError::InvalidParameter) if `argvals` is not finite
    /// and strictly increasing or there are no [`training_srsfs`](Self::training_srsfs).
    pub fn try_predict(
        &self,
        new_data: &FdMatrix,
        argvals: &[f64],
    ) -> Result<Vec<f64>, crate::FdarError> {
        try_predict_elastic_regression(self, new_data, argvals)
    }
}

// ─── Internal helpers ───────────────────────────────────────────────────────

/// Range of the responses; for responses that are equal up to rounding their size, and 1 if all are 0.
fn response_unit(y: &[f64]) -> f64 {
    let largest = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let smallest = y.iter().copied().fold(f64::INFINITY, f64::min);
    let size = largest.abs().max(smallest.abs());
    let range = (largest / 2.0 - smallest / 2.0) * 2.0;
    if range > 1e-12 * size && range.is_finite() {
        range
    } else if size > 0.0 {
        size
    } else {
        1.0
    }
}

/// Find optimal warp for a single curve in elastic regression.
///
/// Aligns q_i to both +β and -β via DP, then binary searches between the
/// two extreme warps to find the one giving predicted y closest to actual. `unit` is the size that the
/// tolerances for y are relative to.
fn regression_warp(
    q_i: &[f64],
    beta: &[f64],
    argvals: &[f64],
    alpha: f64,
    y_i: f64,
    lambda: f64,
    unit: f64,
) -> Vec<f64> {
    let weights = fpca_weights(argvals);

    // Align to +β
    let gam_pos = dp_alignment_core(beta, q_i, argvals, lambda);

    // Align to -β
    let neg_beta: Vec<f64> = beta.iter().map(|&b| -b).collect();
    let gam_neg = dp_alignment_core(&neg_beta, q_i, argvals, lambda);

    // Compute predicted y for each extreme
    let y_pos = compute_predicted_y(q_i, beta, &gam_pos, argvals, alpha, &weights);
    let y_neg = compute_predicted_y(q_i, beta, &gam_neg, argvals, alpha, &weights);

    // If already close enough, return the nearest extreme
    if let Some(gam) = check_extreme_warps(&gam_pos, &gam_neg, y_pos, y_neg, y_i, unit) {
        return gam;
    }

    // Binary search between the two warps
    let (gam_lo, gam_hi) = order_warps_by_prediction(gam_pos, gam_neg, y_pos, y_neg);
    binary_search_warps(
        gam_lo, gam_hi, q_i, beta, argvals, alpha, y_i, &weights, unit,
    )
}

/// Compute predicted y for a warped curve.
fn compute_predicted_y(
    q_i: &[f64],
    beta: &[f64],
    gam: &[f64],
    argvals: &[f64],
    alpha: f64,
    weights: &[f64],
) -> f64 {
    let m = argvals.len();
    let q_warped = reparameterize_curve_unchecked(q_i, argvals, gam);
    let gam_deriv = crate::warp_grid::gradient_on_grid(gam, argvals);

    let mut y_hat = alpha;
    for j in 0..m {
        let q_aligned_j = q_warped[j] * gam_deriv[j].max(0.0).sqrt();
        y_hat += q_aligned_j * beta[j] * weights[j];
    }
    y_hat
}

/// Build B-spline basis matrix and roughness penalty for β representation.
fn build_basis_and_penalty(
    argvals: &[f64],
    ncomp_beta: usize,
    m: usize,
) -> (DMatrix<f64>, DMatrix<f64>, usize) {
    let nknots = ncomp_beta.saturating_sub(4).max(2);
    let basis_flat = bspline_basis(argvals, nknots, 4);
    let actual_nbasis = basis_flat.len() / m;
    let b_mat = DMatrix::from_column_slice(m, actual_nbasis, &basis_flat);

    let penalty_flat = bspline_penalty_matrix(argvals, ncomp_beta, 4, 2);
    let penalty_k = (penalty_flat.len() as f64).sqrt() as usize;
    let r_mat = DMatrix::from_column_slice(penalty_k, penalty_k, &penalty_flat);
    let r_trimmed = trim_penalty_to_basis(&r_mat, penalty_k, actual_nbasis);

    (b_mat, r_trimmed, actual_nbasis)
}

/// Trim or pad penalty matrix to match actual basis dimension.
fn trim_penalty_to_basis(
    r_mat: &DMatrix<f64>,
    penalty_k: usize,
    actual_nbasis: usize,
) -> DMatrix<f64> {
    if penalty_k >= actual_nbasis {
        r_mat
            .view((0, 0), (actual_nbasis, actual_nbasis))
            .into_owned()
    } else {
        let mut r = DMatrix::zeros(actual_nbasis, actual_nbasis);
        let dim = penalty_k.min(actual_nbasis);
        for i in 0..dim {
            for j in 0..dim {
                r[(i, j)] = r_mat[(i, j)];
            }
        }
        r
    }
}

/// Build design matrix Φ[i,k] = ∫ q_aligned_i · B_k · w dt.
fn build_phi_matrix(
    q_aligned: &FdMatrix,
    b_mat: &DMatrix<f64>,
    weights: &[f64],
    n: usize,
    m: usize,
    actual_nbasis: usize,
) -> DMatrix<f64> {
    let mut phi = DMatrix::zeros(n, actual_nbasis);
    for i in 0..n {
        for k in 0..actual_nbasis {
            let mut val = 0.0;
            for j in 0..m {
                val += q_aligned[(i, j)] * b_mat[(j, k)] * weights[j];
            }
            phi[(i, k)] = val;
        }
    }
    phi
}

/// Solve penalized OLS: (Φ'Φ + λR)c = Φ'y. `None` if the system is not finite
/// (checked before the Cholesky step, which accepts `+Inf`) or cannot be solved.
///
/// The limit below which a singular value counts as 0 is relative to the trace of Φ'Φ, which is
/// proportional to the length of the domain and to the size of the curves. With a fixed limit,
/// directions that belong to the fit were lost for short domains or small curves. The penalty does not
/// count: a large λ must not remove the directions that it leaves free.
pub(super) fn solve_penalized_ols(
    phi: &DMatrix<f64>,
    r_trimmed: &DMatrix<f64>,
    y_centered: &[f64],
    lambda: f64,
) -> Option<Vec<f64>> {
    let y_vec = DVector::from_vec(y_centered.to_vec());
    let phi_t_phi = phi.transpose() * phi;
    let system = &phi_t_phi + lambda * r_trimmed;
    check_finite(system.as_slice(), system.nrows(), "penalized OLS").ok()?;
    let rhs = phi.transpose() * &y_vec;
    let coefs = if let Some(chol) = system.clone().cholesky() {
        chol.solve(&rhs)
    } else {
        let svd = svd_checked(system, true, true, "penalized OLS SVD").ok()?;
        svd.solve(&rhs, 1e-11 * phi_t_phi.trace()).ok()?
    };
    Some(coefs.iter().copied().collect())
}

/// Reconstruct β(t) = Σ c_k B_k(t) from B-spline coefficients.
fn reconstruct_beta_from_coefs(
    coefs: &[f64],
    b_mat: &DMatrix<f64>,
    m: usize,
    actual_nbasis: usize,
) -> Vec<f64> {
    let mut beta = vec![0.0; m];
    for j in 0..m {
        for k in 0..actual_nbasis {
            beta[j] += coefs[k] * b_mat[(j, k)];
        }
    }
    beta
}

/// Compute intercept: α̂ = mean(y - ∫ q·β·w dt).
fn compute_alpha_from_residuals(
    q_aligned: &FdMatrix,
    beta: &[f64],
    weights: &[f64],
    y: &[f64],
) -> f64 {
    let (n, m) = q_aligned.shape();
    let mut alpha = 0.0;
    for i in 0..n {
        let mut y_hat_i = 0.0;
        for j in 0..m {
            y_hat_i += q_aligned[(i, j)] * beta[j] * weights[j];
        }
        alpha += y[i] - y_hat_i;
    }
    alpha / n as f64
}

/// One iteration step of elastic regression: align, solve OLS, return new (β, α).
fn regression_iteration_step(
    q_all: &FdMatrix,
    gammas: &FdMatrix,
    argvals: &[f64],
    b_mat: &DMatrix<f64>,
    r_trimmed: &DMatrix<f64>,
    weights: &[f64],
    y: &[f64],
    alpha: f64,
    lambda: f64,
    n: usize,
    m: usize,
    actual_nbasis: usize,
) -> Option<(Vec<f64>, f64)> {
    let q_aligned = apply_warps_to_srsfs(q_all, gammas, argvals);
    let phi = build_phi_matrix(&q_aligned, b_mat, weights, n, m, actual_nbasis);
    let y_centered: Vec<f64> = y.iter().map(|&yi| yi - alpha).collect();
    let coefs = solve_penalized_ols(&phi, r_trimmed, &y_centered, lambda)?;
    let beta_new = reconstruct_beta_from_coefs(&coefs, b_mat, m, actual_nbasis);
    let alpha_new = compute_alpha_from_residuals(&q_aligned, &beta_new, weights, y);
    Some((beta_new, alpha_new))
}

/// Update warping functions for all curves in elastic regression.
fn update_regression_warps(
    gammas: &mut FdMatrix,
    q_all: &FdMatrix,
    beta: &[f64],
    argvals: &[f64],
    alpha: f64,
    y: &[f64],
    lambda: f64,
    unit: f64,
) {
    let (n, m) = q_all.shape();
    for i in 0..n {
        let qi: Vec<f64> = (0..m).map(|j| q_all[(i, j)]).collect();
        let new_gam = regression_warp(&qi, beta, argvals, alpha, y[i], lambda, unit);
        for j in 0..m {
            gammas[(i, j)] = new_gam[j];
        }
    }
}

/// Compute residuals, SSE, and R² from y and fitted values.
fn compute_regression_residuals(
    y: &[f64],
    fitted_values: &[f64],
    y_mean: f64,
) -> (Vec<f64>, f64, f64) {
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted_values.iter())
        .map(|(&yi, &yh)| yi - yh)
        .collect();
    let sse: f64 = residuals.iter().map(|&r| r * r).sum();
    let ss_tot: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
    let r_squared =
        crate::linalg::r_squared_unless_constant(sse, ss_tot, crate::linalg::sum_of_squares(y));
    (residuals, sse, r_squared)
}

/// Check if either extreme warp is already close enough to target y.
fn check_extreme_warps(
    gam_pos: &[f64],
    gam_neg: &[f64],
    y_pos: f64,
    y_neg: f64,
    y_i: f64,
    unit: f64,
) -> Option<Vec<f64>> {
    if (y_pos - y_i).abs() <= (y_neg - y_i).abs() {
        if (y_pos - y_i).abs() < 1e-10 * unit {
            return Some(gam_pos.to_vec());
        }
    } else if (y_neg - y_i).abs() < 1e-10 * unit {
        return Some(gam_neg.to_vec());
    }
    None
}

/// Order warps so gam_lo gives lower prediction and gam_hi gives higher.
fn order_warps_by_prediction(
    gam_pos: Vec<f64>,
    gam_neg: Vec<f64>,
    y_pos: f64,
    y_neg: f64,
) -> (Vec<f64>, Vec<f64>) {
    if y_pos < y_neg {
        (gam_pos, gam_neg)
    } else {
        (gam_neg, gam_pos)
    }
}

/// Binary search between two warps to find one giving predicted y closest to target.
fn binary_search_warps(
    mut gam_lo: Vec<f64>,
    mut gam_hi: Vec<f64>,
    q_i: &[f64],
    beta: &[f64],
    argvals: &[f64],
    alpha: f64,
    y_i: f64,
    weights: &[f64],
    unit: f64,
) -> Vec<f64> {
    for _ in 0..15 {
        let gam_mid: Vec<f64> = gam_lo
            .iter()
            .zip(gam_hi.iter())
            .map(|(&lo, &hi)| 0.5 * (lo + hi))
            .collect();
        let y_mid = compute_predicted_y(q_i, beta, &gam_mid, argvals, alpha, weights);
        if (y_mid - y_i).abs() < 1e-6 * unit {
            return gam_mid;
        }
        if y_mid < y_i {
            gam_lo = gam_mid;
        } else {
            gam_hi = gam_mid;
        }
    }
    gam_lo
        .iter()
        .zip(gam_hi.iter())
        .map(|(&lo, &hi)| 0.5 * (lo + hi))
        .collect()
}
