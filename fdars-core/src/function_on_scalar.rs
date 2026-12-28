//! Function-on-scalar regression and functional ANOVA.
//!
//! Predicts a **functional response** from scalar/categorical predictors:
//! ```text
//! X_i(t) = μ(t) + Σⱼ βⱼ(t) · z_ij + ε_i(t)
//! ```
//!
//! # Methods
//!
//! - [`fosr`]: Penalized function-on-scalar regression (roughness penalty along the index of the points)
//! - [`fosr_with_argvals`]: The same with a penalty that uses the grid
//! - [`fanova_seeded`]: Functional ANOVA with permutation-based global test
//! - [`predict_fosr`]: Predict new curves from fitted model

use crate::curvature_penalty::{lambda_candidates, CurvaturePenalty, CurvatureSmoother};
use crate::error::FdarError;
use crate::grid::{relative_cell_widths, unit_grid, validate_argvals};
use crate::iter_maybe_parallel;
use crate::linalg::{cholesky_factor, cholesky_forward_back, compute_xtx};
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use crate::regression::fdata_to_pc;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Result of function-on-scalar regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FosrResult {
    /// Intercept function μ(t) (length m)
    pub intercept: Vec<f64>,
    /// Coefficient functions β_j(t), one per predictor (p × m matrix, row j = βⱼ(t))
    pub beta: FdMatrix,
    /// Fitted functional values (n × m matrix)
    pub fitted: FdMatrix,
    /// Residual functions (n × m matrix)
    pub residuals: FdMatrix,
    /// Pointwise R² across the domain (length m)
    pub r_squared_t: Vec<f64>,
    /// Global R² (integrated)
    pub r_squared: f64,
    /// Pointwise standard errors for each βⱼ(t) (p × m matrix)
    pub beta_se: FdMatrix,
    /// Smoothing parameter λ used
    pub lambda: f64,
    /// GCV value
    pub gcv: f64,
}

/// Result of FPC-based function-on-scalar regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FosrFpcResult {
    /// Intercept function μ(t) (length m)
    pub intercept: Vec<f64>,
    /// Coefficient functions β_j(t), one per predictor (p × m matrix, row j = βⱼ(t))
    pub beta: FdMatrix,
    /// Fitted functional values (n × m matrix)
    pub fitted: FdMatrix,
    /// Residual functions (n × m matrix)
    pub residuals: FdMatrix,
    /// Pointwise R² across the domain (length m)
    pub r_squared_t: Vec<f64>,
    /// Global R² (integrated)
    pub r_squared: f64,
    /// FPC-space regression coefficients gamma\[j\]\[k\] (one `Vec<f64>` per predictor), divided by
    /// `sqrt(m - 1)`. They get smaller when the same curves are sampled at more points; see
    /// [`beta_scores_l2`](Self::beta_scores_l2).
    pub beta_scores: Vec<Vec<f64>>,
    /// The same coefficients on the L² scale: `beta_scores_l2[j][k]` is the integral of β_j(t) φ_k(t),
    /// with the component φ_k scaled to `∫ φ_k² = 1`.
    ///
    /// So `β_j(t) = Σ_k beta_scores_l2[j][k] φ_k(t)`, and the sum of the squares over k is `∫ β_j(t)² dt`.
    /// The values do not depend on the number and spacing of the points, apart from the error of the
    /// integration. The grid must be passed to [`fosr_fpc_with_argvals`]; [`fosr_fpc`] assumes
    /// `[0, 1]`.
    pub beta_scores_l2: Vec<Vec<f64>>,
    /// Number of FPC components used
    pub ncomp: usize,
}

/// Result of functional ANOVA.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FanovaResult {
    /// Group mean functions (k × m matrix, row g = mean curve of group g)
    pub group_means: FdMatrix,
    /// Overall mean function (length m)
    pub overall_mean: Vec<f64>,
    /// Pointwise F-statistic across the domain (length m)
    pub f_statistic_t: Vec<f64>,
    /// Global test statistic (integrated F)
    pub global_statistic: f64,
    /// P-value from permutation test
    pub p_value: f64,
    /// Number of permutations performed
    pub n_perm: usize,
    /// Number of groups
    pub n_groups: usize,
    /// Group labels (sorted unique values)
    pub group_labels: Vec<usize>,
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Build second-order difference penalty matrix D'D (p×p, flat row-major).
pub(crate) fn penalty_matrix(m: usize) -> Vec<f64> {
    if m < 3 {
        return vec![0.0; m * m];
    }
    // D is (m-2)×m second-difference operator
    // D'D is m×m symmetric banded matrix
    let mut dtd = vec![0.0; m * m];
    for i in 0..m - 2 {
        // D[i,:] = [0..0, 1, -2, 1, 0..0] at positions i, i+1, i+2
        let coeffs = [(i, 1.0), (i + 1, -2.0), (i + 2, 1.0)];
        for &(r, cr) in &coeffs {
            for &(c, cc) in &coeffs {
                dtd[r * m + c] += cr * cc;
            }
        }
    }
    dtd
}

/// Pointwise OLS: solve (X'X) b_t = X'y_t for every grid point t.
/// A is X'X (p×p), B is X'Y (p×m). Returns the coefficient matrix (p×m).
///
/// This is the λ = 0 path of [`fosr`]; it is kept byte-for-byte equivalent to
/// the historical implementation so unpenalised fits are bit-identical.
fn pointwise_ols_solve(xtx: &[f64], xty: &FdMatrix) -> Result<FdMatrix, FdarError> {
    let p = xty.nrows();
    let m = xty.ncols();

    let l = cholesky_factor(xtx, p).map_err(|_| rank_deficient_design_error())?;

    // Solve for each grid point
    let mut beta = FdMatrix::zeros(p, m);
    for t in 0..m {
        let b: Vec<f64> = (0..p).map(|j| xty[(j, t)]).collect();
        let x = cholesky_forward_back(&l, &b, p);
        for j in 0..p {
            beta[(j, t)] = x[j];
        }
    }
    Ok(beta)
}

/// Compute pointwise R² at each grid point.
pub(crate) fn pointwise_r_squared(data: &FdMatrix, fitted: &FdMatrix) -> Vec<f64> {
    let (n, m) = data.shape();
    (0..m)
        .map(|t| {
            let mean_t: f64 = (0..n).map(|i| data[(i, t)]).sum::<f64>() / n as f64;
            let ss_tot: f64 = (0..n).map(|i| (data[(i, t)] - mean_t).powi(2)).sum();
            let ss_res: f64 = (0..n)
                .map(|i| (data[(i, t)] - fitted[(i, t)]).powi(2))
                .sum();
            let raw: f64 = (0..n).map(|i| data[(i, t)].powi(2)).sum();
            crate::linalg::r_squared_or_zero(ss_res, ss_tot, raw)
        })
        .collect()
}

/// GCV for penalized regression: (1/nm) Σ_{i,t} (r_{it} / (1 - tr(H)/n))²
fn compute_fosr_gcv(residuals: &FdMatrix, trace_h: f64) -> f64 {
    let (n, m) = residuals.shape();
    let denom = (1.0 - trace_h / n as f64).max(1e-10);
    let ss_res: f64 = (0..n)
        .flat_map(|i| (0..m).map(move |t| residuals[(i, t)].powi(2)))
        .sum();
    ss_res / (n as f64 * m as f64 * denom * denom)
}

// ---------------------------------------------------------------------------
// fosr: Function-on-scalar regression
// ---------------------------------------------------------------------------

/// Build design matrix with intercept: \[1, z_1, ..., z_p\].
pub(crate) fn build_fosr_design(predictors: &FdMatrix, n: usize) -> FdMatrix {
    let p = predictors.ncols();
    let p_total = p + 1;
    let mut design = FdMatrix::zeros(n, p_total);
    for i in 0..n {
        design[(i, 0)] = 1.0;
        for j in 0..p {
            design[(i, 1 + j)] = predictors[(i, j)];
        }
    }
    design
}

/// Compute X'Y (p_total × m).
pub(crate) fn compute_xty_matrix(design: &FdMatrix, data: &FdMatrix) -> FdMatrix {
    let (n, m) = data.shape();
    let p_total = design.ncols();
    let mut xty = FdMatrix::zeros(p_total, m);
    for j in 0..p_total {
        for t in 0..m {
            let mut s = 0.0;
            for i in 0..n {
                s += design[(i, j)] * data[(i, t)];
            }
            xty[(j, t)] = s;
        }
    }
    xty
}

/// Extract rows 1..p+1 from a (p+1)×m matrix, dropping the intercept row.
fn drop_intercept_rows(full: &FdMatrix, p: usize, m: usize) -> FdMatrix {
    let mut out = FdMatrix::zeros(p, m);
    for j in 0..p {
        for t in 0..m {
            out[(j, t)] = full[(j + 1, t)];
        }
    }
    out
}

/// fosr-specific error for a singular design `[1, z_1, …, z_p]`.
fn rank_deficient_design_error() -> FdarError {
    FdarError::ComputationFailed {
        operation: "fosr",
        detail: "design matrix [1, z_1, ..., z_p] is rank-deficient: predictors are collinear \
                 or constant (fosr adds the intercept mu(t) itself; do not pass a column of ones)"
            .into(),
    }
}

/// Reject constant predictor columns (they duplicate the internal intercept).
fn check_no_constant_predictor(predictors: &FdMatrix) -> Result<(), FdarError> {
    for j in 0..predictors.ncols() {
        let col = predictors.column(j);
        let (lo, hi) = col
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let scale = lo.abs().max(hi.abs());
        if col.len() > 1 && (hi - lo) <= 1e-12 * scale {
            return Err(FdarError::InvalidParameter {
                parameter: "predictors",
                message: format!(
                    "predictor column {j} is constant; fosr adds an intercept mu(t) itself, \
                     so predictors must not contain an intercept (column of ones)"
                ),
            });
        }
    }
    Ok(())
}

/// Penalized function-on-scalar regression.
///
/// Fits the model
/// ```text
/// X_i(t) = μ(t) + Σ_j β_j(t) · z_ij + ε_i(t)
/// ```
/// on a common grid `t_1 < … < t_m`. **An intercept function μ(t) is always
/// included and returned separately in [`FosrResult::intercept`]; do not pass a
/// column of ones in `predictors`** (a constant predictor column is rejected).
/// [`FosrResult::beta`] holds only the p predictor coefficient functions.
///
/// # Estimator
///
/// The coefficient functions are the joint penalized least-squares solution
/// over all grid points,
/// ```text
/// minimise  Σ_i Σ_t (X_i(t) − μ(t) − Σ_j z_ij β_j(t))²  +  λ Σ_j Σ_t ((Δ²β_j)(t))²
/// ```
/// where `Δ²β_j(t_k) = β_j(t_{k+1}) − 2β_j(t_k) + β_j(t_{k−1})` is the second
/// difference **along t** (a discrete second-order roughness penalty, grid
/// indices treated as equally spaced). Large λ therefore drives every β_j(t)
/// toward a straight line in t.
///
/// **The penalty uses the index of the points, not their distance.** The same λ smooths less
/// on a finer grid, and on an uneven grid the straight line is one in the index.
/// [`fosr_with_argvals`] penalises the integral of β_j''(t)² instead.
///
/// * **μ(t) is not penalised.** It profiles out as
///   `μ(t) = X̄(t) − Σ_j z̄_j β_j(t)`, so the fit is equivariant to shifting a
///   predictor by a constant, and μ(t) carries the (unsmoothed) mean curve.
/// * Because the design is shared across t, the normal equations are the
///   Sylvester system `(Z_c'Z_c) B + λ B D'D = Z_c'X` (Z_c = centred
///   predictors). Rotating by the eigenvectors of `Z_c'Z_c` decouples it into
///   p banded (pentadiagonal) solves of size m, so a fit costs O(n·m·p + p²·m).
/// * λ weighs the penalty against the residual sum of squares over all n·m
///   points, so its scale grows with n and with the predictor variance.
/// * `lambda = 0` is plain pointwise OLS at every t (bit-identical to earlier
///   releases).
/// * `lambda < 0` selects λ by GCV over 0 and a log grid relative to the mean
///   eigenvalue of `Z_c'Z_c`; the chosen value is returned in
///   [`FosrResult::lambda`].
///
/// [`FosrResult::beta_se`] is the pointwise sandwich standard error of the
/// penalized estimator (variance only, smoothing bias ignored) with
/// `σ²(t) = Σ_i r_i(t)² / (n − p − 1)`; [`FosrResult::gcv`] uses the effective
/// per-t degrees of freedom `tr(H)/m`.
///
/// # Arguments
/// * `data` - Functional response matrix (n × m)
/// * `predictors` - Scalar predictor matrix (n × p), **without** an intercept column
/// * `lambda` - Roughness penalty along t (0 for pointwise OLS, negative for GCV selection)
///   It has the units of the squared predictors
///
/// # Returns
/// [`FosrResult`] with intercept μ(t), coefficient functions, fitted values, and diagnostics
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero columns,
/// `predictors` row count does not match `data`, or `n < p + 2`.
/// Returns [`FdarError::InvalidParameter`] if a predictor column is constant
/// (e.g. an explicit intercept column) or `lambda` is not finite.
/// Returns [`FdarError::ComputationFailed`] if the design `[1, z]` is
/// rank-deficient (collinear predictors).
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::function_on_scalar::fosr;
///
/// // 10 curves at 15 grid points, 2 scalar predictors (no intercept column)
/// let data = FdMatrix::from_column_major(
///     (0..150).map(|i| (i as f64 * 0.1).sin()).collect(),
///     10, 15,
/// ).unwrap();
/// let predictors = FdMatrix::from_column_major(
///     (0..20).map(|i| ((i * 7 + (i / 10) * 3) % 10) as f64 / 9.0).collect(),
///     10, 2,
/// ).unwrap();
/// let result = fosr(&data, &predictors, 0.1).unwrap();
/// assert_eq!(result.fitted.shape(), (10, 15));
/// assert_eq!(result.intercept.len(), 15);
/// assert_eq!(result.beta.shape(), (2, 15));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fosr(data: &FdMatrix, predictors: &FdMatrix, lambda: f64) -> Result<FosrResult, FdarError> {
    let (n, m) = data.shape();
    let p = predictors.ncols();
    validate_fosr_inputs(data, predictors)?;
    check_lambda(lambda, "lambda")?;

    let design = build_fosr_design(predictors, n);
    let xtx = compute_xtx(&design);

    // With no predictors there is nothing to penalise (μ(t) is unpenalised).
    if p == 0 {
        return fosr_unpenalized(data, &design, &xtx, 0.0);
    }
    let sys = CenteredFosrSystem::new(data, predictors)?;
    let penalty = IndexPenalty::new(m);

    let lambda = if lambda < 0.0 {
        select_lambda_gcv(&sys, &penalty, data, &design, &xtx)
    } else {
        lambda
    };
    if lambda == 0.0 {
        return fosr_unpenalized(data, &design, &xtx, 0.0);
    }
    fosr_penalized(data, &design, &sys, &penalty, lambda)
}

/// Input checks of [`fosr`] and [`fosr_with_argvals`].
fn validate_fosr_inputs(data: &FdMatrix, predictors: &FdMatrix) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    let p = predictors.ncols();
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 column (grid points)".to_string(),
            actual: "0 columns".to_string(),
        });
    }
    if predictors.nrows() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "predictors",
            expected: format!("{n} rows (matching data)"),
            actual: format!("{} rows", predictors.nrows()),
        });
    }
    if n < p + 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("at least {} observations (p + 2)", p + 2),
            actual: format!("{n} observations"),
        });
    }
    check_no_constant_predictor(predictors)
}

/// [`fosr`] with a roughness penalty that uses the grid: the integral of the squared second derivative.
///
/// [`fosr`] penalises second differences between neighbouring points, whatever their distance. There, a
/// given `lambda` smooths less on a finer grid, and on an uneven grid the penalty has the wrong
/// shape: with a large `lambda` β_j(t) becomes linear in the index, not in t. This function minimises
/// ```text
/// Σ_i ∫ (X_i(t) − μ(t) − Σ_j z_ij β_j(t))² dt  +  λ Σ_j ∫ β_j''(t)² dt
/// ```
/// Both integrals are approximated on the grid, so the same `lambda` gives the same β_j(t) on a coarse, a
/// fine and an uneven grid, apart from the error of this approximation, which decreases with the
/// square of the spacing. The derivatives are differences divided by the distances of the points,
/// and the integrals are sums with the trapezoidal rule.
///
/// The rest is as in [`fosr`]: μ(t) is not penalised, `predictors` must not contain a constant
/// column, and `lambda = 0` gives the same coefficients.
///
/// # Choice of `lambda`
///
/// * `lambda` has the units of the squared predictors (summed over the curves) times t⁴. If t is
///   measured in other units, `lambda` changes by the fourth power of the factor.
/// * A `lambda` for [`fosr`] on an evenly spaced grid with step h corresponds to about `lambda * h⁴`
///   here.
/// * `lambda < 0` selects it by GCV from 0 and a logarithmic grid with two values per factor of 10. The
///   candidates are the same on every grid of the same domain; a finer grid only adds smaller ones. GCV
///   takes the errors at different points as independent, so more points usually give a smaller
///   `lambda`. It selects too little smoothing if the errors are smooth curves.
///
/// In [`FosrResult`], `r_squared` and `gcv` are means over the domain instead of means over the
/// points. The degrees of freedom in `gcv` are weighted in the same way.
///
/// # Arguments
/// * `data` - Functional response matrix (n × m)
/// * `predictors` - Scalar predictor matrix (n × p), without an intercept column
/// * `argvals` - The m evaluation points, strictly increasing
/// * `lambda` - Smoothing parameter (0 for pointwise OLS, negative for GCV selection)
///
/// # Errors
///
/// In addition to the errors of [`fosr`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m`, and [`FdarError::InvalidParameter`] if `argvals` is not finite and strictly
/// increasing or `lambda` is not finite.
///
/// # Examples
///
/// The same functions on two grids give the same coefficient function.
///
/// ```
/// use fdars_core::function_on_scalar::fosr_with_argvals;
/// use fdars_core::matrix::FdMatrix;
///
/// let z: Vec<f64> = (0..12).map(|i| ((i * 7) % 12) as f64 / 11.0).collect();
/// let predictors = FdMatrix::from_column_major(z.clone(), 12, 1).unwrap();
/// let beta_at_1 = |t: &[f64]| {
///     let values = t.iter().flat_map(|t| z.iter().map(move |z| z * (6.0 * t).sin()));
///     let data = FdMatrix::from_column_major(values.collect(), 12, t.len()).unwrap();
///     let fit = fosr_with_argvals(&data, &predictors, t, 0.01).unwrap();
///     fit.beta[(0, t.len() - 1)]
/// };
/// let even: Vec<f64> = (0..=50).map(|j| j as f64 / 50.0).collect();
/// let uneven: Vec<f64> = (0..=80).map(|j| (j as f64 / 80.0).powi(2)).collect();
/// assert!((beta_at_1(&even) - beta_at_1(&uneven)).abs() < 0.01);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fosr_with_argvals(
    data: &FdMatrix,
    predictors: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
) -> Result<FosrResult, FdarError> {
    let n = data.nrows();
    validate_fosr_inputs(data, predictors)?;
    validate_argvals(argvals, data.ncols())?;
    check_lambda(lambda, "lambda")?;

    let design = build_fosr_design(predictors, n);
    let xtx = compute_xtx(&design);
    let penalty = CurvaturePenalty::new(argvals);
    let unpenalized = || -> Result<FosrResult, FdarError> {
        let fit = fosr_unpenalized(data, &design, &xtx, 0.0)?;
        let trace_h = compute_trace_hat_ols(&xtx, design.ncols(), n);
        Ok(average_over_domain(fit, &penalty, trace_h))
    };
    if predictors.ncols() == 0 {
        return unpenalized();
    }
    let sys = CenteredFosrSystem::new(data, predictors)?;
    let lambda = if lambda < 0.0 {
        let gcv = unpenalized().map_or(f64::INFINITY, |fit| fit.gcv);
        select_lambda_curvature(&sys, &penalty, data, &design, argvals, gcv)
    } else {
        lambda
    };
    if lambda == 0.0 {
        return unpenalized();
    }

    let fit = sys.solve_curvature(&penalty, lambda)?;
    let full = sys.full_coefficients(&fit.beta);
    let (fitted, residuals) = compute_fosr_fitted(&design, &full, data);
    let beta_se = sys.beta_se_curvature(&fit.smoothers, &residuals, design.ncols());
    let intercept: Vec<f64> = (0..data.ncols()).map(|t| full[(0, t)]).collect();
    let trace_h = sys.trace_hat_curvature(&fit.smoothers);
    let result = assemble_fosr_result(
        data, intercept, fit.beta, fitted, residuals, beta_se, lambda, trace_h,
    );
    Ok(average_over_domain(result, &penalty, trace_h))
}

/// A smoothing parameter must be finite; negative values ask for GCV.
pub(crate) fn check_lambda(lambda: f64, parameter: &'static str) -> Result<(), FdarError> {
    if lambda.is_finite() {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter,
        message: format!("must be finite, got {lambda}"),
    })
}

/// Replace the means over the points in `r_squared` and `gcv` by means over the domain.
fn average_over_domain(
    mut result: FosrResult,
    penalty: &CurvaturePenalty,
    trace_h: f64,
) -> FosrResult {
    result.r_squared = penalty.domain_mean(&result.r_squared_t);
    result.gcv = domain_gcv(&result.residuals, trace_h, |v| penalty.domain_mean(v));
    result
}

/// GCV with the mean over the domain `mean` of the squared residuals.
pub(crate) fn domain_gcv(residuals: &FdMatrix, trace_h: f64, mean: impl Fn(&[f64]) -> f64) -> f64 {
    let (n, m) = residuals.shape();
    let mean_squares: Vec<f64> = (0..m)
        .map(|t| residuals.column(t).iter().map(|r| r * r).sum::<f64>() / n as f64)
        .collect();
    let denom = (1.0 - trace_h / n as f64).max(1e-10);
    mean(&mean_squares) / (denom * denom)
}

/// Select λ by GCV; `gcv_ols` is the value for λ = 0.
fn select_lambda_curvature(
    sys: &CenteredFosrSystem,
    penalty: &CurvaturePenalty,
    data: &FdMatrix,
    design: &FdMatrix,
    argvals: &[f64],
    gcv_ols: f64,
) -> f64 {
    let (mut best_lambda, mut best_gcv) = (0.0, gcv_ols);
    for candidate in lambda_candidates(argvals, 2) {
        let lambda = sys.mean_eigenvalue() * candidate;
        let Ok(fit) = sys.solve_curvature(penalty, lambda) else {
            continue;
        };
        let (_, residuals) = compute_fosr_fitted(design, &sys.full_coefficients(&fit.beta), data);
        let trace_h = sys.trace_hat_curvature(&fit.smoothers);
        let gcv = domain_gcv(&residuals, trace_h, |v| penalty.domain_mean(v));
        if gcv < best_gcv {
            (best_lambda, best_gcv) = (lambda, gcv);
        }
    }
    best_lambda
}

/// λ = 0 path: pointwise OLS (bit-identical to the historical implementation).
fn fosr_unpenalized(
    data: &FdMatrix,
    design: &FdMatrix,
    xtx: &[f64],
    lambda: f64,
) -> Result<FosrResult, FdarError> {
    let (n, m) = data.shape();
    let p_total = design.ncols();
    let p = p_total - 1;
    let xty = compute_xty_matrix(design, data);
    let beta = pointwise_ols_solve(xtx, &xty)?;
    let (fitted, residuals) = compute_fosr_fitted(design, &beta, data);
    let beta_se = compute_beta_se_ols(xtx, &residuals, p_total, n);
    let trace_h = compute_trace_hat_ols(xtx, p_total, n);
    let intercept: Vec<f64> = (0..m).map(|t| beta[(0, t)]).collect();
    Ok(assemble_fosr_result(
        data,
        intercept,
        drop_intercept_rows(&beta, p, m),
        fitted,
        residuals,
        drop_intercept_rows(&beta_se, p, m),
        lambda,
        trace_h,
    ))
}

/// λ > 0 path: joint penalized least squares along t.
fn fosr_penalized(
    data: &FdMatrix,
    design: &FdMatrix,
    sys: &CenteredFosrSystem,
    penalty: &IndexPenalty,
    lambda: f64,
) -> Result<FosrResult, FdarError> {
    let (n, m) = data.shape();
    let p_total = design.ncols();
    let fit = sys.solve(penalty, lambda)?;
    let full = sys.full_coefficients(&fit.beta);
    let (fitted, residuals) = compute_fosr_fitted(design, &full, data);
    let trace_h = sys.trace_hat(&fit.factors);
    let beta_se = sys.beta_se(&fit.factors, &residuals, p_total, n);
    let intercept: Vec<f64> = (0..m).map(|t| full[(0, t)]).collect();
    Ok(assemble_fosr_result(
        data, intercept, fit.beta, fitted, residuals, beta_se, lambda, trace_h,
    ))
}

/// Assemble a [`FosrResult`] from its parts (R², GCV computed here).
#[allow(clippy::too_many_arguments)]
fn assemble_fosr_result(
    data: &FdMatrix,
    intercept: Vec<f64>,
    beta: FdMatrix,
    fitted: FdMatrix,
    residuals: FdMatrix,
    beta_se: FdMatrix,
    lambda: f64,
    trace_h: f64,
) -> FosrResult {
    let m = data.ncols();
    let r_squared_t = pointwise_r_squared(data, &fitted);
    let r_squared = r_squared_t.iter().sum::<f64>() / m as f64;
    let gcv = compute_fosr_gcv(&residuals, trace_h);
    FosrResult {
        intercept,
        beta,
        fitted,
        residuals,
        r_squared_t,
        r_squared,
        beta_se,
        lambda,
        gcv,
    }
}

/// Compute fitted values Ŷ = X β and residuals.
fn compute_fosr_fitted(
    design: &FdMatrix,
    beta: &FdMatrix,
    data: &FdMatrix,
) -> (FdMatrix, FdMatrix) {
    let (n, m) = data.shape();
    let p_total = design.ncols();
    let rows: Vec<(Vec<f64>, Vec<f64>)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let mut fitted_row = vec![0.0; m];
            let mut resid_row = vec![0.0; m];
            for t in 0..m {
                let mut yhat = 0.0;
                for j in 0..p_total {
                    yhat += design[(i, j)] * beta[(j, t)];
                }
                fitted_row[t] = yhat;
                resid_row[t] = data[(i, t)] - yhat;
            }
            (fitted_row, resid_row)
        })
        .collect();
    let mut fitted = FdMatrix::zeros(n, m);
    let mut residuals = FdMatrix::zeros(n, m);
    for (i, (fr, rr)) in rows.into_iter().enumerate() {
        for t in 0..m {
            fitted[(i, t)] = fr[t];
            residuals[(i, t)] = rr[t];
        }
    }
    (fitted, residuals)
}

/// Select λ by GCV: λ = 0 (pointwise OLS) plus a log grid of ratios
/// 10^{-4}, 10^{-3.5}, … up to ~100·m⁴ times the mean eigenvalue of Z_c'Z_c
/// (beyond ~m⁴ every β_j(t) is already numerically linear in t).
fn select_lambda_gcv(
    sys: &CenteredFosrSystem,
    penalty: &IndexPenalty,
    data: &FdMatrix,
    design: &FdMatrix,
    xtx: &[f64],
) -> f64 {
    let m = data.ncols();
    let mut best_lambda = 0.0;
    let mut best_gcv = fosr_unpenalized(data, design, xtx, 0.0).map_or(f64::INFINITY, |r| r.gcv);

    let scale = sys.mean_eigenvalue();
    let top = (100.0 * (m as f64).powi(4)).log10().max(0.0);
    let n_steps = ((top + 4.0) * 2.0).ceil() as i32;
    for step in 0..=n_steps {
        let lam = scale * 10f64.powf(-4.0 + 0.5 * f64::from(step));
        let Ok(fit) = sys.solve(penalty, lam) else {
            continue;
        };
        let full = sys.full_coefficients(&fit.beta);
        let (_, residuals) = compute_fosr_fitted(design, &full, data);
        let gcv = compute_fosr_gcv(&residuals, sys.trace_hat(&fit.factors));
        if gcv < best_gcv {
            best_gcv = gcv;
            best_lambda = lam;
        }
    }
    best_lambda
}

/// Trace of the OLS hat matrix per grid point: tr(X (X'X)^{-1} X') = tr((X'X)^{-1} X'X).
fn compute_trace_hat_ols(xtx: &[f64], p: usize, n: usize) -> f64 {
    let Ok(l) = cholesky_factor(xtx, p) else {
        return p as f64; // fallback
    };
    // Compute A^{-1} X'X via solving A Z = X'X column by column, then trace
    let mut trace = 0.0;
    for j in 0..p {
        let col: Vec<f64> = (0..p).map(|i| xtx[i * p + j]).collect();
        let z = cholesky_forward_back(&l, &col, p);
        trace += z[j]; // diagonal element of A^{-1} X'X
    }
    trace.min(n as f64)
}

/// Pointwise OLS standard errors for β(t): sqrt(σ²(t) [(X'X)^{-1}]_jj).
fn compute_beta_se_ols(xtx: &[f64], residuals: &FdMatrix, p: usize, n: usize) -> FdMatrix {
    let m = residuals.ncols();
    let Ok(l) = cholesky_factor(xtx, p) else {
        return FdMatrix::zeros(p, m);
    };

    // Diagonal of A^{-1}
    let a_inv_diag: Vec<f64> = (0..p)
        .map(|j| {
            let mut ej = vec![0.0; p];
            ej[j] = 1.0;
            let v = cholesky_forward_back(&l, &ej, p);
            v[j]
        })
        .collect();

    let df = (n - p).max(1) as f64;
    let mut se = FdMatrix::zeros(p, m);
    for t in 0..m {
        let sigma2_t: f64 = (0..n).map(|i| residuals[(i, t)].powi(2)).sum::<f64>() / df;
        for j in 0..p {
            se[(j, t)] = (sigma2_t * a_inv_diag[j]).max(0.0).sqrt();
        }
    }
    se
}

// ---------------------------------------------------------------------------
// Penalized-along-t machinery
// ---------------------------------------------------------------------------

/// Pentadiagonal storage of K = D'D, D the (m−2)×m second-difference operator
/// (the banded form of [`penalty_matrix`]`(m)`): `d0[i] = K[i,i]`,
/// `d1[i] = K[i,i+1]`, `d2[i] = K[i,i+2]`.
pub(crate) struct SecondDiffBand {
    pub(crate) d0: Vec<f64>,
    pub(crate) d1: Vec<f64>,
    pub(crate) d2: Vec<f64>,
}

impl SecondDiffBand {
    fn new(m: usize) -> Self {
        let mut band = Self {
            d0: vec![0.0; m],
            d1: vec![0.0; m],
            d2: vec![0.0; m],
        };
        if m < 3 {
            return band;
        }
        for i in 0..m - 2 {
            let coeffs = [(i, 1.0), (i + 1, -2.0), (i + 2, 1.0)];
            for &(r, cr) in &coeffs {
                for &(c, cc) in coeffs.iter().filter(|&&(c, _)| c >= r) {
                    match c - r {
                        0 => band.d0[r] += cr * cc,
                        1 => band.d1[r] += cr * cc,
                        _ => band.d2[r] += cr * cc,
                    }
                }
            }
        }
        band
    }

    fn len(&self) -> usize {
        self.d0.len()
    }
}

/// The penalty of [`fosr`], `K = D'D` for the second differences between neighbouring points.
struct IndexPenalty {
    band: SecondDiffBand,
    differences: CurvaturePenalty,
}

impl IndexPenalty {
    fn new(m: usize) -> Self {
        Self {
            band: SecondDiffBand::new(m),
            differences: CurvaturePenalty::of_differences(m),
        }
    }

    /// Solver for `ev I + λK`, or `None` if the numbers are out of range.
    fn solver(&self, ev: f64, lambda: f64) -> Option<DirectionSolver<'_>> {
        if lambda / ev <= LARGE_PENALTY || self.band.len() < 3 {
            return BandLdl::new(&self.band, ev, lambda).map(DirectionSolver::Normal);
        }
        let smoother = self.differences.smoother(lambda / ev)?;
        Some(DirectionSolver::Smoother(smoother, ev))
    }
}

/// LDLᵀ factor of the SPD pentadiagonal matrix `a·I + λ·K`.
/// `l1[i] = L[i+1,i]`, `l2[i] = L[i+2,i]`, `dd` = diagonal of D.
pub(crate) struct BandLdl {
    dd: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
}

impl BandLdl {
    pub(crate) fn new(band: &SecondDiffBand, a: f64, lambda: f64) -> Option<Self> {
        let m = band.len();
        let mut dd = vec![0.0; m];
        let mut l1 = vec![0.0; m];
        let mut l2 = vec![0.0; m];
        for j in 0..m {
            let mut djj = a + lambda * band.d0[j];
            if j >= 1 {
                djj -= l1[j - 1] * l1[j - 1] * dd[j - 1];
            }
            if j >= 2 {
                djj -= l2[j - 2] * l2[j - 2] * dd[j - 2];
            }
            if !(djj.is_finite() && djj > 0.0) {
                return None;
            }
            dd[j] = djj;
            if j + 1 < m {
                let mut v = lambda * band.d1[j];
                if j >= 1 {
                    v -= l2[j - 1] * l1[j - 1] * dd[j - 1];
                }
                l1[j] = v / djj;
            }
            if j + 2 < m {
                l2[j] = lambda * band.d2[j] / djj;
            }
        }
        Some(Self { dd, l1, l2 })
    }

    /// Solve (L D Lᵀ) x = b.
    pub(crate) fn solve(&self, b: &[f64]) -> Vec<f64> {
        let m = self.dd.len();
        let mut x = b.to_vec();
        for i in 0..m {
            if i >= 1 {
                x[i] -= self.l1[i - 1] * x[i - 1];
            }
            if i >= 2 {
                x[i] -= self.l2[i - 2] * x[i - 2];
            }
        }
        for i in 0..m {
            x[i] /= self.dd[i];
        }
        for i in (0..m).rev() {
            if i + 1 < m {
                x[i] -= self.l1[i] * x[i + 1];
            }
            if i + 2 < m {
                x[i] -= self.l2[i] * x[i + 2];
            }
        }
        x
    }

    /// tr(A⁻¹).
    fn inverse_trace(&self) -> f64 {
        self.inverse_band()[0].iter().sum()
    }

    /// `[z0, z1, z2]` with z0[i] = Z[i,i], z1[i] = Z[i+1,i], z2[i] = Z[i+2,i] and Z = A⁻¹, via the
    /// Takahashi selected-inversion recursion (O(m)).
    pub(crate) fn inverse_band(&self) -> [Vec<f64>; 3] {
        let m = self.dd.len();
        let mut z0 = vec![0.0; m + 2];
        let mut z1 = vec![0.0; m + 2];
        let mut z2 = vec![0.0; m + 2];
        for i in (0..m).rev() {
            let (a1, a2) = (self.l1[i], self.l2[i]);
            z1[i] = -(a1 * z0[i + 1] + a2 * z1[i + 1]);
            z2[i] = -(a1 * z1[i + 1] + a2 * z0[i + 2]);
            z0[i] = 1.0 / self.dd[i] - a1 * z1[i] - a2 * z2[i];
        }
        z0.truncate(m);
        [z0, z1, z2]
    }
}

/// Centred, eigen-rotated normal equations of the penalized fosr problem.
///
/// `Z_c'Z_c = U Λ Uᵀ`; `rhs[k] = (Uᵀ Z_c'X)_k` (length m per eigen-direction).
struct CenteredFosrSystem {
    p: usize,
    m: usize,
    zbar: Vec<f64>,
    ybar: Vec<f64>,
    /// Eigenvalues Λ_k of Z_c'Z_c.
    eigvals: Vec<f64>,
    /// Eigenvectors, `u[j * p + k] = U[j,k]`.
    u: Vec<f64>,
    rhs: Vec<Vec<f64>>,
}

/// Largest λ / Λ_k for which [`CenteredFosrSystem::solve`] uses the normal equations.
///
/// Their rounding errors grow with λ / Λ_k: straight lines, which have no penalty, are off by up to
/// 1e-10 here, 1e-4 for 1e12 and 1 % for 1e15 (GH #173).
const LARGE_PENALTY: f64 = 1e6;

/// The inverse of `Λ_k I + λK` for one eigen-direction.
enum DirectionSolver<'a> {
    Normal(BandLdl),
    /// `S / Λ_k` with the smoother `S` for α = λ / Λ_k, whose system has the second differences as unknowns.
    Smoother(CurvatureSmoother<'a>, f64),
}

impl DirectionSolver<'_> {
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        match self {
            Self::Normal(factor) => factor.solve(b),
            Self::Smoother(smoother, ev) => smoother.apply(b).iter().map(|v| v / ev).collect(),
        }
    }

    fn inverse_trace(&self, m: usize) -> f64 {
        match self {
            Self::Normal(factor) => factor.inverse_trace(),
            Self::Smoother(smoother, ev) => smoother.mean_leverage() * m as f64 / ev,
        }
    }
}

/// Solution of the penalized system at one λ.
struct PenalizedFit<'a> {
    /// p × m coefficient functions (predictors only).
    beta: FdMatrix,
    /// One solver per eigen-direction.
    factors: Vec<DirectionSolver<'a>>,
}

/// Solution of the system with the penalty `∫ β''²` at one λ.
struct CurvatureFit<'a> {
    /// p × m coefficient functions (predictors only).
    beta: FdMatrix,
    /// One smoother (α = λ / Λ_k) per eigen-direction.
    smoothers: Vec<CurvatureSmoother<'a>>,
}

impl CenteredFosrSystem {
    fn new(data: &FdMatrix, predictors: &FdMatrix) -> Result<Self, FdarError> {
        let (n, m) = data.shape();
        let p = predictors.ncols();
        let zbar: Vec<f64> = (0..p)
            .map(|j| predictors.column(j).iter().sum::<f64>() / n as f64)
            .collect();
        let ybar: Vec<f64> = (0..m)
            .map(|t| data.column(t).iter().sum::<f64>() / n as f64)
            .collect();
        let zc = |i: usize, j: usize| predictors[(i, j)] - zbar[j];
        let mut s = nalgebra::DMatrix::<f64>::zeros(p, p);
        for a in 0..p {
            for b in a..p {
                let v: f64 = (0..n).map(|i| zc(i, a) * zc(i, b)).sum();
                s[(a, b)] = v;
                s[(b, a)] = v;
            }
        }
        let eig = crate::linalg::symmetric_eigen_checked(s, "fosr design")?;
        let eigvals: Vec<f64> = eig.eigenvalues.iter().copied().collect();
        let max_ev = eigvals.iter().fold(0.0_f64, |acc, &v| acc.max(v));
        if eigvals
            .iter()
            .any(|&v| !v.is_finite() || v <= 1e-10 * max_ev)
        {
            return Err(rank_deficient_design_error());
        }
        let mut u = vec![0.0; p * p];
        for j in 0..p {
            for k in 0..p {
                u[j * p + k] = eig.eigenvectors[(j, k)];
            }
        }
        // Z_c'X (p × m), then rotate: rhs[k][t] = Σ_j U[j,k] (Z_c'X)[j,t].
        let mut ztx = vec![vec![0.0; m]; p];
        for (j, row) in ztx.iter_mut().enumerate() {
            for (t, v) in row.iter_mut().enumerate() {
                *v = (0..n).map(|i| zc(i, j) * data[(i, t)]).sum();
            }
        }
        let rhs: Vec<Vec<f64>> = (0..p)
            .map(|k| {
                (0..m)
                    .map(|t| (0..p).map(|j| u[j * p + k] * ztx[j][t]).sum())
                    .collect()
            })
            .collect();
        Ok(Self {
            p,
            m,
            zbar,
            ybar,
            eigvals,
            u,
            rhs,
        })
    }

    fn mean_eigenvalue(&self) -> f64 {
        self.eigvals.iter().sum::<f64>() / self.p as f64
    }

    /// Solve (Z_c'Z_c) B + λ B K = Z_c'X for B (p × m).
    fn solve<'a>(
        &self,
        penalty: &'a IndexPenalty,
        lambda: f64,
    ) -> Result<PenalizedFit<'a>, FdarError> {
        let (p, m) = (self.p, self.m);
        let mut beta = FdMatrix::zeros(p, m);
        let mut factors = Vec::with_capacity(p);
        for k in 0..p {
            let solver = penalty
                .solver(self.eigvals[k], lambda)
                .ok_or_else(rank_deficient_design_error)?;
            let bk = solver.solve(&self.rhs[k]);
            for j in 0..p {
                let ujk = self.u[j * p + k];
                for t in 0..m {
                    beta[(j, t)] += ujk * bk[t];
                }
            }
            factors.push(solver);
        }
        Ok(PenalizedFit { beta, factors })
    }

    /// Solve `Λ_k W b + λ K b = W rhs_k` per eigen-direction: smooth `rhs_k / Λ_k` with α = λ / Λ_k.
    fn solve_curvature<'a>(
        &self,
        penalty: &'a CurvaturePenalty,
        lambda: f64,
    ) -> Result<CurvatureFit<'a>, FdarError> {
        let (p, m) = (self.p, self.m);
        let mut beta = FdMatrix::zeros(p, m);
        let mut smoothers = Vec::with_capacity(p);
        for (k, &ev) in self.eigvals.iter().enumerate() {
            let smoother =
                penalty
                    .smoother(lambda / ev)
                    .ok_or_else(|| FdarError::ComputationFailed {
                        operation: "fosr",
                        detail: format!(
                            "the penalty cannot be computed for lambda = {lambda} on this grid"
                        ),
                    })?;
            let raw: Vec<f64> = self.rhs[k].iter().map(|v| v / ev).collect();
            let bk = smoother.apply(&raw);
            for j in 0..p {
                let ujk = self.u[j * p + k];
                for t in 0..m {
                    beta[(j, t)] += ujk * bk[t];
                }
            }
            smoothers.push(smoother);
        }
        Ok(CurvatureFit { beta, smoothers })
    }

    /// Mean over the domain of the pointwise degrees of freedom, `1 + Σ_k [S_k]_tt`.
    fn trace_hat_curvature(&self, smoothers: &[CurvatureSmoother]) -> f64 {
        1.0 + smoothers
            .iter()
            .map(CurvatureSmoother::mean_leverage)
            .sum::<f64>()
    }

    /// Sandwich SE: Var β_j(t) = Σ_k U_jk² Σ_s [S_k]_{ts}² σ²(s) / Λ_k.
    fn beta_se_curvature(
        &self,
        smoothers: &[CurvatureSmoother],
        residuals: &FdMatrix,
        p_total: usize,
    ) -> FdMatrix {
        let (p, m) = (self.p, self.m);
        let df = (residuals.nrows() - p_total).max(1) as f64;
        let sigma2: Vec<f64> = (0..m)
            .map(|s| residuals.column(s).iter().map(|r| r * r).sum::<f64>() / df)
            .collect();
        let mut var = FdMatrix::zeros(p, m);
        for (k, smoother) in smoothers.iter().enumerate() {
            let acc = sandwich_diag(|e| smoother.apply(e), &sigma2);
            for j in 0..p {
                let w = self.u[j * p + k].powi(2) / self.eigvals[k];
                for t in 0..m {
                    var[(j, t)] += w * acc[t];
                }
            }
        }
        let se = var.as_slice().iter().map(|v| v.max(0.0).sqrt()).collect();
        FdMatrix::from_column_major(se, p, m).expect("same shape as var")
    }

    /// Prepend μ(t) = X̄(t) − Σ_j z̄_j β_j(t) as row 0 → (p+1) × m.
    fn full_coefficients(&self, beta: &FdMatrix) -> FdMatrix {
        let (p, m) = (self.p, self.m);
        let mut full = FdMatrix::zeros(p + 1, m);
        for t in 0..m {
            let mut mu = self.ybar[t];
            for j in 0..p {
                mu -= self.zbar[j] * beta[(j, t)];
                full[(j + 1, t)] = beta[(j, t)];
            }
            full[(0, t)] = mu;
        }
        full
    }

    /// Effective per-t degrees of freedom tr(H)/m = 1 + (1/m) Σ_k Λ_k tr((Λ_k I + λK)⁻¹).
    fn trace_hat(&self, factors: &[DirectionSolver]) -> f64 {
        let beta_df: f64 = factors
            .iter()
            .zip(&self.eigvals)
            .map(|(f, &ev)| ev * f.inverse_trace(self.m))
            .sum();
        1.0 + beta_df / self.m as f64
    }

    /// Sandwich SE: Var β_j(t) = Σ_k U_jk² Λ_k Σ_s [M_k⁻¹]_{ts}² σ²(s), M_k = Λ_k I + λK.
    fn beta_se(
        &self,
        factors: &[DirectionSolver],
        residuals: &FdMatrix,
        p_total: usize,
        n: usize,
    ) -> FdMatrix {
        let (p, m) = (self.p, self.m);
        let df = (n - p_total).max(1) as f64;
        let sigma2: Vec<f64> = (0..m)
            .map(|s| residuals.column(s).iter().map(|r| r * r).sum::<f64>() / df)
            .collect();
        let mut var = FdMatrix::zeros(p, m);
        for (k, solver) in factors.iter().enumerate() {
            let acc = sandwich_diag(|e| solver.solve(e), &sigma2);
            for j in 0..p {
                let w = self.u[j * p + k].powi(2) * self.eigvals[k];
                for t in 0..m {
                    var[(j, t)] += w * acc[t];
                }
            }
        }
        let mut se = FdMatrix::zeros(p, m);
        for j in 0..p {
            for t in 0..m {
                se[(j, t)] = var[(j, t)].max(0.0).sqrt();
            }
        }
        se
    }
}

/// diag(A Σ A') with Σ = diag(sigma2): Σ_s A_{ts}² σ²(s), via m products with the matrix `A`.
fn sandwich_diag(apply: impl Fn(&[f64]) -> Vec<f64>, sigma2: &[f64]) -> Vec<f64> {
    let m = sigma2.len();
    let mut acc = vec![0.0; m];
    let mut e = vec![0.0; m];
    for s in 0..m {
        e[s] = 1.0;
        let col = apply(&e);
        e[s] = 0.0;
        for t in 0..m {
            acc[t] += col[t] * col[t] * sigma2[s];
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// fosr_fpc: FPC-based function-on-scalar regression (matches R's fda.usc approach)
// ---------------------------------------------------------------------------

/// OLS regression of each FPC score on the design matrix.
///
/// Returns gamma_all\[comp\]\[coef\] = (X'X)^{-1} X' scores\[:,comp\].
fn regress_scores_on_design(
    design: &FdMatrix,
    scores: &FdMatrix,
    n: usize,
    k: usize,
    p_total: usize,
) -> Result<Vec<Vec<f64>>, FdarError> {
    let xtx = compute_xtx(design);
    let l = cholesky_factor(&xtx, p_total)?;

    let gamma_all: Vec<Vec<f64>> = (0..k)
        .map(|comp| {
            let mut xts = vec![0.0; p_total];
            for j in 0..p_total {
                for i in 0..n {
                    xts[j] += design[(i, j)] * scores[(i, comp)];
                }
            }
            cholesky_forward_back(&l, &xts, p_total)
        })
        .collect();
    Ok(gamma_all)
}

/// Reconstruct β_j(t) = Σ_k gamma\[comp\]\[1+j\] · φ_k(t) for each predictor j.
fn reconstruct_beta_fpc(
    gamma_all: &[Vec<f64>],
    rotation: &FdMatrix,
    p: usize,
    k: usize,
    m: usize,
) -> FdMatrix {
    let mut beta = FdMatrix::zeros(p, m);
    for j in 0..p {
        for t in 0..m {
            let mut val = 0.0;
            for comp in 0..k {
                val += gamma_all[comp][1 + j] * rotation[(t, comp)];
            }
            beta[(j, t)] = val;
        }
    }
    beta
}

/// Compute intercept function: μ(t) + Σ_k γ_intercept\[k\] · φ_k(t).
fn compute_intercept_fpc(
    mean: &[f64],
    gamma_all: &[Vec<f64>],
    rotation: &FdMatrix,
    k: usize,
    m: usize,
) -> Vec<f64> {
    let mut intercept = mean.to_vec();
    for t in 0..m {
        for comp in 0..k {
            intercept[t] += gamma_all[comp][0] * rotation[(t, comp)];
        }
    }
    intercept
}

/// Extract beta_scores from regression coefficients (L² coefficients / sqrt(m - 1)).
fn extract_beta_scores(gamma_all: &[Vec<f64>], p: usize, k: usize, m: usize) -> Vec<Vec<f64>> {
    let h = if m > 1 { 1.0 / (m - 1) as f64 } else { 1.0 };
    let score_scale = h.sqrt();
    (0..p)
        .map(|j| {
            (0..k)
                .map(|comp| gamma_all[comp][1 + j] * score_scale)
                .collect()
        })
        .collect()
}

/// FPC-based function-on-scalar regression.
///
/// Reduces the functional response to FPC scores, regresses each score on the
/// scalar predictors via OLS, then reconstructs β(t) from the loadings.
/// This matches R's `fdata2pc` + `lm(scores ~ x)` approach.
///
/// The curves are assumed to be observed on a uniform grid on `[0, 1]`. On another domain
/// `beta_scores` are off by the square root of its length, and on a non-uniform grid the components,
/// and so `beta` and `fitted`, differ; use [`fosr_fpc_with_argvals`] there.
///
/// # Arguments
/// * `data` - Functional response matrix (n × m)
/// * `predictors` - Scalar predictor matrix (n × p)
/// * `ncomp` - Number of FPC components to use
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero columns,
/// `predictors` row count does not match `data`, or `n < p + 2`.
/// Returns [`FdarError::InvalidParameter`] if `ncomp` is zero.
/// Returns [`FdarError::ComputationFailed`] if FPCA fails or the OLS
/// Cholesky factorization of X'X is singular.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fosr_fpc(
    data: &FdMatrix,
    predictors: &FdMatrix,
    ncomp: usize,
) -> Result<FosrFpcResult, FdarError> {
    fosr_fpc_with_argvals(data, predictors, &unit_grid(data.ncols()), ncomp)
}

/// [`fosr_fpc`] for curves observed on the grid `argvals`.
///
/// On a non-uniform grid `r_squared` weights the pointwise R² by the width of the grid cells.
/// `beta_scores` keep the scale of [`fosr_fpc`]: the coefficients of the L² scores divided by
/// `sqrt(m - 1)`. `beta_scores_l2` are these coefficients themselves.
///
/// `argvals` are the m evaluation points; the other arguments are those of [`fosr_fpc`],
/// which this function reproduces bit for bit on the uniform grid on `[0, 1]`.
///
/// # Errors
///
/// In addition to the errors of [`fosr_fpc`], returns [`FdarError::InvalidDimension`] if
/// `argvals.len() != m` and [`FdarError::InvalidParameter`] if `argvals` is not finite and
/// strictly increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fosr_fpc_with_argvals(
    data: &FdMatrix,
    predictors: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
) -> Result<FosrFpcResult, FdarError> {
    let (n, m) = data.shape();
    let p = predictors.ncols();
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 column (grid points)".to_string(),
            actual: "0 columns".to_string(),
        });
    }
    if predictors.nrows() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "predictors",
            expected: format!("{n} rows (matching data)"),
            actual: format!("{} rows", predictors.nrows()),
        });
    }
    if n < p + 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("at least {} observations (p + 2)", p + 2),
            actual: format!("{n} observations"),
        });
    }
    if ncomp == 0 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: "number of FPC components must be at least 1".to_string(),
        });
    }

    validate_argvals(argvals, m)?;

    let fpca = fdata_to_pc(data, ncomp, argvals)?;
    let k = fpca.scores.ncols();
    let p_total = p + 1;
    let design = build_fosr_design(predictors, n);

    let gamma_all = regress_scores_on_design(&design, &fpca.scores, n, k, p_total)?;
    let beta = reconstruct_beta_fpc(&gamma_all, &fpca.rotation, p, k, m);
    let intercept = compute_intercept_fpc(&fpca.mean, &gamma_all, &fpca.rotation, k, m);

    let (fitted, residuals) = compute_fosr_fpc_fitted(data, &intercept, &beta, predictors);
    let r_squared_t = pointwise_r_squared(data, &fitted);
    let r_squared = match relative_cell_widths(argvals) {
        Some(w) => {
            r_squared_t.iter().zip(&w).map(|(r, w)| r * w).sum::<f64>() / w.iter().sum::<f64>()
        }
        None => r_squared_t.iter().sum::<f64>() / m as f64,
    };
    let beta_scores = extract_beta_scores(&gamma_all, p, k, m);
    let beta_scores_l2 = (0..p)
        .map(|j| gamma_all.iter().map(|gamma| gamma[1 + j]).collect())
        .collect();

    Ok(FosrFpcResult {
        intercept,
        beta,
        fitted,
        residuals,
        r_squared_t,
        r_squared,
        beta_scores,
        beta_scores_l2,
        ncomp: k,
    })
}

/// Compute fitted values and residuals for FPC-based FOSR.
fn compute_fosr_fpc_fitted(
    data: &FdMatrix,
    intercept: &[f64],
    beta: &FdMatrix,
    predictors: &FdMatrix,
) -> (FdMatrix, FdMatrix) {
    let (n, m) = data.shape();
    let p = predictors.ncols();
    let mut fitted = FdMatrix::zeros(n, m);
    let mut residuals = FdMatrix::zeros(n, m);
    for i in 0..n {
        for t in 0..m {
            let mut yhat = intercept[t];
            for j in 0..p {
                yhat += predictors[(i, j)] * beta[(j, t)];
            }
            fitted[(i, t)] = yhat;
            residuals[(i, t)] = data[(i, t)] - yhat;
        }
    }
    (fitted, residuals)
}

/// Predict new functional responses from a fitted FOSR model.
///
/// # Arguments
/// * `result` - Fitted [`FosrResult`]
/// * `new_predictors` - New scalar predictors (n_new × p)
///
/// # Invalid input
///
/// If `new_predictors` does not have p columns, every predicted value is NaN. Use
/// [`try_predict_fosr`] to get an error instead.
#[must_use = "prediction result should not be discarded"]
pub fn predict_fosr(result: &FosrResult, new_predictors: &FdMatrix) -> FdMatrix {
    try_predict_fosr(result, new_predictors)
        .unwrap_or_else(|_| nan_matrix(new_predictors.nrows(), result.intercept.len()))
}

/// Fallible counterpart of [`predict_fosr`].
///
/// On valid input it returns exactly the same predictions as [`predict_fosr`] (bit for bit).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if the number of predictor columns does not match the
/// fitted model.
#[must_use = "prediction result should not be discarded"]
pub fn try_predict_fosr(
    result: &FosrResult,
    new_predictors: &FdMatrix,
) -> Result<FdMatrix, FdarError> {
    let n_new = new_predictors.nrows();
    let m = result.intercept.len();
    let p = result.beta.nrows();
    if new_predictors.ncols() != p {
        return Err(FdarError::InvalidDimension {
            parameter: "new_predictors",
            expected: format!("{p} columns (matching fitted model)"),
            actual: format!("{} columns", new_predictors.ncols()),
        });
    }

    let mut predicted = FdMatrix::zeros(n_new, m);
    for i in 0..n_new {
        for t in 0..m {
            let mut yhat = result.intercept[t];
            for j in 0..p {
                yhat += new_predictors[(i, j)] * result.beta[(j, t)];
            }
            predicted[(i, t)] = yhat;
        }
    }
    Ok(predicted)
}

// ---------------------------------------------------------------------------
// fanova: Functional ANOVA
// ---------------------------------------------------------------------------

/// Compute group means and overall mean.
///
/// `pub(crate)` so the inference module's `oneway_anova_vstat` can reuse the
/// exact same group-mean / overall-mean computation as `fanova`. Behavior is
/// unchanged — only the visibility was widened.
pub(crate) fn compute_group_means(
    data: &FdMatrix,
    groups: &[usize],
    labels: &[usize],
) -> (FdMatrix, Vec<f64>) {
    let (n, m) = data.shape();
    let k = labels.len();
    let mut group_means = FdMatrix::zeros(k, m);
    let mut counts = vec![0usize; k];

    for i in 0..n {
        let g = labels.iter().position(|&l| l == groups[i]).unwrap_or(0);
        counts[g] += 1;
        for t in 0..m {
            group_means[(g, t)] += data[(i, t)];
        }
    }
    for g in 0..k {
        if counts[g] > 0 {
            for t in 0..m {
                group_means[(g, t)] /= counts[g] as f64;
            }
        }
    }

    let overall_mean: Vec<f64> = (0..m)
        .map(|t| (0..n).map(|i| data[(i, t)]).sum::<f64>() / n as f64)
        .collect();

    (group_means, overall_mean)
}

/// Compute pointwise F-statistic.
fn pointwise_f_statistic(
    data: &FdMatrix,
    groups: &[usize],
    labels: &[usize],
    group_means: &FdMatrix,
    overall_mean: &[f64],
) -> Vec<f64> {
    let (n, m) = data.shape();
    let k = labels.len();
    let mut counts = vec![0usize; k];
    for &g in groups {
        let idx = labels.iter().position(|&l| l == g).unwrap_or(0);
        counts[idx] += 1;
    }

    (0..m)
        .map(|t| {
            let ss_between: f64 = (0..k)
                .map(|g| counts[g] as f64 * (group_means[(g, t)] - overall_mean[t]).powi(2))
                .sum();
            let ss_within: f64 = (0..n)
                .map(|i| {
                    let g = labels.iter().position(|&l| l == groups[i]).unwrap_or(0);
                    (data[(i, t)] - group_means[(g, t)]).powi(2)
                })
                .sum();
            let ms_between = ss_between / (k as f64 - 1.0).max(1.0);
            let ms_within = ss_within / (n as f64 - k as f64).max(1.0);
            let raw: f64 = (0..n).map(|i| data[(i, t)].powi(2)).sum();
            if crate::linalg::varies(ss_within, raw) {
                ms_between / ms_within
            } else {
                0.0
            }
        })
        .collect()
}

/// Compute global test statistic (integrated F).
fn global_f_statistic(f_t: &[f64]) -> f64 {
    f_t.iter().sum::<f64>() / f_t.len() as f64
}

/// Integrated F-statistic for a grouped functional dataset.
///
/// Shared core of the permutation-F machinery: computes group means, the
/// pointwise F-statistic, and reduces it to the integrated (mean-over-grid)
/// global statistic. Reused by [`fanova_seeded`] and by the inference module's
/// `f_perm_test` so the integrated-F math is defined in exactly one place.
///
/// * `data` — Functional response matrix (n × m).
/// * `groups` — Integer group label for each row (length n).
/// * `labels` — Sorted, deduplicated set of distinct group labels present.
pub(crate) fn integrated_f_statistic(data: &FdMatrix, groups: &[usize], labels: &[usize]) -> f64 {
    let (group_means, overall_mean) = compute_group_means(data, groups, labels);
    let f_t = pointwise_f_statistic(data, groups, labels, &group_means, &overall_mean);
    global_f_statistic(&f_t)
}

/// Functional ANOVA with an explicit permutation seed (reproducible p-values).
///
/// Tests whether groups have different mean curves via a permutation-based global test with the
/// integrated F-statistic. The `seed` initializes the permutation RNG, so repeated calls with the
/// same `seed` yield identical p-values, and distinct seeds give independent permutation draws.
///
/// # Note on the RNG
///
/// This function deliberately keeps `fanova`'s original hand-rolled linear congruential generator
/// (LCG: multiplier `6_364_136_223_846_793_005`, increment `1`, bit-extract `(state >> 33) % (i+1)`)
/// rather than `StdRng`, so that `fanova_seeded(data, groups, n_perm, 42)` reproduces the historical
/// `fanova` output **bit-identically**. This diverges from the sibling seeded functions
/// (`frechet_anova`, `t_perm_test`, `f_perm_test`) which use `StdRng`; unifying on `StdRng` here
/// would change the permutation stream (and hence the p-value) and is therefore deferred to APIB-01
/// as a breaking behavior change.
///
/// # Arguments
/// * `data` - Functional response matrix (n × m)
/// * `groups` - Group labels for each observation (length n, integer-coded)
/// * `n_perm` - Number of permutations for the global test
/// * `seed` - Seed for the permutation RNG (reproducibility)
///
/// # Returns
/// [`FanovaResult`] with group means, F-statistics, and permutation p-value
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if `data` has zero columns,
/// `groups.len()` does not match the number of rows in `data`, or `n < 3`.
/// Returns [`FdarError::InvalidParameter`] if fewer than 2 distinct groups
/// are present.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fanova_seeded(
    data: &FdMatrix,
    groups: &[usize],
    n_perm: usize,
    seed: u64,
) -> Result<FanovaResult, FdarError> {
    let (n, m) = data.shape();
    if m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 column (grid points)".to_string(),
            actual: "0 columns".to_string(),
        });
    }
    if groups.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "groups",
            expected: format!("{n} elements (matching data rows)"),
            actual: format!("{} elements", groups.len()),
        });
    }
    if n < 3 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 3 observations".to_string(),
            actual: format!("{n} observations"),
        });
    }

    let mut labels: Vec<usize> = groups.to_vec();
    labels.sort_unstable();
    labels.dedup();
    let n_groups = labels.len();
    if n_groups < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "groups",
            message: format!("at least 2 distinct groups required, but only {n_groups} found"),
        });
    }

    let (group_means, overall_mean) = compute_group_means(data, groups, &labels);
    let f_t = pointwise_f_statistic(data, groups, &labels, &group_means, &overall_mean);
    let observed_stat = global_f_statistic(&f_t);

    // Permutation test
    let n_perm = n_perm.max(1);
    let mut n_ge = 0usize;
    let mut perm_groups = groups.to_vec();

    // Simple LCG for reproducibility without requiring rand. The `seed` threads directly into the
    // LCG state; `seed = 42` reproduces the historical `fanova` permutation stream bit-identically.
    // NOT migrated to permutation_test::permutation_pvalue — that helper assumes the StdRng contract;
    // migrating would change the p-value. StdRng unification is deferred to APIB-01.
    let mut rng_state: u64 = seed;
    for _ in 0..n_perm {
        // Fisher-Yates shuffle with LCG
        for i in (1..n).rev() {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let j = (rng_state >> 33) as usize % (i + 1);
            perm_groups.swap(i, j);
        }

        let perm_stat = integrated_f_statistic(data, &perm_groups, &labels);
        if perm_stat >= observed_stat {
            n_ge += 1;
        }
    }

    let p_value = (n_ge as f64 + 1.0) / (n_perm as f64 + 1.0);

    Ok(FanovaResult {
        group_means,
        overall_mean,
        f_statistic_t: f_t,
        global_statistic: observed_stat,
        p_value,
        n_perm,
        n_groups,
        group_labels: labels,
    })
}

impl FosrResult {
    /// Predict functional responses for new predictors. Delegates to [`predict_fosr`].
    pub fn predict(&self, new_predictors: &FdMatrix) -> FdMatrix {
        predict_fosr(self, new_predictors)
    }

    /// Fallible counterpart of [`predict`](Self::predict). Delegates to [`try_predict_fosr`].
    ///
    /// # Errors
    ///
    /// Returns [`FdarError::InvalidDimension`] if the number of predictor columns does not match
    /// the fitted model.
    pub fn try_predict(&self, new_predictors: &FdMatrix) -> Result<FdMatrix, FdarError> {
        try_predict_fosr(self, new_predictors)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::uniform_grid;
    use std::f64::consts::PI;

    fn generate_fosr_data(n: usize, m: usize) -> (FdMatrix, FdMatrix) {
        let t = uniform_grid(m);
        let mut y = FdMatrix::zeros(n, m);
        let mut z = FdMatrix::zeros(n, 2);

        for i in 0..n {
            let age = (i as f64) / (n as f64);
            let group = if i % 2 == 0 { 1.0 } else { 0.0 };
            z[(i, 0)] = age;
            z[(i, 1)] = group;
            for j in 0..m {
                // True model: μ(t) + age * β₁(t) + group * β₂(t)
                let mu = (2.0 * PI * t[j]).sin();
                let beta1 = t[j]; // Linear coefficient for age
                let beta2 = (4.0 * PI * t[j]).cos(); // Oscillating for group
                y[(i, j)] = mu
                    + age * beta1
                    + group * beta2
                    + 0.05 * ((i * 13 + j * 7) % 100) as f64 / 100.0;
            }
        }
        (y, z)
    }

    // ----- FOSR tests -----

    #[test]
    fn test_fosr_basic() {
        let (y, z) = generate_fosr_data(30, 50);
        let result = fosr(&y, &z, 0.0);
        assert!(result.is_ok());
        let fit = result.unwrap();
        assert_eq!(fit.intercept.len(), 50);
        assert_eq!(fit.beta.shape(), (2, 50));
        assert_eq!(fit.fitted.shape(), (30, 50));
        assert_eq!(fit.residuals.shape(), (30, 50));
        assert!(fit.r_squared >= 0.0);
    }

    #[test]
    fn test_fosr_with_penalty() {
        let (y, z) = generate_fosr_data(30, 50);
        let fit0 = fosr(&y, &z, 0.0).unwrap();
        let fit1 = fosr(&y, &z, 1.0).unwrap();
        // Both should produce valid results
        assert_eq!(fit0.beta.shape(), (2, 50));
        assert_eq!(fit1.beta.shape(), (2, 50));
    }

    #[test]
    fn test_fosr_auto_lambda() {
        let (y, z) = generate_fosr_data(30, 50);
        let fit = fosr(&y, &z, -1.0).unwrap();
        assert!(fit.lambda >= 0.0);
    }

    #[test]
    fn test_fosr_fitted_plus_residuals_equals_y() {
        let (y, z) = generate_fosr_data(30, 50);
        let fit = fosr(&y, &z, 0.0).unwrap();
        for i in 0..30 {
            for t in 0..50 {
                let reconstructed = fit.fitted[(i, t)] + fit.residuals[(i, t)];
                assert!(
                    (reconstructed - y[(i, t)]).abs() < 1e-10,
                    "ŷ + r should equal y at ({}, {})",
                    i,
                    t
                );
            }
        }
    }

    #[test]
    fn test_fosr_pointwise_r_squared_valid() {
        let (y, z) = generate_fosr_data(30, 50);
        let fit = fosr(&y, &z, 0.0).unwrap();
        for &r2 in &fit.r_squared_t {
            assert!(
                (-0.01..=1.0 + 1e-10).contains(&r2),
                "R²(t) out of range: {}",
                r2
            );
        }
    }

    #[test]
    fn test_fosr_se_positive() {
        let (y, z) = generate_fosr_data(30, 50);
        let fit = fosr(&y, &z, 0.0).unwrap();
        for j in 0..2 {
            for t in 0..50 {
                assert!(
                    fit.beta_se[(j, t)] >= 0.0 && fit.beta_se[(j, t)].is_finite(),
                    "SE should be non-negative finite"
                );
            }
        }
    }

    #[test]
    fn test_fosr_invalid_input() {
        let y = FdMatrix::zeros(2, 50);
        let z = FdMatrix::zeros(2, 1);
        assert!(fosr(&y, &z, 0.0).is_err());
    }

    // ----- GH #108: roughness penalty along t -----

    /// Verbatim copy of the pre-#108 solver (penalty across the coefficient
    /// index), used only to pin λ = 0 bit-identity.
    fn legacy_fosr_lambda0(y: &FdMatrix, z: &FdMatrix) -> (FdMatrix, FdMatrix, f64) {
        let (n, m) = y.shape();
        let design = build_fosr_design(z, n);
        let p = design.ncols();
        let xtx = compute_xtx(&design);
        let xty = compute_xty_matrix(&design, y);
        let penalty = penalty_matrix(p);
        let lambda = 0.0;
        let mut a = vec![0.0; p * p];
        for i in 0..p * p {
            a[i] = xtx[i] + lambda * penalty[i];
        }
        let l = cholesky_factor(&a, p).unwrap();
        let mut beta = FdMatrix::zeros(p, m);
        for t in 0..m {
            let b: Vec<f64> = (0..p).map(|j| xty[(j, t)]).collect();
            let x = cholesky_forward_back(&l, &b, p);
            for j in 0..p {
                beta[(j, t)] = x[j];
            }
        }
        let (_, residuals) = compute_fosr_fitted(&design, &beta, y);
        let a_inv_diag: Vec<f64> = (0..p)
            .map(|j| {
                let mut ej = vec![0.0; p];
                ej[j] = 1.0;
                cholesky_forward_back(&l, &ej, p)[j]
            })
            .collect();
        let df = (n - p).max(1) as f64;
        let mut se = FdMatrix::zeros(p, m);
        for t in 0..m {
            let s2: f64 = (0..n).map(|i| residuals[(i, t)].powi(2)).sum::<f64>() / df;
            for j in 0..p {
                se[(j, t)] = (s2 * a_inv_diag[j]).max(0.0).sqrt();
            }
        }
        let mut trace = 0.0;
        for j in 0..p {
            let col: Vec<f64> = (0..p).map(|i| xtx[i * p + j]).collect();
            trace += cholesky_forward_back(&l, &col, p)[j];
        }
        let gcv = compute_fosr_gcv(&residuals, trace.min(n as f64));
        (beta, se, gcv)
    }

    /// Issue #108 reproducer data: Y = sin(2πt) + z1 cos(2πt) + z2 t + 0.3 ε.
    fn issue108_data(seed: u64, noise: f64) -> (FdMatrix, FdMatrix, Vec<f64>) {
        use rand::{rngs::StdRng, SeedableRng};
        use rand_distr::{Distribution, StandardNormal};
        let (n, m) = (40, 50);
        let t = uniform_grid(m);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut z = FdMatrix::zeros(n, 2);
        for i in 0..n {
            for j in 0..2 {
                z[(i, j)] = StandardNormal.sample(&mut rng);
            }
        }
        let mut y = FdMatrix::zeros(n, m);
        for i in 0..n {
            for k in 0..m {
                let e: f64 = StandardNormal.sample(&mut rng);
                y[(i, k)] = (2.0 * PI * t[k]).sin()
                    + z[(i, 0)] * (2.0 * PI * t[k]).cos()
                    + z[(i, 1)] * t[k]
                    + noise * e;
            }
        }
        (y, z, t)
    }

    fn first_cols(z: &FdMatrix, p: usize) -> FdMatrix {
        let n = z.nrows();
        let mut out = FdMatrix::zeros(n, p);
        for i in 0..n {
            for j in 0..p {
                out[(i, j)] = z[(i, j)];
            }
        }
        out
    }

    /// Σ_j Σ_t (Δ²β_j)² — the quantity the penalty controls.
    fn sq_roughness(beta: &FdMatrix) -> f64 {
        let (p, m) = beta.shape();
        (0..p)
            .flat_map(|j| {
                (1..m - 1).map(move |t| {
                    (beta[(j, t + 1)] - 2.0 * beta[(j, t)] + beta[(j, t - 1)]).powi(2)
                })
            })
            .sum()
    }

    /// Σ |Δ²β| — the issue's roughness measure.
    fn abs_roughness(beta: &FdMatrix) -> f64 {
        let (p, m) = beta.shape();
        (0..p)
            .flat_map(|j| {
                (1..m - 1)
                    .map(move |t| (beta[(j, t + 1)] - 2.0 * beta[(j, t)] + beta[(j, t - 1)]).abs())
            })
            .sum()
    }

    #[test]
    fn test_fosr_lambda0_bit_identical_to_legacy() {
        for (y, z) in [generate_fosr_data(30, 50), {
            let (y, z, _) = issue108_data(0, 0.3);
            (y, z)
        }] {
            let fit = fosr(&y, &z, 0.0).unwrap();
            let (beta, se, gcv) = legacy_fosr_lambda0(&y, &z);
            let (p, m) = fit.beta.shape();
            for t in 0..m {
                assert_eq!(fit.intercept[t].to_bits(), beta[(0, t)].to_bits());
                for j in 0..p {
                    assert_eq!(fit.beta[(j, t)].to_bits(), beta[(j + 1, t)].to_bits());
                    assert_eq!(fit.beta_se[(j, t)].to_bits(), se[(j + 1, t)].to_bits());
                }
            }
            assert_eq!(fit.gcv.to_bits(), gcv.to_bits());
            assert_eq!(fit.lambda, 0.0);
        }
    }

    #[test]
    fn test_fosr_roughness_decreases_with_lambda_p1_p2() {
        let (y, z, _) = issue108_data(0, 0.3);
        for p in [1, 2] {
            let zp = first_cols(&z, p);
            let mut prev_sq = f64::INFINITY;
            let mut prev_abs = f64::INFINITY;
            let mut prev_r2 = f64::INFINITY;
            let mut fits = Vec::new();
            for lam in [0.0, 1.0, 10.0, 100.0, 1e3, 1e4, 1e6] {
                let fit = fosr(&y, &zp, lam).unwrap();
                let sq = sq_roughness(&fit.beta);
                let ab = abs_roughness(&fit.beta);
                assert!(sq < prev_sq, "p={p} λ={lam}: Σ(Δ²β)² {sq} !< {prev_sq}");
                assert!(ab < prev_abs, "p={p} λ={lam}: Σ|Δ²β| {ab} !< {prev_abs}");
                // In-sample R² can only fall as the penalty grows.
                assert!(fit.r_squared <= prev_r2 + 1e-12, "p={p} λ={lam}");
                prev_sq = sq;
                prev_abs = ab;
                prev_r2 = fit.r_squared;
                fits.push(fit);
            }
            // λ really acts for p = 1 (the bug made it a no-op).
            assert!(sq_roughness(&fits[3].beta) < 0.2 * sq_roughness(&fits[0].beta));
            // ...while the fit barely degrades at moderate λ.
            assert!(fits[0].r_squared - fits[3].r_squared < 0.05, "p={p}");
        }
    }

    #[test]
    fn test_fosr_large_lambda_gives_linear_beta() {
        let (y, z, t) = issue108_data(1, 0.3);
        for p in [1, 2] {
            let zp = first_cols(&z, p);
            let fit = fosr(&y, &zp, 1e12).unwrap();
            let fit0 = fosr(&y, &zp, 0.0).unwrap();
            for j in 0..p {
                let b: Vec<f64> = (0..t.len()).map(|k| fit.beta[(j, k)]).collect();
                let max_d2 = (1..t.len() - 1)
                    .map(|k| (b[k + 1] - 2.0 * b[k] + b[k - 1]).abs())
                    .fold(0.0, f64::max);
                let range = b.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                assert!(max_d2 < 1e-6 * range.max(1.0), "p={p} j={j}: {max_d2}");
            }
            // The linear limit is the least-squares projection of the OLS fit
            // onto linear functions → smaller roughness, finite, sane fit.
            assert!(fit.r_squared.is_finite() && fit.r_squared <= fit0.r_squared);
        }
    }

    #[test]
    fn test_fosr_moderate_lambda_improves_estimation_error() {
        // Average over replicates: ∫(β̂ − β)² for the smooth truth
        // β_1 = cos(2πt), β_2 = t.
        let mut err0 = 0.0;
        let mut err_mod = 0.0;
        let mut err_gcv = 0.0;
        for seed in 10..20 {
            let (y, z, t) = issue108_data(seed, 1.0);
            let err = |fit: &FosrResult| -> f64 {
                (0..t.len())
                    .map(|k| {
                        (fit.beta[(0, k)] - (2.0 * PI * t[k]).cos()).powi(2)
                            + (fit.beta[(1, k)] - t[k]).powi(2)
                    })
                    .sum::<f64>()
            };
            err0 += err(&fosr(&y, &z, 0.0).unwrap());
            err_mod += err(&fosr(&y, &z, 100.0).unwrap());
            let g = fosr(&y, &z, -1.0).unwrap();
            assert!(g.lambda > 0.0, "GCV should pick λ > 0 on noisy data");
            err_gcv += err(&g);
        }
        assert!(err_mod < 0.6 * err0, "moderate λ: {err_mod} vs OLS {err0}");
        assert!(err_gcv < 0.8 * err0, "GCV λ: {err_gcv} vs OLS {err0}");
    }

    /// Reference: dense Kronecker solve in R 4.6.1 (independent implementation):
    /// Zc <- scale(Z, scale=FALSE); K <- crossprod(diff(diag(m), differences=2))
    /// A <- kronecker(diag(m), crossprod(Zc)) + lam*kronecker(K, diag(p))
    /// B <- matrix(solve(A, as.vector(crossprod(Zc, Y))), p, m)
    /// mu <- colMeans(Y) - colMeans(Z) %*% B
    /// trH <- 1 + tr(solve(A, kronecker(diag(m), crossprod(Zc))))/m; gcv from trH
    /// se: sqrt(diag(A^-1 (diag(s2) ⊗ Zc'Zc) A^-1)), s2 = colSums(R^2)/(n-p-1)
    #[test]
    fn test_fosr_matches_dense_kronecker_reference_r() {
        let (n, m, p) = (8, 7, 2);
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut z = FdMatrix::zeros(n, p);
        let mut y = FdMatrix::zeros(n, m);
        for i in 0..n {
            z[(i, 0)] = ((i + 1) as f64).sin();
            z[(i, 1)] = (2.0 * i as f64 + 0.5).cos();
            for j in 0..m {
                y[(i, j)] = ((i * 7 + j * 3) % 11) as f64 / 10.0
                    + z[(i, 0)] * t[j]
                    + z[(i, 1)] * t[j] * t[j];
            }
        }
        let fit = fosr(&y, &z, 0.5).unwrap();
        let beta0 = [
            -9.048599010697612e-02,
            1.621490102047284e-01,
            3.056589625228932e-01,
            5.561782182068431e-01,
            7.516554261271946e-01,
            7.419174122899533e-01,
            9.063984121774961e-01,
        ];
        let beta1 = [
            2.648098524017721e-02,
            -2.132779105688132e-01,
            1.675398918859882e-01,
            4.53682033020983e-01,
            3.672002286609011e-01,
            5.645088352759288e-01,
            1.074478833221207e+00,
        ];
        let mu = [
            5.411044541831082e-01,
            5.631518545161097e-01,
            4.399632733550017e-01,
            4.412875089891632e-01,
            4.750419938154176e-01,
            5.367523894913635e-01,
            5.517601844386136e-01,
        ];
        let se0 = [
            1.773277767409479e-01,
            8.30910774490215e-02,
            1.278708043760136e-01,
            1.003167328671765e-01,
            1.317833862457342e-01,
            1.294660048924091e-01,
            1.668286977955271e-01,
        ];
        let se1 = [
            1.799873874088207e-01,
            8.433045286843562e-02,
            1.292342664711186e-01,
            1.016710833269141e-01,
            1.332831050092142e-01,
            1.309490646359235e-01,
            1.693771106465902e-01,
        ];
        for k in 0..m {
            assert!((fit.beta[(0, k)] - beta0[k]).abs() < 1e-10);
            assert!((fit.beta[(1, k)] - beta1[k]).abs() < 1e-10);
            assert!((fit.intercept[k] - mu[k]).abs() < 1e-10);
            assert!((fit.beta_se[(0, k)] - se0[k]).abs() < 1e-10);
            assert!((fit.beta_se[(1, k)] - se1[k]).abs() < 1e-10);
        }
        assert!((fit.gcv - 1.543380860196601e-01).abs() < 1e-10);
    }

    #[test]
    fn test_band_ldl_matches_dense() {
        let m = 9;
        let band = SecondDiffBand::new(m);
        let k = penalty_matrix(m);
        let (a, lam) = (2.5, 3.0);
        let mut dense = k.iter().map(|v| lam * v).collect::<Vec<_>>();
        for i in 0..m {
            dense[i * m + i] += a;
        }
        let ldl = BandLdl::new(&band, a, lam).unwrap();
        let l = cholesky_factor(&dense, m).unwrap();
        let b: Vec<f64> = (0..m).map(|i| (i as f64 * 0.7).sin()).collect();
        let x1 = ldl.solve(&b);
        let x2 = cholesky_forward_back(&l, &b, m);
        let mut tr = 0.0;
        for i in 0..m {
            assert!((x1[i] - x2[i]).abs() < 1e-12);
            let mut e = vec![0.0; m];
            e[i] = 1.0;
            tr += cholesky_forward_back(&l, &e, m)[i];
        }
        assert!((ldl.inverse_trace() - tr).abs() < 1e-12);
    }

    #[test]
    fn test_fosr_penalized_shift_equivariant() {
        // μ(t) unpenalised ⇒ shifting a predictor leaves β unchanged.
        let (y, z, _) = issue108_data(3, 0.3);
        let mut zs = z.clone();
        for i in 0..zs.nrows() {
            zs[(i, 0)] += 5.0;
        }
        let a = fosr(&y, &z, 50.0).unwrap();
        let b = fosr(&y, &zs, 50.0).unwrap();
        for t in 0..y.ncols() {
            for j in 0..2 {
                assert!((a.beta[(j, t)] - b.beta[(j, t)]).abs() < 1e-10);
            }
            assert!((a.fitted[(0, t)] - b.fitted[(0, t)]).abs() < 1e-10);
        }
    }

    #[test]
    fn test_fosr_intercept_column_rejected_with_clear_error() {
        let (y, z, _) = issue108_data(0, 0.3);
        let n = y.nrows();
        let mut z1 = FdMatrix::zeros(n, 3);
        for i in 0..n {
            z1[(i, 0)] = 1.0;
            z1[(i, 1)] = z[(i, 0)];
            z1[(i, 2)] = z[(i, 1)];
        }
        match fosr(&y, &z1, 0.0) {
            Err(FdarError::InvalidParameter { message, .. }) => {
                assert!(message.contains("intercept"), "{message}");
            }
            other => panic!("expected InvalidParameter, got {other:?}"),
        }
        // Collinear (non-constant) columns: fosr-specific rank message.
        let mut zc = FdMatrix::zeros(n, 2);
        for i in 0..n {
            zc[(i, 0)] = z[(i, 0)];
            zc[(i, 1)] = 2.0 * z[(i, 0)] + 1.0;
        }
        for lam in [0.0, 1.0] {
            match fosr(&y, &zc, lam) {
                Err(FdarError::ComputationFailed { detail, .. }) => {
                    assert!(detail.contains("rank-deficient"), "{detail}");
                }
                other => panic!("expected ComputationFailed, got {other:?}"),
            }
        }
    }

    // ----- predict_fosr tests -----

    #[test]
    fn test_predict_fosr_on_training_data() {
        let (y, z) = generate_fosr_data(30, 50);
        let fit = fosr(&y, &z, 0.0).unwrap();
        let preds = predict_fosr(&fit, &z);
        assert_eq!(preds.shape(), (30, 50));
        for i in 0..30 {
            for t in 0..50 {
                assert!(
                    (preds[(i, t)] - fit.fitted[(i, t)]).abs() < 1e-8,
                    "Prediction on training data should match fitted"
                );
            }
        }
    }

    // ----- FANOVA tests -----

    // Pins the legacy seed-42 `fanova` behavior on purpose — keep the explicit seed 42.
    #[test]
    fn test_fanova_two_groups() {
        let n = 40;
        let m = 50;
        let t = uniform_grid(m);

        let mut data = FdMatrix::zeros(n, m);
        let mut groups = vec![0usize; n];
        for i in 0..n {
            groups[i] = if i < n / 2 { 0 } else { 1 };
            for j in 0..m {
                let base = (2.0 * PI * t[j]).sin();
                let effect = if groups[i] == 1 { 0.5 * t[j] } else { 0.0 };
                data[(i, j)] = base + effect + 0.01 * (i as f64 * 0.1).sin();
            }
        }

        let result = fanova_seeded(&data, &groups, 200, 42);
        assert!(result.is_ok());
        let res = result.unwrap();
        assert_eq!(res.n_groups, 2);
        assert_eq!(res.group_means.shape(), (2, m));
        assert_eq!(res.f_statistic_t.len(), m);
        assert!(res.p_value >= 0.0 && res.p_value <= 1.0);
        // With a real group effect, p should be small
        assert!(
            res.p_value < 0.1,
            "Should detect group effect, got p={}",
            res.p_value
        );
    }

    // Pins the legacy seed-42 `fanova` behavior on purpose — keep the explicit seed 42.
    #[test]
    fn test_fanova_no_effect() {
        let n = 40;
        let m = 50;
        let t = uniform_grid(m);

        let mut data = FdMatrix::zeros(n, m);
        let mut groups = vec![0usize; n];
        for i in 0..n {
            groups[i] = if i < n / 2 { 0 } else { 1 };
            for j in 0..m {
                // Same distribution for both groups
                data[(i, j)] =
                    (2.0 * PI * t[j]).sin() + 0.1 * ((i * 7 + j * 3) % 100) as f64 / 100.0;
            }
        }

        let result = fanova_seeded(&data, &groups, 200, 42);
        assert!(result.is_ok());
        let res = result.unwrap();
        // Without group effect, p should be large
        assert!(
            res.p_value > 0.05,
            "Should not detect effect, got p={}",
            res.p_value
        );
    }

    // Pins the legacy seed-42 `fanova` behavior on purpose — keep the explicit seed 42.
    #[test]
    fn test_fanova_three_groups() {
        let n = 30;
        let m = 50;
        let t = uniform_grid(m);

        let mut data = FdMatrix::zeros(n, m);
        let mut groups = vec![0usize; n];
        for i in 0..n {
            groups[i] = i % 3;
            for j in 0..m {
                let effect = match groups[i] {
                    0 => 0.0,
                    1 => 0.5 * t[j],
                    _ => -0.3 * (2.0 * PI * t[j]).cos(),
                };
                data[(i, j)] = (2.0 * PI * t[j]).sin() + effect + 0.01 * (i as f64 * 0.1).sin();
            }
        }

        let result = fanova_seeded(&data, &groups, 200, 42);
        assert!(result.is_ok());
        let res = result.unwrap();
        assert_eq!(res.n_groups, 3);
    }

    // Pins the legacy seed-42 `fanova` behavior on purpose — keep the explicit seed 42.
    #[test]
    fn test_fanova_invalid_input() {
        let data = FdMatrix::zeros(10, 50);
        let groups = vec![0; 10]; // Only one group
        assert!(fanova_seeded(&data, &groups, 100, 42).is_err());

        let groups = vec![0; 5]; // Wrong length
        assert!(fanova_seeded(&data, &groups, 100, 42).is_err());
    }
}
