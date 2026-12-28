//! Functional quantile regression on FPC scores.

use super::check_loss::CheckLoss;
use super::{
    build_design_matrix, clear_rounding_scores, compute_fitted, ols_solve, recover_beta_t,
    resolve_ncomp, validate_fregre_inputs,
};
use crate::error::FdarError;
use crate::grid::validate_argvals;
use crate::iter_maybe_parallel;
use crate::linalg::{check_finite_input, check_finite_regression};
use crate::matrix::FdMatrix;
use crate::new_data::{check_covariates, check_grid_length};
use crate::regression::{fdata_to_pc, FpcaResult};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Result of [`fregre_quantile`]. Matrices have one row or column per quantile level, in the order of `levels`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct FregreQuantileResult {
    /// Quantile levels τ (length L).
    pub levels: Vec<f64>,
    /// Intercept α(τ) of every level: the quantile for the mean curve and covariates 0 (length L).
    pub intercepts: Vec<f64>,
    /// Coefficient functions β(t, τ), one row per level (L × m).
    pub beta_t: FdMatrix,
    /// Coefficients of the scalar covariates, one row per level (L × p).
    pub gamma: FdMatrix,
    /// All coefficients, one row per level: intercept, FPC scores, scalar covariates (L × (1 + ncomp + p)).
    pub coefficients: FdMatrix,
    /// Fitted quantiles, one column per level (n × L). They can cross, see [`fregre_quantile`].
    pub fitted_values: FdMatrix,
    /// Residuals `y − fitted_values` (n × L).
    pub residuals: FdMatrix,
    /// Minimum of the check loss `Σᵢ ρ_τ(rᵢ)`, with `ρ_τ(r) = τ r` for `r ≥ 0` and `(τ − 1) r` for `r < 0` (length L).
    pub check_loss: Vec<f64>,
    /// `1 − check_loss / loss of the quantile without predictors` (Koenker & Machado 1999), the counterpart of R²
    /// (length L). 0 if the responses are constant.
    pub pseudo_r_squared: Vec<f64>,
    /// Number of FPC components used.
    pub ncomp: usize,
    /// FPCA result (for projecting new data).
    pub fpca: FpcaResult,
    /// Evaluation points of the curves (length m).
    pub argvals: Vec<f64>,
}

/// What [`predict_fregre_quantile`] does if the predicted quantiles of a curve cross, that is, if one for a higher
/// level is lower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CrossingQuantiles {
    /// Return the quantiles of the fitted models as they are.
    #[default]
    Keep,
    /// Sort the predicted quantiles of every curve in increasing order (Chernozhukov, Fernández-Val & Galichon 2010).
    /// Quantiles that do not cross stay the same. The result depends on the levels of the fit.
    Rearrange,
}

fn check_levels(levels: &[f64]) -> Result<(), FdarError> {
    let invalid = |message: String| {
        Err(FdarError::InvalidParameter {
            parameter: "levels",
            message,
        })
    };
    if levels.is_empty() {
        return invalid("must have at least one quantile level".to_string());
    }
    if let Some(l) = levels.iter().find(|&&l| !(l > 0.0 && l < 1.0)) {
        return invalid(format!("must be between 0 and 1, got {l}"));
    }
    if let Some(w) = levels.windows(2).find(|w| w[1] <= w[0]) {
        return invalid(format!("must be increasing, got {} after {}", w[1], w[0]));
    }
    Ok(())
}

/// Mean, and root mean square of the deviations from it (1 if they are all 0).
fn mean_and_scale(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let scale = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    (mean, if scale > 0.0 { scale } else { 1.0 })
}

fn check_loss(residuals: impl Iterator<Item = f64>, tau: f64) -> f64 {
    residuals
        .map(|r| if r < 0.0 { (tau - 1.0) * r } else { tau * r })
        .sum()
}

/// The design with columns of mean 0 and mean square 1 after the intercept, and how to undo this.
struct Standardized {
    problem: CheckLoss,
    columns: Vec<(f64, f64)>,
    response: (f64, f64),
}

impl Standardized {
    fn new(design: &FdMatrix, y: &[f64]) -> Result<Self, FdarError> {
        let (n, p) = design.shape();
        let mut columns = vec![(0.0, 1.0)];
        columns.extend((1..p).map(|j| mean_and_scale(design.column(j))));
        let response = mean_and_scale(y);
        let finite = |&(mean, scale): &(f64, f64)| mean.is_finite() && scale.is_finite();
        if !columns.iter().chain([&response]).all(finite) {
            return Err(FdarError::ComputationFailed {
                operation: "fregre_quantile",
                detail: "the squares of the values overflow; use other units".to_string(),
            });
        }
        let mut x = Vec::with_capacity(n * p);
        for i in 0..n {
            x.extend(
                columns
                    .iter()
                    .enumerate()
                    .map(|(j, (mean, scale))| (design[(i, j)] - mean) / scale),
            );
        }
        let y = y.iter().map(|v| (v - response.0) / response.1).collect();
        Ok(Self {
            problem: CheckLoss::new(x, y, p),
            columns,
            response,
        })
    }

    /// Coefficients for the original design. `ols` are the residuals of the least squares fit.
    fn minimize(&self, tau: f64, ols: &[f64]) -> Result<Vec<f64>, FdarError> {
        let start = sample_quantile(ols, tau);
        let guess: Vec<f64> = ols.iter().map(|r| r - start).collect();
        let mut b = self.problem.minimize(tau, &guess)?;
        let (y_mean, y_scale) = self.response;
        b[0] = y_mean + y_scale * b[0];
        for (j, (mean, scale)) in self.columns.iter().enumerate().skip(1) {
            b[j] *= y_scale / scale;
            b[0] -= b[j] * mean;
        }
        Ok(b)
    }
}

/// The smallest value with at least the share `tau` of the values at or below it. It minimizes the check loss.
fn sample_quantile(values: &[f64], tau: f64) -> f64 {
    let mut sorted = values.to_vec();
    crate::helpers::sort_nan_safe(&mut sorted);
    let n = sorted.len();
    // An integer n τ can be slightly larger after rounding.
    let rank = (n as f64 * tau * (1.0 - 1e-14)).ceil() as usize;
    sorted[rank.clamp(1, n) - 1]
}

/// Functional quantile regression: conditional quantiles of a scalar response given a curve and scalar covariates.
///
/// For every level τ the model is `Q_τ(y | X, z) = α(τ) + ∫ β(t, τ) (X(t) − μ(t)) dt + γ(τ)ᵀz` with the mean curve μ.
/// β is a combination of the first `ncomp` functional principal components, and the coefficients minimize the check
/// loss `Σ ρ_τ(yᵢ − Qᵢ)`, `ρ_τ(r) = r (τ − 1{r < 0})` (Koenker & Bassett 1978). The level 0.5 is the median, the
/// regression with the smallest sum of absolute residuals.
///
/// # Minimum
///
/// The result is the exact minimum up to rounding errors, not that of a smoothed loss: it is found by an exchange
/// algorithm like the one of Koenker & d'Orey (1987), and `1 + ncomp + p` or more residuals are 0 (up to rounding
/// errors). [`fregre_l1`](super::fregre_l1) minimizes the same loss for τ = 0.5 approximately, by reweighted least
/// squares.
///
/// The minimum may not be unique, for example if n τ is an integer or if there are equal responses. Then the
/// solution with the smallest mean of the fitted quantiles is returned; among those the one with the smallest
/// coefficient of the first component, then of the second one, and so on, and of the covariates. It does not depend
/// on the order of the curves. Without predictors this is the usual sample quantile, the smallest value with a
/// share of at least τ of the responses at or below it. `rq` in R may return another minimum, with the same loss.
///
/// # Crossing quantiles
///
/// Every level is fitted on its own, so the quantiles of a curve can cross: that for τ = 0.6 may be below the one for
/// τ = 0.5, mostly for unusual curves or with few observations. `fitted_values` has the quantiles as they are.
/// [`predict_fregre_quantile`] can rearrange them with [`CrossingQuantiles::Rearrange`], also for the curves of the
/// fit.
///
/// # Arguments
/// * `data` - Curves (n × m)
/// * `y` - Scalar responses (length n)
/// * `argvals` - Evaluation points of the curves (length m)
/// * `scalar_covariates` - Optional scalar covariates (n × p)
/// * `ncomp` - Number of components. With 0 it is selected by cross-validation of the least squares fit, as in
///   [`fregre_lm_with_argvals`](super::fregre_lm_with_argvals). More than n − 1 or m are reduced to these numbers
/// * `levels` - Quantile levels between 0 and 1 in increasing order
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are fewer than 3 curves or not more curves than coefficients
///   (`1 + ncomp + p`), no points, or the sizes do not match.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is not strictly increasing, or
///   `levels` is empty, not increasing or has a value outside of (0, 1).
/// * [`FdarError::ComputationFailed`] if the scores and covariates are collinear, for example with a constant
///   covariate, or more components than the curves have.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::fregre_quantile;
///
/// // Curves a t on [0, 2] and y = 3a + (1 + a) e, where e takes the values -2, -1, 0, 1, 2 for each a.
/// let argvals: Vec<f64> = (0..21).map(|j| j as f64 / 10.0).collect();
/// let a: Vec<f64> = (0..50).map(|i| (i / 5) as f64).collect();
/// let y: Vec<f64> = (0..50).map(|i| 3.0 * a[i] + (1.0 + a[i]) * ((i % 5) as f64 - 2.0)).collect();
/// let curves = argvals.iter().flat_map(|t| a.iter().map(move |a| a * t)).collect();
/// let data = FdMatrix::from_column_major(curves, 50, 21).unwrap();
///
/// let fit = fregre_quantile(&data, &y, &argvals, None, 1, &[0.3, 0.5, 0.7]).unwrap();
/// // The quantiles of e are -1, 0 and 1, so those of y are 2a - 1, 3a and 4a + 1.
/// for i in 0..50 {
///     assert!((fit.fitted_values[(i, 0)] - (2.0 * a[i] - 1.0)).abs() < 1e-9);
///     assert!((fit.fitted_values[(i, 1)] - 3.0 * a[i]).abs() < 1e-9);
///     assert!((fit.fitted_values[(i, 2)] - (4.0 * a[i] + 1.0)).abs() < 1e-9);
/// }
/// // The effect of a is the integral of beta(t) t, and the integral of t^2 is 8/3.
/// assert!((fit.beta_t[(1, 10)] - 3.0 / (8.0 / 3.0)).abs() < 1e-9);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fregre_quantile(
    data: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    scalar_covariates: Option<&FdMatrix>,
    ncomp: usize,
    levels: &[f64],
) -> Result<FregreQuantileResult, FdarError> {
    let (n, m) = data.shape();
    validate_fregre_inputs(n, m, y, scalar_covariates)?;
    check_finite_regression(data, y, scalar_covariates)?;
    validate_argvals(argvals, m)?;
    check_levels(levels)?;

    let ncomp = resolve_ncomp(ncomp, data, y, argvals, scalar_covariates, n, m)?;
    let n_covariates = scalar_covariates.map_or(0, FdMatrix::ncols);
    let p = 1 + ncomp + n_covariates;
    if n <= p {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("more than {p} rows for {p} coefficients"),
            actual: format!("{n}"),
        });
    }
    let fpca = fdata_to_pc(data, ncomp, argvals)?;
    let mut design = build_design_matrix(&fpca.scores, ncomp, scalar_covariates, n);
    clear_rounding_scores(&mut design, 1, &fpca, ncomp);
    // Also the check for collinear columns.
    let (ols, _) = ols_solve(&design, y)?;
    let ols_residuals: Vec<f64> = compute_fitted(&design, &ols)
        .iter()
        .zip(y)
        .map(|(f, y)| y - f)
        .collect();

    let standardized = Standardized::new(&design, y)?;
    let fits: Vec<Vec<f64>> = iter_maybe_parallel!(0..levels.len())
        .map(|l| standardized.minimize(levels[l], &ols_residuals))
        .collect::<Result<_, _>>()?;
    Ok(assemble(fits, &design, y, argvals, ncomp, fpca, levels))
}

fn assemble(
    fits: Vec<Vec<f64>>,
    design: &FdMatrix,
    y: &[f64],
    argvals: &[f64],
    ncomp: usize,
    fpca: FpcaResult,
    levels: &[f64],
) -> FregreQuantileResult {
    let (n, p) = design.shape();
    let (m, n_levels) = (argvals.len(), levels.len());
    let mut result = FregreQuantileResult {
        levels: levels.to_vec(),
        intercepts: fits.iter().map(|b| b[0]).collect(),
        beta_t: FdMatrix::zeros(n_levels, m),
        gamma: FdMatrix::zeros(n_levels, p - 1 - ncomp),
        coefficients: FdMatrix::zeros(n_levels, p),
        fitted_values: FdMatrix::zeros(n, n_levels),
        residuals: FdMatrix::zeros(n, n_levels),
        check_loss: Vec::with_capacity(n_levels),
        pseudo_r_squared: Vec::with_capacity(n_levels),
        ncomp,
        fpca,
        argvals: argvals.to_vec(),
    };
    for (l, (b, &tau)) in fits.iter().zip(levels).enumerate() {
        set_row(&mut result.coefficients, l, b);
        set_row(&mut result.gamma, l, &b[1 + ncomp..]);
        let beta_t = recover_beta_t(&b[1..=ncomp], &result.fpca.rotation, m);
        set_row(&mut result.beta_t, l, &beta_t);
        let fitted = compute_fitted(design, b);
        let residuals: Vec<f64> = y.iter().zip(&fitted).map(|(y, f)| y - f).collect();
        result.fitted_values.column_mut(l).copy_from_slice(&fitted);
        result.residuals.column_mut(l).copy_from_slice(&residuals);

        let loss = check_loss(residuals.iter().copied(), tau);
        let quantile = sample_quantile(y, tau);
        let loss_without = check_loss(y.iter().map(|v| v - quantile), tau);
        result.check_loss.push(loss);
        result.pseudo_r_squared.push(if loss_without > 0.0 {
            1.0 - loss / loss_without
        } else {
            0.0
        });
    }
    result
}

fn set_row(matrix: &mut FdMatrix, row: usize, values: &[f64]) {
    for (j, &v) in values.iter().enumerate() {
        matrix[(row, j)] = v;
    }
}

/// Predict the conditional quantiles of new curves with a fit of [`fregre_quantile`].
///
/// Returns one row per curve and one column per level of the fit. `crossing` says what happens to quantiles that
/// cross.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if the curves are not on the grid of the fit, or `new_scalar` does not have one
///   row per curve and the covariates of the fit.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::scalar_on_function::{
///     fregre_quantile, predict_fregre_quantile, CrossingQuantiles,
/// };
///
/// // Constant curves a = 1, ..., 10 and y = a e with e = -1, 0, 1: the quantiles are -a, 0 and a.
/// let argvals = [0.0, 0.5, 1.0];
/// let a: Vec<f64> = (0..30).map(|i| (1 + i / 3) as f64).collect();
/// let y: Vec<f64> = (0..30).map(|i| a[i] * ((i % 3) as f64 - 1.0)).collect();
/// let data = FdMatrix::from_column_major(a.repeat(3), 30, 3).unwrap();
/// let fit = fregre_quantile(&data, &y, &argvals, None, 1, &[0.2, 0.5, 0.8]).unwrap();
///
/// // The lines cross at a = 0, so they are in the wrong order for a = -2.
/// let new = FdMatrix::from_column_major(vec![-2.0; 3], 1, 3).unwrap();
/// let q = predict_fregre_quantile(&fit, &new, None, CrossingQuantiles::Keep).unwrap();
/// assert!((q[(0, 0)] - 2.0).abs() < 1e-9 && (q[(0, 2)] + 2.0).abs() < 1e-9);
/// let q = predict_fregre_quantile(&fit, &new, None, CrossingQuantiles::Rearrange).unwrap();
/// assert!((q[(0, 0)] + 2.0).abs() < 1e-9 && (q[(0, 2)] - 2.0).abs() < 1e-9);
/// ```
#[must_use = "prediction result should not be discarded"]
pub fn predict_fregre_quantile(
    fit: &FregreQuantileResult,
    new_data: &FdMatrix,
    new_scalar: Option<&FdMatrix>,
    crossing: CrossingQuantiles,
) -> Result<FdMatrix, FdarError> {
    let n_new = new_data.nrows();
    let n_covariates = fit.gamma.ncols();
    check_grid_length(new_data, fit.argvals.len(), "new_data")?;
    check_covariates(new_scalar, n_new, n_covariates, "new_scalar")?;
    check_finite_input(new_data.as_slice(), "new_data")?;
    if let Some(z) = new_scalar {
        check_finite_input(z.as_slice(), "new_scalar")?;
    }
    let scores = fit.fpca.project(new_data)?;
    let covariates = new_scalar.filter(|_| n_covariates > 0);
    let design = build_design_matrix(&scores, fit.ncomp, covariates, n_new);
    let mut out = FdMatrix::zeros(n_new, fit.levels.len());
    for l in 0..fit.levels.len() {
        let fitted = compute_fitted(&design, &fit.coefficients.row(l));
        out.column_mut(l).copy_from_slice(&fitted);
    }
    if crossing == CrossingQuantiles::Rearrange {
        for i in 0..n_new {
            let mut row = out.row(i);
            crate::helpers::sort_nan_safe(&mut row);
            set_row(&mut out, i, &row);
        }
    }
    Ok(out)
}
