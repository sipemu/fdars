//! Detrending and decomposition functions for non-stationary functional data.
//!
//! This module provides methods for removing trends from functional data
//! to enable more accurate seasonal analysis. It includes:
//! - Linear detrending (least squares)
//! - Polynomial detrending (least squares by SVD)
//! - Differencing (first and second order)
//! - LOESS detrending (local polynomial regression)
//! - Automatic method selection via AIC
//!
//! The seasonal decompositions can also use a cubic spline as the trend.
//!
//! Each function has a `try_*` counterpart that returns an error for input it cannot use.

use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::metric::checks::check_points;
use crate::new_data::nan_matrix;
use std::borrow::Cow;

pub mod auto;
pub mod decompose;
pub mod diff;
pub mod linear;
pub mod loess;
pub mod polynomial;
pub mod stl;
mod stl_cleveland;

#[cfg(test)]
mod tests;

// ---------------------------------------------------------------------------
// Shared types
// ---------------------------------------------------------------------------

/// Result of detrending operation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TrendResult {
    /// Estimated trend values (n x m)
    pub trend: FdMatrix,
    /// Detrended data (n x m)
    pub detrended: FdMatrix,
    /// Method used for detrending
    pub method: Cow<'static, str>,
    /// Polynomial coefficients (for polynomial methods, per sample)
    /// For n samples with polynomial degree d: n x (d+1)
    pub coefficients: Option<FdMatrix>,
    /// Residual sum of squares for each sample
    pub rss: Vec<f64>,
    /// Number of parameters (for AIC calculation)
    pub n_params: usize,
}

impl TrendResult {
    /// Construct a no-op TrendResult (zero trend, data copied to detrended, unknown residual sum
    /// of squares).
    pub(super) fn empty(
        data: &FdMatrix,
        n: usize,
        m: usize,
        method: Cow<'static, str>,
        n_params: usize,
    ) -> Self {
        TrendResult {
            trend: FdMatrix::zeros(n, m),
            detrended: FdMatrix::from_slice(data.as_slice(), n, m)
                .unwrap_or_else(|_| FdMatrix::zeros(n, m)),
            method,
            coefficients: None,
            rss: vec![f64::NAN; n],
            n_params,
        }
    }

    /// Failure value: NaN trend, detrended data and residual sums of squares.
    pub(super) fn unusable(
        data: &FdMatrix,
        method: impl Into<Cow<'static, str>>,
        n_params: usize,
    ) -> Self {
        let (n, m) = data.shape();
        TrendResult {
            trend: nan_matrix(n, m),
            detrended: nan_matrix(n, m),
            method: method.into(),
            coefficients: None,
            rss: vec![f64::NAN; n],
            n_params,
        }
    }
}

/// Result of seasonal decomposition.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DecomposeResult {
    /// Trend component (n x m)
    pub trend: FdMatrix,
    /// Seasonal component (n x m)
    pub seasonal: FdMatrix,
    /// Remainder/residual component (n x m)
    pub remainder: FdMatrix,
    /// Period used for decomposition
    pub period: f64,
    /// Decomposition method ("additive" or "multiplicative")
    pub method: Cow<'static, str>,
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Require at least one curve of `min_points` values on finite grid points, in any order, that are
/// not all equal. The values of the curves are not checked.
pub(super) fn check_grid(
    data: &FdMatrix,
    argvals: &[f64],
    min_points: usize,
) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m < min_points {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("at least 1 curve and {min_points} evaluation points"),
            actual: format!("{n} x {m}"),
        });
    }
    check_points(argvals, m, "argvals")?;
    if argvals.iter().all(|&t| t == argvals[0]) {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: "must not all be equal".to_string(),
        });
    }
    Ok(())
}

/// Set the rows of curves with a NaN or infinite value to NaN: such a curve has no trend.
pub(super) fn mark_bad_curves(data: &FdMatrix, parts: &mut [&mut FdMatrix], rss: &mut [f64]) {
    let (n, m) = data.shape();
    for i in (0..n).filter(|&i| (0..m).any(|j| !data[(i, j)].is_finite())) {
        for part in parts.iter_mut() {
            for j in 0..part.ncols() {
                part[(i, j)] = f64::NAN;
            }
        }
        if let Some(r) = rss.get_mut(i) {
            *r = f64::NAN;
        }
    }
}

/// Reassemble per-curve (trend, detrended, coefficients, rss) results into FdMatrix outputs.
pub(super) fn reassemble_polynomial_results(
    results: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, f64)>,
    n: usize,
    m: usize,
    n_coef: usize,
) -> (FdMatrix, FdMatrix, FdMatrix, Vec<f64>) {
    let mut trend = FdMatrix::zeros(n, m);
    let mut detrended = FdMatrix::zeros(n, m);
    let mut coefficients = FdMatrix::zeros(n, n_coef);
    let mut rss = vec![0.0; n];
    for (i, (t, d, coefs, r)) in results.into_iter().enumerate() {
        for j in 0..m {
            trend[(i, j)] = t[j];
            detrended[(i, j)] = d[j];
        }
        for k in 0..n_coef {
            coefficients[(i, k)] = coefs[k];
        }
        rss[i] = r;
    }
    (trend, detrended, coefficients, rss)
}

/// Reassemble per-curve (trend, detrended, rss) results into FdMatrix outputs.
pub(super) fn reassemble_trend_results(
    results: Vec<(Vec<f64>, Vec<f64>, f64)>,
    n: usize,
    m: usize,
) -> (FdMatrix, FdMatrix, Vec<f64>) {
    let mut trend = FdMatrix::zeros(n, m);
    let mut detrended = FdMatrix::zeros(n, m);
    let mut rss = vec![0.0; n];
    for (i, (t, d, r)) in results.into_iter().enumerate() {
        for j in 0..m {
            trend[(i, j)] = t[j];
            detrended[(i, j)] = d[j];
        }
        rss[i] = r;
    }
    (trend, detrended, rss)
}

// ---------------------------------------------------------------------------
// Re-exports -- preserves the external API
// ---------------------------------------------------------------------------

pub use auto::{auto_detrend, try_auto_detrend};
pub use decompose::{
    decompose_additive, decompose_multiplicative, try_decompose_additive,
    try_decompose_multiplicative,
};
pub use diff::{detrend_diff, try_detrend_diff};
pub use linear::{detrend_linear, try_detrend_linear};
pub use loess::{detrend_loess, try_detrend_loess};
pub use polynomial::{detrend_polynomial, try_detrend_polynomial};
pub use stl::{
    stl_decompose, stl_decompose_with_config, stl_fdata, try_stl_decompose,
    try_stl_decompose_with_config, try_stl_fdata, StlConfig, StlResult, StlVariant,
};
