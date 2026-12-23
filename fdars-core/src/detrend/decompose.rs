use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::linalg::svd_checked;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use crate::utility::check_positive;
use nalgebra::{DMatrix, DVector};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;
use std::borrow::Cow;

use super::{check_grid, detrend_loess, DecomposeResult};

/// Least-squares Fourier fit of one detrended curve: `(seasonal, remainder)`, or
/// `None` if the design matrix is not finite (NaN or infinite grid or frequency).
fn fit_fourier_seasonal(
    detrended_i: &[f64],
    argvals: &[f64],
    omega: f64,
    n_harm: usize,
    m: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let n_coef = 2 * n_harm;
    let mut design = DMatrix::zeros(m, n_coef);
    for j in 0..m {
        let t = argvals[j];
        for k in 0..n_harm {
            let freq = (k + 1) as f64 * omega;
            design[(j, 2 * k)] = (freq * t).cos();
            design[(j, 2 * k + 1)] = (freq * t).sin();
        }
    }
    let y = DVector::from_row_slice(detrended_i);
    let svd = svd_checked(design.clone(), true, true, "seasonal design SVD").ok()?;
    let coef = svd
        .solve(&y, 1e-10)
        .unwrap_or_else(|_| DVector::zeros(n_coef));
    let fitted = &design * &coef;
    let seasonal: Vec<f64> = fitted.iter().copied().collect();
    let remainder: Vec<f64> = (0..m).map(|j| detrended_i[j] - seasonal[j]).collect();
    Some((seasonal, remainder))
}

/// Check the shapes, the grid, the period and the bandwidth, but not the values of the curves.
fn check_decomposition(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    bandwidth: f64,
) -> Result<(), FdarError> {
    check_grid(data, argvals, 4)?;
    check_positive(period, "period")?;
    check_positive(bandwidth, "bandwidth")
}

/// Failure value of the decompositions. A grid or period that is not finite, or a period that is
/// not positive, gives zero trend and seasonal parts and the data as remainder; other input that
/// cannot be used gives NaN parts.
fn undecomposed(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    method: &'static str,
) -> DecomposeResult {
    let (n, m) = data.shape();
    let bad_value =
        check_positive(period, "period").is_err() || argvals.iter().any(|t| !t.is_finite());
    let (part, remainder) = if bad_value && m >= 4 && argvals.len() == m {
        (FdMatrix::zeros(n, m), data.clone())
    } else {
        (nan_matrix(n, m), nan_matrix(n, m))
    };
    DecomposeResult {
        trend: part.clone(),
        seasonal: part,
        remainder,
        period,
        method: Cow::Borrowed(method),
    }
}

/// Additive seasonal decomposition: data = trend + seasonal + remainder
///
/// A period that is not finite and positive, and NaN or infinite `argvals`, give zero trend and
/// seasonal parts with `data` as the remainder. Other input that cannot be used (wrong lengths,
/// fewer than 4 points, one distinct point, a `bandwidth` that is not finite and positive) gives NaN
/// parts, and a NaN or infinite value in a curve makes the parts of this curve NaN.
/// [`try_decompose_additive`] returns an error in all these cases.
///
/// `trend_method` is not used: the trend is always a LOESS fit, with a `bandwidth` of at least 0.3.
pub fn decompose_additive(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> DecomposeResult {
    let _ = trend_method;
    check_decomposition(data, argvals, period, bandwidth)
        .ok()
        .and_then(|()| additive_parts(data, argvals, period, bandwidth, n_harmonics))
        .unwrap_or_else(|| undecomposed(data, argvals, period, "additive"))
}

/// Fallible counterpart of [`decompose_additive`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points.
/// - [`FdarError::InvalidParameter`] if the data or `argvals` are not finite, all `argvals` are
///   equal, or `period` or `bandwidth` is not finite and positive.
/// - [`FdarError::ComputationFailed`] if the seasonal design matrix overflows.
pub fn try_decompose_additive(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> Result<DecomposeResult, FdarError> {
    let _ = trend_method;
    check_decomposition(data, argvals, period, bandwidth)?;
    check_finite_input(data.as_slice(), "data")?;
    additive_parts(data, argvals, period, bandwidth, n_harmonics).ok_or_else(|| {
        FdarError::ComputationFailed {
            operation: "decompose_additive",
            detail: "the seasonal design matrix is not finite".to_string(),
        }
    })
}

/// [`decompose_additive`] of checked input, or `None` if the seasonal design matrix is not finite.
fn additive_parts(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    bandwidth: f64,
    n_harmonics: usize,
) -> Option<DecomposeResult> {
    let (n, m) = data.shape();
    let trend_result = detrend_loess(data, argvals, bandwidth.max(0.3), 2);
    let n_harm = n_harmonics.max(1).min(m / 4);
    let omega = 2.0 * std::f64::consts::PI / period;
    let results: Option<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let trend_i: Vec<f64> = (0..m).map(|j| trend_result.trend[(i, j)]).collect();
            let detrended_i: Vec<f64> = (0..m).map(|j| trend_result.detrended[(i, j)]).collect();
            let (seasonal, remainder) =
                fit_fourier_seasonal(&detrended_i, argvals, omega, n_harm, m)?;
            Some((trend_i, seasonal, remainder))
        })
        .collect();
    let mut trend = FdMatrix::zeros(n, m);
    let mut seasonal = FdMatrix::zeros(n, m);
    let mut remainder = FdMatrix::zeros(n, m);
    for (i, (t, s, r)) in results?.into_iter().enumerate() {
        for j in 0..m {
            trend[(i, j)] = t[j];
            seasonal[(i, j)] = s[j];
            remainder[(i, j)] = r[j];
        }
    }
    Some(DecomposeResult {
        trend,
        seasonal,
        remainder,
        period,
        method: Cow::Borrowed("additive"),
    })
}

/// Multiplicative seasonal decomposition: data = trend * seasonal * remainder
///
/// A period that is not finite and positive, and NaN or infinite `argvals`, give zero trend and
/// seasonal parts with `data` as the remainder. Other input that cannot be used (wrong lengths,
/// fewer than 4 points, one distinct point, a `bandwidth` that is not finite and positive) gives NaN
/// parts, and a NaN or infinite value in a curve makes the parts of this curve NaN.
/// [`try_decompose_multiplicative`] returns an error in all these cases.
///
/// `trend_method` is not used: the trend is always a LOESS fit, with a `bandwidth` of at least 0.3.
pub fn decompose_multiplicative(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> DecomposeResult {
    let _ = trend_method;
    check_decomposition(data, argvals, period, bandwidth)
        .ok()
        .and_then(|()| multiplicative_parts(data, argvals, period, bandwidth, n_harmonics))
        .unwrap_or_else(|| undecomposed(data, argvals, period, "multiplicative"))
}

/// Fallible counterpart of [`decompose_multiplicative`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points.
/// - [`FdarError::InvalidParameter`] if the data or `argvals` are not finite, all `argvals` are
///   equal, or `period` or `bandwidth` is not finite and positive.
/// - [`FdarError::ComputationFailed`] if the seasonal design matrix overflows.
pub fn try_decompose_multiplicative(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> Result<DecomposeResult, FdarError> {
    let _ = trend_method;
    check_decomposition(data, argvals, period, bandwidth)?;
    check_finite_input(data.as_slice(), "data")?;
    multiplicative_parts(data, argvals, period, bandwidth, n_harmonics).ok_or_else(|| {
        FdarError::ComputationFailed {
            operation: "decompose_multiplicative",
            detail: "the seasonal design matrix is not finite".to_string(),
        }
    })
}

/// [`decompose_multiplicative`] of checked input.
fn multiplicative_parts(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    bandwidth: f64,
    n_harmonics: usize,
) -> Option<DecomposeResult> {
    let (n, m) = data.shape();
    let min_val = data
        .as_slice()
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let shift = if min_val <= 0.0 { -min_val + 1.0 } else { 0.0 };
    let log_data_vec: Vec<f64> = data.as_slice().iter().map(|&x| (x + shift).ln()).collect();
    let log_data = FdMatrix::from_column_major(log_data_vec, n, m)
        .expect("dimension invariant: data.len() == n * m");
    let additive_result = additive_parts(&log_data, argvals, period, bandwidth, n_harmonics)?;
    let mut trend = FdMatrix::zeros(n, m);
    let mut seasonal = FdMatrix::zeros(n, m);
    let mut remainder = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            trend[(i, j)] = additive_result.trend[(i, j)].exp() - shift;
            seasonal[(i, j)] = additive_result.seasonal[(i, j)].exp();
            remainder[(i, j)] = additive_result.remainder[(i, j)].exp();
        }
    }
    Some(DecomposeResult {
        trend,
        seasonal,
        remainder,
        period,
        method: Cow::Borrowed("multiplicative"),
    })
}
