use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;
use std::borrow::Cow;

use super::{check_grid, mark_bad_curves, TrendResult};

/// Remove linear trend from functional data using least squares.
///
/// Input that cannot be used (wrong lengths, no curves, a grid that is not finite or has one distinct
/// point) gives a NaN trend, detrended data and `rss` and no coefficients. A NaN or infinite value in a curve makes the results of this curve NaN.
/// [`try_detrend_linear`] returns an error for both.
///
/// # Arguments
/// * `data` - Matrix (n x m): n samples, m evaluation points
/// * `argvals` - Time/argument values of length m
///
/// # Returns
/// TrendResult with trend, detrended data, and coefficients (intercept, slope)
///
/// # Examples
///
/// ```
/// use fdars_core::detrend::detrend_linear;
/// use fdars_core::FdMatrix;
///
/// // 3 + 2t plus a part that is 1, -2, 1 and has no linear trend.
/// let t = [0.0, 1.0, 2.0];
/// let data = FdMatrix::from_column_major(vec![4.0, 3.0, 8.0], 1, 3).unwrap();
/// let r = detrend_linear(&data, &t);
/// for (j, rest) in [1.0, -2.0, 1.0].into_iter().enumerate() {
///     assert!((r.detrended[(0, j)] - rest).abs() < 1e-12);
///     assert!((r.trend[(0, j)] - (3.0 + 2.0 * t[j])).abs() < 1e-12);
/// }
/// assert!((r.rss[0] - 6.0).abs() < 1e-12);
/// ```
#[must_use = "returns the detrending result which should not be discarded"]
pub fn detrend_linear(data: &FdMatrix, argvals: &[f64]) -> TrendResult {
    if check_grid(data, argvals, 2).is_err() {
        return TrendResult::unusable(data, "linear", 2);
    }
    compute_detrend_linear(data, argvals)
}

/// Fallible counterpart of [`detrend_linear`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 2 points.
/// - [`FdarError::InvalidParameter`] if the data or `argvals` are not finite, or all `argvals` are
///   equal.
///
/// # Examples
///
/// ```
/// use fdars_core::detrend::{detrend_linear, try_detrend_linear};
/// use fdars_core::matrix::FdMatrix;
///
/// let t = [0.0, 1.0, 2.0, 4.0];
/// let data = FdMatrix::from_column_major(t.iter().map(|t| 2.0 * t + 1.0).collect(), 1, 4).unwrap();
/// assert!(try_detrend_linear(&data, &t).unwrap().rss[0] < 1e-20);
///
/// // A grid of the wrong length: NaN, or an error.
/// assert!(detrend_linear(&data, &t[..3]).rss[0].is_nan());
/// assert!(try_detrend_linear(&data, &t[..3]).is_err());
/// ```
#[must_use = "returns the detrending result which should not be discarded"]
pub fn try_detrend_linear(data: &FdMatrix, argvals: &[f64]) -> Result<TrendResult, FdarError> {
    check_grid(data, argvals, 2)?;
    check_finite_input(data.as_slice(), "data")?;
    Ok(compute_detrend_linear(data, argvals))
}

fn compute_detrend_linear(data: &FdMatrix, argvals: &[f64]) -> TrendResult {
    let (n, m) = data.shape();
    let mean_t: f64 = argvals.iter().sum::<f64>() / m as f64;
    let ss_t: f64 = argvals.iter().map(|&t| (t - mean_t).powi(2)).sum();

    // Compute only scalar coefficients in parallel (no Vec allocations per sample)
    let scalars: Vec<(f64, f64, f64)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let mut sum_y = 0.0;
            for j in 0..m {
                sum_y += data[(i, j)];
            }
            let mean_y = sum_y / m as f64;
            let mut sp = 0.0;
            for j in 0..m {
                sp += (argvals[j] - mean_t) * (data[(i, j)] - mean_y);
            }
            let slope = if ss_t.abs() > 1e-15 { sp / ss_t } else { 0.0 };
            let intercept = mean_y - slope * mean_t;
            let mut rss = 0.0;
            for j in 0..m {
                let residual = data[(i, j)] - (intercept + slope * argvals[j]);
                rss += residual * residual;
            }
            (intercept, slope, rss)
        })
        .collect();

    // Write directly into pre-allocated output matrices
    let mut trend = FdMatrix::zeros(n, m);
    let mut detrended = FdMatrix::zeros(n, m);
    let mut coefficients = FdMatrix::zeros(n, 2);
    let mut rss = vec![0.0; n];

    for (i, &(intercept, slope, r)) in scalars.iter().enumerate() {
        coefficients[(i, 0)] = intercept;
        coefficients[(i, 1)] = slope;
        rss[i] = r;
        for j in 0..m {
            let trend_val = intercept + slope * argvals[j];
            trend[(i, j)] = trend_val;
            detrended[(i, j)] = data[(i, j)] - trend_val;
        }
    }

    mark_bad_curves(
        data,
        &mut [&mut trend, &mut detrended, &mut coefficients],
        &mut rss,
    );
    TrendResult {
        trend,
        detrended,
        method: Cow::Borrowed("linear"),
        coefficients: Some(coefficients),
        rss,
        n_params: 2,
    }
}
