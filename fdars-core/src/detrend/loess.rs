use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::smoothing::local_polynomial;
use crate::utility::check_positive;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;
use std::borrow::Cow;

use super::{check_grid, mark_bad_curves, reassemble_trend_results, TrendResult};

/// Remove trend using LOESS (local polynomial regression).
///
/// `bandwidth` is a fraction of the range of `argvals`.
///
/// A `bandwidth` that is not finite and positive, or fewer than 3 points, gives a zero trend,
/// `detrended` equal to `data` and NaN `rss`. A grid of the wrong length, that is not finite or has one
/// distinct point gives a NaN trend and detrended data as well. A NaN or infinite value in a curve makes the results of this curve NaN.
/// [`try_detrend_loess`] returns an error in all these cases.
pub fn detrend_loess(
    data: &FdMatrix,
    argvals: &[f64],
    bandwidth: f64,
    degree: usize,
) -> TrendResult {
    let (n, m) = data.shape();
    if n == 0 || m < 3 || check_positive(bandwidth, "bandwidth").is_err() {
        let n_params = (m as f64 * bandwidth.max(0.0)).ceil() as usize;
        return TrendResult::empty(data, n, m, Cow::Borrowed("loess"), n_params);
    }
    if check_grid(data, argvals, 3).is_err() {
        let n_params = (m as f64 * bandwidth).ceil() as usize;
        return TrendResult::unusable(data, "loess", n_params);
    }
    compute_detrend_loess(data, argvals, bandwidth, degree)
}

/// Fallible counterpart of [`detrend_loess`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 3 points.
/// - [`FdarError::InvalidParameter`] if the data or `argvals` are not finite, or all `argvals` are
///   equal, or `bandwidth` is not finite and positive.
pub fn try_detrend_loess(
    data: &FdMatrix,
    argvals: &[f64],
    bandwidth: f64,
    degree: usize,
) -> Result<TrendResult, FdarError> {
    check_grid(data, argvals, 3)?;
    check_positive(bandwidth, "bandwidth")?;
    check_finite_input(data.as_slice(), "data")?;
    Ok(compute_detrend_loess(data, argvals, bandwidth, degree))
}

fn compute_detrend_loess(
    data: &FdMatrix,
    argvals: &[f64],
    bandwidth: f64,
    degree: usize,
) -> TrendResult {
    let (n, m) = data.shape();
    let t_min = argvals.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = argvals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let abs_bandwidth = (t_max - t_min) * bandwidth;
    let results: Vec<(Vec<f64>, Vec<f64>, f64)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let curve: Vec<f64> = (0..m).map(|j| data[(i, j)]).collect();
            // local_polynomial cannot fail here: argvals is non-empty (m >= 3) and bandwidth > 0.
            let trend =
                local_polynomial(argvals, &curve, argvals, abs_bandwidth, degree, "tricube")
                    .expect("smoothing valid loess data should not fail");
            let mut detrended = vec![0.0; m];
            let mut rss = 0.0;
            for j in 0..m {
                detrended[j] = curve[j] - trend[j];
                rss += detrended[j].powi(2);
            }
            (trend, detrended, rss)
        })
        .collect();
    let (mut trend, mut detrended, mut rss) = reassemble_trend_results(results, n, m);
    mark_bad_curves(data, &mut [&mut trend, &mut detrended], &mut rss);
    let n_params = (m as f64 * bandwidth).ceil() as usize;
    TrendResult {
        trend,
        detrended,
        method: Cow::Borrowed("loess"),
        coefficients: None,
        rss,
        n_params,
    }
}
