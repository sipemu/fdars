use std::borrow::Cow;

use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;

use super::{check_grid, detrend_linear, detrend_loess, detrend_polynomial, TrendResult};

fn finite_curves(data: &FdMatrix) -> impl Iterator<Item = usize> + '_ {
    let (n, m) = data.shape();
    (0..n).filter(move |&i| (0..m).all(|j| data[(i, j)].is_finite()))
}

fn has_finite_curve(data: &FdMatrix) -> bool {
    finite_curves(data).next().is_some()
}

/// Automatically select the best detrending method using AIC.
///
/// Curves with a NaN or infinite value are left out of the selection and get NaN results. Input that
/// cannot be used at all (wrong lengths, no curves, fewer than 4 points, a grid that is not finite or
/// has one distinct point, no finite curve) gives a NaN trend, detrended data and `rss` with the method
/// `"auto(none)"`. [`try_auto_detrend`] returns an error for both.
#[must_use = "returns the detrending result which should not be discarded"]
pub fn auto_detrend(data: &FdMatrix, argvals: &[f64]) -> TrendResult {
    if check_grid(data, argvals, 4).is_err() || !has_finite_curve(data) {
        return TrendResult::unusable(data, "auto(none)", 0);
    }
    compute_auto_detrend(data, argvals)
}

/// Fallible counterpart of [`auto_detrend`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points.
/// - [`FdarError::InvalidParameter`] if the data or `argvals` are not finite, or all `argvals` are
///   equal.
#[must_use = "returns the detrending result which should not be discarded"]
pub fn try_auto_detrend(data: &FdMatrix, argvals: &[f64]) -> Result<TrendResult, FdarError> {
    check_grid(data, argvals, 4)?;
    check_finite_input(data.as_slice(), "data")?;
    Ok(compute_auto_detrend(data, argvals))
}

fn compute_auto_detrend(data: &FdMatrix, argvals: &[f64]) -> TrendResult {
    let m = data.ncols();
    let used: Vec<usize> = finite_curves(data).collect();
    let compute_aic = |result: &TrendResult| -> f64 {
        let mut total_aic = 0.0;
        for &i in &used {
            let rss = result.rss[i];
            let k = result.n_params as f64;
            let aic = if rss > 1e-15 {
                m as f64 * (rss / m as f64).ln() + 2.0 * k
            } else {
                f64::NEG_INFINITY
            };
            total_aic += aic;
        }
        total_aic / used.len() as f64
    };
    let linear = detrend_linear(data, argvals);
    let poly2 = detrend_polynomial(data, argvals, 2);
    let poly3 = detrend_polynomial(data, argvals, 3);
    let loess = detrend_loess(data, argvals, 0.3, 2);
    let aic_linear = compute_aic(&linear);
    let aic_poly2 = compute_aic(&poly2);
    let aic_poly3 = compute_aic(&poly3);
    let aic_loess = compute_aic(&loess);
    let methods = [
        (aic_linear, "linear", linear),
        (aic_poly2, "polynomial(2)", poly2),
        (aic_poly3, "polynomial(3)", poly3),
        (aic_loess, "loess", loess),
    ];
    let (_, best_name, mut best_result) = methods
        .into_iter()
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        .expect("non-empty iterator");
    best_result.method = Cow::Owned(format!("auto({best_name})"));
    best_result
}
