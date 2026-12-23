use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;
use std::borrow::Cow;

use super::{reassemble_polynomial_results, TrendResult};

pub(super) fn diff_single_curve(
    curve: &[f64],
    m: usize,
    order: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let diff1: Vec<f64> = (0..m - 1).map(|j| curve[j + 1] - curve[j]).collect();
    let detrended = if order == 2 {
        (0..diff1.len() - 1)
            .map(|j| diff1[j + 1] - diff1[j])
            .collect()
    } else {
        diff1.clone()
    };
    let initial_values = if order == 2 {
        vec![curve[0], curve[1]]
    } else {
        vec![curve[0]]
    };
    let rss: f64 = detrended.iter().map(|&x| x.powi(2)).sum();
    let new_m = m - order;
    let mut trend = vec![0.0; m];
    trend[0] = curve[0];
    if order == 1 {
        for j in 1..m {
            trend[j] = curve[j] - if j <= new_m { detrended[j - 1] } else { 0.0 };
        }
    } else {
        trend = curve.to_vec();
    }
    let mut det_full = vec![0.0; m];
    det_full[..new_m].copy_from_slice(&detrended[..new_m]);
    (trend, det_full, initial_values, rss)
}

fn check_order(data: &FdMatrix, order: usize) -> Result<(), FdarError> {
    if order == 0 || order > 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "order",
            message: format!("must be 1 or 2, got {order}"),
        });
    }
    let (n, m) = data.shape();
    if n == 0 || m <= order {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("at least 1 curve and {} evaluation points", order + 1),
            actual: format!("{n} x {m}"),
        });
    }
    Ok(())
}

/// Remove trend by differencing.
///
/// The points must be evenly spaced.
///
/// An `order` other than 1 or 2, or no more than `order` points, gives a NaN trend, detrended data and
/// `rss`. A NaN value in a curve spreads to the differences that use it and to `rss`.
/// [`try_detrend_diff`] returns an error for both.
#[must_use = "returns the detrending result which should not be discarded"]
pub fn detrend_diff(data: &FdMatrix, order: usize) -> TrendResult {
    if check_order(data, order).is_err() {
        return TrendResult::unusable(data, format!("diff{order}"), order);
    }
    compute_detrend_diff(data, order)
}

/// Fallible counterpart of [`detrend_diff`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidParameter`] if `order` is not 1 or 2, or the data are not finite.
/// - [`FdarError::InvalidDimension`] if there are no curves or no more than `order` points.
#[must_use = "returns the detrending result which should not be discarded"]
pub fn try_detrend_diff(data: &FdMatrix, order: usize) -> Result<TrendResult, FdarError> {
    check_order(data, order)?;
    check_finite_input(data.as_slice(), "data")?;
    Ok(compute_detrend_diff(data, order))
}

fn compute_detrend_diff(data: &FdMatrix, order: usize) -> TrendResult {
    let (n, m) = data.shape();
    let results: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, f64)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let curve: Vec<f64> = (0..m).map(|j| data[(i, j)]).collect();
            diff_single_curve(&curve, m, order)
        })
        .collect();
    let (trend, detrended, coefficients, rss) = reassemble_polynomial_results(results, n, m, order);
    TrendResult {
        trend,
        detrended,
        method: Cow::Owned(format!("diff{order}")),
        coefficients: Some(coefficients),
        rss,
        n_params: order,
    }
}
