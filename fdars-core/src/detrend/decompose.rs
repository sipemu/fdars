use crate::basis::bspline_basis;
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

use super::polynomial::{check_polynomial, fit_polynomial_single_curve};
use super::{
    auto_detrend, check_grid, detrend_linear, detrend_loess, detrend_polynomial, mark_bad_curves,
    DecomposeResult,
};

/// Smallest bandwidth of the trend: a narrower one can take up the seasonal part.
const MIN_BANDWIDTH: f64 = 0.3;

/// How the trend is estimated: the parsed `trend_method`.
#[derive(Clone, Copy)]
enum TrendMethod {
    Loess,
    Spline,
    Linear,
    Polynomial(usize),
    Auto,
}

impl TrendMethod {
    fn parse(name: &str) -> Result<Self, FdarError> {
        let degree = name
            .strip_prefix("polynomial(")
            .and_then(|rest| rest.strip_suffix(')'))
            .and_then(|degree| degree.parse::<usize>().ok());
        match (name, degree) {
            ("loess", _) => Ok(Self::Loess),
            ("spline", _) => Ok(Self::Spline),
            ("linear", _) => Ok(Self::Linear),
            ("auto", _) => Ok(Self::Auto),
            (_, Some(degree)) if degree > 0 => Ok(Self::Polynomial(degree)),
            _ => Err(FdarError::InvalidParameter {
                parameter: "trend_method",
                message: format!(
                    "must be \"loess\", \"spline\", \"linear\", \"polynomial(d)\" with d >= 1 or \"auto\", got {name:?}"
                ),
            }),
        }
    }

    /// Trend and detrended data. Curves with a NaN or infinite value get NaN.
    fn fit(
        self,
        data: &FdMatrix,
        argvals: &[f64],
        bandwidth: f64,
    ) -> Result<(FdMatrix, FdMatrix), FdarError> {
        let bandwidth = bandwidth.max(MIN_BANDWIDTH);
        let result = match self {
            Self::Loess => detrend_loess(data, argvals, bandwidth, 2),
            Self::Spline => return spline_trend(data, argvals, bandwidth),
            Self::Linear => detrend_linear(data, argvals),
            Self::Polynomial(degree) => detrend_polynomial(data, argvals, degree),
            Self::Auto => auto_detrend(data, argvals),
        };
        Ok((result.trend, result.detrended))
    }
}

/// Least-squares cubic spline with evenly spaced knots, at most `bandwidth` times the range apart.
fn spline_trend(
    data: &FdMatrix,
    argvals: &[f64],
    bandwidth: f64,
) -> Result<(FdMatrix, FdMatrix), FdarError> {
    let (n, m) = data.shape();
    let pieces = (1.0 / bandwidth).ceil().max(1.0) as usize;
    let basis = bspline_basis(argvals, pieces + 1, 4);
    let n_basis = basis.len() / m;
    let design = DMatrix::from_vec(m, n_basis, basis);
    let svd = svd_checked(design.clone(), true, true, "spline trend SVD")?;
    let mut trend = FdMatrix::zeros(n, m);
    let mut detrended = FdMatrix::zeros(n, m);
    for i in 0..n {
        let (t, d, _, _) = fit_polynomial_single_curve(&data.row(i), &svd, &design, n_basis, m);
        for j in 0..m {
            trend[(i, j)] = t[j];
            detrended[(i, j)] = d[j];
        }
    }
    mark_bad_curves(data, &mut [&mut trend, &mut detrended], &mut []);
    Ok((trend, detrended))
}

/// Checked options of a decomposition.
#[derive(Clone, Copy)]
struct Options {
    period: f64,
    trend_method: TrendMethod,
    bandwidth: f64,
    n_harmonics: usize,
}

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

/// Check everything but the values of the curves.
fn check_decomposition(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> Result<Options, FdarError> {
    let trend_method = TrendMethod::parse(trend_method)?;
    check_grid(data, argvals, 4)?;
    check_positive(period, "period")?;
    check_positive(bandwidth, "bandwidth")?;
    if let TrendMethod::Polynomial(degree) = trend_method {
        check_polynomial(data, argvals, degree)?;
    }
    Ok(Options {
        period,
        trend_method,
        bandwidth,
        n_harmonics,
    })
}

/// Failure value of the decompositions. A grid or period that is not finite, or a period that is
/// not positive, gives zero trend and seasonal parts and the data as remainder; other input that
/// cannot be used, and an unknown `trend_method`, gives NaN parts.
fn undecomposed(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    method: &'static str,
) -> DecomposeResult {
    let (n, m) = data.shape();
    let bad_value =
        check_positive(period, "period").is_err() || argvals.iter().any(|t| !t.is_finite());
    let known_method = TrendMethod::parse(trend_method).is_ok();
    let (part, remainder) = if bad_value && known_method && m >= 4 && argvals.len() == m {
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
/// fewer than 4 points, one distinct point, an unknown `trend_method`, a polynomial degree that is not
/// below the number of points, a `bandwidth` that is not finite and positive) gives NaN
/// parts, and a NaN or infinite value in a curve makes the parts of this curve NaN.
/// [`try_decompose_additive`] returns an error in all these cases.
///
/// # Arguments
/// * `data` - Matrix (n x m)
/// * `argvals` - Evaluation points of length m, not necessarily evenly spaced
/// * `period` - Period in the units of `argvals`
/// * `trend_method` - How the trend is estimated:
///   - `"loess"` (the usual choice): local quadratic fit, as [`detrend_loess`] with degree 2
///   - `"spline"`: least-squares cubic spline with evenly spaced knots, `ceil(1 / bandwidth)` pieces
///   - `"linear"`, `"polynomial(d)"` with a degree `d >= 1`: [`detrend_linear`], [`detrend_polynomial`]
///   - `"auto"`: [`auto_detrend`]
///
///   Any other name gives NaN parts, or an error from [`try_decompose_additive`].
/// * `bandwidth` - Fraction of the range of `argvals` for `"loess"` and `"spline"`. **A value below 0.3
///   is raised to 0.3**, because a narrow trend takes up the seasonal part of a series with few
///   periods. For a series with many periods and a faster trend see the example. The other methods do
///   not use it, but it must be positive.
/// * `n_harmonics` - Number of sine and cosine pairs of the seasonal part, limited to `1..=m / 4`
///
/// # Examples
///
/// ```
/// use fdars_core::detrend::{decompose_additive, detrend_loess, try_decompose_additive};
/// use fdars_core::matrix::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // 60 periods and a trend with a narrow bump.
/// let t: Vec<f64> = (0..601).map(|j| j as f64 / 600.0).collect();
/// let bump = |t: f64| t + 3.0 * (-((t - 0.5) / 0.1).powi(2)).exp();
/// let y = t.iter().map(|&t| bump(t) + (TAU * 60.0 * t).sin()).collect();
/// let data = FdMatrix::from_column_major(y, 1, 601).unwrap();
/// let period = 1.0 / 60.0;
///
/// let wide = decompose_additive(&data, &t, period, "loess", 0.05, 1); // uses 0.3
/// assert!((wide.trend[(0, 300)] - bump(0.5)).abs() > 0.4);
///
/// // For a narrower trend remove it first. The whole trend is the sum of both trends.
/// let narrow = detrend_loess(&data, &t, 0.05, 2);
/// let rest = decompose_additive(&narrow.detrended, &t, period, "linear", 0.3, 1);
/// let trend = narrow.trend[(0, 300)] + rest.trend[(0, 300)];
/// assert!((trend - bump(0.5)).abs() < 0.05);
///
/// assert!(try_decompose_additive(&data, &t, period, "median", 0.3, 1).is_err());
/// ```
pub fn decompose_additive(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> DecomposeResult {
    check_decomposition(data, argvals, period, trend_method, bandwidth, n_harmonics)
        .and_then(|options| additive_parts(data, argvals, options))
        .unwrap_or_else(|_| undecomposed(data, argvals, period, trend_method, "additive"))
}

/// Fallible counterpart of [`decompose_additive`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points, or no more than `d` for `"polynomial(d)"`.
/// - [`FdarError::InvalidParameter`] if the data or `argvals` are not finite, all `argvals` are
///   equal, `period` or `bandwidth` is not finite and positive, or `trend_method` is unknown.
/// - [`FdarError::ComputationFailed`] if the seasonal design matrix overflows.
pub fn try_decompose_additive(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> Result<DecomposeResult, FdarError> {
    let options = check_decomposition(data, argvals, period, trend_method, bandwidth, n_harmonics)?;
    check_finite_input(data.as_slice(), "data")?;
    additive_parts(data, argvals, options)
}

/// [`decompose_additive`] of checked input. An error if the seasonal design matrix is not finite.
fn additive_parts(
    data: &FdMatrix,
    argvals: &[f64],
    options: Options,
) -> Result<DecomposeResult, FdarError> {
    let (n, m) = data.shape();
    let (trend_part, detrended) = options.trend_method.fit(data, argvals, options.bandwidth)?;
    let n_harm = options.n_harmonics.max(1).min(m / 4);
    let omega = 2.0 * std::f64::consts::PI / options.period;
    let results: Option<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let trend_i: Vec<f64> = (0..m).map(|j| trend_part[(i, j)]).collect();
            let detrended_i: Vec<f64> = (0..m).map(|j| detrended[(i, j)]).collect();
            let (seasonal, remainder) =
                fit_fourier_seasonal(&detrended_i, argvals, omega, n_harm, m)?;
            Some((trend_i, seasonal, remainder))
        })
        .collect();
    let mut trend = FdMatrix::zeros(n, m);
    let mut seasonal = FdMatrix::zeros(n, m);
    let mut remainder = FdMatrix::zeros(n, m);
    let results = results.ok_or_else(|| FdarError::ComputationFailed {
        operation: "seasonal decomposition",
        detail: "the seasonal design matrix is not finite".to_string(),
    })?;
    for (i, (t, s, r)) in results.into_iter().enumerate() {
        for j in 0..m {
            trend[(i, j)] = t[j];
            seasonal[(i, j)] = s[j];
            remainder[(i, j)] = r[j];
        }
    }
    Ok(DecomposeResult {
        trend,
        seasonal,
        remainder,
        period: options.period,
        method: Cow::Borrowed("additive"),
    })
}

/// Multiplicative seasonal decomposition: data = trend * seasonal * remainder
///
/// A period that is not finite and positive, and NaN or infinite `argvals`, give zero trend and
/// seasonal parts with `data` as the remainder. Other input that cannot be used (wrong lengths,
/// fewer than 4 points, one distinct point, an unknown `trend_method`, a polynomial degree that is not
/// below the number of points, a `bandwidth` that is not finite and positive) gives NaN
/// parts, and a NaN or infinite value in a curve makes the parts of this curve NaN.
/// [`try_decompose_multiplicative`] returns an error in all these cases.
///
/// # Arguments
/// * `data` - Matrix (n x m)
/// * `argvals` - Evaluation points of length m, not necessarily evenly spaced
/// * `period` - Period in the units of `argvals`
/// * `trend_method` - How the trend is estimated (of the logarithm of the data):
///   - `"loess"` (the usual choice): local quadratic fit, as [`detrend_loess`] with degree 2
///   - `"spline"`: least-squares cubic spline with evenly spaced knots, `ceil(1 / bandwidth)` pieces
///   - `"linear"`, `"polynomial(d)"` with a degree `d >= 1`: [`detrend_linear`], [`detrend_polynomial`]
///   - `"auto"`: [`auto_detrend`]
///
///   Any other name gives NaN parts, or an error from [`try_decompose_multiplicative`].
/// * `bandwidth` - Fraction of the range of `argvals` for `"loess"` and `"spline"`. **A value below 0.3
///   is raised to 0.3**, because a narrow trend takes up the seasonal part of a series with few
///   periods. For a narrower trend take logarithms and see the example of
///   [`decompose_additive`]. The other methods do not use it, but it must be positive.
/// * `n_harmonics` - Number of sine and cosine pairs of the seasonal part, limited to `1..=m / 4`
pub fn decompose_multiplicative(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> DecomposeResult {
    check_decomposition(data, argvals, period, trend_method, bandwidth, n_harmonics)
        .and_then(|options| multiplicative_parts(data, argvals, options))
        .unwrap_or_else(|_| undecomposed(data, argvals, period, trend_method, "multiplicative"))
}

/// Fallible counterpart of [`decompose_multiplicative`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points, or no more than `d` for `"polynomial(d)"`.
/// - [`FdarError::InvalidParameter`] if the data or `argvals` are not finite, all `argvals` are
///   equal, `period` or `bandwidth` is not finite and positive, or `trend_method` is unknown.
/// - [`FdarError::ComputationFailed`] if the seasonal design matrix overflows.
pub fn try_decompose_multiplicative(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    trend_method: &str,
    bandwidth: f64,
    n_harmonics: usize,
) -> Result<DecomposeResult, FdarError> {
    let options = check_decomposition(data, argvals, period, trend_method, bandwidth, n_harmonics)?;
    check_finite_input(data.as_slice(), "data")?;
    multiplicative_parts(data, argvals, options)
}

/// [`decompose_multiplicative`] of checked input.
fn multiplicative_parts(
    data: &FdMatrix,
    argvals: &[f64],
    options: Options,
) -> Result<DecomposeResult, FdarError> {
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
    let additive_result = additive_parts(&log_data, argvals, options)?;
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
    Ok(DecomposeResult {
        trend,
        seasonal,
        remainder,
        period: options.period,
        method: Cow::Borrowed("multiplicative"),
    })
}
