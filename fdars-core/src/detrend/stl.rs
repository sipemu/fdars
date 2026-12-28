use crate::error::FdarError;
use crate::grid::validate_even_grid;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use crate::utility::check_not_zero;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use super::mark_bad_curves;
use super::stl_cleveland::{self, Windows};

/// Trend, seasonal part, remainder and robustness weights of a series.
pub(super) type StlParts = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

// ============================================================================
// STL Decomposition (Cleveland et al., 1990)
// ============================================================================

/// Result of STL decomposition including robustness weights.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StlResult {
    /// Trend component (n x m)
    pub trend: FdMatrix,
    /// Seasonal component (n x m)
    pub seasonal: FdMatrix,
    /// Remainder/residual component (n x m)
    pub remainder: FdMatrix,
    /// Robustness weights per point (n x m)
    pub weights: FdMatrix,
    /// Period used for decomposition
    pub period: usize,
    /// Seasonal smoothing window
    pub s_window: usize,
    /// Trend smoothing window
    pub t_window: usize,
    /// Window of the LOESS step of the low-pass filter, or `None` if there was none
    pub l_window: Option<usize>,
    /// Number of inner loop iterations performed
    pub inner_iterations: usize,
    /// Number of outer loop iterations performed
    pub outer_iterations: usize,
}

/// How [`stl_decompose_with_config`] treats the ends of the series, the low-pass filter and the defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum StlVariant {
    /// The algorithm of [`stl_decompose`]: windows are cut off at the ends.
    #[default]
    Truncated,
    /// The published algorithm (Cleveland et al. 1990), as in R's `stl`:
    ///
    /// - The cycle-subseries are smoothed one period beyond both ends.
    /// - The low-pass filter averages exactly `period`, `period` and 3 points, then uses LOESS.
    /// - Near the ends the LOESS windows keep their size and are not centered.
    /// - `l_window = None` is the next odd number from `period` on.
    /// - `inner_iterations = None` is 2, or 1 with `robust`; `outer_iterations = None` is 1, or 16 with
    ///   `robust`. This counts the first pass, which `outer` of R's `stl` does not: `Some(k + 1)` is
    ///   `outer = k`.
    /// - As for the other variant, all robustness weights are 1 without `robust`, whatever the number of iterations. In
    ///   R, `robust` only selects the defaults.
    ///
    /// The results are those of `stl(y, s.window, s.degree = 1, s.jump = 1, t.jump = 1, l.jump = 1)` in R. By
    /// default, R fits a constant instead of a line to each cycle-subseries (`s.degree = 0`), and it
    /// interpolates between points that are a tenth of a window apart (the jumps); neither is available here.
    /// With `robust`, R 4.6.2 sometimes takes a wrong median of the absolute remainder: its weights then do not
    /// fit its own remainder, and later iterations differ. This is not copied.
    Cleveland,
}

/// Configuration for STL decomposition.
///
/// Collects all tuning parameters for [`stl_decompose_with_config`], with sensible
/// defaults obtained via [`StlConfig::default()`].
///
/// # Example
/// ```no_run
/// use fdars_core::detrend::stl::StlConfig;
///
/// let mut config = StlConfig::default();
/// config.robust = true;
/// config.s_window = Some(13);
/// ```
///
/// The results of R's `stl`:
/// ```
/// use fdars_core::detrend::stl::{stl_decompose_with_config, StlConfig, StlVariant};
/// use fdars_core::matrix::FdMatrix;
///
/// let y: Vec<f64> = (0..48).map(|i| f64::from(i % 12) + 0.1 * f64::from(i)).collect();
/// let data = FdMatrix::from_column_major(y, 1, 48).unwrap();
/// let mut config = StlConfig::default();
/// config.variant = StlVariant::Cleveland;
/// let r = stl_decompose_with_config(&data, 12, &config);
/// assert_eq!(r.l_window, Some(13));
/// // A season that repeats exactly and a straight line come back without a remainder, also at the ends.
/// assert!(r.remainder.as_slice().iter().all(|v| v.abs() < 1e-9));
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct StlConfig {
    /// Seasonal smoothing window (default: `None` for auto = 7).
    pub s_window: Option<usize>,
    /// Trend smoothing window (default: `None` for auto).
    pub t_window: Option<usize>,
    /// Window of the LOESS step of the low-pass filter (default: `None` for no such step, which is not
    /// the default of R's `stl`; see [`stl_decompose`]).
    pub l_window: Option<usize>,
    /// Whether to use robust (bisquare) weights (default: false). Has no effect with one outer
    /// iteration.
    pub robust: bool,
    /// Number of inner loop iterations (default: `None` for auto = 2).
    pub inner_iterations: Option<usize>,
    /// Number of outer loop iterations (default: `None` for auto = 1 or 15 if robust).
    pub outer_iterations: Option<usize>,
    /// Treatment of the ends and of the low-pass filter (default: [`StlVariant::Truncated`], which differs from
    /// R's `stl`). [`StlVariant::Cleveland`] also has other defaults for `l_window` and the iterations.
    pub variant: StlVariant,
}

/// STL Decomposition using a [`StlConfig`] struct.
///
/// This is the config-based alternative to [`stl_decompose`]. It takes data
/// and period directly, and reads all tuning parameters from the config.
///
/// The points must be evenly spaced. See [`stl_decompose`] for the windows, robust fits and the differences
/// from R's `stl`.
///
/// Input that cannot be used (fewer than 2 periods, `period < 2`, no iterations) gives NaN parts and
/// weights, windows and iterations 0. A NaN or infinite value in a curve makes the results of this curve
/// NaN. [`try_stl_decompose_with_config`] returns an error for both.
///
/// # Arguments
/// * `data` — Functional data matrix (n x m)
/// * `period` — Seasonal period length
/// * `config` — Tuning parameters
pub fn stl_decompose_with_config(data: &FdMatrix, period: usize, config: &StlConfig) -> StlResult {
    if config.variant == StlVariant::Cleveland {
        return match check_stl(
            data,
            period,
            config.inner_iterations,
            config.outer_iterations,
        ) {
            Ok(()) => compute_cleveland(data, period, config),
            Err(_) => unusable(data, period),
        };
    }
    stl_decompose(
        data,
        period,
        config.s_window,
        config.t_window,
        config.l_window,
        config.robust,
        config.inner_iterations,
        config.outer_iterations,
    )
}

/// Fallible counterpart of [`stl_decompose_with_config`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are no curves, fewer than `2 * period` points or a number
///   of iterations is 0.
/// - [`FdarError::InvalidParameter`] if `period < 2` or the data are not finite.
pub fn try_stl_decompose_with_config(
    data: &FdMatrix,
    period: usize,
    config: &StlConfig,
) -> Result<StlResult, FdarError> {
    if config.variant == StlVariant::Cleveland {
        check_stl(
            data,
            period,
            config.inner_iterations,
            config.outer_iterations,
        )?;
        check_finite_input(data.as_slice(), "data")?;
        return Ok(compute_cleveland(data, period, config));
    }
    try_stl_decompose(
        data,
        period,
        config.s_window,
        config.t_window,
        config.l_window,
        config.robust,
        config.inner_iterations,
        config.outer_iterations,
    )
}

/// Require curves of at least two periods and at least one iteration.
fn check_stl(
    data: &FdMatrix,
    period: usize,
    inner_iterations: Option<usize>,
    outer_iterations: Option<usize>,
) -> Result<(), FdarError> {
    if period < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "period",
            message: format!("must be >= 2, got {period}"),
        });
    }
    let (n, m) = data.shape();
    if n == 0 || m / 2 < period {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("at least 1 curve and 2 periods of {period} points"),
            actual: format!("{n} x {m}"),
        });
    }
    check_not_zero(inner_iterations.unwrap_or(2), "inner_iterations")?;
    check_not_zero(outer_iterations.unwrap_or(1), "outer_iterations")
}

/// Failure value: NaN parts, windows and iterations 0.
fn unusable(data: &FdMatrix, period: usize) -> StlResult {
    let (n, m) = data.shape();
    StlResult {
        trend: nan_matrix(n, m),
        seasonal: nan_matrix(n, m),
        remainder: nan_matrix(n, m),
        weights: nan_matrix(n, m),
        period,
        s_window: 0,
        t_window: 0,
        l_window: None,
        inner_iterations: 0,
        outer_iterations: 0,
    }
}

/// STL Decomposition: Seasonal and Trend decomposition using LOESS.
///
/// The points must be evenly spaced.
///
/// Input that cannot be used (fewer than 2 periods, `period < 2`, no iterations) gives NaN parts and
/// weights, windows and iterations 0. A NaN or infinite value in a curve makes the results of this curve
/// NaN. [`try_stl_decompose`] returns an error for both.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `period` - Seasonal period length
/// * `s_window` - Seasonal smoothing window (None for auto)
/// * `t_window` - Trend smoothing window (None for auto)
/// * `l_window` - Window of the LOESS step (degree 1) of the low-pass filter, raised to an odd number of at
///   least 3. `None` leaves this step out, as does 3
/// * `robust` - Whether to use robust weights. They are computed after each outer iteration but the
///   last, so they have no effect with `outer_iterations = Some(1)`
/// * `inner_iterations` - Number of inner loop iterations (None for auto)
/// * `outer_iterations` - Number of outer loop iterations (None for auto)
///
/// # Differences from R's `stl`
///
/// With [`StlVariant::Cleveland`] in [`stl_decompose_with_config`] only the last one is left.
///
/// - R smooths the low-pass filter with `l.window = nextodd(period)` by default. Here this needs
///   `l_window = Some(period)`.
/// - The moving averages of the low-pass filter have an odd number of points: for an even period
///   `period + 1`, so that a small part of the season remains in them. A LOESS step reduces it.
/// - R extends each cycle-subseries by one period at both ends and fits near the ends with full
///   windows. Here the windows are cut off at the ends, so results differ most in the first and last
///   periods.
/// - The seasonal smoothing is locally linear (`s.degree = 1` in R).
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::detrend::stl::stl_decompose;
///
/// let n = 3;
/// let m = 40; // must be >= 2 * period
/// let data = FdMatrix::from_column_major(
///     (0..n * m).map(|i| {
///         let t = (i % m) as f64;
///         (t * std::f64::consts::PI / 5.0).sin() + t * 0.01
///     }).collect(),
///     n, m,
/// ).unwrap();
/// let result = stl_decompose(&data, 10, None, None, None, false, None, None);
/// assert_eq!(result.trend.shape(), (n, m));
/// assert_eq!(result.seasonal.shape(), (n, m));
/// assert_eq!(result.remainder.shape(), (n, m));
/// assert_eq!(result.l_window, None);
///
/// // With the LOESS step of the low-pass filter, as in R:
/// let result = stl_decompose(&data, 10, None, None, Some(10), false, None, None);
/// assert_eq!(result.l_window, Some(11));
/// ```
pub fn stl_decompose(
    data: &FdMatrix,
    period: usize,
    s_window: Option<usize>,
    t_window: Option<usize>,
    l_window: Option<usize>,
    robust: bool,
    inner_iterations: Option<usize>,
    outer_iterations: Option<usize>,
) -> StlResult {
    if check_stl(data, period, inner_iterations, outer_iterations).is_err() {
        return unusable(data, period);
    }
    compute_stl_decompose(
        data,
        period,
        s_window,
        t_window,
        l_window,
        robust,
        inner_iterations,
        outer_iterations,
    )
}

/// Fallible counterpart of [`stl_decompose`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are no curves, fewer than `2 * period` points or a number
///   of iterations is 0.
/// - [`FdarError::InvalidParameter`] if `period < 2` or the data are not finite.
pub fn try_stl_decompose(
    data: &FdMatrix,
    period: usize,
    s_window: Option<usize>,
    t_window: Option<usize>,
    l_window: Option<usize>,
    robust: bool,
    inner_iterations: Option<usize>,
    outer_iterations: Option<usize>,
) -> Result<StlResult, FdarError> {
    check_stl(data, period, inner_iterations, outer_iterations)?;
    check_finite_input(data.as_slice(), "data")?;
    Ok(compute_stl_decompose(
        data,
        period,
        s_window,
        t_window,
        l_window,
        robust,
        inner_iterations,
        outer_iterations,
    ))
}

fn compute_stl_decompose(
    data: &FdMatrix,
    period: usize,
    s_window: Option<usize>,
    t_window: Option<usize>,
    l_window: Option<usize>,
    robust: bool,
    inner_iterations: Option<usize>,
    outer_iterations: Option<usize>,
) -> StlResult {
    let (s_win, t_win) = smoothing_windows(period, s_window, t_window);
    let l_win = l_window.map(|w| w.max(3) | 1);
    let n_inner = inner_iterations.unwrap_or(2);
    let n_outer = outer_iterations.unwrap_or(if robust { 15 } else { 1 });
    let fit = |curve: &[f64]| {
        stl_single_series(curve, period, s_win, t_win, l_win, robust, n_inner, n_outer)
    };
    StlResult {
        period,
        s_window: s_win,
        t_window: t_win,
        l_window: l_win,
        inner_iterations: n_inner,
        outer_iterations: n_outer,
        ..fit_curves(data, fit)
    }
}

/// Seasonal and trend window. R's default for the trend.
fn smoothing_windows(
    period: usize,
    s_window: Option<usize>,
    t_window: Option<usize>,
) -> (usize, usize) {
    let s_win = s_window.unwrap_or(7).max(3) | 1;
    let t_win = t_window.unwrap_or_else(|| {
        let ratio = 1.5 * period as f64 / (1.0 - 1.5 / s_win as f64);
        let val = ratio.ceil() as usize;
        val.max(3) | 1
    });
    (s_win, t_win)
}

fn compute_cleveland(data: &FdMatrix, period: usize, config: &StlConfig) -> StlResult {
    let (seasonal, trend) = smoothing_windows(period, config.s_window, config.t_window);
    let (inner, passes) = if config.robust { (1, 16) } else { (2, 1) };
    let windows = Windows {
        period,
        seasonal,
        trend: trend.max(3) | 1,
        low_pass: config.l_window.unwrap_or(period).max(3) | 1,
        inner: config.inner_iterations.unwrap_or(inner),
        passes: config.outer_iterations.unwrap_or(passes),
        robust: config.robust,
    };
    StlResult {
        period,
        s_window: windows.seasonal,
        t_window: windows.trend,
        l_window: Some(windows.low_pass),
        inner_iterations: windows.inner,
        outer_iterations: windows.passes,
        ..fit_curves(data, |curve| stl_cleveland::decompose(curve, &windows))
    }
}

/// Decompose every curve with `fit`. The windows and iterations are those of [`unusable`].
fn fit_curves(data: &FdMatrix, fit: impl Fn(&[f64]) -> StlParts + Sync) -> StlResult {
    let (n, m) = data.shape();
    let results: Vec<StlParts> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let curve: Vec<f64> = (0..m).map(|j| data[(i, j)]).collect();
            fit(&curve)
        })
        .collect();
    let mut trend = FdMatrix::zeros(n, m);
    let mut seasonal = FdMatrix::zeros(n, m);
    let mut remainder = FdMatrix::zeros(n, m);
    let mut weights = FdMatrix::from_column_major(vec![1.0; n * m], n, m)
        .expect("dimension invariant: data.len() == n * m");
    for (i, (t, s, r, w)) in results.into_iter().enumerate() {
        for j in 0..m {
            trend[(i, j)] = t[j];
            seasonal[(i, j)] = s[j];
            remainder[(i, j)] = r[j];
            weights[(i, j)] = w[j];
        }
    }
    mark_bad_curves(
        data,
        &mut [&mut trend, &mut seasonal, &mut remainder, &mut weights],
        &mut [],
    );
    StlResult {
        trend,
        seasonal,
        remainder,
        weights,
        ..unusable(data, 0)
    }
}

fn stl_single_series(
    data: &[f64],
    period: usize,
    s_window: usize,
    t_window: usize,
    l_window: Option<usize>,
    robust: bool,
    n_inner: usize,
    n_outer: usize,
) -> StlParts {
    let m = data.len();
    let mut trend = vec![0.0; m];
    let mut seasonal = vec![0.0; m];
    let mut weights = vec![1.0; m];
    for outer in 0..n_outer {
        for _inner in 0..n_inner {
            let detrended: Vec<f64> = data
                .iter()
                .zip(trend.iter())
                .map(|(&y, &t)| y - t)
                .collect();
            let cycle_smoothed = smooth_cycle_subseries(&detrended, period, s_window, &weights);
            let low_pass = stl_lowpass_filter(&cycle_smoothed, period, l_window);
            seasonal = cycle_smoothed
                .iter()
                .zip(low_pass.iter())
                .map(|(&c, &l)| c - l)
                .collect();
            let deseasonalized: Vec<f64> = data
                .iter()
                .zip(seasonal.iter())
                .map(|(&y, &s)| y - s)
                .collect();
            trend = weighted_loess(&deseasonalized, t_window, &weights);
        }
        if robust && outer < n_outer - 1 {
            let remainder: Vec<f64> = data
                .iter()
                .zip(trend.iter())
                .zip(seasonal.iter())
                .map(|((&y, &t), &s)| y - t - s)
                .collect();
            weights = compute_robustness_weights(&remainder);
        }
    }
    let remainder: Vec<f64> = data
        .iter()
        .zip(trend.iter())
        .zip(seasonal.iter())
        .map(|((&y, &t), &s)| y - t - s)
        .collect();
    (trend, seasonal, remainder, weights)
}

fn smooth_cycle_subseries(
    data: &[f64],
    period: usize,
    s_window: usize,
    weights: &[f64],
) -> Vec<f64> {
    let m = data.len();
    let n_cycles = m.div_ceil(period);
    let mut result = vec![0.0; m];
    for pos in 0..period {
        let mut subseries_idx: Vec<usize> = Vec::new();
        let mut subseries_vals: Vec<f64> = Vec::new();
        let mut subseries_weights: Vec<f64> = Vec::new();
        for cycle in 0..n_cycles {
            let idx = cycle * period + pos;
            if idx < m {
                subseries_idx.push(idx);
                subseries_vals.push(data[idx]);
                subseries_weights.push(weights[idx]);
            }
        }
        if subseries_vals.is_empty() {
            continue;
        }
        let smoothed = weighted_loess(&subseries_vals, s_window, &subseries_weights);
        for (i, &idx) in subseries_idx.iter().enumerate() {
            result[idx] = smoothed[i];
        }
    }
    result
}

/// Low-pass filter of the smoothed cycle-subseries: moving averages of `period`, `period` and 3 points
/// (an even `period` averages `period + 1` points), then LOESS over `l_window` points if one is set.
/// As in R's `stl`, the LOESS step does not use the robustness weights.
fn stl_lowpass_filter(data: &[f64], period: usize, l_window: Option<usize>) -> Vec<f64> {
    let ma1 = moving_average(data, period);
    let ma2 = moving_average(&ma1, period);
    let low_pass = moving_average(&ma2, 3);
    match l_window {
        Some(window) => weighted_loess(&low_pass, window, &vec![1.0; low_pass.len()]),
        None => low_pass,
    }
}

fn moving_average(data: &[f64], window: usize) -> Vec<f64> {
    let m = data.len();
    if m == 0 || window == 0 {
        return data.to_vec();
    }
    let half = window / 2;
    let mut result = vec![0.0; m];
    for i in 0..m {
        let start = i.saturating_sub(half);
        let end = (i + half + 1).min(m);
        let sum: f64 = data[start..end].iter().sum();
        let count = (end - start) as f64;
        result[i] = sum / count;
    }
    result
}

fn weighted_loess(data: &[f64], window: usize, weights: &[f64]) -> Vec<f64> {
    let m = data.len();
    if m == 0 {
        return vec![];
    }
    let half = window / 2;
    let mut result = vec![0.0; m];
    for i in 0..m {
        let start = i.saturating_sub(half);
        let end = (i + half + 1).min(m);
        let mut sum_w = 0.0;
        let mut sum_wx = 0.0;
        let mut sum_wy = 0.0;
        let mut sum_wxx = 0.0;
        let mut sum_wxy = 0.0;
        for j in start..end {
            let dist = (j as f64 - i as f64).abs() / (half.max(1) as f64);
            let tricube = if dist < 1.0 {
                (1.0 - dist.powi(3)).powi(3)
            } else {
                0.0
            };
            let w = tricube * weights[j];
            let x = j as f64;
            let y = data[j];
            sum_w += w;
            sum_wx += w * x;
            sum_wy += w * y;
            sum_wxx += w * x * x;
            sum_wxy += w * x * y;
        }
        if sum_w > 1e-10 {
            let denom = sum_w * sum_wxx - sum_wx * sum_wx;
            if denom.abs() > 1e-10 {
                let intercept = (sum_wxx * sum_wy - sum_wx * sum_wxy) / denom;
                let slope = (sum_w * sum_wxy - sum_wx * sum_wy) / denom;
                result[i] = intercept + slope * i as f64;
            } else {
                result[i] = sum_wy / sum_w;
            }
        } else {
            result[i] = data[i];
        }
    }
    result
}

fn compute_robustness_weights(residuals: &[f64]) -> Vec<f64> {
    let m = residuals.len();
    if m == 0 {
        return vec![];
    }
    let mut abs_residuals: Vec<f64> = residuals.iter().map(|&r| r.abs()).collect();
    crate::helpers::sort_nan_safe(&mut abs_residuals);
    let median_idx = m / 2;
    let mad = if m % 2 == 0 {
        (abs_residuals[median_idx - 1] + abs_residuals[median_idx]) / 2.0
    } else {
        abs_residuals[median_idx]
    };
    let h = 6.0 * mad.max(1e-10);
    residuals
        .iter()
        .map(|&r| {
            let u = r.abs() / h;
            if u < 1.0 {
                (1.0 - u * u).powi(2)
            } else {
                0.0
            }
        })
        .collect()
}

/// Wrapper function for functional data STL decomposition, without the LOESS step of the low-pass filter
/// (`l_window = None` in [`stl_decompose`]).
///
/// `period` is a number of points. `argvals` is only used to check that the grid is evenly spaced.
///
/// An uneven grid, or one of the wrong length, gives NaN parts, as does other input that
/// [`stl_decompose`] cannot use. [`try_stl_fdata`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::detrend::stl_fdata;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // A line and a season of 12 points.
/// let t: Vec<f64> = (0..120).map(f64::from).collect();
/// let x = t.iter().map(|t| 0.1 * t + (TAU * t / 12.0).sin()).collect();
/// let data = FdMatrix::from_column_major(x, 1, 120).unwrap();
/// let r = stl_fdata(&data, &t, 12, None, None, false);
/// for j in 0..120 {
///     let sum = r.trend[(0, j)] + r.seasonal[(0, j)] + r.remainder[(0, j)];
///     assert!((sum - data[(0, j)]).abs() < 1e-12);
/// }
/// // Away from the ends the parts are found.
/// assert!((24..96).all(|j| (r.trend[(0, j)] - 0.1 * t[j]).abs() < 0.05));
/// assert!((24..96).all(|j| (r.seasonal[(0, j)] - (TAU * t[j] / 12.0).sin()).abs() < 0.05));
/// ```
pub fn stl_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    period: usize,
    s_window: Option<usize>,
    t_window: Option<usize>,
    robust: bool,
) -> StlResult {
    if validate_even_grid(argvals, data.ncols()).is_err() {
        return unusable(data, period);
    }
    stl_decompose(data, period, s_window, t_window, None, robust, None, None)
}

/// Fallible counterpart of [`stl_fdata`]: same result on valid input.
///
/// # Errors
///
/// Those of [`try_stl_decompose`], and an error if `argvals` does not have one value per point or is not
/// finite, strictly increasing and evenly spaced.
pub fn try_stl_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    period: usize,
    s_window: Option<usize>,
    t_window: Option<usize>,
    robust: bool,
) -> Result<StlResult, FdarError> {
    validate_even_grid(argvals, data.ncols())?;
    try_stl_decompose(data, period, s_window, t_window, None, robust, None, None)
}
