use super::checks::{check_any_curves, check_even_curves};
use crate::basis::fourier_basis_with_period;
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::linalg::{is_constant, sum_of_squares};
use crate::matrix::FdMatrix;
use crate::utility::{check_not_zero, check_positive};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;
use std::f64::consts::PI;

use super::{
    compute_mean_curve, cwt_morlet_fft, interior_bounds, periodogram, sum_harmonic_power,
    StrengthMethod,
};

/// Measure seasonal strength using variance decomposition.
///
/// Computes SS = Var(seasonal_component) / Var(total) where the seasonal
/// component is extracted using Fourier basis.
///
/// The grid may be uneven.
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an invalid
/// period, no harmonics) gives NaN;
/// [`try_seasonal_strength_variance`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m)
/// * `argvals` - Evaluation points
/// * `period` - Seasonal period
/// * `n_harmonics` - Number of Fourier harmonics to use
///
/// # Returns
/// Seasonal strength in [0, 1]
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::seasonal_strength_variance;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // 8 periods of length 2.5, with 20 points each.
/// let t: Vec<f64> = (0..160).map(|j| j as f64 / 8.0).collect();
/// let x: Vec<f64> = t.iter().map(|t| 3.0 + (TAU * t / 2.5).sin()).collect();
/// let data = FdMatrix::from_column_major(x, 1, 160).unwrap();
/// // The whole variance has the period 2.5, and none of it the period 4.
/// assert!(seasonal_strength_variance(&data, &t, 2.5, 1) > 0.999);
/// assert!(seasonal_strength_variance(&data, &t, 4.0, 1) < 1e-9);
/// ```
pub fn seasonal_strength_variance(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    n_harmonics: usize,
) -> f64 {
    try_seasonal_strength_variance(data, argvals, period, n_harmonics).unwrap_or(f64::NAN)
}

/// Fallible counterpart of [`seasonal_strength_variance`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points, or `n_harmonics == 0`.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite and
///   increasing, or `period` is not finite and positive.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::seasonal::{seasonal_strength_variance, try_seasonal_strength_variance};
///
/// let t: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
/// let mut y: Vec<f64> = t.iter().map(|t| (std::f64::consts::PI * t).sin()).collect();
/// let data = FdMatrix::from_column_major(y.clone(), 1, 100).unwrap();
/// assert!(try_seasonal_strength_variance(&data, &t, 2.0, 3).unwrap() > 0.99);
///
/// y[7] = f64::NAN;
/// let data = FdMatrix::from_column_major(y, 1, 100).unwrap();
/// assert!(try_seasonal_strength_variance(&data, &t, 2.0, 3).is_err());
/// assert!(seasonal_strength_variance(&data, &t, 2.0, 3).is_nan());
/// ```
pub fn try_seasonal_strength_variance(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    n_harmonics: usize,
) -> Result<f64, FdarError> {
    check_any_curves(data, argvals)?;
    check_positive(period, "period")?;
    check_not_zero(n_harmonics, "n_harmonics")?;
    Ok(compute_seasonal_strength_variance(
        data,
        argvals,
        period,
        n_harmonics,
    ))
}

fn compute_seasonal_strength_variance(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    n_harmonics: usize,
) -> f64 {
    let m = data.ncols();
    // Compute mean curve
    let mean_curve = compute_mean_curve(data);

    // Total variance
    let global_mean: f64 = mean_curve.iter().sum::<f64>() / m as f64;
    let total_var: f64 = mean_curve
        .iter()
        .map(|&x| (x - global_mean).powi(2))
        .sum::<f64>()
        / m as f64;

    if is_constant(total_var * m as f64, sum_of_squares(&mean_curve)) {
        return 0.0;
    }

    // Fit Fourier basis to extract seasonal component
    let nbasis = 1 + 2 * n_harmonics;
    let basis = fourier_basis_with_period(argvals, nbasis, period);

    // Project data onto basis (simple least squares for mean curve)
    let mut seasonal = vec![0.0; m];
    for k in 1..nbasis {
        // Skip DC component
        let b_sum: f64 = (0..m).map(|j| basis[j + k * m].powi(2)).sum();
        if b_sum > 1e-15 {
            let coef: f64 = (0..m)
                .map(|j| mean_curve[j] * basis[j + k * m])
                .sum::<f64>()
                / b_sum;
            for j in 0..m {
                seasonal[j] += coef * basis[j + k * m];
            }
        }
    }

    // Seasonal variance
    let seasonal_mean: f64 = seasonal.iter().sum::<f64>() / m as f64;
    let seasonal_var: f64 = seasonal
        .iter()
        .map(|&x| (x - seasonal_mean).powi(2))
        .sum::<f64>()
        / m as f64;

    (seasonal_var / total_var).min(1.0)
}

/// Measure seasonal strength using spectral method.
///
/// Computes SS = power at seasonal frequencies / total power.
///
/// The grid must be evenly spaced (see [`estimate_period_fft`](crate::seasonal::estimate_period_fft)); on an
/// uneven grid use [`seasonal_strength_variance`].
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven
/// grid, an invalid period) gives NaN;
/// [`try_seasonal_strength_spectral`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m)
/// * `argvals` - Evaluation points
/// * `period` - Seasonal period
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::seasonal_strength_spectral;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // Sines with the periods 2.5 and 2.5 / 1.5 and the variances 4/2 and 1/2.
/// let t: Vec<f64> = (0..160).map(|j| j as f64 / 8.0).collect();
/// let x = t.iter().map(|t| 2.0 * (TAU * t / 2.5).sin() + (1.5 * TAU * t / 2.5).sin()).collect();
/// let data = FdMatrix::from_column_major(x, 1, 160).unwrap();
/// // The first one has 4/5 of the power.
/// assert!((seasonal_strength_spectral(&data, &t, 2.5) - 0.8).abs() < 1e-9);
/// ```
pub fn seasonal_strength_spectral(data: &FdMatrix, argvals: &[f64], period: f64) -> f64 {
    try_seasonal_strength_spectral(data, argvals, period).unwrap_or(f64::NAN)
}

/// Fallible counterpart of [`seasonal_strength_spectral`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and evenly spaced, or `period` is not finite and positive.
pub fn try_seasonal_strength_spectral(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
) -> Result<f64, FdarError> {
    check_even_curves(data, argvals, 4)?;
    check_positive(period, "period")?;
    Ok(compute_seasonal_strength_spectral(data, argvals, period))
}

fn compute_seasonal_strength_spectral(data: &FdMatrix, argvals: &[f64], period: f64) -> f64 {
    // Compute mean curve
    let mean_curve = compute_mean_curve(data);

    let (frequencies, power) = periodogram(&mean_curve, argvals);

    if frequencies.len() < 2 {
        return f64::NAN;
    }

    let fundamental_freq = 1.0 / period;
    let (seasonal_power, total_power) =
        sum_harmonic_power(&frequencies, &power, fundamental_freq, 0.1);

    // A constant curve has only the power of rounding errors.
    if is_constant(total_power, total_power + power[0]) {
        return 0.0;
    }

    (seasonal_power / total_power).min(1.0)
}

/// Compute seasonal strength using Morlet wavelet power at the target period.
///
/// This method uses the Continuous Wavelet Transform (CWT) with a Morlet wavelet
/// to measure power at the specified seasonal period. Unlike spectral methods,
/// wavelets provide time-localized frequency information.
///
/// The grid must be evenly spaced (see [`estimate_period_fft`](crate::seasonal::estimate_period_fft)); on an
/// uneven grid use [`seasonal_strength_variance`].
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven
/// grid, an invalid period) gives NaN;
/// [`try_seasonal_strength_wavelet`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m)
/// * `argvals` - Evaluation points
/// * `period` - Seasonal period in argvals units
///
/// # Returns
/// Seasonal strength as ratio of wavelet power to total variance (0 to 1)
///
/// # Notes
/// - Uses Morlet wavelet with omega0 = 6 (standard choice)
/// - Scale is computed as: scale = period * omega0 / (2*pi)
/// - Strength is computed over the interior 80% of the signal to avoid edge effects
pub fn seasonal_strength_wavelet(data: &FdMatrix, argvals: &[f64], period: f64) -> f64 {
    try_seasonal_strength_wavelet(data, argvals, period).unwrap_or(f64::NAN)
}

/// Fallible counterpart of [`seasonal_strength_wavelet`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and evenly spaced, or `period` is not finite and positive.
pub fn try_seasonal_strength_wavelet(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
) -> Result<f64, FdarError> {
    check_even_curves(data, argvals, 4)?;
    check_positive(period, "period")?;
    Ok(compute_seasonal_strength_wavelet(data, argvals, period))
}

fn compute_seasonal_strength_wavelet(data: &FdMatrix, argvals: &[f64], period: f64) -> f64 {
    let m = data.ncols();
    // Compute mean curve
    let mean_curve = compute_mean_curve(data);

    // Remove DC component
    let dc: f64 = mean_curve.iter().sum::<f64>() / m as f64;
    let detrended: Vec<f64> = mean_curve.iter().map(|&x| x - dc).collect();

    // Compute total variance
    let total_variance: f64 = detrended.iter().map(|&x| x * x).sum::<f64>() / m as f64;

    if is_constant(total_variance * m as f64, sum_of_squares(&mean_curve)) {
        return 0.0;
    }

    // Compute wavelet transform at the seasonal scale
    let omega0 = 6.0;
    let scale = period * omega0 / (2.0 * PI);
    let wavelet_coeffs = cwt_morlet_fft(&detrended, argvals, scale, omega0);

    if wavelet_coeffs.is_empty() {
        return f64::NAN;
    }

    // Compute wavelet power, skipping edges (10% on each side)
    let Some((interior_start, interior_end)) = interior_bounds(m) else {
        return f64::NAN;
    };

    let wavelet_power: f64 = wavelet_coeffs[interior_start..interior_end]
        .iter()
        .map(nalgebra::Complex::norm_sqr)
        .sum::<f64>()
        / (interior_end - interior_start) as f64;

    // Return ratio of wavelet power to total variance
    // Normalize so that a pure sine at the target period gives ~1.0
    (wavelet_power / total_variance).sqrt().min(1.0)
}

/// Compute time-varying seasonal strength using sliding windows.
///
/// The grid must be evenly spaced because the window has a fixed number of points. A window with
/// fewer than 4 points gives NaN.
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, an invalid
/// period or window size) gives an empty vector; [`try_seasonal_strength_windowed`] returns an error
/// instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m)
/// * `argvals` - Evaluation points
/// * `period` - Seasonal period
/// * `window_size` - Window width (recommended: 2 * period)
/// * `method` - Method for computing strength (Variance or Spectral)
///
/// # Returns
/// Seasonal strength at each time point
pub fn seasonal_strength_windowed(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    window_size: f64,
    method: StrengthMethod,
) -> Vec<f64> {
    try_seasonal_strength_windowed(data, argvals, period, window_size, method).unwrap_or_default()
}

/// Fallible counterpart of [`seasonal_strength_windowed`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and evenly spaced, or `period` or `window_size` is not finite and positive.
pub fn try_seasonal_strength_windowed(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    window_size: f64,
    method: StrengthMethod,
) -> Result<Vec<f64>, FdarError> {
    check_even_curves(data, argvals, 4)?;
    check_positive(period, "period")?;
    check_positive(window_size, "window_size")?;
    Ok(compute_seasonal_strength_windowed(
        data,
        argvals,
        period,
        window_size,
        method,
    ))
}

fn compute_seasonal_strength_windowed(
    data: &FdMatrix,
    argvals: &[f64],
    period: f64,
    window_size: f64,
    method: StrengthMethod,
) -> Vec<f64> {
    let m = data.ncols();
    let dt = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
    let half_window_points = ((window_size / 2.0) / dt).round() as usize;

    // Compute mean curve
    let mean_curve = compute_mean_curve(data);

    iter_maybe_parallel!(0..m)
        .map(|center| {
            let start = center.saturating_sub(half_window_points);
            let end = (center + half_window_points + 1).min(m);
            let window_m = end - start;

            if window_m < 4 {
                return f64::NAN;
            }

            let window_data: Vec<f64> = mean_curve[start..end].to_vec();
            let window_argvals: Vec<f64> = argvals[start..end].to_vec();

            // Create single-sample FdMatrix for the strength functions
            let single_mat = FdMatrix::from_column_major(window_data, 1, window_m)
                .expect("dimension invariant: data.len() == n * m");

            match method {
                StrengthMethod::Variance => {
                    compute_seasonal_strength_variance(&single_mat, &window_argvals, period, 3)
                }
                StrengthMethod::Spectral => {
                    compute_seasonal_strength_spectral(&single_mat, &window_argvals, period)
                }
            }
        })
        .collect()
}
