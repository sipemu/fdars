use super::acf_peaks::{period_between_lags, trend_free_peak};
use super::autoperiod::{detrend, without_trend};
use super::checks::{check_any_curves, check_even_curves, check_flat};
use super::tones::{refined_periods, Tones};
use super::{compute_mean_curve, periodogram, DetectedPeriod, PeriodEstimate};
use crate::basis::fourier_basis_with_period;
use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::slice_maybe_parallel;
use crate::utility::{check_finite_value, check_not_zero, check_positive};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Failure value: no period.
fn no_period() -> PeriodEstimate {
    PeriodEstimate {
        period: f64::NAN,
        frequency: f64::NAN,
        power: 0.0,
        confidence: 0.0,
    }
}

/// Estimate period using FFT periodogram.
///
/// Finds the dominant frequency in the periodogram (excluding DC) and
/// returns the corresponding period.
///
/// The frequencies are whole numbers of cycles over the series, so that the period can be off by half a
/// cycle: 25 % for 2.5 cycles, 5 % for 10.5. [`estimate_period_fft_refined`], [`detect_multiple_periods`] and
/// [`lomb_scargle`](crate::seasonal::lomb_scargle) also find periods in between.
///
/// The largest value of the periodogram decides. A shape with two humps per cycle often has its largest value at the
/// second harmonic, and half the period is returned; [`estimate_period_acf`] or
/// [`matrix_profile`](crate::seasonal::matrix_profile) find the period of such shapes.
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, too few
/// points) gives a NaN period with confidence 0; [`try_estimate_period_fft`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m)
/// * `argvals` - Evaluation points (time values)
///
/// # Returns
/// Period estimate with confidence measure
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::estimate_period_fft;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // 8 periods of length 2.5, with 20 points each.
/// let t: Vec<f64> = (0..160).map(|j| j as f64 / 8.0).collect();
/// let x: Vec<f64> = t.iter().map(|t| 3.0 + (TAU * t / 2.5).sin()).collect();
/// let data = FdMatrix::from_column_major(x, 1, 160).unwrap();
/// let r = estimate_period_fft(&data, &t);
/// assert!((r.period - 2.5).abs() < 1e-9);
/// assert!((r.frequency - 0.4).abs() < 1e-9);
/// ```
pub fn estimate_period_fft(data: &FdMatrix, argvals: &[f64]) -> PeriodEstimate {
    try_estimate_period_fft(data, argvals).unwrap_or_else(|_| no_period())
}

/// Fallible counterpart of [`estimate_period_fft`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `argvals` does not have one value per point, there are no curves
///   or fewer than 4 points.
/// - [`FdarError::InvalidParameter`] if the data are not finite or `argvals` is not finite,
///   strictly increasing and evenly spaced.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::seasonal::{lomb_scargle, try_estimate_period_fft};
///
/// let wave = |t: &f64| (2.0 * std::f64::consts::PI * t / 2.5).sin();
/// let even: Vec<f64> = (0..200).map(|i| i as f64 * 0.1).collect();
/// let data = FdMatrix::from_column_major(even.iter().map(wave).collect(), 1, 200).unwrap();
/// let est = try_estimate_period_fft(&data, &even).unwrap();
/// assert!((est.period - 2.5).abs() < 0.1);
///
/// // Points that get further apart: an error, and Lomb-Scargle finds the period.
/// let uneven: Vec<f64> = (0..200).map(|i| 20.0 * (i as f64 / 199.0).powf(1.5)).collect();
/// let y: Vec<f64> = uneven.iter().map(wave).collect();
/// let data = FdMatrix::from_column_major(y.clone(), 1, 200).unwrap();
/// assert!(try_estimate_period_fft(&data, &uneven).is_err());
/// let est = lomb_scargle(&uneven, &y, None, None, None);
/// assert!((est.peak_period - 2.5).abs() < 0.1);
/// ```
pub fn try_estimate_period_fft(
    data: &FdMatrix,
    argvals: &[f64],
) -> Result<PeriodEstimate, FdarError> {
    check_even_curves(data, argvals, 4)?;
    Ok(compute_estimate_period_fft(data, argvals))
}

fn compute_estimate_period_fft(data: &FdMatrix, argvals: &[f64]) -> PeriodEstimate {
    // Compute mean curve first
    let mean_curve = compute_mean_curve(data);

    let (frequencies, power) = periodogram(&mean_curve, argvals);

    if frequencies.len() < 2 {
        return no_period();
    }

    // Find peak in power spectrum (skip DC component at index 0)
    let mut max_power = 0.0;
    let mut max_idx = 1;
    for (i, &p) in power.iter().enumerate().skip(1) {
        if p > max_power {
            max_power = p;
            max_idx = i;
        }
    }

    let dominant_freq = frequencies[max_idx];
    let period = if dominant_freq > 0.0 {
        1.0 / dominant_freq
    } else {
        f64::INFINITY
    };

    // Confidence: ratio of peak power to mean power (excluding DC)
    let mean_power: f64 = power.iter().skip(1).sum::<f64>() / (power.len() - 1) as f64;
    let confidence = if mean_power > 1e-15 {
        max_power / mean_power
    } else {
        0.0
    };

    PeriodEstimate {
        period,
        frequency: dominant_freq,
        power: max_power,
        confidence,
    }
}

/// Estimate period using FFT periodogram, also between two FFT frequencies.
///
/// Finds the FFT frequency of [`estimate_period_fft`] and moves the period to where the neighbouring Fourier
/// coefficients put it. It stays the same, with the same bits, unless they show another one (see
/// [`detect_multiple_periods`]). `frequency` is `1 / period`; `power` and `confidence` are those of the FFT
/// frequency.
///
/// The largest value of the periodogram decides, so that a trend is still reported as a period of about the
/// length of the series, and a shape with several humps as a fraction of its period.
///
/// # Errors
///
/// Those of [`try_estimate_period_fft`].
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::seasonal::{estimate_period_fft, estimate_period_fft_refined};
///
/// // 2.5 cycles
/// let t: Vec<f64> = (0..200).map(f64::from).collect();
/// let y = t.iter().map(|t| (2.0 * std::f64::consts::PI * t / 80.0).sin()).collect();
/// let data = FdMatrix::from_column_major(y, 1, 200).unwrap();
/// assert!((estimate_period_fft(&data, &t).period - 80.0).abs() > 10.0);
/// assert!((estimate_period_fft_refined(&data, &t).unwrap().period - 80.0).abs() < 1.0);
/// ```
pub fn estimate_period_fft_refined(
    data: &FdMatrix,
    argvals: &[f64],
) -> Result<PeriodEstimate, FdarError> {
    let mut est = try_estimate_period_fft(data, argvals)?;
    let mean_curve = compute_mean_curve(data);
    est.period = refined_fft_period(&mean_curve, argvals, est.frequency, est.period);
    if est.period.is_finite() {
        est.frequency = 1.0 / est.period;
    }
    Ok(est)
}

/// Period near the FFT frequency `frequency` with the period `period`.
pub(super) fn refined_fft_period(
    data: &[f64],
    argvals: &[f64],
    frequency: f64,
    period: f64,
) -> f64 {
    let m = data.len();
    let span = (argvals[m - 1] - argvals[0]) / (m - 1) as f64 * m as f64;
    let bin = (frequency * span).round() as usize;
    if bin == 0 || !period.is_finite() {
        return period;
    }
    // A trend leaks into the coefficients, but a single cycle would largely be taken for a trend.
    let y = if bin == 1 {
        data.to_vec()
    } else {
        detrend(data, argvals)
    };
    refined_periods(y, argvals, &[(bin, period)])[0]
}

/// Estimate period using autocorrelation function.
///
/// Finds the first peak in the ACF after lag 0 that stands out from its valleys at least 75 % as much as the
/// most prominent peak. Peaks from noise at short lags and the smaller ones of a shape with
/// several humps are passed over. The period is a whole number of grid steps;
/// [`estimate_period_acf_refined`] also finds those in between.
///
/// A linear trend lowers the peaks and can hide the period. If the series has one, the autocorrelation
/// without it shows the period, unless a peak stands out about as much with the trend. Any other trend stays in
/// the series: what a straight line leaves of a curved one can look like a period of about half the series.
///
/// Data without a period still have a peak. With a `max_lag` of half the length, `confidence`, the autocorrelation at
/// the period, is below `3 / sqrt(m)` for 95 % of white noise series. A more sensitive check is
/// [the test for a period](crate::seasonal#is-there-a-period).
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, too few
/// points) gives a NaN period with confidence 0; [`try_estimate_period_acf`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m) as flat slice
/// * `n` - Number of samples
/// * `m` - Number of evaluation points
/// * `argvals` - Evaluation points
/// * `max_lag` - Maximum lag to consider (in number of points)
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::estimate_period_acf;
/// use std::f64::consts::TAU;
///
/// // 8 periods of length 2.5, with 20 points each.
/// let t: Vec<f64> = (0..160).map(|j| j as f64 / 8.0).collect();
/// let x: Vec<f64> = t.iter().map(|t| 3.0 + (TAU * t / 2.5).sin()).collect();
/// let r = estimate_period_acf(&x, 1, 160, &t, 80);
/// assert!((r.period - 2.5).abs() < 1e-9);
/// ```
pub fn estimate_period_acf(
    data: &[f64],
    n: usize,
    m: usize,
    argvals: &[f64],
    max_lag: usize,
) -> PeriodEstimate {
    try_estimate_period_acf(data, n, m, argvals, max_lag).unwrap_or_else(|_| no_period())
}

/// Fallible counterpart of [`estimate_period_acf`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `data` does not have `n * m` values, `argvals` does not have
///   `m` values, `n == 0` or `m < 4`.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and evenly spaced, or `max_lag < 4`.
///
/// Valid data without a peak in the autocorrelation give `Ok` with a NaN period.
pub fn try_estimate_period_acf(
    data: &[f64],
    n: usize,
    m: usize,
    argvals: &[f64],
    max_lag: usize,
) -> Result<PeriodEstimate, FdarError> {
    let mat = check_acf_input(data, n, m, argvals, max_lag)?;
    Ok(compute_estimate_period_acf(&mat, argvals, max_lag).0)
}

fn check_acf_input(
    data: &[f64],
    n: usize,
    m: usize,
    argvals: &[f64],
    max_lag: usize,
) -> Result<FdMatrix, FdarError> {
    let mat = check_flat(data, n, m)?;
    check_even_curves(&mat, argvals, 4)?;
    if max_lag < 4 {
        return Err(FdarError::InvalidParameter {
            parameter: "max_lag",
            message: format!("must be >= 4 to contain a peak, got {max_lag}"),
        });
    }
    Ok(mat)
}

/// The period, and the autocorrelation with the lag of its peak.
fn compute_estimate_period_acf(
    data: &FdMatrix,
    argvals: &[f64],
    max_lag: usize,
) -> (PeriodEstimate, Option<(Vec<f64>, usize)>) {
    // Compute mean curve
    let m = data.ncols();
    let mean_curve = compute_mean_curve(data);

    let flat = without_trend(&mean_curve, argvals);
    let Some((acf, peak)) = trend_free_peak(&mean_curve, &flat, max_lag) else {
        return (no_period(), None);
    };
    let dt = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
    let period = peak.lag as f64 * dt;
    let frequency = if period > 0.0 { 1.0 / period } else { 0.0 };

    let est = PeriodEstimate {
        period,
        frequency,
        power: peak.value,
        confidence: peak.value.abs(),
    };
    (est, Some((acf, peak.lag)))
}

/// Estimate period using autocorrelation function, also between two grid steps.
///
/// Takes the peak of [`estimate_period_acf`], a whole number of grid steps, and moves the period to where the values
/// beside this peak and the peaks at its multiples up to `max_lag` put it. This matters most for periods
/// of a few steps: 2.5 steps are otherwise reported as 2 or 3, or as 5. `power` and `confidence` are those of the peak.
///
/// # Errors
///
/// Those of [`try_estimate_period_acf`]. Valid data without a peak in the autocorrelation give `Ok` with a
/// NaN period.
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::{estimate_period_acf, estimate_period_acf_refined};
///
/// let t: Vec<f64> = (0..200).map(f64::from).collect();
/// let y: Vec<f64> = t.iter().map(|t| (2.0 * std::f64::consts::PI * t / 7.4).sin()).collect();
/// assert_eq!(estimate_period_acf(&y, 1, 200, &t, 100).period, 7.0);
/// let est = estimate_period_acf_refined(&y, 1, 200, &t, 100).unwrap();
/// assert!((est.period - 7.4).abs() < 0.01);
/// ```
pub fn estimate_period_acf_refined(
    data: &[f64],
    n: usize,
    m: usize,
    argvals: &[f64],
    max_lag: usize,
) -> Result<PeriodEstimate, FdarError> {
    let mat = check_acf_input(data, n, m, argvals, max_lag)?;
    let (mut est, peak) = compute_estimate_period_acf(&mat, argvals, max_lag);
    if let Some((acf, lag)) = peak {
        let dt = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
        est.period = period_between_lags(&acf, lag, m) * dt;
        est.frequency = 1.0 / est.period;
    }
    Ok(est)
}

/// Estimate period via Fourier regression grid search.
///
/// Tests multiple candidate periods and selects the one that minimizes
/// the reconstruction error (similar to GCV).
///
/// The grid may be uneven.
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, a decreasing grid, no
/// harmonics, an empty or not positive period range) gives a NaN period with confidence 0;
/// [`try_estimate_period_regression`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m) as flat slice
/// * `n` - Number of samples
/// * `m` - Number of evaluation points
/// * `argvals` - Evaluation points
/// * `period_min` - Minimum period to test
/// * `period_max` - Maximum period to test
/// * `n_candidates` - Number of candidate periods to test
/// * `n_harmonics` - Number of Fourier harmonics to use
pub fn estimate_period_regression(
    data: &[f64],
    n: usize,
    m: usize,
    argvals: &[f64],
    period_min: f64,
    period_max: f64,
    n_candidates: usize,
    n_harmonics: usize,
) -> PeriodEstimate {
    try_estimate_period_regression(
        data,
        n,
        m,
        argvals,
        period_min,
        period_max,
        n_candidates,
        n_harmonics,
    )
    .unwrap_or_else(|_| no_period())
}

/// Fallible counterpart of [`estimate_period_regression`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `data` does not have `n * m` values, `argvals` does not have
///   `m` values, `n == 0`, `m < 4` or `n_harmonics == 0`.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite and
///   increasing, `0 < period_min < period_max` does not hold, or `n_candidates < 2`.
pub fn try_estimate_period_regression(
    data: &[f64],
    n: usize,
    m: usize,
    argvals: &[f64],
    period_min: f64,
    period_max: f64,
    n_candidates: usize,
    n_harmonics: usize,
) -> Result<PeriodEstimate, FdarError> {
    let mat = check_flat(data, n, m)?;
    check_any_curves(&mat, argvals)?;
    check_positive(period_min, "period_min")?;
    check_positive(period_max, "period_max")?;
    if period_min >= period_max {
        return Err(FdarError::InvalidParameter {
            parameter: "period_max",
            message: format!("must be > period_min = {period_min}, got {period_max}"),
        });
    }
    if n_candidates < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "n_candidates",
            message: format!("must be >= 2, got {n_candidates}"),
        });
    }
    check_not_zero(n_harmonics, "n_harmonics")?;
    Ok(compute_estimate_period_regression(
        &mat,
        argvals,
        (period_min, period_max),
        n_candidates,
        n_harmonics,
    ))
}

fn compute_estimate_period_regression(
    data: &FdMatrix,
    argvals: &[f64],
    (period_min, period_max): (f64, f64),
    n_candidates: usize,
    n_harmonics: usize,
) -> PeriodEstimate {
    // Compute mean curve
    let m = data.ncols();
    let mean_curve = compute_mean_curve(data);

    let nbasis = 1 + 2 * n_harmonics;

    // Grid search over candidate periods
    let candidates: Vec<f64> = (0..n_candidates)
        .map(|i| period_min + (period_max - period_min) * i as f64 / (n_candidates - 1) as f64)
        .collect();

    let results: Vec<(f64, f64)> = slice_maybe_parallel!(candidates)
        .map(|&period| {
            let basis = fourier_basis_with_period(argvals, nbasis, period);

            // Simple least squares fit
            let mut rss = 0.0;
            for j in 0..m {
                let mut fitted = 0.0;
                // Simple: use mean of basis function times data as rough fit
                for k in 0..nbasis {
                    let b_val = basis[j + k * m];
                    let coef: f64 = (0..m)
                        .map(|l| mean_curve[l] * basis[l + k * m])
                        .sum::<f64>()
                        / (0..m)
                            .map(|l| basis[l + k * m].powi(2))
                            .sum::<f64>()
                            .max(1e-15);
                    fitted += coef * b_val;
                }
                let resid = mean_curve[j] - fitted;
                rss += resid * resid;
            }

            (period, rss)
        })
        .collect();

    // Find period with minimum RSS
    let (best_period, min_rss) = results
        .iter()
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .copied()
        .unwrap_or((f64::NAN, f64::INFINITY));

    // Confidence based on how much better the best is vs average
    let mean_rss: f64 = results.iter().map(|(_, r)| r).sum::<f64>() / results.len() as f64;
    let confidence = if min_rss > 1e-15 {
        (mean_rss / min_rss).min(10.0)
    } else {
        10.0
    };

    PeriodEstimate {
        period: best_period,
        frequency: if best_period > 0.0 {
            1.0 / best_period
        } else {
            0.0
        },
        power: 1.0 - min_rss / mean_rss,
        confidence,
    }
}

/// Detect multiple concurrent periodicities using iterative residual subtraction.
///
/// This function iteratively:
/// 1. Finds the dominant FFT frequency
/// 2. Refines the period if the sinusoid lies between two FFT frequencies
/// 3. Checks both FFT confidence and seasonal strength as stopping criteria
/// 4. Fits amplitude and phase by least squares and subtracts the sinusoid, or the alternating wave
///    1, -1, 1, ... if the period is two steps
/// 5. Repeats on the residual until stopping criteria are met, or only rounding errors are left
///
/// # Refinement
/// An FFT frequency is a whole number of cycles over the series (`m` steps of the grid). It is kept,
/// with the same bits, unless the neighbouring Fourier coefficients show another one: the difference
/// must exceed four standard errors and explain at least half of these coefficients. A trend is
/// therefore still reported as the period of the whole series and its fractions; remove it first.
/// A shape that is not a sinusoid gives its harmonics as further periods, the strongest first: this is half
/// the period for many shapes with two humps (see [`estimate_period_acf`]).
/// Sinusoids that are at least two cycles apart are fitted jointly (up to 10), so that a later one can
/// still change period, amplitude and phase of the earlier ones, but not their order, `confidence`
/// and `strength`. Periods are never longer than the series.
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid) gives no
/// periods, which looks like data without a period; [`try_detect_multiple_periods`] returns an
/// error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m) as flat slice
/// * `n` - Number of samples
/// * `m` - Number of evaluation points
/// * `argvals` - Evaluation points
/// * `max_periods` - Maximum number of periods to detect
/// * `min_confidence` - Minimum FFT confidence to continue (default: 0.4)
/// * `min_strength` - Minimum seasonal strength to continue (default: 0.15)
///
/// # Returns
/// Vector of detected periods with their properties
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::detect_multiple_periods;
/// use std::f64::consts::PI;
///
/// // 5.5 cycles of one sinusoid and 14.3 of a smaller one
/// let t: Vec<f64> = (0..200).map(f64::from).collect();
/// let y: Vec<f64> = t
///     .iter()
///     .map(|t| (2.0 * PI * 5.5 * t / 200.0).sin() + 0.5 * (2.0 * PI * 14.3 * t / 200.0).cos())
///     .collect();
/// let found = detect_multiple_periods(&y, 1, 200, &t, 5, 0.4, 0.15);
/// assert_eq!(found.len(), 2);
/// assert!((found[0].period - 200.0 / 5.5).abs() < 1e-6);
/// assert!((found[1].period - 200.0 / 14.3).abs() < 1e-6);
/// assert!((found[1].amplitude - 0.5).abs() < 1e-6);
/// ```
pub fn detect_multiple_periods(
    data: &[f64],
    n: usize,
    m: usize,
    argvals: &[f64],
    max_periods: usize,
    min_confidence: f64,
    min_strength: f64,
) -> Vec<DetectedPeriod> {
    try_detect_multiple_periods(
        data,
        n,
        m,
        argvals,
        max_periods,
        min_confidence,
        min_strength,
    )
    .unwrap_or_default()
}

/// Fallible counterpart of [`detect_multiple_periods`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if `data` does not have `n * m` values, `argvals` does not have
///   `m` values, `n == 0`, `m < 4` or `max_periods == 0`.
/// - [`FdarError::InvalidParameter`] if the data or a threshold are not finite, or `argvals` is
///   not finite, strictly increasing and evenly spaced.
pub fn try_detect_multiple_periods(
    data: &[f64],
    n: usize,
    m: usize,
    argvals: &[f64],
    max_periods: usize,
    min_confidence: f64,
    min_strength: f64,
) -> Result<Vec<DetectedPeriod>, FdarError> {
    let mat = check_flat(data, n, m)?;
    check_even_curves(&mat, argvals, 4)?;
    check_not_zero(max_periods, "max_periods")?;
    check_finite_value(min_confidence, "min_confidence")?;
    check_finite_value(min_strength, "min_strength")?;
    Ok(compute_detect_multiple_periods(
        &mat,
        argvals,
        max_periods,
        min_confidence,
        min_strength,
    ))
}

fn compute_detect_multiple_periods(
    data: &FdMatrix,
    argvals: &[f64],
    max_periods: usize,
    min_confidence: f64,
    min_strength: f64,
) -> Vec<DetectedPeriod> {
    let mut tones = Tones::new(compute_mean_curve(data), argvals);
    for _ in 0..max_periods {
        if !tones.next(min_confidence, min_strength) {
            break;
        }
    }
    tones.into_detected()
}
