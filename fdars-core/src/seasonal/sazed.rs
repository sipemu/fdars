use std::borrow::Cow;

use super::acf_peaks::{acf_peaks, trend_free_peak};
use super::autoperiod::without_trend;
use super::checks::{check_even_curves, check_series};
use super::period::refined_fft_period;
use crate::error::FdarError;
use crate::grid::validate_even_grid;
use crate::matrix::FdMatrix;
use crate::utility::check_not_negative;

use super::{
    autocorrelation, compute_mean_curve, find_consensus_period, periodogram,
    validate_sazed_component,
};

/// Result of SAZED ensemble period detection.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SazedResult {
    /// Primary detected period (consensus from ensemble)
    pub period: f64,
    /// Confidence score (0-1, based on component agreement)
    pub confidence: f64,
    /// Periods detected by each component (may be NaN if not detected)
    pub component_periods: SazedComponents,
    /// Number of components that agreed on the final period
    pub agreeing_components: usize,
}

/// Individual period estimates from each SAZED component.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SazedComponents {
    /// Period from spectral (FFT) detection
    pub spectral: f64,
    /// Period from ACF peak detection
    pub acf_peak: f64,
    /// Period from weighted ACF average
    pub acf_average: f64,
    /// Period from ACF zero-crossing analysis
    pub zero_crossing: f64,
    /// Period from spectral differencing
    pub spectral_diff: f64,
}

/// Failure value: no period.
fn no_consensus() -> SazedResult {
    SazedResult {
        period: f64::NAN,
        confidence: 0.0,
        component_periods: SazedComponents {
            spectral: f64::NAN,
            acf_peak: f64::NAN,
            acf_average: f64::NAN,
            zero_crossing: f64::NAN,
            spectral_diff: f64::NAN,
        },
        agreeing_components: 0,
    }
}

/// SAZED: Spectral-ACF Zero-crossing Ensemble Detection
///
/// A parameter-free ensemble method for robust period detection.
/// Combines 5 detection components:
/// 1. Spectral (FFT) - largest peak in the periodogram, moved between two FFT frequencies if the data show it
///    (see [`estimate_period_fft_refined`](crate::seasonal::estimate_period_fft_refined))
/// 2. ACF peak - the peak of [`estimate_period_acf`](crate::seasonal::estimate_period_acf)
/// 3. ACF average - weighted mean of ACF peaks
/// 4. Zero-crossing - period from ACF zero crossings
/// 5. Spectral differencing - FFT on first-differenced signal. Differences enlarge short periods, so that this one
///    alone is mostly a harmonic or noise: it is right in about a quarter of simulated series
///
/// Each component provides both a period estimate and a confidence score.
/// Only components with sufficient confidence participate in voting.
/// The final period is chosen by majority voting with tolerance.
///
/// If fewer than two components are confident and the series has a linear trend, they vote again on the series
/// without it, because a trend hides long periods. This also gives noise a second chance: for noise with a weak trend
/// a period is reported in about 24 % of the series with 20 points, 21 % with 60 and 6 % with 240. For
/// noise without a trend it is 17 %, 6 % and 6 %.
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, too few
/// points) gives a NaN period with confidence 0; [`try_sazed`] returns an error instead.
///
/// # Arguments
/// * `data` - Input signal (1D time series or mean curve from fdata)
/// * `argvals` - Time points corresponding to data
/// * `tolerance` - Relative tolerance for considering periods equal (default: 0.05 = 5%)
///
/// # Returns
/// * `SazedResult` containing the consensus period and component details
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::sazed;
/// use std::f64::consts::TAU;
///
/// // 8 periods of length 2.5, with 20 points each.
/// let t: Vec<f64> = (0..160).map(|j| j as f64 / 8.0).collect();
/// let x: Vec<f64> = t.iter().map(|t| 3.0 + (TAU * t / 2.5).sin()).collect();
/// let r = sazed(&x, &t, None);
/// assert!((r.period - 2.5).abs() < 0.05);
/// assert!(r.agreeing_components >= 3);
/// ```
pub fn sazed(data: &[f64], argvals: &[f64], tolerance: Option<f64>) -> SazedResult {
    try_sazed(data, argvals, tolerance).unwrap_or_else(|_| no_consensus())
}

/// Fallible counterpart of [`sazed`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 8 points or `argvals` has a different
///   length than the data.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and evenly spaced, or `tolerance` is not finite and `>= 0`.
///
/// Valid data without a consensus give `Ok` with a NaN period.
pub fn try_sazed(
    data: &[f64],
    argvals: &[f64],
    tolerance: Option<f64>,
) -> Result<SazedResult, FdarError> {
    check_series(data, 8, "data")?;
    validate_even_grid(argvals, data.len())?;
    check_not_negative(tolerance.unwrap_or(0.05), "tolerance")?;
    Ok(compute_sazed(data, argvals, tolerance))
}

fn compute_sazed(data: &[f64], argvals: &[f64], tolerance: Option<f64>) -> SazedResult {
    let with_trend = components_vote(data, data, argvals, tolerance);
    if with_trend.period.is_finite() {
        return with_trend;
    }
    match without_trend(data, argvals) {
        Cow::Owned(flat) => components_vote(data, &flat, argvals, tolerance),
        Cow::Borrowed(_) => with_trend,
    }
}

fn components_vote(
    with_trend: &[f64],
    data: &[f64],
    argvals: &[f64],
    tolerance: Option<f64>,
) -> SazedResult {
    let n = data.len();
    let tol = tolerance.unwrap_or(0.05); // Tighter default tolerance

    let dt = (argvals[n - 1] - argvals[0]) / (n - 1) as f64;
    let max_lag = (n / 2).max(4);
    let signal_range = argvals[n - 1] - argvals[0];

    // Minimum detectable period (at least 3 cycles)
    let min_period = signal_range / (n as f64 / 3.0);
    // Maximum detectable period (at most 2 complete cycles)
    let max_period = signal_range / 2.0;

    // Component 1: Spectral (FFT) detection with confidence
    let (spectral_period, spectral_conf) = sazed_spectral_with_confidence(data, argvals);

    // Component 2: ACF peak detection with confidence
    let (acf_peak_period, acf_peak_conf) =
        sazed_acf_peak_with_confidence(with_trend, data, dt, max_lag);

    // Component 3: ACF weighted average (uses ACF peak confidence)
    let acf_average_period = sazed_acf_average(with_trend, data, dt, max_lag);

    // Component 4: Zero-crossing analysis with confidence
    let (zero_crossing_period, zero_crossing_conf) =
        sazed_zero_crossing_with_confidence(data, dt, max_lag);

    // Component 5: Spectral on differenced signal with confidence
    let (spectral_diff_period, spectral_diff_conf) =
        sazed_spectral_diff_with_confidence(data, argvals);

    let components = SazedComponents {
        spectral: spectral_period,
        acf_peak: acf_peak_period,
        acf_average: acf_average_period,
        zero_crossing: zero_crossing_period,
        spectral_diff: spectral_diff_period,
    };

    // Confidence thresholds for each component (tuned to minimize FPR on noise)
    // For Gaussian noise: spectral peaks rarely exceed 6x median, ACF ~1/sqrt(n)
    let spectral_thresh = 8.0; // Power ratio must be > 8x median (noise rarely exceeds 6x)
    let acf_thresh = 0.3; // ACF correlation must be > 0.3 (noise ~0.1 for n=100)
    let zero_crossing_thresh = 0.9; // Zero-crossing consistency > 90%
    let spectral_diff_thresh = 6.0; // Diff spectral power ratio > 6x

    // Minimum number of confident components required to report a period
    let min_confident_components = 2;

    // Collect valid periods (only from components with sufficient confidence)
    let confident_periods: Vec<f64> = [
        validate_sazed_component(
            spectral_period,
            spectral_conf,
            min_period,
            max_period,
            spectral_thresh,
        ),
        validate_sazed_component(
            acf_peak_period,
            acf_peak_conf,
            min_period,
            max_period,
            acf_thresh,
        ),
        validate_sazed_component(
            acf_average_period,
            acf_peak_conf,
            min_period,
            max_period,
            acf_thresh,
        ),
        validate_sazed_component(
            zero_crossing_period,
            zero_crossing_conf,
            min_period,
            max_period,
            zero_crossing_thresh,
        ),
        validate_sazed_component(
            spectral_diff_period,
            spectral_diff_conf,
            min_period,
            max_period,
            spectral_diff_thresh,
        ),
    ]
    .into_iter()
    .flatten()
    .collect();

    // Require minimum number of confident components before reporting a period
    if confident_periods.len() < min_confident_components {
        return SazedResult {
            period: f64::NAN,
            confidence: 0.0,
            component_periods: components,
            agreeing_components: confident_periods.len(),
        };
    }

    // Ensemble voting: find the mode with tolerance
    let (consensus_period, agreeing_count) = find_consensus_period(&confident_periods, tol);
    let confidence = agreeing_count as f64 / 5.0;

    SazedResult {
        period: consensus_period,
        confidence,
        component_periods: components,
        agreeing_components: agreeing_count,
    }
}

/// SAZED for functional data (matrix format)
///
/// Computes mean curve first, then applies SAZED.
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, too few
/// points) gives a NaN period with confidence 0; [`try_sazed_fdata`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m)
/// * `argvals` - Evaluation points
/// * `tolerance` - Relative tolerance for period matching
pub fn sazed_fdata(data: &FdMatrix, argvals: &[f64], tolerance: Option<f64>) -> SazedResult {
    try_sazed_fdata(data, argvals, tolerance).unwrap_or_else(|_| no_consensus())
}

/// Fallible counterpart of [`sazed_fdata`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 8 points or `argvals` has a different
///   length than the data, or there are no curves.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and evenly spaced, or `tolerance` is not finite and `>= 0`.
///
/// Valid data without a consensus give `Ok` with a NaN period.
pub fn try_sazed_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    tolerance: Option<f64>,
) -> Result<SazedResult, FdarError> {
    check_even_curves(data, argvals, 8)?;
    try_sazed(&compute_mean_curve(data), argvals, tolerance)
}

/// Spectral component with confidence: returns (period, power_ratio)
fn sazed_spectral_with_confidence(data: &[f64], argvals: &[f64]) -> (f64, f64) {
    let (frequencies, power) = periodogram(data, argvals);

    if frequencies.len() < 3 {
        return (f64::NAN, 0.0);
    }

    // Find peaks in power spectrum (skip DC)
    let power_no_dc: Vec<f64> = power.iter().skip(1).copied().collect();

    if power_no_dc.is_empty() {
        return (f64::NAN, 0.0);
    }

    // Calculate noise floor as median
    let mut sorted_power = power_no_dc.clone();
    crate::helpers::sort_nan_safe(&mut sorted_power);
    let noise_floor = sorted_power[sorted_power.len() / 2].max(1e-15);

    // Find global maximum
    let mut max_idx = 0;
    let mut max_val = 0.0;
    for (i, &p) in power_no_dc.iter().enumerate() {
        if p > max_val {
            max_val = p;
            max_idx = i;
        }
    }

    let power_ratio = max_val / noise_floor;
    let freq = frequencies[max_idx + 1];

    if freq > 0.0 {
        let period = refined_fft_period(data, argvals, freq, 1.0 / freq);
        (period, power_ratio)
    } else {
        (f64::NAN, 0.0)
    }
}

/// ACF peak component with confidence: returns (period, confidence)
///
/// The confidence is the ACF at the peak, but at most 1.5 times the height of the peak above its valleys: with a
/// trend the ACF is large everywhere.
fn sazed_acf_peak_with_confidence(
    with_trend: &[f64],
    data: &[f64],
    dt: f64,
    max_lag: usize,
) -> (f64, f64) {
    match trend_free_peak(with_trend, data, max_lag) {
        Some((_, peak)) => (
            peak.lag as f64 * dt,
            peak.value.max(0.0).min(1.5 * peak.prominence),
        ),
        None => (f64::NAN, 0.0),
    }
}

/// ACF average component: weighted mean of ACF peak locations
fn sazed_acf_average(with_trend: &[f64], data: &[f64], dt: f64, max_lag: usize) -> f64 {
    let Some((acf, first)) = trend_free_peak(with_trend, data, max_lag) else {
        return f64::NAN;
    };
    let peaks = acf_peaks(&acf);
    // Peaks of the period get lower with the lag. Those from noise are smaller.
    let expected = |lag: usize| first.prominence * (1.0 - lag as f64 / data.len() as f64);
    let peaks = peaks
        .iter()
        .filter(|p| p.lag >= first.lag && p.prominence >= 0.5 * expected(p.lag));

    // Weight peaks by their ACF value
    let mut weighted_sum = 0.0;
    let mut weight_sum = 0.0;

    for (i, peak) in peaks.enumerate() {
        let lag = peak.lag;
        let weight = acf[lag].max(0.0);

        if i == 0 {
            // First peak is the fundamental period
            weighted_sum += lag as f64 * weight;
            weight_sum += weight;
        } else {
            // Later peaks: estimate fundamental by dividing by harmonic number
            let expected_fundamental = first.lag;
            let harmonic = ((lag as f64 / expected_fundamental as f64) + 0.5) as usize;
            if harmonic > 0 {
                let fundamental_est = lag as f64 / harmonic as f64;
                weighted_sum += fundamental_est * weight;
                weight_sum += weight;
            }
        }
    }

    if weight_sum > 1e-15 {
        weighted_sum / weight_sum * dt
    } else {
        f64::NAN
    }
}

/// Zero-crossing component with confidence: returns (period, consistency)
/// Consistency is how regular the zero crossings are (std/mean of half-periods)
fn sazed_zero_crossing_with_confidence(data: &[f64], dt: f64, max_lag: usize) -> (f64, f64) {
    let acf = autocorrelation(data, max_lag);

    if acf.len() < 4 {
        return (f64::NAN, 0.0);
    }

    // Find zero crossings (sign changes)
    let mut crossings = Vec::new();
    for i in 1..acf.len() {
        if acf[i - 1] * acf[i] < 0.0 {
            // Linear interpolation for more precise crossing
            let frac = acf[i - 1].abs() / (acf[i - 1].abs() + acf[i].abs());
            crossings.push((i - 1) as f64 + frac);
        }
    }

    if crossings.len() < 2 {
        return (f64::NAN, 0.0);
    }

    // Period is twice the distance between consecutive zero crossings
    // (ACF goes through two zero crossings per period)
    let mut half_periods = Vec::new();
    for i in 1..crossings.len() {
        half_periods.push(crossings[i] - crossings[i - 1]);
    }

    if half_periods.is_empty() {
        return (f64::NAN, 0.0);
    }

    // Calculate consistency: 1 - (std/mean) of half-periods
    // High consistency means regular zero crossings
    let mean: f64 = half_periods.iter().sum::<f64>() / half_periods.len() as f64;
    let variance: f64 =
        half_periods.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / half_periods.len() as f64;
    let std = variance.sqrt();
    let consistency = (1.0 - std / mean.max(1e-15)).clamp(0.0, 1.0);

    // Median half-period
    crate::helpers::sort_nan_safe(&mut half_periods);
    let median_half = half_periods[half_periods.len() / 2];

    (2.0 * median_half * dt, consistency)
}

/// Spectral differencing with confidence: returns (period, power_ratio)
fn sazed_spectral_diff_with_confidence(data: &[f64], argvals: &[f64]) -> (f64, f64) {
    if data.len() < 4 {
        return (f64::NAN, 0.0);
    }

    // First difference to remove trend
    let diff: Vec<f64> = data.windows(2).map(|w| w[1] - w[0]).collect();
    let diff_argvals: Vec<f64> = argvals.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();

    sazed_spectral_with_confidence(&diff, &diff_argvals)
}
