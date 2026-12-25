use super::checks::{check_even_curves, check_series};
use super::tones::refined_periods;
use crate::error::FdarError;
use crate::grid::validate_even_grid;
use crate::matrix::FdMatrix;
use crate::utility::{check_not_negative, check_not_zero};

use super::{
    autocorrelation, cluster_periods, compute_mean_curve, find_spectral_peaks, periodogram,
    refine_period_gradient, validate_period_acf,
};

/// Result of Autoperiod detection.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AutoperiodResult {
    /// Detected period
    pub period: f64,
    /// Combined confidence (FFT * ACF validation)
    pub confidence: f64,
    /// FFT power at the detected period
    pub fft_power: f64,
    /// ACF validation score (0-1)
    pub acf_validation: f64,
    /// All candidate periods considered
    pub candidates: Vec<AutoperiodCandidate>,
}

/// A candidate period from Autoperiod detection.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AutoperiodCandidate {
    /// Candidate period
    pub period: f64,
    /// FFT power
    pub fft_power: f64,
    /// ACF validation score
    pub acf_score: f64,
    /// Combined score (power * validation)
    pub combined_score: f64,
}

fn empty_autoperiod_result() -> AutoperiodResult {
    AutoperiodResult {
        period: f64::NAN,
        confidence: 0.0,
        fft_power: 0.0,
        acf_validation: 0.0,
        candidates: Vec::new(),
    }
}

/// The series without its least-squares line.
pub(super) fn detrend(data: &[f64], argvals: &[f64]) -> Vec<f64> {
    let n = data.len();
    let mean_x: f64 = argvals.iter().sum::<f64>() / n as f64;
    let mean_y: f64 = data.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        let dx = argvals[i] - mean_x;
        num += dx * (data[i] - mean_y);
        den += dx * dx;
    }
    let slope = if den.abs() > 1e-15 { num / den } else { 0.0 };
    data.iter()
        .zip(argvals.iter())
        .map(|(&y, &x)| y - (mean_y + slope * (x - mean_x)))
        .collect()
}

/// Autoperiod: Hybrid FFT + ACF Period Detection
///
/// Implements the Autoperiod algorithm (Vlachos et al. 2005) which:
/// 1. Computes the periodogram via FFT to find candidate periods
/// 2. Refines their periods, which can lie between two FFT frequencies
/// 3. Applies gradient ascent on the autocorrelation function (ACF), if the ACF is clearly higher
///    at a period nearby
/// 4. Validates each candidate using the ACF
/// 5. Returns the period with the highest combined confidence
///
/// Only the 5 strongest candidates are refined in step 2. An FFT period stays as it is unless the data
/// show another one (see [`detect_multiple_periods`](crate::seasonal::detect_multiple_periods)).
///
/// This method is more robust than pure FFT because ACF validation
/// filters out spurious spectral peaks that don't correspond to
/// true periodicity.
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, too few
/// points) gives a NaN period with confidence 0; [`try_autoperiod`] returns an error instead.
///
/// # Arguments
/// * `data` - Input signal (1D time series)
/// * `argvals` - Time points corresponding to data
/// * `n_candidates` - Maximum number of FFT peaks to consider (default: 5)
/// * `gradient_steps` - Number of gradient ascent refinement steps of half a grid step (default: 10)
///
/// # Returns
/// * `AutoperiodResult` containing the best period and validation details
pub fn autoperiod(
    data: &[f64],
    argvals: &[f64],
    n_candidates: Option<usize>,
    gradient_steps: Option<usize>,
) -> AutoperiodResult {
    try_autoperiod(data, argvals, n_candidates, gradient_steps)
        .unwrap_or_else(|_| empty_autoperiod_result())
}

/// Fallible counterpart of [`autoperiod`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 8 points or `argvals` has a different
///   length than the data, or `n_candidates` is 0.
/// - [`FdarError::InvalidParameter`] if the data are not finite or `argvals` is not finite,
///   strictly increasing and evenly spaced.
///
/// Valid data without a period give `Ok` with a NaN period.
pub fn try_autoperiod(
    data: &[f64],
    argvals: &[f64],
    n_candidates: Option<usize>,
    gradient_steps: Option<usize>,
) -> Result<AutoperiodResult, FdarError> {
    check_series(data, 8, "data")?;
    validate_even_grid(argvals, data.len())?;
    check_not_zero(n_candidates.unwrap_or(5), "n_candidates")?;
    Ok(compute_autoperiod(
        data,
        argvals,
        n_candidates,
        gradient_steps,
    ))
}

fn compute_autoperiod(
    data: &[f64],
    argvals: &[f64],
    n_candidates: Option<usize>,
    gradient_steps: Option<usize>,
) -> AutoperiodResult {
    let n = data.len();
    let max_candidates = n_candidates.unwrap_or(5);
    let steps = gradient_steps.unwrap_or(10);

    let dt = (argvals[n - 1] - argvals[0]) / (n - 1) as f64;
    let max_lag = (n / 2).max(4);

    // Step 1: Compute periodogram and find candidate periods
    let (frequencies, power) = periodogram(data, argvals);

    if frequencies.len() < 3 {
        return empty_autoperiod_result();
    }

    // Find top spectral peaks
    let power_no_dc: Vec<f64> = power.iter().skip(1).copied().collect();
    let peak_indices = find_spectral_peaks(&power_no_dc);

    if peak_indices.is_empty() {
        return empty_autoperiod_result();
    }

    // Step 2: Compute ACF for validation
    let acf = autocorrelation(data, max_lag);

    // Step 3: Periods of the candidates, also between two FFT frequencies. A trend would hide them.
    let bins: Vec<(usize, f64)> = peak_indices
        .iter()
        .take(max_candidates)
        .map(|&i| (i + 1, 1.0 / frequencies[i + 1]))
        .collect();
    let starts = refined_periods(detrend(data, argvals), argvals, &bins);

    // Step 4: Validate each candidate and refine with gradient ascent
    let total_power: f64 = power_no_dc.iter().sum();
    let candidates: Vec<AutoperiodCandidate> = peak_indices
        .iter()
        .zip(starts)
        .map(|(&peak_idx, start)| {
            let fft_power = power_no_dc[peak_idx];
            let period = refine_period_gradient(&acf, start, dt, steps, n);
            let acf_score = validate_period_acf(&acf, period, dt);
            AutoperiodCandidate {
                period,
                fft_power,
                acf_score,
                combined_score: fft_power / total_power.max(1e-15) * acf_score,
            }
        })
        .collect();

    // Select best candidate based on combined score
    let best = candidates
        .iter()
        .max_by(|a, b| {
            a.combined_score
                .partial_cmp(&b.combined_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("checked: there is a spectral peak and n_candidates > 0");

    AutoperiodResult {
        period: best.period,
        confidence: best.combined_score,
        fft_power: best.fft_power,
        acf_validation: best.acf_score,
        candidates,
    }
}

/// Autoperiod for functional data (matrix format)
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, too few
/// points) gives a NaN period with confidence 0; [`try_autoperiod_fdata`] returns an error instead.
pub fn autoperiod_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    n_candidates: Option<usize>,
    gradient_steps: Option<usize>,
) -> AutoperiodResult {
    try_autoperiod_fdata(data, argvals, n_candidates, gradient_steps)
        .unwrap_or_else(|_| empty_autoperiod_result())
}

/// Fallible counterpart of [`autoperiod_fdata`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 8 points or `argvals` has a different
///   length than the data, there are no curves, or `n_candidates` is 0.
/// - [`FdarError::InvalidParameter`] if the data are not finite or `argvals` is not finite,
///   strictly increasing and evenly spaced.
///
/// Valid data without a period give `Ok` with a NaN period.
pub fn try_autoperiod_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    n_candidates: Option<usize>,
    gradient_steps: Option<usize>,
) -> Result<AutoperiodResult, FdarError> {
    check_even_curves(data, argvals, 8)?;
    try_autoperiod(
        &compute_mean_curve(data),
        argvals,
        n_candidates,
        gradient_steps,
    )
}

/// Result of CFDAutoperiod detection.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CfdAutoperiodResult {
    /// Detected period (primary)
    pub period: f64,
    /// Confidence score
    pub confidence: f64,
    /// ACF validation score for the primary period
    pub acf_validation: f64,
    /// All detected periods (cluster centers)
    pub periods: Vec<f64>,
    /// Confidence for each detected period
    pub confidences: Vec<f64>,
}

/// Convert spectral peak indices to candidate (period, normalized_power) pairs.
fn generate_cfd_candidates(
    frequencies: &[f64],
    power_no_dc: &[f64],
    peak_indices: &[usize],
) -> Vec<(f64, f64)> {
    let total_power: f64 = power_no_dc.iter().sum();
    peak_indices
        .iter()
        .filter_map(|&peak_idx| {
            let freq = frequencies[peak_idx + 1];
            if freq > 1e-15 {
                let period = 1.0 / freq;
                let normalized_power = power_no_dc[peak_idx] / total_power.max(1e-15);
                Some((period, normalized_power))
            } else {
                None
            }
        })
        .collect()
}

/// Validate clustered period candidates using ACF, returning (period, acf_score, power) triples.
pub(super) fn validate_cfd_candidates(
    clusters: &[(f64, f64)],
    acf: &[f64],
    dt: f64,
) -> Vec<(f64, f64, f64)> {
    clusters
        .iter()
        .filter_map(|&(center, power_sum)| {
            let acf_score = validate_period_acf(acf, center, dt);
            if acf_score > 0.1 {
                Some((center, acf_score, power_sum))
            } else {
                None
            }
        })
        .collect()
}

/// Validate cluster candidates with ACF, falling back to best cluster if none pass.
pub(super) fn validate_or_fallback_cfd(
    validated: Vec<(f64, f64, f64)>,
    candidates: &[(f64, f64)],
    tol: f64,
    min_size: usize,
) -> Vec<(f64, f64, f64)> {
    if !validated.is_empty() {
        return validated;
    }
    // Fallback: pick highest-power cluster without ACF validation
    cluster_periods(candidates, tol, min_size)
        .into_iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(center, power_sum)| vec![(center, 0.0, power_sum)])
        .unwrap_or_default()
}

/// Rank validated results by combined score (acf * power).
/// Returns (periods, confidences, top_acf_validation).
pub(super) fn rank_cfd_results(validated: &[(f64, f64, f64)]) -> (Vec<f64>, Vec<f64>, f64) {
    let mut sorted: Vec<_> = validated.to_vec();
    sorted.sort_by(|a, b| {
        (b.1 * b.2)
            .partial_cmp(&(a.1 * a.2))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let top_acf = sorted[0].1;
    let periods = sorted.iter().map(|v| v.0).collect();
    let confidences = sorted.iter().map(|v| v.1 * v.2).collect();
    (periods, confidences, top_acf)
}

pub(super) fn empty_cfd_result() -> CfdAutoperiodResult {
    CfdAutoperiodResult {
        period: f64::NAN,
        confidence: 0.0,
        acf_validation: 0.0,
        periods: Vec::new(),
        confidences: Vec::new(),
    }
}

/// Extract spectral candidates from detrended data: periodogram, peak-find, generate.
fn extract_cfd_spectral_candidates(data: &[f64], argvals: &[f64]) -> Option<Vec<(f64, f64)>> {
    // Linear detrending instead of first-order differencing.
    // Differencing is a high-pass filter that attenuates long-period signals
    // by (2π/period)², making them undetectable. Linear detrending removes
    // the DC/trend component without any frequency-dependent distortion.
    let detrended = detrend(data, argvals);
    let (frequencies, power) = periodogram(&detrended, argvals);
    if frequencies.len() < 3 {
        return None;
    }
    let power_no_dc: Vec<f64> = power.iter().skip(1).copied().collect();
    let peak_indices = find_spectral_peaks(&power_no_dc);
    if peak_indices.is_empty() {
        return None;
    }
    let mut candidates = generate_cfd_candidates(&frequencies, &power_no_dc, &peak_indices);
    let bins: Vec<(usize, f64)> = peak_indices
        .iter()
        .zip(&candidates)
        .map(|(&i, c)| (i + 1, c.0))
        .collect();
    for (c, period) in candidates
        .iter_mut()
        .zip(refined_periods(detrended, argvals, &bins))
    {
        c.0 = period;
    }
    if candidates.is_empty() {
        None
    } else {
        Some(candidates)
    }
}

/// CFDAutoperiod: Clustered Filtered Detrended Autoperiod
///
/// Implements the CFDAutoperiod algorithm (Puech et al. 2020) which:
/// 1. Removes a linear trend
/// 2. Computes FFT on the detrended signal
/// 3. Identifies candidate periods from periodogram peaks, and refines those of the 5 largest, which
///    can lie between two FFT frequencies
/// 4. Clusters nearby candidates using density-based clustering
/// 5. Validates cluster centers using ACF on the original signal
///
/// This method is particularly effective for signals with strong trends
/// and handles multiple periodicities by detecting clusters of candidate periods.
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, too few
/// points) gives a NaN period with confidence 0; [`try_cfd_autoperiod`] returns an error instead.
///
/// # Arguments
/// * `data` - Input signal (1D time series)
/// * `argvals` - Time points corresponding to data
/// * `cluster_tolerance` - Relative tolerance for clustering periods (default: 0.1 = 10%)
/// * `min_cluster_size` - Minimum number of candidates to form a cluster (default: 1)
///
/// # Returns
/// * `CfdAutoperiodResult` containing detected periods and validation scores
pub fn cfd_autoperiod(
    data: &[f64],
    argvals: &[f64],
    cluster_tolerance: Option<f64>,
    min_cluster_size: Option<usize>,
) -> CfdAutoperiodResult {
    try_cfd_autoperiod(data, argvals, cluster_tolerance, min_cluster_size)
        .unwrap_or_else(|_| empty_cfd_result())
}

/// Fallible counterpart of [`cfd_autoperiod`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 8 points or `argvals` has a different
///   length than the data.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and evenly spaced, or
///   `cluster_tolerance` is not finite and `>= 0`.
///
/// Valid data without a period give `Ok` with a NaN period.
pub fn try_cfd_autoperiod(
    data: &[f64],
    argvals: &[f64],
    cluster_tolerance: Option<f64>,
    min_cluster_size: Option<usize>,
) -> Result<CfdAutoperiodResult, FdarError> {
    check_series(data, 8, "data")?;
    validate_even_grid(argvals, data.len())?;
    check_not_negative(cluster_tolerance.unwrap_or(0.1), "cluster_tolerance")?;
    Ok(compute_cfd_autoperiod(
        data,
        argvals,
        cluster_tolerance,
        min_cluster_size,
    ))
}

fn compute_cfd_autoperiod(
    data: &[f64],
    argvals: &[f64],
    cluster_tolerance: Option<f64>,
    min_cluster_size: Option<usize>,
) -> CfdAutoperiodResult {
    let n = data.len();
    let tol = cluster_tolerance.unwrap_or(0.1);
    let min_size = min_cluster_size.unwrap_or(1);

    let dt = (argvals[n - 1] - argvals[0]) / (n - 1) as f64;
    let max_lag = (n / 2).max(4);

    let Some(candidates) = extract_cfd_spectral_candidates(data, argvals) else {
        return empty_cfd_result();
    };

    let clusters = cluster_periods(&candidates, tol, min_size);
    if clusters.is_empty() {
        return empty_cfd_result();
    }

    let acf = autocorrelation(data, max_lag);
    let validated = validate_cfd_candidates(&clusters, &acf, dt);
    let validated = validate_or_fallback_cfd(validated, &candidates, tol, min_size);
    let (periods, confidences, top_acf) = rank_cfd_results(&validated);

    CfdAutoperiodResult {
        period: periods[0],
        confidence: confidences[0],
        acf_validation: top_acf,
        periods,
        confidences,
    }
}

/// CFDAutoperiod for functional data (matrix format)
///
/// The grid must be evenly spaced: the method only uses the mean step of `argvals` and would
/// return a wrong period on an uneven grid. Calendar months and rounded times are even enough
/// (every point within a fifth of a step of its even position). For an uneven grid use
/// [`lomb_scargle`](crate::seasonal::lomb_scargle).
///
/// Input that cannot be used (wrong lengths, NaN or infinite values, an uneven grid, too few
/// points) gives a NaN period with confidence 0; [`try_cfd_autoperiod_fdata`] returns an error instead.
pub fn cfd_autoperiod_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    cluster_tolerance: Option<f64>,
    min_cluster_size: Option<usize>,
) -> CfdAutoperiodResult {
    try_cfd_autoperiod_fdata(data, argvals, cluster_tolerance, min_cluster_size)
        .unwrap_or_else(|_| empty_cfd_result())
}

/// Fallible counterpart of [`cfd_autoperiod_fdata`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 8 points or `argvals` has a different
///   length than the data, there are no curves.
/// - [`FdarError::InvalidParameter`] if the data are not finite, `argvals` is not finite,
///   strictly increasing and evenly spaced, or
///   `cluster_tolerance` is not finite and `>= 0`.
///
/// Valid data without a period give `Ok` with a NaN period.
pub fn try_cfd_autoperiod_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    cluster_tolerance: Option<f64>,
    min_cluster_size: Option<usize>,
) -> Result<CfdAutoperiodResult, FdarError> {
    check_even_curves(data, argvals, 8)?;
    try_cfd_autoperiod(
        &compute_mean_curve(data),
        argvals,
        cluster_tolerance,
        min_cluster_size,
    )
}
