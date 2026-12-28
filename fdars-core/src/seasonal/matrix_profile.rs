use super::acf_peaks::{acf_peaks, AcfPeak, MIN_RELATIVE_PROMINENCE};
use super::checks::check_series;
use super::significance::has_period;
use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::utility::{check_curves, check_finite_value, check_not_negative};

use super::compute_mean_curve;

/// Result of Matrix Profile computation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MatrixProfileResult {
    /// The matrix profile (minimum z-normalized distance for each position)
    pub profile: Vec<f64>,
    /// Index of the nearest neighbor for each position
    pub profile_index: Vec<usize>,
    /// Subsequence length used
    pub subsequence_length: usize,
    /// Detected periods from arc analysis, the primary one first
    pub detected_periods: Vec<f64>,
    /// Arc counts at each index distance (for period detection)
    pub arc_counts: Vec<usize>,
    /// Most prominent detected period
    pub primary_period: f64,
    /// Confidence score for primary period: share of the arcs that show it
    pub confidence: f64,
}

/// Subsequence length: about 1/4 of the series length by default.
fn window(n: usize, subsequence_length: Option<usize>) -> usize {
    subsequence_length.unwrap_or_else(|| (n / 4).max(4).min(n / 2))
}

/// Failure value: no profile and a NaN period.
fn no_profile(subsequence_length: usize) -> MatrixProfileResult {
    MatrixProfileResult {
        profile: vec![],
        profile_index: vec![],
        subsequence_length,
        detected_periods: vec![],
        arc_counts: vec![],
        primary_period: f64::NAN,
        confidence: 0.0,
    }
}

/// Compute Matrix Profile using STOMP algorithm (Scalable Time series Ordered-search Matrix Profile).
///
/// The Matrix Profile is a data structure that stores the z-normalized Euclidean distance
/// between each subsequence of a time series and its nearest neighbor. It enables efficient
/// motif discovery and anomaly detection.
///
/// The method compares windows of consecutive values, so the values must be evenly spaced in time;
/// periods are counted in points.
///
/// A series that cannot be used (NaN or infinite values, a subsequence length below 3 or above half
/// the length, a negative or NaN `exclusion_zone`) gives an empty profile and a NaN period;
/// [`try_matrix_profile`] returns an error instead.
///
/// # Algorithm (STOMP - Zhu et al. 2016)
/// 1. Pre-compute sliding mean and standard deviation using cumulative sums
/// 2. Use FFT to compute first row of distance matrix
/// 3. Update subsequent rows incrementally using the dot product update rule
/// 4. Track minimum distance and index at each position
///
/// # Period
/// The most frequent distance between a window and its nearest neighbour. This can be a multiple of the period,
/// always so for periods inside the exclusion zone (1/8 of the length with the defaults). If the windows are nearly
/// as similar at a fraction of this distance, the fraction is the primary period. It need not be a whole number
/// of points. The distances that are multiples of it are then not in `detected_periods`, and count
/// for `confidence`.
///
/// White noise also has a most frequent distance, with a confidence of up to 0.6: see
/// [the test for a period](crate::seasonal#is-there-a-period).
///
/// # Arguments
/// * `values` - Time series values
/// * `subsequence_length` - Length of subsequences to compare (window size)
/// * `exclusion_zone` - Fraction of subsequence length to exclude around each position
///   to prevent trivial self-matches. Default: 0.5
///
/// # Returns
/// `MatrixProfileResult` with profile, indices, and detected periods.
///
/// # Example
/// ```rust
/// use fdars_core::seasonal::matrix_profile;
/// use std::f64::consts::PI;
///
/// // Periodic signal
/// let period = 20.0;
/// let values: Vec<f64> = (0..100)
///     .map(|i| (2.0 * PI * i as f64 / period).sin())
///     .collect();
///
/// let result = matrix_profile(&values, Some(15), None);
/// assert!((result.primary_period - period).abs() < 5.0);
/// ```
pub fn matrix_profile(
    values: &[f64],
    subsequence_length: Option<usize>,
    exclusion_zone: Option<f64>,
) -> MatrixProfileResult {
    try_matrix_profile(values, subsequence_length, exclusion_zone)
        .unwrap_or_else(|_| no_profile(window(values.len(), subsequence_length)))
}

/// Fallible counterpart of [`matrix_profile`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 6 values.
/// - [`FdarError::InvalidParameter`] if a value is not finite, `subsequence_length` is below 3 or above
///   half the series length, or `exclusion_zone` is not finite and `>= 0`.
///
/// A valid series without a period gives `Ok` with a period of 0.
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::{matrix_profile, try_matrix_profile};
///
/// let mut y: Vec<f64> = (0..100).map(|i| (i as f64 * 0.314).sin()).collect();
/// assert!(try_matrix_profile(&y, Some(15), None).unwrap().primary_period > 0.0);
///
/// y[40] = f64::NAN;
/// assert!(try_matrix_profile(&y, Some(15), None).is_err());
/// assert!(matrix_profile(&y, Some(15), None).primary_period.is_nan());
/// ```
pub fn try_matrix_profile(
    values: &[f64],
    subsequence_length: Option<usize>,
    exclusion_zone: Option<f64>,
) -> Result<MatrixProfileResult, FdarError> {
    check_series(values, 6, "values")?;
    let m = window(values.len(), subsequence_length);
    if m < 3 || m > values.len() / 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "subsequence_length",
            message: format!("must be in 3..={}, got {m}", values.len() / 2),
        });
    }
    check_not_negative(exclusion_zone.unwrap_or(0.5), "exclusion_zone")?;
    Ok(compute_matrix_profile(
        values,
        subsequence_length,
        exclusion_zone,
    ))
}

fn compute_matrix_profile(
    values: &[f64],
    subsequence_length: Option<usize>,
    exclusion_zone: Option<f64>,
) -> MatrixProfileResult {
    let n = values.len();

    let m = window(n, subsequence_length);

    let exclusion_zone = exclusion_zone.unwrap_or(0.5);
    let exclusion_radius = (m as f64 * exclusion_zone).ceil() as usize;

    // Number of subsequences
    let profile_len = n - m + 1;

    // Compute sliding statistics
    let (means, stds) = compute_sliding_stats(values, m);

    // Compute the matrix profile using STOMP
    let (profile, profile_index) = stomp_core(values, m, &means, &stds, exclusion_radius);

    // Perform arc analysis to detect periods
    let (arc_counts, mut detected_periods, mut primary_period, mut confidence) =
        analyze_arcs(&profile_index, profile_len, m);
    let similarity = |lag: usize| window_correlation(values, m, &means, &stds, lag);
    if let Some(period) = shorter_period(similarity, primary_period as usize, exclusion_radius) {
        detected_periods.retain(|&d| !is_multiple(d, period));
        detected_periods.insert(0, period);
        primary_period = period;
        confidence = share_of_multiples(&arc_counts, period).max(confidence);
    }

    MatrixProfileResult {
        profile,
        profile_index,
        subsequence_length: m,
        detected_periods,
        arc_counts,
        primary_period,
        confidence,
    }
}

/// Compute sliding mean and standard deviation using cumulative sums.
///
/// This is O(n) and avoids numerical issues with naive implementations.
fn compute_sliding_stats(values: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let n = values.len();
    let profile_len = n - m + 1;

    // Compute cumulative sums
    let mut cumsum = vec![0.0; n + 1];
    let mut cumsum_sq = vec![0.0; n + 1];

    for i in 0..n {
        cumsum[i + 1] = cumsum[i] + values[i];
        cumsum_sq[i + 1] = cumsum_sq[i] + values[i] * values[i];
    }

    // Compute means and stds
    let mut means = Vec::with_capacity(profile_len);
    let mut stds = Vec::with_capacity(profile_len);

    let m_f64 = m as f64;

    for i in 0..profile_len {
        let sum = cumsum[i + m] - cumsum[i];
        let sum_sq = cumsum_sq[i + m] - cumsum_sq[i];

        let mean = sum / m_f64;
        let variance = (sum_sq / m_f64) - mean * mean;
        let std = variance.max(0.0).sqrt();

        means.push(mean);
        stds.push(std.max(1e-10)); // Prevent division by zero
    }

    (means, stds)
}

/// Core STOMP algorithm implementation.
///
/// Uses FFT for the first row and incremental updates for subsequent rows.
fn stomp_core(
    values: &[f64],
    m: usize,
    means: &[f64],
    stds: &[f64],
    exclusion_radius: usize,
) -> (Vec<f64>, Vec<usize>) {
    let n = values.len();
    let profile_len = n - m + 1;

    // Initialize profile with infinity and index with 0
    let mut profile = vec![f64::INFINITY; profile_len];
    let mut profile_index = vec![0usize; profile_len];

    // Compute first row using direct computation (could use FFT for large n)
    // QT[0,j] = sum(T[0:m] * T[j:j+m]) for each j
    let mut qt = vec![0.0; profile_len];

    // First query subsequence
    for j in 0..profile_len {
        let mut dot = 0.0;
        for k in 0..m {
            dot += values[k] * values[j + k];
        }
        qt[j] = dot;
    }

    // Process first row
    update_profile_row(
        0,
        &qt,
        means,
        stds,
        m,
        exclusion_radius,
        &mut profile,
        &mut profile_index,
    );

    // Process subsequent rows using incremental updates
    for i in 1..profile_len {
        // Update QT using the sliding dot product update
        // QT[i,j] = QT[i-1,j-1] - T[i-1]*T[j-1] + T[i+m-1]*T[j+m-1]
        let mut qt_new = vec![0.0; profile_len];

        // First element needs direct computation
        let mut dot = 0.0;
        for k in 0..m {
            dot += values[i + k] * values[k];
        }
        qt_new[0] = dot;

        // Update rest using incremental formula
        for j in 1..profile_len {
            qt_new[j] =
                qt[j - 1] - values[i - 1] * values[j - 1] + values[i + m - 1] * values[j + m - 1];
        }

        qt = qt_new;

        // Update profile with this row
        update_profile_row(
            i,
            &qt,
            means,
            stds,
            m,
            exclusion_radius,
            &mut profile,
            &mut profile_index,
        );
    }

    (profile, profile_index)
}

/// Update profile with distances from row i.
fn update_profile_row(
    i: usize,
    qt: &[f64],
    means: &[f64],
    stds: &[f64],
    m: usize,
    exclusion_radius: usize,
    profile: &mut [f64],
    profile_index: &mut [usize],
) {
    let profile_len = profile.len();
    let m_f64 = m as f64;

    for j in 0..profile_len {
        // Skip exclusion zone
        if i.abs_diff(j) <= exclusion_radius {
            continue;
        }

        // Compute z-normalized distance
        // d = sqrt(2*m * (1 - (QT - m*mu_i*mu_j) / (m * sigma_i * sigma_j)))
        let numerator = qt[j] - m_f64 * means[i] * means[j];
        let denominator = m_f64 * stds[i] * stds[j];

        let pearson = if denominator > 0.0 {
            (numerator / denominator).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let dist_sq = 2.0 * m_f64 * (1.0 - pearson);
        let dist = dist_sq.max(0.0).sqrt();

        // Update profile for position i
        if dist < profile[i] {
            profile[i] = dist;
            profile_index[i] = j;
        }

        // Update profile for position j (symmetric)
        if dist < profile[j] {
            profile[j] = dist;
            profile_index[j] = i;
        }
    }
}

/// Analyze profile index to detect periods using arc counting.
///
/// Arcs connect each position to its nearest neighbor. The distance between
/// connected positions reveals repeating patterns (periods).
fn analyze_arcs(
    profile_index: &[usize],
    profile_len: usize,
    m: usize,
) -> (Vec<usize>, Vec<f64>, f64, f64) {
    // Count arcs at each index distance
    let max_distance = profile_len;
    let mut arc_counts = vec![0usize; max_distance];

    for (i, &j) in profile_index.iter().enumerate() {
        let distance = i.abs_diff(j);
        if distance < max_distance {
            arc_counts[distance] += 1;
        }
    }

    // Find peaks in arc counts (candidate periods)
    let min_period = m / 2; // Minimum meaningful period
    let mut peaks: Vec<(usize, usize)> = Vec::new();

    // Simple peak detection with minimum spacing
    for i in min_period..arc_counts.len().saturating_sub(1) {
        if arc_counts[i] > arc_counts[i.saturating_sub(1)]
            && arc_counts[i] > arc_counts[(i + 1).min(arc_counts.len() - 1)]
            && arc_counts[i] >= 3
        // Minimum count threshold
        {
            peaks.push((i, arc_counts[i]));
        }
    }

    // Sort by count descending
    peaks.sort_by_key(|b| std::cmp::Reverse(b.1));

    // Extract top periods
    let detected_periods: Vec<f64> = peaks.iter().take(5).map(|(p, _)| *p as f64).collect();

    // Primary period and confidence
    let (primary_period, confidence) = if let Some(&(period, count)) = peaks.first() {
        // Confidence based on relative peak prominence
        let total_arcs: usize = arc_counts[min_period..].iter().sum();
        let conf = if total_arcs > 0 {
            count as f64 / total_arcs as f64
        } else {
            0.0
        };
        (period as f64, conf.min(1.0))
    } else {
        (0.0, 0.0)
    };

    (arc_counts, detected_periods, primary_period, confidence)
}

/// Mean correlation of the windows that are `lag` points apart.
fn window_correlation(values: &[f64], m: usize, means: &[f64], stds: &[f64], lag: usize) -> f64 {
    let pairs = means.len() - lag;
    let product = |i: usize| values[i] * values[i + lag];
    let mut dot: f64 = (0..m).map(product).sum();
    let mut sum = 0.0;
    for i in 0..pairs {
        if i > 0 {
            dot += product(i + m - 1) - product(i - 1);
        }
        let j = i + lag;
        let covariance = dot / m as f64 - means[i] * means[j];
        sum += (covariance / (stds[i] * stds[j])).clamp(-1.0, 1.0);
    }
    sum / pairs as f64
}

/// The period of which the distance of the nearest neighbours is a multiple, if there is one.
///
/// Nearest neighbours cannot be closer than the exclusion zone, and with noise a later cycle is often nearer
/// than the next one. The period is the first lag at which the windows are nearly as similar, on average,
/// as at `distance`. The limit is lower for lags in the exclusion zone, which the neighbours could not have.
fn shorter_period(
    similarity: impl Fn(usize) -> f64,
    distance: usize,
    exclusion_radius: usize,
) -> Option<f64> {
    const MIN_SIMILARITY: f64 = 0.3;
    const MIN_RELATIVE_OUTSIDE: f64 = 0.85;

    if distance < 4 {
        return None;
    }
    let similarity: Vec<f64> = (0..=distance).map(similarity).collect();
    if similarity[distance] < MIN_SIMILARITY {
        return None;
    }
    let lowest = similarity.iter().copied().fold(f64::INFINITY, f64::min);
    let height = similarity[distance] - lowest;
    let stands_out = |p: &AcfPeak| {
        let share = if p.lag <= exclusion_radius {
            MIN_RELATIVE_PROMINENCE
        } else {
            MIN_RELATIVE_OUTSIDE
        };
        p.prominence >= share * height
    };
    let lag = acf_peaks(&similarity).into_iter().find(stands_out)?.lag as f64;
    let cycles = (distance as f64 / lag).round();
    let period = distance as f64 / cycles;
    (cycles >= 2.0 && (period - lag).abs() <= 1.0).then_some(period)
}

/// Whether a distance is a multiple of `period`, up to rounding.
fn is_multiple(distance: f64, period: f64) -> bool {
    let cycles = (distance / period).round();
    cycles >= 1.0 && (distance - cycles * period).abs() <= 0.5
}

/// Share of the arcs whose length is a multiple of `period`, beyond the share by chance.
fn share_of_multiples(arc_counts: &[usize], period: f64) -> f64 {
    let total: usize = arc_counts.iter().sum();
    let hits: usize = arc_counts
        .iter()
        .enumerate()
        .filter(|(d, _)| is_multiple(*d as f64, period))
        .map(|(_, c)| c)
        .sum();
    let chance = 1.0 / period;
    ((hits as f64 / total.max(1) as f64 - chance) / (1.0 - chance)).max(0.0)
}

/// Compute Matrix Profile for functional data (multiple curves).
///
/// Computes the matrix profile for each curve and returns aggregated results.
///
/// The method compares windows of consecutive values, so the values must be evenly spaced in time;
/// periods are counted in points.
///
/// A series that cannot be used (NaN or infinite values, a subsequence length below 3 or above half
/// the length, a negative or NaN `exclusion_zone`) gives an empty profile and a NaN period;
/// [`try_matrix_profile_fdata`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m) of functional data
/// * `subsequence_length` - Length of subsequences. If None, automatically determined.
/// * `exclusion_zone` - Exclusion zone fraction. Default: 0.5
///
/// # Returns
/// `MatrixProfileResult` computed from the mean curve.
pub fn matrix_profile_fdata(
    data: &FdMatrix,
    subsequence_length: Option<usize>,
    exclusion_zone: Option<f64>,
) -> MatrixProfileResult {
    try_matrix_profile_fdata(data, subsequence_length, exclusion_zone)
        .unwrap_or_else(|_| no_profile(window(data.ncols(), subsequence_length)))
}

/// Fallible counterpart of [`matrix_profile_fdata`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are no curves or fewer than 6 points.
/// - [`FdarError::InvalidParameter`] if a value is not finite, `subsequence_length` is below 3 or above
///   half the series length, or `exclusion_zone` is not finite and `>= 0`.
///
/// A valid series without a period gives `Ok` with a period of 0.
pub fn try_matrix_profile_fdata(
    data: &FdMatrix,
    subsequence_length: Option<usize>,
    exclusion_zone: Option<f64>,
) -> Result<MatrixProfileResult, FdarError> {
    check_curves(data, 6, "data")?;
    try_matrix_profile(
        &compute_mean_curve(data),
        subsequence_length,
        exclusion_zone,
    )
}

/// Detect seasonality using Matrix Profile analysis.
///
/// Returns whether the series is seasonal, and the period of [`matrix_profile`].
///
/// A series that cannot be used gives `(false, NaN, 0.0)`: `false` then does not mean that the series
/// has no season. [`try_matrix_profile_seasonality`] returns an error instead.
///
/// # Arguments
/// * `values` - Time series values
/// * `subsequence_length` - Length of subsequences to compare
/// * `confidence_threshold` - Minimum confidence for positive detection. If None, a significance test decides
///
/// # Is it seasonal?
/// With `None`, the series is seasonal if [`matrix_profile`] reports a period and
/// [the significance test for flags](crate::seasonal#flags-of-ssa_seasonality-and-matrix_profile_seasonality) finds one, whatever the
/// confidence is. This is so for 5 % of white noise series or fewer. The test does not check the reported period: with much noise
/// that can be another one.
///
/// With a threshold, only the confidence decides. For white noise it depends on the lengths of the series and of the subsequences:
/// with the default length it is mostly 0.3 to 0.6, with 5 points in 400 about 0.02.
///
/// # Returns
/// Tuple of (is_seasonal, detected_period, confidence)
pub fn matrix_profile_seasonality(
    values: &[f64],
    subsequence_length: Option<usize>,
    confidence_threshold: Option<f64>,
) -> (bool, f64, f64) {
    try_matrix_profile_seasonality(values, subsequence_length, confidence_threshold).unwrap_or((
        false,
        f64::NAN,
        0.0,
    ))
}

/// Fallible counterpart of [`matrix_profile_seasonality`]: same result on valid input.
///
/// Without a `confidence_threshold`, a significance test decides whether the series is seasonal, see
/// [`matrix_profile_seasonality`].
///
/// # Errors
///
/// Those of [`try_matrix_profile`], and [`FdarError::InvalidParameter`] if `confidence_threshold` is
/// not finite.
pub fn try_matrix_profile_seasonality(
    values: &[f64],
    subsequence_length: Option<usize>,
    confidence_threshold: Option<f64>,
) -> Result<(bool, f64, f64), FdarError> {
    if let Some(threshold) = confidence_threshold {
        check_finite_value(threshold, "confidence_threshold")?;
    }
    let result = try_matrix_profile(values, subsequence_length, None)?;
    let is_seasonal = result.primary_period > 0.0
        && confidence_threshold.map_or_else(|| has_period(values), |t| result.confidence >= t);
    Ok((is_seasonal, result.primary_period, result.confidence))
}
