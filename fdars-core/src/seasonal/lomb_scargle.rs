use std::f64::consts::PI;

use super::checks::check_series;
use super::lomb_grid::{lomb_scargle_on_grid, FrequencyGrid};
use crate::distributions::ln_gamma;
use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::utility::{check_curves, check_length, check_not_zero, check_positive};

use super::compute_mean_curve;

/// Result of Lomb-Scargle periodogram analysis.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LombScargleResult {
    /// Test frequencies
    pub frequencies: Vec<f64>,
    /// Corresponding periods (1/frequency)
    pub periods: Vec<f64>,
    /// Normalized Lomb-Scargle power at each frequency
    pub power: Vec<f64>,
    /// Peak period (highest power)
    pub peak_period: f64,
    /// Peak frequency
    pub peak_frequency: f64,
    /// Peak power
    pub peak_power: f64,
    /// False alarm probability at peak (significance level)
    pub false_alarm_probability: f64,
    /// False alarm probability at peak after Baluev (2008), for the range of the test frequencies.
    ///
    /// Also right for few values, for a narrow range of frequencies and for a wide one: see
    /// [`lomb_scargle`].
    pub false_alarm_probability_baluev: f64,
    /// Significance level (1 - FAP)
    pub significance: f64,
}

/// An automatic grid with more frequencies than this is evaluated with FFTs.
///
/// Up to here the direct sums are used, so that these results keep their bits.
const MAX_DIRECT_FREQUENCIES: usize = 10_000;

/// Largest automatic frequency grid, about 1 GB of memory.
const MAX_GRID_FREQUENCIES: usize = 1 << 24;

/// Failure value: no peak.
fn no_peak() -> LombScargleResult {
    LombScargleResult {
        frequencies: vec![],
        periods: vec![],
        power: vec![],
        peak_period: f64::NAN,
        peak_frequency: f64::NAN,
        peak_power: f64::NAN,
        false_alarm_probability: f64::NAN,
        false_alarm_probability_baluev: f64::NAN,
        significance: f64::NAN,
    }
}

/// Compute Lomb-Scargle periodogram for irregularly sampled data.
///
/// The Lomb-Scargle periodogram is designed for unevenly-spaced time series
/// and reduces to the standard periodogram for evenly-spaced data.
///
/// Input that cannot be used (wrong lengths, fewer than 3 values, NaN or infinite values, times that
/// are all equal, invalid frequencies or factors) gives empty vectors and a NaN peak;
/// [`try_lomb_scargle`] returns an error instead.
///
/// # Algorithm
/// Following Scargle (1982) and Horne & Baliunas (1986):
/// 1. For each test frequency omega, compute the phase shift tau
/// 2. Compute the normalized power P(omega)
/// 3. Estimate false alarm probabilities, using the exponential distribution and Baluev (2008)
///
/// `false_alarm_probability` counts one independent frequency per value up to the pseudo-Nyquist frequency,
/// more in proportion for a wider range of frequencies, and about three per cycle over the time span for a
/// narrow range. Times on a grid, also with gaps, have no more of them above half the sampling frequency of the grid.
/// It is close to the share in white noise for 100 or more values, and too large (cautious) for fewer: a peak never gets
/// below 0.05 with 10 values.
///
/// `false_alarm_probability_baluev` follows Baluev (2008): it takes the exact distribution of the power for the number of
/// values and the expected number of peaks. In simulated white noise it was below 0.05 in 3 to 6 % of the series for 10
/// to 300 values and narrow or wide ranges, and in 1.4 to 4 % for nearly even times
/// with a `nyquist_factor` of 5 and for fewer than 30 random times. Prefer it for fewer than 100 values. Both hold for independent
/// noise and all frequencies between the smallest and the largest one.
///
/// # Shapes
/// The largest power decides. A shape with two humps per cycle often has it at the second harmonic, half the period; for
/// even times [`estimate_period_acf`](crate::seasonal::estimate_period_acf) finds the period.
///
/// # Arguments
/// * `times` - Observation times (not necessarily evenly spaced)
/// * `values` - Observed values at each time
/// * `frequencies` - Optional frequencies to evaluate (cycles per unit time).
///   If None, automatically generates a grid from one cycle over the time span up to
///   `nyquist_factor`, in steps of `1 / (oversampling * time span)`. A peak is about `1 / time span`
///   wide, so that the default grid cannot step over one. The whole range is
///   searched for any length of the series.
/// * `oversampling` - Oversampling factor for auto-generated frequency grid.
///   Default: 4.0. Higher values give finer frequency resolution.
/// * `nyquist_factor` - Maximum frequency as multiple of pseudo-Nyquist.
///   Default: 1.0.
///
/// # Cost
/// Given frequencies and automatic grids of up to 10000 frequencies (about 5000 values with the
/// default factors) use direct sums, `O(n * frequencies)`. Longer grids use FFTs, `O(n + F log F)`
/// for `F` frequencies, and agree with the direct sums up to rounding errors. An automatic grid of more
/// than 2^24 frequencies (8 million values with the default factors) is not computed and gives a
/// NaN peak: pass `frequencies` or a smaller factor.
///
/// # Returns
/// `LombScargleResult` with power spectrum and significance estimates.
///
/// # Example
/// ```rust
/// use fdars_core::seasonal::lomb_scargle;
/// use std::f64::consts::PI;
///
/// // Irregularly sampled sine wave
/// let times: Vec<f64> = vec![0.0, 0.3, 0.7, 1.2, 1.5, 2.1, 2.8, 3.0, 3.5, 4.0];
/// let period = 1.5;
/// let values: Vec<f64> = times.iter()
///     .map(|&t| (2.0 * PI * t / period).sin())
///     .collect();
///
/// let result = lomb_scargle(&times, &values, None, None, None);
/// assert!((result.peak_period - period).abs() < 0.2);
///
/// // A short period in a long series
/// let times: Vec<f64> = (0..12000).map(f64::from).collect();
/// let values: Vec<f64> = times.iter().map(|&t| (2.0 * PI * t / 2.5).sin()).collect();
/// let result = lomb_scargle(&times, &values, None, None, None);
/// assert!((result.peak_period - 2.5).abs() < 1e-3);
/// ```
pub fn lomb_scargle(
    times: &[f64],
    values: &[f64],
    frequencies: Option<&[f64]>,
    oversampling: Option<f64>,
    nyquist_factor: Option<f64>,
) -> LombScargleResult {
    try_lomb_scargle(times, values, frequencies, oversampling, nyquist_factor)
        .unwrap_or_else(|_| no_peak())
}

/// Fallible counterpart of [`lomb_scargle`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 3 times, `values` has a different length
///   or `frequencies` is empty.
/// - [`FdarError::InvalidParameter`] if an input is not finite, all times are equal, a factor
///   is not positive, or the automatic grid would have more than 2^24 frequencies.
pub fn try_lomb_scargle(
    times: &[f64],
    values: &[f64],
    frequencies: Option<&[f64]>,
    oversampling: Option<f64>,
    nyquist_factor: Option<f64>,
) -> Result<LombScargleResult, FdarError> {
    check_series(times, 3, "times")?;
    check_length(values.len(), times.len(), "values")?;
    check_finite_input(values, "values")?;
    if times.iter().all(|&t| t == times[0]) {
        return Err(FdarError::InvalidParameter {
            parameter: "times",
            message: "must not all be equal".to_string(),
        });
    }
    if let Some(freqs) = frequencies {
        check_not_zero(freqs.len(), "frequencies")?;
        check_finite_input(freqs, "frequencies")?;
    }
    check_positive(oversampling.unwrap_or(4.0), "oversampling")?;
    check_positive(nyquist_factor.unwrap_or(1.0), "nyquist_factor")?;
    let (freqs, grid) = match frequencies {
        Some(f) => (f.to_vec(), None),
        None => {
            let grid = ls_grid(
                times,
                oversampling.unwrap_or(4.0),
                nyquist_factor.unwrap_or(1.0),
            )?;
            (grid.frequencies(), Some(grid))
        }
    };
    Ok(compute_lomb_scargle(times, values, freqs, grid))
}

/// Periodogram at `freqs`, which are the frequencies of `grid` if there is one.
fn compute_lomb_scargle(
    times: &[f64],
    values: &[f64],
    freqs: Vec<f64>,
    grid: Option<FrequencyGrid>,
) -> LombScargleResult {
    let n = times.len();
    // Compute mean and variance
    let mean_y: f64 = values.iter().sum::<f64>() / n as f64;
    let var_y: f64 = values.iter().map(|&y| (y - mean_y).powi(2)).sum::<f64>() / (n - 1) as f64;

    // Compute Lomb-Scargle power at each frequency
    let power: Vec<f64> = match grid {
        Some(g) if g.count > MAX_DIRECT_FREQUENCIES => {
            lomb_scargle_on_grid(times, values, mean_y, var_y, g)
        }
        _ => freqs
            .iter()
            .map(|&freq| lomb_scargle_single_freq(times, values, mean_y, var_y, 2.0 * PI * freq))
            .collect(),
    };

    // Find peak
    let (peak_idx, &peak_power) = power
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((0, &0.0));

    let peak_frequency = freqs.get(peak_idx).copied().unwrap_or(0.0);
    let peak_period = if peak_frequency > 0.0 {
        1.0 / peak_frequency
    } else {
        f64::INFINITY
    };

    // Compute false alarm probability
    let n_indep = independent_frequencies(times, &freqs);
    let fap = lomb_scargle_fap(peak_power, n_indep, n);
    let baluev = baluev_fap(peak_power, times, &freqs);

    // Compute periods from frequencies
    let periods: Vec<f64> = freqs
        .iter()
        .map(|&f| if f > 0.0 { 1.0 / f } else { f64::INFINITY })
        .collect();

    LombScargleResult {
        frequencies: freqs,
        periods,
        power,
        peak_period,
        peak_frequency,
        peak_power,
        false_alarm_probability: fap,
        false_alarm_probability_baluev: baluev,
        significance: 1.0 - fap,
    }
}

/// Compute Lomb-Scargle power at a single frequency.
///
/// Uses the Scargle (1982) normalization.
pub(super) fn lomb_scargle_single_freq(
    times: &[f64],
    values: &[f64],
    mean_y: f64,
    var_y: f64,
    omega: f64,
) -> f64 {
    if var_y <= 0.0 || omega <= 0.0 {
        return 0.0;
    }

    let n = times.len();

    // Compute tau (phase shift) to make sine and cosine terms orthogonal
    let mut sum_sin2 = 0.0;
    let mut sum_cos2 = 0.0;
    for &t in times {
        let arg = 2.0 * omega * t;
        sum_sin2 += arg.sin();
        sum_cos2 += arg.cos();
    }
    let tau = (sum_sin2).atan2(sum_cos2) / (2.0 * omega);

    // Compute sums for power calculation
    let mut ss = 0.0; // Sum of sin terms
    let mut sc = 0.0; // Sum of cos terms
    let mut css = 0.0; // Sum of cos^2
    let mut sss = 0.0; // Sum of sin^2

    for i in 0..n {
        let y_centered = values[i] - mean_y;
        let arg = omega * (times[i] - tau);
        let c = arg.cos();
        let s = arg.sin();

        sc += y_centered * c;
        ss += y_centered * s;
        css += c * c;
        sss += s * s;
    }

    // Avoid division by zero
    let css = css.max(1e-15);
    let sss = sss.max(1e-15);

    // Lomb-Scargle power (Scargle 1982 normalization)
    0.5 * (sc * sc / css + ss * ss / sss) / var_y
}

/// Automatic frequency grid for Lomb-Scargle.
///
/// The grid spans from 1/T_total to at least `nyquist_factor` times f_nyquist with oversampling.
///
/// # Errors
///
/// [`FdarError::InvalidParameter`] if it would have more than [`MAX_GRID_FREQUENCIES`] frequencies.
fn ls_grid(
    times: &[f64],
    oversampling: f64,
    nyquist_factor: f64,
) -> Result<FrequencyGrid, FdarError> {
    let n = times.len();

    // Time span
    let t_min = times.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let t_span = t_max - t_min;
    let t_span = if t_span > 0.0 { t_span } else { 1e-10 };

    // Minimum frequency: one cycle over the observation span
    let f_min = 1.0 / t_span;

    // Pseudo-Nyquist frequency for irregular data
    // Use average sampling rate as approximation
    let f_nyquist = 0.5 * (n - 1) as f64 / t_span;

    // Maximum frequency
    let f_max = f_nyquist * nyquist_factor;

    // Frequency resolution with oversampling
    let df = f_min / oversampling;

    let steps = ((f_max - f_min) / df).ceil();
    if steps.is_nan() || steps >= MAX_GRID_FREQUENCIES as f64 {
        return Err(FdarError::InvalidParameter {
            parameter: "oversampling",
            message: format!(
                "the automatic grid would have {steps} frequencies, more than {MAX_GRID_FREQUENCIES}: \
                 use a smaller oversampling or nyquist_factor, or pass the frequencies to lomb_scargle"
            ),
        });
    }
    Ok(FrequencyGrid {
        start: f_min,
        step: df,
        count: steps as usize + 1,
    })
}

/// The frequencies of the automatic grid.
#[cfg(test)]
pub(super) fn generate_ls_frequencies(
    times: &[f64],
    oversampling: f64,
    nyquist_factor: f64,
) -> Vec<f64> {
    if times.len() < 2 {
        return vec![0.0];
    }
    ls_grid(times, oversampling, nyquist_factor)
        .expect("a grid of a test is small")
        .frequencies()
}

/// Estimate number of independent frequencies (for FAP calculation).
///
/// For irregularly sampled data, this is approximately the number of
/// data points (Horne & Baliunas 1986).
pub(super) fn estimate_independent_frequencies(times: &[f64], n_freq: usize) -> usize {
    // A conservative estimate is min(n_data, n_frequencies)
    let n = times.len();
    n.min(n_freq)
}

/// Number of independent frequencies among `freqs`.
///
/// At least [`estimate_independent_frequencies`], which is right up to the pseudo-Nyquist frequency.
/// A wider range has two per cycle over the time span, as far as the frequencies are different ones: on a
/// grid of times, those above half the sampling frequency repeat the ones below.
fn independent_frequencies(times: &[f64], freqs: &[f64]) -> usize {
    let (first, last) = range(times);
    let cycles = (last - first) * distinct_width(times, freqs);
    // The mean number of peaks above z is about sqrt(z) exp(-z) per cycle over the time span (Baluev 2008),
    // which is 3 exp(-z) at the powers that matter (z = 8 to 10), and there is one at the start.
    let narrow = (1.0 + 3.0 * cycles).ceil() as usize;
    let wide = (2.0 * cycles) as usize;
    estimate_independent_frequencies(times, freqs.len())
        .min(narrow)
        .max(wide.min(freqs.len()))
}

/// Width of the range of `freqs`, as far as the frequencies are different ones for these times.
fn distinct_width(times: &[f64], freqs: &[f64]) -> f64 {
    let (low, high) = range(freqs);
    let step = common_step(times, 0.5 / high.abs().max(low.abs()));
    (high - low).min(step.map_or(f64::INFINITY, |s| 0.5 / s))
}

/// False alarm probability of the largest power after Baluev (2008), for white noise.
///
/// The power is `(n - 1) / 2` times the share of the sum of squares that the sinusoid explains.
fn baluev_fap(power: f64, times: &[f64], freqs: &[f64]) -> f64 {
    let n = times.len() as f64;
    let share = (2.0 * power / (n - 1.0)).clamp(0.0, 1.0);
    let mean = times.iter().sum::<f64>() / n;
    let variance = times.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / n;
    let width = (4.0 * PI * variance).sqrt() * distinct_width(times, freqs);
    baluev_probability(share, n, width, freqs.len())
}

/// Probability that a sinusoid explains more than `share` of the sum of squares of `n` values of white noise.
///
/// The share has a beta distribution at a single frequency. Over a range of frequencies the number of peaks above it has the
/// expected value `tau`. At most the sum over the single frequencies. `width` is the range of the frequencies times
/// `sqrt(4 pi var(times))`. One degree of freedom is taken by the mean; lower `n` if more is removed.
pub(super) fn baluev_probability(share: f64, n: f64, width: f64, frequencies: usize) -> f64 {
    let left = 1.0 - share;
    let single = left.powf(0.5 * (n - 3.0));
    let gamma =
        (2.0 / (n - 1.0)).sqrt() * (ln_gamma(0.5 * (n - 1.0)) - ln_gamma(0.5 * n - 1.0)).exp();
    let tau = gamma * width * left.powf(0.5 * (n - 4.0)) * (0.5 * (n - 1.0) * share).sqrt();
    let any = single * (-tau).exp() - (-tau).exp_m1();
    any.min(single * frequencies as f64).clamp(0.0, 1.0)
}

/// Smallest and largest value.
fn range(values: &[f64]) -> (f64, f64) {
    values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        })
}

/// The step of the grid on which all times lie, if it is at least `shortest`.
fn common_step(times: &[f64], shortest: f64) -> Option<f64> {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    let tolerance = 1e-3 * shortest;
    let mut step = 0.0;
    for pair in sorted.windows(2) {
        // Euclid's algorithm
        let mut rest = pair[1] - pair[0];
        while rest > tolerance {
            (step, rest) = (rest, (step - (step / rest).round() * rest).abs());
        }
        if step > 0.0 && step < shortest * (1.0 - 1e-6) {
            return None;
        }
    }
    let length = sorted[sorted.len() - 1] - sorted[0];
    let step = length / (length / step).round();
    let on_grid = |t: &f64| {
        let steps = (t - sorted[0]) / step;
        (steps - steps.round()).abs() < 0.01
    };
    sorted.iter().all(on_grid).then_some(step)
}

/// Compute false alarm probability for Lomb-Scargle peak.
///
/// Uses the exponential distribution approximation:
/// FAP = 1 - (1 - exp(-z))^M
/// where z is the power and M is the number of independent frequencies.
pub(super) fn lomb_scargle_fap(power: f64, n_indep: usize, _n_data: usize) -> f64 {
    if power <= 0.0 || n_indep == 0 {
        return 1.0;
    }

    // Probability that a single frequency has power < z
    let prob_single = 1.0 - (-power).exp();

    // Probability that all M frequencies have power < z
    // FAP = 1 - (1 - exp(-z))^M
    // For numerical stability, use log:
    // 1 - FAP = prob_single^M
    // FAP = 1 - exp(M * ln(prob_single))

    if prob_single >= 1.0 {
        return 0.0; // Very significant
    }
    if prob_single <= 0.0 {
        return 1.0; // Not significant
    }

    let log_prob = prob_single.ln();
    let log_cdf = n_indep as f64 * log_prob;

    if log_cdf < -700.0 {
        0.0 // Numerical underflow, very significant
    } else {
        1.0 - log_cdf.exp()
    }
}

/// Compute Lomb-Scargle periodogram for functional data (multiple curves).
///
/// Computes the periodogram for each curve and returns the result for the
/// mean curve or ensemble statistics.
///
/// Input that cannot be used (wrong lengths, fewer than 3 values, NaN or infinite values, times that
/// are all equal, invalid frequencies or factors) gives empty vectors and a NaN peak;
/// [`try_lomb_scargle_fdata`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m) of functional data
/// * `argvals` - Time points of length m
/// * `oversampling` - Oversampling factor. Default: 4.0
/// * `nyquist_factor` - Maximum frequency multiplier. Default: 1.0
///
/// The frequency grid is the automatic one of [`lomb_scargle`].
///
/// # Returns
/// `LombScargleResult` computed from the mean curve.
pub fn lomb_scargle_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    oversampling: Option<f64>,
    nyquist_factor: Option<f64>,
) -> LombScargleResult {
    try_lomb_scargle_fdata(data, argvals, oversampling, nyquist_factor)
        .unwrap_or_else(|_| no_peak())
}

/// Fallible counterpart of [`lomb_scargle_fdata`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are no curves, fewer than 3 points or `argvals` has a
///   different length than the curves.
/// - [`FdarError::InvalidParameter`] if an input is not finite, all points are equal, a
///   factor is not positive, or the grid would have more than 2^24 frequencies.
pub fn try_lomb_scargle_fdata(
    data: &FdMatrix,
    argvals: &[f64],
    oversampling: Option<f64>,
    nyquist_factor: Option<f64>,
) -> Result<LombScargleResult, FdarError> {
    check_curves(data, 3, "data")?;
    check_length(argvals.len(), data.ncols(), "argvals")?;
    check_finite_input(argvals, "argvals")?;
    try_lomb_scargle(
        argvals,
        &compute_mean_curve(data),
        None,
        oversampling,
        nyquist_factor,
    )
}
