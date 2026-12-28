use std::f64::consts::PI;

use super::checks::check_series;
use super::significance::{has_period, ROUNDING};
use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::utility::{check_curves, check_finite_value, check_not_zero};

use super::compute_mean_curve;

/// Result of Singular Spectrum Analysis.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SsaResult {
    /// Reconstructed trend component
    pub trend: Vec<f64>,
    /// Reconstructed seasonal/periodic component
    pub seasonal: Vec<f64>,
    /// Noise/residual component
    pub noise: Vec<f64>,
    /// Singular values from SVD (sorted descending)
    pub singular_values: Vec<f64>,
    /// Contribution of each component (proportion of variance)
    pub contributions: Vec<f64>,
    /// Window length used for embedding
    pub window_length: usize,
    /// Number of components extracted
    pub n_components: usize,
    /// Detected period (if any significant periodicity found)
    pub detected_period: f64,
    /// Confidence score for detected period
    pub confidence: f64,
}

/// Embedding window length: `n / 2`, at most 50, by default.
fn window(n: usize, window_length: Option<usize>) -> usize {
    window_length.unwrap_or_else(|| (n / 2).clamp(2, 50))
}

/// Failure value: no components, all of the series in the trend.
fn undecomposed(values: &[f64], window_length: usize) -> SsaResult {
    let n = values.len();
    SsaResult {
        trend: values.to_vec(),
        seasonal: vec![0.0; n],
        noise: vec![0.0; n],
        singular_values: vec![],
        contributions: vec![],
        window_length,
        n_components: 0,
        detected_period: 0.0,
        confidence: 0.0,
    }
}

/// Singular Spectrum Analysis (SSA) for time series decomposition.
///
/// SSA is a model-free, non-parametric method for decomposing a time series
/// into trend, oscillatory (seasonal), and noise components using singular
/// value decomposition of the trajectory matrix.
///
/// [`try_ssa`] returns an error for such a series instead.
///
/// # Algorithm
/// 1. **Embedding**: Convert series into trajectory matrix using sliding windows
/// 2. **Decomposition**: SVD of trajectory matrix
/// 3. **Grouping**: Identify trend vs. periodic vs. noise components
/// 4. **Reconstruction**: Diagonal averaging to recover time series
///
/// # Arguments
/// * `values` - Time series values
/// * `window_length` - Embedding window length (L). If None, uses L = min(n/2, 50).
///   Larger values capture longer-term patterns but need longer series.
/// * `n_components` - Number of components to report and to search for groups. If None, uses 10. It does
///   not limit the indices in `trend_components` and `seasonal_components`.
/// * `trend_components` - Indices of components for trend (0-based).
/// * `seasonal_components` - Indices of components for seasonal.
///
/// # Groups and period
/// Two consecutive components are an oscillation if one is the other one shifted by a quarter period, also
/// if the window covers less than one cycle. This finds periods of up to two window lengths, or half the length of
/// the series if that is shorter; slower oscillations count as trend. Pass a longer `window_length` for
/// longer periods. Periods that the autocorrelation of a component shows, up to half a window, are whole
/// numbers of points. `detected_period` is the period of the strongest oscillation, which is not the longest
/// one if a harmonic is stronger.
///
/// Noise also has oscillating components. `confidence` compares the component with the largest one, so that it is about
/// 1 for white noise and does not tell whether there is a period: see
/// [the test for a period](crate::seasonal#is-there-a-period).
///
/// The groups are detected only if both are None. If one is given, the other group is empty (zeros)
/// unless it is given too, and no period is detected (`detected_period` and `confidence` are 0). The given group does
/// not depend on the other one. `noise` has all components that are in neither group, so also the season if only the
/// trend is given.
///
/// # Returns
/// `SsaResult` with decomposed components and diagnostics. A series that cannot be
/// decomposed (fewer than 4 values, invalid window length, no components, a component index
/// that is not below the window length, NaN or infinite values) gives `n_components = 0`, empty `singular_values`, `trend` equal to `values` and
/// zero `seasonal` and `noise`. The values must be evenly spaced in time.
///
/// # Example
/// ```rust
/// use fdars_core::seasonal::ssa;
/// use std::f64::consts::PI;
///
/// // Signal with trend + seasonal + noise
/// let n = 100;
/// let values: Vec<f64> = (0..n)
///     .map(|i| {
///         let t = i as f64;
///         0.01 * t + (2.0 * PI * t / 12.0).sin() + 0.1 * (i as f64 * 0.1).sin()
///     })
///     .collect();
///
/// let result = ssa(&values, None, None, None, None);
/// assert!(result.detected_period > 0.0);
/// ```
pub fn ssa(
    values: &[f64],
    window_length: Option<usize>,
    n_components: Option<usize>,
    trend_components: Option<&[usize]>,
    seasonal_components: Option<&[usize]>,
) -> SsaResult {
    try_ssa(
        values,
        window_length,
        n_components,
        trend_components,
        seasonal_components,
    )
    .unwrap_or_else(|_| undecomposed(values, window(values.len(), window_length)))
}

/// Fallible counterpart of [`ssa`]: same result on valid input.
///
/// # Errors
///
/// - [`FdarError::InvalidDimension`] if there are fewer than 4 values or `n_components == 0`.
/// - [`FdarError::InvalidParameter`] if a value is not finite, `window_length` is below 2 or above half
///   the length, or a component index is not below the window length.
pub fn try_ssa(
    values: &[f64],
    window_length: Option<usize>,
    n_components: Option<usize>,
    trend_components: Option<&[usize]>,
    seasonal_components: Option<&[usize]>,
) -> Result<SsaResult, FdarError> {
    check_series(values, 4, "values")?;
    let l = window(values.len(), window_length);
    if l < 2 || l > values.len() / 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "window_length",
            message: format!("must be in 2..={}, got {l}", values.len() / 2),
        });
    }
    check_not_zero(n_components.unwrap_or(10), "n_components")?;
    for (group, parameter) in [
        (trend_components, "trend_components"),
        (seasonal_components, "seasonal_components"),
    ] {
        if let Some(idx) = group.and_then(|g| g.iter().find(|&&idx| idx >= l)) {
            return Err(FdarError::InvalidParameter {
                parameter,
                message: format!("component {idx} does not exist, there are {l}"),
            });
        }
    }
    Ok(compute_ssa(
        values,
        window_length,
        n_components,
        trend_components,
        seasonal_components,
    ))
}

fn compute_ssa(
    values: &[f64],
    window_length: Option<usize>,
    n_components: Option<usize>,
    trend_components: Option<&[usize]>,
    seasonal_components: Option<&[usize]>,
) -> SsaResult {
    let n = values.len();

    let l = window(n, window_length);

    // Number of columns in trajectory matrix
    let k = n - l + 1;

    // Step 1: Embedding - create trajectory matrix (L x K)
    let trajectory = embed_trajectory(values, l, k);

    // Step 2: SVD decomposition
    let (u, sigma, vt) = svd_decompose(&trajectory, l, k);

    // Determine number of components to use
    let max_components = sigma.len();
    let n_comp = n_components.unwrap_or(10).min(max_components);

    // Compute contributions (proportion of total variance)
    let total_var: f64 = sigma.iter().map(|&s| s * s).sum();
    let contributions: Vec<f64> = sigma
        .iter()
        .take(n_comp)
        .map(|&s| s * s / total_var.max(1e-15))
        .collect();

    // Step 3: Grouping - identify trend and seasonal components
    let (trend_idx, seasonal_idx, detected_period, confidence) =
        if trend_components.is_some() || seasonal_components.is_some() {
            // Use provided groupings
            let t_idx: Vec<usize> = trend_components.map(<[usize]>::to_vec).unwrap_or_default();
            let s_idx: Vec<usize> = seasonal_components
                .map(<[usize]>::to_vec)
                .unwrap_or_default();
            (t_idx, s_idx, 0.0, 0.0)
        } else {
            // Auto-detect groupings
            auto_group_ssa_components(&u, &sigma, l, k, n_comp)
        };

    // Step 4: Reconstruction via diagonal averaging
    let trend = reconstruct_grouped(&u, &sigma, &vt, l, k, n, &trend_idx);
    let seasonal = reconstruct_grouped(&u, &sigma, &vt, l, k, n, &seasonal_idx);

    // Noise is the remainder
    let noise: Vec<f64> = values
        .iter()
        .zip(trend.iter())
        .zip(seasonal.iter())
        .map(|((&y, &t), &s)| y - t - s)
        .collect();

    SsaResult {
        trend,
        seasonal,
        noise,
        singular_values: sigma.into_iter().take(n_comp).collect(),
        contributions,
        window_length: l,
        n_components: n_comp,
        detected_period,
        confidence,
    }
}

/// Create trajectory matrix by embedding the time series.
pub(super) fn embed_trajectory(values: &[f64], l: usize, k: usize) -> Vec<f64> {
    // Trajectory matrix is L x K, stored column-major
    let mut trajectory = vec![0.0; l * k];

    for j in 0..k {
        for i in 0..l {
            trajectory[i + j * l] = values[i + j];
        }
    }

    trajectory
}

/// SVD decomposition of trajectory matrix using nalgebra.
pub(super) fn svd_decompose(
    trajectory: &[f64],
    l: usize,
    k: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    use nalgebra::DMatrix;

    // Create nalgebra matrix (column-major)
    let mat = DMatrix::from_column_slice(l, k, trajectory);

    // Compute SVD
    let Ok(svd) = crate::linalg::svd_checked(mat, true, true, "SSA SVD") else {
        return (vec![], vec![], vec![]);
    };

    // Extract components (the SVD with compute_u/v=true always produces both,
    // but handle gracefully in case of degenerate input)
    let Some(u_mat) = svd.u else {
        return (vec![], vec![], vec![]);
    };
    let Some(vt_mat) = svd.v_t else {
        return (vec![], vec![], vec![]);
    };
    let sigma = svd.singular_values;

    // Convert to flat vectors
    let u: Vec<f64> = u_mat.iter().copied().collect();
    let sigma_vec: Vec<f64> = sigma.iter().copied().collect();
    let vt: Vec<f64> = vt_mat.iter().copied().collect();

    (u, sigma_vec, vt)
}

pub(super) enum SsaComponentKind {
    Trend,
    Seasonal(f64),
    Noise,
}

/// Classify an SSA component as trend, seasonal, or noise.
pub(super) fn classify_ssa_component(u_col: &[f64], trend_count: usize) -> SsaComponentKind {
    if is_trend_component(u_col) && trend_count < 2 {
        SsaComponentKind::Trend
    } else {
        let (is_periodic, period) = is_periodic_component(u_col);
        if is_periodic {
            SsaComponentKind::Seasonal(period)
        } else {
            SsaComponentKind::Noise
        }
    }
}

/// Apply default groupings when auto-detection finds nothing.
pub(super) fn apply_ssa_grouping_defaults(
    trend_idx: &mut Vec<usize>,
    seasonal_idx: &mut Vec<usize>,
    n_comp: usize,
) {
    if trend_idx.is_empty() && n_comp > 0 {
        trend_idx.push(0);
    }
    if seasonal_idx.is_empty() && n_comp >= 3 {
        // A component of the trend must not be counted twice
        seasonal_idx.extend([1, 2].iter().filter(|&i| !trend_idx.contains(i)));
    }
}

/// Auto-detect trend and seasonal component groupings.
pub(super) fn auto_group_ssa_components(
    u: &[f64],
    sigma: &[f64],
    l: usize,
    k: usize,
    n_comp: usize,
) -> (Vec<usize>, Vec<usize>, f64, f64) {
    let mut trend_idx = Vec::new();
    let mut seasonal_idx = Vec::new();
    let mut detected_period = 0.0;
    let mut confidence = 0.0;

    let count = n_comp.min(sigma.len());
    let column = |i: usize| &u[i * l..(i + 1) * l];
    let mut paired = false;

    for i in 0..count {
        if std::mem::take(&mut paired) {
            seasonal_idx.push(i);
            continue;
        }
        let u_col = column(i);
        let pair = (i + 1 < sigma.len()).then(|| column(i + 1));
        let slow = pair.and_then(|next| slow_oscillation(u_col, next, l + k - 1));
        if let Some(period) = slow {
            seasonal_idx.push(i);
            paired = true;
            if detected_period == 0.0 {
                detected_period = period;
                confidence = sigma[i] / sigma[0].max(1e-15);
            }
            continue;
        }
        match classify_ssa_component(u_col, trend_idx.len()) {
            SsaComponentKind::Trend => trend_idx.push(i),
            SsaComponentKind::Seasonal(period) => {
                seasonal_idx.push(i);
                if detected_period == 0.0 && period > 0.0 {
                    detected_period = period;
                    confidence = sigma[i] / sigma[0].max(1e-15);
                }
            }
            SsaComponentKind::Noise => {}
        }
    }

    apply_ssa_grouping_defaults(&mut trend_idx, &mut seasonal_idx, n_comp);
    (trend_idx, seasonal_idx, detected_period, confidence)
}

/// Period of two consecutive components that look like trends but are one oscillation.
///
/// A sinusoid gives two components, and a window that covers few cycles of it shows as few sign changes as for a
/// trend. Limited to two window lengths, and to two cycles in the series of `n` values.
fn slow_oscillation(first: &[f64], second: &[f64], n: usize) -> Option<f64> {
    if !is_trend_component(first) && !is_trend_component(second) {
        return None;
    }
    let longest = (2.0 * first.len() as f64).min(n as f64 / 2.0);
    rotation_period(first, second).filter(|&period| period <= longest)
}

/// Period of the rotation that takes the points `(a[j], b[j])` to `(a[j + 1], b[j + 1])`.
///
/// For the two components of a sinusoid a linear map does this exactly, with eigenvalues
/// `exp(+-2 pi i / period)` (ESPRIT). `None` if there is no such map: no rotation, growth or decay by more
/// than a quarter per step, or a residual that is not small compared with the steps themselves.
fn rotation_period(a: &[f64], b: &[f64]) -> Option<f64> {
    const MAX_RESIDUAL: f64 = 0.4;

    let last = a.len() - 1;
    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(x, y)| x * y).sum() };
    let (a0, b0, a1, b1) = (&a[..last], &b[..last], &a[1..], &b[1..]);
    let (aa, ab, bb) = (dot(a0, a0), dot(a0, b0), dot(b0, b0));
    let gram = aa * bb - ab * ab;
    if gram <= 1e-12 * aa * bb {
        return None;
    }
    // y = p a + q b, and the sum of squares that is left
    let fit = |y: &[f64]| {
        let (ya, yb) = (dot(a0, y), dot(b0, y));
        let (p, q) = ((bb * ya - ab * yb) / gram, (aa * yb - ab * ya) / gram);
        let left: f64 = (0..last)
            .map(|j| (y[j] - p * a0[j] - q * b0[j]).powi(2))
            .sum();
        (p, q, left)
    };
    let (aa1, ab1, left_a) = fit(a1);
    let (ba1, bb1, left_b) = fit(b1);

    let half_trace = 0.5 * (aa1 + bb1);
    let determinant = aa1 * bb1 - ab1 * ba1;
    let growth = determinant.max(0.0).sqrt();
    if determinant <= half_trace * half_trace || !(0.8..=1.25).contains(&growth) {
        return None;
    }
    let angle = (half_trace / growth).acos();
    // A rotation by a small angle moves the points by `angle` times their size.
    let moved = angle * angle * (dot(a1, a1) + dot(b1, b1));
    (left_a + left_b < MAX_RESIDUAL * moved).then_some(2.0 * PI / angle)
}

/// Check if a singular vector represents a trend component.
pub(super) fn is_trend_component(u_col: &[f64]) -> bool {
    let n = u_col.len();
    if n < 3 {
        return false;
    }

    // Count sign changes in the vector
    let mut sign_changes = 0;
    for i in 1..n {
        if u_col[i] * u_col[i - 1] < 0.0 {
            sign_changes += 1;
        }
    }

    // Trend components have very few sign changes
    sign_changes <= n / 10
}

/// Check if a singular vector represents a periodic component.
pub(super) fn is_periodic_component(u_col: &[f64]) -> (bool, f64) {
    let n = u_col.len();
    if n < 4 {
        return (false, 0.0);
    }

    // Use autocorrelation to detect periodicity
    let mean: f64 = u_col.iter().sum::<f64>() / n as f64;
    let centered: Vec<f64> = u_col.iter().map(|&x| x - mean).collect();

    let var: f64 = centered.iter().map(|&x| x * x).sum();
    if var < 1e-15 {
        return (false, 0.0);
    }

    // Highest significant peak in autocorrelation. Smooth vectors have large values at short lags, but
    // no peak there.
    let acf = |lag: usize| -> f64 {
        let products = centered.iter().zip(&centered[lag..]).map(|(x, y)| x * y);
        products.sum::<f64>() / var
    };
    let mut best_period = 0.0;
    let mut best_acf = 0.0;
    let mut before = acf(1);
    let mut here = acf(2);

    for lag in 2..n / 2 {
        let after = acf(lag + 1);
        if here > before && here >= after && here > best_acf && here > 0.3 {
            best_acf = here;
            best_period = lag as f64;
        }
        (before, here) = (here, after);
    }

    let is_periodic = best_acf > 0.3 && best_period > 0.0;
    (is_periodic, best_period)
}

/// Reconstruct time series from grouped components via diagonal averaging.
pub(super) fn reconstruct_grouped(
    u: &[f64],
    sigma: &[f64],
    vt: &[f64],
    l: usize,
    k: usize,
    n: usize,
    group_idx: &[usize],
) -> Vec<f64> {
    if group_idx.is_empty() {
        return vec![0.0; n];
    }

    // Sum of rank-1 matrices for this group
    let mut grouped_matrix = vec![0.0; l * k];

    for &idx in group_idx {
        if idx >= sigma.len() {
            continue;
        }

        let s = sigma[idx];

        // Add s * u_i * v_i^T
        for j in 0..k {
            for i in 0..l {
                let u_val = u[i + idx * l];
                let v_val = vt[idx + j * sigma.len().min(l)]; // v_t is stored as K x min(L,K)
                grouped_matrix[i + j * l] += s * u_val * v_val;
            }
        }
    }

    // Diagonal averaging (Hankelization)
    diagonal_average(&grouped_matrix, l, k, n)
}

/// Diagonal averaging to convert trajectory matrix back to time series.
pub(super) fn diagonal_average(matrix: &[f64], l: usize, k: usize, n: usize) -> Vec<f64> {
    let mut result = vec![0.0; n];
    let mut counts = vec![0.0; n];

    // Average along anti-diagonals
    for j in 0..k {
        for i in 0..l {
            let idx = i + j; // Position in original series
            if idx < n {
                result[idx] += matrix[i + j * l];
                counts[idx] += 1.0;
            }
        }
    }

    // Normalize by counts
    for i in 0..n {
        if counts[i] > 0.0 {
            result[i] /= counts[i];
        }
    }

    result
}

/// Compute SSA for functional data (multiple curves).
///
/// Curves that cannot be decomposed give the failure value of [`ssa`] (`n_components = 0`);
/// [`try_ssa_fdata`] returns an error instead.
///
/// # Arguments
/// * `data` - Column-major matrix (n x m) of functional data
/// * `window_length` - SSA window length. If None, auto-determined.
/// * `n_components` - Number of SSA components. Default: 10.
///
/// # Returns
/// `SsaResult` computed from the mean curve.
pub fn ssa_fdata(
    data: &FdMatrix,
    window_length: Option<usize>,
    n_components: Option<usize>,
) -> SsaResult {
    try_ssa_fdata(data, window_length, n_components).unwrap_or_else(|_| {
        let mean_curve = compute_mean_curve(data);
        undecomposed(&mean_curve, window(mean_curve.len(), window_length))
    })
}

/// Fallible counterpart of [`ssa_fdata`]: same result on valid input.
///
/// # Errors
///
/// Those of [`try_ssa`], and [`FdarError::InvalidDimension`] if there are no curves.
pub fn try_ssa_fdata(
    data: &FdMatrix,
    window_length: Option<usize>,
    n_components: Option<usize>,
) -> Result<SsaResult, FdarError> {
    check_curves(data, 4, "data")?;
    try_ssa(
        &compute_mean_curve(data),
        window_length,
        n_components,
        None,
        None,
    )
}

/// Detect seasonality using SSA.
///
/// A series that cannot be decomposed gives `(false, 0.0, 0.0)`, as does a series in which [`ssa`] finds no period;
/// [`try_ssa_seasonality`] returns an error instead.
///
/// # Arguments
/// * `values` - Time series values
/// * `window_length` - SSA window length
/// * `confidence_threshold` - Minimum confidence for positive detection. If None, a significance test decides
///
/// # Is it seasonal?
/// With `None`, the series is seasonal if [`ssa`] reports a period and
/// [the significance test for flags](crate::seasonal#flags-of-ssa_seasonality-and-matrix_profile_seasonality) finds one, whatever the
/// confidence is. This is so for 5 % of white noise series or fewer. The test does not check the reported period: with much noise
/// that can be another one.
///
/// With a threshold, only the confidence decides. It does not separate noise from a period: it is about 1 for white noise with the
/// default window, and low for a clear season with a trend or a mean far from 0.
///
/// # Returns
/// Tuple of (is_seasonal, detected_period, confidence)
pub fn ssa_seasonality(
    values: &[f64],
    window_length: Option<usize>,
    confidence_threshold: Option<f64>,
) -> (bool, f64, f64) {
    try_ssa_seasonality(values, window_length, confidence_threshold).unwrap_or((false, 0.0, 0.0))
}

/// Fallible counterpart of [`ssa_seasonality`]: same result on valid input.
///
/// Without a `confidence_threshold`, a significance test decides whether the series is seasonal, see [`ssa_seasonality`].
///
/// # Errors
///
/// Those of [`try_ssa`], and [`FdarError::InvalidParameter`] if `confidence_threshold` is not finite.
///
/// # Examples
///
/// ```
/// use fdars_core::seasonal::{ssa_seasonality, try_ssa_seasonality};
///
/// let mut y: Vec<f64> = (0..100).map(|i| (i as f64 * 0.5).sin()).collect();
/// assert!(try_ssa_seasonality(&y, None, None).unwrap().0);
///
/// y[17] = f64::NAN;
/// assert!(try_ssa_seasonality(&y, None, None).is_err());
/// assert!(!ssa_seasonality(&y, None, None).0);
/// ```
pub fn try_ssa_seasonality(
    values: &[f64],
    window_length: Option<usize>,
    confidence_threshold: Option<f64>,
) -> Result<(bool, f64, f64), FdarError> {
    if let Some(threshold) = confidence_threshold {
        check_finite_value(threshold, "confidence_threshold")?;
    }
    let result = try_ssa(values, window_length, None, None, None)?;
    let is_seasonal = result.detected_period > 0.0
        && match confidence_threshold {
            Some(threshold) => result.confidence >= threshold,
            None => !is_rounding_error(&result) && has_period(values),
        };
    Ok((is_seasonal, result.detected_period, result.confidence))
}

/// Whether the component with the detected period is only a rounding error of the largest one, as for a smooth trend.
fn is_rounding_error(result: &SsaResult) -> bool {
    let largest = result.singular_values.first().copied().unwrap_or(0.0);
    result.confidence * largest.max(1e-15) <= ROUNDING * largest
}
