use super::helpers::{build_band, percentile_sorted};
use super::{NonConformityScore, ToleranceBand};
use crate::conformal::{ceil_rank, conformal_rank};
use crate::error::FdarError;
use crate::fdata::mean_1d;
use crate::matrix::FdMatrix;
use crate::utility::check_curves;
use rand::prelude::*;

// ─── Conformal Prediction Band ──────────────────────────────────────────────

/// Compute a non-conformity score for a single curve against a center function.
fn nonconformity_score(
    data: &FdMatrix,
    i: usize,
    center: &[f64],
    m: usize,
    score_type: NonConformityScore,
) -> f64 {
    match score_type {
        NonConformityScore::SupNorm => (0..m)
            .map(|j| (data[(i, j)] - center[j]).abs())
            .fold(0.0_f64, f64::max),
        NonConformityScore::L2 => {
            let ss: f64 = (0..m).map(|j| (data[(i, j)] - center[j]).powi(2)).sum();
            ss.sqrt()
        }
        _ => unreachable!(
            "elastic variants are rejected by the early guard in conformal_prediction_band"
        ),
    }
}

/// Build a subset matrix from selected row indices.
fn subset_rows(data: &FdMatrix, indices: &[usize], m: usize) -> FdMatrix {
    let n_sub = indices.len();
    let mut sub = FdMatrix::zeros(n_sub, m);
    for (new_i, &old_i) in indices.iter().enumerate() {
        for j in 0..m {
            sub[(new_i, j)] = data[(old_i, j)];
        }
    }
    sub
}

/// Require a value strictly between 0 and 1.
fn check_fraction(value: f64, parameter: &'static str) -> Result<(), FdarError> {
    if value > 0.0 && value < 1.0 {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter,
        message: format!("must be in (0, 1), got {value}"),
    })
}

/// Number of calibration curves of a sample of `n >= 4`.
fn calibration_size(n: usize, cal_fraction: f64) -> usize {
    ((n as f64) * cal_fraction).max(1.0).min((n - 2) as f64) as usize
}

/// Compute a distribution-free conformal prediction band.
///
/// Splits data into training and calibration sets, computes a non-conformity
/// score on calibration curves, and uses the conformal quantile to build
/// a prediction band.
///
/// # Guarantee
///
/// The band covers a new curve with probability `coverage` if the calibration set is large enough: at least
/// `coverage / (1 - coverage)` curves, 9 for 0.9 and 19 for 0.95. It has `n * cal_fraction` curves, rounded down,
/// but at least 1 and at most `n - 2`. **With fewer the band uses the largest score, and the coverage is only
/// `n_cal / (n_cal + 1)`**, for example 8/9 with 8 calibration curves. [`conformal_prediction_band_strict`] returns an
/// error then.
///
/// With [`NonConformityScore::L2`] the guarantee is for the L2 distance from the center, not for the band: a curve
/// within this distance can leave the band at some points. With [`NonConformityScore::SupNorm`] the whole curve
/// is in the band.
///
/// # Invalid input
///
/// NaN or infinite data are invalid too. [`try_conformal_prediction_band`] returns an error that names
/// the invalid argument.
///
/// # Arguments
/// * `data` — Functional data matrix (n x m)
/// * `cal_fraction` — Fraction of data used for calibration (e.g., 0.2)
/// * `coverage` — Target coverage probability (e.g., 0.95)
/// * `score_type` — [`NonConformityScore::SupNorm`] or [`NonConformityScore::L2`]
/// * `seed` — Random seed for the train/calibration split
///
/// # Returns
/// `Some(ToleranceBand)` on success, `None` if inputs are invalid.
///
/// # Examples
///
/// ```
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
/// use fdars_core::tolerance::{conformal_prediction_band, NonConformityScore};
///
/// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let data = sim_fundata(40, &t, 5, EFunType::Fourier, EValType::Exponential, Some(42));
///
/// let band = conformal_prediction_band(&data, 0.2, 0.95, NonConformityScore::SupNorm, 42).unwrap();
/// // SupNorm gives constant half-width across all evaluation points
/// let hw = band.half_width[0];
/// assert!(band.half_width.iter().all(|&h| (h - hw).abs() < 1e-12));
/// ```
pub fn conformal_prediction_band(
    data: &FdMatrix,
    cal_fraction: f64,
    coverage: f64,
    score_type: NonConformityScore,
    seed: u64,
) -> Option<ToleranceBand> {
    try_conformal_prediction_band(data, cal_fraction, coverage, score_type, seed).ok()
}

/// Fallible counterpart of [`conformal_prediction_band`]: same result on valid input.
///
/// A calibration set that is too small for `coverage` is no error here, see [`conformal_prediction_band_strict`].
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than four curves or no points, and
/// [`FdarError::InvalidParameter`] if `data` is not finite, `cal_fraction` or `coverage` is not in
/// (0, 1) or `score_type` is an elastic score.
pub fn try_conformal_prediction_band(
    data: &FdMatrix,
    cal_fraction: f64,
    coverage: f64,
    score_type: NonConformityScore,
    seed: u64,
) -> Result<ToleranceBand, FdarError> {
    // Elastic variants require a reference template — not supported by the band function.
    if matches!(
        score_type,
        NonConformityScore::AmplitudeElastic
            | NonConformityScore::PhaseElastic
            | NonConformityScore::CombinedElastic
    ) {
        return Err(FdarError::InvalidParameter {
            parameter: "score_type",
            message: "must be SupNorm or L2; elastic scores need a template".to_string(),
        });
    }

    let (n, m) = data.shape();
    if n < 4 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 4 curves".to_string(),
            actual: n.to_string(),
        });
    }
    check_curves(data, 1, "data")?;
    check_fraction(cal_fraction, "cal_fraction")?;
    check_fraction(coverage, "coverage")?;

    let n_cal = calibration_size(n, cal_fraction);
    let n_train = n - n_cal;

    // Random permutation for split
    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    indices.shuffle(&mut rng);

    let train_data = subset_rows(data, &indices[..n_train], m);
    let center = mean_1d(&train_data);

    // Compute non-conformity scores on calibration set
    let cal_idx = &indices[n_train..];
    let mut scores: Vec<f64> = cal_idx
        .iter()
        .map(|&i| nonconformity_score(data, i, &center, m, score_type))
        .collect();

    // Conformal quantile: ceil((n_cal + 1) * coverage) / n_cal
    let level = (ceil_rank((n_cal + 1) as f64 * coverage) as f64 / n_cal as f64).min(1.0);
    let q = percentile_sorted(&mut scores, level);

    // Build band depending on score type
    let half_width = match score_type {
        NonConformityScore::SupNorm => vec![q; m],
        NonConformityScore::L2 => vec![q / (m as f64).sqrt(); m],
        _ => unreachable!(
            "elastic variants are rejected by the early guard in conformal_prediction_band"
        ),
    };

    Ok(build_band(center, half_width))
}

/// [`conformal_prediction_band`] with an error if the calibration set is too small for the coverage. Otherwise the
/// results are the same.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are fewer than `coverage / (1 - coverage)` calibration curves (see
/// [`conformal_rank`]), and the errors of [`try_conformal_prediction_band`].
///
/// # Examples
///
/// ```
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
/// use fdars_core::tolerance::{
///     conformal_prediction_band, conformal_prediction_band_strict, NonConformityScore::SupNorm,
/// };
///
/// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let data = sim_fundata(40, &t, 5, EFunType::Fourier, EValType::Exponential, Some(42));
///
/// // Half of the 40 curves calibrate the band: enough for 95 %.
/// let band = conformal_prediction_band_strict(&data, 0.5, 0.95, SupNorm, 42).unwrap();
/// assert_eq!(Some(band), conformal_prediction_band(&data, 0.5, 0.95, SupNorm, 42));
/// // 8 curves are not: the largest score covers a new curve with probability 8/9 only.
/// assert!(conformal_prediction_band_strict(&data, 0.2, 0.95, SupNorm, 42).is_err());
/// assert!(conformal_prediction_band(&data, 0.2, 0.95, SupNorm, 42).is_some());
/// ```
pub fn conformal_prediction_band_strict(
    data: &FdMatrix,
    cal_fraction: f64,
    coverage: f64,
    score_type: NonConformityScore,
    seed: u64,
) -> Result<ToleranceBand, FdarError> {
    let band = try_conformal_prediction_band(data, cal_fraction, coverage, score_type, seed)?;
    conformal_rank(calibration_size(data.nrows(), cal_fraction), 1.0 - coverage)?;
    Ok(band)
}
