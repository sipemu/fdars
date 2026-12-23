//! Kneip–Ramsay amplitude/phase mean-square-error decomposition (GH #87).
//!
//! Port of scikit-fda's `AmplitudePhaseDecomposition` registration scorer
//! (`skfda.preprocessing.registration.validation`, 0.10.1), which follows
//! Kneip & Ramsay (2008) and Ramsay, Hooker & Graves (2009, §8.5).

use super::checks::check_alignment_grid;
use crate::error::FdarError;
use crate::helpers::simpsons_weights;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;

/// Result of [`amplitude_phase_decomposition`]: the Kneip–Ramsay split of the
/// total mean square error into amplitude and phase parts.
///
/// The parts satisfy `mse_amplitude + mse_phase == mse_total` exactly (up to
/// rounding), where `mse_total` is the mean squared L2 distance of the
/// *unregistered* curves to their cross-sectional mean.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct AmplitudePhaseDecomposition {
    /// Squared multiple correlation index `R² = MSE_phase / MSE_total`: the
    /// proportion of the total variation that is due to phase.
    pub r_squared: f64,
    /// Amplitude mean square error `C_R · (1/n) Σᵢ ∫ (yᵢ − ȳ)² dt`.
    pub mse_amplitude: f64,
    /// Phase mean square error `C_R ∫ ȳ² dt − ∫ x̄² dt`.
    pub mse_phase: f64,
    /// Total mean square error `(1/n) Σᵢ ∫ (xᵢ − x̄)² dt`
    /// (`= mse_amplitude + mse_phase`).
    pub mse_total: f64,
    /// Constant `C_R = Σᵢ ∫ xᵢ² dt / Σᵢ ∫ yᵢ² dt`. It is 1 when registration
    /// preserves the L2 norm of every curve (e.g. pure shift registration on a
    /// periodic domain) and deviates from 1 when the warps stretch the curves.
    pub c_r: f64,
}

/// Kneip–Ramsay amplitude/phase decomposition of registered functional data.
///
/// With `xᵢ` the unregistered and `yᵢ` the registered curves (`x̄`, `ȳ` their
/// pointwise means):
///
/// ```text
/// C_R       = Σᵢ ∫ xᵢ² dt / Σᵢ ∫ yᵢ² dt
/// MSE_amp   = C_R · (1/n) Σᵢ ∫ (yᵢ − ȳ)² dt
/// MSE_phase = C_R ∫ ȳ² dt − ∫ x̄² dt
/// MSE_total = MSE_amp + MSE_phase = (1/n) Σᵢ ∫ (xᵢ − x̄)² dt
/// R²        = MSE_phase / MSE_total
/// ```
///
/// This is the estimand of scikit-fda's
/// `AmplitudePhaseDecomposition().stats(X, y)` (returns `r_squared`,
/// `mse_amplitude`, `mse_phase`, `c_r`), verified to ~1e-12 against
/// scikit-fda 0.10.1 on a uniform grid with an odd number of points (both
/// sides then use composite Simpson's rule; for an even number of points
/// fdars closes the last interval with the trapezoidal rule while SciPy's
/// `simpson` uses a Cartwright correction, so the integrals differ slightly).
///
/// # Relation to [`alignment_quality`](super::alignment_quality)
///
/// [`AlignmentQuality`](super::AlignmentQuality) reports the *unscaled*
/// split: its `total_variance` equals `mse_total`, but its
/// `amplitude_variance` equals `mse_amplitude / c_r`, its `phase_variance`
/// is `max(total − amplitude_variance, 0)`, and its
/// [`phase_fraction`](super::AlignmentQuality::phase_fraction) (deprecated field
/// `phase_amplitude_ratio`) equals `r_squared` only when `c_r == 1`. Use this function when a
/// Kneip–Ramsay / scikit-fda compatible `R²` is required.
///
/// Unlike scikit-fda, `MSE_phase` can be slightly negative here exactly as in
/// the reference (no clamping); `r_squared` is defined as `0.0` when
/// `MSE_total == 0` (scikit-fda returns NaN).
///
/// # Arguments
/// * `data` — Unregistered curves `xᵢ` (n × m)
/// * `registered` — Registered curves `yᵢ` (n × m), e.g.
///   [`KarcherMeanResult::aligned_data`](super::KarcherMeanResult)
/// * `argvals` — Evaluation points (length m)
///
/// # Errors
/// * [`FdarError::InvalidDimension`] — empty data, shape mismatch between
///   `data` and `registered`, or `argvals.len() != m`
/// * [`FdarError::InvalidParameter`] — fewer than 2 evaluation points
/// * [`FdarError::ComputationFailed`] — the registered curves have zero total
///   L2 energy (`C_R` undefined)
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite or `argvals` is not strictly
///   increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::amplitude_phase_decomposition;
/// use fdars_core::matrix::FdMatrix;
///
/// let t: Vec<f64> = (0..21).map(|j| j as f64 / 20.0).collect();
/// // Unregistered: three shifted bumps; registered: the same bump three times.
/// let bump = |s: f64, c: f64| (-(s - c).powi(2) / 0.02).exp();
/// let mut x = FdMatrix::zeros(3, 21);
/// let mut y = FdMatrix::zeros(3, 21);
/// for (i, c) in [0.4, 0.5, 0.6].into_iter().enumerate() {
///     for (j, &s) in t.iter().enumerate() {
///         x[(i, j)] = bump(s, c);
///         y[(i, j)] = bump(s, 0.5);
///     }
/// }
///
/// let d = amplitude_phase_decomposition(&x, &y, &t).unwrap();
/// assert!(d.mse_amplitude.abs() < 1e-12);                 // no amplitude left
/// assert!((d.r_squared - 1.0).abs() < 1e-12);             // all variation is phase
/// assert!((d.mse_amplitude + d.mse_phase - d.mse_total).abs() < 1e-12);
/// ```
#[must_use = "computes the decomposition; the result should be used"]
pub fn amplitude_phase_decomposition(
    data: &FdMatrix,
    registered: &FdMatrix,
    argvals: &[f64],
) -> Result<AmplitudePhaseDecomposition, FdarError> {
    let (n, m) = data.shape();
    validate_inputs(data, registered, argvals)?;
    let w = simpsons_weights(argvals);
    let x_mean = crate::fdata::mean_1d(data);
    let y_mean = crate::fdata::mean_1d(registered);

    let energy = |mat: &FdMatrix| -> f64 {
        (0..m)
            .map(|j| w[j] * mat.column(j).iter().map(|v| v * v).sum::<f64>())
            .sum()
    };
    let x_energy = energy(data);
    let y_energy = energy(registered);
    if y_energy.is_nan() || y_energy <= 0.0 || y_energy.is_infinite() {
        return Err(FdarError::ComputationFailed {
            operation: "amplitude_phase_decomposition",
            detail: "registered curves have zero (or non-finite) total L2 energy; C_R undefined"
                .to_string(),
        });
    }
    let c_r = x_energy / y_energy;

    let spread = |mat: &FdMatrix, mean: &[f64]| -> f64 {
        (0..m)
            .map(|j| {
                w[j] * mat
                    .column(j)
                    .iter()
                    .map(|v| (v - mean[j]) * (v - mean[j]))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / n as f64
    };
    let sq_norm = |v: &[f64]| -> f64 { v.iter().zip(&w).map(|(a, wj)| a * a * wj).sum() };

    let mse_amplitude = c_r * spread(registered, &y_mean);
    let mse_phase = c_r * sq_norm(&y_mean) - sq_norm(&x_mean);
    let mse_total = mse_amplitude + mse_phase;
    let r_squared = if mse_total != 0.0 {
        mse_phase / mse_total
    } else {
        0.0
    };

    Ok(AmplitudePhaseDecomposition {
        r_squared,
        mse_amplitude,
        mse_phase,
        mse_total,
        c_r,
    })
}

fn validate_inputs(
    data: &FdMatrix,
    registered: &FdMatrix,
    argvals: &[f64],
) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "non-empty matrix".to_string(),
            actual: format!("{n}×{m}"),
        });
    }
    if registered.shape() != (n, m) {
        return Err(FdarError::InvalidDimension {
            parameter: "registered",
            expected: format!("{n}×{m} (same shape as data)"),
            actual: format!("{}×{}", registered.nrows(), registered.ncols()),
        });
    }
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("length {m}"),
            actual: format!("length {}", argvals.len()),
        });
    }
    if m < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: "must have at least 2 evaluation points".to_string(),
        });
    }
    check_alignment_grid(argvals, m)?;
    check_finite_input(data.as_slice(), "data")?;
    check_finite_input(registered.as_slice(), "registered")
}

#[cfg(test)]
#[path = "amp_phase_decomposition_tests.rs"]
mod tests;
