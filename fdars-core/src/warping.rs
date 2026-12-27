//! Warping function utilities and Hilbert sphere geometry.
//!
//! This module provides operations on warping (reparameterization) functions,
//! including their Hilbert sphere representation via `ψ(t) = √γ'(t)`.
//!
//! Key capabilities:
//! - [`gam_to_psi`] / [`psi_to_gam`] — Convert between warping functions and sphere
//! - [`exp_map_sphere`] / [`inv_exp_map_sphere`] — Riemannian exponential / log maps
//! - [`normalize_warp`] / [`invert_gamma`] — Warp normalization and inversion
//! - [`phase_distance`] — Geodesic distance from a warp to the identity
//!
//! These functions have no error channel: lengths that do not match, NaN and infinite values give
//! NaN. Each has a `try_*` counterpart that gives the same result on valid input and an
//! [`FdarError`] on invalid input. The infallible inner product, norm, exponential and logarithm
//! run inside optimisation loops and do not check that `time` increases; the `try_*` versions do.

use crate::autodiff::Scalar;
use crate::error::FdarError;
use crate::grid::validate_points;
use crate::helpers::{cumulative_trapz, gradient_uniform, linear_interp, trapz};
use crate::linalg::check_finite_input;
use crate::new_data::{check_finite_curve, nan_scalar};
use crate::smoothing::nadaraya_watson;
use crate::utility::{check_length, check_not_zero, check_positive};
use crate::warp_grid::WarpGrid;

/// A decrease of a warp by less than this fraction of its range is rounding.
const WARP_ROUNDING: f64 = 1e-9;

/// Require at least two values.
fn check_two_values(len: usize, parameter: &'static str) -> Result<(), FdarError> {
    if len >= 2 {
        return Ok(());
    }
    Err(FdarError::InvalidDimension {
        parameter,
        expected: "at least 2 values".to_string(),
        actual: len.to_string(),
    })
}

/// Require a warp with at least two finite values that does not decrease and is not constant.
fn check_warp(gamma: &[f64], parameter: &'static str) -> Result<(), FdarError> {
    check_two_values(gamma.len(), parameter)?;
    check_finite_input(gamma, parameter)?;
    let range = gamma[gamma.len() - 1] - gamma[0];
    if range <= 0.0 {
        return Err(FdarError::InvalidParameter {
            parameter,
            message: "must increase from the first to the last point".to_string(),
        });
    }
    match gamma
        .windows(2)
        .position(|w| w[1] < w[0] - WARP_ROUNDING * range)
    {
        None => Ok(()),
        Some(j) => Err(FdarError::InvalidParameter {
            parameter,
            message: format!(
                "must not decrease, got {} followed by {} at index {j}",
                gamma[j],
                gamma[j + 1]
            ),
        }),
    }
}

/// Require at least one finite value of each vector and a matching increasing `time`.
fn check_vectors(vectors: [(&[f64], &'static str); 2], time: &[f64]) -> Result<(), FdarError> {
    let m = vectors[0].0.len();
    check_not_zero(m, vectors[0].1)?;
    for (values, parameter) in vectors {
        check_length(values.len(), m, parameter)?;
    }
    validate_points(time, m, "time")?;
    for (values, parameter) in vectors {
        check_finite_input(values, parameter)?;
    }
    Ok(())
}

/// `sqrt(max(x, 0))` that keeps NaN (`f64::max` would turn it into 0).
pub(crate) fn sqrt_or_zero(x: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(0.0).sqrt()
    }
}

/// Ensure γ is a valid warping: monotone non-decreasing, with correct boundary values.
///
/// The ends are set to those of `argvals`, a value above the end of the domain to the end, and a
/// value below an earlier one to the earlier one. A γ that is valid already is unchanged.
///
/// Different lengths and a NaN or infinite value fill `gamma` with NaN;
/// [`try_normalize_warp`] returns an error instead.
pub fn normalize_warp(gamma: &mut [f64], argvals: &[f64]) {
    let n = gamma.len();
    if n == 0 {
        return;
    }
    if argvals.len() != n
        || !(argvals[0].is_finite() && argvals[n - 1].is_finite())
        || gamma.iter().any(|g| !g.is_finite())
    {
        gamma.fill(f64::NAN);
        return;
    }

    // Fix boundaries
    gamma[0] = argvals[0];
    gamma[n - 1] = argvals[n - 1];

    // Stay in the domain and enforce monotonicity
    let end = gamma[n - 1];
    for i in 1..n {
        if gamma[i] > end {
            gamma[i] = end;
        }
        if gamma[i] < gamma[i - 1] {
            gamma[i] = gamma[i - 1];
        }
    }
}

/// Fallible counterpart of [`normalize_warp`]. `gamma` is unchanged on an error.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `gamma` is empty or `argvals` has another length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_normalize_warp(gamma: &mut [f64], argvals: &[f64]) -> Result<(), FdarError> {
    check_not_zero(gamma.len(), "gamma")?;
    validate_points(argvals, gamma.len(), "argvals")?;
    check_finite_input(gamma, "gamma")?;
    normalize_warp(gamma, argvals);
    Ok(())
}

/// Convert warping function to Hilbert sphere representation: ψ = √γ'.
///
/// `gam` must be sampled at evenly spaced points with step `h`: the derivative works on the index.
/// Where γ decreases, ψ is 0. A step `h` that is not finite and positive gives NaN, a NaN in γ
/// gives NaN at the points that use it; [`try_gam_to_psi`] returns an error instead.
pub fn gam_to_psi(gam: &[f64], h: f64) -> Vec<f64> {
    if check_positive(h, "h").is_err() {
        return vec![f64::NAN; gam.len()];
    }
    gradient_uniform(gam, h)
        .iter()
        .map(|&g| sqrt_or_zero(g))
        .collect()
}

fn check_gam_step(gam: &[f64], h: f64) -> Result<(), FdarError> {
    check_two_values(gam.len(), "gam")?;
    check_finite_input(gam, "gam")?;
    check_positive(h, "h")
}

/// Fallible counterpart of [`gam_to_psi`].
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `gam` has fewer than 2 values.
/// * [`FdarError::InvalidParameter`] if a value of `gam` is NaN or infinite, or `h` is not finite
///   and positive.
pub fn try_gam_to_psi(gam: &[f64], h: f64) -> Result<Vec<f64>, FdarError> {
    check_gam_step(gam, h)?;
    Ok(gam_to_psi(gam, h))
}

/// Convert warping function to smoothed Hilbert sphere representation.
///
/// Like [`gam_to_psi`], but smooths γ before differentiating to remove
/// DP grid kinks. Matches Python fdasrsf's `SqrtMean(smooth=True)` which
/// uses spline smoothing (s=1e-4) before computing ψ = √γ'.
///
/// `gam` must be a warp of `[0, 1]` sampled at evenly spaced points, with `h = 1/(m - 1)`.
///
/// We use Nadaraya-Watson kernel smoothing on γ with bandwidth proportional
/// to the grid spacing, then differentiate the smoothed result. This prevents
/// derivative spikes from propagating into TSRVF tangent vectors and FPCA.
///
/// Invalid input gives NaN as in [`gam_to_psi`]; [`try_gam_to_psi_smooth`] returns an error
/// instead.
pub fn gam_to_psi_smooth(gam: &[f64], h: f64) -> Vec<f64> {
    let m = gam.len();
    if m < 3 {
        return gam_to_psi(gam, h);
    }

    let time: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();

    // Smooth gamma with Nadaraya-Watson (bandwidth = 2 grid spacings).
    // This removes DP kinks while preserving the overall warp shape.
    let bandwidth = 2.0 * h;
    // time and gam are not empty (m >= 3), so this fails only for an `h` that is not positive.
    let Ok(gam_smooth) = nadaraya_watson(&time, gam, &time, bandwidth, "gaussian") else {
        return vec![f64::NAN; m];
    };

    gradient_uniform(&gam_smooth, h)
        .iter()
        .map(|&g| sqrt_or_zero(g))
        .collect()
}

/// Fallible counterpart of [`gam_to_psi_smooth`].
///
/// # Errors
///
/// As [`try_gam_to_psi`].
pub fn try_gam_to_psi_smooth(gam: &[f64], h: f64) -> Result<Vec<f64>, FdarError> {
    check_gam_step(gam, h)?;
    Ok(gam_to_psi_smooth(gam, h))
}

/// Convert ψ back to warping function: γ = cumtrapz(ψ²), normalized to \[0,1\].
///
/// The integral uses Simpson's rule for pairs of intervals, whose value over a pair can be smaller
/// than the trapezoidal one over its first interval: on an even grid if the first ψ² is more than 5
/// times the second plus twice the third. γ then stays constant until the integral exceeds the
/// earlier value, so it never decreases.
///
/// Different lengths, a NaN or infinite value and a ψ that is 0 everywhere give NaN;
/// [`try_psi_to_gam`] returns an error instead.
pub fn psi_to_gam(psi: &[f64], time: &[f64]) -> Vec<f64> {
    let integral = |psi: &[f64]| {
        let psi_sq: Vec<f64> = psi.iter().map(|&p| p * p).collect();
        cumulative_trapz(&psi_sq, time)
    };
    let limits = |gam: &[f64]| {
        let min_val = gam.iter().copied().fold(f64::INFINITY, f64::min);
        let max_val = gam.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (min_val, max_val)
    };
    let unusable = |g: &f64| !g.is_finite();
    let mut gam = integral(psi);
    let (mut min_val, mut max_val) = limits(&gam);
    let largest = psi.iter().fold(0.0, |a: f64, p| a.max(p.abs()));
    if largest > 0.0 && (gam.iter().any(unusable) || max_val - min_val < 1e-10) {
        // The size of ψ does not matter, but the squares may overflow or lose digits.
        let scaled: Vec<f64> = psi.iter().map(|&p| p / largest).collect();
        gam = integral(&scaled);
        (min_val, max_val) = limits(&gam);
    }
    if gam.iter().any(unusable) || (psi.len() > 1 && largest == 0.0) {
        return vec![f64::NAN; psi.len()];
    }
    let range = max_val - min_val;
    let range = if range > 0.0 { range } else { 1.0 };
    let mut gam: Vec<f64> = gam.iter().map(|&v| (v - min_val) / range).collect();
    if let Some(first) = gam.first_mut() {
        // Already 0 unless the integral falls below its start.
        *first = 0.0;
    }
    for i in 1..gam.len() {
        if gam[i] < gam[i - 1] {
            gam[i] = gam[i - 1];
        }
    }
    gam
}

/// Fallible counterpart of [`psi_to_gam`].
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `psi` has fewer than 2 values or `time` another length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `time` is not strictly
///   increasing, or `psi` is 0 everywhere.
///
/// # Examples
///
/// ```
/// use fdars_core::warping::{psi_to_gam, try_psi_to_gam};
///
/// let time = [0.0, 0.5, 1.0];
/// let gam = try_psi_to_gam(&[1.0, 1.0, 1.0], &time).unwrap();
/// assert_eq!(gam, vec![0.0, 0.5, 1.0]);
///
/// // `psi` and `time` do not match.
/// assert!(try_psi_to_gam(&[1.0, 1.0], &time).is_err());
/// assert!(psi_to_gam(&[1.0, 1.0], &time).iter().all(|g| g.is_nan()));
/// ```
pub fn try_psi_to_gam(psi: &[f64], time: &[f64]) -> Result<Vec<f64>, FdarError> {
    check_two_values(psi.len(), "psi")?;
    check_vectors([(psi, "psi"), (psi, "psi")], time)?;
    if psi.iter().all(|&p| p == 0.0) {
        return Err(FdarError::InvalidParameter {
            parameter: "psi",
            message: "must not be 0 everywhere".to_string(),
        });
    }
    Ok(psi_to_gam(psi, time))
}

/// L2 inner product: ∫ψ₁·ψ₂ dt via trapezoidal rule.
///
/// Generic over the scalar type `T`. Existing call sites that pass `&[f64]`
/// continue to compile unchanged — `T = f64` is inferred from the `&[T]`
/// arguments. The generalization is in-place (GEN-01).
///
/// Delegates to the now-generic [`trapz`]: `T` infers from `&[T]`, so no
/// turbofish is needed. Callers at `.max(0.0)` / `.clamp(-1.0, 1.0)` chains
/// remain valid because `T = f64` there, returning `f64`.
///
/// Different lengths give NaN (with a NaN gradient); [`try_inner_product_l2`] returns an error
/// instead.
pub fn inner_product_l2<T: Scalar>(psi1: &[T], psi2: &[T], time: &[f64]) -> T {
    if psi1.len() != psi2.len() {
        return nan_scalar(psi1) + nan_scalar(psi2);
    }
    let prod: Vec<T> = psi1.iter().zip(psi2.iter()).map(|(&a, &b)| a * b).collect();
    trapz(&prod, time)
}

/// Fallible counterpart of [`inner_product_l2`].
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no values or the lengths differ.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `time` is not strictly
///   increasing.
pub fn try_inner_product_l2<T: Scalar>(
    psi1: &[T],
    psi2: &[T],
    time: &[f64],
) -> Result<T, FdarError> {
    check_not_zero(psi1.len(), "psi1")?;
    check_length(psi2.len(), psi1.len(), "psi2")?;
    validate_points(time, psi1.len(), "time")?;
    check_finite_curve(psi1, "psi1")?;
    check_finite_curve(psi2, "psi2")?;
    Ok(inner_product_l2(psi1, psi2, time))
}

/// L2 norm: √(∫ψ² dt).
///
/// Different lengths and NaN values give NaN; [`try_l2_norm_l2`] returns an error instead.
pub fn l2_norm_l2(psi: &[f64], time: &[f64]) -> f64 {
    sqrt_or_zero(inner_product_l2(psi, psi, time))
}

/// Fallible counterpart of [`l2_norm_l2`].
///
/// # Errors
///
/// As [`try_inner_product_l2`].
pub fn try_l2_norm_l2(psi: &[f64], time: &[f64]) -> Result<f64, FdarError> {
    check_vectors([(psi, "psi"), (psi, "psi")], time)?;
    Ok(l2_norm_l2(psi, time))
}

/// Inverse exponential (log) map on the Hilbert sphere.
/// Returns tangent vector at `mu` pointing toward `psi`.
///
/// Different lengths and NaN values make every value NaN; [`try_inv_exp_map_sphere`] returns an
/// error instead.
pub fn inv_exp_map_sphere(mu: &[f64], psi: &[f64], time: &[f64]) -> Vec<f64> {
    let ip = inner_product_l2(mu, psi, time).clamp(-1.0, 1.0);
    let theta = ip.acos();
    if theta.is_nan() {
        vec![f64::NAN; mu.len()]
    } else if theta < 1e-10 {
        vec![0.0; mu.len()]
    } else {
        let coeff = theta / theta.sin();
        let cos_theta = theta.cos();
        mu.iter()
            .zip(psi.iter())
            .map(|(&m, &p)| coeff * (p - cos_theta * m))
            .collect()
    }
}

/// Fallible counterpart of [`inv_exp_map_sphere`].
///
/// # Errors
///
/// As [`try_inner_product_l2`].
pub fn try_inv_exp_map_sphere(
    mu: &[f64],
    psi: &[f64],
    time: &[f64],
) -> Result<Vec<f64>, FdarError> {
    check_vectors([(mu, "mu"), (psi, "psi")], time)?;
    Ok(inv_exp_map_sphere(mu, psi, time))
}

/// Exponential map on the Hilbert sphere.
/// Moves from `psi` along tangent vector `v`.
///
/// Different lengths and a NaN in `v` make every value NaN, a NaN in `psi` its own point;
/// [`try_exp_map_sphere`] returns an error instead.
pub fn exp_map_sphere(psi: &[f64], v: &[f64], time: &[f64]) -> Vec<f64> {
    let v_norm = l2_norm_l2(v, time);
    if v_norm.is_nan() || v.len() != psi.len() {
        vec![f64::NAN; psi.len()]
    } else if v_norm < 1e-10 {
        psi.to_vec()
    } else {
        let cos_n = v_norm.cos();
        let sin_n = v_norm.sin();
        psi.iter()
            .zip(v.iter())
            .map(|(&p, &vi)| cos_n * p + sin_n * vi / v_norm)
            .collect()
    }
}

/// Fallible counterpart of [`exp_map_sphere`].
///
/// # Errors
///
/// As [`try_inner_product_l2`].
pub fn try_exp_map_sphere(psi: &[f64], v: &[f64], time: &[f64]) -> Result<Vec<f64>, FdarError> {
    check_vectors([(psi, "psi"), (v, "v")], time)?;
    Ok(exp_map_sphere(psi, v, time))
}

/// Invert a warping function: find γ⁻¹ such that γ⁻¹(γ(t)) = t.
/// `gam` and `time` are both on \[0,1\].
///
/// Input that [`try_invert_gamma`] rejects gives NaN (length of `time`).
pub fn invert_gamma(gam: &[f64], time: &[f64]) -> Vec<f64> {
    try_invert_gamma(gam, time).unwrap_or_else(|_| vec![f64::NAN; time.len()])
}

/// Fallible counterpart of [`invert_gamma`].
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `gam` has fewer than 2 values or `time` another length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `time` is not strictly
///   increasing, or `gam` decreases or is constant.
///
/// # Examples
///
/// ```
/// use fdars_core::warping::{invert_gamma, try_invert_gamma};
///
/// let time = [0.0, 0.5, 1.0];
/// let inv = try_invert_gamma(&[0.0, 0.25, 1.0], &time).unwrap();
/// assert!((inv[1] - 2.0 / 3.0).abs() < 1e-12);
///
/// // A decreasing function has no inverse warp.
/// assert!(try_invert_gamma(&[1.0, 0.5, 0.0], &time).is_err());
/// assert!(invert_gamma(&[1.0, 0.5, 0.0], &time).iter().all(|g| g.is_nan()));
/// ```
pub fn try_invert_gamma(gam: &[f64], time: &[f64]) -> Result<Vec<f64>, FdarError> {
    check_warp(gam, "gam")?;
    validate_points(time, gam.len(), "time")?;
    Ok(invert_gamma_unchecked(gam, time))
}

/// [`invert_gamma`] for a warp of the length of `time`, computed by this crate.
pub(crate) fn invert_gamma_unchecked(gam: &[f64], time: &[f64]) -> Vec<f64> {
    let n = time.len();
    let mut gam_inv: Vec<f64> = time.iter().map(|&t| linear_interp(gam, time, t)).collect();
    gam_inv[0] = time[0];
    gam_inv[n - 1] = time[n - 1];
    gam_inv
}

/// Geodesic distance from a warping function to the identity on the Hilbert sphere.
///
/// Computes `arccos(⟨ψ/‖ψ‖, 1/‖1‖⟩_L2)` where `ψ = √γ'`. The derivative and the inner product use
/// the time points `argvals`, which need not be evenly spaced.
///
/// # Arguments
/// * `gamma` — Warping function values (length m)
/// * `argvals` — Evaluation points (length m)
///
/// # Returns
/// Geodesic distance (≥ 0). Returns 0 for the identity warp. NaN for input that
/// [`try_phase_distance`] rejects.
pub fn phase_distance(gamma: &[f64], argvals: &[f64]) -> f64 {
    try_phase_distance(gamma, argvals).unwrap_or(f64::NAN)
}

/// Fallible counterpart of [`phase_distance`].
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `gamma` has fewer than 2 values or `argvals` another
///   length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is not strictly
///   increasing, or `gamma` decreases or is constant.
///
/// # Examples
///
/// ```
/// use fdars_core::warping::{phase_distance, try_phase_distance};
///
/// let t: Vec<f64> = (0..21).map(|i| i as f64 / 20.0).collect();
/// let gamma: Vec<f64> = t.iter().map(|&s| s * s).collect();
/// let d = try_phase_distance(&gamma, &t).unwrap();
/// assert_eq!(d, phase_distance(&gamma, &t));
///
/// // A warp of another length is an error, not a distance.
/// assert!(try_phase_distance(&gamma[..20], &t).is_err());
/// assert!(phase_distance(&gamma[..20], &t).is_nan());
/// ```
pub fn try_phase_distance(gamma: &[f64], argvals: &[f64]) -> Result<f64, FdarError> {
    check_warp(gamma, "gamma")?;
    validate_points(argvals, gamma.len(), "argvals")?;
    Ok(phase_distance_unchecked(gamma, argvals))
}

/// [`phase_distance`] for a finite warp of the length of `argvals`. Decreasing parts count as
/// slope 0.
pub(crate) fn phase_distance_unchecked(gamma: &[f64], argvals: &[f64]) -> f64 {
    let m = gamma.len();
    if m < 2 {
        return 0.0;
    }

    // Work on [0,1] internally
    let grid = WarpGrid::new(argvals);
    let time = &grid.time;
    let psi = grid.psi(&grid.to_unit(gamma));

    // Normalize psi to unit sphere
    let psi_norm = l2_norm_l2(&psi, time);
    if psi_norm < 1e-10 {
        return 0.0;
    }
    let psi_unit: Vec<f64> = psi.iter().map(|&p| p / psi_norm).collect();

    // Identity warp psi = constant 1, normalized
    let id_raw = vec![1.0; m];
    let id_norm = l2_norm_l2(&id_raw, time);
    let id_unit: Vec<f64> = id_raw.iter().map(|&v| v / id_norm).collect();

    // Geodesic distance = arccos(inner product)
    let ip = inner_product_l2(&psi_unit, &id_unit, time).clamp(-1.0, 1.0);
    ip.acos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::uniform_grid;

    // ── inner_product_l2 GEN-01 tests ──

    /// Bit-identical parity: inner_product_l2<f64> reproduces an independent inline trapezoid.
    #[test]
    fn test_inner_product_l2_parity() {
        let time = vec![0.0_f64, 0.5, 1.0];
        let psi1 = vec![1.0_f64, 2.0, 3.0];
        let psi2 = vec![4.0_f64, 5.0, 6.0];
        // Reference: inline trapezoidal rule over the pointwise product — independent of trapz().
        let prod_ref: Vec<f64> = psi1.iter().zip(psi2.iter()).map(|(&a, &b)| a * b).collect();
        let mut expected = 0.0_f64;
        for k in 1..prod_ref.len() {
            expected += 0.5 * (prod_ref[k] + prod_ref[k - 1]) * (time[k] - time[k - 1]);
        }
        let got: f64 = inner_product_l2(&psi1, &psi2, &time);
        assert_eq!(
            got, expected,
            "inner_product_l2<f64> must be bit-identical to reference"
        );
    }

    /// Forward-mode gradient check: tangent from inner_product_l2<Dual> matches central FD.
    #[test]
    fn test_inner_product_l2_dual() {
        use crate::autodiff::Dual;
        let time = vec![0.0_f64, 0.5, 1.0];
        let psi1_f64 = vec![1.0_f64, 2.0, 3.0];
        let psi2_f64 = vec![4.0_f64, 5.0, 6.0];
        let h = 1e-5_f64;
        // Differentiate w.r.t. psi1[1]
        let idx = 1;
        let psi1_dual: Vec<Dual> = psi1_f64
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i == idx {
                    Dual::seed(v)
                } else {
                    Dual::constant(v)
                }
            })
            .collect();
        let psi2_dual: Vec<Dual> = psi2_f64.iter().map(|&v| Dual::constant(v)).collect();
        let (_, tangent) = inner_product_l2(&psi1_dual, &psi2_dual, &time).extract();
        // Central finite difference
        let mut psi1_plus = psi1_f64.clone();
        let mut psi1_minus = psi1_f64.clone();
        psi1_plus[idx] += h;
        psi1_minus[idx] -= h;
        let fd = (inner_product_l2::<f64>(&psi1_plus, &psi2_f64, &time)
            - inner_product_l2::<f64>(&psi1_minus, &psi2_f64, &time))
            / (2.0 * h);
        let tol = 1e-5 * fd.abs().max(1e-10);
        assert!(
            (tangent - fd).abs() <= tol,
            "Dual tangent {tangent} vs FD {fd}, diff={}, tol={tol}",
            (tangent - fd).abs()
        );
    }

    /// Reverse-mode gradient check: vjp grad matches central FD per coordinate.
    #[test]
    fn test_inner_product_l2_var() {
        use crate::autodiff::{vjp, Var};
        let time = vec![0.0_f64, 0.5, 1.0];
        let psi1_f64 = vec![1.0_f64, 2.0, 3.0];
        let psi2_f64 = vec![4.0_f64, 5.0, 6.0];
        let h = 1e-5_f64;
        let (_, grad) = vjp(
            |x: &[Var]| {
                let psi2_var: Vec<Var> = psi2_f64
                    .iter()
                    .map(|&v| <Var as crate::autodiff::Scalar>::from_f64(v))
                    .collect();
                inner_product_l2(x, &psi2_var, &time)
            },
            &psi1_f64,
        );
        for idx in 0..psi1_f64.len() {
            let mut psi1_plus = psi1_f64.clone();
            let mut psi1_minus = psi1_f64.clone();
            psi1_plus[idx] += h;
            psi1_minus[idx] -= h;
            let fd = (inner_product_l2::<f64>(&psi1_plus, &psi2_f64, &time)
                - inner_product_l2::<f64>(&psi1_minus, &psi2_f64, &time))
                / (2.0 * h);
            let tol = 1e-5 * fd.abs().max(1e-10);
            assert!(
                (grad[idx] - fd).abs() <= tol,
                "Var grad[{idx}]={}, FD={fd}, diff={}, tol={tol}",
                grad[idx],
                (grad[idx] - fd).abs()
            );
        }
    }

    #[test]
    fn test_gam_psi_round_trip() {
        let m = 101;
        let time = uniform_grid(m);
        let h = 1.0 / (m - 1) as f64;

        // Start with identity warp
        let gam = time.clone();
        let psi = gam_to_psi(&gam, h);
        let gam_recovered = psi_to_gam(&psi, &time);

        for j in 0..m {
            assert!(
                (gam_recovered[j] - time[j]).abs() < 0.02,
                "Round trip failed at j={j}: got {}, expected {}",
                gam_recovered[j],
                time[j]
            );
        }
    }

    #[test]
    fn test_normalize_warp_properties() {
        let t = uniform_grid(20);
        let mut gamma = vec![0.1; 20];
        normalize_warp(&mut gamma, &t);

        assert_eq!(gamma[0], t[0]);
        assert_eq!(gamma[19], t[19]);
        for i in 1..20 {
            assert!(gamma[i] >= gamma[i - 1]);
        }
    }

    #[test]
    fn test_invert_gamma_identity() {
        let m = 50;
        let time = uniform_grid(m);
        let inv = invert_gamma(&time, &time);
        for j in 0..m {
            assert!(
                (inv[j] - time[j]).abs() < 1e-12,
                "Inverting identity should give identity at j={j}"
            );
        }
    }

    #[test]
    fn test_sphere_round_trip() {
        let m = 21;
        let time = uniform_grid(m);

        // Construct two unit vectors on the sphere
        let raw1 = vec![1.0; m];
        let norm1 = l2_norm_l2(&raw1, &time);
        let psi1: Vec<f64> = raw1.iter().map(|&v| v / norm1).collect();

        let raw2: Vec<f64> = time
            .iter()
            .map(|&t| 1.0 + 0.3 * (2.0 * std::f64::consts::PI * t).sin())
            .collect();
        let norm2 = l2_norm_l2(&raw2, &time);
        let psi2: Vec<f64> = raw2.iter().map(|&v| v / norm2).collect();

        let v = inv_exp_map_sphere(&psi1, &psi2, &time);
        let recovered = exp_map_sphere(&psi1, &v, &time);

        let diff: Vec<f64> = psi2
            .iter()
            .zip(recovered.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .collect();
        let l2_err = trapz(&diff, &time).max(0.0).sqrt();
        assert!(
            l2_err < 1e-12,
            "Sphere round-trip error = {l2_err:.2e}, expected < 1e-12"
        );
    }

    #[test]
    fn test_phase_distance_identity_zero() {
        let m = 101;
        let t = uniform_grid(m);
        let d = phase_distance(&t, &t);
        assert!(
            d < 1e-6,
            "Phase distance of identity warp should be ~0, got {d}"
        );
    }

    #[test]
    fn test_phase_distance_nonidentity_positive() {
        let m = 101;
        let t = uniform_grid(m);
        let gamma: Vec<f64> = t.iter().map(|&ti| ti * ti).collect(); // quadratic warp
        let d = phase_distance(&gamma, &t);
        assert!(
            d > 0.01,
            "Phase distance of non-identity warp should be > 0, got {d}"
        );
    }
}
