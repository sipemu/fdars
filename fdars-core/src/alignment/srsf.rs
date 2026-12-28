//! SRSF (Square-Root Slope Function) transforms and warping utilities.

use super::checks::check_curve_set;
use crate::error::FdarError;
use crate::fdata::slopes_between_neighbours;
use crate::grid::validate_argvals;
use crate::helpers::{cumulative_integral_stable, linear_interp};
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use crate::utility::{check_finite_value, check_length, check_not_zero};

// ─── SRSF Transform and Inverse ─────────────────────────────────────────────

/// Compute the Square-Root Slope Function (SRSF) transform.
///
/// For each curve f, the SRSF is: `q(t) = sign(f'(t)) * sqrt(|f'(t)|)`
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m)
///
/// # Returns
/// FdMatrix of SRSFs with the same shape as input.
///
/// f' is the slope between the two neighbours of a point, also on an uneven grid. There it is less
/// accurate at the single point than [`deriv`](crate::fdata::deriv), but [`srsf_inverse`] gives the
/// curve back more accurately.
///
/// An `argvals` that has not one finite, strictly increasing value per column makes every value
/// NaN, a NaN in a curve the points that use it. [`try_srsf_transform`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::alignment::srsf_transform;
///
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let data = FdMatrix::from_column_major(
///     argvals.iter().map(|&t| (t * 6.0).sin()).collect(),
///     1, 20,
/// ).unwrap();
/// let srsf = srsf_transform(&data, &argvals);
/// assert_eq!(srsf.shape(), (1, 20));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn srsf_transform(data: &FdMatrix, argvals: &[f64]) -> FdMatrix {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return FdMatrix::zeros(n, m);
    }
    if validate_argvals(argvals, m).is_err() {
        return nan_matrix(n, m);
    }
    srsf_transform_unchecked(data, argvals)
}

/// Fallible counterpart of [`srsf_transform`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no curves, fewer than 2 evaluation points or
///   `argvals` has another length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{srsf_transform, try_srsf_transform};
/// use fdars_core::matrix::FdMatrix;
///
/// let t: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let data = FdMatrix::from_slice(&t, 1, 20).unwrap();
/// assert_eq!(try_srsf_transform(&data, &t).unwrap(), srsf_transform(&data, &t));
///
/// // One evaluation point is missing: an error, or NaN from the infallible function.
/// assert!(try_srsf_transform(&data, &t[..19]).is_err());
/// assert!(srsf_transform(&data, &t[..19]).as_slice().iter().all(|q| q.is_nan()));
/// ```
pub fn try_srsf_transform(data: &FdMatrix, argvals: &[f64]) -> Result<FdMatrix, FdarError> {
    check_curve_set(data, argvals)?;
    Ok(srsf_transform_unchecked(data, argvals))
}

fn srsf_transform_unchecked(data: &FdMatrix, argvals: &[f64]) -> FdMatrix {
    let (n, m) = data.shape();
    let deriv_mat = slopes_between_neighbours(data, argvals);

    let mut result = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            let d = deriv_mat[(i, j)];
            result[(i, j)] = d.signum() * d.abs().sqrt();
        }
    }
    result
}

/// Reconstruct a curve from its SRSF representation.
///
/// Given SRSF q and initial value f0, reconstructs: `f(t) = f0 + ∫₀ᵗ q(s)|q(s)| ds`
///
/// # Arguments
/// * `q` — SRSF values (length m)
/// * `argvals` — Evaluation points (length m)
/// * `f0` — Initial value f(argvals\[0\])
///
/// # Returns
/// Reconstructed curve values.
///
/// The integral uses Simpson's rule on pairs of intervals, and the trapezoidal rule where the two
/// widths differ by more than a factor of 2: there Simpson's rule has a negative weight.
///
/// If `argvals` has another length than `q` or is not strictly increasing, every value is NaN; a NaN
/// in `q` makes the values from there on NaN. [`try_srsf_inverse`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{srsf_inverse, srsf_transform};
/// use fdars_core::FdMatrix;
///
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let f: Vec<f64> = t.iter().map(|t| 2.0 + (6.0 * t).sin()).collect();
/// let q = srsf_transform(&FdMatrix::from_column_major(f.clone(), 1, 101).unwrap(), &t);
/// // The SRSF does not know the level of the curve, so the first value is passed.
/// let back = srsf_inverse(&q.row(0), &t, f[0]);
/// assert!(back.iter().zip(&f).all(|(a, b)| (a - b).abs() < 1e-2));
/// ```
pub fn srsf_inverse(q: &[f64], argvals: &[f64], f0: f64) -> Vec<f64> {
    if !q.is_empty() && validate_argvals(argvals, q.len()).is_err() {
        return vec![f64::NAN; q.len()];
    }
    srsf_inverse_unchecked(q, argvals, f0)
}

/// [`srsf_inverse`] without the check of the grid, for loops over checked input.
pub(crate) fn srsf_inverse_unchecked(q: &[f64], argvals: &[f64], f0: f64) -> Vec<f64> {
    let m = q.len();
    if m == 0 {
        return Vec::new();
    }

    // Integrand: q(s) * |q(s)|
    let integrand: Vec<f64> = q.iter().map(|&qi| qi * qi.abs()).collect();
    let integral = cumulative_integral_stable(&integrand, argvals);

    integral.iter().map(|&v| f0 + v).collect()
}

/// Fallible counterpart of [`srsf_inverse`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `q` is empty or `argvals` has another length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_srsf_inverse(q: &[f64], argvals: &[f64], f0: f64) -> Result<Vec<f64>, FdarError> {
    check_not_zero(q.len(), "q")?;
    validate_argvals(argvals, q.len())?;
    check_finite_input(q, "q")?;
    check_finite_value(f0, "f0")?;
    Ok(srsf_inverse_unchecked(q, argvals, f0))
}

// ─── Reparameterization ─────────────────────────────────────────────────────

/// Reparameterize a curve by a warping function.
///
/// Computes `f(γ(t))` via linear interpolation.
///
/// # Arguments
/// * `f` — Curve values (length m)
/// * `argvals` — Evaluation points (length m)
/// * `gamma` — Warping function values (length m)
///
/// The result has the length of `gamma`. If `f` and `argvals` have different lengths, or `argvals`
/// is not strictly increasing, every value is NaN; a NaN in `gamma` gives NaN at this point. [`try_reparameterize_curve`] returns an error
/// instead.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::reparameterize_curve;
///
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let f: Vec<f64> = t.iter().map(|t| (6.0 * t).sin()).collect();
/// let gamma: Vec<f64> = t.iter().map(|t| t * t).collect();
/// let warped = reparameterize_curve(&f, &t, &gamma);
/// // f(gamma(t)) = sin(6 t^2), up to the linear interpolation.
/// assert!(warped.iter().zip(&t).all(|(w, t)| (w - (6.0 * t * t).sin()).abs() < 1e-3));
/// ```
pub fn reparameterize_curve(f: &[f64], argvals: &[f64], gamma: &[f64]) -> Vec<f64> {
    if validate_argvals(argvals, f.len()).is_err() {
        return vec![f64::NAN; gamma.len()];
    }
    reparameterize_curve_unchecked(f, argvals, gamma)
}

/// [`reparameterize_curve`] without the check of the grid, for loops over checked input.
pub(crate) fn reparameterize_curve_unchecked(
    f: &[f64],
    argvals: &[f64],
    gamma: &[f64],
) -> Vec<f64> {
    gamma
        .iter()
        .map(|&g| linear_interp(argvals, f, g))
        .collect()
}

/// Fallible counterpart of [`reparameterize_curve`]: same result on valid input. `gamma` may have
/// any number of points.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `f` is empty or `argvals` has another length.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_reparameterize_curve(
    f: &[f64],
    argvals: &[f64],
    gamma: &[f64],
) -> Result<Vec<f64>, FdarError> {
    check_not_zero(f.len(), "f")?;
    validate_argvals(argvals, f.len())?;
    check_finite_input(f, "f")?;
    check_finite_input(gamma, "gamma")?;
    Ok(reparameterize_curve_unchecked(f, argvals, gamma))
}

/// Compose two warping functions: `(γ₁ ∘ γ₂)(t) = γ₁(γ₂(t))`.
///
/// # Arguments
/// * `gamma1` — Outer warping function (length m)
/// * `gamma2` — Inner warping function (length m)
/// * `argvals` — Evaluation points (length m)
///
/// The result has the length of `gamma2`. If `gamma1` and `argvals` have different lengths, or
/// `argvals` is not strictly increasing, every value is NaN; a NaN in `gamma2` gives NaN at this point. [`try_compose_warps`] returns an error
/// instead.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::compose_warps;
///
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let square: Vec<f64> = t.iter().map(|t| t * t).collect();
/// let composed = compose_warps(&square, &square, &t);
/// // (t^2)^2 = t^4, up to the linear interpolation.
/// assert!(composed.iter().zip(&t).all(|(c, t)| (c - t.powi(4)).abs() < 1e-4));
/// ```
pub fn compose_warps(gamma1: &[f64], gamma2: &[f64], argvals: &[f64]) -> Vec<f64> {
    if validate_argvals(argvals, gamma1.len()).is_err() {
        return vec![f64::NAN; gamma2.len()];
    }
    compose_warps_unchecked(gamma1, gamma2, argvals)
}

/// [`compose_warps`] without the check of the grid, for loops over checked input.
pub(crate) fn compose_warps_unchecked(gamma1: &[f64], gamma2: &[f64], argvals: &[f64]) -> Vec<f64> {
    gamma2
        .iter()
        .map(|&g| linear_interp(argvals, gamma1, g))
        .collect()
}

/// Fallible counterpart of [`compose_warps`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if a warp is empty or the lengths differ.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_compose_warps(
    gamma1: &[f64],
    gamma2: &[f64],
    argvals: &[f64],
) -> Result<Vec<f64>, FdarError> {
    check_not_zero(gamma1.len(), "gamma1")?;
    check_length(gamma2.len(), gamma1.len(), "gamma2")?;
    validate_argvals(argvals, gamma1.len())?;
    check_finite_input(gamma1, "gamma1")?;
    check_finite_input(gamma2, "gamma2")?;
    Ok(compose_warps_unchecked(gamma1, gamma2, argvals))
}

/// Compute a single SRSF from a slice (single-row convenience).
pub(crate) fn srsf_single(f: &[f64], argvals: &[f64]) -> Vec<f64> {
    let m = f.len();
    let mat = FdMatrix::from_slice(f, 1, m).expect("dimension invariant: data.len() == n * m");
    if m == 0 || argvals.len() != m {
        return vec![f64::NAN; m];
    }
    srsf_transform_unchecked(&mat, argvals).row(0)
}

/// Compute the inverse of a warping function.
///
/// Given γ: \[a,b\] → \[a,b\], computes γ⁻¹ such that γ⁻¹(γ(t)) ≈ t.
/// The inverse is computed by mapping to \[0,1\], calling the sphere-based
/// inverse from the warping module, and mapping back to the original domain.
///
/// # Errors
/// Returns `FdarError::InvalidDimension` if lengths do not match or m < 2, and
/// `FdarError::InvalidParameter` if a value is NaN or infinite or the domain is not positive.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::invert_warp;
///
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let gamma: Vec<f64> = t.iter().map(|t| (t + t * t) / 2.0).collect();
/// let inverse = invert_warp(&gamma, &t).unwrap();
/// // The solution of (s + s^2) / 2 = t.
/// let exact = |t: f64| ((1.0 + 8.0 * t).sqrt() - 1.0) / 2.0;
/// assert!(inverse.iter().zip(&t).all(|(s, &t)| (s - exact(t)).abs() < 1e-3));
/// ```
pub fn invert_warp(gamma: &[f64], argvals: &[f64]) -> Result<Vec<f64>, FdarError> {
    let m = gamma.len();
    if m != argvals.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "gamma",
            expected: format!("length {}", argvals.len()),
            actual: format!("length {m}"),
        });
    }
    if m < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "gamma",
            expected: "length >= 2".to_string(),
            actual: format!("length {m}"),
        });
    }
    check_finite_input(gamma, "gamma")?;
    check_finite_input(argvals, "argvals")?;
    let t0 = argvals[0];
    let domain = argvals[m - 1] - t0;
    if domain <= 0.0 {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: format!("domain must be positive, got {domain}"),
        });
    }
    // Normalize to [0,1]
    let gam_01: Vec<f64> = gamma.iter().map(|&g| (g - t0) / domain).collect();
    let time_01: Vec<f64> = argvals.iter().map(|&t| (t - t0) / domain).collect();
    // Invert using warping module
    let inv_01 = crate::warping::invert_gamma_unchecked(&gam_01, &time_01);
    // Map back to original domain
    let mut result: Vec<f64> = inv_01.iter().map(|&g| t0 + g * domain).collect();
    crate::warping::normalize_warp(&mut result, argvals);
    Ok(result)
}

/// Verify roundtrip accuracy: max |γ(γ⁻¹(t)) - t| over the domain.
///
/// Returns the maximum absolute deviation. Values near 0 indicate
/// a high-quality inverse. Typical values for smooth warps: < 1e-10.
///
/// Different lengths and NaN or infinite values give NaN; [`try_warp_inverse_error`] returns an
/// error instead.
pub fn warp_inverse_error(gamma: &[f64], gamma_inv: &[f64], argvals: &[f64]) -> f64 {
    try_warp_inverse_error(gamma, gamma_inv, argvals).unwrap_or(f64::NAN)
}

/// Fallible counterpart of [`warp_inverse_error`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if a warp is empty or the lengths differ.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_warp_inverse_error(
    gamma: &[f64],
    gamma_inv: &[f64],
    argvals: &[f64],
) -> Result<f64, FdarError> {
    check_not_zero(gamma.len(), "gamma")?;
    check_length(gamma_inv.len(), gamma.len(), "gamma_inv")?;
    validate_argvals(argvals, gamma.len())?;
    check_finite_input(gamma, "gamma")?;
    check_finite_input(gamma_inv, "gamma_inv")?;
    // compose gamma with gamma_inv, compare to identity
    let roundtrip = compose_warps_unchecked(gamma, gamma_inv, argvals);
    Ok(roundtrip
        .iter()
        .zip(argvals.iter())
        .map(|(&r, &t)| (r - t).abs())
        .fold(0.0_f64, f64::max))
}
