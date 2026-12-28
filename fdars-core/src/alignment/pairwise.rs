//! Pairwise elastic alignment, distance computation, and distance matrices.

use super::checks::{check_band, check_matrix_params, nan_pair};
use super::constrained::validate_pair_inputs;
use super::optim::{check_grid, optimal_warp, WarpOptimConfig};
use super::srsf::{reparameterize_curve_unchecked, srsf_single, srsf_transform};
use super::{band_radius, AlignmentResult};
use crate::error::FdarError;
use crate::grid::fpca_weights;
use crate::helpers::l2_distance;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::metric::checks::Distances;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// ─── Public Alignment Functions ─────────────────────────────────────────────

/// Align curve f2 to curve f1 using the elastic framework.
///
/// Computes the optimal warping γ such that f2∘γ is as close as possible
/// to f1 in the elastic (Fisher-Rao) metric, by the default dynamic program
/// (fdasrvf 2.6.0's `optimum.reparam`: 63 coprime moves, `nbhd_dim = 10`,
/// piecewise-linear edge cost — identical to
/// [`elastic_align_pair_with_config`] with [`WarpOptimConfig::default`]).
///
/// **Behaviour change (GH #102):** up to fdars-core 0.48 this used the 35-move
/// piecewise-constant DP; pass [`WarpOptimConfig::legacy`] to
/// [`elastic_align_pair_with_config`] for those results.
///
/// # Arguments
/// * `f1` — Target curve (length m)
/// * `f2` — Curve to align (length m)
/// * `argvals` — Evaluation points (length m)
/// * `lambda` — Penalty weight on warp deviation from identity (0.0 = no penalty)
///
/// # Returns
/// [`AlignmentResult`] with warping function, aligned curve, and elastic distance.
///
/// # Invalid input
/// This function does not return errors. If `f1`, `f2` and `argvals` differ in
/// length it no longer panics (GH #114) but returns a NaN-flagged result: `gamma`
/// is the identity (`argvals`), `f_aligned` is all NaN (length `argvals.len()`)
/// and `distance` is NaN. A NaN or infinite value, an `argvals` with fewer than 2
/// points or that is not strictly increasing, and a NaN `lambda` make every value
/// NaN, `gamma` included. A negative `lambda` is no penalty, as before. Use
/// [`try_elastic_align_pair`] to get a contextual [`FdarError`] in all these cases.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::elastic_align_pair;
///
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let f1: Vec<f64> = argvals.iter().map(|&t| (t * 6.0).sin()).collect();
/// let f2: Vec<f64> = argvals.iter().map(|&t| ((t + 0.1) * 6.0).sin()).collect();
/// let result = elastic_align_pair(&f1, &f2, &argvals, 0.0);
/// assert_eq!(result.f_aligned.len(), 20);
/// assert!(result.distance >= 0.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_align_pair(f1: &[f64], f2: &[f64], argvals: &[f64], lambda: f64) -> AlignmentResult {
    if let Some(r) = mismatched_pair_result(f1, f2, argvals) {
        return r;
    }
    let lambda = if lambda < 0.0 { 0.0 } else { lambda };
    try_elastic_align_pair(f1, f2, argvals, lambda).unwrap_or_else(|_| nan_pair(argvals.len()))
}

/// Align curve f2 to curve f1, confining the warp to a Sakoe–Chiba band.
///
/// Identical to [`elastic_align_pair`] but restricts the optimal warping to a
/// diagonal corridor: `|γ(t) − t|` may not exceed `band_frac` of the domain.
/// This bounds the dynamic-programming search to that corridor, giving a large
/// speedup (≈ O(m·band) instead of O(m²)) when the true warp is near-diagonal —
/// at the cost of disallowing warps larger than the band. `band_frac ≤ 0` or
/// `≥ 1` falls back to the full unbanded search.
///
/// Invalid input, including a NaN `band_frac` and a negative `lambda`, gives the NaN results
/// described in [`elastic_align_pair`]; [`try_elastic_align_pair_banded`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::elastic_align_pair_banded;
///
/// let argvals: Vec<f64> = (0..40).map(|i| i as f64 / 39.0).collect();
/// let f1: Vec<f64> = argvals.iter().map(|&t| (t * 6.0).sin()).collect();
/// let f2: Vec<f64> = argvals.iter().map(|&t| ((t + 0.1) * 6.0).sin()).collect();
/// // Allow warps up to 15% of the domain.
/// let result = elastic_align_pair_banded(&f1, &f2, &argvals, 0.0, 0.15);
/// assert_eq!(result.f_aligned.len(), 40);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_align_pair_banded(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
    band_frac: f64,
) -> AlignmentResult {
    if let Some(r) = mismatched_pair_result(f1, f2, argvals) {
        return r;
    }
    try_elastic_align_pair_banded(f1, f2, argvals, lambda, band_frac)
        .unwrap_or_else(|_| nan_pair(argvals.len()))
}

/// Fallible counterpart of [`elastic_align_pair_banded`]: same result on valid input.
///
/// # Errors
/// As [`try_elastic_align_pair`], and [`FdarError::InvalidParameter`] if `band_frac` is NaN.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_align_pair_banded(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
    band_frac: f64,
) -> Result<AlignmentResult, FdarError> {
    validate_pair_inputs(f1, f2, argvals, lambda)?;
    check_band(band_frac)?;
    let q1 = srsf_single(f1, argvals);
    let q2 = srsf_single(f2, argvals);
    let band = band_radius(band_frac, argvals.len());
    Ok(elastic_align_pair_from_srsf(
        f2,
        &q1,
        &q2,
        argvals,
        band,
        &WarpOptimConfig::classic_dp(lambda),
    ))
}

/// NaN-flagged result of the infallible pairwise functions for curves whose
/// length differs from `argvals.len()` (they used to panic deep inside the DP,
/// GH #114): identity warp, all-NaN aligned curve, NaN distance.
pub(super) fn mismatched_pair_result(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
) -> Option<AlignmentResult> {
    let m = argvals.len();
    if f1.len() == m && f2.len() == m {
        return None;
    }
    Some(AlignmentResult {
        gamma: argvals.to_vec(),
        f_aligned: vec![f64::NAN; m],
        distance: f64::NAN,
    })
}

/// [`elastic_align_pair`] with input validation.
///
/// Fallible counterpart of [`elastic_align_pair`]: on valid input it returns
/// exactly the same [`AlignmentResult`] (bit for bit); invalid input is reported
/// as an error instead of a NaN-flagged or silently wrong result.
///
/// # Arguments
/// * `f1` — Target curve (length m), finite
/// * `f2` — Curve to align (length m), finite
/// * `argvals` — Evaluation points (length m ≥ 2), finite and strictly increasing
/// * `lambda` — Penalty weight, finite and `>= 0`
///
/// # Errors
/// * [`FdarError::InvalidDimension`] — `f1` or `f2` does not have
///   `argvals.len()` values, or `m < 2`.
/// * [`FdarError::InvalidParameter`] — `argvals` is not finite or not strictly
///   increasing, `f1` / `f2` contains a non-finite value, or `lambda` is negative
///   or not finite.
///
/// # Examples
/// ```
/// use fdars_core::alignment::{elastic_align_pair, try_elastic_align_pair};
///
/// let t: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let f1: Vec<f64> = t.iter().map(|&s| (s * 6.0).sin()).collect();
/// let f2: Vec<f64> = t.iter().map(|&s| ((s + 0.1) * 6.0).sin()).collect();
/// let r = try_elastic_align_pair(&f1, &f2, &t, 0.0).unwrap();
/// assert_eq!(r, elastic_align_pair(&f1, &f2, &t, 0.0));
///
/// // A curve of the wrong length is an error instead of a NaN-flagged result.
/// assert!(try_elastic_align_pair(&f1[..20], &f2, &t, 0.0).is_err());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_align_pair(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
) -> Result<AlignmentResult, FdarError> {
    validate_pair_inputs(f1, f2, argvals, lambda)?;
    Ok(align_pair_cfg(
        f1,
        f2,
        argvals,
        &WarpOptimConfig::classic_dp(lambda),
    ))
}

/// Compute the elastic distance between two curves.
///
/// This is shorthand for aligning the pair and returning only the distance.
///
/// # Arguments
/// * `f1` — First curve (length m)
/// * `f2` — Second curve (length m)
/// * `argvals` — Evaluation points (length m)
/// * `lambda` — Penalty weight on warp deviation from identity (0.0 = no penalty)
///
/// Input that [`try_elastic_distance`] rejects gives NaN.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::elastic_distance;
///
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let f1: Vec<f64> = argvals.iter().map(|&t| (t * 6.0).sin()).collect();
/// let f2: Vec<f64> = argvals.iter().map(|&t| ((t + 0.1) * 6.0).sin()).collect();
/// let d = elastic_distance(&f1, &f2, &argvals, 0.0);
/// assert!(d >= 0.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_distance(f1: &[f64], f2: &[f64], argvals: &[f64], lambda: f64) -> f64 {
    try_elastic_distance(f1, f2, argvals, lambda).unwrap_or(f64::NAN)
}

/// Fallible counterpart of [`elastic_distance`]: same distance on valid input.
///
/// # Errors
/// As [`try_elastic_align_pair`].
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{elastic_distance, try_elastic_distance};
///
/// let t: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let f1: Vec<f64> = t.iter().map(|&s| (s * 6.0).sin()).collect();
/// let mut f2: Vec<f64> = t.iter().map(|&s| ((s + 0.1) * 6.0).sin()).collect();
/// assert_eq!(
///     try_elastic_distance(&f1, &f2, &t, 0.0).unwrap(),
///     elastic_distance(&f1, &f2, &t, 0.0)
/// );
///
/// f2[3] = f64::NAN;
/// assert!(try_elastic_distance(&f1, &f2, &t, 0.0).is_err());
/// assert!(elastic_distance(&f1, &f2, &t, 0.0).is_nan());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_distance(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
) -> Result<f64, FdarError> {
    try_elastic_align_pair(f1, f2, argvals, lambda).map(|r| r.distance)
}

/// Elastic distance between two curves using a Sakoe–Chiba band.
///
/// Shorthand for [`elastic_align_pair_banded`] returning only the distance.
/// See that function for the meaning of `band_frac`. Input that
/// [`try_elastic_distance_banded`] rejects gives NaN.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_distance_banded(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
    band_frac: f64,
) -> f64 {
    elastic_align_pair_banded(f1, f2, argvals, lambda, band_frac).distance
}

/// Fallible counterpart of [`elastic_distance_banded`]: same distance on valid input.
///
/// # Errors
/// As [`try_elastic_align_pair_banded`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_distance_banded(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
    band_frac: f64,
) -> Result<f64, FdarError> {
    try_elastic_align_pair_banded(f1, f2, argvals, lambda, band_frac).map(|r| r.distance)
}

// ─── Configurable optimiser / in-objective penalty ───────────────────────────

/// Align curve f2 to curve f1 with a selectable warp optimiser and an
/// in-objective warp penalty.
///
/// With [`WarpOptimConfig::default`] (DP, `lambda = 0`) — and more generally
/// with `method = Dp`, `penalty = L2Gam` — this returns exactly
/// [`elastic_align_pair`]`(f1, f2, argvals, cfg.lambda)`. Set
/// `cfg.method = WarpOptimMethod::Rbfgs` for the Riemannian L-BFGS optimiser
/// (smooth warps, typically lower cost than DP's piecewise-linear warp, faster
/// on fine grids), and `cfg.penalty` to put an `l2gam` / `l2psi` / `roughness`
/// / `geodesic` penalty inside the objective (see [`WarpObjectivePenalty`]).
///
/// [`WarpObjectivePenalty`]: super::WarpObjectivePenalty
///
/// # Errors
/// [`FdarError::InvalidDimension`] if `f1`, `f2` and `argvals` differ in length
/// or have fewer than 2 points; [`FdarError::InvalidParameter`] if `argvals` is
/// not strictly increasing, a value is NaN or infinite, or `cfg` is invalid
/// ([`WarpOptimConfig::validate`]).
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{
///     elastic_align_pair, elastic_align_pair_with_config, WarpOptimConfig, WarpOptimMethod,
/// };
///
/// let t: Vec<f64> = (0..60).map(|i| i as f64 / 59.0).collect();
/// let f1: Vec<f64> = t.iter().map(|&s| (-(s - 0.4).powi(2) / 0.01).exp()).collect();
/// let f2: Vec<f64> = t.iter().map(|&s| (-(s - 0.55).powi(2) / 0.01).exp()).collect();
///
/// // Default config == the plain function (fdasrvf 2.6.0 DP), bit-for-bit.
/// let dp = elastic_align_pair_with_config(&f1, &f2, &t, &WarpOptimConfig::default()).unwrap();
/// assert_eq!(dp, elastic_align_pair(&f1, &f2, &t, 0.0));
///
/// // Riemannian L-BFGS warp optimiser.
/// let mut cfg = WarpOptimConfig::default();
/// cfg.method = WarpOptimMethod::Rbfgs;
/// let rb = elastic_align_pair_with_config(&f1, &f2, &t, &cfg).unwrap();
/// assert!(rb.gamma.windows(2).all(|w| w[1] >= w[0]));
/// assert_eq!(rb.gamma[0], 0.0);
/// assert_eq!(rb.gamma[59], 1.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_align_pair_with_config(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    cfg: &WarpOptimConfig,
) -> Result<AlignmentResult, FdarError> {
    check_grid(argvals, f1.len(), "f1")?;
    check_grid(argvals, f2.len(), "f2")?;
    cfg.validate()?;
    check_finite_input(f1, "f1")?;
    check_finite_input(f2, "f2")?;
    Ok(align_pair_cfg(f1, f2, argvals, cfg))
}

/// Elastic distance between two curves under a [`WarpOptimConfig`].
///
/// Shorthand for [`elastic_align_pair_with_config`] returning only the
/// distance; the default config equals [`elastic_distance`].
///
/// # Errors
/// As [`elastic_align_pair_with_config`].
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{elastic_distance_with_config, WarpOptimConfig, WarpOptimMethod};
///
/// let t: Vec<f64> = (0..40).map(|i| i as f64 / 39.0).collect();
/// let f1: Vec<f64> = t.iter().map(|&s| (s * 6.0).sin()).collect();
/// let f2: Vec<f64> = t.iter().map(|&s| ((s + 0.1) * 6.0).sin()).collect();
/// let mut cfg = WarpOptimConfig::default();
/// cfg.method = WarpOptimMethod::Rbfgs;
/// let d = elastic_distance_with_config(&f1, &f2, &t, &cfg).unwrap();
/// assert!(d >= 0.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_distance_with_config(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    cfg: &WarpOptimConfig,
) -> Result<f64, FdarError> {
    elastic_align_pair_with_config(f1, f2, argvals, cfg).map(|r| r.distance)
}

/// Symmetric elastic distance matrix under a [`WarpOptimConfig`].
///
/// The default config equals [`elastic_self_distance_matrix`] bit-for-bit.
///
/// # Errors
/// [`FdarError::InvalidDimension`] / [`FdarError::InvalidParameter`] for a
/// mismatched or non-increasing `argvals`, a NaN or infinite value or an invalid `cfg`.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{
///     elastic_self_distance_matrix_with_config, WarpOptimConfig, WarpOptimMethod,
/// };
/// use fdars_core::matrix::FdMatrix;
///
/// let t: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let mut data = FdMatrix::zeros(3, 30);
/// for i in 0..3 {
///     for j in 0..30 {
///         data[(i, j)] = ((t[j] + 0.05 * i as f64) * 6.0).sin();
///     }
/// }
/// let mut cfg = WarpOptimConfig::default();
/// cfg.method = WarpOptimMethod::Rbfgs;
/// let d = elastic_self_distance_matrix_with_config(&data, &t, &cfg).unwrap();
/// assert_eq!(d.shape(), (3, 3));
/// assert_eq!(d[(0, 1)], d[(1, 0)]);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_self_distance_matrix_with_config(
    data: &FdMatrix,
    argvals: &[f64],
    cfg: &WarpOptimConfig,
) -> Result<FdMatrix, FdarError> {
    check_grid(argvals, data.ncols(), "data")?;
    cfg.validate()?;
    check_finite_input(data.as_slice(), "data")?;
    Ok(self_distance_matrix_impl(data, argvals, None, cfg))
}

/// Elastic distance matrix between two datasets under a [`WarpOptimConfig`].
///
/// The default config equals [`elastic_cross_distance_matrix`] bit-for-bit.
///
/// # Errors
/// As [`elastic_self_distance_matrix_with_config`], for either dataset.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{elastic_cross_distance_matrix_with_config, WarpOptimConfig};
/// use fdars_core::matrix::FdMatrix;
///
/// let t: Vec<f64> = (0..25).map(|i| i as f64 / 24.0).collect();
/// let a = FdMatrix::from_column_major(t.iter().map(|&s| (s * 5.0).sin()).collect(), 1, 25)
///     .unwrap();
/// let b = FdMatrix::from_column_major(t.iter().map(|&s| (s * 5.0).cos()).collect(), 1, 25)
///     .unwrap();
/// let d = elastic_cross_distance_matrix_with_config(&a, &b, &t, &WarpOptimConfig::default())
///     .unwrap();
/// assert_eq!(d.shape(), (1, 1));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_cross_distance_matrix_with_config(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    cfg: &WarpOptimConfig,
) -> Result<FdMatrix, FdarError> {
    check_grid(argvals, data1.ncols(), "data1")?;
    check_grid(argvals, data2.ncols(), "data2")?;
    cfg.validate()?;
    check_finite_input(data1.as_slice(), "data1")?;
    check_finite_input(data2.as_slice(), "data2")?;
    Ok(cross_distance_matrix_impl(data1, data2, argvals, None, cfg))
}

// ─── Internal Helpers with Pre-computed SRSFs ────────────────────────────────

/// [`elastic_align_pair_with_config`] without input validation (`cfg` and
/// the grid already checked by the caller). The plain DP config is
/// identical to [`elastic_align_pair`].
pub(super) fn align_pair_cfg(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    cfg: &WarpOptimConfig,
) -> AlignmentResult {
    let q1 = srsf_single(f1, argvals);
    let q2 = srsf_single(f2, argvals);
    elastic_align_pair_from_srsf(f2, &q1, &q2, argvals, None, cfg)
}

/// Align curve f2 to curve f1 given their pre-computed SRSFs.
///
/// This avoids redundant SRSF computation when calling from distance matrix
/// routines where the same curve's SRSF would otherwise be recomputed for
/// every pair.
fn elastic_align_pair_from_srsf(
    f2: &[f64],
    q1: &[f64],
    q2: &[f64],
    argvals: &[f64],
    band: Option<usize>,
    cfg: &WarpOptimConfig,
) -> AlignmentResult {
    // Find the optimal warping (DP by default)
    let gamma = optimal_warp(q1, q2, argvals, cfg, band);

    // Apply warping to f2
    let f_aligned = reparameterize_curve_unchecked(f2, argvals, &gamma);

    // Compute elastic distance: L2 distance between q1 and aligned q2 SRSF
    let q_aligned = srsf_single(&f_aligned, argvals);

    let weights = fpca_weights(argvals);
    let distance = l2_distance(q1, &q_aligned, &weights);

    AlignmentResult {
        gamma,
        f_aligned,
        distance,
    }
}

/// Compute elastic distance given a raw curve f2, pre-computed SRSFs q1, q2, and
/// pre-computed Simpson integration `weights`.
///
/// The raw f2 is needed to reparameterize before computing the aligned SRSF.
/// `weights` depends only on `argvals`, so the distance-matrix callers compute
/// it once rather than on every one of the O(n²) pairs.
fn elastic_distance_from_srsf(
    f2: &[f64],
    q1: &[f64],
    q2: &[f64],
    argvals: &[f64],
    weights: &[f64],
    band: Option<usize>,
    cfg: &WarpOptimConfig,
) -> f64 {
    let gamma = optimal_warp(q1, q2, argvals, cfg, band);
    let f_aligned = reparameterize_curve_unchecked(f2, argvals, &gamma);
    let q_aligned = srsf_single(&f_aligned, argvals);
    l2_distance(q1, &q_aligned, weights)
}

// ─── Distance Matrices ──────────────────────────────────────────────────────

/// Compute the symmetric elastic distance matrix for a set of curves.
///
/// Pre-computes SRSF transforms for all curves once (O(n)) instead of
/// recomputing each curve's SRSF for every pair (O(n²)).
///
/// Uses upper-triangle computation with parallelism, following the
/// `self_distance_matrix` pattern from `metric.rs`.
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m)
/// * `lambda` — Penalty weight on warp deviation from identity (0.0 = no penalty)
///
/// # Returns
/// Symmetric n × n distance matrix.
///
/// A NaN or infinite value in a curve makes the distances of this curve NaN; a grid that is not
/// finite and strictly increasing with one point per column (at least 2), a negative `lambda` or a
/// NaN band make every distance NaN. [`try_elastic_self_distance_matrix`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::elastic_self_distance_matrix;
/// use fdars_core::FdMatrix;
///
/// // The lines t, 4t and 9t have the SRSFs 1, 2 and 3.
/// let t: Vec<f64> = (0..51).map(|j| j as f64 / 50.0).collect();
/// let values = t.iter().flat_map(|&t| [t, 4.0 * t, 9.0 * t]).collect();
/// let data = FdMatrix::from_column_major(values, 3, 51).unwrap();
/// let d = elastic_self_distance_matrix(&data, &t, 0.0);
/// assert!((d[(0, 1)] - 1.0).abs() < 1e-6 && (d[(0, 2)] - 2.0).abs() < 1e-6);
/// assert_eq!(d[(2, 0)], d[(0, 2)]);
/// assert_eq!(d[(1, 1)], 0.0);
/// ```
pub fn elastic_self_distance_matrix(data: &FdMatrix, argvals: &[f64], lambda: f64) -> FdMatrix {
    elastic_self_distance_matrix_with_band(data, argvals, lambda, None)
}

/// Fallible counterpart of [`elastic_self_distance_matrix`]: same distances on valid input.
///
/// # Errors
/// * [`FdarError::InvalidDimension`] if `argvals` has not one value per column or there are fewer
///   than 2 evaluation points.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is not strictly
///   increasing, or `lambda` is negative.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{elastic_self_distance_matrix, try_elastic_self_distance_matrix};
/// use fdars_core::matrix::FdMatrix;
///
/// let t: Vec<f64> = (0..15).map(|i| i as f64 / 14.0).collect();
/// let mut data = FdMatrix::zeros(3, 15);
/// for i in 0..3 {
///     for j in 0..15 {
///         data[(i, j)] = ((t[j] + 0.05 * i as f64) * 6.0).sin();
///     }
/// }
/// let d = try_elastic_self_distance_matrix(&data, &t, 0.0).unwrap();
/// assert_eq!(d, elastic_self_distance_matrix(&data, &t, 0.0));
///
/// // Only the distances of the curve with the NaN are unknown.
/// data[(2, 4)] = f64::NAN;
/// assert!(try_elastic_self_distance_matrix(&data, &t, 0.0).is_err());
/// let e = elastic_self_distance_matrix(&data, &t, 0.0);
/// assert_eq!(e[(0, 1)], d[(0, 1)]);
/// assert!(e[(0, 2)].is_nan() && e[(2, 2)].is_nan());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_self_distance_matrix(
    data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
) -> Result<FdMatrix, FdarError> {
    try_elastic_self_distance_matrix_with_band(data, argvals, lambda, None)
}

/// Symmetric elastic distance matrix using a Sakoe–Chiba band (see
/// [`elastic_align_pair_banded`] for `band_frac`).
///
/// Because the band bounds every pairwise alignment to a diagonal corridor,
/// this is the fastest way to build an elastic distance matrix over many curves
/// when warps are moderate — the O(n²) pairs each drop from O(m²) to O(m·band).
///
/// A NaN or infinite value in a curve makes the distances of this curve NaN; a grid that is not
/// finite and strictly increasing with one point per column (at least 2), a negative `lambda` or a
/// NaN band make every distance NaN. [`try_elastic_self_distance_matrix_banded`] returns an error instead.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_self_distance_matrix_banded(
    data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: f64,
) -> FdMatrix {
    elastic_self_distance_matrix_with_band(data, argvals, lambda, Some(band_frac))
}

/// Fallible counterpart of [`elastic_self_distance_matrix_banded`]: same distances on valid input.
///
/// # Errors
/// As [`try_elastic_self_distance_matrix`], and [`FdarError::InvalidParameter`] if `band_frac` is
/// NaN.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_self_distance_matrix_banded(
    data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: f64,
) -> Result<FdMatrix, FdarError> {
    try_elastic_self_distance_matrix_with_band(data, argvals, lambda, Some(band_frac))
}

/// Symmetric elastic distance matrix with an opt-in Sakoe–Chiba band.
///
/// This is the ergonomic opt-in variant of [`elastic_self_distance_matrix`]. Pass
/// `band_frac` to choose between the exact or banded DP path:
///
/// - `None` (default): exact unbanded computation, **identical** to
///   [`elastic_self_distance_matrix`].
/// - `Some(0.0)`: treated as exact/unbanded (equivalent to `None`), because
///   `band_radius(0.0, m)` returns `None`.
/// - `Some(0.1)`: banded path — typically **4–6× faster** with a small
///   band-approximation error. `band_frac` is a Sakoe–Chiba band width expressed
///   as a fraction of M (the number of evaluation points).
/// - `Some(0.99)`: near-full band; produces output within `1e-12` of the unbanded
///   result whenever `ceil(band_frac * m) >= m - 1` (for `band_frac = 0.99`,
///   that means `m < 200`). For `m >= 200`, use `None` for exact results.
///
/// Existing callers of [`elastic_self_distance_matrix`] are unaffected.
///
/// A NaN or infinite value in a curve makes the distances of this curve NaN; a grid that is not
/// finite and strictly increasing with one point per column (at least 2), a negative `lambda` or a
/// NaN band make every distance NaN. [`try_elastic_self_distance_matrix_with_band`] returns an error instead.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_self_distance_matrix_with_band(
    data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: Option<f64>,
) -> FdMatrix {
    let params = check_matrix_params(argvals, data.ncols(), lambda, band_frac);
    Distances::within(data, params).matrix(|| self_matrix_classic(data, argvals, lambda, band_frac))
}

/// Fallible counterpart of [`elastic_self_distance_matrix_with_band`]: same distances on valid
/// input.
///
/// # Errors
/// As [`try_elastic_self_distance_matrix_banded`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_self_distance_matrix_with_band(
    data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: Option<f64>,
) -> Result<FdMatrix, FdarError> {
    let params = check_matrix_params(argvals, data.ncols(), lambda, band_frac);
    Distances::within(data, params).try_matrix("elastic_self_distance_matrix", || {
        self_matrix_classic(data, argvals, lambda, band_frac)
    })
}

fn self_matrix_classic(
    data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: Option<f64>,
) -> FdMatrix {
    let band = band_frac.and_then(|f| band_radius(f, argvals.len()));
    self_distance_matrix_impl(data, argvals, band, &WarpOptimConfig::classic_dp(lambda))
}

fn self_distance_matrix_impl(
    data: &FdMatrix,
    argvals: &[f64],
    band: Option<usize>,
    cfg: &WarpOptimConfig,
) -> FdMatrix {
    let n = data.nrows();

    // Pre-compute all SRSF transforms and the integration weights once
    let srsfs = srsf_transform(data, argvals);
    let weights = fpca_weights(argvals);

    let upper_vals: Vec<f64> = iter_maybe_parallel!(0..n)
        .flat_map(|i| {
            let qi = srsfs.row(i);
            ((i + 1)..n)
                .map(|j| {
                    let fj = data.row(j);
                    let qj = srsfs.row(j);
                    elastic_distance_from_srsf(&fj, &qi, &qj, argvals, &weights, band, cfg)
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut dist = FdMatrix::zeros(n, n);
    let mut idx = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            let d = upper_vals[idx];
            dist[(i, j)] = d;
            dist[(j, i)] = d;
            idx += 1;
        }
    }
    dist
}

/// Compute the elastic distance matrix between two sets of curves.
///
/// Pre-computes SRSF transforms for both datasets once instead of
/// recomputing each curve's SRSF for every pair.
///
/// # Arguments
/// * `data1` — First dataset (n1 × m)
/// * `data2` — Second dataset (n2 × m)
/// * `argvals` — Evaluation points (length m)
/// * `lambda` — Penalty weight on warp deviation from identity (0.0 = no penalty)
///
/// # Returns
/// n1 × n2 distance matrix.
///
/// A NaN or infinite value in a curve makes the distances of this curve NaN; a grid that is not
/// finite and strictly increasing with one point per column (at least 2), a negative `lambda` or a
/// NaN band make every distance NaN. [`try_elastic_cross_distance_matrix`] returns an error instead.
pub fn elastic_cross_distance_matrix(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
) -> FdMatrix {
    elastic_cross_distance_matrix_with_band(data1, data2, argvals, lambda, None)
}

/// Fallible counterpart of [`elastic_cross_distance_matrix`]: same distances on valid input.
///
/// # Errors
/// As [`try_elastic_self_distance_matrix`], and [`FdarError::InvalidDimension`] if the sets have
/// different numbers of evaluation points.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_cross_distance_matrix(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
) -> Result<FdMatrix, FdarError> {
    try_elastic_cross_distance_matrix_with_band(data1, data2, argvals, lambda, None)
}

/// Elastic distance matrix between two datasets using a Sakoe–Chiba band (see
/// [`elastic_align_pair_banded`] for `band_frac`).
///
/// A NaN or infinite value in a curve makes the distances of this curve NaN; a grid that is not
/// finite and strictly increasing with one point per column (at least 2), a negative `lambda` or a
/// NaN band make every distance NaN. [`try_elastic_cross_distance_matrix_banded`] returns an error instead.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_cross_distance_matrix_banded(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: f64,
) -> FdMatrix {
    elastic_cross_distance_matrix_with_band(data1, data2, argvals, lambda, Some(band_frac))
}

/// Fallible counterpart of [`elastic_cross_distance_matrix_banded`]: same distances on valid
/// input.
///
/// # Errors
/// As [`try_elastic_cross_distance_matrix`], and [`FdarError::InvalidParameter`] if `band_frac` is
/// NaN.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_cross_distance_matrix_banded(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: f64,
) -> Result<FdMatrix, FdarError> {
    try_elastic_cross_distance_matrix_with_band(data1, data2, argvals, lambda, Some(band_frac))
}

/// Elastic distance matrix between two datasets with an opt-in Sakoe–Chiba band.
///
/// This is the ergonomic opt-in variant of [`elastic_cross_distance_matrix`]. Pass
/// `band_frac` to choose between the exact or banded DP path:
///
/// - `None` (default): exact unbanded computation, **identical** to
///   [`elastic_cross_distance_matrix`].
/// - `Some(0.0)`: treated as exact/unbanded (equivalent to `None`), because
///   `band_radius(0.0, m)` returns `None`.
/// - `Some(0.1)`: banded path — typically **4–6× faster** with a small
///   band-approximation error. `band_frac` is a Sakoe–Chiba band width expressed
///   as a fraction of M (the number of evaluation points).
/// - `Some(0.99)`: near-full band; produces output within `1e-12` of the unbanded
///   result whenever `ceil(band_frac * m) >= m - 1` (for `band_frac = 0.99`,
///   that means `m < 200`). For `m >= 200`, use `None` for exact results.
///
/// Existing callers of [`elastic_cross_distance_matrix`] are unaffected.
///
/// A NaN or infinite value in a curve makes the distances of this curve NaN; a grid that is not
/// finite and strictly increasing with one point per column (at least 2), a negative `lambda` or a
/// NaN band make every distance NaN. [`try_elastic_cross_distance_matrix_with_band`] returns an error instead.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_cross_distance_matrix_with_band(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: Option<f64>,
) -> FdMatrix {
    if data1.nrows() == 0 || data2.nrows() == 0 {
        return FdMatrix::zeros(data1.nrows(), data2.nrows());
    }
    let params = check_matrix_params(argvals, data1.ncols(), lambda, band_frac);
    Distances::between_aligned(data1, data2, params)
        .matrix(|| cross_matrix_classic(data1, data2, argvals, lambda, band_frac))
}

/// Fallible counterpart of [`elastic_cross_distance_matrix_with_band`]: same distances on valid
/// input.
///
/// # Errors
/// As [`try_elastic_cross_distance_matrix_banded`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_cross_distance_matrix_with_band(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: Option<f64>,
) -> Result<FdMatrix, FdarError> {
    let params = check_matrix_params(argvals, data1.ncols(), lambda, band_frac);
    Distances::between_aligned(data1, data2, params)
        .try_matrix("elastic_cross_distance_matrix", || {
            cross_matrix_classic(data1, data2, argvals, lambda, band_frac)
        })
}

fn cross_matrix_classic(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
    band_frac: Option<f64>,
) -> FdMatrix {
    let band = band_frac.and_then(|f| band_radius(f, argvals.len()));
    cross_distance_matrix_impl(
        data1,
        data2,
        argvals,
        band,
        &WarpOptimConfig::classic_dp(lambda),
    )
}

fn cross_distance_matrix_impl(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    band: Option<usize>,
    cfg: &WarpOptimConfig,
) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();

    // Pre-compute all SRSF transforms and the integration weights once
    let srsfs1 = srsf_transform(data1, argvals);
    let srsfs2 = srsf_transform(data2, argvals);
    let weights = fpca_weights(argvals);

    let vals: Vec<f64> = iter_maybe_parallel!(0..n1)
        .flat_map(|i| {
            let qi = srsfs1.row(i);
            (0..n2)
                .map(|j| {
                    let fj = data2.row(j);
                    let qj = srsfs2.row(j);
                    elastic_distance_from_srsf(&fj, &qi, &qj, argvals, &weights, band, cfg)
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut dist = FdMatrix::zeros(n1, n2);
    for i in 0..n1 {
        for j in 0..n2 {
            dist[(i, j)] = vals[i * n2 + j];
        }
    }
    dist
}

/// Compute the amplitude distance between two curves (= elastic distance after alignment).
///
/// Input that [`try_amplitude_distance`] rejects gives NaN.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::amplitude_distance;
///
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let bump = |c: f64| -> Vec<f64> { t.iter().map(|t| (-((t - c) / 0.1).powi(2)).exp()).collect() };
/// let higher: Vec<f64> = bump(0.4).iter().map(|f| 4.0 * f).collect();
/// // A shifted peak has the same amplitude, one that is 4 times as high has not.
/// let shifted = amplitude_distance(&bump(0.4), &bump(0.5), &t, 0.0);
/// let scaled = amplitude_distance(&bump(0.4), &higher, &t, 0.0);
/// assert!(shifted < 0.15);
/// // The SRSF is twice as large, so the distance is its norm, the root of the total variation 2.
/// assert!((scaled - 2.0_f64.sqrt()).abs() < 0.02);
/// ```
pub fn amplitude_distance(f1: &[f64], f2: &[f64], argvals: &[f64], lambda: f64) -> f64 {
    elastic_distance(f1, f2, argvals, lambda)
}

/// Fallible counterpart of [`amplitude_distance`]: same distance on valid input.
///
/// # Errors
/// As [`try_elastic_align_pair`].
pub fn try_amplitude_distance(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
) -> Result<f64, FdarError> {
    try_elastic_distance(f1, f2, argvals, lambda)
}

/// Compute the phase distance between two curves (geodesic distance of optimal warp from identity).
///
/// Input that [`try_phase_distance_pair`] rejects gives NaN.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::phase_distance_pair;
///
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// // Another height is no phase.
/// let f: Vec<f64> = t.iter().map(|t| (6.0 * t).sin()).collect();
/// let higher: Vec<f64> = f.iter().map(|f| 4.0 * f).collect();
/// assert!(phase_distance_pair(&f, &higher, &t, 0.0) < 1e-6);
/// // Another position of a peak is.
/// let bump = |c: f64| -> Vec<f64> { t.iter().map(|t| (-((t - c) / 0.1).powi(2)).exp()).collect() };
/// let near = phase_distance_pair(&bump(0.4), &bump(0.45), &t, 0.0);
/// let far = phase_distance_pair(&bump(0.4), &bump(0.6), &t, 0.0);
/// assert!(0.05 < near && near < far);
/// ```
pub fn phase_distance_pair(f1: &[f64], f2: &[f64], argvals: &[f64], lambda: f64) -> f64 {
    try_phase_distance_pair(f1, f2, argvals, lambda).unwrap_or(f64::NAN)
}

/// Fallible counterpart of [`phase_distance_pair`]: same distance on valid input.
///
/// # Errors
/// As [`try_elastic_align_pair`].
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{phase_distance_pair, try_phase_distance_pair};
///
/// let t: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let f1: Vec<f64> = t.iter().map(|&s| (s * 6.0).sin()).collect();
/// let f2: Vec<f64> = t.iter().map(|&s| ((s + 0.1) * 6.0).sin()).collect();
/// assert!(try_phase_distance_pair(&f1, &f2, &t, 0.0).unwrap() > 0.0);
///
/// // Curves of different lengths have no phase distance.
/// assert!(try_phase_distance_pair(&f1, &f2[..19], &t, 0.0).is_err());
/// assert!(phase_distance_pair(&f1, &f2[..19], &t, 0.0).is_nan());
/// ```
pub fn try_phase_distance_pair(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
) -> Result<f64, FdarError> {
    validate_pair_inputs(f1, f2, argvals, lambda)?;
    Ok(phase_distance_unchecked(f1, f2, argvals, lambda))
}

fn phase_distance_unchecked(f1: &[f64], f2: &[f64], argvals: &[f64], lambda: f64) -> f64 {
    let alignment = align_pair_cfg(f1, f2, argvals, &WarpOptimConfig::classic_dp(lambda));
    crate::warping::phase_distance_unchecked(&alignment.gamma, argvals)
}

/// Compute the symmetric phase distance matrix for a set of curves.
///
/// A NaN or infinite value in a curve makes the distances of this curve NaN; a grid that is not
/// finite and strictly increasing with one point per column (at least 2), a negative `lambda` or a
/// NaN band make every distance NaN. [`try_phase_self_distance_matrix`] returns an error instead.
pub fn phase_self_distance_matrix(data: &FdMatrix, argvals: &[f64], lambda: f64) -> FdMatrix {
    let params = check_matrix_params(argvals, data.ncols(), lambda, None);
    Distances::within(data, params).matrix(|| phase_matrix_unchecked(data, argvals, lambda))
}

/// Fallible counterpart of [`phase_self_distance_matrix`]: same distances on valid input.
///
/// # Errors
/// As [`try_elastic_self_distance_matrix`].
pub fn try_phase_self_distance_matrix(
    data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
) -> Result<FdMatrix, FdarError> {
    let params = check_matrix_params(argvals, data.ncols(), lambda, None);
    Distances::within(data, params).try_matrix("phase_self_distance_matrix", || {
        phase_matrix_unchecked(data, argvals, lambda)
    })
}

fn phase_matrix_unchecked(data: &FdMatrix, argvals: &[f64], lambda: f64) -> FdMatrix {
    let n = data.nrows();

    let upper_vals: Vec<f64> = iter_maybe_parallel!(0..n)
        .flat_map(|i| {
            let fi = data.row(i);
            ((i + 1)..n)
                .map(|j| {
                    let fj = data.row(j);
                    phase_distance_unchecked(&fi, &fj, argvals, lambda)
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut dist = FdMatrix::zeros(n, n);
    let mut idx = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            let d = upper_vals[idx];
            dist[(i, j)] = d;
            dist[(j, i)] = d;
            idx += 1;
        }
    }
    dist
}

/// Compute the symmetric amplitude distance matrix (= elastic self distance matrix).
///
/// Invalid input gives NaN as in [`elastic_self_distance_matrix`];
/// [`try_amplitude_self_distance_matrix`] returns an error instead.
pub fn amplitude_self_distance_matrix(data: &FdMatrix, argvals: &[f64], lambda: f64) -> FdMatrix {
    elastic_self_distance_matrix(data, argvals, lambda)
}

/// Fallible counterpart of [`amplitude_self_distance_matrix`]: same distances on valid input.
///
/// # Errors
/// As [`try_elastic_self_distance_matrix`].
pub fn try_amplitude_self_distance_matrix(
    data: &FdMatrix,
    argvals: &[f64],
    lambda: f64,
) -> Result<FdMatrix, FdarError> {
    try_elastic_self_distance_matrix(data, argvals, lambda)
}

// ─── Higher-Order Warp Penalties ─────────────────────────────────────────────

/// Penalty type for alignment regularization.
///
/// Controls how the warping function is penalized during alignment.
/// `FirstOrder` uses the standard DP penalty on slope deviation.
/// `SecondOrder` and `Combined` first run standard DP alignment, then
/// apply iterative Tikhonov smoothing to reduce warp curvature.
///
/// **Deprecated in favour of in-objective penalties (documentation only; the
/// behaviour is unchanged).** The post-hoc Tikhonov smoothing of `SecondOrder`
/// / `Combined` does not minimise any alignment objective — it smooths the DP
/// warp after the fact, so the curvature penalty never trades off against the
/// alignment cost. Prefer [`elastic_align_pair_with_config`] with
/// `method = WarpOptimMethod::Rbfgs` and `penalty =
/// WarpObjectivePenalty::Roughness` (`∫ γ̈²` inside the objective, fdasrvf/fdasrsf
/// `penalty = "roughness"`), or `L2Gam` / `L2Psi` inside the DP.
///
/// [`elastic_align_pair_with_config`]: super::elastic_align_pair_with_config
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum WarpPenaltyType {
    /// Standard first-order penalty: lambda * (gamma' - 1)^2 * dt.
    #[default]
    FirstOrder,
    /// Second-order (curvature) penalty: standard DP + iterative curvature smoothing.
    SecondOrder,
    /// Combined first- and second-order: DP alignment + curvature smoothing
    /// weighted by `second_order_weight`.
    Combined {
        /// Relative weight of the curvature smoothing step (> 0).
        second_order_weight: f64,
    },
}

/// Number of Tikhonov smoothing iterations for second-order penalty.
const TIKHONOV_ITERS: usize = 8;

/// Apply Tikhonov curvature smoothing to a warping function.
///
/// Iteratively smooths toward the identity warp using Laplacian smoothing,
/// which reduces high-frequency curvature while preserving monotonicity
/// and boundary conditions. The smoothing weight `alpha` (clamped to [0,1])
/// controls how much each iteration pulls interior points toward the
/// midpoint of their neighbors.
fn tikhonov_smooth_gamma(gamma: &[f64], argvals: &[f64], alpha: f64, n_iter: usize) -> Vec<f64> {
    let m = gamma.len();
    if m < 3 || alpha <= 0.0 {
        return gamma.to_vec();
    }

    // Clamp effective weight to a stable range.
    let w = alpha.min(0.5);

    let mut gam = gamma.to_vec();

    for _ in 0..n_iter {
        let prev = gam.clone();

        // Laplacian smoothing: move each interior point toward the
        // midpoint of its neighbors, weighted by w.
        for j in 1..m - 1 {
            let mid = (prev[j - 1] + prev[j + 1]) / 2.0;
            gam[j] = prev[j] + w * (mid - prev[j]);
        }

        // Enforce boundary conditions.
        gam[0] = argvals[0];
        gam[m - 1] = argvals[m - 1];

        // Enforce monotonicity.
        crate::warping::normalize_warp(&mut gam, argvals);
    }

    gam
}

/// Align two curves with a configurable penalty type.
///
/// For [`WarpPenaltyType::FirstOrder`], this delegates directly to
/// [`elastic_align_pair`]. For [`WarpPenaltyType::SecondOrder`] and
/// [`WarpPenaltyType::Combined`], runs the standard DP alignment first,
/// then applies iterative Tikhonov smoothing to the warping function to
/// reduce curvature (gamma'') while preserving alignment quality.
///
/// **Deprecated (documentation only):** the post-hoc smoothing path is kept
/// for compatibility and is numerically unchanged, but new code should put the
/// curvature penalty inside the objective with
/// [`elastic_align_pair_with_config`] (`WarpOptimMethod::Rbfgs` +
/// `WarpObjectivePenalty::Roughness`); see [`WarpPenaltyType`].
///
/// Invalid input, including a `second_order_weight` that is negative or not
/// finite, gives the NaN results described in [`elastic_align_pair`]. Prefer
/// [`try_elastic_align_pair_penalized`], which returns a contextual
/// [`FdarError`] instead and gives the same result on valid input; it is the
/// candidate to replace this function at 1.0.
///
/// # Arguments
/// * `f1` — Target curve (length m)
/// * `f2` — Curve to align (length m)
/// * `argvals` — Evaluation points (length m)
/// * `lambda` — First-order penalty weight (passed to DP alignment)
/// * `penalty_type` — Which penalty type to apply
///
/// # Returns
/// [`AlignmentResult`] with warping function, aligned curve, and elastic distance.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{elastic_align_pair_penalized, WarpPenaltyType};
///
/// let argvals: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let f1: Vec<f64> = argvals.iter().map(|&t| (t * 6.0).sin()).collect();
/// let f2: Vec<f64> = argvals.iter().map(|&t| ((t + 0.1) * 6.0).sin()).collect();
///
/// // Standard first-order
/// let r1 = elastic_align_pair_penalized(&f1, &f2, &argvals, 0.0, WarpPenaltyType::FirstOrder);
/// assert!(r1.distance >= 0.0);
///
/// // Second-order smoothing
/// let r2 = elastic_align_pair_penalized(&f1, &f2, &argvals, 0.0, WarpPenaltyType::SecondOrder);
/// assert!(r2.distance >= 0.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_align_pair_penalized(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
    penalty_type: WarpPenaltyType,
) -> AlignmentResult {
    if let Some(r) = mismatched_pair_result(f1, f2, argvals) {
        return r;
    }
    try_elastic_align_pair_penalized(f1, f2, argvals, lambda, penalty_type)
        .unwrap_or_else(|_| nan_pair(argvals.len()))
}

/// [`elastic_align_pair_penalized`] without input validation.
fn align_pair_penalized(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
    penalty_type: WarpPenaltyType,
) -> AlignmentResult {
    // Step 1: Run standard first-order DP alignment.
    let initial = align_pair_cfg(f1, f2, argvals, &WarpOptimConfig::classic_dp(lambda));

    let smoothing_alpha = match penalty_type {
        WarpPenaltyType::FirstOrder => return initial,
        WarpPenaltyType::SecondOrder => lambda.max(0.01),
        WarpPenaltyType::Combined {
            second_order_weight,
        } => second_order_weight.max(1e-6),
    };

    // Step 2: Apply Tikhonov curvature smoothing to the warping function.
    let gamma_smooth =
        tikhonov_smooth_gamma(&initial.gamma, argvals, smoothing_alpha, TIKHONOV_ITERS);

    // Step 3: Recompute aligned curve and distance with smoothed gamma.
    let f_aligned = reparameterize_curve_unchecked(f2, argvals, &gamma_smooth);
    let q1 = srsf_single(f1, argvals);
    let q_aligned = srsf_single(&f_aligned, argvals);
    let weights = fpca_weights(argvals);
    let distance = l2_distance(&q1, &q_aligned, &weights);

    AlignmentResult {
        gamma: gamma_smooth,
        f_aligned,
        distance,
    }
}

/// [`elastic_align_pair_penalized`] with input validation.
///
/// Fallible counterpart of [`elastic_align_pair_penalized`]: on valid input
/// it returns exactly the same [`AlignmentResult`] (bit for bit); invalid
/// input is reported as an error instead of producing a silently wrong or
/// non-finite result. It is the candidate to replace
/// [`elastic_align_pair_penalized`] at 1.0 (new code should rather put the
/// curvature penalty into the objective, see [`elastic_align_pair_penalized`]).
///
/// The smoothing weights keep the documented floors of
/// [`elastic_align_pair_penalized`]: [`WarpPenaltyType::SecondOrder`] smooths
/// with weight `max(lambda, 0.01)`, [`WarpPenaltyType::Combined`] with
/// `max(second_order_weight, 1e-6)`, and the effective per-iteration weight is
/// capped at `0.5`.
///
/// # Arguments
/// * `f1` — Target curve (length m), finite
/// * `f2` — Curve to align (length m), finite
/// * `argvals` — Evaluation points (length m ≥ 2), finite and strictly increasing
/// * `lambda` — First-order penalty weight, finite and `>= 0`
/// * `penalty_type` — Which penalty type to apply; `second_order_weight` of
///   [`WarpPenaltyType::Combined`] must be finite and `>= 0`
///
/// # Errors
/// * [`FdarError::InvalidDimension`] — `f1` or `f2` does not have
///   `argvals.len()` values, or `m < 2`.
/// * [`FdarError::InvalidParameter`] — `argvals` is not finite or not strictly
///   increasing, `f1` / `f2` contains a non-finite value (message names the
///   index), `lambda` is negative or not finite, or `second_order_weight` is
///   negative or not finite.
///
/// # Examples
/// ```
/// use fdars_core::alignment::{
///     elastic_align_pair_penalized, try_elastic_align_pair_penalized, WarpPenaltyType,
/// };
///
/// let t: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let f1: Vec<f64> = t.iter().map(|&s| (s * 6.0).sin()).collect();
/// let f2: Vec<f64> = t.iter().map(|&s| ((s + 0.1) * 6.0).sin()).collect();
/// let kind = WarpPenaltyType::SecondOrder;
/// let r = try_elastic_align_pair_penalized(&f1, &f2, &t, 0.1, kind).unwrap();
/// assert_eq!(r, elastic_align_pair_penalized(&f1, &f2, &t, 0.1, kind));
///
/// // A curve of the wrong length is an error instead of a silent misalignment.
/// assert!(try_elastic_align_pair_penalized(&f1[..29], &f2, &t, 0.1, kind).is_err());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_align_pair_penalized(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
    penalty_type: WarpPenaltyType,
) -> Result<AlignmentResult, FdarError> {
    validate_pair_inputs(f1, f2, argvals, lambda)?;
    if let WarpPenaltyType::Combined {
        second_order_weight,
    } = penalty_type
    {
        if !second_order_weight.is_finite() || second_order_weight < 0.0 {
            return Err(FdarError::InvalidParameter {
                parameter: "second_order_weight",
                message: format!("must be finite and >= 0, got {second_order_weight}"),
            });
        }
    }
    Ok(align_pair_penalized(f1, f2, argvals, lambda, penalty_type))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform_grid(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 / (n - 1) as f64).collect()
    }

    #[test]
    fn penalized_first_order_matches_standard() {
        let argvals = uniform_grid(30);
        let f1: Vec<f64> = argvals.iter().map(|&t| (t * 6.0).sin()).collect();
        let f2: Vec<f64> = argvals.iter().map(|&t| ((t + 0.1) * 6.0).sin()).collect();

        let standard = elastic_align_pair(&f1, &f2, &argvals, 0.0);
        let penalized =
            elastic_align_pair_penalized(&f1, &f2, &argvals, 0.0, WarpPenaltyType::FirstOrder);

        assert_eq!(standard.gamma, penalized.gamma);
        assert_eq!(standard.f_aligned, penalized.f_aligned);
        assert!((standard.distance - penalized.distance).abs() < 1e-12);
    }

    #[test]
    fn second_order_produces_valid_warp() {
        let argvals = uniform_grid(30);
        let f1: Vec<f64> = argvals.iter().map(|&t| (t * 6.0).sin()).collect();
        let f2: Vec<f64> = argvals.iter().map(|&t| ((t + 0.15) * 6.0).sin()).collect();

        let result =
            elastic_align_pair_penalized(&f1, &f2, &argvals, 0.1, WarpPenaltyType::SecondOrder);

        let m = argvals.len();
        assert_eq!(result.gamma.len(), m);
        assert_eq!(result.f_aligned.len(), m);
        assert!(result.distance >= 0.0);

        // Warp should be monotone non-decreasing.
        for j in 1..m {
            assert!(
                result.gamma[j] >= result.gamma[j - 1] - 1e-12,
                "gamma should be monotone at j={j}"
            );
        }

        // Boundary conditions.
        assert!((result.gamma[0] - argvals[0]).abs() < 1e-12);
        assert!((result.gamma[m - 1] - argvals[m - 1]).abs() < 1e-12);
    }

    #[test]
    fn combined_penalty_produces_valid_warp() {
        let argvals = uniform_grid(25);
        let f1: Vec<f64> = argvals.iter().map(|&t| (t * 4.0).sin()).collect();
        let f2: Vec<f64> = argvals.iter().map(|&t| ((t + 0.1) * 4.0).sin()).collect();

        let result = elastic_align_pair_penalized(
            &f1,
            &f2,
            &argvals,
            0.05,
            WarpPenaltyType::Combined {
                second_order_weight: 0.1,
            },
        );

        let m = argvals.len();
        assert_eq!(result.gamma.len(), m);
        assert!(result.distance >= 0.0);

        // Monotonicity.
        for j in 1..m {
            assert!(
                result.gamma[j] >= result.gamma[j - 1] - 1e-12,
                "gamma should be monotone at j={j}"
            );
        }
    }

    #[test]
    fn second_order_smoother_curvature() {
        let argvals = uniform_grid(40);
        let f1: Vec<f64> = argvals.iter().map(|&t| (t * 8.0).sin()).collect();
        let f2: Vec<f64> = argvals.iter().map(|&t| ((t + 0.2) * 8.0).sin()).collect();

        let first_order = elastic_align_pair(&f1, &f2, &argvals, 0.0);
        let second_order =
            elastic_align_pair_penalized(&f1, &f2, &argvals, 0.0, WarpPenaltyType::SecondOrder);

        // Compute bending energy (sum of squared second derivative).
        let bending = |g: &[f64]| -> f64 {
            let m = g.len();
            let mut energy = 0.0;
            for j in 1..m - 1 {
                let dt = argvals[j + 1] - argvals[j - 1];
                if dt > 0.0 {
                    let d2 = (g[j + 1] - 2.0 * g[j] + g[j - 1]) / (dt / 2.0).powi(2);
                    energy += d2 * d2 * dt / 2.0;
                }
            }
            energy
        };

        let be_first = bending(&first_order.gamma);
        let be_second = bending(&second_order.gamma);

        // Second-order penalty should reduce bending energy (or at least not
        // increase it much if the first-order warp is already smooth).
        assert!(
            be_second <= be_first + 1e-6,
            "second-order should reduce bending: first={be_first:.4}, second={be_second:.4}"
        );
    }

    #[test]
    fn warp_penalty_type_default_is_first_order() {
        let penalty: WarpPenaltyType = WarpPenaltyType::default();
        assert_eq!(penalty, WarpPenaltyType::FirstOrder);
    }
}
