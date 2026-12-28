//! Alignment for periodic/closed curves where the starting point can shift.
//!
//! Closed curves have a natural ambiguity in the choice of starting point.
//! These functions optimize over circular rotations of the parameterization
//! in addition to the standard elastic warping.
//!
//! The curve is rotated by whole grid points. On an uneven grid a rotation also changes the spacing
//! that a sample sees, and `gamma` contains the compensating change of parameter.
//!
//! The samples are one period. Whether the first point is repeated at the end is detected, see [`ClosedEndPoint`].

use super::checks::{check_alignment_grid, check_curve_set};
use super::dp_alignment_core;
use super::optim::{check_grid, optimal_warp, WarpOptimConfig};
use super::pairwise::{elastic_align_pair, elastic_align_pair_with_config};
use super::periodic_refine::{grid_golden_offset_search, periodic_spline_shift};
use super::srsf::{reparameterize_curve_unchecked, srsf_single};
use crate::error::FdarError;
use crate::grid::fpca_weights;
use crate::helpers::l2_distance;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::utility::check_not_negative;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// ─── Types ──────────────────────────────────────────────────────────────────

/// Result of aligning one closed curve to another.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ClosedAlignmentResult {
    /// Warping function on the domain.
    pub gamma: Vec<f64>,
    /// The aligned (reparameterized and rotated) curve.
    pub f_aligned: Vec<f64>,
    /// Elastic distance after alignment.
    pub distance: f64,
    /// Optimal circular shift index for the source curve.
    pub optimal_rotation: usize,
    /// Fractional circular-shift offset (samples, in `(−1, 1)`) added to
    /// `optimal_rotation` by [`ClosedAlignConfig::seed_refine`]: the source
    /// curve was restarted at `optimal_rotation + rotation_offset` samples
    /// (periodic cubic-spline interpolation). Always `0.0` without the
    /// refinement.
    pub rotation_offset: f64,
    /// Number of points that were rotated: `m`, or `m − 1` if the curve repeats its first point at the end and the
    /// rotation without the repeated point has a smaller distance. The curve that was warped is
    /// `f2[(j + optimal_rotation) % rotation_period]` for `j = 0, .., m − 1`.
    pub rotation_period: usize,
}

/// Result of computing the Karcher mean for closed curves.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ClosedKarcherMeanResult {
    /// Karcher mean curve.
    pub mean: Vec<f64>,
    /// SRSF of the Karcher mean.
    pub mean_srsf: Vec<f64>,
    /// Final warping functions (n x m).
    pub gammas: FdMatrix,
    /// Curves aligned to the mean (n x m).
    pub aligned_data: FdMatrix,
    /// Per-curve optimal rotations.
    pub rotations: Vec<usize>,
    /// Per-curve fractional rotation offsets (samples, in `(−1, 1)`) from
    /// [`ClosedAlignConfig::seed_refine`]; the total circular shift of curve
    /// `i` is `rotations[i] + rotation_offsets[i]`. All `0.0` without the
    /// refinement.
    pub rotation_offsets: Vec<f64>,
    /// Per-curve number of rotated points, see [`ClosedAlignmentResult::rotation_period`].
    pub rotation_periods: Vec<usize>,
    /// Number of iterations used.
    pub n_iter: usize,
    /// Whether the algorithm converged.
    pub converged: bool,
}

/// Options of the 1-D closed-curve alignment
/// ([`elastic_align_pair_closed_with_options`],
/// [`elastic_distance_closed_with_options`],
/// [`karcher_mean_closed_with_options`]).
///
/// [`ClosedAlignConfig::default`] reproduces
/// [`elastic_align_pair_closed_with_config`] with
/// [`WarpOptimConfig::default`] exactly. Construct it with `default()` and
/// assign fields (the struct is `#[non_exhaustive]`).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ClosedAlignConfig {
    /// Warp optimiser and penalty used by the circular-shift search, the
    /// final alignment and every refinement evaluation.
    pub warp_optim: WarpOptimConfig,
    /// Sub-sample (fractional) circular-shift refinement (GH #95).
    ///
    /// The shift search only tries integer sample shifts, and a fraction of a
    /// sample cannot be absorbed by the endpoint-fixed warp, so two samplings
    /// of the same periodic curve that start between samples keep an `O(h)`
    /// residual. With `seed_refine = true` the best integer shift `k` is
    /// followed by a search of the offset `δ ∈ (−1, 1)` samples: a grid
    /// pre-scan at `δ = ±0.125, ±0.375, ±0.625, ±0.875` (the 1-D objective
    /// has secondary minima within one sample, so a bare golden section can
    /// pick the wrong basin) and a golden section (bracket 1e-3) on
    /// `±0.25` around the best grid offset, ≈ 23 evaluations in total. Each
    /// evaluation restarts the source curve at `k + δ` by periodic
    /// cubic-spline interpolation of its `m` samples (period `m`, the
    /// convention of the integer shift) and re-runs the full pair alignment.
    /// The refined result is accepted only if it strictly lowers the
    /// distance, so it is never worse than the integer search; the offset is
    /// reported in [`ClosedAlignmentResult::rotation_offset`]. Same idea as
    /// [`CurveShapeConfig::seed_refine`](super::CurveShapeConfig::seed_refine)
    /// for R^d contours.
    ///
    /// Cost: ≈ 23 extra full pair alignments per pair (the integer search
    /// costs ≈ 20–40 shift-search alignments + 1). On sub-sample-shifted
    /// curves it removes the start-point part of the residual (7.37-sample
    /// shift, DP: from 0.38 / 0.31 / 0.20 to 3.6e-4 / 7.0e-5 / 2.2e-5 at
    /// m = 30 / 45 / 60). Default `false` (results unchanged).
    pub seed_refine: bool,
    /// Whether the last point of a curve may repeat the first one. Default [`ClosedEndPoint::Detect`].
    pub end_point: ClosedEndPoint,
}

/// Meaning of the last point of a closed curve, for [`ClosedAlignConfig::end_point`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ClosedEndPoint {
    /// Every sample is a point of its own. A curve that repeats its first point at the end gets a doubled point
    /// inside when it is rotated: the distance between a sine and the same sine with another start is 0.049
    /// instead of 0 with 81 points.
    Separate,
    /// If the last value of the rotated curve is the first one, up to rounding errors, the rotation of the other
    /// `m − 1` points is tried as well, and the result with the smaller distance is used. This doubles the time for
    /// such curves. For others the results are those of `Separate`.
    #[default]
    Detect,
}

impl ClosedAlignConfig {
    /// Validate the configuration (delegates to [`WarpOptimConfig::validate`]).
    ///
    /// # Errors
    /// [`FdarError::InvalidParameter`] for an invalid `warp_optim`.
    pub fn validate(&self) -> Result<(), FdarError> {
        self.warp_optim.validate()
    }
}

// ─── Helpers ────────────────────────────────────────────────────────────────

/// Circularly shift a curve by `k` positions.
#[cfg(test)]
fn circular_shift(f: &[f64], k: usize) -> Vec<f64> {
    rotate(f, k, f.len())
}

/// Circularly shift the first `period` points of a curve by `k` positions. With `period = m − 1` the last point repeats
/// the new first one.
fn rotate(f: &[f64], k: usize, period: usize) -> Vec<f64> {
    if period == 0 || k == 0 {
        return f.to_vec();
    }
    (0..f.len()).map(|j| f[(j + k) % period]).collect()
}

/// Whether the last value is the first one, up to rounding errors of a computed curve.
pub(super) fn repeats_first_point(f: &[f64]) -> bool {
    let (Some(first), Some(last)) = (f.first(), f.last()) else {
        return false;
    };
    let (low, high) = f
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| {
            (l.min(v), h.max(v))
        });
    let rounding = 4.0 * f64::EPSILON * low.abs().max(high.abs());
    f.len() > 2 && (last - first).abs() <= 1e-10 * (high - low) + rounding
}

/// Align with all `m` points of `f2` as one period, and for [`ClosedEndPoint::Detect`] without the last one if it
/// repeats the first.
///
/// Equal values at both ends do not prove that the point is repeated, so the smaller distance decides.
fn align_best_period<A>(
    f2: &[f64],
    end_point: ClosedEndPoint,
    align: A,
) -> Result<ClosedAlignmentResult, FdarError>
where
    A: Fn(usize) -> Result<ClosedAlignmentResult, FdarError>,
{
    let all = align(f2.len())?;
    if end_point == ClosedEndPoint::Separate || !repeats_first_point(f2) {
        return Ok(all);
    }
    let without_last = align(f2.len() - 1)?;
    let rotated = without_last.optimal_rotation != 0 || without_last.rotation_offset != 0.0;
    if rotated && without_last.distance < all.distance {
        Ok(without_last)
    } else {
        Ok(all)
    }
}

/// Evaluate `dist(k)` for every candidate rotation, in parallel when the
/// `parallel` feature is on. Results come back in candidate order, and the
/// caller scans them sequentially with the same strict `<` rule as a plain
/// loop, so the selected rotation (first minimum) is identical either way.
fn candidate_distances<F>(cands: &[usize], dist: &F) -> Vec<f64>
where
    F: Fn(usize) -> f64 + Sync,
{
    iter_maybe_parallel!(cands).map(|&k| dist(k)).collect()
}

/// Find the best circular rotation of `f2` to match `f1`, using a coarse-then-fine strategy.
///
/// The SRSF of the (fixed) target `f1` and the Simpson integration weights are
/// loop invariants, so they are computed once and shared by every candidate
/// rotation (ALN-HYGIENE #56). Both are pure functions of `f1` / `argvals`, so
/// the result is bit-identical to recomputing them per candidate. Candidate
/// rotations are evaluated in parallel (see [`candidate_distances`]).
///
/// `warp(q1, q2) -> γ` is the warp optimiser. Returns `(best_rotation, best_distance)`.
fn find_best_rotation_with<W>(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    period: usize,
    warp: W,
) -> (usize, f64)
where
    W: Fn(&[f64], &[f64]) -> Vec<f64> + Sync,
{
    if period < 2 {
        return (0, 0.0);
    }

    let q1 = srsf_single(f1, argvals);
    let weights = fpca_weights(argvals);
    let rotation_distance = |k: usize| -> f64 {
        let f2_rot = rotate(f2, k, period);
        let q2 = srsf_single(&f2_rot, argvals);
        let gamma = warp(&q1, &q2);
        let f_aligned = reparameterize_curve_unchecked(&f2_rot, argvals, &gamma);
        let q_aligned = srsf_single(&f_aligned, argvals);
        l2_distance(&q1, &q_aligned, &weights)
    };

    // Coarse search: try period/step_size evenly spaced rotations
    let step_size = (period / 20).max(1);
    let mut best_k = 0;
    let mut best_dist = f64::INFINITY;

    let coarse: Vec<usize> = (0..period).step_by(step_size).collect();
    let coarse_d = candidate_distances(&coarse, &rotation_distance);
    for (&k, &dist) in coarse.iter().zip(&coarse_d) {
        if dist < best_dist {
            best_dist = dist;
            best_k = k;
        }
    }

    // Fine search: refine around best coarse rotation
    let coarse_k = best_k;
    let search_start = best_k.saturating_sub(step_size);
    let search_end = (best_k + step_size).min(period);

    // Skip rotations already checked in the coarse pass.
    let fine: Vec<usize> = (search_start..search_end)
        .filter(|k| k % step_size != 0)
        .collect();
    let fine_d = candidate_distances(&fine, &rotation_distance);
    for (&k, &dist) in fine.iter().zip(&fine_d) {
        if dist < best_dist {
            best_dist = dist;
            best_k = k;
        }
    }

    // The rotations 0 and `period` are the same, so the neighbours of the best coarse rotation can lie on the
    // other side of the start. They come last: another rotation is chosen only if its distance is smaller.
    let wrapped: Vec<usize> = (0..(coarse_k + step_size).saturating_sub(period))
        .chain((period + coarse_k).saturating_sub(step_size)..period)
        .filter(|k| k % step_size != 0)
        .collect();
    let wrapped_d = candidate_distances(&wrapped, &rotation_distance);
    for (&k, &dist) in wrapped.iter().zip(&wrapped_d) {
        if dist < best_dist {
            best_dist = dist;
            best_k = k;
        }
    }

    (best_k, best_dist)
}

/// Grid + golden-section refinement of the fractional circular shift around
/// the integer rotation of `integer` ([`ClosedAlignConfig::seed_refine`]). Each
/// evaluation restarts `f2` at `k + δ` samples and runs the full pair
/// alignment under `config`; the best evaluation replaces `integer` only if
/// its distance is strictly smaller.
fn refine_rotation(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    config: &WarpOptimConfig,
    integer: ClosedAlignmentResult,
) -> ClosedAlignmentResult {
    let k = integer.optimal_rotation;
    let period = integer.rotation_period;
    let eval = |delta: f64| -> Option<ClosedAlignmentResult> {
        let f2_frac = spline_rotate(f2, k as f64 + delta, period);
        let r = elastic_align_pair_with_config(f1, &f2_frac, argvals, config).ok()?;
        Some(ClosedAlignmentResult {
            gamma: r.gamma,
            f_aligned: r.f_aligned,
            distance: r.distance,
            optimal_rotation: k,
            rotation_offset: delta,
            rotation_period: period,
        })
    };
    let dist = |c: &Option<ClosedAlignmentResult>| c.as_ref().map_or(f64::INFINITY, |c| c.distance);
    match grid_golden_offset_search(eval, dist, integer.distance).flatten() {
        Some(found) if found.distance < integer.distance => found,
        _ => integer,
    }
}

/// Restart `f` at the (possibly fractional) circular shift `k + offset`:
/// the exact [`rotate`] when `offset == 0`, else periodic spline.
fn rotate_frac(f: &[f64], k: usize, offset: f64, period: usize) -> Vec<f64> {
    if offset == 0.0 {
        rotate(f, k, period)
    } else {
        spline_rotate(f, k as f64 + offset, period)
    }
}

/// [`rotate`] by a fractional shift: `rotate(f, k)[j] = f[j + k]` is a spline shift by −k.
fn spline_rotate(f: &[f64], shift: f64, period: usize) -> Vec<f64> {
    let mut rotated = periodic_spline_shift(&f[..period], -shift);
    if period < f.len() {
        rotated.push(rotated[0]);
    }
    rotated
}

// ─── Karcher Mean Helpers ────────────────────────────────────────────────────

/// Align all curves to `mu` using closed alignment and accumulate the new SRSF mean.
///
/// Returns `(mu_q_new, align_results)` where `mu_q_new` is the averaged SRSF and
/// `align_results` carries per-curve `(ClosedAlignmentResult, q_aligned)` pairs for
/// the caller to store gammas/rotations.
fn karcher_iter_step<A>(
    data: &FdMatrix,
    mu: &[f64],
    argvals: &[f64],
    align: &A,
    n: usize,
    m: usize,
) -> (Vec<f64>, Vec<(ClosedAlignmentResult, Vec<f64>)>)
where
    A: Fn(&[f64], &[f64]) -> Result<ClosedAlignmentResult, FdarError> + Sync,
{
    let align_results: Vec<(ClosedAlignmentResult, Vec<f64>)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let fi = data.row(i);
            let res = align(mu, &fi).expect("dimension invariant: all curves have length m");
            let q_warped = srsf_single(&res.f_aligned, argvals);
            (res, q_warped)
        })
        .collect();

    let mut mu_q_new = vec![0.0; m];
    for (_, q_aligned) in &align_results {
        for j in 0..m {
            mu_q_new[j] += q_aligned[j];
        }
    }
    for v in &mut mu_q_new {
        *v /= n as f64;
    }

    (mu_q_new, align_results)
}

/// Store per-curve gammas and rotations from a completed alignment step.
fn store_align_results(
    gammas: &mut FdMatrix,
    rotations: &mut [usize],
    offsets: &mut [f64],
    periods: &mut [usize],
    align_results: &[(ClosedAlignmentResult, Vec<f64>)],
    m: usize,
) {
    for (i, (res, _)) in align_results.iter().enumerate() {
        for j in 0..m {
            gammas[(i, j)] = res.gamma[j];
        }
        rotations[i] = res.optimal_rotation;
        offsets[i] = res.rotation_offset;
        periods[i] = res.rotation_period;
    }
}

// ─── Public Functions ───────────────────────────────────────────────────────

/// Align closed curve `f2` to closed curve `f1` with rotation search.
///
/// For closed (periodic) curves, the starting point is arbitrary. This function
/// searches over circular shifts of `f2` to find the rotation that minimizes
/// the elastic distance, then performs full elastic alignment at that rotation.
///
/// The `m` samples are one period. If `f2` repeats its first point at the end, the rotation of the other `m - 1`
/// points is tried as well, and the result with the smaller distance is returned (see [`ClosedEndPoint::Detect`]);
/// `rotation_period` says which one it is. [`elastic_align_pair_closed_with_options`] with
/// [`ClosedEndPoint::Separate`] rotates all points.
///
/// # Arguments
/// * `f1` - Target curve (length m)
/// * `f2` - Curve to align (length m)
/// * `argvals` - Evaluation points (length m)
/// * `lambda` - Penalty weight on warp deviation from identity (0.0 = no penalty)
///
/// # Errors
/// Returns `FdarError::InvalidDimension` if lengths do not match or m < 2.
/// Returns [`FdarError::InvalidParameter`] if a value is NaN or infinite or `argvals` is not strictly
/// increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::elastic_align_pair_closed;
/// use std::f64::consts::TAU;
///
/// // One period. The first point is not repeated at the end.
/// let t: Vec<f64> = (0..80).map(|j| j as f64 / 80.0).collect();
/// let f1: Vec<f64> = t.iter().map(|t| (TAU * t).sin()).collect();
/// // The same closed curve, starting a quarter of a period later.
/// let f2: Vec<f64> = t.iter().map(|t| (TAU * (t + 0.25)).sin()).collect();
/// let r = elastic_align_pair_closed(&f1, &f2, &t, 0.0).unwrap();
/// assert_eq!(r.optimal_rotation, 60);
/// assert!(r.distance < 1e-6);
/// assert!(r.f_aligned.iter().zip(&f1).all(|(a, b)| (a - b).abs() < 1e-6));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_align_pair_closed(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
) -> Result<ClosedAlignmentResult, FdarError> {
    let m = f1.len();
    if m != f2.len() || m != argvals.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "f1/f2/argvals",
            expected: format!("equal lengths, f1 has {m}"),
            actual: format!("f2 has {}, argvals has {}", f2.len(), argvals.len()),
        });
    }
    if m < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "f1",
            expected: "length >= 2".to_string(),
            actual: format!("length {m}"),
        });
    }

    check_alignment_grid(argvals, m)?;
    check_finite_input(f1, "f1")?;
    check_finite_input(f2, "f2")?;
    check_not_negative(lambda, "lambda")?;

    align_best_period(f2, ClosedEndPoint::Detect, |period| {
        let (best_k, _) = find_best_rotation_with(f1, f2, argvals, period, |q1, q2| {
            dp_alignment_core(q1, q2, argvals, lambda)
        });
        // Full alignment at the best rotation
        let f2_rotated = rotate(f2, best_k, period);
        let result = elastic_align_pair(f1, &f2_rotated, argvals, lambda);
        Ok(ClosedAlignmentResult {
            gamma: result.gamma,
            f_aligned: result.f_aligned,
            distance: result.distance,
            optimal_rotation: best_k,
            rotation_offset: 0.0,
            rotation_period: period,
        })
    })
}

/// Compute the elastic distance between two closed curves.
///
/// Optimizes over circular rotations of `f2` to find the minimum elastic distance.
///
/// # Arguments
/// * `f1` - First curve (length m)
/// * `f2` - Second curve (length m)
/// * `argvals` - Evaluation points (length m)
/// * `lambda` - Penalty weight on warp deviation from identity (0.0 = no penalty)
///
/// # Errors
/// Returns `FdarError::InvalidDimension` if lengths do not match or m < 2.
/// Returns [`FdarError::InvalidParameter`] if a value is NaN or infinite or `argvals` is not strictly
/// increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_distance_closed(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    lambda: f64,
) -> Result<f64, FdarError> {
    Ok(elastic_align_pair_closed(f1, f2, argvals, lambda)?.distance)
}

/// [`elastic_align_pair_closed`] with a configurable warp optimiser
/// ([`WarpOptimConfig`]): the circular-shift search and the final alignment
/// both use `config`'s optimiser and penalty.
///
/// The default DP leaves a grid-independent residual on smoothly warped
/// copies because its warp slopes are quantised to `{dr/dc : dr, dc ≤ 7}`
/// (GH #65); [`WarpOptimMethod::Rbfgs`](super::WarpOptimMethod::Rbfgs) or
/// `nbhd_dim = 10` + [`DpEdgeCost::PiecewiseLinear`](super::DpEdgeCost::PiecewiseLinear)
/// lower it. [`WarpOptimConfig::default`] with `lambda` set gives exactly
/// [`elastic_align_pair_closed`].
///
/// # Errors
/// [`FdarError::InvalidDimension`] if lengths differ or `m < 2`;
/// [`FdarError::InvalidParameter`] if `argvals` is not strictly increasing or
/// `config` is invalid ([`WarpOptimConfig::validate`]).
///
/// # Example
/// ```
/// use fdars_core::alignment::{
///     elastic_align_pair_closed_with_config, WarpOptimConfig, WarpOptimMethod,
/// };
/// let m = 60;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let tau = 2.0 * std::f64::consts::PI;
/// let f1: Vec<f64> = t.iter().map(|&s| (tau * s).sin() + 0.5 * (2.0 * tau * s).cos()).collect();
/// // same periodic curve, started 9 samples later
/// let f2: Vec<f64> = (0..m).map(|j| f1[(j + 9) % (m - 1)]).collect();
/// let mut cfg = WarpOptimConfig::default();
/// cfg.method = WarpOptimMethod::Rbfgs;
/// let res = elastic_align_pair_closed_with_config(&f1, &f2, &t, &cfg).unwrap();
/// assert!(res.distance.is_finite());
/// assert!(res.gamma.windows(2).all(|w| w[1] >= w[0]));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_align_pair_closed_with_config(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    config: &WarpOptimConfig,
) -> Result<ClosedAlignmentResult, FdarError> {
    check_grid(argvals, f1.len(), "f1")?;
    check_grid(argvals, f2.len(), "f2")?;
    config.validate()?;
    align_best_period(f2, ClosedEndPoint::Detect, |period| {
        align_rotated(f1, f2, argvals, config, period)
    })
}

/// Rotation search over the first `period` points of `f2`, and the alignment at the best rotation.
fn align_rotated(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    config: &WarpOptimConfig,
    period: usize,
) -> Result<ClosedAlignmentResult, FdarError> {
    let (best_k, _) = find_best_rotation_with(f1, f2, argvals, period, |q1, q2| {
        optimal_warp(q1, q2, argvals, config, None)
    });
    let f2_rotated = rotate(f2, best_k, period);
    let result = elastic_align_pair_with_config(f1, &f2_rotated, argvals, config)?;
    Ok(ClosedAlignmentResult {
        gamma: result.gamma,
        f_aligned: result.f_aligned,
        distance: result.distance,
        optimal_rotation: best_k,
        rotation_offset: 0.0,
        rotation_period: period,
    })
}

/// Elastic distance between two closed curves under a configurable warp
/// optimiser (see [`elastic_align_pair_closed_with_config`]).
///
/// # Errors
/// As [`elastic_align_pair_closed_with_config`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_distance_closed_with_config(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    config: &WarpOptimConfig,
) -> Result<f64, FdarError> {
    Ok(elastic_align_pair_closed_with_config(f1, f2, argvals, config)?.distance)
}

/// [`elastic_align_pair_closed_with_config`] with [`ClosedAlignConfig`]
/// options: the opt-in sub-sample circular-shift refinement
/// [`ClosedAlignConfig::seed_refine`] and curves that repeat the first point at the end
/// ([`ClosedAlignConfig::end_point`]). With the default options this is
/// exactly [`elastic_align_pair_closed_with_config`]`(f1, f2, argvals,
/// &options.warp_optim)`; with it, the distance is never larger and the
/// total shift is `optimal_rotation + rotation_offset`.
///
/// # Errors
/// As [`elastic_align_pair_closed_with_config`].
///
/// # Example
/// ```
/// use fdars_core::alignment::{elastic_align_pair_closed_with_options, ClosedAlignConfig};
/// let m = 40;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let tau = 2.0 * std::f64::consts::PI;
/// // periodic in the sample index (period m), started 5.37 samples apart
/// let g = |x: f64| (tau * x).sin() + 0.6 * (2.0 * tau * x).cos();
/// let f1: Vec<f64> = (0..m).map(|j| g(j as f64 / m as f64)).collect();
/// let f2: Vec<f64> = (0..m).map(|j| g((j as f64 - 5.37) / m as f64)).collect();
/// let mut opts = ClosedAlignConfig::default();
/// let int = elastic_align_pair_closed_with_options(&f1, &f2, &t, &opts).unwrap();
/// opts.seed_refine = true;
/// let frac = elastic_align_pair_closed_with_options(&f1, &f2, &t, &opts).unwrap();
/// assert!(frac.distance <= int.distance);
/// assert!((frac.optimal_rotation as f64 + frac.rotation_offset - 5.37).abs() < 0.05);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_align_pair_closed_with_options(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    options: &ClosedAlignConfig,
) -> Result<ClosedAlignmentResult, FdarError> {
    let config = &options.warp_optim;
    check_grid(argvals, f1.len(), "f1")?;
    check_grid(argvals, f2.len(), "f2")?;
    config.validate()?;
    align_best_period(f2, options.end_point, |period| {
        let integer = align_rotated(f1, f2, argvals, config, period)?;
        if options.seed_refine {
            Ok(refine_rotation(f1, f2, argvals, config, integer))
        } else {
            Ok(integer)
        }
    })
}

/// Elastic distance between two closed curves with [`ClosedAlignConfig`]
/// options (see [`elastic_align_pair_closed_with_options`]).
///
/// # Errors
/// As [`elastic_align_pair_closed_with_config`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_distance_closed_with_options(
    f1: &[f64],
    f2: &[f64],
    argvals: &[f64],
    options: &ClosedAlignConfig,
) -> Result<f64, FdarError> {
    Ok(elastic_align_pair_closed_with_options(f1, f2, argvals, options)?.distance)
}

/// Compute the Karcher (Frechet) mean for closed curves.
///
/// Uses the standard Karcher mean iteration but with [`elastic_align_pair_closed`]
/// at each step, tracking per-curve optimal rotations.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `argvals` - Evaluation points (length m)
/// * `max_iter` - Maximum number of iterations
/// * `tol` - Convergence tolerance for the SRSF mean
/// * `lambda` - Penalty weight on warp deviation from identity (0.0 = no penalty)
///
/// # Errors
/// Returns `FdarError::InvalidDimension` if dimensions are inconsistent or m < 2.
/// Returns [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is not strictly
/// increasing or `lambda` is negative.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean_closed(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
) -> Result<ClosedKarcherMeanResult, FdarError> {
    check_closed_data(data, argvals)?;
    check_not_negative(lambda, "lambda")?;
    let align = |mu: &[f64], fi: &[f64]| elastic_align_pair_closed(mu, fi, argvals, lambda);
    Ok(karcher_mean_closed_impl(
        data, argvals, max_iter, tol, &align,
    ))
}

/// [`karcher_mean_closed`] with a configurable warp optimiser: every
/// curve-to-mean alignment (shift search and warp) is
/// [`elastic_align_pair_closed_with_config`] under `config` (RBFGS, the DP
/// options, a Sakoe–Chiba band, the λ conversion).
/// [`WarpOptimConfig::default`] with `lambda` set gives exactly
/// [`karcher_mean_closed`]`(data, argvals, max_iter, tol, lambda)`.
///
/// # Errors
/// As [`karcher_mean_closed`], plus [`FdarError::InvalidParameter`] for a
/// non-increasing `argvals` or an invalid `config`.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{karcher_mean_closed_with_config, WarpOptimConfig, WarpOptimMethod};
/// use fdars_core::matrix::FdMatrix;
///
/// let m = 40;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let tau = 2.0 * std::f64::consts::PI;
/// let mut data = FdMatrix::zeros(3, m);
/// for i in 0..3 {
///     for j in 0..m {
///         data[(i, j)] = (tau * (t[j] + 0.05 * i as f64)).sin();
///     }
/// }
/// let mut cfg = WarpOptimConfig::default();
/// cfg.method = WarpOptimMethod::Rbfgs;
/// let km = karcher_mean_closed_with_config(&data, &t, 3, 1e-3, &cfg).unwrap();
/// assert_eq!(km.rotations.len(), 3);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean_closed_with_config(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    config: &WarpOptimConfig,
) -> Result<ClosedKarcherMeanResult, FdarError> {
    check_closed_data(data, argvals)?;
    check_grid(argvals, data.ncols(), "data")?;
    config.validate()?;
    let align =
        |mu: &[f64], fi: &[f64]| elastic_align_pair_closed_with_config(mu, fi, argvals, config);
    Ok(karcher_mean_closed_impl(
        data, argvals, max_iter, tol, &align,
    ))
}

/// [`karcher_mean_closed_with_config`] with [`ClosedAlignConfig`] options:
/// every curve-to-mean alignment is
/// [`elastic_align_pair_closed_with_options`], so with
/// [`ClosedAlignConfig::seed_refine`] each curve gets a fractional shift
/// (reported in [`ClosedKarcherMeanResult::rotation_offsets`] and applied to
/// `aligned_data`). With `seed_refine = false` this is exactly
/// [`karcher_mean_closed_with_config`]`(…, &options.warp_optim)`.
///
/// # Errors
/// As [`karcher_mean_closed_with_config`].
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{karcher_mean_closed_with_options, ClosedAlignConfig};
/// use fdars_core::matrix::FdMatrix;
///
/// let m = 40;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let tau = 2.0 * std::f64::consts::PI;
/// let mut data = FdMatrix::zeros(3, m);
/// for i in 0..3 {
///     for j in 0..m {
///         let x = (j as f64 - 2.37 * i as f64) / m as f64;
///         data[(i, j)] = (tau * x).sin() + 0.6 * (2.0 * tau * x).cos();
///     }
/// }
/// let mut opts = ClosedAlignConfig::default();
/// opts.seed_refine = true;
/// let km = karcher_mean_closed_with_options(&data, &t, 3, 1e-3, &opts).unwrap();
/// assert_eq!(km.rotation_offsets.len(), 3);
/// assert!(km.rotation_offsets.iter().all(|d| d.abs() < 1.0));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean_closed_with_options(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    options: &ClosedAlignConfig,
) -> Result<ClosedKarcherMeanResult, FdarError> {
    check_closed_data(data, argvals)?;
    check_grid(argvals, data.ncols(), "data")?;
    options.validate()?;
    let align =
        |mu: &[f64], fi: &[f64]| elastic_align_pair_closed_with_options(mu, fi, argvals, options);
    Ok(karcher_mean_closed_impl(
        data, argvals, max_iter, tol, &align,
    ))
}

/// Shape checks of [`karcher_mean_closed`].
fn check_closed_data(data: &FdMatrix, argvals: &[f64]) -> Result<(), FdarError> {
    let (n, m) = data.shape();
    if m != argvals.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("length {m}"),
            actual: format!("length {}", argvals.len()),
        });
    }
    if m < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "ncols >= 2".to_string(),
            actual: format!("ncols = {m}"),
        });
    }
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "nrows > 0".to_string(),
            actual: "nrows = 0".to_string(),
        });
    }
    check_curve_set(data, argvals)
}

/// Shared body of the closed-curve Karcher mean with the pair aligner `align`.
fn karcher_mean_closed_impl<A>(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    align: &A,
) -> ClosedKarcherMeanResult
where
    A: Fn(&[f64], &[f64]) -> Result<ClosedAlignmentResult, FdarError> + Sync,
{
    let (n, m) = data.shape();

    // Initialize mean as the first curve
    let mut mu: Vec<f64> = data.row(0);
    let mut mu_q = srsf_single(&mu, argvals);

    let mut gammas = FdMatrix::zeros(n, m);
    let mut rotations = vec![0usize; n];
    let mut offsets = vec![0.0f64; n];
    let mut periods = vec![m; n];
    let mut converged = false;
    let mut n_iter = 0;

    for iter in 0..max_iter {
        n_iter = iter + 1;

        // Align all curves to current mean and accumulate new SRSF mean
        let (mu_q_new, align_results) = karcher_iter_step(data, &mu, argvals, align, n, m);
        store_align_results(
            &mut gammas,
            &mut rotations,
            &mut offsets,
            &mut periods,
            &align_results,
            m,
        );

        // Check convergence
        let diff_norm: f64 = mu_q
            .iter()
            .zip(mu_q_new.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let old_norm: f64 = mu_q.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-10);
        let rel = diff_norm / old_norm;

        mu_q = mu_q_new;

        if rel < tol {
            converged = true;
            break;
        }

        // Reconstruct mean curve from SRSF
        mu = crate::alignment::srsf::srsf_inverse_unchecked(&mu_q, argvals, mu[0]);
    }

    // Compute final aligned data
    let mut aligned_data = FdMatrix::zeros(n, m);
    for i in 0..n {
        let fi = data.row(i);
        let f_rotated = rotate_frac(&fi, rotations[i], offsets[i], periods[i]);
        let gamma_i: Vec<f64> = (0..m).map(|j| gammas[(i, j)]).collect();
        let f_aligned = reparameterize_curve_unchecked(&f_rotated, argvals, &gamma_i);
        for j in 0..m {
            aligned_data[(i, j)] = f_aligned[j];
        }
    }

    // Reconstruct final mean from SRSF
    mu = crate::alignment::srsf::srsf_inverse_unchecked(&mu_q, argvals, mu[0]);

    ClosedKarcherMeanResult {
        mean: mu,
        mean_srsf: mu_q,
        gammas,
        aligned_data,
        rotations,
        rotation_offsets: offsets,
        rotation_periods: periods,
        n_iter,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::uniform_grid;

    #[test]
    fn closed_align_identity() {
        let m = 30;
        let argvals = uniform_grid(m);
        let f: Vec<f64> = argvals
            .iter()
            .map(|&t| (2.0 * std::f64::consts::PI * t).sin())
            .collect();

        let result = elastic_align_pair_closed(&f, &f, &argvals, 0.0).unwrap();
        assert!(
            result.distance < 0.1,
            "identical closed curves should have near-zero distance, got {}",
            result.distance
        );
        assert_eq!(
            result.optimal_rotation, 0,
            "identical curves should need no rotation"
        );
    }

    #[test]
    fn closed_align_shifted() {
        // Use a non-periodic curve shape so the shift is unambiguous
        let m = 40;
        let argvals = uniform_grid(m);
        let f1: Vec<f64> = argvals
            .iter()
            .map(|&t| (2.0 * std::f64::consts::PI * t).sin() + 0.5 * t)
            .collect();
        // Circularly shift f1 by 5 positions (small shift for reliable recovery)
        let shift = 5;
        let f2 = circular_shift(&f1, shift);

        let result = elastic_align_pair_closed(&f1, &f2, &argvals, 0.0).unwrap();
        // Distance should be small after alignment (shifted version of same curve)
        assert!(
            result.distance < 1.0,
            "distance after closed alignment should be small, got {}",
            result.distance
        );
    }

    #[test]
    fn closed_distance_symmetric() {
        let m = 25;
        let argvals = uniform_grid(m);
        let f1: Vec<f64> = argvals
            .iter()
            .map(|&t| (2.0 * std::f64::consts::PI * t).sin())
            .collect();
        let f2: Vec<f64> = argvals
            .iter()
            .map(|&t| (2.0 * std::f64::consts::PI * t).cos())
            .collect();

        let d12 = elastic_distance_closed(&f1, &f2, &argvals, 0.0).unwrap();
        let d21 = elastic_distance_closed(&f2, &f1, &argvals, 0.0).unwrap();

        // Both distances should be finite and non-negative
        assert!(
            d12 >= 0.0 && d12.is_finite(),
            "d12 should be non-negative finite, got {d12}"
        );
        assert!(
            d21 >= 0.0 && d21.is_finite(),
            "d21 should be non-negative finite, got {d21}"
        );
        // Closed curve alignment is not perfectly symmetric due to the discrete
        // rotation search, but both distances should be in a reasonable range
        assert!(
            d12.max(d21) < 2.0 * d12.min(d21) + 0.5,
            "closed distances should be in comparable range: d12={d12:.4}, d21={d21:.4}"
        );
    }

    #[test]
    fn closed_karcher_mean_smoke() {
        let n = 5;
        let m = 25;
        let argvals = uniform_grid(m);

        // Create 5 shifted sine curves
        let mut data_flat = vec![0.0; n * m];
        for i in 0..n {
            let shift = i as f64 * 0.1;
            for j in 0..m {
                let t = argvals[j];
                data_flat[i + j * n] = (2.0 * std::f64::consts::PI * (t + shift)).sin();
            }
        }
        let data = FdMatrix::from_column_major(data_flat, n, m).unwrap();

        let result = karcher_mean_closed(&data, &argvals, 10, 1e-3, 0.0).unwrap();
        assert_eq!(result.mean.len(), m);
        assert_eq!(result.mean_srsf.len(), m);
        assert_eq!(result.gammas.shape(), (n, m));
        assert_eq!(result.aligned_data.shape(), (n, m));
        assert_eq!(result.rotations.len(), n);
        assert!(result.n_iter <= 10);
    }
}
