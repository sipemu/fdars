//! TSRVF (Transported SRSF) transforms and parallel transport methods.
//!
//! Maps aligned SRSFs to the tangent space of the Karcher mean on the Hilbert
//! sphere. Tangent vectors live in a standard Euclidean space, enabling PCA,
//! regression, and clustering on elastic-aligned curves.

use super::checks::{check_alignment_grid, check_karcher};
use super::karcher::try_karcher_mean;
use super::srsf::{srsf_inverse_unchecked, srsf_transform};
use super::KarcherMeanResult;
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use crate::utility::{check_finite_value, check_length};
use crate::warp_grid::WarpGrid;
use crate::warping::{exp_map_sphere, inv_exp_map_sphere, l2_norm_l2};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// ─── Types ──────────────────────────────────────────────────────────────────

/// Result of the TSRVF transform.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TsrvfResult {
    /// Tangent vectors in Euclidean space (n × m).
    pub tangent_vectors: FdMatrix,
    /// Karcher mean curve (length m).
    pub mean: Vec<f64>,
    /// SRSF of the Karcher mean (length m).
    pub mean_srsf: Vec<f64>,
    /// L2 norm of the mean SRSF.
    pub mean_srsf_norm: f64,
    /// Per-curve aligned SRSF norms (length n).
    pub srsf_norms: Vec<f64>,
    /// Per-curve initial values f_i(0) for SRSF inverse reconstruction (length n).
    pub initial_values: Vec<f64>,
    /// Warping functions from Karcher mean computation (n × m).
    pub gammas: FdMatrix,
    /// Whether the Karcher mean converged.
    pub converged: bool,
}

/// Method for transporting tangent vectors on the Hilbert sphere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TransportMethod {
    /// Inverse exponential map (log map) — default, matches existing TSRVF behavior.
    #[default]
    LogMap,
    /// Schild's ladder approximation to parallel transport.
    SchildsLadder,
    /// Pole ladder approximation to parallel transport.
    PoleLadder,
}

// ─── Smoothing ──────────────────────────────────────────────────────────────

/// Smooth aligned SRSFs to remove DP kink artifacts before TSRVF computation.
///
/// Uses Nadaraya-Watson kernel smoothing (Gaussian, bandwidth = 2 grid spacings)
/// on each SRSF row. This removes the derivative spikes from DP warp kinks
/// without affecting alignment results or the Karcher mean.
///
/// On an uneven grid a local linear smoother with the same bandwidth takes the time points into
/// account ([`WarpGrid::smooth`]).
fn smooth_aligned_srsfs(srsf: &FdMatrix, grid: &WarpGrid) -> FdMatrix {
    let (n, m) = srsf.shape();

    let mut smoothed = FdMatrix::zeros(n, m);
    for i in 0..n {
        let qi_smooth = grid.smooth(&srsf.row(i));
        for j in 0..m {
            smoothed[(i, j)] = qi_smooth[j];
        }
    }
    smoothed
}

// ─── Parallel Transport ─────────────────────────────────────────────────────

/// Geodesic midpoint of `a` and `b` on the sphere: `exp_a(½ log_a(b))`.
fn sphere_midpoint(a: &[f64], b: &[f64], time: &[f64]) -> Vec<f64> {
    let half: Vec<f64> = inv_exp_map_sphere(a, b, time)
        .iter()
        .map(|&x| 0.5 * x)
        .collect();
    exp_map_sphere(a, &half, time)
}

/// Schild's ladder parallel transport of vector `v ∈ T_from` from `from` to `to`
/// on the unit Hilbert sphere (one rung; Lorenzi & Pennec 2014):
///
/// 1. `x0 = exp_from(v)`,
/// 2. `p = midpoint(x0, to)`,
/// 3. `x1 = exp_from(2 · log_from(p))` (geodesic `from → p` extended to twice its length),
/// 4. transported vector `log_to(x1)`.
///
/// Third-order accurate in `(|v|, d(from, to))`; exact for `v` along the geodesic.
pub(super) fn parallel_transport_schilds(
    v: &[f64],
    from: &[f64],
    to: &[f64],
    time: &[f64],
) -> Vec<f64> {
    let v_norm = l2_norm_l2(v, time);
    if v_norm < 1e-10 {
        return vec![0.0; v.len()];
    }

    let x0 = exp_map_sphere(from, v, time);
    let p = sphere_midpoint(&x0, to, time);
    let double_log: Vec<f64> = inv_exp_map_sphere(from, &p, time)
        .iter()
        .map(|&x| 2.0 * x)
        .collect();
    let x1 = exp_map_sphere(from, &double_log, time);
    inv_exp_map_sphere(to, &x1, time)
}

/// Pole ladder parallel transport of vector `v ∈ T_from` from `from` to `to` on
/// the unit Hilbert sphere (one rung; Lorenzi & Pennec 2014):
///
/// 1. `m = midpoint(from, to)` (the pole),
/// 2. `x0 = exp_from(v)`,
/// 3. `x1 = exp_m(−log_m(x0))` (geodesic reflection of `x0` through the pole),
/// 4. transported vector `−log_to(x1)`.
///
/// Exact on symmetric spaces such as the sphere: the reflection through `m` is an
/// isometry mapping `from` to `to` whose differential is `−PT`.
pub(super) fn parallel_transport_pole(
    v: &[f64],
    from: &[f64],
    to: &[f64],
    time: &[f64],
) -> Vec<f64> {
    let v_norm = l2_norm_l2(v, time);
    if v_norm < 1e-10 {
        return vec![0.0; v.len()];
    }

    let pole = sphere_midpoint(from, to, time);
    let x0 = exp_map_sphere(from, v, time);
    let neg_log: Vec<f64> = inv_exp_map_sphere(&pole, &x0, time)
        .iter()
        .map(|&x| -x)
        .collect();
    let x1 = exp_map_sphere(&pole, &neg_log, time);
    inv_exp_map_sphere(to, &x1, time)
        .iter()
        .map(|&x| -x)
        .collect()
}

// ─── TSRVF Public API ───────────────────────────────────────────────────────

/// Full TSRVF pipeline: compute Karcher mean, then transport SRSFs to tangent space.
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m)
/// * `max_iter` — Maximum Karcher mean iterations
/// * `tol` — Convergence tolerance for Karcher mean
///
/// # Returns
/// [`TsrvfResult`] containing tangent vectors and associated metadata. `argvals` need not be evenly
/// spaced: norms, transport and the smoothing of the aligned SRSFs use the time points. Input that
/// [`try_tsrvf_transform`] rejects makes every value NaN, with `converged = false`.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::tsrvf_transform;
/// use fdars_core::FdMatrix;
///
/// // The lines t, 4t and 9t have the SRSFs 1, 2 and 3.
/// let t: Vec<f64> = (0..51).map(|j| j as f64 / 50.0).collect();
/// let values = t.iter().flat_map(|&t| [t, 4.0 * t, 9.0 * t]).collect();
/// let data = FdMatrix::from_column_major(values, 3, 51).unwrap();
/// let r = tsrvf_transform(&data, &t, 10, 1e-4, 0.0);
/// for (norm, expected) in r.srsf_norms.iter().zip([1.0, 2.0, 3.0]) {
///     assert!((norm - expected).abs() < 1e-6);
/// }
/// // Scaled to norm 1 the three are the same, so there is nothing left in the tangent space.
/// assert!(r.tangent_vectors.as_slice().iter().all(|v| v.abs() < 1e-6));
/// ```
pub fn tsrvf_transform(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
) -> TsrvfResult {
    try_tsrvf_transform(data, argvals, max_iter, tol, lambda)
        .unwrap_or_else(|_| nan_tsrvf(data.shape()))
}

/// Fallible counterpart of [`tsrvf_transform`]: same result on valid input.
///
/// # Errors
///
/// As [`try_karcher_mean`].
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{try_tsrvf_transform, tsrvf_transform};
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
///
/// let t: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let data = sim_fundata(5, &t, 3, EFunType::Fourier, EValType::Exponential, Some(42));
/// let r = try_tsrvf_transform(&data, &t, 5, 1e-3, 0.0).unwrap();
/// assert_eq!(r, tsrvf_transform(&data, &t, 5, 1e-3, 0.0));
///
/// assert!(try_tsrvf_transform(&data, &t[..29], 5, 1e-3, 0.0).is_err());
/// ```
pub fn try_tsrvf_transform(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
) -> Result<TsrvfResult, FdarError> {
    let karcher = try_karcher_mean(data, argvals, max_iter, tol, lambda)?;
    try_tsrvf_from_alignment(&karcher, argvals)
}

/// All-NaN result, not converged.
fn nan_tsrvf((n, m): (usize, usize)) -> TsrvfResult {
    TsrvfResult {
        tangent_vectors: nan_matrix(n, m),
        mean: vec![f64::NAN; m],
        mean_srsf: vec![f64::NAN; m],
        mean_srsf_norm: f64::NAN,
        srsf_norms: vec![f64::NAN; n],
        initial_values: vec![f64::NAN; n],
        gammas: nan_matrix(n, m),
        converged: false,
    }
}

/// Compute TSRVF from a pre-computed Karcher mean alignment.
///
/// Avoids re-running the expensive Karcher mean computation when the alignment
/// has already been computed.
///
/// # Arguments
/// * `karcher` — Pre-computed Karcher mean result
/// * `argvals` — Evaluation points (length m)
///
/// # Returns
/// [`TsrvfResult`] containing tangent vectors and associated metadata. Input that
/// [`try_tsrvf_from_alignment`] rejects makes every value NaN, with `converged = false`.
pub fn tsrvf_from_alignment(karcher: &KarcherMeanResult, argvals: &[f64]) -> TsrvfResult {
    try_tsrvf_from_alignment(karcher, argvals)
        .unwrap_or_else(|_| nan_tsrvf(karcher.aligned_data.shape()))
}

/// Fallible counterpart of [`tsrvf_from_alignment`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no curves, fewer than 2 evaluation points, or
///   `argvals` or a field of `karcher` does not match `karcher.aligned_data`.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_tsrvf_from_alignment(
    karcher: &KarcherMeanResult,
    argvals: &[f64],
) -> Result<TsrvfResult, FdarError> {
    check_karcher(karcher, argvals)?;
    Ok(log_map_tsrvf(karcher, argvals))
}

fn log_map_tsrvf(karcher: &KarcherMeanResult, argvals: &[f64]) -> TsrvfResult {
    let (n, m) = karcher.aligned_data.shape();

    // Step 1: Compute SRSFs of aligned data
    let aligned_srsf = srsf_transform(&karcher.aligned_data, argvals);

    // Step 1b: Smooth aligned SRSFs to remove DP kink artifacts.
    //
    // DP alignment produces piecewise-linear warps with kinks at grid transitions.
    // When curves are reparameterized by these warps, the kinks propagate into the
    // aligned curves' derivatives (SRSFs), creating spikes that dominate TSRVF
    // tangent vectors and PCA.
    //
    // R's fdasrvf does not smooth here and suffers from the same spike artifacts.
    // Python's fdasrsf mitigates this via spline smoothing (s=1e-4) in SqrtMean.
    // We smooth the aligned SRSFs before tangent vector computation — this only
    // affects TSRVF output and does not change the alignment or Karcher mean.
    let grid = WarpGrid::new(argvals);
    let aligned_srsf = smooth_aligned_srsfs(&aligned_srsf, &grid);

    // Step 2: Smooth and normalize mean SRSF to unit sphere.
    // The mean SRSF must be smoothed consistently with the aligned SRSFs
    // so that a single curve (which IS the mean) produces a zero tangent vector.
    let mean_srsf_smooth = grid.smooth(&karcher.mean_srsf);
    let time = grid.time;
    let mean_norm = l2_norm_l2(&mean_srsf_smooth, &time);

    let mu_unit: Vec<f64> = if mean_norm > 1e-10 {
        mean_srsf_smooth.iter().map(|&q| q / mean_norm).collect()
    } else {
        vec![0.0; m]
    };

    // Step 3: For each aligned curve, compute tangent vector via inverse exponential map
    let srsf_norms: Vec<f64> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let qi = aligned_srsf.row(i);
            l2_norm_l2(&qi, &time)
        })
        .collect();

    let tangent_data: Vec<Vec<f64>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let qi = aligned_srsf.row(i);
            let qi_norm = srsf_norms[i];

            if qi_norm < 1e-10 || mean_norm < 1e-10 {
                return vec![0.0; m];
            }

            // Normalize to unit sphere
            let qi_unit: Vec<f64> = qi.iter().map(|&q| q / qi_norm).collect();

            // Shooting vector from mu_unit to qi_unit
            inv_exp_map_sphere(&mu_unit, &qi_unit, &time)
        })
        .collect();

    // Assemble tangent vectors into FdMatrix
    let mut tangent_vectors = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            tangent_vectors[(i, j)] = tangent_data[i][j];
        }
    }

    // Store per-curve initial values for SRSF inverse reconstruction.
    // Warping preserves f_i(0) since gamma(0) = 0.
    let initial_values: Vec<f64> = (0..n).map(|i| karcher.aligned_data[(i, 0)]).collect();

    TsrvfResult {
        tangent_vectors,
        mean: karcher.mean.clone(),
        mean_srsf: mean_srsf_smooth,
        mean_srsf_norm: mean_norm,
        srsf_norms,
        initial_values,
        gammas: karcher.gammas.clone(),
        converged: karcher.converged,
    }
}

/// Reconstruct aligned curves from TSRVF tangent vectors.
///
/// Inverts the TSRVF transform: maps tangent vectors back to the Hilbert sphere
/// via the exponential map, rescales, and reconstructs curves via SRSF inverse.
///
/// # Arguments
/// * `tsrvf` — TSRVF result from [`tsrvf_transform`] or [`tsrvf_from_alignment`]
/// * `argvals` — Evaluation points (length m)
///
/// # Returns
/// FdMatrix of reconstructed aligned curves (n × m). Input that [`try_tsrvf_inverse`] rejects
/// makes every value NaN.
pub fn tsrvf_inverse(tsrvf: &TsrvfResult, argvals: &[f64]) -> FdMatrix {
    let (n, m) = tsrvf.tangent_vectors.shape();
    try_tsrvf_inverse(tsrvf, argvals).unwrap_or_else(|_| nan_matrix(n, m))
}

/// Fallible counterpart of [`tsrvf_inverse`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are fewer than 2 evaluation points, or `argvals` or a
///   field of `tsrvf` does not match `tsrvf.tangent_vectors`.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_tsrvf_inverse(tsrvf: &TsrvfResult, argvals: &[f64]) -> Result<FdMatrix, FdarError> {
    let (n, m) = tsrvf.tangent_vectors.shape();
    check_alignment_grid(argvals, m)?;
    check_finite_input(tsrvf.tangent_vectors.as_slice(), "tsrvf.tangent_vectors")?;
    for (values, expected, parameter) in [
        (&tsrvf.mean_srsf, m, "tsrvf.mean_srsf"),
        (&tsrvf.srsf_norms, n, "tsrvf.srsf_norms"),
        (&tsrvf.initial_values, n, "tsrvf.initial_values"),
    ] {
        check_length(values.len(), expected, parameter)?;
        check_finite_input(values, parameter)?;
    }
    check_finite_value(tsrvf.mean_srsf_norm, "tsrvf.mean_srsf_norm")?;
    Ok(tsrvf_inverse_unchecked(tsrvf, argvals))
}

fn tsrvf_inverse_unchecked(tsrvf: &TsrvfResult, argvals: &[f64]) -> FdMatrix {
    let (n, m) = tsrvf.tangent_vectors.shape();

    let time = WarpGrid::new(argvals).time;

    // Normalize mean SRSF to unit sphere
    let mu_unit: Vec<f64> = if tsrvf.mean_srsf_norm > 1e-10 {
        tsrvf
            .mean_srsf
            .iter()
            .map(|&q| q / tsrvf.mean_srsf_norm)
            .collect()
    } else {
        vec![0.0; m]
    };

    let curves: Vec<Vec<f64>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let vi = tsrvf.tangent_vectors.row(i);

            // Map back to sphere: exp_map(mu_unit, v_i)
            let qi_unit = exp_map_sphere(&mu_unit, &vi, &time);

            // Rescale by original norm
            let qi: Vec<f64> = qi_unit.iter().map(|&q| q * tsrvf.srsf_norms[i]).collect();

            // Reconstruct curve from SRSF using per-curve initial value
            srsf_inverse_unchecked(&qi, argvals, tsrvf.initial_values[i])
        })
        .collect();

    let mut result = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            result[(i, j)] = curves[i][j];
        }
    }
    result
}

/// Full TSRVF pipeline with configurable transport method.
///
/// Like [`tsrvf_transform`] but allows choosing the parallel transport method. Invalid input
/// gives the same NaN result; [`try_tsrvf_transform_with_method`] returns an error instead.
pub fn tsrvf_transform_with_method(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
    method: TransportMethod,
) -> TsrvfResult {
    try_tsrvf_transform_with_method(data, argvals, max_iter, tol, lambda, method)
        .unwrap_or_else(|_| nan_tsrvf(data.shape()))
}

/// Fallible counterpart of [`tsrvf_transform_with_method`]: same result on valid input.
///
/// # Errors
///
/// As [`try_karcher_mean`].
pub fn try_tsrvf_transform_with_method(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
    method: TransportMethod,
) -> Result<TsrvfResult, FdarError> {
    let karcher = try_karcher_mean(data, argvals, max_iter, tol, lambda)?;
    try_tsrvf_from_alignment_with_method(&karcher, argvals, method)
}

/// Compute TSRVF from a pre-computed Karcher mean with configurable transport.
///
/// - [`TransportMethod::LogMap`]: Uses `inv_exp_map(mu, qi)` directly (standard TSRVF).
/// - [`TransportMethod::SchildsLadder`]: Computes `v = -log_qi(mu)`, then transports
///   via Schild's ladder from qi to mu.
/// - [`TransportMethod::PoleLadder`]: Same but via pole ladder.
///
/// `v` lies on the geodesic `qi → mu`, so its exact parallel transport is
/// `log_mu(qi)`: all three methods agree up to round-off (the ladders are exact
/// for geodesic-aligned vectors on the sphere).
///
/// Input that [`try_tsrvf_from_alignment_with_method`] rejects gives the NaN result described in
/// [`tsrvf_from_alignment`].
pub fn tsrvf_from_alignment_with_method(
    karcher: &KarcherMeanResult,
    argvals: &[f64],
    method: TransportMethod,
) -> TsrvfResult {
    try_tsrvf_from_alignment_with_method(karcher, argvals, method)
        .unwrap_or_else(|_| nan_tsrvf(karcher.aligned_data.shape()))
}

/// Fallible counterpart of [`tsrvf_from_alignment_with_method`]: same result on valid input.
///
/// # Errors
///
/// As [`try_tsrvf_from_alignment`].
pub fn try_tsrvf_from_alignment_with_method(
    karcher: &KarcherMeanResult,
    argvals: &[f64],
    method: TransportMethod,
) -> Result<TsrvfResult, FdarError> {
    check_karcher(karcher, argvals)?;
    Ok(match method {
        TransportMethod::LogMap => log_map_tsrvf(karcher, argvals),
        _ => ladder_tsrvf(karcher, argvals, method),
    })
}

/// TSRVF with a ladder transport (not [`TransportMethod::LogMap`]).
fn ladder_tsrvf(
    karcher: &KarcherMeanResult,
    argvals: &[f64],
    method: TransportMethod,
) -> TsrvfResult {
    let (n, m) = karcher.aligned_data.shape();
    let aligned_srsf = srsf_transform(&karcher.aligned_data, argvals);
    let grid = WarpGrid::new(argvals);
    let aligned_srsf = smooth_aligned_srsfs(&aligned_srsf, &grid);
    let mean_srsf_smooth = grid.smooth(&karcher.mean_srsf);
    let time = grid.time;
    let mean_norm = l2_norm_l2(&mean_srsf_smooth, &time);

    let mu_unit: Vec<f64> = if mean_norm > 1e-10 {
        mean_srsf_smooth.iter().map(|&q| q / mean_norm).collect()
    } else {
        vec![0.0; m]
    };

    let srsf_norms: Vec<f64> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let qi = aligned_srsf.row(i);
            l2_norm_l2(&qi, &time)
        })
        .collect();

    let tangent_data: Vec<Vec<f64>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let qi = aligned_srsf.row(i);
            let qi_norm = srsf_norms[i];

            if qi_norm < 1e-10 || mean_norm < 1e-10 {
                return vec![0.0; m];
            }

            let qi_unit: Vec<f64> = qi.iter().map(|&q| q / qi_norm).collect();

            // Compute v = -log_qi(mu) — vector at qi pointing away from mu
            let v_at_qi = inv_exp_map_sphere(&qi_unit, &mu_unit, &time);
            let neg_v: Vec<f64> = v_at_qi.iter().map(|&x| -x).collect();

            // Transport from qi to mu
            match method {
                TransportMethod::SchildsLadder => {
                    parallel_transport_schilds(&neg_v, &qi_unit, &mu_unit, &time)
                }
                TransportMethod::PoleLadder => {
                    parallel_transport_pole(&neg_v, &qi_unit, &mu_unit, &time)
                }
                TransportMethod::LogMap => unreachable!(),
            }
        })
        .collect();

    let mut tangent_vectors = FdMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            tangent_vectors[(i, j)] = tangent_data[i][j];
        }
    }

    let initial_values: Vec<f64> = (0..n).map(|i| karcher.aligned_data[(i, 0)]).collect();

    TsrvfResult {
        tangent_vectors,
        mean: karcher.mean.clone(),
        mean_srsf: mean_srsf_smooth,
        mean_srsf_norm: mean_norm,
        srsf_norms,
        initial_values,
        gammas: karcher.gammas.clone(),
        converged: karcher.converged,
    }
}
