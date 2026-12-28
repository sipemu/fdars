//! Karcher (Frechet) mean computation in the elastic metric.

use super::checks::{check_band, check_curve_set, check_iterations, nan_karcher};
use super::optim::{check_grid, optimal_warp, WarpOptimConfig};
use super::set::apply_stored_warps;
use super::srsf::{reparameterize_curve_unchecked, srsf_inverse_unchecked, srsf_transform};
use super::{band_radius, KarcherMeanResult, KarcherTemplate};
use crate::error::FdarError;
use crate::fdata::mean_1d;
use crate::grid::{is_even_grid, uneven_cell_widths, weighted_point_sum};
use crate::helpers::linear_interp;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::utility::check_not_negative;
use crate::warp_grid::{gradient_on_grid, WarpGrid};
use crate::warping::{
    exp_map_sphere, inv_exp_map_sphere, invert_gamma_unchecked, l2_norm_l2, psi_to_gam,
};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

// Re-export srsf_single from srsf module for internal use
use super::srsf::srsf_single;

// ─── Helpers ─────────────────────────────────────────────────────────────────

/// One Karcher iteration on the Hilbert sphere: compute mean shooting vector and update mu.
///
/// Returns `true` if converged (vbar norm ≤ threshold).
fn karcher_sphere_step(mu: &mut Vec<f64>, psis: &[Vec<f64>], time: &[f64], step_size: f64) -> bool {
    let m = mu.len();
    let n = psis.len();
    let mut vbar = vec![0.0; m];
    for psi in psis {
        let v = inv_exp_map_sphere(mu, psi, time);
        for j in 0..m {
            vbar[j] += v[j];
        }
    }
    for j in 0..m {
        vbar[j] /= n as f64;
    }
    if l2_norm_l2(&vbar, time) <= 1e-8 {
        return true;
    }
    let scaled: Vec<f64> = vbar.iter().map(|&v| v * step_size).collect();
    *mu = exp_map_sphere(mu, &scaled, time);
    false
}

/// Karcher mean of warping functions on the Hilbert sphere, then invert.
/// Port of fdasrvf's `SqrtMeanInverse`, which takes every grid as even; here an uneven grid uses
/// its time points (GH #139).
pub(crate) fn sqrt_mean_inverse(gammas: &FdMatrix, argvals: &[f64]) -> Vec<f64> {
    let (n, m) = gammas.shape();
    let t0 = argvals[0];
    let t1 = argvals[m - 1];
    let domain = t1 - t0;

    let grid = WarpGrid::new(argvals);
    let time = &grid.time;
    let psis: Vec<Vec<f64>> = (0..n)
        .map(|i| grid.psi(&grid.to_unit(&gammas.row(i))))
        .collect();

    let mut mu = vec![0.0; m];
    for psi in &psis {
        for j in 0..m {
            mu[j] += psi[j];
        }
    }
    for j in 0..m {
        mu[j] /= n as f64;
    }

    for _ in 0..501 {
        if karcher_sphere_step(&mut mu, &psis, time, 0.3) {
            break;
        }
    }

    let gam_mu = psi_to_gam(&mu, time);
    let gam_inv = invert_gamma_unchecked(&gam_mu, time);
    gam_inv.iter().map(|&g| t0 + g * domain).collect()
}

/// Compute relative change between successive mean SRSFs.
///
/// Returns `‖q_new - q_old‖₂ / ‖q_old‖₂`, matching R's fdasrvf
/// `time_warping` convergence metric (unweighted discrete L2 norm).
pub(super) fn relative_change(q_old: &[f64], q_new: &[f64]) -> f64 {
    let diff_norm: f64 = q_old
        .iter()
        .zip(q_new.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let old_norm: f64 = q_old.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-10);
    diff_norm / old_norm
}

/// Align a single SRSF q2 to q1 and return (gamma, aligned_q).
///
/// `band = None` performs the full DP search; a finite `band` confines the warp
/// to a Sakoe–Chiba corridor of that grid-index radius.
#[cfg(test)]
pub(super) fn align_srsf_pair_banded(
    q1: &[f64],
    q2: &[f64],
    argvals: &[f64],
    lambda: f64,
    band: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let gamma = super::dp_alignment_core_banded(q1, q2, argvals, lambda, band);
    warp_srsf_by_gamma(q2, argvals, gamma)
}

/// Align a single SRSF q2 to q1 under a [`WarpOptimConfig`] and return
/// `(gamma, aligned_q)`. The plain DP config (`classic_dp`) is identical to
/// [`align_srsf_pair_banded`].
fn align_srsf_pair_cfg(
    q1: &[f64],
    q2: &[f64],
    argvals: &[f64],
    cfg: &WarpOptimConfig,
    band: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let gamma = optimal_warp(q1, q2, argvals, cfg, band);
    warp_srsf_by_gamma(q2, argvals, gamma)
}

/// `(γ, (q2∘γ)·√γ̇)` with γ̇ from finite differences.
fn warp_srsf_by_gamma(q2: &[f64], argvals: &[f64], gamma: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    // Warp q2 by gamma and adjust by sqrt(gamma')
    let q2_warped = reparameterize_curve_unchecked(q2, argvals, &gamma);

    // Compute gamma' via finite differences
    let m = gamma.len();
    let mut gamma_dot = vec![0.0; m];
    gamma_dot[0] = (gamma[1] - gamma[0]) / (argvals[1] - argvals[0]);
    for j in 1..(m - 1) {
        gamma_dot[j] = (gamma[j + 1] - gamma[j - 1]) / (argvals[j + 1] - argvals[j - 1]);
    }
    gamma_dot[m - 1] = (gamma[m - 1] - gamma[m - 2]) / (argvals[m - 1] - argvals[m - 2]);

    // q2_aligned = (q2 ∘ γ) * sqrt(γ')
    let q2_aligned: Vec<f64> = q2_warped
        .iter()
        .zip(gamma_dot.iter())
        .map(|(&q, &gd)| q * gd.max(0.0).sqrt())
        .collect();

    (gamma, q2_aligned)
}

/// Accumulate alignment results: store gammas and return the mean of aligned SRSFs.
fn accumulate_alignments(
    results: &[(Vec<f64>, Vec<f64>)],
    gammas: &mut FdMatrix,
    m: usize,
    n: usize,
) -> Vec<f64> {
    let mut mu_q_new = vec![0.0; m];
    for (i, (gamma, q_aligned)) in results.iter().enumerate() {
        for j in 0..m {
            gammas[(i, j)] = gamma[j];
            mu_q_new[j] += q_aligned[j];
        }
    }
    for j in 0..m {
        mu_q_new[j] /= n as f64;
    }
    mu_q_new
}

/// Select the SRSF closest to the pointwise mean as template. Returns (mu_q, mu_f).
pub(super) fn select_template(
    srsf_mat: &FdMatrix,
    data: &FdMatrix,
    argvals: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let (n, m) = srsf_mat.shape();
    let mnq = mean_1d(srsf_mat);
    let widths = uneven_cell_widths(argvals);
    let mut min_dist = f64::INFINITY;
    let mut min_idx = 0;
    for i in 0..n {
        let dist_sq = weighted_point_sum(m, widths.as_deref(), |j| {
            (srsf_mat[(i, j)] - mnq[j]).powi(2)
        });
        if dist_sq < min_dist {
            min_dist = dist_sq;
            min_idx = i;
        }
    }
    (srsf_mat.row(min_idx), data.row(min_idx))
}

/// Pre-centering: align all curves to template, compute inverse mean warp, re-center.
///
/// `data_srsfs` holds the pre-computed SRSF of each curve (invariant across the
/// whole Karcher iteration), so no SRSF transform is recomputed here.
fn pre_center_template(
    data_srsfs: &[Vec<f64>],
    mu_q: &[f64],
    mu: &[f64],
    argvals: &[f64],
    cfg: &WarpOptimConfig,
    band: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let n = data_srsfs.len();
    let m = argvals.len();
    let align_results: Vec<(Vec<f64>, Vec<f64>)> = iter_maybe_parallel!(0..n)
        .map(|i| align_srsf_pair_cfg(mu_q, &data_srsfs[i], argvals, cfg, band))
        .collect();

    let mut init_gammas = FdMatrix::zeros(n, m);
    for (i, (gamma, _)) in align_results.iter().enumerate() {
        for j in 0..m {
            init_gammas[(i, j)] = gamma[j];
        }
    }

    let gam_inv = sqrt_mean_inverse(&init_gammas, argvals);
    let mu_new = reparameterize_curve_unchecked(mu, argvals, &gam_inv);
    let mu_q_new = srsf_single(&mu_new, argvals);
    (mu_q_new, mu_new)
}

/// Post-convergence centering: center mean SRSF and warps via SqrtMeanInverse. The last value is the
/// centring warp.
fn post_center_results(
    data: &FdMatrix,
    mu_q: &[f64],
    final_gammas: &mut FdMatrix,
    argvals: &[f64],
) -> (Vec<f64>, Vec<f64>, FdMatrix, Vec<f64>) {
    let (n, m) = data.shape();
    let gam_inv = sqrt_mean_inverse(final_gammas, argvals);
    let gam_inv_dev = gradient_on_grid(&gam_inv, argvals);

    let mu_q_warped = reparameterize_curve_unchecked(mu_q, argvals, &gam_inv);
    let mu_q_centered: Vec<f64> = mu_q_warped
        .iter()
        .zip(gam_inv_dev.iter())
        .map(|(&q, &gd)| q * gd.max(0.0).sqrt())
        .collect();

    for i in 0..n {
        let gam_i: Vec<f64> = (0..m).map(|j| final_gammas[(i, j)]).collect();
        let gam_centered = reparameterize_curve_unchecked(&gam_i, argvals, &gam_inv);
        for j in 0..m {
            final_gammas[(i, j)] = gam_centered[j];
        }
    }

    let initial_mean = mean_1d(data);
    let mu = srsf_inverse_unchecked(&mu_q_centered, argvals, initial_mean[0]);
    let final_aligned = apply_stored_warps(data, final_gammas, argvals);
    (mu, mu_q_centered, final_aligned, gam_inv)
}

/// Downsample argvals and signal by `factor`, keeping first and last points.
pub(super) fn downsample_uniform(
    signal: &[f64],
    argvals: &[f64],
    factor: usize,
) -> (Vec<f64>, Vec<f64>) {
    let m = signal.len();
    if factor <= 1 || m <= 2 {
        return (signal.to_vec(), argvals.to_vec());
    }
    let mut sig = Vec::new();
    let mut arg = Vec::new();
    for i in (0..m).step_by(factor) {
        sig.push(signal[i]);
        arg.push(argvals[i]);
    }
    // Ensure last point is included
    if (m - 1) % factor != 0 {
        sig.push(signal[m - 1]);
        arg.push(argvals[m - 1]);
    }
    (sig, arg)
}

/// Upsample signal from coarse grid to fine grid via linear interpolation.
fn upsample_to_fine(coarse: &[f64], argvals_coarse: &[f64], argvals_fine: &[f64]) -> Vec<f64> {
    argvals_fine
        .iter()
        .map(|&t| linear_interp(argvals_coarse, coarse, t))
        .collect()
}

// ─── Karcher Mean ───────────────────────────────────────────────────────────

/// Compute the Karcher (Frechet) mean in the elastic metric.
///
/// Iteratively aligns all curves to the current mean estimate in SRSF space,
/// computes the pointwise mean of aligned SRSFs, and reconstructs the mean curve.
///
/// # Arguments
/// * `data` — Functional data matrix (n × m)
/// * `argvals` — Evaluation points (length m)
/// * `max_iter` — Maximum number of iterations
/// * `tol` — Convergence tolerance for the SRSF mean
///
/// # Returns
/// [`KarcherMeanResult`] with mean curve, warping functions, aligned data, and convergence info.
///
/// The returned `mean` is rebuilt from the mean SRSF (fdasrsf convention) and can
/// sit below the level of the aligned curves on noisy data; use
/// [`KarcherMeanResult::aligned_mean`] for the pointwise mean of `aligned_data`
/// (see [`KarcherMeanResult::mean`]).
///
/// `argvals` need not be evenly spaced: centring, derivatives and distances use the time points.
/// fdasrvf and fdasrsf take every grid as even, so their mean on an uneven grid is another, wrong
/// one. The coarse start on every fourth point is used on even grids only. Across a gap the warp can
/// bend only at grid points, and the mean is rebuilt from the slopes at both ends, so a gap that is
/// wide compared with the features of the curves limits the accuracy.
///
/// Input that [`try_karcher_mean`] rejects gives a result of the usual shape with every value NaN,
/// `n_iter = 0` and `converged = false`.
///
/// # Examples
///
/// ```
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
/// use fdars_core::alignment::karcher_mean;
///
/// let t: Vec<f64> = (0..50).map(|i| i as f64 / 49.0).collect();
/// let data = sim_fundata(20, &t, 3, EFunType::Fourier, EValType::Exponential, Some(42));
///
/// let result = karcher_mean(&data, &t, 20, 1e-4, 0.0);
/// assert_eq!(result.mean.len(), 50);
/// assert!(result.n_iter <= 20);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
) -> KarcherMeanResult {
    try_karcher_mean(data, argvals, max_iter, tol, lambda)
        .unwrap_or_else(|_| nan_karcher(data.shape()))
}

/// Fallible counterpart of [`karcher_mean`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no curves, fewer than 2 evaluation points,
///   `argvals` has not one value per column, or `max_iter` is 0.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is not strictly
///   increasing, `tol` is NaN, or `lambda` is negative.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{karcher_mean, try_karcher_mean};
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
///
/// let t: Vec<f64> = (0..30).map(|i| i as f64 / 29.0).collect();
/// let mut data = sim_fundata(5, &t, 3, EFunType::Fourier, EValType::Exponential, Some(42));
/// let mean = try_karcher_mean(&data, &t, 5, 1e-3, 0.0).unwrap();
/// assert_eq!(mean, karcher_mean(&data, &t, 5, 1e-3, 0.0));
///
/// // One NaN makes the mean of all curves unknown.
/// data[(2, 7)] = f64::NAN;
/// assert!(try_karcher_mean(&data, &t, 5, 1e-3, 0.0).is_err());
/// let nan = karcher_mean(&data, &t, 5, 1e-3, 0.0);
/// assert!(nan.mean.iter().all(|v| v.is_nan()) && !nan.converged);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_karcher_mean(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
) -> Result<KarcherMeanResult, FdarError> {
    try_karcher_mean_banded(data, argvals, max_iter, tol, lambda, 0.0)
}

/// Karcher (Fréchet) mean in the elastic metric, confining every alignment to a
/// Sakoe–Chiba band.
///
/// Identical to [`karcher_mean`] but each curve-to-mean alignment is restricted
/// to a diagonal corridor of half-width `band_frac` (fraction of the domain; on an
/// uneven grid a fraction of the grid points),
/// which bounds the per-alignment DP cost. The band is applied on every grid
/// (including the internal coarse-to-fine downsampled grid). `band_frac ≤ 0` or
/// `≥ 1` reproduces the unbanded [`karcher_mean`].
///
/// Input that [`try_karcher_mean_banded`] rejects gives a result of the usual shape with every value NaN,
/// `n_iter = 0` and `converged = false`.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean_banded(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
    band_frac: f64,
) -> KarcherMeanResult {
    try_karcher_mean_banded(data, argvals, max_iter, tol, lambda, band_frac)
        .unwrap_or_else(|_| nan_karcher(data.shape()))
}

/// Fallible counterpart of [`karcher_mean_banded`]: same result on valid input.
///
/// # Errors
///
/// As [`try_karcher_mean`], and [`FdarError::InvalidParameter`] if `band_frac` is NaN.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_karcher_mean_banded(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
    band_frac: f64,
) -> Result<KarcherMeanResult, FdarError> {
    check_karcher_input(data, argvals, max_iter, tol, lambda)?;
    check_band(band_frac)?;
    Ok(karcher_mean_impl(
        data,
        argvals,
        max_iter,
        tol,
        &WarpOptimConfig::classic_dp(lambda),
        band_frac,
    ))
}

fn check_karcher_input(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
) -> Result<(), FdarError> {
    check_curve_set(data, argvals)?;
    check_iterations(max_iter, tol)?;
    check_not_negative(lambda, "lambda")
}

/// [`try_karcher_mean`] with what is needed to align new curves as the last iteration aligned the
/// training curves.
pub(crate) fn try_karcher_mean_with_template(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
) -> Result<(KarcherMeanResult, KarcherTemplate), FdarError> {
    check_karcher_input(data, argvals, max_iter, tol, lambda)?;
    let cfg = WarpOptimConfig::classic_dp(lambda);
    Ok(karcher_mean_and_template(
        data, argvals, max_iter, tol, &cfg, 0.0,
    ))
}

/// Karcher (Fréchet) mean in the elastic metric with an opt-in Sakoe–Chiba band.
///
/// This is the ergonomic opt-in variant of [`karcher_mean`]. Pass `band_frac` to
/// control whether the exact or banded DP path is used:
///
/// - `None` (default): exact unbanded computation, **identical** to [`karcher_mean`].
///   Use this as the safe default when you do not need the banded approximation.
/// - `Some(0.0)`: treated as exact/unbanded (equivalent to `None`), because
///   `band_radius(0.0, m)` returns `None`.
/// - `Some(0.1)`: banded path with `band_frac = 0.1` — typically **4–6× faster** than
///   the unbanded path with a small band-approximation error. `band_frac` is a
///   Sakoe–Chiba band width expressed as a fraction of M (the number of evaluation
///   points).
/// - `Some(0.99)`: near-full band; produces output within `1e-12` of the unbanded
///   result whenever `ceil(band_frac * m) >= m - 1` (for `band_frac = 0.99`,
///   that means `m < 200`). For `m >= 200`, use `None` for exact results.
///
/// Existing callers of [`karcher_mean`] are unaffected; this wrapper adds a new
/// optional control path without changing any existing signature or default.
///
/// Input that [`try_karcher_mean_with_band`] rejects gives a result of the usual shape with every value NaN,
/// `n_iter = 0` and `converged = false`.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean_with_band(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
    band_frac: Option<f64>,
) -> KarcherMeanResult {
    karcher_mean_banded(
        data,
        argvals,
        max_iter,
        tol,
        lambda,
        band_frac.unwrap_or(0.0),
    )
}

/// Fallible counterpart of [`karcher_mean_with_band`]: same result on valid input.
///
/// # Errors
///
/// As [`try_karcher_mean_banded`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_karcher_mean_with_band(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
    band_frac: Option<f64>,
) -> Result<KarcherMeanResult, FdarError> {
    try_karcher_mean_banded(
        data,
        argvals,
        max_iter,
        tol,
        lambda,
        band_frac.unwrap_or(0.0),
    )
}

/// Karcher (Fréchet) mean in the elastic metric with a selectable warp
/// optimiser and in-objective warp penalty (fdasrvf `time_warping(optim_method,
/// penalty_method, lambda)`).
///
/// Every curve-to-mean alignment (pre-centering, coarse and fine iterations)
/// uses `cfg`. With `method = Dp` and `penalty = L2Gam` this is identical to
/// [`karcher_mean`]`(data, argvals, max_iter, tol, cfg.lambda)`.
///
/// # Errors
/// [`FdarError::InvalidDimension`] if `data` has no rows, `argvals` does not
/// match `data.ncols()` (or has < 2 points) or `max_iter` is 0;
/// [`FdarError::InvalidParameter`] for a non-increasing `argvals`, a NaN or
/// infinite value, a NaN `tol` or an invalid `cfg`.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{karcher_mean, karcher_mean_with_config, WarpOptimConfig,
///     WarpOptimMethod};
/// use fdars_core::simulation::{sim_fundata, EFunType, EValType};
///
/// let t: Vec<f64> = (0..40).map(|i| i as f64 / 39.0).collect();
/// let data = sim_fundata(8, &t, 3, EFunType::Fourier, EValType::Exponential, Some(1));
///
/// let classic = karcher_mean(&data, &t, 5, 1e-3, 0.0);
/// let same = karcher_mean_with_config(&data, &t, 5, 1e-3, &WarpOptimConfig::default()).unwrap();
/// assert_eq!(classic, same);
///
/// let mut cfg = WarpOptimConfig::default();
/// cfg.method = WarpOptimMethod::Rbfgs;
/// let rb = karcher_mean_with_config(&data, &t, 5, 1e-3, &cfg).unwrap();
/// assert_eq!(rb.mean.len(), 40);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean_with_config(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    cfg: &WarpOptimConfig,
) -> Result<KarcherMeanResult, FdarError> {
    karcher_mean_with_config_and_template(data, argvals, max_iter, tol, cfg).map(|(km, _)| km)
}

/// [`karcher_mean_with_config`] with the template for new curves.
pub(crate) fn karcher_mean_with_config_and_template(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    cfg: &WarpOptimConfig,
) -> Result<(KarcherMeanResult, KarcherTemplate), FdarError> {
    if data.nrows() == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 row".to_string(),
            actual: "0".to_string(),
        });
    }
    check_grid(argvals, data.ncols(), "data")?;
    cfg.validate()?;
    check_finite_input(data.as_slice(), "data")?;
    check_iterations(max_iter, tol)?;
    Ok(karcher_mean_and_template(
        data, argvals, max_iter, tol, cfg, 0.0,
    ))
}

pub(super) fn karcher_mean_impl(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    cfg: &WarpOptimConfig,
    band_frac: f64,
) -> KarcherMeanResult {
    karcher_mean_and_template(data, argvals, max_iter, tol, cfg, band_frac).0
}

fn karcher_mean_and_template(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    cfg: &WarpOptimConfig,
    band_frac: f64,
) -> (KarcherMeanResult, KarcherTemplate) {
    let (n, m) = data.shape();
    // Band radius on the full (fine) grid; the coarse phase derives its own.
    let fine_band = band_radius(band_frac, m);

    let srsf_mat = srsf_transform(data, argvals);
    // SRSFs of the raw curves are invariant across all Karcher iterations, so
    // compute them once and reuse instead of re-transforming every iteration.
    let data_srsfs: Vec<Vec<f64>> = (0..n).map(|i| srsf_mat.row(i)).collect();
    let (mut mu_q, mu) = select_template(&srsf_mat, data, argvals);
    let (mu_q_c, mu_c) = pre_center_template(&data_srsfs, &mu_q, &mu, argvals, cfg, fine_band);
    mu_q = mu_q_c;
    let mut mu = mu_c;

    let mut converged = false;
    let mut n_iter = 0;
    let mut final_gammas = FdMatrix::zeros(n, m);

    // Coarse-to-fine strategy: run initial iterations on downsampled grid
    // Only worthwhile for large grids with enough iterations to split. On an uneven grid every
    // fourth point is too coarse where the grid is sparse, and leaves a rough start.
    let coarse_factor = if m > 50 && max_iter >= 10 && is_even_grid(argvals) {
        4
    } else {
        1
    };
    let coarse_iters = if coarse_factor > 1 { max_iter / 2 } else { 0 };
    let fine_iters = max_iter - coarse_iters;

    // Phase 1: coarse iterations
    if coarse_iters > 0 {
        let (mu_q_coarse, argvals_coarse) = downsample_uniform(&mu_q, argvals, coarse_factor);
        let m_c = argvals_coarse.len();
        let coarse_band = band_radius(band_frac, m_c);
        let mut mu_q_c = mu_q_coarse;

        // Downsample all curves to coarse grid, then take their SRSFs once:
        // both are invariant across the coarse iterations.
        let coarse_srsfs: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let row = data.row(i);
                let coarse = downsample_uniform(&row, argvals, coarse_factor).0;
                srsf_single(&coarse, &argvals_coarse)
            })
            .collect();

        let mut coarse_gammas = FdMatrix::zeros(n, m_c);

        for iter in 0..coarse_iters {
            n_iter = iter + 1;

            let align_results: Vec<(Vec<f64>, Vec<f64>)> = iter_maybe_parallel!(0..n)
                .map(|i| {
                    align_srsf_pair_cfg(
                        &mu_q_c,
                        &coarse_srsfs[i],
                        &argvals_coarse,
                        cfg,
                        coarse_band,
                    )
                })
                .collect();

            let mu_q_new = accumulate_alignments(&align_results, &mut coarse_gammas, m_c, n);

            let rel = relative_change(&mu_q_c, &mu_q_new);
            if rel < tol {
                converged = true;
                mu_q_c = mu_q_new;
                break;
            }

            mu_q_c = mu_q_new;
        }

        // Upsample coarse mu_q to fine grid
        mu_q = upsample_to_fine(&mu_q_c, &argvals_coarse, argvals);
        mu = srsf_inverse_unchecked(&mu_q, argvals, mu[0]);
    }

    // Phase 2: fine iterations (or all iterations if m <= 50)
    if fine_iters > 0 {
        converged = false; // Fine phase must independently converge
    }
    let fine_start = n_iter;
    // What `final_gammas` align the curves to: the mean before its last update.
    let mut template = mu_q.clone();
    for iter in 0..fine_iters {
        n_iter = fine_start + iter + 1;

        let align_results: Vec<(Vec<f64>, Vec<f64>)> = iter_maybe_parallel!(0..n)
            .map(|i| align_srsf_pair_cfg(&mu_q, &data_srsfs[i], argvals, cfg, fine_band))
            .collect();

        let mu_q_new = accumulate_alignments(&align_results, &mut final_gammas, m, n);

        let rel = relative_change(&mu_q, &mu_q_new);
        if rel < tol {
            converged = true;
            template = std::mem::replace(&mut mu_q, mu_q_new);
            break;
        }

        template = std::mem::replace(&mut mu_q, mu_q_new);
        mu = srsf_inverse_unchecked(&mu_q, argvals, mu[0]);
    }

    // If coarse converged but no fine iterations ran, do one fine pass for final_gammas
    if converged && fine_start > 0 {
        let align_results: Vec<(Vec<f64>, Vec<f64>)> = iter_maybe_parallel!(0..n)
            .map(|i| align_srsf_pair_cfg(&mu_q, &data_srsfs[i], argvals, cfg, fine_band))
            .collect();
        let mu_q_new = accumulate_alignments(&align_results, &mut final_gammas, m, n);
        template = std::mem::replace(&mut mu_q, mu_q_new);
    }

    let (mu_final, mu_q_final, final_aligned, centering_warp) =
        post_center_results(data, &mu_q, &mut final_gammas, argvals);

    let karcher = KarcherMeanResult {
        mean: mu_final,
        mean_srsf: mu_q_final,
        gammas: final_gammas,
        aligned_data: final_aligned,
        n_iter,
        converged,
        aligned_srsfs: None,
    };
    let template = KarcherTemplate {
        srsf: template,
        centering_warp,
    };
    (karcher, template)
}
