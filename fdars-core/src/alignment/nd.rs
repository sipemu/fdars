//! Multidimensional (R^d) SRSF transforms and elastic alignment.

use super::checks::check_iterations;
use super::optim::{check_grid, lambda_factor, optimal_warp, WarpOptimConfig, WarpOptimMethod};
use super::rbfgs::{rbfgs_warp_multi, RbfgsParams};
use super::srsf::reparameterize_curve_unchecked;
use super::{
    band_radius, coprime_nbhd, dp_alignment_core, dp_edge_rslope_span, dp_edge_weight_core,
    dp_edge_weight_linear_core, dp_grid_solve_moves, dp_l2psi_penalty, dp_lambda_penalty,
    dp_linear::{dp_path_linear_channels, EdgeSlopes, LinearGrid},
    dp_linear_fast, dp_path_to_gamma, dp_prune_is_exact, refine_srsf_linear, DpEdgeCost, DpMoves,
    WarpObjectivePenalty,
};
use crate::error::FdarError;
use crate::grid::{
    fpca_weights, scale_columns, sqrt_cell_widths, uneven_cell_widths, unscale_columns,
    validate_argvals,
};
use crate::helpers::{cumulative_integral_stable, l2_distance};
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::{FdCurveSet, FdMatrix};
use crate::new_data::nan_matrix;
use crate::utility::{check_length, check_not_negative, check_not_zero};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Result of aligning multidimensional (R^d) curves.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AlignmentResultNd {
    /// Optimal warping function (length m), same for all dimensions.
    pub gamma: Vec<f64>,
    /// Aligned curve: d vectors, each length m.
    pub f_aligned: Vec<Vec<f64>>,
    /// Elastic distance after alignment.
    pub distance: f64,
}

/// Scale derivative vector at one point by 1/√‖f'‖, writing into result_dims.
#[inline]
fn srsf_scale_point(derivs: &[FdMatrix], result_dims: &mut [FdMatrix], i: usize, j: usize) {
    let d = derivs.len();
    let norm_sq: f64 = derivs.iter().map(|dd| dd[(i, j)].powi(2)).sum();
    let norm = norm_sq.sqrt();
    if norm.is_nan() {
        for dim in result_dims.iter_mut() {
            dim[(i, j)] = f64::NAN;
        }
    } else if norm < 1e-15 {
        for k in 0..d {
            result_dims[k][(i, j)] = 0.0;
        }
    } else {
        let scale = 1.0 / norm.sqrt();
        for k in 0..d {
            result_dims[k][(i, j)] = derivs[k][(i, j)] * scale;
        }
    }
}

/// Compute the SRSF transform for multidimensional (R^d) curves.
///
/// For f: \[0,1\] → R^d, the SRSF is q(t) = f'(t) / √‖f'(t)‖ where ‖·‖ is the
/// Euclidean norm in R^d. For d=1 this reduces to `sign(f') · √|f'|`.
///
/// # Arguments
/// * `data` — Set of n curves in R^d, each with m evaluation points
/// * `argvals` — Evaluation points (length m)
///
/// # Returns
/// `FdCurveSet` of SRSF values with the same shape as input.
///
/// Dimensions of different shapes, or an `argvals` that has not one finite, strictly increasing
/// value per evaluation point, make every value NaN. A NaN in a curve makes the points that use it
/// NaN in every dimension. [`try_srsf_transform_nd`] returns an error instead.
pub fn srsf_transform_nd(data: &FdCurveSet, argvals: &[f64]) -> FdCurveSet {
    if data.ndim() == 0 || data.ncurves() == 0 || data.npoints() == 0 {
        return data.clone();
    }
    if check_same_shape(data).is_err() || validate_argvals(argvals, data.npoints()).is_err() {
        let nan = |dim: &FdMatrix| nan_matrix(dim.nrows(), dim.ncols());
        return FdCurveSet {
            dims: data.dims.iter().map(nan).collect(),
        };
    }
    srsf_transform_nd_unchecked(data, argvals)
}

/// Fallible counterpart of [`srsf_transform_nd`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if there are no dimensions, no curves or fewer than 2
///   evaluation points, or the dimensions or `argvals` do not match.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_srsf_transform_nd(data: &FdCurveSet, argvals: &[f64]) -> Result<FdCurveSet, FdarError> {
    check_not_zero(data.ndim(), "data")?;
    check_same_shape(data)?;
    for dim in &data.dims {
        crate::utility::check_curves(dim, 2, "data")?;
    }
    validate_argvals(argvals, data.npoints())?;
    Ok(srsf_transform_nd_unchecked(data, argvals))
}

/// Require the same number of curves and points in every dimension.
fn check_same_shape(data: &FdCurveSet) -> Result<(), FdarError> {
    let shape = (data.ncurves(), data.npoints());
    match data.dims.iter().position(|dim| dim.shape() != shape) {
        None => Ok(()),
        Some(k) => Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: format!("{} x {} in every dimension", shape.0, shape.1),
            actual: format!(
                "{} x {} in dimension {k}",
                data.dims[k].nrows(),
                data.dims[k].ncols()
            ),
        }),
    }
}

fn srsf_transform_nd_unchecked(data: &FdCurveSet, argvals: &[f64]) -> FdCurveSet {
    let d = data.ndim();
    let n = data.ncurves();
    let m = data.npoints();

    let derivs: Vec<FdMatrix> = data
        .dims
        .iter()
        .map(|dim_mat| crate::fdata::slopes_between_neighbours(dim_mat, argvals))
        .collect();

    let mut result_dims: Vec<FdMatrix> = (0..d).map(|_| FdMatrix::zeros(n, m)).collect();
    for i in 0..n {
        for j in 0..m {
            srsf_scale_point(&derivs, &mut result_dims, i, j);
        }
    }

    FdCurveSet { dims: result_dims }
}

/// Reconstruct an R^d curve from its SRSF.
///
/// Given d-dimensional SRSF vectors and initial point f0, reconstructs:
/// `f_k(t) = f0_k + ∫₀ᵗ q_k(s) · ‖q(s)‖ ds` for each dimension k.
///
/// # Arguments
/// * `q` — SRSF: d vectors, each length m
/// * `argvals` — Evaluation points (length m)
/// * `f0` — Initial values in R^d (length d)
///
/// # Returns
/// Reconstructed curve: d vectors, each length m.
///
/// Lengths that do not match and an `argvals` that is not strictly increasing make every value NaN, a NaN in `q` the values from there on.
/// [`try_srsf_inverse_nd`] returns an error instead.
pub fn srsf_inverse_nd(q: &[Vec<f64>], argvals: &[f64], f0: &[f64]) -> Vec<Vec<f64>> {
    let d = q.len();
    if d == 0 {
        return Vec::new();
    }
    let m = q[0].len();
    if q.iter().any(|qk| qk.len() != m)
        || f0.len() != d
        || (m > 0 && validate_argvals(argvals, m).is_err())
    {
        return q.iter().map(|qk| vec![f64::NAN; qk.len()]).collect();
    }
    if m == 0 {
        return vec![Vec::new(); d];
    }

    // Compute ||q(t)|| at each time point
    let norms: Vec<f64> = (0..m)
        .map(|j| {
            let norm_sq: f64 = q.iter().map(|qk| qk[j].powi(2)).sum();
            norm_sq.sqrt()
        })
        .collect();

    // For each dimension, integrand = q_k(t) * ||q(t)||
    let mut result = Vec::with_capacity(d);
    for k in 0..d {
        let integrand: Vec<f64> = (0..m).map(|j| q[k][j] * norms[j]).collect();
        let integral = cumulative_integral_stable(&integrand, argvals);
        let curve: Vec<f64> = integral.iter().map(|&v| f0[k] + v).collect();
        result.push(curve);
    }

    result
}

/// Fallible counterpart of [`srsf_inverse_nd`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `q` is empty, or its vectors, `argvals` or `f0` do not
///   match.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not strictly
///   increasing.
pub fn try_srsf_inverse_nd(
    q: &[Vec<f64>],
    argvals: &[f64],
    f0: &[f64],
) -> Result<Vec<Vec<f64>>, FdarError> {
    check_not_zero(q.len(), "q")?;
    let m = q[0].len();
    check_not_zero(m, "q")?;
    for qk in q {
        check_length(qk.len(), m, "q")?;
        check_finite_input(qk, "q")?;
    }
    validate_argvals(argvals, m)?;
    check_length(f0.len(), q.len(), "f0")?;
    check_finite_input(f0, "f0")?;
    Ok(srsf_inverse_nd(q, argvals, f0))
}

/// Core DP alignment for R^d SRSFs with the default DP engine (fdasrvf
/// 2.6.0's `nbhd_dim = 10`, piecewise-linear edge cost) and the first-order
/// `L2Gam` penalty: the edge weight is summed over the d coordinates, each
/// normalised to unit Euclidean norm. `d = 1` is the 1-D DP.
fn dp_alignment_core_nd(
    q1: &[Vec<f64>],
    q2: &[Vec<f64>],
    argvals: &[f64],
    lambda: f64,
) -> Vec<f64> {
    if q1.len() == 1 {
        return dp_alignment_core(&q1[0], &q2[0], argvals, lambda);
    }
    let cfg = WarpOptimConfig::default();
    let o = NdDpOpts {
        nbhd_dim: cfg.nbhd_dim,
        dp_scl: cfg.dp_scl,
        dp_cost: cfg.dp_cost,
        dp_prune: cfg.dp_prune,
        l2psi: false,
        lambda,
        band: None,
    };
    dp_alignment_core_nd_opts(q1, q2, argvals, &o)
}

/// DP options of the R^d shared-warp DP (the DP fields of
/// [`WarpOptimConfig`] plus the effective penalty weight and band).
#[derive(Clone, Copy)]
struct NdDpOpts {
    nbhd_dim: usize,
    dp_scl: usize,
    dp_cost: DpEdgeCost,
    dp_prune: bool,
    l2psi: bool,
    lambda: f64,
    band: Option<usize>,
}

/// R^d DP with the full option set: every coordinate's SRSF normalised to
/// unit Euclidean norm (as [`dp_alignment_core_nd`]), the edge weight
/// (piecewise-constant or -linear, optionally on `dp_scl`-refined SRSFs)
/// summed over coordinates, plus the `L2Gam` / `L2Psi` edge penalty, within
/// an optional Sakoe–Chiba band.
fn dp_alignment_core_nd_opts(
    q1: &[Vec<f64>],
    q2: &[Vec<f64>],
    argvals: &[f64],
    o: &NdDpOpts,
) -> Vec<f64> {
    let m = argvals.len();
    if m < 2 || q1.is_empty() {
        return argvals.to_vec();
    }
    let s = o.dp_scl.max(1);
    let prep = |q: &[Vec<f64>]| -> Vec<Vec<f64>> {
        q.iter()
            .map(|qk| {
                let norm = qk.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-10);
                let qn: Vec<f64> = qk.iter().map(|&v| v / norm).collect();
                if s > 1 {
                    refine_srsf_linear(&qn, s)
                } else {
                    qn
                }
            })
            .collect()
    };
    let (r1, r2) = (prep(q1), prep(q2));
    let nbhd = coprime_nbhd(o.nbhd_dim);
    let moves = DpMoves {
        nbhd: &nbhd,
        prune: o.dp_prune && dp_prune_is_exact(argvals, o.lambda),
    };
    let penalty = |sc, tc, sr, tr| {
        if o.l2psi {
            dp_l2psi_penalty(argvals, sc, tc, sr, tr, o.lambda)
        } else {
            dp_lambda_penalty(argvals, sc, tc, sr, tr, o.lambda)
        }
    };
    if o.dp_cost == DpEdgeCost::PiecewiseLinear && dp_linear_fast() {
        // Lane-parallel fill (GH #103), bit-identical to the closure below.
        let (c1, c2): (Vec<&[f64]>, Vec<&[f64]>) = (
            r1.iter().map(Vec::as_slice).collect(),
            r2.iter().map(Vec::as_slice).collect(),
        );
        let grid = LinearGrid {
            argvals,
            nrows: m,
            ncols: m,
            row_off: 0,
            col_off: 0,
            slopes: EdgeSlopes::General,
        };
        let path = dp_path_linear_channels(&c1, &c2, grid, o.band, moves, s, true, penalty);
        return dp_path_to_gamma(&path, argvals);
    }
    let weight = match o.dp_cost {
        DpEdgeCost::PiecewiseLinear => dp_edge_weight_linear_core,
        _ => dp_edge_weight_core,
    };
    let path = dp_grid_solve_moves(m, m, o.band, moves, |sr, sc, tr, tc| {
        let (rs, span) = dp_edge_rslope_span(argvals, sc, tc, sr, tr);
        let data: f64 = r1
            .iter()
            .zip(&r2)
            .map(|(a, b)| weight(a, b, sc * s, tc * s, sr * s, tr * s, rs, span))
            .sum();
        data + penalty(sc, tc, sr, tr)
    });
    dp_path_to_gamma(&path, argvals)
}

/// Optimal shared warp of the R^d SRSFs `q2` → `q1` under `cfg` (validated).
///
/// `d = 1` is the 1-D optimiser (as the classic R^d DP delegates to the 1-D
/// DP). For `d > 1`: DP runs [`dp_alignment_core_nd_opts`] with `cfg`'s DP
/// options (the defaults reproduce [`dp_alignment_core_nd`]); RBFGS runs the multi-channel solver (data
/// term summed over coordinates) seeded by the R^d DP with `cfg`'s DP options
/// on its coarse grid.
fn optimal_warp_nd(
    q1: &[Vec<f64>],
    q2: &[Vec<f64>],
    argvals: &[f64],
    cfg: &WarpOptimConfig,
) -> Vec<f64> {
    let d = q1.len();
    if d == 1 {
        return optimal_warp(&q1[0], &q2[0], argvals, cfg, None);
    }
    let band = band_radius(cfg.band_frac, argvals.len());
    let c1: Vec<&[f64]> = q1.iter().map(Vec::as_slice).collect();
    let c2: Vec<&[f64]> = q2.iter().map(Vec::as_slice).collect();
    let phi = || lambda_factor(&c1, &c2, cfg.scl, d as f64);
    let lambda = cfg.native_lambda(cfg.method, phi);
    let dp_opts = |lambda: f64, band: Option<usize>| NdDpOpts {
        nbhd_dim: cfg.nbhd_dim,
        dp_scl: cfg.dp_scl,
        dp_cost: cfg.dp_cost,
        dp_prune: cfg.dp_prune,
        l2psi: lambda > 0.0 && cfg.penalty != WarpObjectivePenalty::L2Gam,
        lambda,
        band,
    };
    match cfg.method {
        WarpOptimMethod::Dp => dp_alignment_core_nd_opts(q1, q2, argvals, &dp_opts(lambda, band)),
        WarpOptimMethod::Rbfgs => {
            let mut p = RbfgsParams::from_cfg(cfg, lambda, band);
            if cfg.lambda_scale != super::WarpLambdaScale::Native {
                // The seed DP reads the weight in the DP convention.
                p.seed_lambda = cfg.native_lambda(WarpOptimMethod::Dp, phi);
            }
            let seed_lambda = p.seed_lambda;
            rbfgs_warp_multi(&c1, &c2, argvals, &p, |q1c, q2c, tc, cband| {
                dp_alignment_core_nd_opts(q1c, q2c, tc, &dp_opts(seed_lambda, cband))
            })
        }
    }
}

/// Align an R^d curve f2 to f1 using the elastic framework.
///
/// Finds the optimal warping γ (shared across all dimensions) such that
/// f2∘γ is as close as possible to f1 in the elastic metric.
///
/// # Arguments
/// * `f1` — Target curves (d dimensions)
/// * `f2` — Curves to align (d dimensions)
/// * `argvals` — Evaluation points (length m)
/// * `lambda` — Penalty weight (0.0 = no penalty)
///
/// Only the first curve of each set is aligned. Input that [`try_elastic_align_pair_nd`] rejects
/// makes the warp, the aligned curve (`f2.ndim()` vectors) and the distance NaN.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::elastic_align_pair_nd;
/// use fdars_core::matrix::{FdCurveSet, FdMatrix};
///
/// // The same half circle, passed with constant and with increasing speed.
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let half_circle = |speed: fn(f64) -> f64| {
///     let angle: Vec<f64> = t.iter().map(|&t| 3.0 * speed(t)).collect();
///     let dim = |f: fn(f64) -> f64| angle.iter().map(|&a| f(a)).collect::<Vec<f64>>();
///     let dim = |f| FdMatrix::from_column_major(dim(f), 1, 101).unwrap();
///     FdCurveSet::from_dims(vec![dim(f64::cos), dim(f64::sin)]).unwrap()
/// };
/// let steady = half_circle(|t| t);
/// let faster = half_circle(|t| (t + t * t) / 2.0);
/// let r = elastic_align_pair_nd(&steady, &faster, &t, 0.0);
/// assert!(r.distance < 0.1);
/// for (d, aligned) in r.f_aligned.iter().enumerate() {
///     let target = steady.dims[d].row(0);
///     assert!(aligned.iter().zip(&target).all(|(a, b)| (a - b).abs() < 0.03));
/// }
/// ```
pub fn elastic_align_pair_nd(
    f1: &FdCurveSet,
    f2: &FdCurveSet,
    argvals: &[f64],
    lambda: f64,
) -> AlignmentResultNd {
    let nan = || vec![f64::NAN; argvals.len()];
    try_elastic_align_pair_nd(f1, f2, argvals, lambda).unwrap_or_else(|_| AlignmentResultNd {
        gamma: nan(),
        f_aligned: vec![nan(); f2.ndim()],
        distance: f64::NAN,
    })
}

/// Fallible counterpart of [`elastic_align_pair_nd`]: same result on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if a set is empty, the sets, their dimensions or `argvals` do
///   not match, or there are fewer than 2 evaluation points.
/// * [`FdarError::InvalidParameter`] if a value of the first curves is NaN or infinite, `argvals`
///   is not strictly increasing, or `lambda` is negative.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{elastic_align_pair_nd, try_elastic_align_pair_nd};
/// use fdars_core::matrix::{FdCurveSet, FdMatrix};
///
/// let t: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let dim = |c: f64| {
///     let x: Vec<f64> = t.iter().map(|&s| (6.0 * (s - c)).sin()).collect();
///     FdMatrix::from_slice(&x, 1, 20).unwrap()
/// };
/// let f1 = FdCurveSet::from_dims(vec![dim(0.0), dim(0.5)]).unwrap();
/// let f2 = FdCurveSet::from_dims(vec![dim(0.1), dim(0.6)]).unwrap();
/// let r = try_elastic_align_pair_nd(&f1, &f2, &t, 0.0).unwrap();
/// assert_eq!(r, elastic_align_pair_nd(&f1, &f2, &t, 0.0));
///
/// // A curve in the plane and one on the line have no common alignment.
/// let line = FdCurveSet::from_dims(vec![dim(0.1)]).unwrap();
/// assert!(try_elastic_align_pair_nd(&f1, &line, &t, 0.0).is_err());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_elastic_align_pair_nd(
    f1: &FdCurveSet,
    f2: &FdCurveSet,
    argvals: &[f64],
    lambda: f64,
) -> Result<AlignmentResultNd, FdarError> {
    check_nd_pair(f1, f2, argvals)?;
    check_not_negative(lambda, "lambda")?;
    Ok(align_pair_nd_classic(f1, f2, argvals, lambda))
}

/// [`elastic_align_pair_nd`] without input checks.
fn align_pair_nd_classic(
    f1: &FdCurveSet,
    f2: &FdCurveSet,
    argvals: &[f64],
    lambda: f64,
) -> AlignmentResultNd {
    align_pair_nd_impl(f1, f2, argvals, |q1, q2| {
        dp_alignment_core_nd(q1, q2, argvals, lambda)
    })
}

/// [`elastic_align_pair_nd`] with a configurable warp optimiser
/// ([`WarpOptimConfig`]): Riemannian L-BFGS (data term summed over the
/// coordinates, started from the R^d DP on a coarse grid), the DP options
/// `nbhd_dim` / `dp_scl` / `dp_cost` / `dp_prune`, the `L2Psi` penalty, a
/// Sakoe–Chiba band ([`WarpOptimConfig::band_frac`]) and the λ conversion
/// ([`WarpOptimConfig::lambda_scale`]). The warp is shared by all `d`
/// coordinates; only the first curve of each set is aligned (as
/// [`elastic_align_pair_nd`]).
///
/// [`WarpOptimConfig::default`] with `lambda` set gives exactly
/// [`elastic_align_pair_nd`]`(f1, f2, argvals, lambda)`.
///
/// # Errors
/// [`FdarError::InvalidDimension`] if the sets differ in dimension or number
/// of points, are empty, or `argvals` does not match (or has < 2 points);
/// [`FdarError::InvalidParameter`] for a non-increasing `argvals`, a NaN or
/// infinite value or an invalid `cfg` ([`WarpOptimConfig::validate`]).
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{
///     elastic_align_pair_nd, elastic_align_pair_nd_with_config, WarpOptimConfig,
///     WarpOptimMethod,
/// };
/// use fdars_core::matrix::{FdCurveSet, FdMatrix};
///
/// let m = 60;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let curve = |g: &dyn Fn(f64) -> f64| {
///     let x: Vec<f64> = t.iter().map(|&s| (6.0 * g(s)).sin()).collect();
///     let y: Vec<f64> = t.iter().map(|&s| (4.0 * g(s)).cos() + g(s)).collect();
///     FdCurveSet::from_dims(vec![
///         FdMatrix::from_slice(&x, 1, m).unwrap(),
///         FdMatrix::from_slice(&y, 1, m).unwrap(),
///     ])
///     .unwrap()
/// };
/// let f1 = curve(&|s| s);
/// let f2 = curve(&|s| s + 0.15 * s * (1.0 - s)); // same curve, warped
///
/// let dp = elastic_align_pair_nd_with_config(&f1, &f2, &t, &WarpOptimConfig::default()).unwrap();
/// assert_eq!(dp, elastic_align_pair_nd(&f1, &f2, &t, 0.0));
///
/// let mut cfg = WarpOptimConfig::default();
/// cfg.method = WarpOptimMethod::Rbfgs;
/// let rb = elastic_align_pair_nd_with_config(&f1, &f2, &t, &cfg).unwrap();
/// assert!(rb.gamma.windows(2).all(|w| w[1] >= w[0]));
/// assert!(rb.distance < dp.distance);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_align_pair_nd_with_config(
    f1: &FdCurveSet,
    f2: &FdCurveSet,
    argvals: &[f64],
    cfg: &WarpOptimConfig,
) -> Result<AlignmentResultNd, FdarError> {
    check_nd_pair(f1, f2, argvals)?;
    cfg.validate()?;
    Ok(align_pair_nd_impl(f1, f2, argvals, |q1, q2| {
        optimal_warp_nd(q1, q2, argvals, cfg)
    }))
}

/// Elastic distance between two R^d curves under a [`WarpOptimConfig`]
/// (see [`elastic_align_pair_nd_with_config`]).
///
/// # Errors
/// As [`elastic_align_pair_nd_with_config`].
#[must_use = "expensive computation whose result should not be discarded"]
pub fn elastic_distance_nd_with_config(
    f1: &FdCurveSet,
    f2: &FdCurveSet,
    argvals: &[f64],
    cfg: &WarpOptimConfig,
) -> Result<f64, FdarError> {
    elastic_align_pair_nd_with_config(f1, f2, argvals, cfg).map(|r| r.distance)
}

/// Shape and value checks of an R^d curve pair (the first curve of each set).
fn check_nd_pair(f1: &FdCurveSet, f2: &FdCurveSet, argvals: &[f64]) -> Result<(), FdarError> {
    let (d, m) = (f1.ndim(), f1.npoints());
    if d == 0 || f1.ncurves() == 0 || f2.ncurves() == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "f1/f2",
            expected: "at least one dimension and one curve".to_string(),
            actual: format!("d={d}, n1={}, n2={}", f1.ncurves(), f2.ncurves()),
        });
    }
    if f2.ndim() != d || f2.npoints() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "f2",
            expected: format!("d={d}, m={m}"),
            actual: format!("d={}, m={}", f2.ndim(), f2.npoints()),
        });
    }
    check_same_shape(f1)?;
    check_same_shape(f2)?;
    check_grid(argvals, m, "f1")?;
    for (set, parameter) in [(f1, "f1"), (f2, "f2")] {
        for dim in &set.dims {
            check_finite_input(&dim.row(0), parameter)?;
        }
    }
    Ok(())
}

/// Shared body of the R^d pair alignment: SRSFs, the warp from
/// `warp(q1, q2)`, the warped curve and the post-alignment distance.
fn align_pair_nd_impl<W>(
    f1: &FdCurveSet,
    f2: &FdCurveSet,
    argvals: &[f64],
    warp: W,
) -> AlignmentResultNd
where
    W: Fn(&[Vec<f64>], &[Vec<f64>]) -> Vec<f64>,
{
    let d = f1.ndim();
    let m = f1.npoints();

    // Compute SRSFs
    let q1_set = srsf_transform_nd(f1, argvals);
    let q2_set = srsf_transform_nd(f2, argvals);

    // Extract first curve from each dimension
    let q1: Vec<Vec<f64>> = q1_set.dims.iter().map(|dm| dm.row(0)).collect();
    let q2: Vec<Vec<f64>> = q2_set.dims.iter().map(|dm| dm.row(0)).collect();

    // Shared warp (classic: DP with the cost summed over dimensions)
    let gamma = warp(&q1, &q2);

    // Apply warping to f2 in each dimension
    let f_aligned: Vec<Vec<f64>> = f2
        .dims
        .iter()
        .map(|dm| {
            let row = dm.row(0);
            reparameterize_curve_unchecked(&row, argvals, &gamma)
        })
        .collect();

    // Compute elastic distance: sum of squared L2 distances between aligned SRSFs
    let f_aligned_set = {
        let dims: Vec<FdMatrix> = f_aligned
            .iter()
            .map(|fa| {
                FdMatrix::from_slice(fa, 1, m).expect("dimension invariant: data.len() == n * m")
            })
            .collect();
        FdCurveSet { dims }
    };
    let q_aligned = srsf_transform_nd(&f_aligned_set, argvals);
    let weights = fpca_weights(argvals);

    let mut dist_sq = 0.0;
    for k in 0..d {
        let q1k = q1_set.dims[k].row(0);
        let qak = q_aligned.dims[k].row(0);
        let d_k = l2_distance(&q1k, &qak, &weights);
        dist_sq += d_k * d_k;
    }

    AlignmentResultNd {
        gamma,
        f_aligned,
        distance: dist_sq.sqrt(),
    }
}

/// Elastic distance between two R^d curves.
///
/// Aligns f2 to f1 and returns the post-alignment SRSF distance. NaN for input that
/// [`try_elastic_distance_nd`] rejects.
pub fn elastic_distance_nd(f1: &FdCurveSet, f2: &FdCurveSet, argvals: &[f64], lambda: f64) -> f64 {
    elastic_align_pair_nd(f1, f2, argvals, lambda).distance
}

/// Fallible counterpart of [`elastic_distance_nd`]: same distance on valid input.
///
/// # Errors
///
/// As [`try_elastic_align_pair_nd`].
pub fn try_elastic_distance_nd(
    f1: &FdCurveSet,
    f2: &FdCurveSet,
    argvals: &[f64],
    lambda: f64,
) -> Result<f64, FdarError> {
    try_elastic_align_pair_nd(f1, f2, argvals, lambda).map(|r| r.distance)
}

// ─── Karcher Mean for N-d Curves ─────────────────────────────────────────

/// Result of the Karcher mean computation for multidimensional (R^d) curves.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct KarcherMeanResultNd {
    /// Karcher mean curve: d vectors of length m.
    pub mean: Vec<Vec<f64>>,
    /// SRSF of the Karcher mean: d vectors of length m.
    pub mean_srsf: Vec<Vec<f64>>,
    /// Final warping functions (n x m).
    pub gammas: FdMatrix,
    /// Curves aligned to the mean: d matrices, each n x m.
    pub aligned_data: Vec<FdMatrix>,
    /// Number of iterations used.
    pub n_iter: usize,
    /// Whether the algorithm converged.
    pub converged: bool,
}

/// Result of PCA on aligned multidimensional (R^d) curves.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PcaNdResult {
    /// PC scores (n x ncomp).
    pub scores: FdMatrix,
    /// Principal components per dimension: d matrices, each ncomp x m.
    pub components: Vec<FdMatrix>,
    /// Explained variance for each component.
    pub explained_variance: Vec<f64>,
    /// Cumulative proportion of variance explained.
    pub cumulative_variance: Vec<f64>,
    /// Covariance eigenvalues (same as explained_variance for convenience).
    pub covariance_eigenvalues: Vec<f64>,
}

/// Compute SRSF for a single R^d curve (d vectors of length m).
fn srsf_single_nd(curve: &[Vec<f64>], argvals: &[f64]) -> Vec<Vec<f64>> {
    let m = argvals.len();
    let dims: Vec<FdMatrix> = curve
        .iter()
        .map(|c| FdMatrix::from_slice(c, 1, m).expect("dimension invariant: data.len() == n * m"))
        .collect();
    let cs = FdCurveSet { dims };
    let q_set = srsf_transform_nd(&cs, argvals);
    q_set.dims.iter().map(|dm| dm.row(0)).collect()
}

/// Compute the relative change between two N-d mean SRSFs.
fn relative_change_nd(old: &[Vec<f64>], new: &[Vec<f64>]) -> f64 {
    let mut diff_sq = 0.0;
    let mut old_sq = 0.0;
    for (qo, qn) in old.iter().zip(new.iter()) {
        for (&a, &b) in qo.iter().zip(qn.iter()) {
            diff_sq += (a - b).powi(2);
            old_sq += a * a;
        }
    }
    diff_sq.sqrt() / old_sq.sqrt().max(1e-10)
}

/// Select the curve whose SRSF is closest to the pointwise mean SRSF.
///
/// Returns the index of the template curve.
fn select_template_nd(data: &[FdCurveSet], srsfs: &[Vec<Vec<f64>>], argvals: &[f64]) -> usize {
    let n = data.len();
    let d = srsfs[0].len();
    let m = srsfs[0][0].len();

    // Compute pointwise mean SRSF
    let mut mean_q: Vec<Vec<f64>> = vec![vec![0.0; m]; d];
    for q in srsfs {
        for k in 0..d {
            for j in 0..m {
                mean_q[k][j] += q[k][j];
            }
        }
    }
    for k in 0..d {
        for j in 0..m {
            mean_q[k][j] /= n as f64;
        }
    }

    // Find curve closest to mean
    let widths = uneven_cell_widths(argvals);
    let weighted = |j: usize, v: f64| widths.as_ref().map_or(v, |w| w[j] * v);
    let mut min_dist = f64::INFINITY;
    let mut min_idx = 0;
    for (i, q) in srsfs.iter().enumerate() {
        let mut dist_sq = 0.0;
        for k in 0..d {
            for j in 0..m {
                dist_sq += weighted(j, (q[k][j] - mean_q[k][j]).powi(2));
            }
        }
        if dist_sq < min_dist {
            min_dist = dist_sq;
            min_idx = i;
        }
    }
    min_idx
}

/// Validate inputs for `karcher_mean_nd` and return (n, d, m).
fn karcher_mean_nd_validate(
    data: &[FdCurveSet],
    argvals: &[f64],
) -> Result<(usize, usize, usize), FdarError> {
    let n = data.len();
    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 2 curves".to_string(),
            actual: format!("{n}"),
        });
    }
    let d = data[0].ndim();
    let m = data[0].npoints();
    if d == 0 || m < 2 || argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "data/argvals",
            expected: format!("d > 0, m >= 2, argvals.len() == m (m={m})"),
            actual: format!("d={d}, m={m}, argvals.len()={}", argvals.len()),
        });
    }
    validate_argvals(argvals, m)?;
    for (i, cs) in data.iter().enumerate() {
        if cs.ndim() != d || cs.npoints() != m {
            return Err(FdarError::InvalidDimension {
                parameter: "data",
                expected: format!("all curves d={d}, m={m}"),
                actual: format!("curve {i}: d={}, m={}", cs.ndim(), cs.npoints()),
            });
        }
        check_same_shape(cs)?;
        check_not_zero(cs.ncurves(), "data")?;
        for dim in &cs.dims {
            check_finite_input(&dim.row(0), "data")?;
        }
    }
    Ok((n, d, m))
}

/// Align all curves to current mean and accumulate mean SRSF.
///
/// Returns per-curve (gamma, f_aligned) pairs and the accumulated new mean SRSF.
fn karcher_mean_nd_align_step<A>(
    curves: &[Vec<Vec<f64>>],
    mu_f: &[Vec<f64>],
    argvals: &[f64],
    align: &A,
    n: usize,
    d: usize,
    m: usize,
) -> (Vec<(Vec<f64>, Vec<Vec<f64>>)>, Vec<Vec<f64>>)
where
    A: Fn(&FdCurveSet, &FdCurveSet) -> AlignmentResultNd + Sync,
{
    let align_results: Vec<(Vec<f64>, Vec<Vec<f64>>)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let mean_cs = {
                let dims: Vec<FdMatrix> = mu_f
                    .iter()
                    .map(|v| {
                        FdMatrix::from_slice(v, 1, m)
                            .expect("dimension invariant: data.len() == n * m")
                    })
                    .collect();
                FdCurveSet { dims }
            };
            let curve_cs = {
                let dims: Vec<FdMatrix> = curves[i]
                    .iter()
                    .map(|v| {
                        FdMatrix::from_slice(v, 1, m)
                            .expect("dimension invariant: data.len() == n * m")
                    })
                    .collect();
                FdCurveSet { dims }
            };
            let result = align(&mean_cs, &curve_cs);
            (result.gamma, result.f_aligned)
        })
        .collect();

    // Accumulate mean SRSF
    let mut new_mu_q: Vec<Vec<f64>> = vec![vec![0.0; m]; d];
    for (_gamma, f_aligned) in &align_results {
        let q_aligned = srsf_single_nd(f_aligned, argvals);
        for k in 0..d {
            for j in 0..m {
                new_mu_q[k][j] += q_aligned[k][j];
            }
        }
    }
    for k in 0..d {
        for j in 0..m {
            new_mu_q[k][j] /= n as f64;
        }
    }

    (align_results, new_mu_q)
}

/// Store gammas from align_results into the gammas matrix.
fn karcher_mean_nd_store_gammas(
    gammas: &mut FdMatrix,
    align_results: &[(Vec<f64>, Vec<Vec<f64>>)],
    m: usize,
) {
    for (i, (gamma, _)) in align_results.iter().enumerate() {
        for j in 0..m {
            gammas[(i, j)] = gamma[j];
        }
    }
}

/// Recompute aligned data and mean after post-centering warps.
fn karcher_mean_nd_recompute_aligned(
    curves: &[Vec<Vec<f64>>],
    gammas: &FdMatrix,
    argvals: &[f64],
    n: usize,
    d: usize,
    m: usize,
) -> (Vec<FdMatrix>, Vec<Vec<f64>>) {
    let mut aligned_data: Vec<FdMatrix> = (0..d).map(|_| FdMatrix::zeros(n, m)).collect();
    for i in 0..n {
        let gamma_i: Vec<f64> = (0..m).map(|j| gammas[(i, j)]).collect();
        for k in 0..d {
            let f_aligned = reparameterize_curve_unchecked(&curves[i][k], argvals, &gamma_i);
            for j in 0..m {
                aligned_data[k][(i, j)] = f_aligned[j];
            }
        }
    }
    let mut mean: Vec<Vec<f64>> = vec![vec![0.0; m]; d];
    for k in 0..d {
        for j in 0..m {
            for i in 0..n {
                mean[k][j] += aligned_data[k][(i, j)];
            }
            mean[k][j] /= n as f64;
        }
    }
    (aligned_data, mean)
}

/// Compute the Karcher (Frechet) mean for multidimensional (R^d) curves.
///
/// Iteratively aligns all N-d curves to the current mean estimate in SRSF space,
/// computes the pointwise mean of aligned SRSFs per dimension, and reconstructs
/// the mean curve.
///
/// # Arguments
/// * `data` — Slice of n `FdCurveSet`s, each with d dimensions and m evaluation points
/// * `argvals` — Evaluation points (length m)
/// * `max_iter` — Maximum number of iterations
/// * `tol` — Convergence tolerance (relative SRSF change)
/// * `lambda` — Roughness penalty weight (0.0 = no penalty)
///
/// # Errors
/// Returns `FdarError::InvalidDimension` if inputs are inconsistent or `max_iter` is 0, and
/// `FdarError::InvalidParameter` if a value is NaN or infinite, `argvals` is not strictly
/// increasing, `tol` is NaN or `lambda` is negative.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean_nd(
    data: &[FdCurveSet],
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    lambda: f64,
) -> Result<KarcherMeanResultNd, FdarError> {
    let dims = karcher_mean_nd_validate(data, argvals)?;
    check_iterations(max_iter, tol)?;
    check_not_negative(lambda, "lambda")?;
    let align = |a: &FdCurveSet, b: &FdCurveSet| align_pair_nd_classic(a, b, argvals, lambda);
    Ok(karcher_mean_nd_impl(
        data, argvals, max_iter, tol, &align, dims,
    ))
}

/// [`karcher_mean_nd`] with a configurable warp optimiser: every
/// curve-to-mean alignment uses [`elastic_align_pair_nd_with_config`]'s
/// optimiser (RBFGS, DP options, band, λ conversion). With
/// [`WarpOptimConfig::default`] and `lambda` set this is exactly
/// [`karcher_mean_nd`]`(data, argvals, max_iter, tol, lambda)`.
///
/// # Errors
/// As [`karcher_mean_nd`], plus [`FdarError::InvalidParameter`] for a
/// non-increasing `argvals` or an invalid `cfg`.
///
/// # Examples
///
/// ```
/// use fdars_core::alignment::{karcher_mean_nd_with_config, WarpOptimConfig, WarpOptimMethod};
/// use fdars_core::matrix::{FdCurveSet, FdMatrix};
///
/// let m = 40;
/// let t: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
/// let set: Vec<FdCurveSet> = (0..4)
///     .map(|i| {
///         let c = 0.05 * i as f64;
///         let x: Vec<f64> = t.iter().map(|&s| (6.0 * (s - c)).sin()).collect();
///         let y: Vec<f64> = t.iter().map(|&s| s + 0.2 * (3.0 * s).cos()).collect();
///         FdCurveSet::from_dims(vec![
///             FdMatrix::from_slice(&x, 1, m).unwrap(),
///             FdMatrix::from_slice(&y, 1, m).unwrap(),
///         ])
///         .unwrap()
///     })
///     .collect();
/// let mut cfg = WarpOptimConfig::default();
/// cfg.method = WarpOptimMethod::Rbfgs;
/// let km = karcher_mean_nd_with_config(&set, &t, 5, 1e-3, &cfg).unwrap();
/// assert_eq!(km.mean.len(), 2);
/// assert_eq!(km.gammas.shape(), (4, m));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_mean_nd_with_config(
    data: &[FdCurveSet],
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    cfg: &WarpOptimConfig,
) -> Result<KarcherMeanResultNd, FdarError> {
    let dims = karcher_mean_nd_validate(data, argvals)?;
    check_grid(argvals, dims.2, "data")?;
    check_iterations(max_iter, tol)?;
    cfg.validate()?;
    let align = |a: &FdCurveSet, b: &FdCurveSet| {
        align_pair_nd_impl(a, b, argvals, |q1, q2| {
            optimal_warp_nd(q1, q2, argvals, cfg)
        })
    };
    Ok(karcher_mean_nd_impl(
        data, argvals, max_iter, tol, &align, dims,
    ))
}

/// Shared body of the R^d Karcher mean with the pair aligner `align`.
fn karcher_mean_nd_impl<A>(
    data: &[FdCurveSet],
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
    align: &A,
    (n, d, m): (usize, usize, usize),
) -> KarcherMeanResultNd
where
    A: Fn(&FdCurveSet, &FdCurveSet) -> AlignmentResultNd + Sync,
{
    // Extract curves as Vec<Vec<f64>> (d vectors) per observation
    let curves: Vec<Vec<Vec<f64>>> = (0..n)
        .map(|i| data[i].dims.iter().map(|dm| dm.row(0)).collect())
        .collect();

    // Compute SRSFs for all curves
    let srsfs: Vec<Vec<Vec<f64>>> = curves.iter().map(|c| srsf_single_nd(c, argvals)).collect();

    // Select template (closest to mean SRSF)
    let template_idx = select_template_nd(data, &srsfs, argvals);
    let mut mu_q = srsfs[template_idx].clone();
    let mut mu_f = curves[template_idx].clone();

    // Iterative alignment loop
    let mut converged = false;
    let mut n_iter = 0;
    let mut gammas = FdMatrix::zeros(n, m);

    for iter in 0..max_iter {
        n_iter = iter + 1;

        let (align_results, new_mu_q) =
            karcher_mean_nd_align_step(&curves, &mu_f, argvals, align, n, d, m);

        karcher_mean_nd_store_gammas(&mut gammas, &align_results, m);

        // Check convergence
        let rel = relative_change_nd(&mu_q, &new_mu_q);
        mu_q = new_mu_q;

        // Reconstruct mean curve from mean SRSF
        let f0: Vec<f64> = mu_f.iter().map(|v| v[0]).collect();
        mu_f = srsf_inverse_nd(&mu_q, argvals, &f0);

        if rel < tol {
            converged = true;
            break;
        }
    }

    // Post-centering: center the warps via sqrt_mean_inverse
    let gam_inv = super::sqrt_mean_inverse(&gammas, argvals);
    for i in 0..n {
        let gam_i: Vec<f64> = (0..m).map(|j| gammas[(i, j)]).collect();
        let gam_centered = reparameterize_curve_unchecked(&gam_i, argvals, &gam_inv);
        for j in 0..m {
            gammas[(i, j)] = gam_centered[j];
        }
    }

    let (aligned_data, mean) =
        karcher_mean_nd_recompute_aligned(&curves, &gammas, argvals, n, d, m);

    // Recompute mean SRSF
    let mean_srsf = srsf_single_nd(&mean, argvals);

    KarcherMeanResultNd {
        mean,
        mean_srsf,
        gammas,
        aligned_data,
        n_iter,
        converged,
    }
}

/// Build and center the stacked (n x d*m) matrix from aligned data.
fn build_centered_stacked(result: &KarcherMeanResultNd, n: usize, d: usize, m: usize) -> FdMatrix {
    let dm = d * m;
    let mut stacked = FdMatrix::zeros(n, dm);
    for k in 0..d {
        for i in 0..n {
            for j in 0..m {
                stacked[(i, k * m + j)] = result.aligned_data[k][(i, j)];
            }
        }
    }
    // Center columns
    let mut col_mean = vec![0.0; dm];
    for j in 0..dm {
        for i in 0..n {
            col_mean[j] += stacked[(i, j)];
        }
        col_mean[j] /= n as f64;
    }
    for i in 0..n {
        for j in 0..dm {
            stacked[(i, j)] -= col_mean[j];
        }
    }
    stacked
}

/// Compute the cross-dimensional covariance matrix of aligned N-d curves.
///
/// Stacks all d dimensions of aligned curves into a single (n x d*m) matrix,
/// centers columns, and returns X^T X / (n-1) as a (d*m x d*m) covariance matrix.
///
/// # Errors
/// Returns `FdarError::InvalidDimension` if d*m exceeds 10000 (to prevent
/// excessive memory usage) or if input dimensions are inconsistent.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn karcher_covariance_nd(
    result: &KarcherMeanResultNd,
    argvals: &[f64],
) -> Result<FdMatrix, FdarError> {
    let d = result.aligned_data.len();
    if d == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "aligned_data",
            expected: "d > 0".to_string(),
            actual: "0".to_string(),
        });
    }
    let (n, m) = result.aligned_data[0].shape();
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m}"),
            actual: format!("{}", argvals.len()),
        });
    }

    let dm = d * m;
    if dm > 10_000 {
        return Err(FdarError::InvalidParameter {
            parameter: "d*m",
            message: format!(
                "d*m = {dm} exceeds limit of 10000; covariance matrix would be too large"
            ),
        });
    }

    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "aligned_data",
            expected: "n >= 2".to_string(),
            actual: format!("{n}"),
        });
    }

    let stacked = build_centered_stacked(result, n, d, m);

    // Compute covariance: X^T X / (n-1)
    let nf = (n - 1) as f64;
    let mut cov = FdMatrix::zeros(dm, dm);
    for p in 0..dm {
        for q in p..dm {
            let mut s = 0.0;
            for i in 0..n {
                s += stacked[(i, p)] * stacked[(i, q)];
            }
            s /= nf;
            cov[(p, q)] = s;
            cov[(q, p)] = s;
        }
    }

    Ok(cov)
}

/// Compute the Gram matrix G = X X^T / (n-1) from a centered stacked matrix.
fn compute_gram(stacked: &FdMatrix, n: usize, dm: usize) -> FdMatrix {
    let nf = (n - 1) as f64;
    let mut gram = FdMatrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for p in 0..dm {
                s += stacked[(i, p)] * stacked[(j, p)];
            }
            s /= nf;
            gram[(i, j)] = s;
            gram[(j, i)] = s;
        }
    }
    gram
}

/// Compute PC scores from SVD U matrix and eigenvalues.
fn compute_pca_scores(
    u: &nalgebra::DMatrix<f64>,
    eigenvalues: &[f64],
    n: usize,
    ncomp: usize,
    nf: f64,
) -> FdMatrix {
    let mut scores = FdMatrix::zeros(n, ncomp);
    for k in 0..ncomp {
        let scale = (eigenvalues[k] * nf).sqrt();
        for i in 0..n {
            scores[(i, k)] = u[(i, k)] * scale;
        }
    }
    scores
}

/// Compute per-dimension PC loadings from SVD U matrix, eigenvalues, and stacked data.
fn compute_pca_loadings(
    u: &nalgebra::DMatrix<f64>,
    eigenvalues: &[f64],
    stacked: &FdMatrix,
    n: usize,
    d: usize,
    m: usize,
    dm: usize,
    ncomp: usize,
    nf: f64,
) -> Vec<FdMatrix> {
    let mut components: Vec<FdMatrix> = (0..d).map(|_| FdMatrix::zeros(ncomp, m)).collect();
    for k in 0..ncomp {
        let scale = (eigenvalues[k] * nf).sqrt().max(1e-15);
        let mut loading = vec![0.0; dm];
        for p in 0..dm {
            let mut s = 0.0;
            for i in 0..n {
                s += stacked[(i, p)] * u[(i, k)];
            }
            loading[p] = s / scale;
        }
        for dim in 0..d {
            for j in 0..m {
                components[dim][(k, j)] = loading[dim * m + j];
            }
        }
    }
    components
}

/// Perform PCA on aligned multidimensional (R^d) curves.
///
/// Stacks aligned data from all d dimensions into an (n x d*m) matrix, centers,
/// computes the SVD, and extracts principal components and scores.
///
/// # Arguments
/// * `result` — Pre-computed Karcher mean result for N-d curves
/// * `argvals` — Evaluation points (length m)
/// * `ncomp` — Number of principal components to extract
///
/// # Errors
/// Returns `FdarError` if inputs are invalid or SVD fails.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn pca_nd(
    result: &KarcherMeanResultNd,
    argvals: &[f64],
    ncomp: usize,
) -> Result<PcaNdResult, FdarError> {
    let d = result.aligned_data.len();
    if d == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "aligned_data",
            expected: "d > 0".to_string(),
            actual: "0".to_string(),
        });
    }
    let (n, m) = result.aligned_data[0].shape();
    if n < 2 || m < 2 || ncomp < 1 || argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "aligned_data/argvals/ncomp",
            expected: "n >= 2, m >= 2, ncomp >= 1, argvals.len() == m".to_string(),
            actual: format!(
                "n={n}, m={m}, ncomp={ncomp}, argvals.len()={}",
                argvals.len()
            ),
        });
    }
    let ncomp = ncomp.min(n - 1);
    let dm = d * m;
    let nf = (n - 1) as f64;

    let mut stacked = build_centered_stacked(result, n, d, m);
    // On an uneven grid each point counts with the width of its cell.
    let sqrt_widths = sqrt_cell_widths(argvals);
    if let Some(w) = &sqrt_widths {
        scale_columns(&mut stacked, &w.repeat(d));
    }
    let gram = compute_gram(&stacked, n, dm);

    // Eigen-decompose Gram matrix via nalgebra SVD (symmetric, so SVD = eigendecomposition)
    let svd = crate::linalg::svd_checked(gram.to_dmatrix(), true, true, "pca_nd SVD")?;
    let u = svd.u.as_ref().ok_or_else(|| FdarError::ComputationFailed {
        operation: "SVD",
        detail: "SVD failed to compute U matrix for Gram matrix".to_string(),
    })?;

    let eigenvalues: Vec<f64> = svd.singular_values.iter().take(ncomp).copied().collect();

    let scores = compute_pca_scores(u, &eigenvalues, n, ncomp, nf);
    let mut components = compute_pca_loadings(u, &eigenvalues, &stacked, n, d, m, dm, ncomp, nf);
    for component in &mut components {
        unscale_columns(component, sqrt_widths.as_deref());
    }

    // Cumulative variance
    let total_var: f64 = svd.singular_values.iter().sum();
    let mut cumulative_variance = Vec::with_capacity(ncomp);
    let mut running = 0.0;
    for ev in &eigenvalues {
        running += ev;
        cumulative_variance.push(if total_var > 0.0 {
            running / total_var
        } else {
            0.0
        });
    }

    let explained_variance = eigenvalues.clone();
    let covariance_eigenvalues = eigenvalues;

    Ok(PcaNdResult {
        scores,
        components,
        explained_variance,
        cumulative_variance,
        covariance_eigenvalues,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Build n identical R^2 curves (circle-like) as FdCurveSets.
    fn make_identical_curves(n: usize, m: usize) -> (Vec<FdCurveSet>, Vec<f64>) {
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let dim0: Vec<f64> = t.iter().map(|&ti| (2.0 * PI * ti).sin()).collect();
        let dim1: Vec<f64> = t.iter().map(|&ti| (2.0 * PI * ti).cos()).collect();

        let data: Vec<FdCurveSet> = (0..n)
            .map(|_| {
                let m0 = FdMatrix::from_slice(&dim0, 1, m)
                    .expect("dimension invariant: data.len() == n * m");
                let m1 = FdMatrix::from_slice(&dim1, 1, m)
                    .expect("dimension invariant: data.len() == n * m");
                FdCurveSet { dims: vec![m0, m1] }
            })
            .collect();
        (data, t)
    }

    /// Build n shifted R^2 sine curves.
    fn make_shifted_curves(n: usize, m: usize) -> (Vec<FdCurveSet>, Vec<f64>) {
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let data: Vec<FdCurveSet> = (0..n)
            .map(|i| {
                let shift = 0.05 * (i as f64 - n as f64 / 2.0);
                let dim0: Vec<f64> = t
                    .iter()
                    .map(|&ti| (2.0 * PI * (ti + shift)).sin())
                    .collect();
                let dim1: Vec<f64> = t
                    .iter()
                    .map(|&ti| (2.0 * PI * (ti + shift)).cos())
                    .collect();
                let m0 = FdMatrix::from_slice(&dim0, 1, m)
                    .expect("dimension invariant: data.len() == n * m");
                let m1 = FdMatrix::from_slice(&dim1, 1, m)
                    .expect("dimension invariant: data.len() == n * m");
                FdCurveSet { dims: vec![m0, m1] }
            })
            .collect();
        (data, t)
    }

    #[test]
    fn karcher_mean_nd_identical_curves() {
        let (data, t) = make_identical_curves(5, 31);
        let result = karcher_mean_nd(&data, &t, 10, 1e-4, 0.0).expect("should succeed");

        let d = 2;
        let m = 31;

        // Mean should be close to the input curves
        let input_dim0: Vec<f64> = t.iter().map(|&ti| (2.0 * PI * ti).sin()).collect();
        let input_dim1: Vec<f64> = t.iter().map(|&ti| (2.0 * PI * ti).cos()).collect();

        let max_diff_0: f64 = result.mean[0]
            .iter()
            .zip(input_dim0.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_diff_1: f64 = result.mean[1]
            .iter()
            .zip(input_dim1.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            max_diff_0 < 0.3,
            "Mean dim 0 should be close to input, max diff = {max_diff_0}"
        );
        assert!(
            max_diff_1 < 0.3,
            "Mean dim 1 should be close to input, max diff = {max_diff_1}"
        );

        // Gammas should be near-identity
        let n = 5;
        for i in 0..n {
            for j in 0..m {
                let diff = (result.gammas[(i, j)] - t[j]).abs();
                assert!(
                    diff < 0.15,
                    "Warp for identical curves should be near identity: gamma[{i},{j}] diff = {diff}"
                );
            }
        }

        // Correct number of dimensions
        assert_eq!(result.mean.len(), d);
        assert_eq!(result.mean_srsf.len(), d);
        assert_eq!(result.aligned_data.len(), d);
    }

    #[test]
    fn karcher_mean_nd_output_dimensions() {
        let (data, t) = make_shifted_curves(8, 25);
        let result = karcher_mean_nd(&data, &t, 5, 1e-3, 0.0).expect("should succeed");

        let n = 8;
        let m = 25;
        let d = 2;

        assert_eq!(result.mean.len(), d);
        assert_eq!(result.mean_srsf.len(), d);
        for k in 0..d {
            assert_eq!(result.mean[k].len(), m);
            assert_eq!(result.mean_srsf[k].len(), m);
        }
        assert_eq!(result.gammas.shape(), (n, m));
        assert_eq!(result.aligned_data.len(), d);
        for k in 0..d {
            assert_eq!(result.aligned_data[k].shape(), (n, m));
        }
        assert!(result.n_iter <= 5);
    }

    #[test]
    fn karcher_mean_nd_convergence() {
        let (data, t) = make_shifted_curves(10, 31);
        let result = karcher_mean_nd(&data, &t, 20, 1e-3, 0.0).expect("should succeed");

        // With well-behaved shifted sine curves, algorithm should converge
        assert!(
            result.converged,
            "Algorithm should converge for shifted sine curves, n_iter={}",
            result.n_iter
        );
    }

    #[test]
    fn pca_nd_basic_properties() {
        let (data, t) = make_shifted_curves(10, 31);
        let km = karcher_mean_nd(&data, &t, 10, 1e-3, 0.0).expect("karcher_mean should succeed");
        let pca = pca_nd(&km, &t, 3).expect("pca_nd should succeed");

        let n = 10;
        let ncomp = 3;
        let m = 31;

        // Scores shape
        assert_eq!(pca.scores.shape(), (n, ncomp));

        // Components shape: d=2, each ncomp x m
        assert_eq!(pca.components.len(), 2);
        for comp in &pca.components {
            assert_eq!(comp.shape(), (ncomp, m));
        }

        // Explained variance: non-negative
        for ev in &pca.explained_variance {
            assert!(
                *ev >= -1e-10,
                "Explained variance should be non-negative: {ev}"
            );
        }

        // Explained variance should be approximately decreasing
        for i in 1..pca.explained_variance.len() {
            assert!(
                pca.explained_variance[i] <= pca.explained_variance[i - 1] + 1e-8,
                "Explained variance should be decreasing: {} > {}",
                pca.explained_variance[i],
                pca.explained_variance[i - 1]
            );
        }

        // Cumulative variance should be increasing
        for i in 1..pca.cumulative_variance.len() {
            assert!(
                pca.cumulative_variance[i] >= pca.cumulative_variance[i - 1] - 1e-10,
                "Cumulative variance should be increasing"
            );
        }
    }

    #[test]
    fn karcher_covariance_nd_symmetric() {
        let (data, t) = make_shifted_curves(8, 21);
        let km = karcher_mean_nd(&data, &t, 5, 1e-3, 0.0).expect("karcher_mean should succeed");
        let cov = karcher_covariance_nd(&km, &t).expect("covariance should succeed");

        let dm = 2 * 21;
        assert_eq!(cov.shape(), (dm, dm));

        // Verify symmetry
        for p in 0..dm {
            for q in p..dm {
                let diff = (cov[(p, q)] - cov[(q, p)]).abs();
                assert!(
                    diff < 1e-12,
                    "Covariance should be symmetric at ({p},{q}): diff = {diff}"
                );
            }
        }
    }
}
