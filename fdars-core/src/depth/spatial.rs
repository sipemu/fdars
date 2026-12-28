//! Functional spatial depth measures (FSD and KFSD).

use super::checks::{check_bandwidth, DepthInput, Values};
use crate::dim::Dim;
use crate::error::FdarError;
use crate::grid::{fpca_weights, validate_norm_grid};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Compute Functional Spatial Depth (FSD), dispatching on [`Dim`].
///
/// Uses the L2 norm with Simpson's integration weights (matches R's `depth.FSD()`).
/// If one of them is not positive, trapezoidal weights are used, see
/// [`simpsons_weights`](crate::helpers::simpsons_weights).
/// `Dim::One` uses `argvals` (or a uniform grid when `None`); `Dim::Two` treats each row as a
/// flattened surface and always uses the uniform grid (matching the former `functional_spatial_2d`).
///
/// # Arguments
/// * `data_obj` - Data to compute depth for (nobj x n_points)
/// * `data_ori` - Reference data (nori x n_points)
/// * `argvals` - Optional evaluation grid for `Dim::One`; `None` uses a uniform grid
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// # Invalid input
///
/// Curves on a different grid than the reference, `argvals` that are not an increasing grid of
/// this length or repeat a point so that it has no valid integration weights, or a NaN in the
/// reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_functional_spatial`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::functional_spatial;
/// use fdars_core::{Dim, FdMatrix};
///
/// // Constant curves 0, 1, 2, 3 and 9.
/// let data = FdMatrix::from_column_major([0.0, 1.0, 2.0, 3.0, 9.0].repeat(4), 5, 4).unwrap();
/// let depth = functional_spatial(&data, &data, None, Dim::One);
/// // 1 minus the norm of the mean direction to the curves: all others are on one side of 0 and 9.
/// for (d, expected) in depth.iter().zip([0.2, 0.6, 1.0, 0.6, 0.2]) {
///     assert!((d - expected).abs() < 1e-12);
/// }
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn functional_spatial(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    argvals: Option<&[f64]>,
    dim: Dim,
) -> Vec<f64> {
    let argvals = grid_for(argvals, dim);
    spatial_input(data_obj, data_ori, argvals)
        .depths(|| functional_spatial_impl(data_obj, data_ori, argvals))
}

/// The grid is only used for [`Dim::One`].
fn grid_for(argvals: Option<&[f64]>, dim: Dim) -> Option<&[f64]> {
    match dim {
        Dim::One => argvals,
        Dim::Two => None,
    }
}

fn spatial_input<'a>(
    obj: &'a FdMatrix,
    ori: &'a FdMatrix,
    argvals: Option<&[f64]>,
) -> DepthInput<'a> {
    DepthInput {
        obj,
        ori,
        min_ref: 1,
        values: Values::Finite,
        params: argvals.map_or(Ok(()), |t| validate_norm_grid(t, obj.ncols(), "argvals")),
    }
}

/// Fallible counterpart of [`functional_spatial`]: same depths on valid input, an error where [`functional_spatial`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if objects and reference have different numbers of columns
///   or there are too few reference curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `argvals` is not
///   increasing or has no valid integration weights.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::{functional_spatial, try_functional_spatial};
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_functional_spatial(&data, &data, None, Dim::One).unwrap(), functional_spatial(&data, &data, None, Dim::One));
/// assert!(try_functional_spatial(&shorter, &data, None, Dim::One).is_err());
/// assert!(functional_spatial(&shorter, &data, None, Dim::One).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_functional_spatial(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    argvals: Option<&[f64]>,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    let argvals = grid_for(argvals, dim);
    spatial_input(data_obj, data_ori, argvals)
        .try_depths(|| functional_spatial_impl(data_obj, data_ori, argvals))
}

/// Compute Functional Spatial Depth for 1D functional data.
///
/// Uses L2 norm with Simpson's integration weights to match R's `depth.FSD()`.
///
/// # Arguments
/// * `data_obj` - Data to compute depth for (nobj x n_points)
/// * `data_ori` - Reference data (nori x n_points)
/// * `argvals` - Optional evaluation grid; if None, uses uniform \[0,1\] grid
fn functional_spatial_impl(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    argvals: Option<&[f64]>,
) -> Vec<f64> {
    let nobj = data_obj.nrows();
    let nori = data_ori.nrows();
    let n_points = data_obj.ncols();

    if nobj == 0 || nori == 0 || n_points == 0 {
        return Vec::new();
    }

    // Build integration weights from argvals
    let default_argvals: Vec<f64>;
    let weights = if let Some(av) = argvals {
        fpca_weights(av)
    } else {
        default_argvals = (0..n_points)
            .map(|i| i as f64 / (n_points - 1).max(1) as f64)
            .collect();
        fpca_weights(&default_argvals)
    };

    iter_maybe_parallel!(0..nobj)
        .map(|i| {
            let mut sum_unit = vec![0.0; n_points];

            for j in 0..nori {
                // Compute L2 norm with integration weights
                let mut norm_sq = 0.0;
                for t in 0..n_points {
                    let d = data_ori[(j, t)] - data_obj[(i, t)];
                    norm_sq += weights[t] * d * d;
                }

                let norm = norm_sq.sqrt();
                if norm > 1e-10 {
                    let inv_norm = 1.0 / norm;
                    for t in 0..n_points {
                        sum_unit[t] += (data_ori[(j, t)] - data_obj[(i, t)]) * inv_norm;
                    }
                }
            }

            // Compute L2 norm of average unit vector with integration weights
            let mut avg_norm_sq = 0.0;
            for t in 0..n_points {
                let avg = sum_unit[t] / nori as f64;
                avg_norm_sq += weights[t] * avg * avg;
            }

            1.0 - avg_norm_sq.sqrt()
        })
        .collect()
}

/// Compute kernel distance contribution for a single (j,k) pair.
fn kernel_pair_contribution(j: usize, k: usize, m1: &FdMatrix, m2: &[f64]) -> Option<f64> {
    let denom_j_sq = 2.0 - 2.0 * m2[j];
    if denom_j_sq < 1e-20 {
        return None;
    }
    let denom_k_sq = 2.0 - 2.0 * m2[k];
    if denom_k_sq < 1e-20 {
        return None;
    }
    let denom = denom_j_sq.sqrt() * denom_k_sq.sqrt();
    if denom <= 1e-20 {
        return None;
    }
    let m_ijk = (1.0 + m1[(j, k)] - m2[j] - m2[k]) / denom;
    if m_ijk.is_finite() {
        Some(m_ijk)
    } else {
        None
    }
}

/// Accumulate the kernel spatial depth statistic for a single observation.
/// Returns (total_sum, valid_count) from the double sum over reference pairs.
///
/// Exploits symmetry: `kernel_pair_contribution(j, k, m1, m2) == kernel_pair_contribution(k, j, m1, m2)`
/// since m1 is symmetric and the formula `(1 + m1[j][k] - m2[j] - m2[k]) / (sqrt(2-2*m2[j]) * sqrt(2-2*m2[k]))`
/// is symmetric in j and k. Loops over the upper triangle only.
fn kfsd_accumulate(m2: &[f64], m1: &FdMatrix, nori: usize) -> (f64, usize) {
    let mut total_sum = 0.0;
    let mut valid_count = 0;

    // Diagonal contributions (j == k)
    for j in 0..nori {
        if let Some(val) = kernel_pair_contribution(j, j, m1, m2) {
            total_sum += val;
            valid_count += 1;
        }
    }

    // Upper triangle contributions (j < k), counted twice by symmetry
    for j in 0..nori {
        for k in (j + 1)..nori {
            if let Some(val) = kernel_pair_contribution(j, k, m1, m2) {
                total_sum += 2.0 * val;
                valid_count += 2;
            }
        }
    }

    (total_sum, valid_count)
}

/// Shared implementation for kernel functional spatial depth.
/// Uses weighted L2 norm: sum_t weights[t] * (f(t) - g(t))^2.
fn kfsd_weighted(data_obj: &FdMatrix, data_ori: &FdMatrix, h: f64, weights: &[f64]) -> Vec<f64> {
    let nobj = data_obj.nrows();
    let nori = data_ori.nrows();
    let n_points = data_obj.ncols();
    let h_sq = h * h;

    // Pre-compute M1[j,k] = K(X_j, X_k) for reference data
    let m1_upper: Vec<(usize, usize, f64)> = iter_maybe_parallel!(0..nori)
        .flat_map(|j| {
            ((j + 1)..nori)
                .map(|k| {
                    let mut sum = 0.0;
                    for t in 0..n_points {
                        let diff = data_ori[(j, t)] - data_ori[(k, t)];
                        sum += weights[t] * diff * diff;
                    }
                    (j, k, (-sum / h_sq).exp())
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut m1 = FdMatrix::zeros(nori, nori);
    for j in 0..nori {
        m1[(j, j)] = 1.0;
    }
    for (j, k, kval) in m1_upper {
        m1[(j, k)] = kval;
        m1[(k, j)] = kval;
    }

    let nori_f64 = nori as f64;

    iter_maybe_parallel!(0..nobj)
        .map(|i| {
            let m2: Vec<f64> = (0..nori)
                .map(|j| {
                    let mut sum = 0.0;
                    for t in 0..n_points {
                        let diff = data_obj[(i, t)] - data_ori[(j, t)];
                        sum += weights[t] * diff * diff;
                    }
                    (-sum / h_sq).exp()
                })
                .collect();

            let (total_sum, valid_count) = kfsd_accumulate(&m2, &m1, nori);

            if valid_count > 0 && total_sum >= 0.0 {
                1.0 - total_sum.sqrt() / nori_f64
            } else if total_sum < 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// Compute Kernel Functional Spatial Depth (KFSD), dispatching on [`Dim`].
///
/// RKHS-based depth. `Dim::One` uses Simpson's weights derived from `argvals`; `Dim::Two` uses
/// uniform weights over the flattened surface grid (matching the former `kernel_functional_spatial_2d`).
///
/// # Arguments
/// * `data_obj` - Data to compute depth for
/// * `data_ori` - Reference data
/// * `argvals` - Evaluation grid for `Dim::One` (`Some`); ignored for `Dim::Two` (pass `None`)
/// * `h` - Kernel bandwidth
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// # Invalid input
///
/// Curves on a different grid than the reference, `argvals` that are not an increasing grid of
/// this length or repeat a point so that it has no valid integration weights, a bandwidth that is not
/// finite and > 0, or a NaN in the reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_kernel_functional_spatial`] returns an error instead.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn kernel_functional_spatial(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    argvals: Option<&[f64]>,
    h: f64,
    dim: Dim,
) -> Vec<f64> {
    kfsd_input(data_obj, data_ori, grid_for(argvals, dim), h)
        .depths(|| kfsd_depths(data_obj, data_ori, argvals, h, dim))
}

fn kfsd_input<'a>(
    obj: &'a FdMatrix,
    ori: &'a FdMatrix,
    argvals: Option<&[f64]>,
    h: f64,
) -> DepthInput<'a> {
    let mut input = spatial_input(obj, ori, argvals);
    input.params = input.params.and_then(|()| check_bandwidth(h));
    input
}

/// Fallible counterpart of [`kernel_functional_spatial`]: same depths on valid input, an error where [`kernel_functional_spatial`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if objects and reference have different numbers of columns
///   or there are too few reference curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, `argvals` is not
///   increasing or has no valid integration weights, or `h` is not finite and > 0.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::{kernel_functional_spatial, try_kernel_functional_spatial};
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_kernel_functional_spatial(&data, &data, None, 0.5, Dim::One).unwrap(), kernel_functional_spatial(&data, &data, None, 0.5, Dim::One));
/// assert!(try_kernel_functional_spatial(&shorter, &data, None, 0.5, Dim::One).is_err());
/// assert!(kernel_functional_spatial(&shorter, &data, None, 0.5, Dim::One).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_kernel_functional_spatial(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    argvals: Option<&[f64]>,
    h: f64,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    kfsd_input(data_obj, data_ori, grid_for(argvals, dim), h)
        .try_depths(|| kfsd_depths(data_obj, data_ori, argvals, h, dim))
}

fn kfsd_depths(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    argvals: Option<&[f64]>,
    h: f64,
    dim: Dim,
) -> Vec<f64> {
    match dim {
        Dim::One => {
            // Mirror `functional_spatial`: when no grid is supplied, fall back to a
            // uniform [0,1] grid so `Dim::One` + `None` is well-defined (the former
            // `kernel_functional_spatial_1d` required an explicit `argvals`, so this
            // input combination did not exist before consolidation).
            let default_argvals: Vec<f64>;
            let av = match argvals {
                Some(a) => a,
                None => {
                    let n_points = data_obj.ncols();
                    default_argvals = (0..n_points)
                        .map(|i| i as f64 / (n_points - 1).max(1) as f64)
                        .collect();
                    &default_argvals
                }
            };
            kernel_functional_spatial_1d_impl(data_obj, data_ori, av, h)
        }
        Dim::Two => kernel_functional_spatial_2d_impl(data_obj, data_ori, h),
    }
}

/// Compute Kernel Functional Spatial Depth (KFSD) for 1D functional data.
///
/// Implements the RKHS-based formulation.
fn kernel_functional_spatial_1d_impl(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    argvals: &[f64],
    h: f64,
) -> Vec<f64> {
    let nobj = data_obj.nrows();
    let nori = data_ori.nrows();
    let n_points = data_obj.ncols();

    if nobj == 0 || nori == 0 || n_points == 0 {
        return Vec::new();
    }

    let weights = fpca_weights(argvals);
    kfsd_weighted(data_obj, data_ori, h, &weights)
}

/// Compute Kernel Functional Spatial Depth (KFSD) for 2D functional data.
fn kernel_functional_spatial_2d_impl(data_obj: &FdMatrix, data_ori: &FdMatrix, h: f64) -> Vec<f64> {
    let nobj = data_obj.nrows();
    let nori = data_ori.nrows();
    let n_points = data_obj.ncols();

    if nobj == 0 || nori == 0 || n_points == 0 {
        return Vec::new();
    }

    let weights = vec![1.0; n_points];
    kfsd_weighted(data_obj, data_ori, h, &weights)
}
