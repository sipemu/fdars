//! Lp distance metrics for 1D and 2D functional data.

use crate::grid::{fpca_weights, fpca_weights_2d, validate_norm_grid};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use super::checks::{check_same_columns, check_user_weight_count, check_user_weights, mark_curves};
use super::{lp_weighted_distance, merge_weights};
use crate::error::FdarError;
use crate::helpers::validate_lp_order;
use crate::new_data::nan_matrix;

/// Domain specification for the Lp metric dispatchers [`lp_self`] / [`lp_cross`].
///
/// - `OneD` selects 1D functional data on a single `argvals` grid.
/// - `TwoD` selects 2D surface data on separate `argvals_s`/`argvals_t` grids.
#[derive(Debug, Clone, PartialEq)]
pub enum LpDomain<'a> {
    /// 1D functional data on a single evaluation grid.
    OneD {
        /// Evaluation points for integration.
        argvals: &'a [f64],
    },
    /// 2D surface data on a tensor-product grid.
    TwoD {
        /// Grid points in the s direction.
        argvals_s: &'a [f64],
        /// Grid points in the t direction.
        argvals_t: &'a [f64],
    },
}

/// Compute the Lp self-distance matrix (symmetric) for functional data.
///
/// A single dispatcher over the [`LpDomain`] grid enum: `OneD` routes to the 1D
/// self-distance, `TwoD` to the 2D surface self-distance. Numeric output is identical to the
/// former suffixed 1D/2D self-distance functions.
///
/// The distance is `d_p(f, g) = (∫ |f − g|^p w)^(1/p)` with Simpson integration weights
/// (times the optional `user_weights`).
/// If one of them is not positive, trapezoidal weights are used, see
/// [`simpsons_weights`](crate::helpers::simpsons_weights).
///
/// # The order `p`
/// * `p ≥ 1` — the Lp metric.
/// * `0 < p < 1` — allowed, but a quasi-metric (the triangle inequality fails); this
///   follows R `fda.usc` (`metric.lp` computes it without a check).
/// * `p = f64::INFINITY` — the sup distance `max_k |f(t_k) − g(t_k)|` over the grid
///   (on 2D data, over all grid points). Integration weights and `user_weights` do
///   **not** enter. This equals `fda.usc::metric.lp(lp = 0)`; fdars does not use
///   `p = 0` as a sentinel for it.
/// * `p ≤ 0`, `-∞` or NaN — invalid: every entry of the returned matrix is NaN.
///   Use [`try_lp_self`] to get an [`FdarError::InvalidParameter`] instead.
///
/// # Invalid input
/// A grid that does not match the number of columns, or `user_weights` with a length other than
/// 0 or the number of grid points or with a value that is negative, NaN or infinite, make every distance NaN
/// ([`try_lp_self`] errors), and so does a grid
/// that is not finite and increasing, or that repeats a point so that it has no valid integration
/// weights. The values of the grid and the weights do not matter for `p = f64::INFINITY`. A NaN in a
/// curve makes the distances of this curve NaN. No curves give an empty `0 × 0` matrix.
///
/// # Arguments
/// * `data` - Functional data matrix
/// * `domain` - Grid specification (1D or 2D)
/// * `p` - Order of the norm (see above)
/// * `user_weights` - Optional user weights (empty slice for none)
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{lp_self, LpDomain};
///
/// let t = [0.0, 0.5, 1.0];
/// // curves 0, 3 and (0, -0.5, 0.2)
/// let data = FdMatrix::from_column_major(
///     vec![0.0, 3.0, 0.0, 0.0, 3.0, -0.5, 0.0, 3.0, 0.2], 3, 3,
/// ).unwrap();
/// let sup = lp_self(&data, LpDomain::OneD { argvals: &t }, f64::INFINITY, &[]);
/// assert_eq!(sup[(0, 1)], 3.0);
/// assert_eq!(sup[(0, 2)], 0.5);
/// assert_eq!(sup[(1, 2)], 3.5);
/// assert!(lp_self(&data, LpDomain::OneD { argvals: &t }, 0.0, &[])[(0, 1)].is_nan());
/// ```
#[must_use]
pub fn lp_self(data: &FdMatrix, domain: LpDomain<'_>, p: f64, user_weights: &[f64]) -> FdMatrix {
    if data.is_empty() {
        return FdMatrix::zeros(0, 0);
    }
    if check_lp(data, data, &domain, p, user_weights).is_err() {
        return nan_matrix(data.nrows(), data.nrows());
    }
    let mut dist = match domain {
        LpDomain::OneD { argvals } => lp_self_1d_impl(data, argvals, p, user_weights),
        LpDomain::TwoD {
            argvals_s,
            argvals_t,
        } => lp_self_2d_impl(data, argvals_s, argvals_t, p, user_weights),
    };
    mark_curves(&mut dist, data, data, |v| !v.is_nan());
    dist
}

/// Compute the Lp cross-distance matrix between two sets of functional data.
///
/// A single dispatcher over the [`LpDomain`] grid enum: `OneD` routes to the 1D
/// cross-distance, `TwoD` to the 2D surface cross-distance. Numeric output is identical to the
/// former suffixed 1D/2D cross-distance functions.
///
/// The order `p` is treated as in [`lp_self`]: `p = f64::INFINITY` is the unweighted sup
/// distance over the grid, `0 < p < 1` a quasi-metric, and an invalid `p` (`≤ 0`, `-∞`,
/// NaN) gives an all-NaN matrix — use [`try_lp_cross`] for an error instead. The same holds
/// for the other invalid input listed there, and for curves on different grids.
///
/// # Arguments
/// * `data1` - First dataset matrix
/// * `data2` - Second dataset matrix
/// * `domain` - Grid specification (1D or 2D)
/// * `p` - Order of the norm
/// * `user_weights` - Optional user weights (empty slice for none)
#[must_use]
pub fn lp_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    domain: LpDomain<'_>,
    p: f64,
    user_weights: &[f64],
) -> FdMatrix {
    if data1.is_empty() || data2.is_empty() {
        return FdMatrix::zeros(0, 0);
    }
    if check_lp(data1, data2, &domain, p, user_weights).is_err() {
        return nan_matrix(data1.nrows(), data2.nrows());
    }
    match domain {
        LpDomain::OneD { argvals } => lp_cross_1d_impl(data1, data2, argvals, p, user_weights),
        LpDomain::TwoD {
            argvals_s,
            argvals_t,
        } => lp_cross_2d_impl(data1, data2, argvals_s, argvals_t, p, user_weights),
    }
}

/// Checks of the parameters shared by all entry points.
fn check_lp(
    data1: &FdMatrix,
    data2: &FdMatrix,
    domain: &LpDomain<'_>,
    p: f64,
    user_weights: &[f64],
) -> Result<(), FdarError> {
    validate_lp_order(p)?;
    check_same_columns(data1, data2)?;
    check_lp_domain(domain, data1.ncols())?;
    // Neither the grid nor the weights enter the sup distance.
    if p == f64::INFINITY {
        return check_user_weight_count(user_weights, data1.ncols());
    }
    if data1.ncols() > 0 {
        check_lp_points(domain)?;
    }
    check_user_weights(user_weights, data1.ncols())
}

/// Require grids with valid integration weights. On a decreasing grid they are negative.
fn check_lp_points(domain: &LpDomain<'_>) -> Result<(), FdarError> {
    match domain {
        LpDomain::OneD { argvals } => validate_norm_grid(argvals, argvals.len(), "argvals"),
        LpDomain::TwoD {
            argvals_s,
            argvals_t,
        } => {
            validate_norm_grid(argvals_s, argvals_s.len(), "argvals_s")?;
            validate_norm_grid(argvals_t, argvals_t.len(), "argvals_t")
        }
    }
}

/// Require `domain` to have `ncols` grid points; the error names the bad grid.
fn check_lp_domain(domain: &LpDomain<'_>, ncols: usize) -> Result<(), FdarError> {
    let (parameter, n_points) = match domain {
        LpDomain::OneD { argvals } => ("argvals", argvals.len()),
        LpDomain::TwoD {
            argvals_s,
            argvals_t,
        } => ("argvals_s x argvals_t", argvals_s.len() * argvals_t.len()),
    };
    if n_points != ncols {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{ncols} grid points (number of columns of data)"),
            actual: n_points.to_string(),
        });
    }
    Ok(())
}

/// Fallible counterpart of [`lp_self`].
///
/// On valid input it returns exactly the same matrix as [`lp_self`] (bit for bit);
/// an invalid order or inconsistent grid is an error instead of a NaN / empty matrix.
/// See [`lp_self`] for the meaning of `p` (`f64::INFINITY` = sup distance,
/// `0 < p < 1` = quasi-metric).
///
/// # Errors
/// * [`FdarError::InvalidParameter`] — `p ≤ 0`, `p = -∞` or `p` is NaN; or `p` is finite and a grid is
///   not finite and increasing, or repeats a point so that it has no valid integration weights, or a value
///   of `user_weights` is negative, NaN or infinite.
/// * [`FdarError::InvalidDimension`] — the grid size does not match `data.ncols()`, or
///   `user_weights` is neither empty nor of this length.
///
/// NaN in a curve is not an error; its distances are NaN.
///
/// # Examples
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{try_lp_self, LpDomain};
///
/// let t = [0.0, 0.5, 1.0];
/// let data = FdMatrix::from_column_major(vec![0.0, 1.0, 0.0, -2.0, 0.0, 1.0], 2, 3).unwrap();
/// let d = try_lp_self(&data, LpDomain::OneD { argvals: &t }, f64::INFINITY, &[]).unwrap();
/// assert_eq!(d[(0, 1)], 2.0);
/// assert!(try_lp_self(&data, LpDomain::OneD { argvals: &t }, -1.0, &[]).is_err());
/// assert!(try_lp_self(&data, LpDomain::OneD { argvals: &t }, f64::NAN, &[]).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_lp_self(
    data: &FdMatrix,
    domain: LpDomain<'_>,
    p: f64,
    user_weights: &[f64],
) -> Result<FdMatrix, FdarError> {
    check_lp(data, data, &domain, p, user_weights)?;
    Ok(lp_self(data, domain, p, user_weights))
}

/// Fallible counterpart of [`lp_cross`].
///
/// On valid input it returns exactly the same matrix as [`lp_cross`] (bit for bit).
///
/// # Errors
/// * [`FdarError::InvalidParameter`] — `p ≤ 0`, `p = -∞` or `p` is NaN; or `p` is finite and a grid is
///   not finite and increasing, or repeats a point so that it has no valid integration weights, or a value
///   of `user_weights` is negative, NaN or infinite.
/// * [`FdarError::InvalidDimension`] — `data1` and `data2` have different numbers of
///   columns, the grid size does not match them, or `user_weights` is neither empty nor of
///   this length.
///
/// NaN in a curve is not an error; its distances are NaN.
///
/// # Examples
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{try_lp_cross, LpDomain};
///
/// let t = [0.0, 0.5, 1.0];
/// let a = FdMatrix::from_column_major(vec![0.0, 0.0, 0.0], 1, 3).unwrap();
/// let b = FdMatrix::from_column_major(vec![1.0, -4.0, 2.0], 1, 3).unwrap();
/// let d = try_lp_cross(&a, &b, LpDomain::OneD { argvals: &t }, f64::INFINITY, &[]).unwrap();
/// assert_eq!(d[(0, 0)], 4.0);
/// assert!(try_lp_cross(&a, &b, LpDomain::OneD { argvals: &t }, 0.0, &[]).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_lp_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    domain: LpDomain<'_>,
    p: f64,
    user_weights: &[f64],
) -> Result<FdMatrix, FdarError> {
    check_lp(data1, data2, &domain, p, user_weights)?;
    Ok(lp_cross(data1, data2, domain, p, user_weights))
}

/// Compute Lp distance matrix between two sets of functional data.
///
/// # Arguments
/// * `data1` - First dataset matrix (n1 rows x n_points columns)
/// * `data2` - Second dataset matrix (n2 rows x n_points columns)
/// * `argvals` - Evaluation points for integration
/// * `p` - Order of the norm
/// * `user_weights` - Optional user weights (empty slice for none)
///
/// # Returns
/// Distance matrix (n1 rows x n2 columns)
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{lp_cross, LpDomain};
///
/// let argvals: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
/// let data1 = FdMatrix::from_column_major(
///     (0..30).map(|i| (i as f64 * 0.1).sin()).collect(), 3, 10,
/// ).unwrap();
/// let data2 = FdMatrix::from_column_major(
///     (0..20).map(|i| (i as f64 * 0.2).cos()).collect(), 2, 10,
/// ).unwrap();
/// let dist = lp_cross(&data1, &data2, LpDomain::OneD { argvals: &argvals }, 2.0, &[]);
/// assert_eq!(dist.shape(), (3, 2));
/// assert!(dist[(0, 0)] >= 0.0);
/// ```
fn lp_cross_1d_impl(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    p: f64,
    user_weights: &[f64],
) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();
    let n_points = data1.ncols();

    if n1 == 0 || n2 == 0 || n_points == 0 || argvals.len() != n_points || data2.ncols() != n_points
    {
        return FdMatrix::zeros(0, 0);
    }

    let weights = merge_weights(fpca_weights(argvals), user_weights);
    let vals: Vec<f64> = iter_maybe_parallel!(0..n1)
        .flat_map(|i| {
            (0..n2)
                .map(|j| lp_weighted_distance(data1, i, data2, j, &weights, n_points, p))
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

/// Compute Lp distance matrix for self-distances (symmetric).
///
/// Returns symmetric distance matrix (n rows x n columns).
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{lp_self, LpDomain};
///
/// let argvals: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
/// let data = FdMatrix::from_column_major(
///     (0..50).map(|i| (i as f64 * 0.1).sin()).collect(),
///     5, 10,
/// ).unwrap();
/// let dist = lp_self(&data, LpDomain::OneD { argvals: &argvals }, 2.0, &[]);
/// assert_eq!(dist.shape(), (5, 5));
/// // Diagonal should be zero, matrix should be symmetric
/// assert!((dist[(0, 0)]).abs() < 1e-10);
/// assert!((dist[(0, 1)] - dist[(1, 0)]).abs() < 1e-10);
/// ```
fn lp_self_1d_impl(data: &FdMatrix, argvals: &[f64], p: f64, user_weights: &[f64]) -> FdMatrix {
    let n = data.nrows();
    let n_points = data.ncols();

    if n == 0 || n_points == 0 || argvals.len() != n_points {
        return FdMatrix::zeros(0, 0);
    }

    let weights = merge_weights(fpca_weights(argvals), user_weights);
    // Inline the self-distance loop rather than delegating to self_distance_matrix;
    // the p=2 path stays in a single tight loop without an extra function call.
    let upper_vals: Vec<f64> = iter_maybe_parallel!(0..n)
        .flat_map(|i| {
            ((i + 1)..n)
                .map(|j| lp_weighted_distance(data, i, data, j, &weights, n_points, p))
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

/// Compute Lp distance for 2D functional data (surfaces).
fn lp_cross_2d_impl(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals_s: &[f64],
    argvals_t: &[f64],
    p: f64,
    user_weights: &[f64],
) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();
    let n_points = argvals_s.len() * argvals_t.len();
    if n1 == 0 || n2 == 0 || n_points == 0 || data1.ncols() != n_points || data2.ncols() != n_points
    {
        return FdMatrix::zeros(0, 0);
    }

    let weights = merge_weights(fpca_weights_2d(argvals_s, argvals_t), user_weights);
    let vals: Vec<f64> = iter_maybe_parallel!(0..n1)
        .flat_map(|i| {
            (0..n2)
                .map(|j| lp_weighted_distance(data1, i, data2, j, &weights, n_points, p))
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

/// Compute Lp self-distance matrix for 2D functional data (symmetric).
fn lp_self_2d_impl(
    data: &FdMatrix,
    argvals_s: &[f64],
    argvals_t: &[f64],
    p: f64,
    user_weights: &[f64],
) -> FdMatrix {
    let n = data.nrows();
    let n_points = argvals_s.len() * argvals_t.len();
    if n == 0 || n_points == 0 || data.ncols() != n_points {
        return FdMatrix::zeros(0, 0);
    }

    let weights = merge_weights(fpca_weights_2d(argvals_s, argvals_t), user_weights);
    let upper_vals: Vec<f64> = iter_maybe_parallel!(0..n)
        .flat_map(|i| {
            ((i + 1)..n)
                .map(|j| lp_weighted_distance(data, i, data, j, &weights, n_points, p))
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
