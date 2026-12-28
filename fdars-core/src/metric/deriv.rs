//! Derivative-based semimetric for functional data.
//!
//! Computes L2 distances between the k-th finite-difference derivatives
//! of functional observations, using trapezoidal integration weights.

use crate::dim::Dim;
use crate::error::FdarError;
use crate::grid::{fpca_weights, validate_norm_grid, validate_weight_grid};
use crate::matrix::FdMatrix;

use super::checks::{check_user_weights, Distances};
use super::{cross_distance_matrix, merge_weights, self_distance_matrix};

/// Compute the `nderiv`-th finite-difference derivative for each row.
///
/// After one round of differencing a curve with `m` points becomes `m-1`
/// points; after `nderiv` rounds it has `m - nderiv` points.  The
/// corresponding argument values are the midpoints of successive intervals.
fn finite_differences(data: &FdMatrix, argvals: &[f64], nderiv: usize) -> (FdMatrix, Vec<f64>) {
    let n = data.nrows();
    let m = data.ncols();

    if nderiv == 0 || m <= nderiv {
        return (data.clone(), argvals.to_vec());
    }

    // Work with row-major representation for convenience.
    let mut curves: Vec<Vec<f64>> = (0..n).map(|i| data.row(i)).collect();
    let mut grid = argvals.to_vec();

    for _ in 0..nderiv {
        let len = grid.len();
        let new_len = len - 1;
        let mut new_curves = Vec::with_capacity(n);
        let mut new_grid = Vec::with_capacity(new_len);

        for k in 0..new_len {
            let dt = grid[k + 1] - grid[k];
            if new_grid.is_empty() || new_grid.len() < new_len {
                new_grid.push(0.5 * (grid[k] + grid[k + 1]));
            }
            let _ = dt; // used below per-curve
        }

        for curve in &curves {
            let deriv: Vec<f64> = (0..new_len)
                .map(|k| {
                    let dt = grid[k + 1] - grid[k];
                    if dt == 0.0 {
                        0.0
                    } else {
                        (curve[k + 1] - curve[k]) / dt
                    }
                })
                .collect();
            new_curves.push(deriv);
        }

        curves = new_curves;
        grid = new_grid;
    }

    // Pack back into column-major FdMatrix.
    let new_m = grid.len();
    let mut flat = vec![0.0; n * new_m];
    for i in 0..n {
        for j in 0..new_m {
            flat[i + j * n] = curves[i][j];
        }
    }
    let mat = FdMatrix::from_column_major(flat, n, new_m)
        .expect("dimension invariant: data.len() == n * new_m");
    (mat, grid)
}

fn check_deriv(
    data: &FdMatrix,
    argvals: &[f64],
    nderiv: usize,
    user_weights: &[f64],
) -> Result<(), FdarError> {
    let m = data.ncols();
    if nderiv == 0 {
        validate_norm_grid(argvals, m, "argvals")?;
    }
    validate_weight_grid(argvals, m)?;
    if nderiv >= m {
        return Err(FdarError::InvalidParameter {
            parameter: "nderiv",
            message: format!("must be smaller than the number of points {m}, got {nderiv}"),
        });
    }
    if nderiv > 0 {
        check_derivative_grid(argvals, nderiv)?;
    }
    check_user_weights(user_weights, m - nderiv)
}

/// Require a grid on which the distance of the derivatives exists (GH #149).
///
/// The first difference at a repeated point is set to 0. This is one value of many, so the distance of first
/// derivatives still converges as the grid gets finer. The next difference divides this jump by the step, and the
/// distance grows without limit.
fn check_derivative_grid(argvals: &[f64], nderiv: usize) -> Result<(), FdarError> {
    if argvals.windows(2).all(|w| w[1] > w[0]) {
        return Ok(());
    }
    if nderiv > 1 {
        return Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: format!("must not repeat a point for derivatives of order {nderiv}"),
        });
    }
    let midpoints: Vec<f64> = argvals.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    validate_norm_grid(&midpoints, midpoints.len(), "argvals")
}

/// Compute the derivative-based semimetric self-distance matrix.
///
/// Each curve is differentiated `nderiv` times via finite differences,
/// and the L2 distance between derivative curves is computed using
/// Simpson's integration weights (optionally merged with `user_weights`).
/// If one of them is not positive, trapezoidal weights are used, see
/// [`simpsons_weights`](crate::helpers::simpsons_weights).
///
/// # Arguments
///
/// * `data` - Functional data matrix (`n x m`, column-major).
/// * `argvals` - Grid of evaluation points (length `m`).
/// * `nderiv` - Order of differentiation (0 returns plain L2 distance).
/// * `user_weights` - Optional per-point weights; pass `&[]` for none.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::deriv_self;
/// use fdars_core::dim::Dim;
///
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let data = FdMatrix::from_column_major(
///     (0..100).map(|i| (i as f64 * 0.1).sin()).collect(), 5, 20,
/// ).unwrap();
/// let dist = deriv_self(&data, &argvals, 1, &[], Dim::One);
/// assert_eq!(dist.shape(), (5, 5));
/// assert!(dist[(0, 0)].abs() < 1e-10);
/// ```
pub(crate) fn deriv_self_1d(
    data: &FdMatrix,
    argvals: &[f64],
    nderiv: usize,
    user_weights: &[f64],
) -> FdMatrix {
    let n = data.nrows();
    let m = data.ncols();
    if n == 0 || m == 0 || argvals.len() != m {
        return FdMatrix::zeros(0, 0);
    }

    let (dmat, dgrid) = finite_differences(data, argvals, nderiv);
    let dm = dmat.ncols();
    if dm == 0 {
        return FdMatrix::zeros(0, 0);
    }

    let weights = merge_weights(fpca_weights(&dgrid), user_weights);

    self_distance_matrix(n, |i, j| {
        let mut sum = 0.0;
        for k in 0..dm {
            let diff = dmat[(i, k)] - dmat[(j, k)];
            sum += diff * diff * weights[k];
        }
        sum.sqrt()
    })
}

/// Compute the derivative-based semimetric cross-distance matrix.
///
/// Each curve in both datasets is differentiated `nderiv` times, then
/// pairwise L2 distances between derivative curves are computed.
///
/// # Arguments
///
/// * `data1` - First dataset (`n1 x m`, column-major).
/// * `data2` - Second dataset (`n2 x m`, column-major).
/// * `argvals` - Grid of evaluation points (length `m`).
/// * `nderiv` - Order of differentiation.
/// * `user_weights` - Optional per-point weights; pass `&[]` for none.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::deriv_cross;
/// use fdars_core::dim::Dim;
///
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let data1 = FdMatrix::from_column_major(
///     (0..60).map(|i| (i as f64 * 0.1).sin()).collect(), 3, 20,
/// ).unwrap();
/// let data2 = FdMatrix::from_column_major(
///     (0..40).map(|i| (i as f64 * 0.2).cos()).collect(), 2, 20,
/// ).unwrap();
/// let dist = deriv_cross(&data1, &data2, &argvals, 1, &[], Dim::One);
/// assert_eq!(dist.shape(), (3, 2));
/// ```
pub(crate) fn deriv_cross_1d(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    nderiv: usize,
    user_weights: &[f64],
) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();
    let m = data1.ncols();

    if n1 == 0 || n2 == 0 || m == 0 || argvals.len() != m || data2.ncols() != m {
        return FdMatrix::zeros(0, 0);
    }

    let (dmat1, dgrid) = finite_differences(data1, argvals, nderiv);
    let (dmat2, _) = finite_differences(data2, argvals, nderiv);
    let dm = dmat1.ncols();
    if dm == 0 || dmat2.ncols() != dm {
        return FdMatrix::zeros(0, 0);
    }

    let weights = merge_weights(fpca_weights(&dgrid), user_weights);

    cross_distance_matrix(n1, n2, |i, j| {
        let mut sum = 0.0;
        for k in 0..dm {
            let diff = dmat1[(i, k)] - dmat2[(j, k)];
            sum += diff * diff * weights[k];
        }
        sum.sqrt()
    })
}

/// Derivative-weighted self-distance matrix via a unified [`Dim`] dispatch.
///
/// Both [`Dim`] arms forward to `deriv_self_1d`; `dim` makes intent explicit.
///
/// Curves on different grids, `argvals` that are not an increasing grid of this length, `nderiv`
/// not smaller than the number of points, or `user_weights` with a length other than 0 or
/// `m - nderiv` or a value that is negative, NaN or infinite make every distance NaN. So does a
/// repeated point in `argvals` for `nderiv` above 1, and for 0 or 1 if it has no valid integration weights. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_deriv_self`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::metric::deriv_self;
/// use fdars_core::{Dim, FdMatrix};
///
/// // The lines t, t + 5 and 4t have the slopes 1, 1 and 4.
/// let t: Vec<f64> = (0..21).map(|j| j as f64 / 20.0).collect();
/// let values = t.iter().flat_map(|&t| [t, t + 5.0, 4.0 * t]).collect();
/// let data = FdMatrix::from_column_major(values, 3, 21).unwrap();
/// let d = deriv_self(&data, &t, 1, &[], Dim::One);
/// assert!(d[(0, 1)] < 1e-9);
/// assert!((d[(0, 2)] - 3.0).abs() < 0.1);
/// ```
pub fn deriv_self(
    data: &FdMatrix,
    argvals: &[f64],
    nderiv: usize,
    user_weights: &[f64],
    dim: Dim,
) -> FdMatrix {
    Distances::within(data, check_deriv(data, argvals, nderiv, user_weights)).matrix(|| match dim {
        Dim::One | Dim::Two => deriv_self_1d(data, argvals, nderiv, user_weights),
    })
}

/// Fallible counterpart of [`deriv_self`]: same distances on valid input, an error where [`deriv_self`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite,
///   `argvals` is not increasing or repeats a point as described there, `nderiv` is not smaller than the number of points, or a
///   value of `user_weights` is negative, NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{deriv_self, try_deriv_self};
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let t: Vec<f64> = (0..10).map(|j| j as f64 / 9.0).collect();
/// let d = try_deriv_self(&data, &t, 1, &[], Dim::One).unwrap();
/// assert_eq!(d, deriv_self(&data, &t, 1, &[], Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_deriv_self(&bad, &t, 1, &[], Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_deriv_self(
    data: &FdMatrix,
    argvals: &[f64],
    nderiv: usize,
    user_weights: &[f64],
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::within(data, check_deriv(data, argvals, nderiv, user_weights)).try_matrix(
        "deriv_self",
        || match dim {
            Dim::One | Dim::Two => deriv_self_1d(data, argvals, nderiv, user_weights),
        },
    )
}

/// Derivative-weighted cross-distance matrix via a unified [`Dim`] dispatch.
///
/// Both [`Dim`] arms forward to `deriv_cross_1d`; `dim` makes intent explicit.
///
/// Curves on different grids, `argvals` that are not an increasing grid of this length, `nderiv`
/// not smaller than the number of points, or `user_weights` with a length other than 0 or
/// `m - nderiv` or a value that is negative, NaN or infinite make every distance NaN. So does a
/// repeated point in `argvals` for `nderiv` above 1, and for 0 or 1 if it has no valid integration weights. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_deriv_cross`] returns an error instead.
pub fn deriv_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    nderiv: usize,
    user_weights: &[f64],
    dim: Dim,
) -> FdMatrix {
    Distances::between_aligned(
        data1,
        data2,
        check_deriv(data1, argvals, nderiv, user_weights),
    )
    .matrix(|| match dim {
        Dim::One | Dim::Two => deriv_cross_1d(data1, data2, argvals, nderiv, user_weights),
    })
}

/// Fallible counterpart of [`deriv_cross`]: same distances on valid input, an error where [`deriv_cross`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite,
///   `argvals` is not increasing or repeats a point as described there, `nderiv` is not smaller than the number of points, or a
///   value of `user_weights` is negative, NaN or infinite.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{deriv_cross, try_deriv_cross};
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let t: Vec<f64> = (0..10).map(|j| j as f64 / 9.0).collect();
/// let d = try_deriv_cross(&data, &data, &t, 1, &[], Dim::One).unwrap();
/// assert_eq!(d, deriv_cross(&data, &data, &t, 1, &[], Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_deriv_cross(&data, &bad, &t, 1, &[], Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_deriv_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    nderiv: usize,
    user_weights: &[f64],
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::between_aligned(
        data1,
        data2,
        check_deriv(data1, argvals, nderiv, user_weights),
    )
    .try_matrix("deriv_cross", || match dim {
        Dim::One | Dim::Two => deriv_cross_1d(data1, data2, argvals, nderiv, user_weights),
    })
}
