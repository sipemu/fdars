//! Hausdorff distance for 1D and 2D functional data.

use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::utility::check_not_zero;

use crate::dim::Dim;

use super::checks::{check_points, Distances};
use super::{cross_distance_matrix, self_distance_matrix};

/// Precompute squared time differences for Hausdorff distance.
fn precompute_mtt(argvals: &[f64]) -> Vec<f64> {
    let m = argvals.len();
    let mut result = Vec::with_capacity(m * m);
    for s in 0..m {
        for t in 0..m {
            let diff = argvals[s] - argvals[t];
            result.push(diff * diff);
        }
    }
    result
}

/// Compute directed Hausdorff distance squared from one curve to another.
fn directed_hausdorff_sq(
    data_i: &FdMatrix,
    row_i: usize,
    data_j: &FdMatrix,
    row_j: usize,
    m: usize,
    mtt: &[f64],
) -> f64 {
    (0..m)
        .map(|s| {
            let x_s = data_i[(row_i, s)];
            (0..m)
                .map(|t| {
                    let y_t = data_j[(row_j, t)];
                    let val_diff = x_s - y_t;
                    val_diff * val_diff + mtt[s * m + t]
                })
                .fold(f64::INFINITY, f64::min)
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

fn check_hausdorff_grid(
    data: &FdMatrix,
    argvals: &[f64],
    argvals_t: Option<&[f64]>,
    dim: Dim,
) -> Result<(), FdarError> {
    let m = data.ncols();
    if dim == Dim::One {
        return check_points(argvals, m, "argvals");
    }
    let argvals_t = argvals_t.unwrap_or(&[]);
    let (m1, m2) = (argvals.len(), argvals_t.len());
    if m1 * m2 != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals x argvals_t",
            expected: format!("{m} grid points (number of columns of data)"),
            actual: format!("{m1} x {m2}"),
        });
    }
    check_points(argvals, m1, "argvals")?;
    check_points(argvals_t, m2, "argvals_t")
}

/// Compute the Hausdorff self-distance matrix, dispatching on [`Dim`].
///
/// `Dim::One` treats each row as a curve sampled at `argvals`; `Dim::Two` treats each
/// row as a flattened `argvals` (s) x `argvals_t` (t) surface (pass the t-grid via
/// `argvals_t`). Curves/surfaces are treated as point sets and compared by the Hausdorff
/// metric.
///
/// Grids that do not match the number of columns or are not finite
/// make every distance NaN. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_hausdorff_self`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::metric::hausdorff_self;
/// use fdars_core::{Dim, FdMatrix};
///
/// // Constant curves 0, 1 and 3: the nearest point of another curve is the one above or below.
/// let t: Vec<f64> = (0..11).map(|j| j as f64 / 10.0).collect();
/// let data = FdMatrix::from_column_major([0.0, 1.0, 3.0].repeat(11), 3, 11).unwrap();
/// let d = hausdorff_self(&data, &t, None, Dim::One);
/// assert!((d[(0, 1)] - 1.0).abs() < 1e-12 && (d[(0, 2)] - 3.0).abs() < 1e-12);
/// ```
pub fn hausdorff_self(
    data: &FdMatrix,
    argvals: &[f64],
    argvals_t: Option<&[f64]>,
    dim: Dim,
) -> FdMatrix {
    Distances::within(data, check_hausdorff_grid(data, argvals, argvals_t, dim)).matrix(
        || match dim {
            Dim::One => hausdorff_self_1d_impl(data, argvals),
            Dim::Two => hausdorff_self_2d_impl(data, argvals, argvals_t.unwrap_or(&[])),
        },
    )
}

/// Fallible counterpart of [`hausdorff_self`]: same distances on valid input, an error where [`hausdorff_self`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite,
///   or a grid value is.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{hausdorff_self, try_hausdorff_self};
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let t: Vec<f64> = (0..10).map(|j| j as f64 / 9.0).collect();
/// let d = try_hausdorff_self(&data, &t, None, Dim::One).unwrap();
/// assert_eq!(d, hausdorff_self(&data, &t, None, Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_hausdorff_self(&bad, &t, None, Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_hausdorff_self(
    data: &FdMatrix,
    argvals: &[f64],
    argvals_t: Option<&[f64]>,
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::within(data, check_hausdorff_grid(data, argvals, argvals_t, dim)).try_matrix(
        "hausdorff_self",
        || match dim {
            Dim::One => hausdorff_self_1d_impl(data, argvals),
            Dim::Two => hausdorff_self_2d_impl(data, argvals, argvals_t.unwrap_or(&[])),
        },
    )
}

/// Compute Hausdorff distance matrix for self-distances (symmetric).
///
/// The Hausdorff distance treats curves as sets of points (t, f(t)) in 2D space.
fn hausdorff_self_1d_impl(data: &FdMatrix, argvals: &[f64]) -> FdMatrix {
    let n = data.nrows();
    let m = data.ncols();

    if n == 0 || m == 0 || argvals.len() != m {
        return FdMatrix::zeros(0, 0);
    }

    let mtt = precompute_mtt(argvals);
    self_distance_matrix(n, |i, j| {
        let d_ij = directed_hausdorff_sq(data, i, data, j, m, &mtt);
        let d_ji = directed_hausdorff_sq(data, j, data, i, m, &mtt);
        d_ij.max(d_ji).sqrt()
    })
}

/// Compute the Hausdorff cross-distance matrix between two datasets, dispatching on [`Dim`].
///
/// `Dim::One` treats rows as curves sampled at `argvals`; `Dim::Two` treats rows as flattened
/// `argvals` (s) x `argvals_t` (t) surfaces (pass the t-grid via `argvals_t`).
///
/// Grids that do not match the number of columns or are not finite
/// make every distance NaN. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_hausdorff_cross`] returns an error instead.
pub fn hausdorff_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    argvals_t: Option<&[f64]>,
    dim: Dim,
) -> FdMatrix {
    Distances::between_aligned(
        data1,
        data2,
        check_hausdorff_grid(data1, argvals, argvals_t, dim),
    )
    .matrix(|| match dim {
        Dim::One => hausdorff_cross_1d_impl(data1, data2, argvals),
        Dim::Two => hausdorff_cross_2d_impl(data1, data2, argvals, argvals_t.unwrap_or(&[])),
    })
}

/// Fallible counterpart of [`hausdorff_cross`]: same distances on valid input, an error where [`hausdorff_cross`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite,
///   or a grid value is.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{hausdorff_cross, try_hausdorff_cross};
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let t: Vec<f64> = (0..10).map(|j| j as f64 / 9.0).collect();
/// let d = try_hausdorff_cross(&data, &data, &t, None, Dim::One).unwrap();
/// assert_eq!(d, hausdorff_cross(&data, &data, &t, None, Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_hausdorff_cross(&data, &bad, &t, None, Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_hausdorff_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    argvals_t: Option<&[f64]>,
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::between_aligned(
        data1,
        data2,
        check_hausdorff_grid(data1, argvals, argvals_t, dim),
    )
    .try_matrix("hausdorff_cross", || match dim {
        Dim::One => hausdorff_cross_1d_impl(data1, data2, argvals),
        Dim::Two => hausdorff_cross_2d_impl(data1, data2, argvals, argvals_t.unwrap_or(&[])),
    })
}

/// Compute Hausdorff cross-distances for 1D functional data.
fn hausdorff_cross_1d_impl(data1: &FdMatrix, data2: &FdMatrix, argvals: &[f64]) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();
    let m = data1.ncols();

    if n1 == 0 || n2 == 0 || m == 0 || argvals.len() != m || data2.ncols() != m {
        return FdMatrix::zeros(0, 0);
    }

    let mtt = precompute_mtt(argvals);
    cross_distance_matrix(n1, n2, |i, j| {
        let d_ij = directed_hausdorff_sq(data1, i, data2, j, m, &mtt);
        let d_ji = directed_hausdorff_sq(data2, j, data1, i, m, &mtt);
        d_ij.max(d_ji).sqrt()
    })
}

/// Compute Hausdorff distance between two 3D point clouds.
///
/// The clouds may have different numbers of points. An empty cloud and NaN or infinite coordinates
/// give NaN; [`try_hausdorff_3d`] returns an error instead.
pub fn hausdorff_3d(points1: &[(f64, f64, f64)], points2: &[(f64, f64, f64)]) -> f64 {
    try_hausdorff_3d(points1, points2).unwrap_or(f64::NAN)
}

/// Fallible counterpart of [`hausdorff_3d`]: same distance on valid input.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if a cloud has no points.
/// * [`FdarError::InvalidParameter`] if a coordinate is NaN or infinite.
pub fn try_hausdorff_3d(
    points1: &[(f64, f64, f64)],
    points2: &[(f64, f64, f64)],
) -> Result<f64, FdarError> {
    for (points, parameter) in [(points1, "points1"), (points2, "points2")] {
        check_not_zero(points.len(), parameter)?;
        let finite = |p: &(f64, f64, f64)| p.0.is_finite() && p.1.is_finite() && p.2.is_finite();
        if let Some(i) = points.iter().position(|p| !finite(p)) {
            return Err(FdarError::InvalidParameter {
                parameter,
                message: format!("must be finite, got {:?} at index {i}", points[i]),
            });
        }
    }
    Ok(hausdorff_3d_unchecked(points1, points2))
}

fn hausdorff_3d_unchecked(points1: &[(f64, f64, f64)], points2: &[(f64, f64, f64)]) -> f64 {
    let h12 = points1
        .iter()
        .map(|p1| {
            points2
                .iter()
                .map(|p2| {
                    let ds = p1.0 - p2.0;
                    let dt = p1.1 - p2.1;
                    let df = p1.2 - p2.2;
                    (ds * ds + dt * dt + df * df).sqrt()
                })
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0_f64, f64::max);
    let h21 = points2
        .iter()
        .map(|p2| {
            points1
                .iter()
                .map(|p1| {
                    let ds = p1.0 - p2.0;
                    let dt = p1.1 - p2.1;
                    let df = p1.2 - p2.2;
                    (ds * ds + dt * dt + df * df).sqrt()
                })
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0_f64, f64::max);
    h12.max(h21)
}

/// Extract 2D surface points from a matrix for Hausdorff distance computation.
fn extract_surfaces(
    data: &FdMatrix,
    argvals_s: &[f64],
    argvals_t: &[f64],
) -> Vec<Vec<(f64, f64, f64)>> {
    let n = data.nrows();
    let m1 = argvals_s.len();
    let m2 = argvals_t.len();
    (0..n)
        .map(|curve| {
            let mut points = Vec::with_capacity(m1 * m2);
            for i in 0..m1 {
                for j in 0..m2 {
                    let k = i + j * m1;
                    points.push((argvals_s[i], argvals_t[j], data[(curve, k)]));
                }
            }
            points
        })
        .collect()
}

/// Compute Hausdorff self-distance for 2D surfaces.
fn hausdorff_self_2d_impl(data: &FdMatrix, argvals_s: &[f64], argvals_t: &[f64]) -> FdMatrix {
    let n = data.nrows();
    let n_points = argvals_s.len() * argvals_t.len();
    if n == 0 || n_points == 0 || data.ncols() != n_points {
        return FdMatrix::zeros(0, 0);
    }
    let surfaces = extract_surfaces(data, argvals_s, argvals_t);
    self_distance_matrix(n, |i, j| hausdorff_3d_unchecked(&surfaces[i], &surfaces[j]))
}

/// Compute Hausdorff cross-distance for 2D surfaces.
fn hausdorff_cross_2d_impl(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals_s: &[f64],
    argvals_t: &[f64],
) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();
    let n_points = argvals_s.len() * argvals_t.len();
    if n1 == 0 || n2 == 0 || n_points == 0 || data1.ncols() != n_points || data2.ncols() != n_points
    {
        return FdMatrix::zeros(0, 0);
    }
    let surfaces1 = extract_surfaces(data1, argvals_s, argvals_t);
    let surfaces2 = extract_surfaces(data2, argvals_s, argvals_t);
    cross_distance_matrix(n1, n2, |i, j| {
        hausdorff_3d_unchecked(&surfaces1[i], &surfaces2[j])
    })
}
