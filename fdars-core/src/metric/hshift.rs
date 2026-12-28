//! Horizontal shift semimetric for functional data.

use crate::dim::Dim;
use crate::error::FdarError;
use crate::grid::{fpca_weights, validate_norm_grid};
use crate::matrix::FdMatrix;

use super::checks::Distances;
use super::{cross_distance_matrix, self_distance_matrix};

/// Compute weighted L2 distance at a given horizontal shift.
fn shifted_l2_distance(x: &[f64], y: &[f64], weights: &[f64], shift: i32) -> Option<f64> {
    let n = x.len();
    let mut sum = 0.0;
    let mut valid_points = 0;
    for i in 0..n {
        let j = i as i32 + shift;
        if j >= 0 && (j as usize) < n {
            let diff = x[i] - y[j as usize];
            sum += weights[i] * diff * diff;
            valid_points += 1;
        }
    }
    if valid_points >= n / 2 {
        Some(sum.sqrt())
    } else {
        None
    }
}

/// Compute minimum L2 distance after horizontal shift between two curves.
fn hshift_distance(x: &[f64], y: &[f64], weights: &[f64], max_shift: usize) -> f64 {
    if x.is_empty() || y.len() != x.len() || weights.len() != x.len() {
        return f64::INFINITY;
    }
    let mut min_dist = f64::INFINITY;
    for shift in -(max_shift as i32)..=(max_shift as i32) {
        if let Some(dist) = shifted_l2_distance(x, y, weights, shift) {
            if dist < min_dist {
                min_dist = dist;
            }
        }
    }
    min_dist
}

/// Compute semimetric based on horizontal shift for self-distances.
pub(crate) fn hshift_self_1d(data: &FdMatrix, argvals: &[f64], max_shift: usize) -> FdMatrix {
    let n = data.nrows();
    let m = data.ncols();
    if n == 0 || m == 0 || argvals.len() != m {
        return FdMatrix::zeros(0, 0);
    }
    let weights = fpca_weights(argvals);
    let rows: Vec<Vec<f64>> = (0..n).map(|i| data.row(i)).collect();
    self_distance_matrix(n, |i, j| {
        hshift_distance(&rows[i], &rows[j], &weights, max_shift)
    })
}

/// Compute semimetric based on horizontal shift for cross-distances.
pub(crate) fn hshift_cross_1d(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    max_shift: usize,
) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();
    let m = data1.ncols();
    if n1 == 0 || n2 == 0 || m == 0 || argvals.len() != m || data2.ncols() != m {
        return FdMatrix::zeros(0, 0);
    }
    let weights = fpca_weights(argvals);
    let rows1: Vec<Vec<f64>> = (0..n1).map(|i| data1.row(i)).collect();
    let rows2: Vec<Vec<f64>> = (0..n2).map(|i| data2.row(i)).collect();
    cross_distance_matrix(n1, n2, |i, j| {
        hshift_distance(&rows1[i], &rows2[j], &weights, max_shift)
    })
}

/// H-shift self-distance matrix via a unified [`Dim`] dispatch.
///
/// Both [`Dim`] arms forward to `hshift_self_1d`; `dim` makes intent explicit.
///
/// Curves on different grids or `argvals` that are not an increasing grid of this length, or that
/// repeat a point so that it has no valid integration weights, make every distance NaN. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_hshift_self`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::metric::hshift_self;
/// use fdars_core::{Dim, FdMatrix};
///
/// // The second curve is the first one, 3 points later.
/// let t: Vec<f64> = (0..41).map(|j| j as f64 / 40.0).collect();
/// let f = |j: f64| (-((j - 15.0) / 4.0).powi(2)).exp();
/// let values = (0..41).flat_map(|j| [f(j as f64), f(j as f64 - 3.0)]).collect();
/// let data = FdMatrix::from_column_major(values, 2, 41).unwrap();
/// // It is found with shifts of up to 3 points, but not with 2.
/// assert!(hshift_self(&data, &t, 3, Dim::One)[(0, 1)] < 1e-9);
/// assert!(hshift_self(&data, &t, 2, Dim::One)[(0, 1)] > 0.05);
/// ```
pub fn hshift_self(data: &FdMatrix, argvals: &[f64], max_shift: usize, dim: Dim) -> FdMatrix {
    Distances::within(data, validate_norm_grid(argvals, data.ncols(), "argvals")).matrix(|| {
        match dim {
            Dim::One | Dim::Two => hshift_self_1d(data, argvals, max_shift),
        }
    })
}

/// Fallible counterpart of [`hshift_self`]: same distances on valid input, an error where [`hshift_self`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite,
///   or `argvals` is not increasing or
///   repeats a point so that it has no valid integration weights.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{hshift_self, try_hshift_self};
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let t: Vec<f64> = (0..10).map(|j| j as f64 / 9.0).collect();
/// let d = try_hshift_self(&data, &t, 3, Dim::One).unwrap();
/// assert_eq!(d, hshift_self(&data, &t, 3, Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_hshift_self(&bad, &t, 3, Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_hshift_self(
    data: &FdMatrix,
    argvals: &[f64],
    max_shift: usize,
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::within(data, validate_norm_grid(argvals, data.ncols(), "argvals")).try_matrix(
        "hshift_self",
        || match dim {
            Dim::One | Dim::Two => hshift_self_1d(data, argvals, max_shift),
        },
    )
}

/// H-shift cross-distance matrix via a unified [`Dim`] dispatch.
///
/// Both [`Dim`] arms forward to `hshift_cross_1d`; `dim` makes intent explicit.
///
/// Curves on different grids or `argvals` that are not an increasing grid of this length, or that
/// repeat a point so that it has no valid integration weights, make every distance NaN. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_hshift_cross`] returns an error instead.
pub fn hshift_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    max_shift: usize,
    dim: Dim,
) -> FdMatrix {
    Distances::between_aligned(
        data1,
        data2,
        validate_norm_grid(argvals, data1.ncols(), "argvals"),
    )
    .matrix(|| match dim {
        Dim::One | Dim::Two => hshift_cross_1d(data1, data2, argvals, max_shift),
    })
}

/// Fallible counterpart of [`hshift_cross`]: same distances on valid input, an error where [`hshift_cross`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite,
///   or `argvals` is not increasing or
///   repeats a point so that it has no valid integration weights.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{hshift_cross, try_hshift_cross};
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let t: Vec<f64> = (0..10).map(|j| j as f64 / 9.0).collect();
/// let d = try_hshift_cross(&data, &data, &t, 3, Dim::One).unwrap();
/// assert_eq!(d, hshift_cross(&data, &data, &t, 3, Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_hshift_cross(&data, &bad, &t, 3, Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_hshift_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    max_shift: usize,
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::between_aligned(
        data1,
        data2,
        validate_norm_grid(argvals, data1.ncols(), "argvals"),
    )
    .try_matrix("hshift_cross", || match dim {
        Dim::One | Dim::Two => hshift_cross_1d(data1, data2, argvals, max_shift),
    })
}
