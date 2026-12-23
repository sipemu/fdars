//! Basis-coefficient semimetric for functional data.
//!
//! Each curve is projected onto a chosen basis (B-spline or Fourier) and
//! the Euclidean distance between the resulting coefficient vectors is
//! used as a semimetric.

use crate::basis::{fdata_to_basis, ProjectionBasisType};
use crate::dim::Dim;
use crate::error::FdarError;
use crate::matrix::FdMatrix;

use super::checks::{check_points, Distances};
use super::{cross_distance_matrix, self_distance_matrix};

/// Euclidean distance between two rows of an `FdMatrix`.
#[inline]
fn row_euclidean(mat: &FdMatrix, i: usize, j: usize, ncols: usize) -> f64 {
    let mut sum = 0.0;
    for k in 0..ncols {
        let diff = mat[(i, k)] - mat[(j, k)];
        sum += diff * diff;
    }
    sum.sqrt()
}

/// Euclidean distance between row `i` of `mat1` and row `j` of `mat2`.
#[inline]
fn row_euclidean_cross(mat1: &FdMatrix, i: usize, mat2: &FdMatrix, j: usize, ncols: usize) -> f64 {
    let mut sum = 0.0;
    for k in 0..ncols {
        let diff = mat1[(i, k)] - mat2[(j, k)];
        sum += diff * diff;
    }
    sum.sqrt()
}

/// Compute the basis-coefficient semimetric self-distance matrix.
///
/// Each curve is projected onto `nbasis` functions of the specified
/// `basis_type`, and the Euclidean distance in coefficient space is
/// returned.
///
/// # Arguments
///
/// * `data` - Functional data matrix (`n x m`, column-major).
/// * `argvals` - Evaluation grid (length `m`).
/// * `nbasis` - Number of basis functions.
/// * `basis_type` - [`ProjectionBasisType::Bspline`] or [`ProjectionBasisType::Fourier`].
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::basis::ProjectionBasisType;
/// use fdars_core::metric::basis_coef_self;
/// use fdars_core::dim::Dim;
///
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let data = FdMatrix::from_column_major(
///     (0..100).map(|i| (i as f64 * 0.1).sin()).collect(), 5, 20,
/// ).unwrap();
/// let dist = basis_coef_self(&data, &argvals, 7, ProjectionBasisType::Fourier, Dim::One);
/// assert_eq!(dist.shape(), (5, 5));
/// assert!(dist[(0, 0)].abs() < 1e-10);
/// ```
pub(crate) fn basis_coef_self_1d(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
) -> FdMatrix {
    let n = data.nrows();
    if n == 0 || data.ncols() == 0 {
        return FdMatrix::zeros(0, 0);
    }

    let proj = match fdata_to_basis(data, argvals, nbasis, basis_type) {
        Some(p) => p,
        None => return FdMatrix::zeros(0, 0),
    };
    let coefs = &proj.coefficients;
    let nb = proj.n_basis;

    self_distance_matrix(n, |i, j| row_euclidean(coefs, i, j, nb))
}

/// Compute the basis-coefficient semimetric cross-distance matrix.
///
/// Both datasets are independently projected onto the same basis
/// specification, and pairwise Euclidean distances in coefficient space
/// are computed.
///
/// # Arguments
///
/// * `data1` - First dataset (`n1 x m`, column-major).
/// * `data2` - Second dataset (`n2 x m`, column-major).
/// * `argvals` - Evaluation grid (length `m`).
/// * `nbasis` - Number of basis functions.
/// * `basis_type` - [`ProjectionBasisType::Bspline`] or [`ProjectionBasisType::Fourier`].
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::basis::ProjectionBasisType;
/// use fdars_core::metric::basis_coef_cross;
/// use fdars_core::dim::Dim;
///
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let data1 = FdMatrix::from_column_major(
///     (0..60).map(|i| (i as f64 * 0.1).sin()).collect(), 3, 20,
/// ).unwrap();
/// let data2 = FdMatrix::from_column_major(
///     (0..40).map(|i| (i as f64 * 0.2).cos()).collect(), 2, 20,
/// ).unwrap();
/// let dist = basis_coef_cross(&data1, &data2, &argvals, 7, ProjectionBasisType::Fourier, Dim::One);
/// assert_eq!(dist.shape(), (3, 2));
/// ```
pub(crate) fn basis_coef_cross_1d(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
) -> FdMatrix {
    let n1 = data1.nrows();
    let n2 = data2.nrows();
    let m = data1.ncols();

    if n1 == 0 || n2 == 0 || m == 0 || data2.ncols() != m {
        return FdMatrix::zeros(0, 0);
    }

    let proj1 = match fdata_to_basis(data1, argvals, nbasis, basis_type) {
        Some(p) => p,
        None => return FdMatrix::zeros(0, 0),
    };
    let proj2 = match fdata_to_basis(data2, argvals, nbasis, basis_type) {
        Some(p) => p,
        None => return FdMatrix::zeros(0, 0),
    };
    let coefs1 = &proj1.coefficients;
    let coefs2 = &proj2.coefficients;
    let nb = proj1.n_basis.min(proj2.n_basis);

    cross_distance_matrix(n1, n2, |i, j| row_euclidean_cross(coefs1, i, coefs2, j, nb))
}

/// Basis-coefficient self-distance matrix via a unified [`Dim`] dispatch.
///
/// Both [`Dim`] arms forward to `basis_coef_self_1d`; `dim` makes intent explicit.
///
/// Curves on different grids, `argvals` of the wrong length or a failed projection
/// make every distance NaN. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_basis_coef_self`] returns an error instead.
pub fn basis_coef_self(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    dim: Dim,
) -> FdMatrix {
    Distances::within(data, check_points(argvals, data.ncols(), "argvals")).matrix(|| match dim {
        Dim::One | Dim::Two => basis_coef_self_1d(data, argvals, nbasis, basis_type),
    })
}

/// Fallible counterpart of [`basis_coef_self`]: same distances on valid input, an error where [`basis_coef_self`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite,
///   or an `argvals` value is
/// * [`FdarError::ComputationFailed`] if the projection onto the basis fails.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{basis_coef_self, try_basis_coef_self};
/// use fdars_core::basis::ProjectionBasisType;
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let t: Vec<f64> = (0..10).map(|j| j as f64 / 9.0).collect();
/// let d = try_basis_coef_self(&data, &t, 5, ProjectionBasisType::Fourier, Dim::One).unwrap();
/// assert_eq!(d, basis_coef_self(&data, &t, 5, ProjectionBasisType::Fourier, Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_basis_coef_self(&bad, &t, 5, ProjectionBasisType::Fourier, Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_basis_coef_self(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::within(data, check_points(argvals, data.ncols(), "argvals")).try_matrix(
        "basis_coef_self",
        || match dim {
            Dim::One | Dim::Two => basis_coef_self_1d(data, argvals, nbasis, basis_type),
        },
    )
}

/// Basis-coefficient cross-distance matrix via a unified [`Dim`] dispatch.
///
/// Both [`Dim`] arms forward to `basis_coef_cross_1d`; `dim` makes intent explicit.
///
/// Curves on different grids, `argvals` of the wrong length or a failed projection
/// make every distance NaN. A NaN or infinite value in a curve makes the distances of this curve
/// NaN. [`try_basis_coef_cross`] returns an error instead.
pub fn basis_coef_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    dim: Dim,
) -> FdMatrix {
    Distances::between_aligned(
        data1,
        data2,
        check_points(argvals, data1.ncols(), "argvals"),
    )
    .matrix(|| match dim {
        Dim::One | Dim::Two => basis_coef_cross_1d(data1, data2, argvals, nbasis, basis_type),
    })
}

/// Fallible counterpart of [`basis_coef_cross`]: same distances on valid input, an error where [`basis_coef_cross`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if lengths do not match or there are no evaluation points.
/// * [`FdarError::InvalidParameter`] if a data value is NaN or infinite,
///   or an `argvals` value is
/// * [`FdarError::ComputationFailed`] if the projection onto the basis fails.
///
/// # Examples
///
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::metric::{basis_coef_cross, try_basis_coef_cross};
/// use fdars_core::basis::ProjectionBasisType;
///
/// let values = (0..40).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 4, 10).unwrap();
/// let t: Vec<f64> = (0..10).map(|j| j as f64 / 9.0).collect();
/// let d = try_basis_coef_cross(&data, &data, &t, 5, ProjectionBasisType::Fourier, Dim::One).unwrap();
/// assert_eq!(d, basis_coef_cross(&data, &data, &t, 5, ProjectionBasisType::Fourier, Dim::One));
/// let mut bad = data.clone();
/// bad[(1, 2)] = f64::NAN;
/// assert!(try_basis_coef_cross(&data, &bad, &t, 5, ProjectionBasisType::Fourier, Dim::One).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_basis_coef_cross(
    data1: &FdMatrix,
    data2: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    dim: Dim,
) -> Result<FdMatrix, FdarError> {
    Distances::between_aligned(
        data1,
        data2,
        check_points(argvals, data1.ncols(), "argvals"),
    )
    .try_matrix("basis_coef_cross", || match dim {
        Dim::One | Dim::Two => basis_coef_cross_1d(data1, data2, argvals, nbasis, basis_type),
    })
}
