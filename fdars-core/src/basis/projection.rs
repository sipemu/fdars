//! Basis projection and reconstruction for functional data.

use super::bspline::{
    bspline_basis, bspline_basis_from_knots, check_basis_points, construct_bspline_knots,
};
use super::fourier::{fourier_basis, fourier_basis_eval};
use super::helpers::{check_basis_input, check_basis_size, svd_pseudoinverse};
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use nalgebra::DMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Simple basis type selector for projection functions.
///
/// Used by [`fdata_to_basis_1d`] and [`basis_to_fdata_1d`] to choose between
/// B-spline and Fourier basis systems. For penalized smoothing with additional
/// parameters (order, period), see [`BasisType`](crate::smooth_basis::BasisType).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ProjectionBasisType {
    /// B-spline basis (order 4 / cubic).
    Bspline,
    /// Fourier basis.
    Fourier,
}

impl ProjectionBasisType {
    /// Convert from legacy integer encoding (0 = B-spline, 1 = Fourier).
    ///
    /// Returns `Bspline` for any value other than 1, matching the previous
    /// `if basis_type == 1 { Fourier } else { Bspline }` convention.
    #[must_use]
    pub fn from_i32(value: i32) -> Self {
        if value == 1 {
            Self::Fourier
        } else {
            Self::Bspline
        }
    }

    /// Convert to the legacy integer encoding (0 = B-spline, 1 = Fourier).
    #[must_use]
    pub fn to_i32(self) -> i32 {
        match self {
            Self::Bspline => 0,
            Self::Fourier => 1,
        }
    }
}

/// Result of basis projection.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BasisProjectionResult {
    /// Coefficient matrix (n_samples x n_basis)
    pub coefficients: FdMatrix,
    /// Number of basis functions used
    pub n_basis: usize,
    /// Domain `[a, b]` the basis was built on: the span `[min, max]` of the
    /// projection grid for [`fdata_to_basis`], the explicit range for
    /// [`fdata_to_basis_with_range`]. Pass it as `range` to
    /// [`basis_to_fdata_with_range`] to reconstruct on a different grid.
    pub domain: (f64, f64),
}

/// Evaluate the appropriate basis on `argvals`.
fn evaluate_projection_basis(
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
) -> Vec<f64> {
    match basis_type {
        ProjectionBasisType::Fourier => fourier_basis(argvals, nbasis),
        ProjectionBasisType::Bspline => {
            // For order 4 B-splines: nbasis = nknots + order, so nknots = nbasis - 4
            bspline_basis(argvals, nbasis.saturating_sub(4).max(2), 4)
        }
    }
}

/// Project functional data to basis coefficients.
///
/// Returns `None` for empty data, `argvals.len() != m`, NaN or infinite `argvals`, or `nbasis < 2`.
/// The coefficients of a curve with a NaN are all NaN. [`try_fdata_to_basis`] returns an error for both.
///
/// # Domain
/// The basis domain is the span `[min(argvals), max(argvals)]` of the grid passed
/// in: the B-spline knots are spread over it and the Fourier period equals its
/// length. Coefficients therefore only make sense together with that domain —
/// reconstructing with [`basis_to_fdata`] on a sub-grid (e.g. `[0, 0.5]` after
/// fitting on `[0, 1]`) silently stretches the basis to the sub-grid. Use
/// [`fdata_to_basis_with_range`] / [`basis_to_fdata_with_range`] with the
/// recorded [`BasisProjectionResult::domain`] to fix the domain explicitly.
///
/// # Arguments
/// * `data` - Column-major FdMatrix (n x m)
/// * `argvals` - Evaluation points
/// * `nbasis` - Number of basis functions
/// * `basis_type` - Basis type to use
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::basis::projection::{fdata_to_basis, ProjectionBasisType};
///
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let data = FdMatrix::from_column_major(
///     argvals.iter().map(|&t| (t * 6.0).sin()).collect(),
///     1, 20,
/// ).unwrap();
/// let result = fdata_to_basis(&data, &argvals, 7, ProjectionBasisType::Fourier).unwrap();
/// assert_eq!(result.coefficients.nrows(), 1);
/// assert_eq!(result.n_basis, 7);
/// ```
pub fn fdata_to_basis(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
) -> Option<BasisProjectionResult> {
    let n = data.nrows();
    let m = data.ncols();
    if n == 0 || m == 0 || argvals.len() != m || nbasis < 2 {
        return None;
    }

    // An infinite end point would give a finite but all-zero B-spline basis.
    check_finite_input(argvals, "argvals").ok()?;
    let basis = evaluate_projection_basis(argvals, nbasis, basis_type);
    project_onto_basis(data, &basis, grid_span(argvals))
}

/// Fallible counterpart of [`fdata_to_basis`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `data` is empty or `argvals` has the wrong length,
/// [`FdarError::InvalidParameter`] if `data` or `argvals` is not finite or `nbasis < 2`, and
/// [`FdarError::ComputationFailed`] if the least-squares system cannot be solved.
///
/// # Examples
///
/// ```
/// use fdars_core::basis::{try_fdata_to_basis, ProjectionBasisType};
/// use fdars_core::matrix::FdMatrix;
///
/// let t: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let mut data = FdMatrix::from_column_major(t.clone(), 1, 20).unwrap();
/// assert!(try_fdata_to_basis(&data, &t, 7, ProjectionBasisType::Bspline).is_ok());
/// data[(0, 3)] = f64::NAN;
/// assert!(try_fdata_to_basis(&data, &t, 7, ProjectionBasisType::Bspline).is_err());
/// ```
pub fn try_fdata_to_basis(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
) -> Result<BasisProjectionResult, FdarError> {
    check_basis_input(data, argvals, nbasis, 2)?;
    fdata_to_basis(data, argvals, nbasis, basis_type).ok_or_else(|| FdarError::ComputationFailed {
        operation: "basis projection",
        detail: "the pseudoinverse of the basis cross-product failed".to_string(),
    })
}

/// Span `[min, max]` of a grid (the implicit basis domain).
pub(crate) fn grid_span(argvals: &[f64]) -> (f64, f64) {
    let lo = argvals.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = argvals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lo, hi)
}

/// Evaluate the projection basis on `argvals` over an explicit `domain`.
///
/// With `domain = grid_span(argvals)` this equals [`evaluate_projection_basis`]
/// bit for bit (same knots / period / origin).
fn evaluate_projection_basis_on(
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    domain: (f64, f64),
) -> Vec<f64> {
    match basis_type {
        ProjectionBasisType::Fourier => {
            fourier_basis_eval(argvals, nbasis, domain.1 - domain.0, domain.0)
        }
        ProjectionBasisType::Bspline => {
            let nknots = nbasis.saturating_sub(4).max(2);
            let knots = construct_bspline_knots(domain.0, domain.1, nknots, 4);
            bspline_basis_from_knots(argvals, &knots, 4)
        }
    }
}

/// `Some(domain)` if `range` (default: the grid span) is a finite, non-empty
/// interval containing every grid point.
fn resolve_domain(argvals: &[f64], range: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let (a, b) = range.unwrap_or_else(|| grid_span(argvals));
    let ok = a.is_finite()
        && b.is_finite()
        && a < b
        && argvals.iter().all(|&t| t.is_finite() && t >= a && t <= b);
    ok.then_some((a, b))
}

fn check_domain(argvals: &[f64], range: Option<(f64, f64)>) -> Result<(), FdarError> {
    match resolve_domain(argvals, range) {
        Some(_) => Ok(()),
        None => Err(FdarError::InvalidParameter {
            parameter: "range",
            message: format!(
                "must be finite with a < b and contain every grid point, got {:?}",
                range.unwrap_or_else(|| grid_span(argvals))
            ),
        }),
    }
}

/// Require finite coefficients of `basis_type`, one column per basis function, and a finite grid.
fn check_reconstruction(
    coefs: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
) -> Result<(), FdarError> {
    check_basis_size(nbasis, 2)?;
    check_basis_points(argvals)?;
    let expected = actual_basis_size(nbasis, basis_type);
    if coefs.nrows() == 0 || coefs.ncols() != expected {
        return Err(FdarError::InvalidDimension {
            parameter: "coefs",
            expected: format!("at least 1 row and {expected} columns (basis functions)"),
            actual: format!("{} x {}", coefs.nrows(), coefs.ncols()),
        });
    }
    check_finite_input(coefs.as_slice(), "coefs")
}

/// Number of functions in the basis built for `nbasis`: a B-spline basis has at least 6.
fn actual_basis_size(nbasis: usize, basis_type: ProjectionBasisType) -> usize {
    match basis_type {
        ProjectionBasisType::Fourier => nbasis,
        ProjectionBasisType::Bspline => nbasis.max(6),
    }
}

/// Project functional data onto basis coefficients over an explicit domain.
///
/// Like [`fdata_to_basis`], but the basis is built on `range = (a, b)` instead of
/// the span of `argvals`: B-spline knots are spread over `[a, b]` and the Fourier
/// period is `b − a` with origin `a`. `range = None` uses the grid span and gives
/// exactly the result of [`fdata_to_basis`]. The domain used is stored in
/// [`BasisProjectionResult::domain`].
///
/// Returns `None` for empty data, `argvals.len() != m`, `nbasis < 2`, a range that
/// is not finite with `a < b`, or grid points outside the range.
///
/// The coefficients of a curve with a NaN are all NaN. [`try_fdata_to_basis_with_range`] returns an
/// error in all these cases.
///
/// # Examples
///
/// ```
/// use fdars_core::basis::projection::{
///     basis_to_fdata_with_range, fdata_to_basis_with_range, ProjectionBasisType,
/// };
/// use fdars_core::matrix::FdMatrix;
///
/// let t: Vec<f64> = (0..101).map(|i| i as f64 / 100.0).collect();
/// let x: Vec<f64> = t.iter().map(|&s| (2.0 * std::f64::consts::PI * s).sin() + s).collect();
/// let data = FdMatrix::from_column_major(x.clone(), 1, 101).unwrap();
/// let fit = fdata_to_basis_with_range(&data, &t, 12, ProjectionBasisType::Bspline, None)
///     .unwrap();
/// assert_eq!(fit.domain, (0.0, 1.0));
///
/// // Reconstruct on the first half of the grid, keeping the fitted domain.
/// let sub = &t[..51];
/// let rec = basis_to_fdata_with_range(
///     &fit.coefficients, sub, 12, ProjectionBasisType::Bspline, Some(fit.domain),
/// );
/// let err = (0..51).map(|j| (rec[(0, j)] - x[j]).abs()).fold(0.0, f64::max);
/// assert!(err < 1e-2);
/// ```
#[must_use]
pub fn fdata_to_basis_with_range(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    range: Option<(f64, f64)>,
) -> Option<BasisProjectionResult> {
    let m = data.ncols();
    if data.nrows() == 0 || m == 0 || argvals.len() != m || nbasis < 2 {
        return None;
    }
    let domain = resolve_domain(argvals, range)?;
    let basis = evaluate_projection_basis_on(argvals, nbasis, basis_type, domain);
    project_onto_basis(data, &basis, domain)
}

/// Fallible counterpart of [`fdata_to_basis_with_range`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `data` is empty or `argvals` has the wrong length,
/// [`FdarError::InvalidParameter`] if `data` or `argvals` is not finite or `nbasis < 2`, or `range` is not
/// finite with `a < b` or does not contain the grid, and
/// [`FdarError::ComputationFailed`] if the least-squares system cannot be solved.
pub fn try_fdata_to_basis_with_range(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    range: Option<(f64, f64)>,
) -> Result<BasisProjectionResult, FdarError> {
    check_basis_input(data, argvals, nbasis, 2)?;
    check_domain(argvals, range)?;
    fdata_to_basis_with_range(data, argvals, nbasis, basis_type, range).ok_or_else(|| {
        FdarError::ComputationFailed {
            operation: "basis projection",
            detail: "the pseudoinverse of the basis cross-product failed".to_string(),
        }
    })
}

/// Least-squares coefficients of every curve of `data` on the evaluated `basis`
/// (column-major `m × K`).
fn project_onto_basis(
    data: &FdMatrix,
    basis: &[f64],
    domain: (f64, f64),
) -> Option<BasisProjectionResult> {
    let (n, m) = data.shape();
    let actual_nbasis = basis.len() / m;
    let b_mat = DMatrix::from_column_slice(m, actual_nbasis, basis);

    let btb = &b_mat.transpose() * &b_mat;
    let btb_inv = svd_pseudoinverse(&btb)?;
    let proj = btb_inv * b_mat.transpose();

    // Per-curve coefficient rows. Collect as `Vec<Vec<f64>>` (one row per curve)
    // and scatter into the column-major FdMatrix via `[(i, k)]` indexing. The
    // previous code built a curve-major flat buffer and passed it to
    // `from_column_major`, which transposes/scrambles the result whenever
    // `n > 1` (it round-trips only for a single curve) — GH #33.
    let rows: Vec<Vec<f64>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let curve: Vec<f64> = (0..m).map(|j| data[(i, j)]).collect();
            (0..actual_nbasis)
                .map(|k| {
                    let mut sum = 0.0;
                    for j in 0..m {
                        sum += proj[(k, j)] * curve[j];
                    }
                    sum
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut coefficients = FdMatrix::zeros(n, actual_nbasis);
    for (i, row) in rows.iter().enumerate() {
        for (k, &c) in row.iter().enumerate() {
            coefficients[(i, k)] = c;
        }
    }

    Some(BasisProjectionResult {
        coefficients,
        n_basis: actual_nbasis,
        domain,
    })
}

/// Project functional data to basis coefficients (legacy i32 interface).
///
/// Invalid input gives the same result as in [`fdata_to_basis`]; [`try_fdata_to_basis_1d`] returns
/// an error instead.
///
/// # Arguments
/// * `data` - Column-major FdMatrix (n x m)
/// * `argvals` - Evaluation points
/// * `nbasis` - Number of basis functions
/// * `basis_type` - 0 = B-spline, 1 = Fourier
pub fn fdata_to_basis_1d(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: i32,
) -> Option<BasisProjectionResult> {
    fdata_to_basis(
        data,
        argvals,
        nbasis,
        ProjectionBasisType::from_i32(basis_type),
    )
}

/// Fallible counterpart of [`fdata_to_basis_1d`]: same result on valid input.
///
/// # Errors
///
/// As for [`try_fdata_to_basis`].
pub fn try_fdata_to_basis_1d(
    data: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: i32,
) -> Result<BasisProjectionResult, FdarError> {
    try_fdata_to_basis(
        data,
        argvals,
        nbasis,
        ProjectionBasisType::from_i32(basis_type),
    )
}

/// Reconstruct functional data from basis coefficients.
///
/// The basis is rebuilt on the span `[min(argvals), max(argvals)]` of the grid
/// passed here (see [`fdata_to_basis`], *Domain*). Reconstructing on a grid with a
/// different span than the projection grid therefore stretches the basis; use
/// [`basis_to_fdata_with_range`] with the projection's
/// [`BasisProjectionResult::domain`] instead.
///
/// An empty `coefs` or grid and `nbasis < 2` give an empty `0 × 0` matrix. A NaN or infinite grid
/// point, or a number of coefficient columns that differs from the number of basis functions, gives
/// NaN of size `n × m`. [`try_basis_to_fdata`] returns an error instead.
///
/// # Arguments
/// * `coefs` - Coefficient matrix (n x n_basis)
/// * `argvals` - Evaluation points
/// * `nbasis` - Number of basis functions
/// * `basis_type` - Basis type to use
pub fn basis_to_fdata(
    coefs: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
) -> FdMatrix {
    let n = coefs.nrows();
    let m = argvals.len();
    if n == 0 || m == 0 || nbasis < 2 {
        return FdMatrix::zeros(0, 0);
    }

    if check_finite_input(argvals, "argvals").is_err() {
        return nan_matrix(n, m);
    }
    let basis = evaluate_projection_basis(argvals, nbasis, basis_type);
    reconstruct_from_basis(coefs, &basis, m)
}

/// Fallible counterpart of [`basis_to_fdata`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `coefs` or `argvals` is empty or `coefs` does not have one
/// column per basis function (a B-spline basis has at least 6 functions), and
/// [`FdarError::InvalidParameter`] if `coefs` or `argvals` is not finite or `nbasis < 2`.
pub fn try_basis_to_fdata(
    coefs: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
) -> Result<FdMatrix, FdarError> {
    check_reconstruction(coefs, argvals, nbasis, basis_type)?;
    Ok(basis_to_fdata(coefs, argvals, nbasis, basis_type))
}

/// Reconstruct functional data from basis coefficients over an explicit domain.
///
/// Like [`basis_to_fdata`], but the basis is built on `range = (a, b)` (typically
/// the [`BasisProjectionResult::domain`] of the projection) and evaluated at
/// `argvals`, which may be any grid inside `[a, b]` — e.g. a sub-grid or a finer
/// grid. `range = None` uses the span of `argvals` and gives exactly
/// [`basis_to_fdata`].
///
/// Returns an empty `0 × 0` matrix for empty input, `nbasis < 2`, a range that is
/// not finite with `a < b`, or grid points outside the range.
///
/// A number of coefficient columns that differs from the number of basis functions gives NaN.
/// [`try_basis_to_fdata_with_range`] returns an error in all these cases.
#[must_use]
pub fn basis_to_fdata_with_range(
    coefs: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    range: Option<(f64, f64)>,
) -> FdMatrix {
    let m = argvals.len();
    if coefs.nrows() == 0 || m == 0 || nbasis < 2 {
        return FdMatrix::zeros(0, 0);
    }
    let Some(domain) = resolve_domain(argvals, range) else {
        return FdMatrix::zeros(0, 0);
    };
    let basis = evaluate_projection_basis_on(argvals, nbasis, basis_type, domain);
    reconstruct_from_basis(coefs, &basis, m)
}

/// Fallible counterpart of [`basis_to_fdata_with_range`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `coefs` or `argvals` is empty or `coefs` does not have one
/// column per basis function (a B-spline basis has at least 6 functions), and
/// [`FdarError::InvalidParameter`] if `coefs` or `argvals` is not finite or `nbasis < 2`, or `range` is
/// not finite with `a < b` or does not contain the grid.
pub fn try_basis_to_fdata_with_range(
    coefs: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: ProjectionBasisType,
    range: Option<(f64, f64)>,
) -> Result<FdMatrix, FdarError> {
    check_reconstruction(coefs, argvals, nbasis, basis_type)?;
    check_domain(argvals, range)?;
    Ok(basis_to_fdata_with_range(
        coefs, argvals, nbasis, basis_type, range,
    ))
}

/// `coefs · Bᵀ` for the evaluated `basis` (column-major `m × K`).
fn reconstruct_from_basis(coefs: &FdMatrix, basis: &[f64], m: usize) -> FdMatrix {
    let n = coefs.nrows();
    let coefs_ncols = coefs.ncols();
    let actual_nbasis = basis.len() / m;
    if coefs_ncols != actual_nbasis {
        return nan_matrix(n, m);
    }

    // Per-curve reconstruction rows, scattered into the column-major FdMatrix
    // via `[(i, j)]`. As in `fdata_to_basis`, building a curve-major flat buffer
    // and passing it to `from_column_major` transposes the output for n > 1
    // (GH #33).
    let rows: Vec<Vec<f64>> = iter_maybe_parallel!(0..n)
        .map(|i| {
            (0..m)
                .map(|j| {
                    let mut sum = 0.0;
                    for k in 0..actual_nbasis {
                        sum += coefs[(i, k)] * basis[j + k * m];
                    }
                    sum
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut out = FdMatrix::zeros(n, m);
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            out[(i, j)] = v;
        }
    }
    out
}

/// Reconstruct functional data from basis coefficients (legacy i32 interface).
///
/// Invalid input gives the same result as in [`basis_to_fdata`]; [`try_basis_to_fdata_1d`] returns
/// an error instead.
pub fn basis_to_fdata_1d(
    coefs: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: i32,
) -> FdMatrix {
    basis_to_fdata(
        coefs,
        argvals,
        nbasis,
        ProjectionBasisType::from_i32(basis_type),
    )
}

/// Fallible counterpart of [`basis_to_fdata_1d`]: same result on valid input.
///
/// # Errors
///
/// As for [`try_basis_to_fdata`].
pub fn try_basis_to_fdata_1d(
    coefs: &FdMatrix,
    argvals: &[f64],
    nbasis: usize,
    basis_type: i32,
) -> Result<FdMatrix, FdarError> {
    try_basis_to_fdata(
        coefs,
        argvals,
        nbasis,
        ProjectionBasisType::from_i32(basis_type),
    )
}
