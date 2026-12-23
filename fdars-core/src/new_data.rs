//! Shape checks for new data passed to a stored fit (GH #117), and NaN results for bad input.
//!
//! The `try_*` prediction and projection functions report a mismatch as an error. Their
//! infallible counterparts call them and return NaN (class labels: [`NO_LABEL`]) of the usual
//! shape instead, so a mismatch never looks like a prediction.

use crate::autodiff::Scalar;
use crate::error::FdarError;
use crate::matrix::FdMatrix;

/// Class label returned by infallible classifiers for input that does not match the fit.
pub(crate) const NO_LABEL: usize = usize::MAX;

/// Require `data` to have the `m` columns of the training grid.
pub(crate) fn check_grid_length(
    data: &FdMatrix,
    m: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if data.ncols() != m {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{m} columns (training grid length)"),
            actual: format!("{}", data.ncols()),
        });
    }
    Ok(())
}

/// Require a slice to have one value per point of the training grid.
pub(crate) fn check_curve_length(
    len: usize,
    m: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if len != m {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{m} values (training grid length)"),
            actual: format!("{len}"),
        });
    }
    Ok(())
}

/// Require covariates, if present, to have one row per curve.
pub(crate) fn check_covariate_rows(
    covariates: Option<&FdMatrix>,
    n: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    match covariates {
        Some(z) if z.nrows() != n => Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{n} rows (one per curve)"),
            actual: format!("{}", z.nrows()),
        }),
        _ => Ok(()),
    }
}

/// Require covariates of shape `n x p`; they may be absent only if `p == 0`.
pub(crate) fn check_covariates(
    covariates: Option<&FdMatrix>,
    n: usize,
    p: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    check_covariate_rows(covariates, n, parameter)?;
    match covariates {
        Some(z) if z.ncols() != p => Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{p} columns (model scalar covariates)"),
            actual: format!("{}", z.ncols()),
        }),
        None if p > 0 => Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{p} columns (model was fit with scalar covariates)"),
            actual: "None".to_string(),
        }),
        _ => Ok(()),
    }
}

/// Require shape `n x p` of covariates that may be left out (`None` is always valid).
pub(crate) fn check_optional_covariates(
    covariates: Option<&FdMatrix>,
    n: usize,
    p: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if covariates.is_none() {
        return Ok(());
    }
    check_covariates(covariates, n, p, parameter)
}

/// Check the covariates of a function that takes both training and new curves: one row per curve
/// in each, and the same columns.
pub(crate) fn check_covariate_pair(
    train: (Option<&FdMatrix>, usize, &'static str),
    new: (Option<&FdMatrix>, usize, &'static str),
) -> Result<(), FdarError> {
    let (train_z, n_train, train_name) = train;
    let (new_z, n_new, new_name) = new;
    check_covariate_rows(train_z, n_train, train_name)?;
    check_covariates(new_z, n_new, train_z.map_or(0, FdMatrix::ncols), new_name)
}

/// All-NaN matrix.
pub(crate) fn nan_matrix(n: usize, m: usize) -> FdMatrix {
    let mut out = FdMatrix::zeros(n, m);
    for j in 0..m {
        out.column_mut(j).fill(f64::NAN);
    }
    out
}

/// NaN whose derivative with respect to every value of `curve` is NaN too. A constant NaN would
/// have a zero gradient.
pub(crate) fn nan_scalar<S: Scalar>(curve: &[S]) -> S {
    let nan = S::from_f64(f64::NAN);
    let mut out = nan;
    for &c in curve {
        out += nan * c;
    }
    out
}

/// Whether a value of any [`Scalar`] type is finite.
pub(crate) fn is_finite_scalar<S: Scalar>(c: S) -> bool {
    S::from_f64(f64::NEG_INFINITY) < c && c < S::infinity()
}

/// Require finite values in a curve of any [`Scalar`] type.
pub(crate) fn check_finite_curve<S: Scalar>(
    curve: &[S],
    parameter: &'static str,
) -> Result<(), FdarError> {
    match curve.iter().position(|&c| !is_finite_scalar(c)) {
        None => Ok(()),
        Some(i) => Err(FdarError::InvalidParameter {
            parameter,
            message: format!("must be finite, got {:?} at index {i}", curve[i]),
        }),
    }
}
