//! Input checks and NaN results shared by the alignment functions (GH #118).
//!
//! The checks run once at the public entry point, for a set of curves once per matrix. The
//! dynamic program does not check anything.

use super::{AlignmentResult, KarcherMeanResult};
use crate::error::FdarError;
use crate::grid::validate_argvals;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use crate::utility::{check_curves, check_length, check_not_negative, check_not_zero};

/// Require at least two finite, strictly increasing evaluation points, one per column.
pub(super) fn check_alignment_grid(argvals: &[f64], m: usize) -> Result<(), FdarError> {
    validate_argvals(argvals, m)?;
    if m >= 2 {
        return Ok(());
    }
    Err(FdarError::InvalidDimension {
        parameter: "argvals",
        expected: "at least 2 points".to_string(),
        actual: m.to_string(),
    })
}

/// Require a band width that is not NaN. Values `<= 0` and `>= 1` mean no band.
pub(super) fn check_band(band_frac: f64) -> Result<(), FdarError> {
    if !band_frac.is_nan() {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter: "band_frac",
        message: "must not be NaN".to_string(),
    })
}

/// Grid, penalty weight and band of a distance matrix.
pub(super) fn check_matrix_params(
    argvals: &[f64],
    m: usize,
    lambda: f64,
    band_frac: Option<f64>,
) -> Result<(), FdarError> {
    check_alignment_grid(argvals, m)?;
    check_not_negative(lambda, "lambda")?;
    band_frac.map_or(Ok(()), check_band)
}

/// Require at least one curve with finite values on a usable grid.
pub(crate) fn check_curve_set(data: &FdMatrix, argvals: &[f64]) -> Result<(), FdarError> {
    check_curves(data, 2, "data")?;
    check_alignment_grid(argvals, data.ncols())
}

/// Require at least one iteration and a tolerance that is not NaN.
pub(super) fn check_iterations(max_iter: usize, tol: f64) -> Result<(), FdarError> {
    check_not_zero(max_iter, "max_iter")?;
    if !tol.is_nan() {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter: "tol",
        message: "must not be NaN".to_string(),
    })
}

/// Require an `n x m` matrix with finite values.
pub(super) fn check_matrix(
    matrix: &FdMatrix,
    (n, m): (usize, usize),
    parameter: &'static str,
) -> Result<(), FdarError> {
    if matrix.shape() != (n, m) {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{n} x {m}"),
            actual: format!("{} x {}", matrix.nrows(), matrix.ncols()),
        });
    }
    check_finite_input(matrix.as_slice(), parameter)
}

/// Require a Karcher mean result of `n` curves on `argvals` with finite values.
pub(super) fn check_karcher(karcher: &KarcherMeanResult, argvals: &[f64]) -> Result<(), FdarError> {
    let (n, m) = karcher.aligned_data.shape();
    check_not_zero(n, "karcher.aligned_data")?;
    check_alignment_grid(argvals, m)?;
    check_matrix(&karcher.aligned_data, (n, m), "karcher.aligned_data")?;
    check_matrix(&karcher.gammas, (n, m), "karcher.gammas")?;
    for (values, parameter) in [
        (&karcher.mean, "karcher.mean"),
        (&karcher.mean_srsf, "karcher.mean_srsf"),
    ] {
        check_length(values.len(), m, parameter)?;
        check_finite_input(values, parameter)?;
    }
    Ok(())
}

/// All-NaN pair result on `m` points.
pub(super) fn nan_pair(m: usize) -> AlignmentResult {
    AlignmentResult {
        gamma: vec![f64::NAN; m],
        f_aligned: vec![f64::NAN; m],
        distance: f64::NAN,
    }
}

/// All-NaN Karcher mean result, not converged.
pub(super) fn nan_karcher((n, m): (usize, usize)) -> KarcherMeanResult {
    KarcherMeanResult {
        mean: vec![f64::NAN; m],
        mean_srsf: vec![f64::NAN; m],
        gammas: nan_matrix(n, m),
        aligned_data: nan_matrix(n, m),
        n_iter: 0,
        converged: false,
        aligned_srsfs: None,
    }
}
