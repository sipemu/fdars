//! Input checks of the seasonal functions (GH #118).
//!
//! The infallible functions return their documented failure value (a NaN period or strength) for
//! input that does not pass, the `try_*` functions the error.

use crate::error::FdarError;
use crate::grid::{validate_even_grid, validate_weight_grid};
use crate::matrix::FdMatrix;
use crate::utility::{check_curves, check_length};

/// Curves on an evenly spaced grid, as needed by the methods based on FFT, autocorrelation,
/// Hilbert transform or a window counted in points.
pub(super) fn check_even_curves(
    data: &FdMatrix,
    argvals: &[f64],
    min_points: usize,
) -> Result<(), FdarError> {
    check_curves(data, min_points, "data")?;
    validate_even_grid(argvals, data.ncols())
}

/// Curves on an increasing grid that may be uneven.
pub(super) fn check_any_curves(data: &FdMatrix, argvals: &[f64]) -> Result<(), FdarError> {
    check_curves(data, 4, "data")?;
    validate_weight_grid(argvals, data.ncols())
}

/// One series of at least `min_points` finite values.
pub(super) fn check_series(
    values: &[f64],
    min_points: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if values.len() < min_points {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("at least {min_points} values"),
            actual: values.len().to_string(),
        });
    }
    crate::linalg::check_finite_input(values, parameter)
}

/// Curves given as a flat column-major slice.
pub(super) fn check_flat(data: &[f64], n: usize, m: usize) -> Result<FdMatrix, FdarError> {
    check_length(data.len(), n * m, "data")?;
    FdMatrix::from_slice(data, n, m)
}
