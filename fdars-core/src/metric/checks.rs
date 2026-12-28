//! Input checks shared by the self- and cross-distance matrices (GH #118).
//!
//! The infallible functions return NaN where a distance is unknown, the `try_*` functions an
//! error.

use crate::error::FdarError;
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;

/// Curves whose distances are computed, with the outcome of the checks of the other parameters.
pub(crate) struct Distances<'a> {
    data1: &'a FdMatrix,
    /// `None` for the distances within `data1`.
    data2: Option<&'a FdMatrix>,
    params: Result<(), FdarError>,
}

impl<'a> Distances<'a> {
    pub fn within(data: &'a FdMatrix, params: Result<(), FdarError>) -> Self {
        Self {
            data1: data,
            data2: None,
            params,
        }
    }

    /// Distances between curves that may have different lengths.
    pub fn between(
        data1: &'a FdMatrix,
        data2: &'a FdMatrix,
        params: Result<(), FdarError>,
    ) -> Self {
        Self {
            data1,
            data2: Some(data2),
            params,
        }
    }

    /// Distances between curves on the same grid.
    pub fn between_aligned(
        data1: &'a FdMatrix,
        data2: &'a FdMatrix,
        params: Result<(), FdarError>,
    ) -> Self {
        Self::between(data1, data2, check_same_columns(data1, data2).and(params))
    }

    fn columns(&self) -> &'a FdMatrix {
        self.data2.unwrap_or(self.data1)
    }

    /// Distance matrix without an error channel. No curves or no evaluation points give the
    /// `0 x 0` matrix. Parameters that cannot be used make every distance NaN, a NaN or infinite
    /// value in a curve the distances of this curve.
    pub fn matrix(self, compute: impl FnOnce() -> FdMatrix) -> FdMatrix {
        let (rows, cols) = (self.data1, self.columns());
        if rows.is_empty() || cols.is_empty() {
            return FdMatrix::zeros(0, 0);
        }
        let shape = (rows.nrows(), cols.nrows());
        if self.params.is_err() {
            return nan_matrix(shape.0, shape.1);
        }
        let mut dist = compute();
        if dist.shape() != shape {
            return nan_matrix(shape.0, shape.1);
        }
        mark_curves(&mut dist, rows, cols, f64::is_finite);
        dist
    }

    /// Distance matrix, or an error for any input that [`Self::matrix`] cannot use. No curves on
    /// the right grid are valid and give the `0 x 0` matrix.
    pub fn try_matrix(
        self,
        operation: &'static str,
        compute: impl FnOnce() -> FdMatrix,
    ) -> Result<FdMatrix, FdarError> {
        self.params?;
        let (rows, cols) = (self.data1, self.data2.unwrap_or(self.data1));
        let (name1, name2) = match self.data2 {
            None => ("data", "data"),
            Some(_) => ("data1", "data2"),
        };
        for (data, parameter) in [(rows, name1), (cols, name2)] {
            if data.ncols() == 0 {
                return Err(FdarError::InvalidDimension {
                    parameter,
                    expected: "at least 1 evaluation point".to_string(),
                    actual: "0".to_string(),
                });
            }
            check_finite_input(data.as_slice(), parameter)?;
        }
        if rows.is_empty() || cols.is_empty() {
            return Ok(FdMatrix::zeros(0, 0));
        }
        let dist = compute();
        if dist.shape() != (rows.nrows(), cols.nrows()) {
            return Err(FdarError::ComputationFailed {
                operation,
                detail: "the curves have no usable representation for these parameters".to_string(),
            });
        }
        Ok(dist)
    }
}

/// Set the rows and columns of curves with a value that is not `usable` to NaN. This includes
/// the diagonal of a self-distance matrix.
pub(crate) fn mark_curves(
    dist: &mut FdMatrix,
    rows: &FdMatrix,
    cols: &FdMatrix,
    usable: fn(f64) -> bool,
) {
    let bad = |data: &FdMatrix| -> Vec<usize> {
        (0..data.nrows())
            .filter(|&i| (0..data.ncols()).any(|j| !usable(data[(i, j)])))
            .collect()
    };
    for i in bad(rows) {
        for j in 0..dist.ncols() {
            dist[(i, j)] = f64::NAN;
        }
    }
    for j in bad(cols) {
        dist.column_mut(j).fill(f64::NAN);
    }
}

pub(super) fn check_same_columns(data1: &FdMatrix, data2: &FdMatrix) -> Result<(), FdarError> {
    if data2.ncols() != data1.ncols() {
        return Err(FdarError::InvalidDimension {
            parameter: "data2",
            expected: format!("{} columns (as data1)", data1.ncols()),
            actual: data2.ncols().to_string(),
        });
    }
    Ok(())
}

/// Require finite `argvals` of length `m`, in any order.
pub(crate) fn check_points(
    argvals: &[f64],
    m: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{m} elements (matching data columns)"),
            actual: argvals.len().to_string(),
        });
    }
    check_finite_input(argvals, parameter)
}

/// Require no user weights or one per integration point.
pub(super) fn check_user_weight_count(weights: &[f64], m: usize) -> Result<(), FdarError> {
    if weights.is_empty() || weights.len() == m {
        return Ok(());
    }
    Err(FdarError::InvalidDimension {
        parameter: "user_weights",
        expected: format!("0 or {m} elements"),
        actual: weights.len().to_string(),
    })
}

/// Require no user weights or one per integration point, finite and not negative.
pub(super) fn check_user_weights(weights: &[f64], m: usize) -> Result<(), FdarError> {
    check_user_weight_count(weights, m)?;
    match weights.iter().position(|w| !w.is_finite() || *w < 0.0) {
        None => Ok(()),
        Some(i) => Err(FdarError::InvalidParameter {
            parameter: "user_weights",
            message: format!(
                "must be finite and not negative, got {} at index {i}",
                weights[i]
            ),
        }),
    }
}
