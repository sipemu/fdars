//! Input checks shared by the depth functions (GH #118).
//!
//! The infallible functions return NaN where the depth is unknown, the `try_*` functions an error.

use crate::error::FdarError;
use crate::matrix::FdMatrix;

/// Which data values a depth can use.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Values {
    /// Rank-based depths only compare values, so infinite ones are fine and NaN is not.
    Ordered,
    /// Depths that compute with the values need finite ones.
    Finite,
}

impl Values {
    fn allows(self, v: f64) -> bool {
        match self {
            Values::Ordered => !v.is_nan(),
            Values::Finite => v.is_finite(),
        }
    }

    fn check(self, data: &FdMatrix, parameter: &'static str) -> Result<(), FdarError> {
        match data.as_slice().iter().position(|&v| !self.allows(v)) {
            None => Ok(()),
            Some(k) => Err(FdarError::InvalidParameter {
                parameter,
                message: format!(
                    "must not contain {} (row {}, column {})",
                    data.as_slice()[k],
                    k % data.nrows(),
                    k / data.nrows()
                ),
            }),
        }
    }
}

/// Require objects and reference curves without NaN on the same grid.
pub(crate) fn check_ordered_pair(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
) -> Result<(), FdarError> {
    check_columns(data_obj, data_ori)?;
    Values::Ordered.check(data_obj, "data_obj")?;
    Values::Ordered.check(data_ori, "data_ori")
}

/// Require finite objects and reference curves on the same grid.
pub(super) fn check_finite_pair(data_obj: &FdMatrix, data_ori: &FdMatrix) -> Result<(), FdarError> {
    check_columns(data_obj, data_ori)?;
    Values::Finite.check(data_obj, "data_obj")?;
    Values::Finite.check(data_ori, "data_ori")
}

/// Require data without NaN.
pub(crate) fn check_no_nan(data: &FdMatrix, parameter: &'static str) -> Result<(), FdarError> {
    Values::Ordered.check(data, parameter)
}

/// Require the same curves in both matrices, for depths of the curves of `data_ori` within their own sample.
/// NaN is left to the depth.
pub(super) fn check_self_depth(data_obj: &FdMatrix, data_ori: &FdMatrix) -> Result<(), FdarError> {
    if data_obj.shape() != data_ori.shape() {
        return Err(FdarError::InvalidDimension {
            parameter: "data_obj",
            expected: format!(
                "the curves of data_ori ({}x{}), whose depths are computed",
                data_ori.nrows(),
                data_ori.ncols()
            ),
            actual: format!("{}x{}", data_obj.nrows(), data_obj.ncols()),
        });
    }
    let mut pairs = data_obj.as_slice().iter().zip(data_ori.as_slice());
    match pairs.position(|(a, b)| a != b && !(a.is_nan() && b.is_nan())) {
        None => Ok(()),
        Some(k) => Err(FdarError::InvalidParameter {
            parameter: "data_obj",
            message: format!(
                "must be the curves of data_ori, whose depths are computed, but row {}, column {} differs",
                k % data_ori.nrows(),
                k / data_ori.nrows()
            ),
        }),
    }
}

fn check_columns(data_obj: &FdMatrix, data_ori: &FdMatrix) -> Result<(), FdarError> {
    if data_obj.ncols() != data_ori.ncols() {
        return Err(FdarError::InvalidDimension {
            parameter: "data_obj",
            expected: format!("{} columns (as data_ori)", data_ori.ncols()),
            actual: data_obj.ncols().to_string(),
        });
    }
    Ok(())
}

/// Require a finite bandwidth `h > 0`.
pub(super) fn check_bandwidth(h: f64) -> Result<(), FdarError> {
    if h.is_finite() && h > 0.0 {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter: "h",
        message: format!("bandwidth must be finite and > 0, got {h}"),
    })
}

/// Require at least one random projection.
pub(super) fn check_nproj(nproj: usize) -> Result<(), FdarError> {
    if nproj > 0 {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter: "nproj",
        message: "must be >= 1".to_string(),
    })
}

/// Inputs of a depth of `obj` with respect to `ori`.
pub(super) struct DepthInput<'a> {
    pub obj: &'a FdMatrix,
    pub ori: &'a FdMatrix,
    /// Smallest number of reference curves for which the depth is defined.
    pub min_ref: usize,
    pub values: Values,
    /// Outcome of the checks of the other parameters.
    pub params: Result<(), FdarError>,
}

impl DepthInput<'_> {
    /// Depths without an error channel. No objects, too few reference curves or no evaluation
    /// points give an empty result. A grid, parameter or reference value that cannot be used
    /// makes every depth NaN, a bad value in an object only the depth of this object.
    pub fn depths(self, compute: impl FnOnce() -> Vec<f64>) -> Vec<f64> {
        let (n, m) = self.obj.shape();
        if n == 0 || self.ori.nrows() < self.min_ref || m == 0 {
            return Vec::new();
        }
        let usable = self.params.is_ok()
            && check_columns(self.obj, self.ori).is_ok()
            && self.values.check(self.ori, "data_ori").is_ok();
        if !usable {
            return vec![f64::NAN; n];
        }
        let mut depths = compute();
        for (i, depth) in depths.iter_mut().enumerate() {
            if (0..m).any(|j| !self.values.allows(self.obj[(i, j)])) {
                *depth = f64::NAN;
            }
        }
        depths
    }

    /// Depths, or an error for any input that [`Self::depths`] cannot use. No objects on the
    /// right grid are valid and give an empty result.
    pub fn try_depths(self, compute: impl FnOnce() -> Vec<f64>) -> Result<Vec<f64>, FdarError> {
        check_columns(self.obj, self.ori)?;
        if self.ori.nrows() < self.min_ref || self.ori.ncols() == 0 {
            return Err(FdarError::InvalidDimension {
                parameter: "data_ori",
                expected: format!(
                    "at least {} reference curve(s) and 1 evaluation point",
                    self.min_ref
                ),
                actual: format!("{}x{}", self.ori.nrows(), self.ori.ncols()),
            });
        }
        self.params?;
        self.values.check(self.obj, "data_obj")?;
        self.values.check(self.ori, "data_ori")?;
        Ok(compute())
    }
}
