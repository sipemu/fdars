//! Streaming / online depth computation for functional data.
//!
//! This module decouples reference-set construction from query evaluation,
//! enabling efficient depth computation in streaming scenarios:
//!
//! - [`SortedReferenceState`] pre-sorts reference values per time point for O(log N) rank queries.
//! - [`StreamingMbd`] uses a rank-based combinatorial identity to compute Modified Band Depth
//!   in O(T log N) per query instead of O(N^2 T).
//! - [`StreamingFraimanMuniz`] computes Fraiman-Muniz depth via binary search on sorted columns.
//! - [`StreamingBd`] computes Band Depth with decoupled reference and early-exit optimisation.
//! - [`RollingReference`] maintains a sliding window of reference curves with incremental
//!   sorted-column updates.

use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::utility::check_length;

pub mod bd;
pub mod fraiman_muniz;
pub mod mbd;
pub mod rolling;
pub mod sorted_ref;

#[cfg(test)]
mod tests;

// Re-export all public types and traits
pub use bd::{FullReferenceState, StreamingBd};
pub use fraiman_muniz::StreamingFraimanMuniz;
pub use mbd::StreamingMbd;
pub use rolling::RollingReference;
pub use sorted_ref::SortedReferenceState;

// ---------------------------------------------------------------------------
// Shared trait and helper
// ---------------------------------------------------------------------------

/// Trait for streaming depth estimators backed by a pre-built reference state.
///
/// A query curve that does not have `n_points` values or contains a NaN has depth NaN, and so has
/// every query if a reference curve contains a NaN. Without enough reference curves the depth is 0.
/// [`try_depth_one`](Self::try_depth_one) and [`try_depth_batch`](Self::try_depth_batch) return an
/// error in all these cases.
pub trait StreamingDepth {
    /// Depth of a single curve given as a contiguous `&[f64]` of length `n_points`.
    fn depth_one(&self, curve: &[f64]) -> f64;

    /// Batch depth for a matrix of query curves (`nobj x n_points`).
    fn depth_batch(&self, data_obj: &FdMatrix) -> Vec<f64>;

    /// Number of evaluation points.
    fn n_points(&self) -> usize;

    /// Number of reference observations backing this estimator.
    fn n_reference(&self) -> usize;

    /// Fallible counterpart of [`depth_one`](Self::depth_one): same result on valid input.
    ///
    /// # Errors
    ///
    /// [`FdarError::InvalidDimension`] if the curve does not have `n_points` values or there are
    /// fewer than two reference curves, and [`FdarError::InvalidParameter`] if the curve or a
    /// reference curve contains a NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::matrix::FdMatrix;
    /// use fdars_core::streaming_depth::{SortedReferenceState, StreamingDepth, StreamingMbd};
    ///
    /// let reference = FdMatrix::from_column_major(vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0], 3, 2).unwrap();
    /// let mbd = StreamingMbd::new(SortedReferenceState::from_reference(&reference));
    /// assert!(mbd.try_depth_one(&[1.0, 1.0]).is_ok());
    /// assert!(mbd.try_depth_one(&[1.0]).is_err());
    /// assert!(mbd.depth_one(&[1.0, f64::NAN]).is_nan());
    /// ```
    fn try_depth_one(&self, curve: &[f64]) -> Result<f64, FdarError> {
        check_reference_size(self.n_reference(), self.n_points())?;
        check_length(curve.len(), self.n_points(), "curve")?;
        check_no_nan(curve, "curve")?;
        check_depth(self.depth_one(curve))
    }

    /// Fallible counterpart of [`depth_batch`](Self::depth_batch): same result on valid input.
    ///
    /// # Errors
    ///
    /// As for [`try_depth_one`](Self::try_depth_one), for any of the curves, and
    /// [`FdarError::InvalidDimension`] if there are none.
    fn try_depth_batch(&self, data_obj: &FdMatrix) -> Result<Vec<f64>, FdarError> {
        check_reference_size(self.n_reference(), self.n_points())?;
        if data_obj.nrows() == 0 || data_obj.ncols() != self.n_points() {
            return Err(FdarError::InvalidDimension {
                parameter: "data_obj",
                expected: format!("at least 1 row and {} columns", self.n_points()),
                actual: format!("{} x {}", data_obj.nrows(), data_obj.ncols()),
            });
        }
        check_no_nan(data_obj.as_slice(), "data_obj")?;
        let depths = self.depth_batch(data_obj);
        check_depth(depths[0])?;
        Ok(depths)
    }
}

/// Require two reference curves with at least one point.
fn check_reference_size(n: usize, m: usize) -> Result<(), FdarError> {
    if n >= 2 && m >= 1 {
        return Ok(());
    }
    Err(FdarError::InvalidDimension {
        parameter: "reference",
        expected: "at least 2 curves and 1 evaluation point".to_string(),
        actual: format!("{n} x {m}"),
    })
}

/// Reject NaN. Infinite values can be ranked.
pub(super) fn check_no_nan(values: &[f64], parameter: &'static str) -> Result<(), FdarError> {
    match values.iter().position(|v| v.is_nan()) {
        None => Ok(()),
        Some(i) => Err(FdarError::InvalidParameter {
            parameter,
            message: format!("must not contain NaN, found one at index {i}"),
        }),
    }
}

/// A valid query has a NaN depth only if the reference has a NaN.
fn check_depth(depth: f64) -> Result<f64, FdarError> {
    if depth.is_nan() {
        return Err(FdarError::InvalidParameter {
            parameter: "reference",
            message: "must not contain NaN".to_string(),
        });
    }
    Ok(depth)
}

/// Require a non-empty reference matrix without NaN.
fn check_reference(data_ori: &FdMatrix) -> Result<(), FdarError> {
    if data_ori.nrows() == 0 || data_ori.ncols() == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data_ori",
            expected: "at least 1 curve and 1 evaluation point".to_string(),
            actual: format!("{} x {}", data_ori.nrows(), data_ori.ncols()),
        });
    }
    check_no_nan(data_ori.as_slice(), "data_ori")
}

/// Helper: choose-2 combinator
#[inline]
pub(super) fn c2(k: usize) -> usize {
    k * k.wrapping_sub(1) / 2
}
