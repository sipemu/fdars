//! Rolling reference window with incremental sorted-column updates.

use std::collections::VecDeque;

use super::sorted_ref::SortedReferenceState;
use super::{c2, check_no_nan};
use crate::error::FdarError;
use crate::utility::{check_length, check_not_zero};

/// Remove one occurrence of `old_val` from the ascending-sorted `col`.
///
/// Scans forward from the `partition_point` for an exact (`==`) match; if
/// none is found, falls back to scanning backwards from that position
/// (floating-point edge cases). No-op if the value is absent.
fn remove_sorted_value(col: &mut Vec<f64>, old_val: f64) {
    let pos = col.partition_point(|&v| v < old_val);
    // Find exact match (handles duplicates by scanning nearby)
    for idx in pos..col.len() {
        if col[idx] == old_val {
            col.remove(idx);
            return;
        }
        if col[idx] > old_val {
            break;
        }
    }
    // Fallback: scan from pos backwards for floating-point edge cases
    for idx in (0..pos).rev() {
        if col[idx] == old_val {
            col.remove(idx);
            return;
        }
        if col[idx] < old_val {
            return;
        }
    }
}

/// Sliding window of reference curves with incrementally maintained sorted columns.
///
/// When a new curve is pushed and the window is at capacity, the oldest curve
/// is evicted. For each time point the old value is removed (binary-search +
/// `Vec::remove`) and the new value is inserted (binary-search + `Vec::insert`).
///
/// Complexity per push: O(T x N) due to element shifting in the sorted vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct RollingReference {
    curves: VecDeque<Vec<f64>>,
    capacity: usize,
    n_points: usize,
    /// Values of the window without the NaN ones, ascending per time point.
    sorted_columns: Vec<Vec<f64>>,
    /// Number of curves in the window with a NaN.
    nan_curves: usize,
}

/// Curves to allocate memory for up front. A larger window grows when it is needed, since its
/// capacity can be too large to allocate.
const MAX_PREALLOCATED: usize = 1024;

fn has_nan(curve: &[f64]) -> bool {
    curve.iter().any(|v| v.is_nan())
}

impl RollingReference {
    /// Create an empty rolling window.
    ///
    /// * `capacity` -- maximum number of curves in the window (should be >= 1).
    /// * `n_points` -- number of evaluation points per curve.
    ///
    /// A window with capacity 0 stays empty: [`push`](Self::push) returns the new curve as evicted,
    /// and all depths are NaN. [`RollingReference::try_new`] returns an error instead.
    pub fn new(capacity: usize, n_points: usize) -> Self {
        let preallocated = capacity.min(MAX_PREALLOCATED);
        Self {
            curves: VecDeque::with_capacity(preallocated),
            capacity,
            n_points,
            sorted_columns: (0..n_points)
                .map(|_| Vec::with_capacity(preallocated))
                .collect(),
            nan_curves: 0,
        }
    }

    /// Fallible counterpart of [`RollingReference::new`]: same result on valid input.
    ///
    /// # Errors
    ///
    /// [`FdarError::InvalidDimension`] if `capacity` or `n_points` is 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::streaming_depth::RollingReference;
    ///
    /// assert_eq!(RollingReference::try_new(3, 2).unwrap().capacity(), 3);
    /// assert!(RollingReference::try_new(0, 2).is_err());
    /// ```
    pub fn try_new(capacity: usize, n_points: usize) -> Result<Self, FdarError> {
        check_not_zero(capacity, "capacity")?;
        check_not_zero(n_points, "n_points")?;
        Ok(Self::new(capacity, n_points))
    }

    /// Push a new curve into the window.
    ///
    /// If the window is at capacity, the oldest curve is evicted and returned.
    /// For each time point, the sorted column is updated incrementally.
    ///
    /// While a curve with a NaN is in the window, all depths are NaN.
    ///
    /// # Panics
    ///
    /// Panics if the curve does not have `n_points` values. [`RollingReference::try_push`] returns
    /// an error instead.
    pub fn push(&mut self, curve: &[f64]) -> Option<Vec<f64>> {
        assert_eq!(
            curve.len(),
            self.n_points,
            "curve length {} does not match n_points {}",
            curve.len(),
            self.n_points
        );

        if self.capacity == 0 {
            return Some(curve.to_vec());
        }

        let evicted = if self.curves.len() == self.capacity {
            let old = self
                .curves
                .pop_front()
                .expect("capacity invariant: deque is non-empty");
            self.nan_curves -= usize::from(has_nan(&old));
            // Remove old values from sorted columns
            for (col, &old_val) in self.sorted_columns.iter_mut().zip(old.iter()) {
                remove_sorted_value(col, old_val);
            }
            Some(old)
        } else {
            None
        };

        // Insert new values into sorted columns
        let new_curve: Vec<f64> = curve.to_vec();
        self.nan_curves += usize::from(has_nan(&new_curve));
        for (col, &val) in self.sorted_columns.iter_mut().zip(new_curve.iter()) {
            if val.is_nan() {
                continue;
            }
            let pos = col.partition_point(|&v| v < val);
            col.insert(pos, val);
        }
        self.curves.push_back(new_curve);

        evicted
    }

    /// Fallible counterpart of [`RollingReference::push`]: same result on valid input. The window
    /// does not change on an error.
    ///
    /// # Errors
    ///
    /// [`FdarError::InvalidDimension`] if the curve does not have `n_points` values, and
    /// [`FdarError::InvalidParameter`] if it contains a NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use fdars_core::streaming_depth::RollingReference;
    ///
    /// let mut window = RollingReference::new(3, 2);
    /// assert!(window.try_push(&[0.0, 1.0]).is_ok());
    /// assert!(window.try_push(&[0.0]).is_err());
    /// assert!(window.try_push(&[0.0, f64::NAN]).is_err());
    /// assert_eq!(window.len(), 1);
    /// ```
    pub fn try_push(&mut self, curve: &[f64]) -> Result<Option<Vec<f64>>, FdarError> {
        check_length(curve.len(), self.n_points, "curve")?;
        check_no_nan(curve, "curve")?;
        Ok(self.push(curve))
    }

    /// Take a snapshot of the current sorted reference state.
    ///
    /// This clones the sorted columns. For repeated queries, prefer
    /// [`mbd_one`](Self::mbd_one) which queries the window directly.
    #[must_use = "expensive computation whose result should not be discarded"]
    pub fn snapshot(&self) -> SortedReferenceState {
        SortedReferenceState {
            sorted_columns: self.sorted_columns.clone(),
            nori: self.curves.len(),
            n_points: self.n_points,
            has_nan: self.nan_curves > 0 || self.capacity == 0,
        }
    }

    /// Compute rank-based MBD for a single curve directly against the current window.
    ///
    /// Avoids the overhead of cloning sorted columns into a snapshot.
    ///
    /// NaN if `curve` does not have `n_points` values, it or a curve in the window has a NaN, or the
    /// window has capacity 0; 0 with fewer than two curves in the window.
    /// [`RollingReference::try_mbd_one`] returns an error instead.
    pub fn mbd_one(&self, curve: &[f64]) -> f64 {
        let n = self.curves.len();
        if self.capacity == 0 {
            return f64::NAN;
        }
        if n < 2 || self.n_points == 0 {
            return 0.0;
        }
        if self.nan_curves > 0 || curve.len() != self.n_points || has_nan(curve) {
            return f64::NAN;
        }
        let cn2 = c2(n);
        let mut total = 0usize;
        for t in 0..self.n_points {
            let col = &self.sorted_columns[t];
            let below = col.partition_point(|&v| v < curve[t]);
            let at_or_below = col.partition_point(|&v| v <= curve[t]);
            let above = n - at_or_below;
            total += cn2 - c2(below) - c2(above);
        }
        total as f64 / (cn2 as f64 * self.n_points as f64)
    }

    /// Fallible counterpart of [`RollingReference::mbd_one`]: same result on valid input.
    ///
    /// # Errors
    ///
    /// [`FdarError::InvalidDimension`] if the window has fewer than two curves or `curve` does not
    /// have `n_points` values, and [`FdarError::InvalidParameter`] if `curve` or a curve in the
    /// window contains a NaN.
    pub fn try_mbd_one(&self, curve: &[f64]) -> Result<f64, FdarError> {
        super::check_reference_size(self.curves.len(), self.n_points)?;
        check_length(curve.len(), self.n_points, "curve")?;
        check_no_nan(curve, "curve")?;
        super::check_depth(self.mbd_one(curve))
    }

    /// Number of curves currently in the window.
    #[inline]
    pub fn len(&self) -> usize {
        self.curves.len()
    }

    /// Whether the window is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.curves.is_empty()
    }

    /// Maximum capacity of the window.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}
