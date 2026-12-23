//! Pre-sorted reference state for O(log N) rank queries.

use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Pre-sorted reference values at each time point for O(log N) rank queries.
///
/// Constructed once from a column-major reference matrix and then shared
/// (immutably) by any number of streaming depth estimators.
#[derive(Debug, Clone, PartialEq)]
pub struct SortedReferenceState {
    /// `sorted_columns[t]` contains the reference values at time point `t`, sorted ascending.
    pub(crate) sorted_columns: Vec<Vec<f64>>,
    pub(crate) nori: usize,
    pub(crate) n_points: usize,
    /// Whether a reference value is NaN: then the columns are not sorted and there are no ranks.
    pub(crate) has_nan: bool,
}

impl SortedReferenceState {
    /// Build from a column-major reference matrix.
    ///
    /// * `data_ori` -- reference matrix of shape `nori x n_points`
    ///
    /// With a NaN in `data_ori` every depth computed from the state is NaN;
    /// [`SortedReferenceState::try_from_reference`] returns an error instead.
    ///
    /// Complexity: O(T x N log N)  (parallelised over time points).
    #[must_use = "expensive computation whose result should not be discarded"]
    pub fn from_reference(data_ori: &FdMatrix) -> Self {
        let nori = data_ori.nrows();
        let n_points = data_ori.ncols();
        if nori == 0 || n_points == 0 {
            return Self {
                sorted_columns: Vec::new(),
                nori,
                n_points,
                has_nan: false,
            };
        }
        let sorted_columns: Vec<Vec<f64>> = iter_maybe_parallel!(0..n_points)
            .map(|t| {
                let mut col = data_ori.column(t).to_vec();
                col.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                col
            })
            .collect();
        Self {
            sorted_columns,
            nori,
            n_points,
            has_nan: data_ori.as_slice().iter().any(|v| v.is_nan()),
        }
    }

    /// Fallible counterpart of [`SortedReferenceState::from_reference`]: same result on valid input.
    ///
    /// # Errors
    ///
    /// [`FdarError::InvalidDimension`] if `data_ori` is empty, and [`FdarError::InvalidParameter`]
    /// if it contains a NaN.
    pub fn try_from_reference(data_ori: &FdMatrix) -> Result<Self, FdarError> {
        super::check_reference(data_ori)?;
        Ok(Self::from_reference(data_ori))
    }

    /// Whether `query` can be ranked: one value per time point, no NaN here or in the reference.
    #[inline]
    pub(super) fn can_rank(&self, query: impl ExactSizeIterator<Item = f64>) -> bool {
        !self.has_nan && query.len() == self.n_points && !{ query }.any(f64::is_nan)
    }

    /// Returns `(below, above)` -- the count of reference values strictly below
    /// and strictly above `x` at time point `t`.
    ///
    /// The counts mean nothing if `x` or a reference value is NaN.
    ///
    /// Complexity: O(log N) via two binary searches.
    #[inline]
    pub fn rank_at(&self, t: usize, x: f64) -> (usize, usize) {
        let col = &self.sorted_columns[t];
        let below = col.partition_point(|&v| v < x);
        let at_or_below = col.partition_point(|&v| v <= x);
        let above = self.nori - at_or_below;
        (below, above)
    }

    /// Number of reference observations.
    #[inline]
    pub fn nori(&self) -> usize {
        self.nori
    }

    /// Number of evaluation points.
    #[inline]
    pub fn n_points(&self) -> usize {
        self.n_points
    }
}
