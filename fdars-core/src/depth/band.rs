//! Band depth and related measures (BD, MBD, MEI).

use super::checks::{DepthInput, Values};
use crate::dim::Dim;
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use crate::streaming_depth::{
    FullReferenceState, SortedReferenceState, StreamingBd, StreamingDepth, StreamingMbd,
};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Compute Band Depth (BD) for 1D functional data.
///
/// BD(x) = proportion of pairs (i,j) where x lies within the band formed by curves i and j.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::depth::band;
/// use fdars_core::dim::Dim;
///
/// let data = FdMatrix::from_column_major(
///     (0..50).map(|i| (i as f64 * 0.1).sin()).collect(),
///     5, 10,
/// ).unwrap();
/// let depths = band(&data, &data, Dim::One);
/// assert_eq!(depths.len(), 5);
/// assert!(depths.iter().all(|&d| d >= 0.0 && d <= 1.0 + 1e-10));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub(crate) fn band_1d(data_obj: &FdMatrix, data_ori: &FdMatrix) -> Vec<f64> {
    if data_obj.nrows() == 0 || data_ori.nrows() < 2 || data_obj.ncols() == 0 {
        return Vec::new();
    }
    let state = FullReferenceState::from_reference(data_ori);
    let streaming = StreamingBd::new(state);
    streaming.depth_batch(data_obj)
}

/// Compute Modified Band Depth (MBD) for 1D functional data.
///
/// MBD(x) = average over pairs of the proportion of the domain where x is inside the band.
#[must_use = "expensive computation whose result should not be discarded"]
pub(crate) fn modified_band_1d(data_obj: &FdMatrix, data_ori: &FdMatrix) -> Vec<f64> {
    if data_obj.nrows() == 0 || data_ori.nrows() < 2 || data_obj.ncols() == 0 {
        return Vec::new();
    }
    let state = SortedReferenceState::from_reference(data_ori);
    let streaming = StreamingMbd::new(state);
    streaming.depth_batch(data_obj)
}

/// Compute Modified Epigraph Index (MEI) for 1D functional data.
///
/// MEI measures the proportion of time a curve is below other curves.
/// Matches R's `roahd::MEI()`: uses `<=` comparison with 0.5 adjustment for ties.
#[must_use = "expensive computation whose result should not be discarded"]
pub(crate) fn modified_epigraph_index_1d(data_obj: &FdMatrix, data_ori: &FdMatrix) -> Vec<f64> {
    let nobj = data_obj.nrows();
    let nori = data_ori.nrows();
    let n_points = data_obj.ncols();

    if nobj == 0 || nori == 0 || n_points == 0 {
        return Vec::new();
    }

    iter_maybe_parallel!(0..nobj)
        .map(|i| {
            let mut total = 0.0;

            for j in 0..nori {
                let mut count = 0.0;

                for t in 0..n_points {
                    let xi = data_obj[(i, t)];
                    let xj = data_ori[(j, t)];

                    // R's roahd::MEI uses <= for the epigraph condition
                    if xi <= xj {
                        count += 1.0;
                    }
                }

                total += count / n_points as f64;
            }

            total / nori as f64
        })
        .collect()
}

/// Compute Band Depth (BD) for 1D or 2D functional data via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `band_1d`. The `dim` argument makes caller intent explicit.
///
/// # Invalid input
///
/// Curves on a different grid than the reference or a NaN in the reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_band`] returns an error instead.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn band(data_obj: &FdMatrix, data_ori: &FdMatrix, dim: Dim) -> Vec<f64> {
    match dim {
        Dim::One | Dim::Two => ranked(data_obj, data_ori, 2).depths(|| band_1d(data_obj, data_ori)),
    }
}

/// Compute Modified Band Depth (MBD) for 1D or 2D functional data via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `modified_band_1d`. The `dim` argument makes caller intent explicit.
///
/// # Invalid input
///
/// Curves on a different grid than the reference or a NaN in the reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_modified_band`] returns an error instead.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn modified_band(data_obj: &FdMatrix, data_ori: &FdMatrix, dim: Dim) -> Vec<f64> {
    match dim {
        Dim::One | Dim::Two => {
            ranked(data_obj, data_ori, 2).depths(|| modified_band_1d(data_obj, data_ori))
        }
    }
}

/// Compute Modified Epigraph Index (MEI) for 1D or 2D functional data via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `modified_epigraph_index_1d`. The `dim` argument makes caller intent explicit.
///
/// # Invalid input
///
/// Curves on a different grid than the reference or a NaN in the reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_modified_epigraph_index`] returns an error instead.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn modified_epigraph_index(data_obj: &FdMatrix, data_ori: &FdMatrix, dim: Dim) -> Vec<f64> {
    match dim {
        Dim::One | Dim::Two => {
            ranked(data_obj, data_ori, 1).depths(|| modified_epigraph_index_1d(data_obj, data_ori))
        }
    }
}

/// Inputs of a rank-based depth that needs `min_ref` reference curves.
fn ranked<'a>(obj: &'a FdMatrix, ori: &'a FdMatrix, min_ref: usize) -> DepthInput<'a> {
    DepthInput {
        obj,
        ori,
        min_ref,
        values: Values::Ordered,
        params: Ok(()),
    }
}

/// Fallible counterpart of [`band`]: same depths on valid input, an error where [`band`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if objects and reference have different numbers of columns
///   or there are too few reference curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::{band, try_band};
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_band(&data, &data, Dim::One).unwrap(), band(&data, &data, Dim::One));
/// assert!(try_band(&shorter, &data, Dim::One).is_err());
/// assert!(band(&shorter, &data, Dim::One).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_band(data_obj: &FdMatrix, data_ori: &FdMatrix, dim: Dim) -> Result<Vec<f64>, FdarError> {
    match dim {
        Dim::One | Dim::Two => {
            ranked(data_obj, data_ori, 2).try_depths(|| band_1d(data_obj, data_ori))
        }
    }
}

/// Fallible counterpart of [`modified_band`]: same depths on valid input, an error where [`modified_band`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if objects and reference have different numbers of columns
///   or there are too few reference curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::{modified_band, try_modified_band};
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_modified_band(&data, &data, Dim::One).unwrap(), modified_band(&data, &data, Dim::One));
/// assert!(try_modified_band(&shorter, &data, Dim::One).is_err());
/// assert!(modified_band(&shorter, &data, Dim::One).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_modified_band(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    match dim {
        Dim::One | Dim::Two => {
            ranked(data_obj, data_ori, 2).try_depths(|| modified_band_1d(data_obj, data_ori))
        }
    }
}

/// Fallible counterpart of [`modified_epigraph_index`]: same depths on valid input, an error where [`modified_epigraph_index`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if objects and reference have different numbers of columns
///   or there are too few reference curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::{modified_epigraph_index, try_modified_epigraph_index};
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_modified_epigraph_index(&data, &data, Dim::One).unwrap(), modified_epigraph_index(&data, &data, Dim::One));
/// assert!(try_modified_epigraph_index(&shorter, &data, Dim::One).is_err());
/// assert!(modified_epigraph_index(&shorter, &data, Dim::One).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_modified_epigraph_index(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    match dim {
        Dim::One | Dim::Two => ranked(data_obj, data_ori, 1)
            .try_depths(|| modified_epigraph_index_1d(data_obj, data_ori)),
    }
}
