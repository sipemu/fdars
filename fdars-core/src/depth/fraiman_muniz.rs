//! Fraiman-Muniz depth measures.

use super::checks::{DepthInput, Values};
use crate::dim::Dim;
use crate::error::FdarError;
use crate::matrix::FdMatrix;
use crate::streaming_depth::{SortedReferenceState, StreamingDepth, StreamingFraimanMuniz};

/// Compute Fraiman-Muniz depth for 1D functional data.
///
/// Uses the FM1 formula: d = 1 - |0.5 - Fn(x)|
/// With scale=true: d = 2 * min(Fn(x), 1-Fn(x))
///
/// # Arguments
/// * `data_obj` - Data to compute depth for (nobj x n_points)
/// * `data_ori` - Reference data (nori x n_points)
/// * `scale` - Whether to scale the depth values
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::depth::fraiman_muniz;
/// use fdars_core::dim::Dim;
///
/// let data = FdMatrix::from_column_major(
///     (0..50).map(|i| (i as f64 * 0.1).sin()).collect(),
///     5, 10,
/// ).unwrap();
/// let depths = fraiman_muniz(&data, &data, true, Dim::One);
/// assert_eq!(depths.len(), 5);
/// // Depths should be in [0, 1]
/// assert!(depths.iter().all(|&d| d >= 0.0 && d <= 1.0 + 1e-10));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub(crate) fn fraiman_muniz_1d(data_obj: &FdMatrix, data_ori: &FdMatrix, scale: bool) -> Vec<f64> {
    if data_obj.nrows() == 0 || data_ori.nrows() == 0 || data_obj.ncols() == 0 {
        return Vec::new();
    }
    let state = SortedReferenceState::from_reference(data_ori);
    let streaming = StreamingFraimanMuniz::new(state, scale);
    streaming.depth_batch(data_obj)
}

/// Compute Fraiman-Muniz depth for 1D or 2D functional data via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `fraiman_muniz_1d`. The `dim` argument makes caller intent explicit and
/// provides a single future seam should a real 2D specialization ever be needed.
///
/// # Arguments
/// * `data_obj` - Data to compute depth for
/// * `data_ori` - Reference data
/// * `scale` - Whether to scale the depth values
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// # Invalid input
///
/// Curves on a different grid than the reference or a NaN in the reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_fraiman_muniz`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::fraiman_muniz;
/// use fdars_core::{Dim, FdMatrix};
///
/// // Constant curves 0, 1, 2, 3 and 9.
/// let data = FdMatrix::from_column_major([0.0, 1.0, 2.0, 3.0, 9.0].repeat(4), 5, 4).unwrap();
/// let depth = fraiman_muniz(&data, &data, true, Dim::One);
/// // With F = 1/5, ..., 5/5, the share of curves that are not above, the depth is 2 min(F, 1 - F).
/// for (d, expected) in depth.iter().zip([0.4, 0.8, 0.8, 0.4, 0.0]) {
///     assert!((d - expected).abs() < 1e-12);
/// }
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn fraiman_muniz(data_obj: &FdMatrix, data_ori: &FdMatrix, scale: bool, dim: Dim) -> Vec<f64> {
    match dim {
        Dim::One | Dim::Two => {
            fm_input(data_obj, data_ori).depths(|| fraiman_muniz_1d(data_obj, data_ori, scale))
        }
    }
}

fn fm_input<'a>(obj: &'a FdMatrix, ori: &'a FdMatrix) -> DepthInput<'a> {
    DepthInput {
        obj,
        ori,
        min_ref: 1,
        values: Values::Ordered,
        params: Ok(()),
    }
}

/// Fallible counterpart of [`fraiman_muniz`]: same depths on valid input, an error where [`fraiman_muniz`]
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
/// use fdars_core::depth::{fraiman_muniz, try_fraiman_muniz};
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_fraiman_muniz(&data, &data, true, Dim::One).unwrap(), fraiman_muniz(&data, &data, true, Dim::One));
/// assert!(try_fraiman_muniz(&shorter, &data, true, Dim::One).is_err());
/// assert!(fraiman_muniz(&shorter, &data, true, Dim::One).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_fraiman_muniz(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    scale: bool,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    match dim {
        Dim::One | Dim::Two => {
            fm_input(data_obj, data_ori).try_depths(|| fraiman_muniz_1d(data_obj, data_ori, scale))
        }
    }
}
