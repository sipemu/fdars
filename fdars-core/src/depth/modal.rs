//! Modal depth measures.

use super::checks::{check_bandwidth, DepthInput, Values};
use crate::autodiff::Scalar;
use crate::dim::Dim;
use crate::error::FdarError;
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use crate::new_data::{check_finite_curve, nan_scalar};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Compute modal depth for 1D functional data.
///
/// Uses a Gaussian kernel to measure density around each curve.
///
/// # Arguments
/// * `data_obj` - Data to compute depth for
/// * `data_ori` - Reference data
/// * `h` - Bandwidth parameter
#[must_use = "expensive computation whose result should not be discarded"]
pub(crate) fn modal_1d(data_obj: &FdMatrix, data_ori: &FdMatrix, h: f64) -> Vec<f64> {
    let nobj = data_obj.nrows();
    let nori = data_ori.nrows();
    let n_points = data_obj.ncols();

    if nobj == 0 || nori == 0 || n_points == 0 {
        return Vec::new();
    }

    iter_maybe_parallel!(0..nobj)
        .map(|i| {
            let mut depth = 0.0;

            for j in 0..nori {
                let dist_sq = data_obj.row_l2_sq(i, data_ori, j);
                let dist = (dist_sq / n_points as f64).sqrt();
                let kernel_val = (-0.5 * (dist / h).powi(2)).exp();
                depth += kernel_val;
            }

            depth / nori as f64
        })
        .collect()
}

/// Compute modal depth for 1D or 2D functional data via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `modal_1d`. The `dim` argument makes caller intent explicit and provides a
/// single future seam should a real 2D specialization ever be needed.
///
/// # Arguments
/// * `data_obj` - Data to compute depth for
/// * `data_ori` - Reference data
/// * `h` - Bandwidth parameter
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// # Invalid input
///
/// Curves on a different grid than the reference, a bandwidth that is not finite and > 0, or a NaN in the reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_modal`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::modal;
/// use fdars_core::{Dim, FdMatrix};
///
/// // Three curves near 0 and one at 9: the depth is a kernel density, so it is high where curves are dense.
/// let data = FdMatrix::from_column_major([0.0, 0.1, 0.2, 9.0].repeat(5), 4, 5).unwrap();
/// let depth = modal(&data, &data, 0.5, Dim::One);
/// assert!(depth[1] > depth[0] && depth[0] > 2.0 * depth[3]);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn modal(data_obj: &FdMatrix, data_ori: &FdMatrix, h: f64, dim: Dim) -> Vec<f64> {
    match dim {
        Dim::One | Dim::Two => {
            modal_input(data_obj, data_ori, h).depths(|| modal_1d(data_obj, data_ori, h))
        }
    }
}

fn modal_input<'a>(obj: &'a FdMatrix, ori: &'a FdMatrix, h: f64) -> DepthInput<'a> {
    DepthInput {
        obj,
        ori,
        min_ref: 1,
        values: Values::Finite,
        params: check_bandwidth(h),
    }
}

/// Fallible counterpart of [`modal`]: same depths on valid input, an error where [`modal`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if objects and reference have different numbers of columns
///   or there are too few reference curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `h` is not
///   finite and > 0.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::{modal, try_modal};
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_modal(&data, &data, 0.5, Dim::One).unwrap(), modal(&data, &data, 0.5, Dim::One));
/// assert!(try_modal(&shorter, &data, 0.5, Dim::One).is_err());
/// assert!(modal(&shorter, &data, 0.5, Dim::One).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_modal(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    h: f64,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    match dim {
        Dim::One | Dim::Two => {
            modal_input(data_obj, data_ori, h).try_depths(|| modal_1d(data_obj, data_ori, h))
        }
    }
}

/// Generic-over-`Scalar`, differentiable modal depth of a single curve (DOP-04).
///
/// Kernel-density depth of `curve` against the `reference` set:
/// `depth = (1/nref) · Σ_j exp(-0.5·(dist_j / h)²)`, where
/// `dist_j = sqrt( Σ_t (curve[t] - reference[j,t])² / n )`.
///
/// The **object curve** carries the scalar type `T`, so at `T = Dual` / `T = Var`
/// the returned depth propagates exact gradients w.r.t. the curve values. The
/// reference curves and bandwidth `h` stay `f64` (lifted via `T::from_f64`). Modal
/// depth is smooth everywhere (Gaussian kernel + L2, no rank/sort/indicator ops),
/// which is why it is the differentiable depth measure.
///
/// At `T = f64` this reproduces one row of `modal_1d` to within rounding
/// (~1e-12; `modal_1d` uses `f64::powi(2)` which is not bit-guaranteed equal to
/// `u*u`). Returns `T::zero()` for an empty reference set, and NaN (with NaN gradient) if the
/// reference has a different number of points than `curve` or `h` is not finite and > 0.
/// [`try_modal_depth_generic`] returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::modal_depth_generic;
/// use fdars_core::matrix::FdMatrix;
///
/// // 3 reference curves × 4 points (column-major), plus a query curve.
/// let reference = FdMatrix::from_column_major(
///     vec![0.0, 1.0, -1.0, 0.1, 1.1, -0.9, 0.0, 1.0, -1.0, -0.1, 0.9, -1.1],
///     3,
///     4,
/// )
/// .unwrap();
/// let curve = vec![0.05, 1.05, -0.95, 0.0];
/// let d = modal_depth_generic::<f64>(&curve, &reference, 0.5);
/// assert!(d > 0.0 && d <= 1.0);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn modal_depth_generic<T: Scalar>(curve: &[T], reference: &FdMatrix, h: f64) -> T {
    let nref = reference.nrows();
    let n_points = curve.len();
    if nref == 0 || n_points == 0 {
        return T::zero();
    }
    if reference.ncols() != n_points || check_bandwidth(h).is_err() {
        return nan_scalar(curve);
    }
    let inv_n = T::from_f64(n_points as f64);
    let h_t = T::from_f64(h);
    let neg_half = T::from_f64(-0.5);

    let mut depth = T::zero();
    for j in 0..nref {
        let mut dist_sq = T::zero();
        for t in 0..n_points {
            let diff = curve[t] - T::from_f64(reference[(j, t)]);
            dist_sq += diff * diff;
        }
        // Match modal_1d's arithmetic order for f64 parity:
        // dist = sqrt(dist_sq / n); kernel = exp(-0.5 * (dist/h)^2).
        let dist = (dist_sq / inv_n).sqrt();
        let u = dist / h_t;
        let kernel = (neg_half * (u * u)).exp();
        depth += kernel;
    }
    depth / T::from_f64(nref as f64)
}

/// Fallible counterpart of [`modal_depth_generic`]: the same depth on valid input, an error
/// instead of NaN or of the zero for an empty reference.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if `reference` is empty or its number of columns is not
///   `curve.len()`.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `h` is not finite and > 0.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::try_modal_depth_generic;
/// use fdars_core::matrix::FdMatrix;
///
/// let reference = FdMatrix::from_column_major(vec![0.0, 1.0, 0.0, 1.0], 2, 2).unwrap();
/// // Distances 0 and 1 to the two curves.
/// let d = try_modal_depth_generic(&[0.0, 0.0], &reference, 1.0).unwrap();
/// assert!((d - 0.5 * (1.0 + (-0.5_f64).exp())).abs() < 1e-15);
/// assert!(try_modal_depth_generic(&[0.0], &reference, 1.0).is_err());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_modal_depth_generic<T: Scalar>(
    curve: &[T],
    reference: &FdMatrix,
    h: f64,
) -> Result<T, FdarError> {
    if reference.is_empty() || reference.ncols() != curve.len() {
        return Err(FdarError::InvalidDimension {
            parameter: "reference",
            expected: format!("at least 1 row and {} columns", curve.len()),
            actual: format!("{}x{}", reference.nrows(), reference.ncols()),
        });
    }
    check_bandwidth(h)?;
    check_finite_curve(curve, "curve")?;
    crate::linalg::check_finite_input(reference.as_slice(), "reference")?;
    Ok(modal_depth_generic(curve, reference, h))
}
