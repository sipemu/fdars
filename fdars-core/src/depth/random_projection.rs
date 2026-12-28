//! Random projection depth measures.

use crate::dim::Dim;
use crate::error::FdarError;
use crate::matrix::FdMatrix;

use super::checks::{check_nproj, DepthInput, Values};
use super::random_depth_core;

/// Compute random projection depth for 1D functional data.
///
/// Projects curves to scalars using random projections and computes
/// average univariate depth.
///
/// # Arguments
/// * `data_obj` - Data to compute depth for
/// * `data_ori` - Reference data
/// * `nproj` - Number of random projections
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::depth::random_projection;
/// use fdars_core::dim::Dim;
///
/// let data = FdMatrix::from_column_major(
///     (0..50).map(|i| (i as f64 * 0.1).sin()).collect(),
///     5, 10,
/// ).unwrap();
/// let depths = random_projection(&data, &data, 50, Dim::One);
/// assert_eq!(depths.len(), 5);
/// assert!(depths.iter().all(|&d| d >= 0.0));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub(crate) fn random_projection_1d(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
) -> Vec<f64> {
    random_projection_1d_seeded(data_obj, data_ori, nproj, None)
}

/// Compute random projection depth with optional seed for reproducibility.
///
/// # Invalid input
///
/// Curves on a different grid than the reference or a NaN or infinite value in the reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_random_projection_1d_seeded`] returns an error instead.
/// `nproj = 0` gives an empty result.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::random_projection_1d_seeded;
/// use fdars_core::FdMatrix;
///
/// // Constant curves 0, 1, 2, 3 and 9.
/// let data = FdMatrix::from_column_major([0.0, 1.0, 2.0, 3.0, 9.0].repeat(4), 5, 4).unwrap();
/// // Constant curves keep their order, up to the direction, in every projection.
/// let depth = random_projection_1d_seeded(&data, &data, 50, Some(7));
/// assert!(depth[2] > depth[1] && depth[1] > depth[0]);
/// // The seed makes the result reproducible.
/// assert_eq!(depth, random_projection_1d_seeded(&data, &data, 50, Some(7)));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn random_projection_1d_seeded(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
    seed: Option<u64>,
) -> Vec<f64> {
    if nproj == 0 {
        return Vec::new();
    }
    projection_input(data_obj, data_ori, nproj)
        .depths(|| seeded_depths(data_obj, data_ori, nproj, seed))
}

fn seeded_depths(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
    seed: Option<u64>,
) -> Vec<f64> {
    random_depth_core(
        data_obj,
        data_ori,
        nproj,
        seed,
        0.0,
        |acc, d| acc + d,
        |acc, n| acc / n as f64,
    )
}

fn projection_input<'a>(obj: &'a FdMatrix, ori: &'a FdMatrix, nproj: usize) -> DepthInput<'a> {
    DepthInput {
        obj,
        ori,
        min_ref: 1,
        values: Values::Finite,
        params: check_nproj(nproj),
    }
}

/// Fallible counterpart of [`random_projection_1d_seeded`]: same depths on valid input, an error where [`random_projection_1d_seeded`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if objects and reference have different numbers of columns
///   or there are too few reference curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `nproj` is 0.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::{random_projection_1d_seeded, try_random_projection_1d_seeded};
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_random_projection_1d_seeded(&data, &data, 20, Some(1)).unwrap(), random_projection_1d_seeded(&data, &data, 20, Some(1)));
/// assert!(try_random_projection_1d_seeded(&shorter, &data, 20, Some(1)).is_err());
/// assert!(random_projection_1d_seeded(&shorter, &data, 20, Some(1)).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_random_projection_1d_seeded(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
    seed: Option<u64>,
) -> Result<Vec<f64>, FdarError> {
    projection_input(data_obj, data_ori, nproj)
        .try_depths(|| seeded_depths(data_obj, data_ori, nproj, seed))
}

/// Compute random projection depth for 1D or 2D functional data via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `random_projection_1d`. Because `random_projection_1d` draws fresh entropy
/// from `thread_rng()` (no public seed), the forwarding is a compile-time
/// guarantee (single-arm `match`), not a runtime-equality one; use
/// [`random_projection_1d_seeded`] for reproducible results.
///
/// # Arguments
/// * `data_obj` - Data to compute depth for
/// * `data_ori` - Reference data
/// * `nproj` - Number of random projections
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// Invalid input is treated as in [`random_projection_1d_seeded`]; [`try_random_projection`] returns an error.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn random_projection(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
    dim: Dim,
) -> Vec<f64> {
    match dim {
        Dim::One | Dim::Two => random_projection_1d(data_obj, data_ori, nproj),
    }
}

/// Fallible counterpart of [`random_projection`]: an error where [`random_projection`]
/// returns NaN.
///
/// # Errors
///
/// * [`FdarError::InvalidDimension`] if objects and reference have different numbers of columns
///   or there are too few reference curves.
/// * [`FdarError::InvalidParameter`] if a value is NaN or infinite, or `nproj` is 0.
///
/// # Examples
///
/// ```
/// use fdars_core::depth::try_random_projection;
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// assert_eq!(try_random_projection(&data, &data, 20, Dim::One).unwrap().len(), 5);
/// assert!(try_random_projection(&FdMatrix::zeros(2, 9), &data, 20, Dim::One).is_err());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_random_projection(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    match dim {
        Dim::One | Dim::Two => try_random_projection_1d_seeded(data_obj, data_ori, nproj, None),
    }
}
