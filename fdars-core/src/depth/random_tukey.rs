//! Random Tukey depth measures.

use crate::dim::Dim;
use crate::error::FdarError;
use crate::matrix::FdMatrix;

use super::checks::{check_nproj, DepthInput, Values};
use super::random_depth_core;

/// Compute random Tukey depth for 1D functional data.
///
/// Takes the minimum over all random projections (more conservative than RP depth).
#[must_use = "expensive computation whose result should not be discarded"]
pub(crate) fn random_tukey_1d(data_obj: &FdMatrix, data_ori: &FdMatrix, nproj: usize) -> Vec<f64> {
    random_tukey_1d_seeded(data_obj, data_ori, nproj, None)
}

/// Compute random Tukey depth with optional seed for reproducibility.
///
/// # Invalid input
///
/// Curves on a different grid than the reference or a NaN or infinite value in the reference make every depth NaN.
/// A NaN in an object makes its own depth NaN. [`try_random_tukey_1d_seeded`] returns an error instead.
/// `nproj = 0` gives an empty result.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn random_tukey_1d_seeded(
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
        f64::INFINITY,
        f64::min,
        |acc, _| acc,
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

/// Fallible counterpart of [`random_tukey_1d_seeded`]: same depths on valid input, an error where [`random_tukey_1d_seeded`]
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
/// use fdars_core::depth::{random_tukey_1d_seeded, try_random_tukey_1d_seeded};
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// let shorter = FdMatrix::zeros(2, 9);
/// assert_eq!(try_random_tukey_1d_seeded(&data, &data, 20, Some(1)).unwrap(), random_tukey_1d_seeded(&data, &data, 20, Some(1)));
/// assert!(try_random_tukey_1d_seeded(&shorter, &data, 20, Some(1)).is_err());
/// assert!(random_tukey_1d_seeded(&shorter, &data, 20, Some(1)).iter().all(|d| d.is_nan()));
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_random_tukey_1d_seeded(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
    seed: Option<u64>,
) -> Result<Vec<f64>, FdarError> {
    projection_input(data_obj, data_ori, nproj)
        .try_depths(|| seeded_depths(data_obj, data_ori, nproj, seed))
}

/// Compute random Tukey depth for 1D or 2D functional data via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `random_tukey_1d`. Because `random_tukey_1d` draws fresh entropy from
/// `thread_rng()` (no public seed), the forwarding is a compile-time guarantee
/// (single-arm `match`), not a runtime-equality one; use
/// [`random_tukey_1d_seeded`] for reproducible results.
///
/// # Arguments
/// * `data_obj` - Data to compute depth for
/// * `data_ori` - Reference data
/// * `nproj` - Number of random projections
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// Invalid input is treated as in [`random_tukey_1d_seeded`]; [`try_random_tukey`] returns an error.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn random_tukey(data_obj: &FdMatrix, data_ori: &FdMatrix, nproj: usize, dim: Dim) -> Vec<f64> {
    match dim {
        Dim::One | Dim::Two => random_tukey_1d(data_obj, data_ori, nproj),
    }
}

/// Fallible counterpart of [`random_tukey`]: an error where [`random_tukey`]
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
/// use fdars_core::depth::try_random_tukey;
/// use fdars_core::dim::Dim;
/// use fdars_core::matrix::FdMatrix;
///
/// let values = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
/// let data = FdMatrix::from_column_major(values, 5, 10).unwrap();
/// assert_eq!(try_random_tukey(&data, &data, 20, Dim::One).unwrap().len(), 5);
/// assert!(try_random_tukey(&FdMatrix::zeros(2, 9), &data, 20, Dim::One).is_err());
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn try_random_tukey(
    data_obj: &FdMatrix,
    data_ori: &FdMatrix,
    nproj: usize,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    match dim {
        Dim::One | Dim::Two => try_random_tukey_1d_seeded(data_obj, data_ori, nproj, None),
    }
}
