//! Functional data operations: mean, center, derivatives, norms, and geometric median.

use crate::dim::Dim;
use crate::error::FdarError;
use crate::grid::{
    fpca_weights, fpca_weights_2d, is_even_grid, validate_argvals, validate_norm_grid,
};
#[cfg(test)]
use crate::helpers::simpsons_weights;
use crate::helpers::{lp_order_is_valid, max_abs_nan, validate_lp_order, NUMERICAL_EPS};
use crate::iter_maybe_parallel;
use crate::matrix::FdMatrix;
use crate::metric::checks::check_points;
use crate::new_data::nan_matrix;
use crate::utility::{check_curves, check_not_negative, check_not_zero};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

/// Three-point derivative at a point with neighbours at the distances `h_l` and `h_r`: the mean of the
/// two neighbouring slopes, each weighted by the width of the opposite interval. It is exact for
/// parabolas. `(next - prev) / (h_l + h_r)` weights each slope by its own width and is exact only for
/// lines if the widths differ.
///
/// If a point is repeated or the grid turns around, that simple quotient is all there is.
#[inline]
fn three_point_slope(prev: f64, value: f64, next: f64, h_l: f64, h_r: f64) -> f64 {
    if h_l * h_r > 0.0 {
        let left = (value - prev) / h_l;
        let right = (next - value) / h_r;
        left + (right - left) * (h_l / (h_l + h_r))
    } else {
        (next - prev) / (h_l + h_r)
    }
}

/// Steps of one axis for finite differences.
struct DiffAxis {
    /// Distance of the points used at each index: one step at the ends, two inside.
    steps: Vec<f64>,
    /// Single steps of a grid that is not even; `None` on an even one.
    uneven: Option<Vec<f64>>,
}

impl DiffAxis {
    fn new(argvals: &[f64]) -> Self {
        Self {
            steps: compute_step_sizes(argvals),
            uneven: uneven_steps(argvals),
        }
    }

    /// Derivative at index `idx`: one-sided at the ends, central inside.
    fn diff(&self, values: impl Fn(usize) -> f64, idx: usize) -> f64 {
        let last = self.steps.len() - 1;
        if idx == 0 {
            (values(1) - values(0)) / self.steps[0]
        } else if idx == last {
            (values(last) - values(last - 1)) / self.steps[last]
        } else if let Some(h) = &self.uneven {
            let (prev, next) = (values(idx - 1), values(idx + 1));
            three_point_slope(prev, values(idx), next, h[idx - 1], h[idx])
        } else {
            (values(idx + 1) - values(idx - 1)) / self.steps[idx]
        }
    }
}

/// Steps between neighbouring points, or `None` if they are equal up to rounding.
fn uneven_steps(argvals: &[f64]) -> Option<Vec<f64>> {
    (!is_even_grid(argvals)).then(|| argvals.windows(2).map(|w| w[1] - w[0]).collect())
}

/// Compute 2D partial derivatives at a single grid point.
///
/// Returns (∂f/∂s, ∂f/∂t, ∂²f/∂s∂t) using finite differences.
fn compute_2d_derivatives(
    get_val: impl Fn(usize, usize) -> f64,
    si: usize,
    ti: usize,
    m1: usize,
    m2: usize,
    axis_s: &DiffAxis,
    axis_t: &DiffAxis,
) -> (f64, f64, f64) {
    // ∂f/∂s
    let ds = axis_s.diff(|s| get_val(s, ti), si);

    // ∂f/∂t
    let dt = axis_t.diff(|t| get_val(si, t), ti);

    // ∂²f/∂s∂t (mixed partial)
    if axis_s.uneven.is_some() || axis_t.uneven.is_some() {
        let dsdt = axis_t.diff(|t| axis_s.diff(|s| get_val(s, t), si), ti);
        return (ds, dt, dsdt);
    }
    let denom = axis_s.steps[si] * axis_t.steps[ti];

    // Get the appropriate indices for s and t differences
    let (s_lo, s_hi) = if si == 0 {
        (0, 1)
    } else if si == m1 - 1 {
        (m1 - 2, m1 - 1)
    } else {
        (si - 1, si + 1)
    };

    let (t_lo, t_hi) = if ti == 0 {
        (0, 1)
    } else if ti == m2 - 1 {
        (m2 - 2, m2 - 1)
    } else {
        (ti - 1, ti + 1)
    };

    let dsdt = (get_val(s_hi, t_hi) - get_val(s_lo, t_hi) - get_val(s_hi, t_lo)
        + get_val(s_lo, t_lo))
        / denom;

    (ds, dt, dsdt)
}

/// Perform Weiszfeld iteration to compute geometric median.
///
/// This is the core algorithm shared by 1D and 2D geometric median computations.
fn weiszfeld_iteration(data: &FdMatrix, weights: &[f64], max_iter: usize, tol: f64) -> Vec<f64> {
    let (n, m) = data.shape();

    // Initialize with the mean
    let mut median: Vec<f64> = (0..m)
        .map(|j| {
            let col = data.column(j);
            col.iter().sum::<f64>() / n as f64
        })
        .collect();

    for _ in 0..max_iter {
        // Compute distances from current median to all curves
        let distances: Vec<f64> = (0..n)
            .map(|i| {
                let mut dist_sq = 0.0;
                for j in 0..m {
                    let diff = data[(i, j)] - median[j];
                    dist_sq += diff * diff * weights[j];
                }
                dist_sq.sqrt()
            })
            .collect();

        // Compute weights (1/distance), handling zero distances
        let inv_distances: Vec<f64> = distances
            .iter()
            .map(|d| {
                if *d > NUMERICAL_EPS {
                    1.0 / d
                } else {
                    1.0 / NUMERICAL_EPS
                }
            })
            .collect();

        let sum_inv_dist: f64 = inv_distances.iter().sum();

        // Update median using Weiszfeld iteration
        let new_median: Vec<f64> = (0..m)
            .map(|j| {
                let mut weighted_sum = 0.0;
                for i in 0..n {
                    weighted_sum += data[(i, j)] * inv_distances[i];
                }
                weighted_sum / sum_inv_dist
            })
            .collect();

        // Check convergence
        let diff: f64 = median
            .iter()
            .zip(new_median.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / m as f64;

        median = new_median;

        if diff < tol {
            break;
        }
    }

    median
}

/// Compute the mean function across all samples (1D).
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
///
/// # Returns
/// Mean function values at each evaluation point
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::mean;
/// use fdars_core::dim::Dim;
///
/// // 3 curves at 4 evaluation points
/// let data = FdMatrix::from_column_major(
///     vec![1.0, 2.0, 3.0,  4.0, 5.0, 6.0,  7.0, 8.0, 9.0,  10.0, 11.0, 12.0],
///     3, 4,
/// ).unwrap();
/// let mean = mean(&data, Dim::One);
/// assert_eq!(mean.len(), 4);
/// assert!((mean[0] - 2.0).abs() < 1e-10); // mean of [1, 2, 3]
/// ```
pub(crate) fn mean_1d(data: &FdMatrix) -> Vec<f64> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return Vec::new();
    }

    iter_maybe_parallel!(0..m)
        .map(|j| {
            let col = data.column(j);
            col.iter().sum::<f64>() / n as f64
        })
        .collect()
}

/// Compute the mean function for 1D or 2D functional data via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one (both compute the pointwise mean
/// over the flattened column-major grid), so both [`Dim`] arms forward to
/// `mean_1d`. The `dim` argument makes caller intent explicit and provides a
/// single future seam should a real 2D specialization ever be needed.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// # Examples
///
/// ```
/// use fdars_core::fdata::mean;
/// use fdars_core::{Dim, FdMatrix};
///
/// // The curves 1, 2, 3 and 3, 6, 9, one in each row.
/// let data = FdMatrix::from_column_major(vec![1.0, 3.0, 2.0, 6.0, 3.0, 9.0], 2, 3).unwrap();
/// assert_eq!(mean(&data, Dim::One), [2.0, 4.0, 6.0]);
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn mean(data: &FdMatrix, dim: Dim) -> Vec<f64> {
    match dim {
        Dim::One | Dim::Two => mean_1d(data),
    }
}

/// Center functional data by subtracting the mean function.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
///
/// # Returns
/// Centered data matrix
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::{center, mean};
/// use fdars_core::dim::Dim;
///
/// let data = FdMatrix::from_column_major(
///     vec![1.0, 3.0, 2.0, 4.0, 3.0, 5.0], 2, 3,
/// ).unwrap();
/// let centered = center(&data, Dim::One);
/// assert_eq!(centered.shape(), (2, 3));
/// // Column means of centered data should be zero
/// let means = mean(&centered, Dim::One);
/// assert!(means.iter().all(|m| m.abs() < 1e-10));
/// ```
pub(crate) fn center_1d(data: &FdMatrix) -> FdMatrix {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return FdMatrix::zeros(0, 0);
    }

    // First compute the mean for each column (parallelized)
    let means: Vec<f64> = iter_maybe_parallel!(0..m)
        .map(|j| {
            let col = data.column(j);
            col.iter().sum::<f64>() / n as f64
        })
        .collect();

    // Create centered data
    let mut centered = FdMatrix::zeros(n, m);
    for j in 0..m {
        let col = centered.column_mut(j);
        let src = data.column(j);
        for i in 0..n {
            col[i] = src[i] - means[j];
        }
    }

    centered
}

/// Center functional data by subtracting the mean function via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `center_1d`. The `dim` argument makes caller intent explicit and provides a
/// single future seam should a real 2D specialization ever be needed.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
pub fn center(data: &FdMatrix, dim: Dim) -> FdMatrix {
    match dim {
        Dim::One | Dim::Two => center_1d(data),
    }
}

/// Compute pointwise sample variance of functional data (Bessel-corrected, ddof = n-1).
///
/// For each evaluation point j, computes the sample variance across the n curves:
/// `var[j] = sum_i (data[(i,j)] - mean[j])^2 / (n - 1)`
///
/// This is a plain pointwise statistic (no integration weights), matching
/// `FDataGrid.var()` in scikit-fda.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m), requires n >= 2.
///
/// # Returns
/// Length-m vector of pointwise sample variances.
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `n < 2` (Bessel correction requires at least
/// two observations).
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::functional_variance;
///
/// let data = FdMatrix::from_column_major(vec![1.0, 3.0, 4.0, 2.0], 2, 2).unwrap();
/// let var = functional_variance(&data).unwrap();
/// assert_eq!(var.len(), 2);
/// assert!((var[0] - 2.0).abs() < 1e-10); // Bessel-corrected variance
/// ```
pub fn functional_variance(data: &FdMatrix) -> Result<Vec<f64>, FdarError> {
    let (n, m) = data.shape();
    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: ">= 2 rows".to_string(),
            actual: n.to_string(),
        });
    }
    let means = mean_1d(data);
    let var: Vec<f64> = (0..m)
        .map(|j| {
            let col = data.column(j);
            let mu = means[j];
            col.iter().map(|&x| (x - mu).powi(2)).sum::<f64>() / (n - 1) as f64
        })
        .collect();
    Ok(var)
}

/// Compute pointwise sample standard deviation of functional data (ddof = n-1).
///
/// Delegates to [`functional_variance`] so that `functional_std(data)[j]^2 ==
/// functional_variance(data)[j]` holds by construction.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m), requires n >= 2.
///
/// # Returns
/// Length-m vector of pointwise sample standard deviations.
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `n < 2`.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::{functional_std, functional_variance};
///
/// let data = FdMatrix::from_column_major(vec![1.0, 3.0, 4.0, 2.0], 2, 2).unwrap();
/// let std = functional_std(&data).unwrap();
/// let var = functional_variance(&data).unwrap();
/// // std^2 == var pointwise
/// for j in 0..2 {
///     assert!((std[j].powi(2) - var[j]).abs() < 1e-10);
/// }
/// ```
pub fn functional_std(data: &FdMatrix) -> Result<Vec<f64>, FdarError> {
    Ok(functional_variance(data)?
        .iter()
        .map(|v| v.sqrt())
        .collect())
}

/// Compute the M×M sample covariance matrix of functional data (Bessel-corrected, ddof = n-1).
///
/// For each pair of evaluation points `(j1, j2)`, computes the sample covariance across
/// the n curves:
/// `cov[j1, j2] = sum_i (data[(i,j1)] - mean[j1]) * (data[(i,j2)] - mean[j2]) / (n - 1)`
///
/// The diagonal equals `functional_variance(data)` pointwise. The result is a symmetric
/// M×M [`FdMatrix`] stored in column-major order.
///
/// This is an O(n·m²) operation — may be expensive for large m.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m), requires n >= 2.
///
/// # Returns
/// M×M sample covariance [`FdMatrix`].
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `n < 2`, or
/// [`FdarError::InvalidParameter`] if `m * m` overflows `usize`.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::{functional_covariance, functional_variance};
///
/// let data = FdMatrix::from_column_major(vec![1.0, 3.0, 4.0, 2.0], 2, 2).unwrap();
/// let cov = functional_covariance(&data).unwrap();
/// assert_eq!(cov.shape(), (2, 2));
/// let var = functional_variance(&data).unwrap();
/// // Diagonal matches variance
/// assert!((cov[(0, 0)] - var[0]).abs() < 1e-10);
/// assert!((cov[(1, 1)] - var[1]).abs() < 1e-10);
/// ```
pub fn functional_covariance(data: &FdMatrix) -> Result<FdMatrix, FdarError> {
    let (n, m) = data.shape();
    if n < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: ">= 2 rows".to_string(),
            actual: n.to_string(),
        });
    }
    // Guard against usize overflow in M×M allocation (threat T-10-02-04)
    m.checked_mul(m)
        .ok_or_else(|| FdarError::InvalidParameter {
            parameter: "data",
            message: format!(
                "m={m} is too large: m*m would overflow usize (max {})",
                usize::MAX
            ),
        })?;

    let centered = center_1d(data);
    let mut cov = FdMatrix::zeros(m, m);
    let denom = (n - 1) as f64;
    for j1 in 0..m {
        let col1 = centered.column(j1);
        for j2 in j1..m {
            let col2 = centered.column(j2);
            let val: f64 = col1
                .iter()
                .zip(col2.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>()
                / denom;
            cov[(j1, j2)] = val;
            cov[(j2, j1)] = val; // symmetric
        }
    }
    Ok(cov)
}

/// Return the index of the deepest curve under the Fraiman-Muniz depth measure.
///
/// Computes self-depth scores (`fraiman_muniz_1d(data, data, true)`) and returns the
/// index `i*` of the curve with the maximum depth — the functional analog of the
/// depth-based median. The curve itself can be retrieved with `data.row(i*)` or
/// `data[(i*, j)]`.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m), requires n >= 1.
///
/// # Returns
/// Index of the deepest curve.
///
/// # Errors
/// Returns [`FdarError::InvalidDimension`] if `data` is empty, and
/// [`FdarError::InvalidParameter`] if it contains a NaN. Infinite values are valid, because the depth
/// only ranks the values.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::depth_based_median;
///
/// // 3 curves on 5 points; the middle curve (index 1) is most central
/// let data = FdMatrix::from_column_major(
///     vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
///     3, 5,
/// ).unwrap();
/// let idx = depth_based_median(&data).unwrap();
/// assert_eq!(idx, 1);
/// ```
pub fn depth_based_median(data: &FdMatrix) -> Result<usize, FdarError> {
    let (n, _) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: ">= 1 row".to_string(),
            actual: "0".to_string(),
        });
    }
    check_rankable(data)?;
    let depths = crate::depth::fraiman_muniz_1d(data, data, true);
    depths
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .ok_or_else(|| FdarError::ComputationFailed {
            operation: "depth_based_median",
            detail: "depth vector is empty".to_string(),
        })
}

/// Require at least one point and no NaN, which has no rank and makes every depth NaN.
fn check_rankable(data: &FdMatrix) -> Result<(), FdarError> {
    check_not_zero(data.ncols(), "data")?;
    crate::depth::checks::check_no_nan(data, "data")
}

/// Compute the depth-trimmed mean of functional data.
///
/// Excludes the `floor(alpha * n)` least-deep curves (by Fraiman-Muniz depth) and
/// returns the pointwise mean of the remaining curves. With `alpha = 0`, all curves
/// are retained and the result equals [`mean`] exactly.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m), requires n >= 1.
/// * `alpha` - Trimming fraction in `[0, 1)`. A value of `alpha = 0.2` removes the
///   20% least-deep curves before averaging.
///
/// # Returns
/// Length-m vector of trimmed pointwise mean values.
///
/// # Errors
/// Returns [`FdarError::InvalidParameter`] if `alpha` is not in `[0, 1)`,
/// or `data` contains a NaN, and [`FdarError::InvalidDimension`] if `data` is empty.
/// Infinite values are valid, because the depth only ranks the values.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::{trim_mean, mean};
/// use fdars_core::dim::Dim;
///
/// let data = FdMatrix::from_column_major(
///     vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2,
/// ).unwrap();
/// // alpha=0 => no trimming => equals mean
/// let tm = trim_mean(&data, 0.0).unwrap();
/// let mu = mean(&data, Dim::One);
/// for j in 0..2 {
///     assert!((tm[j] - mu[j]).abs() < 1e-10);
/// }
/// ```
pub fn trim_mean(data: &FdMatrix, alpha: f64) -> Result<Vec<f64>, FdarError> {
    if !(0.0..1.0).contains(&alpha) {
        return Err(FdarError::InvalidParameter {
            parameter: "alpha",
            message: format!("must be in [0, 1), got {alpha}"),
        });
    }
    let (n, m) = data.shape();
    if n == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: ">= 1 row".to_string(),
            actual: "0".to_string(),
        });
    }

    check_rankable(data)?;

    // Compute self-depth for all curves
    let depths = crate::depth::fraiman_muniz_1d(data, data, true);

    // Determine how many curves to drop (least-deep)
    let k = (alpha * n as f64).floor() as usize;

    // Sort indices by descending depth; retain the n-k deepest
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_unstable_by(|&a, &b| {
        depths[b]
            .partial_cmp(&depths[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let retained = &indices[..n - k];

    // Compute pointwise mean over retained curves
    let n_ret = retained.len() as f64;
    let mean: Vec<f64> = (0..m)
        .map(|j| retained.iter().map(|&i| data[(i, j)]).sum::<f64>() / n_ret)
        .collect();

    Ok(mean)
}

/// Normalization method for functional data.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum NormalizationMethod {
    /// Center columns (subtract per-time-point mean across curves).
    Center,
    /// Autoscale columns (center + divide by per-time-point std dev). UV scaling.
    Autoscale,
    /// Pareto scaling (center + divide by sqrt of per-time-point std dev).
    Pareto,
    /// Range scaling (center + divide by per-time-point range).
    Range,
    /// Per-curve centering (subtract each curve's own mean).
    CurveCenter,
    /// Per-curve standardization (subtract mean, divide by std dev per curve).
    CurveStandardize,
    /// Per-curve range normalization to [0, 1].
    CurveRange,
    /// Per-curve Lp normalization: divide each curve by its Lp norm.
    ///
    /// Common choices: `p = 1.0` (L1), `p = 2.0` (L2 / unit sphere),
    /// `p = f64::INFINITY` (L-inf / max-norm). Requires `argvals` for
    /// integration — use [`normalize_with_argvals`] instead of [`normalize`].
    CurveLp(f64),
}

/// Normalize functional data using the specified method.
///
/// **Column-wise methods** (across curves at each time point):
/// - `Center`: subtract column means (same as `center_1d`)
/// - `Autoscale`: center + divide by column std dev (unit variance per time point)
/// - `Pareto`: center + divide by sqrt(column std dev)
/// - `Range`: center + divide by column range (max - min)
///
/// **Row-wise methods** (per curve):
/// - `CurveCenter`: subtract each curve's own mean
/// - `CurveStandardize`: subtract mean, divide by std dev per curve
/// - `CurveRange`: scale each curve to [0, 1]
/// - `CurveLp(p)`: divide each curve by its Lp norm — requires `argvals`,
///   use [`normalize_with_argvals`] instead
///
/// # Panics
///
/// Panics if `CurveLp` is used without argvals. Use [`normalize_with_argvals`]
/// for Lp normalization.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::{normalize, NormalizationMethod};
///
/// let data = FdMatrix::from_column_major(
///     vec![1.0, 3.0, 2.0, 6.0, 3.0, 9.0], 2, 3,
/// ).unwrap();
///
/// // Autoscale: zero mean, unit variance per time point
/// let scaled = normalize(&data, NormalizationMethod::Autoscale);
/// assert_eq!(scaled.shape(), (2, 3));
/// ```
pub fn normalize(data: &FdMatrix, method: NormalizationMethod) -> FdMatrix {
    match method {
        NormalizationMethod::CurveLp(_) => {
            panic!("CurveLp requires argvals — use normalize_with_argvals()")
        }
        _ => {
            let argvals: Vec<f64> = (0..data.ncols())
                .map(|j| j as f64 / (data.ncols() - 1).max(1) as f64)
                .collect();
            normalize_with_argvals(data, &argvals, method)
        }
    }
}

/// Normalize functional data with an evaluation grid.
///
/// Same as [`normalize`] but accepts `argvals` for integration-based methods
/// (`CurveLp`). For non-Lp methods, `argvals` is ignored.
///
/// The per-curve methods give NaN for a curve with a NaN, the others for a grid point with one. With
/// `CurveLp` everything is NaN if `p` is not positive, or if `argvals` has the wrong length, is not
/// finite or decreases (for `p = f64::INFINITY` it is not used). [`try_normalize_with_argvals`]
/// returns an error instead.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::{normalize_with_argvals, NormalizationMethod};
///
/// let data = FdMatrix::from_column_major(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
/// let t = vec![0.0, 1.0];
///
/// // L2 normalization: each curve has unit L2 norm
/// let l2 = normalize_with_argvals(&data, &t, NormalizationMethod::CurveLp(2.0));
/// assert_eq!(l2.shape(), (2, 2));
/// ```
pub fn normalize_with_argvals(
    data: &FdMatrix,
    argvals: &[f64],
    method: NormalizationMethod,
) -> FdMatrix {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return FdMatrix::zeros(n, m);
    }

    match method {
        NormalizationMethod::Center => center_1d(data),
        NormalizationMethod::Autoscale => column_scale(data, n, m, ScaleKind::StdDev),
        NormalizationMethod::Pareto => column_scale(data, n, m, ScaleKind::SqrtStdDev),
        NormalizationMethod::Range => column_scale(data, n, m, ScaleKind::Range),
        NormalizationMethod::CurveCenter => row_normalize(data, n, m, RowNorm::Center),
        NormalizationMethod::CurveStandardize => row_normalize(data, n, m, RowNorm::Standardize),
        NormalizationMethod::CurveRange => row_normalize(data, n, m, RowNorm::Range),
        NormalizationMethod::CurveLp(p) => curve_lp_normalize(data, argvals, n, m, p),
    }
}

/// Fallible counterpart of [`normalize_with_argvals`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `data` is empty or `argvals`, for `CurveLp`, has the wrong
/// length, and [`FdarError::InvalidParameter`] if `data` is not finite or, for `CurveLp`, `p` is not
/// positive or `argvals` is not finite and increasing or repeats a point so that it has no valid integration weights.
pub fn try_normalize_with_argvals(
    data: &FdMatrix,
    argvals: &[f64],
    method: NormalizationMethod,
) -> Result<FdMatrix, FdarError> {
    check_curves(data, 1, "data")?;
    if let NormalizationMethod::CurveLp(p) = method {
        validate_lp_order(p)?;
        if p.is_finite() {
            validate_norm_grid(argvals, data.ncols(), "argvals")?;
        }
    }
    Ok(normalize_with_argvals(data, argvals, method))
}

#[derive(Clone, Copy)]
enum ScaleKind {
    StdDev,
    SqrtStdDev,
    Range,
}

fn column_scale(data: &FdMatrix, n: usize, m: usize, kind: ScaleKind) -> FdMatrix {
    let mut result = FdMatrix::zeros(n, m);
    for j in 0..m {
        let col = data.column(j);
        let mean = col.iter().sum::<f64>() / n as f64;
        let scale = match kind {
            ScaleKind::StdDev => {
                let var =
                    col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1).max(1) as f64;
                var.sqrt()
            }
            ScaleKind::SqrtStdDev => {
                let var =
                    col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1).max(1) as f64;
                var.sqrt().sqrt()
            }
            ScaleKind::Range => {
                let min = col.iter().copied().fold(f64::INFINITY, f64::min);
                let max = col.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                max - min
            }
        };
        let out = result.column_mut(j);
        let denom = if scale > 1e-15 { scale } else { 1.0 };
        for i in 0..n {
            out[i] = (col[i] - mean) / denom;
        }
    }
    result
}

#[derive(Clone, Copy)]
enum RowNorm {
    Center,
    Standardize,
    Range,
}

fn row_normalize(data: &FdMatrix, n: usize, m: usize, kind: RowNorm) -> FdMatrix {
    let mut result = FdMatrix::zeros(n, m);
    for i in 0..n {
        let row: Vec<f64> = (0..m).map(|j| data[(i, j)]).collect();
        let mean = row.iter().sum::<f64>() / m as f64;
        match kind {
            RowNorm::Center => {
                for j in 0..m {
                    result[(i, j)] = row[j] - mean;
                }
            }
            RowNorm::Standardize => {
                let std = (row.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
                    / (m - 1).max(1) as f64)
                    .sqrt();
                let denom = if std > 1e-15 { std } else { 1.0 };
                for j in 0..m {
                    result[(i, j)] = (row[j] - mean) / denom;
                }
            }
            RowNorm::Range => {
                let min = row.iter().copied().fold(f64::INFINITY, f64::min);
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                // f64::min and f64::max skip NaN; the mean does not.
                let range = if mean.is_nan() { f64::NAN } else { max - min };
                let denom = if range <= 1e-15 { 1.0 } else { range };
                for j in 0..m {
                    result[(i, j)] = (row[j] - min) / denom;
                }
            }
        }
    }
    result
}

/// Per-curve Lp normalization: divide each curve by its Lp norm.
fn curve_lp_normalize(data: &FdMatrix, argvals: &[f64], n: usize, m: usize, p: f64) -> FdMatrix {
    let sup_norm = p == f64::INFINITY;
    if !sup_norm && validate_norm_grid(argvals, m, "argvals").is_err() {
        return nan_matrix(n, m);
    }
    let mut result = FdMatrix::zeros(n, m);
    if sup_norm {
        // L-infinity: divide by max|f(t)|
        for i in 0..n {
            let max_abs = max_abs_nan((0..m).map(|j| data[(i, j)]));
            let denom = if max_abs <= 1e-15 { 1.0 } else { max_abs };
            for j in 0..m {
                result[(i, j)] = data[(i, j)] / denom;
            }
        }
    } else {
        let norms = norm_lp_1d(data, argvals, p);
        for i in 0..n {
            let denom = if norms[i] <= 1e-15 { 1.0 } else { norms[i] };
            for j in 0..m {
                result[(i, j)] = data[(i, j)] / denom;
            }
        }
    }
    result
}

/// Compute Lp norm for each sample.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `argvals` - Evaluation points for integration
/// * `p` - Order of the norm (e.g., 2.0 for L2)
///
/// # Returns
/// Vector of Lp norms for each sample
pub(crate) fn norm_lp_1d(data: &FdMatrix, argvals: &[f64], p: f64) -> Vec<f64> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 || argvals.len() != m {
        return Vec::new();
    }

    let weights = fpca_weights(argvals);

    if (p - 2.0).abs() < 1e-14 {
        iter_maybe_parallel!(0..n)
            .map(|i| {
                let mut integral = 0.0;
                for j in 0..m {
                    let v = data[(i, j)];
                    integral += v * v * weights[j];
                }
                integral.sqrt()
            })
            .collect()
    } else if (p - 1.0).abs() < 1e-14 {
        iter_maybe_parallel!(0..n)
            .map(|i| {
                let mut integral = 0.0;
                for j in 0..m {
                    integral += data[(i, j)].abs() * weights[j];
                }
                integral
            })
            .collect()
    } else if p == f64::INFINITY {
        // Sup norm over the grid; integration weights do not enter (GH #113).
        iter_maybe_parallel!(0..n)
            .map(|i| max_abs_nan((0..m).map(|j| data[(i, j)])))
            .collect()
    } else if !lp_order_is_valid(p) {
        vec![f64::NAN; n]
    } else {
        iter_maybe_parallel!(0..n)
            .map(|i| {
                let mut integral = 0.0;
                for j in 0..m {
                    integral += data[(i, j)].abs().powf(p) * weights[j];
                }
                integral.powf(1.0 / p)
            })
            .collect()
    }
}

/// Compute Lp norm for each sample via a unified [`Dim`] dispatch.
///
/// The 2D path never diverged from the 1D one, so both [`Dim`] arms forward to
/// `norm_lp_1d`. The `dim` argument makes caller intent explicit and provides a
/// single future seam should a real 2D specialization ever be needed.
///
/// `‖f‖_p = (∫ |f|^p)^(1/p)` with Simpson integration weights on `argvals`.
/// If one of them is not positive, trapezoidal weights are used, see
/// [`simpsons_weights`](crate::helpers::simpsons_weights).
///
/// # The order `p`
/// * `p ≥ 1` — the Lp norm.
/// * `0 < p < 1` — allowed, but a quasi-norm (the triangle inequality fails); this
///   follows R `fda.usc` (`norm.fdata` computes it without a check).
/// * `p = f64::INFINITY` — the sup norm `max_j |f(t_j)|` over the grid; the
///   integration weights do **not** enter. This equals
///   `fda.usc::norm.fdata(lp = 0)`; fdars does not use `p = 0` as a sentinel for it.
/// * `p ≤ 0`, `-∞` or NaN — invalid: every returned norm is NaN. Use
///   [`try_norm_lp`] to get an [`FdarError::InvalidParameter`] instead.
///
/// Inconsistent dimensions give an empty vector, and an `argvals` that is not finite and increasing, or
/// repeats a point so that it has no valid integration weights, gives NaN ([`try_norm_lp`] errors in
/// both cases). The sup norm does not use the values of `argvals`.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `argvals` - Evaluation points for integration
/// * `p` - Order of the norm (e.g., 2.0 for L2; see above)
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// # Examples
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::fdata::norm_lp;
/// use fdars_core::matrix::FdMatrix;
///
/// let t = [0.0, 0.5, 1.0];
/// let data = FdMatrix::from_column_major(vec![0.0, 1.0, 0.0, -2.0, 0.0, 1.0], 2, 3).unwrap();
/// assert_eq!(norm_lp(&data, &t, f64::INFINITY, Dim::One), vec![0.0, 2.0]);
/// assert!(norm_lp(&data, &t, 0.0, Dim::One).iter().all(|v| v.is_nan()));
/// ```
pub fn norm_lp(data: &FdMatrix, argvals: &[f64], p: f64, dim: Dim) -> Vec<f64> {
    if argvals.len() == data.ncols() && check_norm_grid(argvals, data.ncols(), p).is_err() {
        return vec![f64::NAN; data.nrows()];
    }
    match dim {
        Dim::One | Dim::Two => norm_lp_1d(data, argvals, p),
    }
}

/// The grid enters every norm but the sup norm.
fn check_norm_grid(argvals: &[f64], m: usize, p: f64) -> Result<(), FdarError> {
    if m == 0 || p == f64::INFINITY {
        return Ok(());
    }
    validate_norm_grid(argvals, m, "argvals")
}

/// Fallible counterpart of [`norm_lp`].
///
/// On valid input it returns exactly the same norms as [`norm_lp`] (bit for bit).
/// See [`norm_lp`] for the meaning of `p` (`f64::INFINITY` = sup norm,
/// `0 < p < 1` = quasi-norm).
///
/// # Errors
/// * [`FdarError::InvalidParameter`] — `p ≤ 0`, `p = -∞` or `p` is NaN; or, except for the sup norm,
///   `argvals` is not finite and increasing, or repeats a point so that it has no valid integration
///   weights.
/// * [`FdarError::InvalidDimension`] — `argvals.len() != data.ncols()`.
///
/// # Examples
/// ```
/// use fdars_core::dim::Dim;
/// use fdars_core::fdata::try_norm_lp;
/// use fdars_core::matrix::FdMatrix;
///
/// let t = [0.0, 0.5, 1.0];
/// let data = FdMatrix::from_column_major(vec![3.0, 3.0, 3.0], 1, 3).unwrap();
/// assert_eq!(try_norm_lp(&data, &t, f64::INFINITY, Dim::One).unwrap(), vec![3.0]);
/// assert!(try_norm_lp(&data, &t, f64::NAN, Dim::One).is_err());
/// assert!(try_norm_lp(&data, &t[..2], 2.0, Dim::One).is_err());
/// ```
#[must_use = "norms should not be discarded"]
pub fn try_norm_lp(
    data: &FdMatrix,
    argvals: &[f64],
    p: f64,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    validate_lp_order(p)?;
    if argvals.len() != data.ncols() {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{} (number of columns of data)", data.ncols()),
            actual: argvals.len().to_string(),
        });
    }
    check_norm_grid(argvals, data.ncols(), p)?;
    Ok(norm_lp(data, argvals, p, dim))
}

/// Compute one derivative step: forward/central/backward differences written column-wise.
/// `uneven` has the single steps of a grid that is not even.
fn deriv_1d_step(
    current: &FdMatrix,
    n: usize,
    m: usize,
    h0: f64,
    hn: f64,
    h_central: &[f64],
    uneven: Option<&[f64]>,
) -> FdMatrix {
    let mut next = FdMatrix::zeros(n, m);
    // Column 0: forward difference
    let src_col0 = current.column(0);
    let src_col1 = current.column(1);
    let dst = next.column_mut(0);
    for i in 0..n {
        dst[i] = (src_col1[i] - src_col0[i]) / h0;
    }
    // Interior columns: central difference
    for j in 1..(m - 1) {
        let src_prev = current.column(j - 1);
        let src_next = current.column(j + 1);
        let dst = next.column_mut(j);
        if let Some(h) = uneven {
            let src = current.column(j);
            for i in 0..n {
                dst[i] = three_point_slope(src_prev[i], src[i], src_next[i], h[j - 1], h[j]);
            }
            continue;
        }
        let h = h_central[j - 1];
        for i in 0..n {
            dst[i] = (src_next[i] - src_prev[i]) / h;
        }
    }
    // Column m-1: backward difference
    let src_colm2 = current.column(m - 2);
    let src_colm1 = current.column(m - 1);
    let dst = next.column_mut(m - 1);
    for i in 0..n {
        dst[i] = (src_colm1[i] - src_colm2[i]) / hn;
    }
    next
}

/// Domain specification for [`deriv`], carrying the dimension-specific grid and parameters.
///
/// - `OneD` selects 1D numerical differentiation on a single `argvals` grid at order `nderiv`.
/// - `TwoD` selects 2D partial differentiation on separate `argvals_s`/`argvals_t` grids of
///   sizes `m1`/`m2`.
#[derive(Debug, Clone, PartialEq)]
pub enum DerivDomain<'a> {
    /// 1D differentiation on a single evaluation grid.
    OneD {
        /// Evaluation points (length m).
        argvals: &'a [f64],
        /// Order of the derivative.
        nderiv: usize,
    },
    /// 2D partial differentiation on a tensor-product grid.
    TwoD {
        /// Grid points in the s direction (length m1).
        argvals_s: &'a [f64],
        /// Grid points in the t direction (length m2).
        argvals_t: &'a [f64],
        /// Grid size in the s direction.
        m1: usize,
        /// Grid size in the t direction.
        m2: usize,
    },
}

/// Result of [`deriv`], unifying the 1D and 2D output shapes.
///
/// - `OneD` holds the 1D derivative matrix.
/// - `TwoD` holds the 2D partial-derivative bundle.
/// - `None` represents the 2D bad-dimension guard case (no numeric data is invented).
#[derive(Debug, Clone, PartialEq)]
pub enum DerivResult {
    /// 1D derivative matrix.
    OneD(FdMatrix),
    /// 2D partial derivatives (∂/∂s, ∂/∂t, ∂²/∂s∂t).
    TwoD(Deriv2DResult),
    /// Bad-dimension 2D input (the former 2D `None` case).
    None,
}

/// Compute numerical derivatives of functional data (parallelized over rows).
///
/// A single dispatcher over the `DerivDomain` grid enum: `OneD` routes to 1D differentiation,
/// `TwoD` routes to 2D partial differentiation. Numeric output is identical to the former
/// suffixed 1D/2D differentiation functions.
///
/// Inside the domain the differences are central; on an uneven grid the three-point formula takes the
/// two different steps into account. The error of a first derivative decreases with the square of
/// the step there. At the two ends the difference is one-sided on every grid, and its error decreases
/// only with the step. Higher orders in 1D apply the first derivative repeatedly, so each order carries the
/// error of the ends one point further inside, and on a grid whose steps change irregularly the second
/// derivative is only first-order accurate.
///
/// In 1D the result is NaN if `argvals` has the wrong length or is not finite, and 0 for a single
/// point; in 2D it is [`DerivResult::None`] if the grids do not match or are not finite. A NaN in
/// `data` gives NaN next to it, and on an uneven grid also at the point itself. [`try_deriv`] returns an error in all these cases.
///
/// # Arguments
/// * `data` - Functional data matrix
/// * `domain` - Grid specification (1D or 2D) with dimension-specific parameters
///
/// # Returns
/// A [`DerivResult`]: `OneD(FdMatrix)` for 1D, `TwoD(Deriv2DResult)` for valid 2D input, or
/// `None` for the 2D bad-dimension guard case.
///
/// # Examples
///
/// ```
/// use fdars_core::matrix::FdMatrix;
/// use fdars_core::fdata::{deriv, DerivDomain, DerivResult};
///
/// // Linear function f(t) = t on [0, 1], derivative should be ~1
/// let argvals: Vec<f64> = (0..20).map(|i| i as f64 / 19.0).collect();
/// let data = FdMatrix::from_column_major(argvals.clone(), 1, 20).unwrap();
/// let DerivResult::OneD(d) = deriv(&data, DerivDomain::OneD { argvals: &argvals, nderiv: 1 })
/// else {
///     panic!("expected 1D result");
/// };
/// assert_eq!(d.shape(), (1, 20));
/// // Interior points should have derivative close to 1.0
/// assert!((d[(0, 10)] - 1.0).abs() < 0.1);
/// ```
#[must_use]
pub fn deriv(data: &FdMatrix, domain: DerivDomain<'_>) -> DerivResult {
    match domain {
        DerivDomain::OneD { argvals, nderiv } => {
            DerivResult::OneD(deriv_1d_impl(data, argvals, nderiv))
        }
        DerivDomain::TwoD {
            argvals_s,
            argvals_t,
            m1,
            m2,
        } if [argvals_s, argvals_t]
            .iter()
            .all(|t| t.iter().all(|v| v.is_finite())) =>
        {
            deriv_2d_impl(data, argvals_s, argvals_t, m1, m2)
                .map(DerivResult::TwoD)
                .unwrap_or(DerivResult::None)
        }
        DerivDomain::TwoD { .. } => DerivResult::None,
    }
}

/// Fallible counterpart of [`deriv`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if there are no curves, too few points or grid sizes that do not
/// match, and [`FdarError::InvalidParameter`] if `data` or a grid is not finite or a grid is not
/// strictly increasing.
///
/// # Examples
///
/// ```
/// use fdars_core::fdata::{try_deriv, DerivDomain};
/// use fdars_core::matrix::FdMatrix;
///
/// let data = FdMatrix::from_column_major(vec![0.0, 1.0, 2.0], 1, 3).unwrap();
/// let on = |argvals| DerivDomain::OneD { argvals, nderiv: 1 };
/// assert!(try_deriv(&data, on(&[0.0, 0.5, 1.0])).is_ok());
/// assert!(try_deriv(&data, on(&[0.0, 1.0])).is_err());
/// ```
pub fn try_deriv(data: &FdMatrix, domain: DerivDomain<'_>) -> Result<DerivResult, FdarError> {
    match &domain {
        DerivDomain::OneD { argvals, .. } => {
            check_curves(data, 2, "data")?;
            validate_argvals(argvals, data.ncols())?;
        }
        DerivDomain::TwoD {
            argvals_s,
            argvals_t,
            m1,
            m2,
        } => {
            check_curves(data, 4, "data")?;
            validate_argvals(argvals_s, *m1)?;
            validate_argvals(argvals_t, *m2)?;
            if *m1 < 2 || *m2 < 2 || m1 * m2 != data.ncols() {
                return Err(FdarError::InvalidDimension {
                    parameter: "m1/m2",
                    expected: format!("at least 2 each, with product {}", data.ncols()),
                    actual: format!("{m1} and {m2}"),
                });
            }
        }
    }
    Ok(deriv(data, domain))
}

/// First derivative for the SRSF: inside, the slope between the two neighbours of a point also on an
/// uneven grid.
///
/// At a single point this is less accurate than [`deriv`]. But it is the mean slope over both
/// steps, so the trapezoidal rule gives the curve back up to the ends, across a gap, too. The means of the
/// elastic methods are rebuilt in that way, see [`srsf_inverse`](crate::alignment::srsf_inverse).
/// With the three-point formula they are further from the truth on grids with a gap (GH #143).
pub(crate) fn slopes_between_neighbours(data: &FdMatrix, argvals: &[f64]) -> FdMatrix {
    deriv_1d_with(data, argvals, 1, None)
}

fn deriv_1d_impl(data: &FdMatrix, argvals: &[f64], nderiv: usize) -> FdMatrix {
    deriv_1d_with(data, argvals, nderiv, uneven_steps(argvals).as_deref())
}

/// `uneven` has the single steps for the three-point formula, `None` for the simple quotient.
fn deriv_1d_with(
    data: &FdMatrix,
    argvals: &[f64],
    nderiv: usize,
    uneven: Option<&[f64]>,
) -> FdMatrix {
    let (n, m) = data.shape();
    if n == 0 || m == 0 {
        return FdMatrix::zeros(n, m);
    }
    if check_points(argvals, m, "argvals").is_err() {
        return nan_matrix(n, m);
    }
    if m < 2 {
        return FdMatrix::zeros(n, m);
    }
    if nderiv == 0 {
        return data.clone();
    }

    let mut current = data.clone();

    // Pre-compute step sizes for central differences
    let h0 = argvals[1] - argvals[0];
    let hn = argvals[m - 1] - argvals[m - 2];
    let h_central: Vec<f64> = (1..(m - 1))
        .map(|j| argvals[j + 1] - argvals[j - 1])
        .collect();

    for _ in 0..nderiv {
        current = deriv_1d_step(&current, n, m, h0, hn, &h_central, uneven);
    }

    current
}

/// Result of 2D partial derivatives.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Deriv2DResult {
    /// Partial derivative with respect to s (∂f/∂s)
    pub ds: FdMatrix,
    /// Partial derivative with respect to t (∂f/∂t)
    pub dt: FdMatrix,
    /// Mixed partial derivative (∂²f/∂s∂t)
    pub dsdt: FdMatrix,
}

/// Compute finite-difference step sizes for a grid.
///
/// Uses forward/backward difference at boundaries and central difference for interior.
fn compute_step_sizes(argvals: &[f64]) -> Vec<f64> {
    let m = argvals.len();
    if m < 2 {
        return vec![1.0; m];
    }
    (0..m)
        .map(|j| {
            if j == 0 {
                argvals[1] - argvals[0]
            } else if j == m - 1 {
                argvals[m - 1] - argvals[m - 2]
            } else {
                argvals[j + 1] - argvals[j - 1]
            }
        })
        .collect()
}

/// Collect per-curve row vectors into a column-major FdMatrix.
fn reassemble_colmajor(rows: &[Vec<f64>], n: usize, ncol: usize) -> FdMatrix {
    let mut mat = FdMatrix::zeros(n, ncol);
    for i in 0..n {
        for j in 0..ncol {
            mat[(i, j)] = rows[i][j];
        }
    }
    mat
}

/// Compute 2D partial derivatives for surface data.
///
/// For a surface f(s,t), computes:
/// - ds: partial derivative with respect to s (∂f/∂s)
/// - dt: partial derivative with respect to t (∂f/∂t)
/// - dsdt: mixed partial derivative (∂²f/∂s∂t)
///
/// # Arguments
/// * `data` - Functional data matrix, n surfaces, each stored as m1*m2 values
/// * `argvals_s` - Grid points in s direction (length m1)
/// * `argvals_t` - Grid points in t direction (length m2)
/// * `m1` - Grid size in s direction
/// * `m2` - Grid size in t direction
fn deriv_2d_impl(
    data: &FdMatrix,
    argvals_s: &[f64],
    argvals_t: &[f64],
    m1: usize,
    m2: usize,
) -> Option<Deriv2DResult> {
    let n = data.nrows();
    let ncol = m1 * m2;
    if n == 0
        || ncol == 0
        || m1 < 2
        || m2 < 2
        || data.ncols() != ncol
        || argvals_s.len() != m1
        || argvals_t.len() != m2
    {
        return None;
    }

    let axis_s = DiffAxis::new(argvals_s);
    let axis_t = DiffAxis::new(argvals_t);

    // Compute all derivatives in parallel over surfaces
    let results: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = iter_maybe_parallel!(0..n)
        .map(|i| {
            let mut ds = vec![0.0; ncol];
            let mut dt = vec![0.0; ncol];
            let mut dsdt = vec![0.0; ncol];

            let get_val = |si: usize, ti: usize| -> f64 { data[(i, si + ti * m1)] };

            for ti in 0..m2 {
                for si in 0..m1 {
                    let idx = si + ti * m1;
                    let (ds_val, dt_val, dsdt_val) =
                        compute_2d_derivatives(get_val, si, ti, m1, m2, &axis_s, &axis_t);
                    ds[idx] = ds_val;
                    dt[idx] = dt_val;
                    dsdt[idx] = dsdt_val;
                }
            }

            (ds, dt, dsdt)
        })
        .collect();

    let (ds_vecs, (dt_vecs, dsdt_vecs)): (Vec<Vec<f64>>, (Vec<Vec<f64>>, Vec<Vec<f64>>)) =
        results.into_iter().map(|(a, b, c)| (a, (b, c))).unzip();

    Some(Deriv2DResult {
        ds: reassemble_colmajor(&ds_vecs, n, ncol),
        dt: reassemble_colmajor(&dt_vecs, n, ncol),
        dsdt: reassemble_colmajor(&dsdt_vecs, n, ncol),
    })
}

/// Require finite curves, increasing grids whose sizes multiply to the number of points, at least one
/// iteration and a valid tolerance.
fn check_median_input(
    data: &FdMatrix,
    grids: &[&[f64]],
    max_iter: usize,
    tol: f64,
) -> Result<(), FdarError> {
    check_curves(data, 1, "data")?;
    let points: usize = grids.iter().map(|g| g.len()).product();
    if points != data.ncols() {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{} points (matching data columns)", data.ncols()),
            actual: points.to_string(),
        });
    }
    for grid in grids {
        validate_norm_grid(grid, grid.len(), "argvals")?;
    }
    check_not_zero(max_iter, "max_iter")?;
    check_not_negative(tol, "tol")
}

/// Compute the geometric median (L1 median) of functional data using Weiszfeld's algorithm.
///
/// The geometric median minimizes the sum of L2 distances to all curves. Dispatches on
/// [`Dim`]: `Dim::One` uses Simpson's 1D integration weights over `argvals`; `Dim::Two`
/// treats each row as a flattened `argvals` (s) x `argvals_t` (t) surface and uses the
/// 2D Simpson's weights.
/// If one of them is not positive, trapezoidal weights are used, see
/// [`simpsons_weights`](crate::helpers::simpsons_weights).
///
/// The result is empty if there are no curves or the grid size does not match, and NaN if `data` or a
/// grid is not finite, a grid decreases or repeats a point so that it has no valid integration weights, `max_iter` is zero or `tol` is negative or not finite.
/// [`try_geometric_median`] returns an error instead.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `argvals` - Evaluation points (the s-direction grid for `Dim::Two`)
/// * `argvals_t` - Second-dimension (t) grid for `Dim::Two`; ignored for `Dim::One` (pass `None`)
/// * `max_iter` - Maximum iterations
/// * `tol` - Convergence tolerance
/// * `dim` - Dimensionality selector ([`Dim::One`] or [`Dim::Two`])
///
/// # Examples
///
/// ```
/// use fdars_core::fdata::{geometric_median, mean};
/// use fdars_core::{Dim, FdMatrix};
///
/// // Constant curves 0, 1, 2, 3 and 100: the outlier moves the mean, but not the median.
/// let t: Vec<f64> = (0..11).map(|j| j as f64 / 10.0).collect();
/// let data = FdMatrix::from_column_major([0.0, 1.0, 2.0, 3.0, 100.0].repeat(11), 5, 11).unwrap();
/// let median = geometric_median(&data, &t, None, 1000, 1e-9, Dim::One);
/// assert!(median.iter().all(|m| (m - 2.0).abs() < 0.01));
/// assert!((mean(&data, Dim::One)[0] - 21.2).abs() < 1e-12);
/// ```
pub fn geometric_median(
    data: &FdMatrix,
    argvals: &[f64],
    argvals_t: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    dim: Dim,
) -> Vec<f64> {
    match dim {
        Dim::One => geometric_median_1d_impl(data, argvals, max_iter, tol),
        Dim::Two => {
            geometric_median_2d_impl(data, argvals, argvals_t.unwrap_or(&[]), max_iter, tol)
        }
    }
}

/// Fallible counterpart of [`geometric_median`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `data` is empty, the grid size does not match or `max_iter` is
/// zero, and [`FdarError::InvalidParameter`] if `data` or a grid is not finite, a grid decreases or
/// repeats a point so that it has no valid integration weights, `tol` is negative or not finite, or `argvals_t` is missing for `Dim::Two`.
pub fn try_geometric_median(
    data: &FdMatrix,
    argvals: &[f64],
    argvals_t: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    dim: Dim,
) -> Result<Vec<f64>, FdarError> {
    match (dim, argvals_t) {
        (Dim::One, _) => check_median_input(data, &[argvals], max_iter, tol)?,
        (Dim::Two, Some(t)) => check_median_input(data, &[argvals, t], max_iter, tol)?,
        (Dim::Two, None) => {
            return Err(FdarError::InvalidParameter {
                parameter: "argvals_t",
                message: "is required for Dim::Two".to_string(),
            })
        }
    }
    Ok(geometric_median(
        data, argvals, argvals_t, max_iter, tol, dim,
    ))
}

/// Compute the geometric median (L1 median) of functional data using Weiszfeld's algorithm.
///
/// The geometric median minimizes sum of L2 distances to all curves.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m)
/// * `argvals` - Evaluation points for integration
/// * `max_iter` - Maximum iterations
/// * `tol` - Convergence tolerance
fn geometric_median_1d_impl(
    data: &FdMatrix,
    argvals: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let (n, m) = data.shape();
    if n == 0 || m == 0 || argvals.len() != m {
        return Vec::new();
    }
    if check_median_input(data, &[argvals], max_iter, tol).is_err() {
        return vec![f64::NAN; m];
    }

    let weights = fpca_weights(argvals);
    weiszfeld_iteration(data, &weights, max_iter, tol)
}

/// Compute the geometric median for 2D functional data.
///
/// Data is stored as n x (m1*m2) matrix where each row is a flattened surface.
///
/// # Arguments
/// * `data` - Functional data matrix (n x m) where m = m1*m2
/// * `argvals_s` - Grid points in s direction (length m1)
/// * `argvals_t` - Grid points in t direction (length m2)
/// * `max_iter` - Maximum iterations
/// * `tol` - Convergence tolerance
fn geometric_median_2d_impl(
    data: &FdMatrix,
    argvals_s: &[f64],
    argvals_t: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let (n, m) = data.shape();
    let expected_cols = argvals_s.len() * argvals_t.len();
    if n == 0 || m == 0 || m != expected_cols {
        return Vec::new();
    }
    if check_median_input(data, &[argvals_s, argvals_t], max_iter, tol).is_err() {
        return vec![f64::NAN; m];
    }

    let weights = fpca_weights_2d(argvals_s, argvals_t);
    weiszfeld_iteration(data, &weights, max_iter, tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::uniform_grid;
    use std::f64::consts::PI;

    // ============== Mean tests ==============

    #[test]
    fn test_mean_1d() {
        // 2 samples, 3 points each
        // Sample 1: [1, 2, 3]
        // Sample 2: [3, 4, 5]
        // Mean should be [2, 3, 4]
        let data = vec![1.0, 3.0, 2.0, 4.0, 3.0, 5.0]; // column-major
        let mat = FdMatrix::from_column_major(data, 2, 3).unwrap();
        let mean = mean_1d(&mat);
        assert_eq!(mean, vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_mean_1d_single_sample() {
        let data = vec![1.0, 2.0, 3.0];
        let mat = FdMatrix::from_column_major(data, 1, 3).unwrap();
        let mean = mean_1d(&mat);
        assert_eq!(mean, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_mean_1d_invalid() {
        assert!(mean_1d(&FdMatrix::zeros(0, 0)).is_empty());
    }

    // ============== Center tests ==============

    #[test]
    fn test_center_1d() {
        let data = vec![1.0, 3.0, 2.0, 4.0, 3.0, 5.0]; // column-major
        let mat = FdMatrix::from_column_major(data, 2, 3).unwrap();
        let centered = center_1d(&mat);
        // Mean is [2, 3, 4], so centered should be [-1, 1, -1, 1, -1, 1]
        assert_eq!(centered.as_slice(), &[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
    }

    #[test]
    fn test_center_1d_mean_zero() {
        let data = vec![1.0, 3.0, 2.0, 4.0, 3.0, 5.0];
        let mat = FdMatrix::from_column_major(data, 2, 3).unwrap();
        let centered = center_1d(&mat);
        let centered_mean = mean_1d(&centered);
        for m in centered_mean {
            assert!(m.abs() < 1e-10, "Centered data should have zero mean");
        }
    }

    #[test]
    fn test_center_1d_invalid() {
        let centered = center_1d(&FdMatrix::zeros(0, 0));
        assert!(centered.is_empty());
    }

    // ============== Norm tests ==============

    #[test]
    fn test_norm_lp_1d_constant() {
        // Constant function 2 on [0, 1] has L2 norm = 2
        let argvals = uniform_grid(21);
        let data: Vec<f64> = vec![2.0; 21];
        let mat = FdMatrix::from_column_major(data, 1, 21).unwrap();
        let norms = norm_lp_1d(&mat, &argvals, 2.0);
        assert_eq!(norms.len(), 1);
        assert!(
            (norms[0] - 2.0).abs() < 0.1,
            "L2 norm of constant 2 should be 2"
        );
    }

    #[test]
    fn test_norm_lp_1d_sine() {
        // L2 norm of sin(pi*x) on [0, 1] = sqrt(0.5)
        let argvals = uniform_grid(101);
        let data: Vec<f64> = argvals.iter().map(|&x| (PI * x).sin()).collect();
        let mat = FdMatrix::from_column_major(data, 1, 101).unwrap();
        let norms = norm_lp_1d(&mat, &argvals, 2.0);
        let expected = 0.5_f64.sqrt();
        assert!(
            (norms[0] - expected).abs() < 0.05,
            "Expected {}, got {}",
            expected,
            norms[0]
        );
    }

    #[test]
    fn test_norm_lp_1d_invalid() {
        assert!(norm_lp_1d(&FdMatrix::zeros(0, 0), &[], 2.0).is_empty());
    }

    // ============== Derivative tests ==============

    #[test]
    fn test_deriv_1d_linear() {
        // Derivative of linear function x should be 1
        let argvals = uniform_grid(21);
        let data = argvals.clone();
        let mat = FdMatrix::from_column_major(data, 1, 21).unwrap();
        let DerivResult::OneD(deriv) = deriv(
            &mat,
            DerivDomain::OneD {
                argvals: &argvals,
                nderiv: 1,
            },
        ) else {
            panic!("expected 1D result");
        };
        // Interior points should have derivative close to 1
        for j in 2..19 {
            assert!(
                (deriv[(0, j)] - 1.0).abs() < 0.1,
                "Derivative of x should be 1"
            );
        }
    }

    #[test]
    fn test_deriv_1d_quadratic() {
        // Derivative of x^2 should be 2x
        let argvals = uniform_grid(51);
        let data: Vec<f64> = argvals.iter().map(|&x| x * x).collect();
        let mat = FdMatrix::from_column_major(data, 1, 51).unwrap();
        let DerivResult::OneD(deriv) = deriv(
            &mat,
            DerivDomain::OneD {
                argvals: &argvals,
                nderiv: 1,
            },
        ) else {
            panic!("expected 1D result");
        };
        // Check interior points
        for j in 5..45 {
            let expected = 2.0 * argvals[j];
            assert!(
                (deriv[(0, j)] - expected).abs() < 0.1,
                "Derivative of x^2 should be 2x"
            );
        }
    }

    #[test]
    fn test_deriv_1d_invalid() {
        let DerivResult::OneD(result) = deriv(
            &FdMatrix::zeros(0, 0),
            DerivDomain::OneD {
                argvals: &[],
                nderiv: 1,
            },
        ) else {
            panic!("expected 1D result");
        };
        assert!(result.is_empty() || result.as_slice().iter().all(|&x| x == 0.0));
    }

    // ============== Geometric median tests ==============

    #[test]
    fn test_geometric_median_identical_curves() {
        // All curves identical -> median = that curve
        let argvals = uniform_grid(21);
        let n = 5;
        let m = 21;
        let mut data = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                data[i + j * n] = (2.0 * PI * argvals[j]).sin();
            }
        }
        let mat = FdMatrix::from_column_major(data, n, m).unwrap();
        let median = geometric_median(&mat, &argvals, None, 100, 1e-6, crate::dim::Dim::One);
        for j in 0..m {
            let expected = (2.0 * PI * argvals[j]).sin();
            assert!(
                (median[j] - expected).abs() < 0.01,
                "Median should equal all curves"
            );
        }
    }

    #[test]
    fn test_geometric_median_converges() {
        let argvals = uniform_grid(21);
        let n = 10;
        let m = 21;
        let mut data = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                data[i + j * n] = (i as f64 / n as f64) * argvals[j];
            }
        }
        let mat = FdMatrix::from_column_major(data, n, m).unwrap();
        let median = geometric_median(&mat, &argvals, None, 100, 1e-6, crate::dim::Dim::One);
        assert_eq!(median.len(), m);
        assert!(median.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_geometric_median_invalid() {
        assert!(geometric_median(
            &FdMatrix::zeros(0, 0),
            &[],
            None,
            100,
            1e-6,
            crate::dim::Dim::One
        )
        .is_empty());
    }

    // ============== 2D derivative tests ==============

    #[test]
    fn test_deriv_2d_linear_surface() {
        // f(s, t) = 2*s + 3*t
        // ∂f/∂s = 2, ∂f/∂t = 3, ∂²f/∂s∂t = 0
        let m1 = 11;
        let m2 = 11;
        let argvals_s: Vec<f64> = (0..m1).map(|i| i as f64 / (m1 - 1) as f64).collect();
        let argvals_t: Vec<f64> = (0..m2).map(|i| i as f64 / (m2 - 1) as f64).collect();

        let n = 1; // single surface
        let ncol = m1 * m2;
        let mut data = vec![0.0; n * ncol];

        for si in 0..m1 {
            for ti in 0..m2 {
                let s = argvals_s[si];
                let t = argvals_t[ti];
                let idx = si + ti * m1;
                data[idx] = 2.0 * s + 3.0 * t;
            }
        }

        let mat = FdMatrix::from_column_major(data, n, ncol).unwrap();
        let DerivResult::TwoD(result) = deriv(
            &mat,
            DerivDomain::TwoD {
                argvals_s: &argvals_s,
                argvals_t: &argvals_t,
                m1,
                m2,
            },
        ) else {
            panic!("expected 2D result");
        };

        // Check interior points for ∂f/∂s ≈ 2
        for si in 2..(m1 - 2) {
            for ti in 2..(m2 - 2) {
                let idx = si + ti * m1;
                assert!(
                    (result.ds[(0, idx)] - 2.0).abs() < 0.2,
                    "∂f/∂s at ({}, {}) = {}, expected 2",
                    si,
                    ti,
                    result.ds[(0, idx)]
                );
            }
        }

        // Check interior points for ∂f/∂t ≈ 3
        for si in 2..(m1 - 2) {
            for ti in 2..(m2 - 2) {
                let idx = si + ti * m1;
                assert!(
                    (result.dt[(0, idx)] - 3.0).abs() < 0.2,
                    "∂f/∂t at ({}, {}) = {}, expected 3",
                    si,
                    ti,
                    result.dt[(0, idx)]
                );
            }
        }

        // Check interior points for mixed partial ≈ 0
        for si in 2..(m1 - 2) {
            for ti in 2..(m2 - 2) {
                let idx = si + ti * m1;
                assert!(
                    result.dsdt[(0, idx)].abs() < 0.5,
                    "∂²f/∂s∂t at ({}, {}) = {}, expected 0",
                    si,
                    ti,
                    result.dsdt[(0, idx)]
                );
            }
        }
    }

    #[test]
    fn test_deriv_2d_quadratic_surface() {
        // f(s, t) = s*t
        // ∂f/∂s = t, ∂f/∂t = s, ∂²f/∂s∂t = 1
        let m1 = 21;
        let m2 = 21;
        let argvals_s: Vec<f64> = (0..m1).map(|i| i as f64 / (m1 - 1) as f64).collect();
        let argvals_t: Vec<f64> = (0..m2).map(|i| i as f64 / (m2 - 1) as f64).collect();

        let n = 1;
        let ncol = m1 * m2;
        let mut data = vec![0.0; n * ncol];

        for si in 0..m1 {
            for ti in 0..m2 {
                let s = argvals_s[si];
                let t = argvals_t[ti];
                let idx = si + ti * m1;
                data[idx] = s * t;
            }
        }

        let mat = FdMatrix::from_column_major(data, n, ncol).unwrap();
        let DerivResult::TwoD(result) = deriv(
            &mat,
            DerivDomain::TwoD {
                argvals_s: &argvals_s,
                argvals_t: &argvals_t,
                m1,
                m2,
            },
        ) else {
            panic!("expected 2D result");
        };

        // Check interior points for ∂f/∂s ≈ t
        for si in 3..(m1 - 3) {
            for ti in 3..(m2 - 3) {
                let idx = si + ti * m1;
                let expected = argvals_t[ti];
                assert!(
                    (result.ds[(0, idx)] - expected).abs() < 0.1,
                    "∂f/∂s at ({}, {}) = {}, expected {}",
                    si,
                    ti,
                    result.ds[(0, idx)],
                    expected
                );
            }
        }

        // Check interior points for ∂f/∂t ≈ s
        for si in 3..(m1 - 3) {
            for ti in 3..(m2 - 3) {
                let idx = si + ti * m1;
                let expected = argvals_s[si];
                assert!(
                    (result.dt[(0, idx)] - expected).abs() < 0.1,
                    "∂f/∂t at ({}, {}) = {}, expected {}",
                    si,
                    ti,
                    result.dt[(0, idx)],
                    expected
                );
            }
        }

        // Check interior points for mixed partial ≈ 1
        for si in 3..(m1 - 3) {
            for ti in 3..(m2 - 3) {
                let idx = si + ti * m1;
                assert!(
                    (result.dsdt[(0, idx)] - 1.0).abs() < 0.3,
                    "∂²f/∂s∂t at ({}, {}) = {}, expected 1",
                    si,
                    ti,
                    result.dsdt[(0, idx)]
                );
            }
        }
    }

    #[test]
    fn test_deriv_2d_invalid_input() {
        // Empty data
        let result = deriv(
            &FdMatrix::zeros(0, 0),
            DerivDomain::TwoD {
                argvals_s: &[],
                argvals_t: &[],
                m1: 0,
                m2: 0,
            },
        );
        assert_eq!(result, DerivResult::None);

        // Mismatched dimensions
        let mat = FdMatrix::from_column_major(vec![1.0; 4], 1, 4).unwrap();
        let argvals = vec![0.0, 1.0];
        let result = deriv(
            &mat,
            DerivDomain::TwoD {
                argvals_s: &argvals,
                argvals_t: &[0.0, 0.5, 1.0],
                m1: 2,
                m2: 2,
            },
        );
        assert_eq!(result, DerivResult::None);
    }

    // ============== 2D geometric median tests ==============

    #[test]
    fn test_geometric_median_2d_basic() {
        // Three identical surfaces -> median = that surface
        let m1 = 5;
        let m2 = 5;
        let m = m1 * m2;
        let n = 3;
        let argvals_s: Vec<f64> = (0..m1).map(|i| i as f64 / (m1 - 1) as f64).collect();
        let argvals_t: Vec<f64> = (0..m2).map(|i| i as f64 / (m2 - 1) as f64).collect();

        let mut data = vec![0.0; n * m];

        // Create identical surfaces: f(s, t) = s + t
        for i in 0..n {
            for si in 0..m1 {
                for ti in 0..m2 {
                    let idx = si + ti * m1;
                    let s = argvals_s[si];
                    let t = argvals_t[ti];
                    data[i + idx * n] = s + t;
                }
            }
        }

        let mat = FdMatrix::from_column_major(data, n, m).unwrap();
        let median = geometric_median(
            &mat,
            &argvals_s,
            Some(&argvals_t),
            100,
            1e-6,
            crate::dim::Dim::Two,
        );
        assert_eq!(median.len(), m);

        // Check that median equals the surface
        for si in 0..m1 {
            for ti in 0..m2 {
                let idx = si + ti * m1;
                let expected = argvals_s[si] + argvals_t[ti];
                assert!(
                    (median[idx] - expected).abs() < 0.01,
                    "Median at ({}, {}) = {}, expected {}",
                    si,
                    ti,
                    median[idx],
                    expected
                );
            }
        }
    }

    // ============== Functional statistics tests (Task 1 — pointwise trio) ==============

    #[test]
    fn functional_variance_equals_std_squared() {
        // 3 curves at 4 evaluation points
        let data = FdMatrix::from_column_major(
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            3,
            4,
        )
        .unwrap();
        let var = functional_variance(&data).unwrap();
        let std = functional_std(&data).unwrap();
        for j in 0..4 {
            assert!(
                (std[j].powi(2) - var[j]).abs() < 1e-10,
                "at j={j}: std^2={} != var={}",
                std[j].powi(2),
                var[j]
            );
        }
    }

    #[test]
    fn functional_covariance_diagonal_matches_variance() {
        let data = FdMatrix::from_column_major(
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            3,
            4,
        )
        .unwrap();
        let var = functional_variance(&data).unwrap();
        let cov = functional_covariance(&data).unwrap();
        for j in 0..4 {
            assert!(
                (cov[(j, j)] - var[j]).abs() < 1e-10,
                "at j={j}: cov[j,j]={} != var={}",
                cov[(j, j)],
                var[j]
            );
        }
    }

    #[test]
    fn functional_variance_hand_computed() {
        // 2 curves, 2 eval points:
        // curve 0: [1.0, 4.0], curve 1: [3.0, 2.0]
        // col-major: [1.0, 3.0, 4.0, 2.0]
        // means: [2.0, 3.0]
        // var[0] = ((1-2)^2 + (3-2)^2) / (2-1) = (1+1)/1 = 2.0
        // var[1] = ((4-3)^2 + (2-3)^2) / (2-1) = (1+1)/1 = 2.0
        let data = FdMatrix::from_column_major(vec![1.0, 3.0, 4.0, 2.0], 2, 2).unwrap();
        let var = functional_variance(&data).unwrap();
        assert!((var[0] - 2.0).abs() < 1e-10, "var[0]={}", var[0]);
        assert!((var[1] - 2.0).abs() < 1e-10, "var[1]={}", var[1]);
    }

    // ============== Depth-based statistics tests (Task 2) ==============

    #[test]
    fn depth_based_median_argmax() {
        // 5 curves at 10 points; curve 2 (index 2) is constant at 0.5, which is the
        // most central value — it should have the highest FM depth.
        // Curves 0,1,3,4 are at the extremes.
        let n = 5;
        let m = 10;
        let mut data_vec = vec![0.0f64; n * m];
        // curve 0: constant at 0.0
        // curve 1: constant at 0.25
        // curve 2: constant at 0.5 (most central)
        // curve 3: constant at 0.75
        // curve 4: constant at 1.0
        for j in 0..m {
            data_vec[j * n] = 0.0;
            data_vec[1 + j * n] = 0.25;
            data_vec[2 + j * n] = 0.5;
            data_vec[3 + j * n] = 0.75;
            data_vec[4 + j * n] = 1.0;
        }
        let data = FdMatrix::from_column_major(data_vec, n, m).unwrap();
        let idx = depth_based_median(&data).unwrap();
        assert_eq!(idx, 2, "most central curve should be at index 2, got {idx}");
    }

    #[test]
    fn trim_mean_alpha_zero_equals_mean() {
        let n = 5;
        let m = 4;
        let mut data_vec = vec![0.0f64; n * m];
        for i in 0..n {
            for j in 0..m {
                data_vec[i + j * n] = (i + 1) as f64 * (j + 1) as f64;
            }
        }
        let data = FdMatrix::from_column_major(data_vec, n, m).unwrap();
        let tm = trim_mean(&data, 0.0).unwrap();
        let mu = mean_1d(&data);
        for j in 0..m {
            assert!(
                (tm[j] - mu[j]).abs() < 1e-10,
                "at j={j}: trim_mean(alpha=0)={} != mean={}",
                tm[j],
                mu[j]
            );
        }
    }

    #[test]
    fn trim_mean_rejects_bad_alpha() {
        let data = FdMatrix::from_column_major(vec![1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        // alpha = 1.0 is invalid (must be < 1.0)
        let result = trim_mean(&data, 1.0);
        assert!(
            matches!(
                result,
                Err(FdarError::InvalidParameter {
                    parameter: "alpha",
                    ..
                })
            ),
            "expected InvalidParameter for alpha=1.0, got {result:?}"
        );
        // alpha = -0.1 is invalid (must be >= 0.0)
        let result2 = trim_mean(&data, -0.1);
        assert!(
            matches!(
                result2,
                Err(FdarError::InvalidParameter {
                    parameter: "alpha",
                    ..
                })
            ),
            "expected InvalidParameter for alpha=-0.1, got {result2:?}"
        );
    }

    // ============== Consolidated input-validation test (Task 3) ==============

    #[test]
    fn functional_stats_input_validation() {
        use crate::error::FdarError;

        // n=1 matrix (2 points) — fails n>=2 requirement for variance/std/covariance
        let one_row = FdMatrix::from_column_major(vec![1.0, 2.0], 1, 2).unwrap();
        assert!(
            matches!(
                functional_variance(&one_row),
                Err(FdarError::InvalidDimension {
                    parameter: "data",
                    ..
                })
            ),
            "functional_variance should reject n=1"
        );
        assert!(
            matches!(
                functional_std(&one_row),
                Err(FdarError::InvalidDimension {
                    parameter: "data",
                    ..
                })
            ),
            "functional_std should reject n=1"
        );
        assert!(
            matches!(
                functional_covariance(&one_row),
                Err(FdarError::InvalidDimension {
                    parameter: "data",
                    ..
                })
            ),
            "functional_covariance should reject n=1"
        );

        // n=0 matrix — fails n>=1 requirement for depth_based_median / trim_mean
        let zero_rows = FdMatrix::zeros(0, 3);
        assert!(
            matches!(
                depth_based_median(&zero_rows),
                Err(FdarError::InvalidDimension {
                    parameter: "data",
                    ..
                })
            ),
            "depth_based_median should reject n=0"
        );
        assert!(
            matches!(
                trim_mean(&zero_rows, 0.0),
                Err(FdarError::InvalidDimension {
                    parameter: "data",
                    ..
                })
            ),
            "trim_mean should reject n=0"
        );
    }

    #[test]
    fn test_nan_mean_no_panic() {
        let mut data_vec = vec![1.0; 6];
        data_vec[2] = f64::NAN;
        let data = FdMatrix::from_column_major(data_vec, 2, 3).unwrap();
        let m = mean_1d(&data);
        assert_eq!(m.len(), 3);
    }

    #[test]
    fn test_nan_center_no_panic() {
        let mut data_vec = vec![1.0; 6];
        data_vec[2] = f64::NAN;
        let data = FdMatrix::from_column_major(data_vec, 2, 3).unwrap();
        let c = center_1d(&data);
        assert_eq!(c.nrows(), 2);
    }

    #[test]
    fn test_nan_norm_no_panic() {
        let mut data_vec = vec![1.0; 6];
        data_vec[2] = f64::NAN;
        let data = FdMatrix::from_column_major(data_vec, 2, 3).unwrap();
        let argvals = vec![0.0, 0.5, 1.0];
        let norms = norm_lp_1d(&data, &argvals, 2.0);
        assert_eq!(norms.len(), 2);
    }

    #[test]
    fn test_n1_norm() {
        let data = FdMatrix::from_column_major(vec![0.0, 1.0, 0.0], 1, 3).unwrap();
        let argvals = vec![0.0, 0.5, 1.0];
        let norms = norm_lp_1d(&data, &argvals, 2.0);
        assert_eq!(norms.len(), 1);
        assert!(norms[0] > 0.0);
    }

    #[test]
    fn test_n2_center() {
        let data = FdMatrix::from_column_major(vec![1.0, 3.0, 2.0, 4.0], 2, 2).unwrap();
        let centered = center_1d(&data);
        // Mean at each point: [2.0, 3.0]
        // centered[0,0] = 1.0 - 2.0 = -1.0
        assert!((centered[(0, 0)] - (-1.0)).abs() < 1e-12);
        assert!((centered[(1, 0)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_deriv_nderiv0() {
        // nderiv=0 returns the original data (0th derivative = identity)
        let data = FdMatrix::from_column_major(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
        let argvals = vec![0.0, 0.5, 1.0];
        let DerivResult::OneD(result) = deriv(
            &data,
            DerivDomain::OneD {
                argvals: &argvals,
                nderiv: 0,
            },
        ) else {
            panic!("expected 1D result");
        };
        assert_eq!(result.shape(), data.shape());
        for i in 0..2 {
            for j in 0..3 {
                assert!((result[(i, j)] - data[(i, j)]).abs() < 1e-12);
            }
        }
    }

    // ============== Normalize tests ==============

    #[test]
    fn test_normalize_autoscale() {
        // 3 curves, 4 time points
        let data = FdMatrix::from_column_major(
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            3,
            4,
        )
        .unwrap();
        let scaled = normalize(&data, NormalizationMethod::Autoscale);
        // Each column should have mean ≈ 0 and std ≈ 1
        for j in 0..4 {
            let col = scaled.column(j);
            let mean = col.iter().sum::<f64>() / 3.0;
            assert!(
                mean.abs() < 1e-10,
                "column {j} mean should be 0, got {mean}"
            );
            let var = col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / 2.0;
            assert!(
                (var - 1.0).abs() < 1e-10,
                "column {j} variance should be 1, got {var}"
            );
        }
    }

    #[test]
    fn test_normalize_pareto() {
        let data =
            FdMatrix::from_column_major(vec![1.0, 5.0, 3.0, 10.0, 20.0, 30.0], 2, 3).unwrap();
        let scaled = normalize(&data, NormalizationMethod::Pareto);
        // Columns should be centered and scaled by sqrt(std)
        for j in 0..3 {
            let col = scaled.column(j);
            let mean = col.iter().sum::<f64>() / 2.0;
            assert!(mean.abs() < 1e-10, "column {j} mean should be 0");
        }
    }

    #[test]
    fn test_normalize_range() {
        let data = FdMatrix::from_column_major(vec![0.0, 10.0, 2.0, 8.0], 2, 2).unwrap();
        let scaled = normalize(&data, NormalizationMethod::Range);
        // Column 0: values [0, 10], range 10, centered [-5, 5], scaled [-0.5, 0.5]
        assert!((scaled[(0, 0)] - (-0.5)).abs() < 1e-10);
        assert!((scaled[(1, 0)] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_normalize_curve_center() {
        let data = FdMatrix::from_column_major(vec![1.0, 4.0, 3.0, 6.0, 5.0, 8.0], 2, 3).unwrap();
        let result = normalize(&data, NormalizationMethod::CurveCenter);
        // Row 0: [1, 3, 5], mean=3, centered=[-2, 0, 2]
        assert!((result[(0, 0)] - (-2.0)).abs() < 1e-10);
        assert!((result[(0, 1)] - 0.0).abs() < 1e-10);
        assert!((result[(0, 2)] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_normalize_curve_standardize() {
        let data = FdMatrix::from_column_major(vec![1.0, 4.0, 3.0, 6.0, 5.0, 8.0], 2, 3).unwrap();
        let result = normalize(&data, NormalizationMethod::CurveStandardize);
        // Each row should have mean ≈ 0 and std ≈ 1
        for i in 0..2 {
            let row: Vec<f64> = (0..3).map(|j| result[(i, j)]).collect();
            let mean = row.iter().sum::<f64>() / 3.0;
            assert!(mean.abs() < 1e-10, "row {i} mean should be 0");
            let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / 2.0;
            assert!((var - 1.0).abs() < 1e-10, "row {i} variance should be 1");
        }
    }

    #[test]
    fn test_normalize_curve_range() {
        let data =
            FdMatrix::from_column_major(vec![2.0, 10.0, 4.0, 20.0, 6.0, 30.0], 2, 3).unwrap();
        let result = normalize(&data, NormalizationMethod::CurveRange);
        // Row 0: [2, 4, 6] -> [0.0, 0.5, 1.0]
        assert!((result[(0, 0)] - 0.0).abs() < 1e-10);
        assert!((result[(0, 1)] - 0.5).abs() < 1e-10);
        assert!((result[(0, 2)] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_normalize_center_matches_center_1d() {
        let data = FdMatrix::from_column_major(vec![1.0, 3.0, 2.0, 4.0, 3.0, 5.0], 2, 3).unwrap();
        let a = center_1d(&data);
        let b = normalize(&data, NormalizationMethod::Center);
        assert_eq!(a.as_slice(), b.as_slice());
    }

    #[test]
    fn test_normalize_curve_lp_l2() {
        // 2 curves on 3 points, uniform grid [0, 1]
        let data = FdMatrix::from_column_major(vec![3.0, 0.0, 0.0, 4.0, 0.0, 0.0], 2, 3).unwrap();
        let t = vec![0.0, 0.5, 1.0];
        let result = normalize_with_argvals(&data, &t, NormalizationMethod::CurveLp(2.0));
        // Curve 0: [3, 0, 0], L2 norm = sqrt(∫ 9 dt) on [0,1] with trapezoidal ≈ sqrt(9*0.5) ~ 2.12
        // After normalization, L2 norm should be ≈ 1
        let norms = norm_lp_1d(&result, &t, 2.0);
        assert!(
            (norms[0] - 1.0).abs() < 0.1,
            "L2 norm after normalization should be ≈ 1, got {}",
            norms[0]
        );
    }

    #[test]
    fn test_normalize_curve_lp_l1() {
        let data = FdMatrix::from_column_major(vec![2.0, 4.0, 6.0, 8.0], 2, 2).unwrap();
        let t = vec![0.0, 1.0];
        let result = normalize_with_argvals(&data, &t, NormalizationMethod::CurveLp(1.0));
        // After L1 normalization, L1 norm of each curve should be ≈ 1
        let norms = norm_lp_1d(&result, &t, 1.0);
        for (i, &norm) in norms.iter().enumerate() {
            assert!(
                (norm - 1.0).abs() < 0.1,
                "curve {i} L1 norm after normalization should be ≈ 1, got {norm}"
            );
        }
    }

    #[test]
    fn test_normalize_curve_lp_linf() {
        let data =
            FdMatrix::from_column_major(vec![2.0, -5.0, 4.0, -10.0, 6.0, 15.0], 2, 3).unwrap();
        let t = vec![0.0, 0.5, 1.0];
        let result = normalize_with_argvals(&data, &t, NormalizationMethod::CurveLp(f64::INFINITY));
        // L-inf norm = max |f(t)|; after normalization, max abs value should be ≈ 1
        for i in 0..2 {
            let max_abs: f64 = (0..3).map(|j| result[(i, j)].abs()).fold(0.0, f64::max);
            assert!(
                (max_abs - 1.0).abs() < 1e-10,
                "curve {i} max abs after L-inf normalization should be 1, got {max_abs}"
            );
        }
    }

    #[test]
    fn test_normalize_curve_lp_zero_curve() {
        // Zero curve should stay zero (not divide by zero)
        let data = FdMatrix::from_column_major(vec![0.0, 1.0, 0.0, 2.0], 2, 2).unwrap();
        let t = vec![0.0, 1.0];
        let result = normalize_with_argvals(&data, &t, NormalizationMethod::CurveLp(2.0));
        // Curve 0 is all zeros — should remain zero
        assert!((result[(0, 0)]).abs() < 1e-15);
        assert!((result[(0, 1)]).abs() < 1e-15);
        // Curve 1 should be normalized
        assert!(result[(1, 0)].abs() > 0.0);
    }

    // ── GH #113: p = ∞ is the sup norm, invalid p is rejected ──

    fn issue_113_norm_data() -> (FdMatrix, Vec<f64>) {
        let m = 101;
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut v = vec![0.0; 3 * m];
        for j in 0..m {
            v[1 + 3 * j] = 3.0;
            v[2 + 3 * j] = 0.5 * (2.0 * std::f64::consts::PI * t[j]).sin();
        }
        (FdMatrix::from_column_major(v, 3, m).unwrap(), t)
    }

    #[test]
    fn test_norm_lp_inf_is_sup_norm() {
        let (data, t) = issue_113_norm_data();
        // Hand-computed sup norms 0, 3, 0.5 (sin(2π·0.25) = 1); R fda.usc 2.2.0
        // `norm.fdata(fdata(X, t), lp = 0)` gives the same [0, 3, 0.5].
        for dim in [Dim::One, Dim::Two] {
            let norms = norm_lp(&data, &t, f64::INFINITY, dim);
            assert_eq!(norms, vec![0.0, 3.0, 0.5]);
            assert_eq!(try_norm_lp(&data, &t, f64::INFINITY, dim).unwrap(), norms);
        }
        // Weights do not enter: a non-uniform grid gives the same sup norm.
        let tn: Vec<f64> = t.iter().map(|x| x * x).collect();
        assert_eq!(
            norm_lp(&data, &tn, f64::INFINITY, Dim::One),
            vec![0.0, 3.0, 0.5]
        );
        // Matches the per-curve sup used by CurveLp(∞) normalization.
        let normalized =
            normalize_with_argvals(&data, &t, NormalizationMethod::CurveLp(f64::INFINITY));
        let nn = norm_lp(&normalized, &t, f64::INFINITY, Dim::One);
        assert_eq!(nn, vec![0.0, 1.0, 1.0]);
    }

    #[test]
    fn test_norm_lp_zero_curve_is_zero_for_every_valid_p() {
        let t = uniform_grid(11);
        let zero = FdMatrix::zeros(2, 11);
        for &p in &[0.5, 1.0, 1.5, 2.0, 3.0, f64::INFINITY] {
            assert_eq!(norm_lp(&zero, &t, p, Dim::One), vec![0.0, 0.0], "p={p}");
        }
    }

    #[test]
    fn test_norm_lp_finite_p_bit_identical_to_pre_issue_113() {
        let m = 37;
        let t: Vec<f64> = (0..m)
            .map(|j| (j as f64 / (m - 1) as f64).powf(1.4))
            .collect();
        let data = FdMatrix::from_column_major(
            (0..4 * m)
                .map(|k| ((k as f64) * 0.731).sin() * 2.5)
                .collect(),
            4,
            m,
        )
        .unwrap();
        let w = simpsons_weights(&t);
        for &p in &[0.5, 1.0, 1.5, 2.0, 3.0, 7.3] {
            let got = norm_lp(&data, &t, p, Dim::One);
            let got_try = try_norm_lp(&data, &t, p, Dim::Two).unwrap();
            for i in 0..4 {
                // The pre-GH-#113 branches, verbatim.
                let old = if (p - 2.0).abs() < 1e-14 {
                    let mut s = 0.0;
                    for j in 0..m {
                        let v = data[(i, j)];
                        s += v * v * w[j];
                    }
                    s.sqrt()
                } else if (p - 1.0).abs() < 1e-14 {
                    let mut s = 0.0;
                    for j in 0..m {
                        s += data[(i, j)].abs() * w[j];
                    }
                    s
                } else {
                    let mut s = 0.0;
                    for j in 0..m {
                        s += data[(i, j)].abs().powf(p) * w[j];
                    }
                    s.powf(1.0 / p)
                };
                assert_eq!(got[i].to_bits(), old.to_bits(), "p={p} i={i}");
                assert_eq!(got_try[i].to_bits(), old.to_bits());
            }
        }
    }

    #[test]
    fn test_norm_lp_invalid_p_nan_and_try_errors() {
        let (data, t) = issue_113_norm_data();
        for &p in &[0.0, -1.0, f64::NEG_INFINITY, f64::NAN] {
            let norms = norm_lp(&data, &t, p, Dim::One);
            assert_eq!(norms.len(), 3);
            assert!(norms.iter().all(|v| v.is_nan()), "p={p}");
            assert!(matches!(
                try_norm_lp(&data, &t, p, Dim::One),
                Err(FdarError::InvalidParameter { parameter: "p", .. })
            ));
        }
        assert!(matches!(
            try_norm_lp(&data, &t[..10], 2.0, Dim::One),
            Err(FdarError::InvalidDimension { .. })
        ));
    }
}
