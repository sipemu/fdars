//! Integration, norms, covariance estimation, distances, and grid conversion
//! for irregular functional data.

use crate::error::FdarError;
use crate::helpers::{lp_order_is_valid, max_abs_nan, validate_lp_order};
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::new_data::nan_matrix;
use crate::smoothing::SMALLEST_WEIGHT_SUM;
use crate::{iter_maybe_parallel, slice_maybe_parallel};
#[cfg(feature = "parallel")]
use rayon::iter::ParallelIterator;

use super::kernels::{check_smoothing_input, kernel_gaussian, mean_irreg, KernelType};
use super::{linear_interp, IrregFdata};

// =============================================================================
// Integration
// =============================================================================

/// Compute integral of each curve using trapezoidal rule.
///
/// For curve i with observation points t_1, ..., t_m and values x_1, ..., x_m:
/// integral f_i(t)dt approx sum_{j=1}^{m-1} (t_{j+1} - t_j) * (x_{j+1} + x_j) / 2
///
/// # Returns
/// Vector of integrals, one per curve
pub fn integrate_irreg(ifd: &IrregFdata) -> Vec<f64> {
    let n = ifd.n_obs();

    iter_maybe_parallel!(0..n)
        .map(|i| {
            let (t, x) = ifd.get_obs(i);

            if t.len() < 2 {
                return 0.0;
            }

            let mut integral = 0.0;
            for j in 1..t.len() {
                let h = t[j] - t[j - 1];
                integral += 0.5 * h * (x[j] + x[j - 1]);
            }
            integral
        })
        .collect()
}

// =============================================================================
// Norms
// =============================================================================

/// Compute Lp norm for each curve in irregular functional data.
///
/// ||f_i||_p = (integral |f_i(t)|^p dt)^{1/p}
///
/// Uses trapezoidal rule for integration.
///
/// # The order `p`
/// * `p ≥ 1` — the Lp norm; `0 < p < 1` is allowed but a quasi-norm (as in R `fda.usc`).
/// * `p = f64::INFINITY` — the sup norm of the piecewise-linear interpolant of the
///   observations, i.e. `max_j |x_ij|` over the observed values (no integration
///   weights). Unlike the finite-p norms it is defined for a curve with a single
///   observation; a curve without observations has norm 0.
/// * `p ≤ 0`, `-∞` or NaN — invalid: every norm is NaN. Use [`try_norm_lp_irreg`]
///   for an [`FdarError::InvalidParameter`] instead.
///
/// Finite p: curves with fewer than two observations have norm 0.
///
/// # Arguments
/// * `ifd` - Irregular functional data
/// * `p` - Norm order (see above)
///
/// # Returns
/// Vector of norms, one per curve
pub fn norm_lp_irreg(ifd: &IrregFdata, p: f64) -> Vec<f64> {
    let n = ifd.n_obs();
    if p == f64::INFINITY {
        return iter_maybe_parallel!(0..n)
            .map(|i| max_abs_nan(ifd.get_obs(i).1.iter().copied()))
            .collect();
    }
    if !lp_order_is_valid(p) {
        return vec![f64::NAN; n];
    }

    iter_maybe_parallel!(0..n)
        .map(|i| {
            let (t, x) = ifd.get_obs(i);

            if t.len() < 2 {
                return 0.0;
            }

            let mut integral = 0.0;
            if (p - 1.0).abs() < 1e-14 {
                for j in 1..t.len() {
                    let h = t[j] - t[j - 1];
                    integral += 0.5 * h * (x[j - 1].abs() + x[j].abs());
                }
                integral
            } else if (p - 2.0).abs() < 1e-14 {
                for j in 1..t.len() {
                    let h = t[j] - t[j - 1];
                    integral += 0.5 * h * (x[j - 1] * x[j - 1] + x[j] * x[j]);
                }
                integral.sqrt()
            } else {
                for j in 1..t.len() {
                    let h = t[j] - t[j - 1];
                    let val_left = x[j - 1].abs().powf(p);
                    let val_right = x[j].abs().powf(p);
                    integral += 0.5 * h * (val_left + val_right);
                }
                integral.powf(1.0 / p)
            }
        })
        .collect()
}

// =============================================================================
// Covariance Estimation
// =============================================================================

/// The points of all curves with their centered values.
#[derive(Clone, Copy)]
pub(super) struct CenteredPoints<'a> {
    pub(super) offsets: &'a [usize],
    pub(super) argvals: &'a [f64],
    pub(super) centered: &'a [f64],
}

impl<'a> CenteredPoints<'a> {
    fn new(ifd: &'a IrregFdata, centered: &'a [f64]) -> Self {
        Self {
            offsets: &ifd.offsets,
            argvals: &ifd.argvals,
            centered,
        }
    }

    /// Kernel-weighted sums for curve `i` at `t`, relative to the largest weight: half the squared
    /// distance (in bandwidths) of the nearest point, the sum of the weights and that of the values.
    fn relative_sums(self, i: usize, t: f64, bandwidth: f64) -> (f64, f64, f64) {
        let range = self.offsets[i]..self.offsets[i + 1];
        let half_square = |x: &f64| 0.5 * ((x - t) / bandwidth).powi(2);
        let points = &self.argvals[range.clone()];
        let nearest = points.iter().map(half_square).fold(f64::INFINITY, f64::min);
        let (mut weights, mut values) = (0.0, 0.0);
        for (x, v) in points.iter().zip(&self.centered[range]) {
            let w = (nearest - half_square(x)).exp();
            weights += w;
            values += w * v;
        }
        (nearest, weights, values)
    }
}

/// `sum / weights`. NaN if the weights are 0: no data near. `distant` if they are so small that they
/// lose digits.
pub(super) fn weighted_mean(sum: f64, weights: f64, distant: impl Fn() -> f64) -> f64 {
    if weights > SMALLEST_WEIGHT_SUM {
        sum / weights
    } else if weights > 0.0 {
        distant()
    } else {
        f64::NAN
    }
}

/// Covariance of `p` and `q` at `(s, t)` with the Gaussian weights taken relative to the largest one,
/// for points so far from the data that the weights themselves lose digits.
pub(super) fn distant_cov(
    p: CenteredPoints,
    q: CenteredPoints,
    (s, t): (f64, f64),
    bandwidth: f64,
) -> f64 {
    let curves: Vec<(f64, f64, f64)> = (0..p.offsets.len() - 1)
        .map(|i| {
            let (d_p, w_p, v_p) = p.relative_sums(i, s, bandwidth);
            let (d_q, w_q, v_q) = q.relative_sums(i, t, bandwidth);
            (d_p + d_q, w_p * w_q, v_p * v_q)
        })
        .collect();
    let nearest = curves.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let (mut weights, mut products) = (0.0, 0.0);
    for (d, w, v) in curves {
        let factor = (nearest - d).exp();
        weights += factor * w;
        products += factor * v;
    }
    products / weights
}

/// Estimate covariance at a grid of points using local linear smoothing.
///
/// A pair of grid points without two observations of one curve near it gets NaN. Everything is NaN if
/// `ifd` has no observations or a point that is not finite, or `bandwidth` is not finite and
/// positive. [`try_cov_irreg`] returns an error in the last two cases, and if a value or grid point
/// is not finite.
///
/// # Arguments
/// * `ifd` - Irregular functional data
/// * `s_grid` - First grid points for covariance
/// * `t_grid` - Second grid points for covariance
/// * `bandwidth` - Kernel bandwidth
///
/// # Returns
/// Covariance matrix estimate at (s_grid, t_grid) points as `FdMatrix`
pub fn cov_irreg(ifd: &IrregFdata, s_grid: &[f64], t_grid: &[f64], bandwidth: f64) -> FdMatrix {
    if check_smoothing_input(ifd, bandwidth).is_err() {
        return nan_matrix(s_grid.len(), t_grid.len());
    }
    checked_cov_irreg(ifd, s_grid, t_grid, bandwidth)
}

/// [`cov_irreg`] on valid input.
fn checked_cov_irreg(ifd: &IrregFdata, s_grid: &[f64], t_grid: &[f64], bandwidth: f64) -> FdMatrix {
    let n = ifd.n_obs();
    let ns = s_grid.len();
    let nt = t_grid.len();

    // First estimate mean at all observation points
    let mean_at_obs = mean_irreg(ifd, &ifd.argvals, bandwidth, KernelType::Gaussian);

    // Centered values
    let centered: Vec<f64> = ifd
        .values
        .iter()
        .zip(mean_at_obs.iter())
        .map(|(&v, &m)| v - m)
        .collect();

    // OPT-E: precompute per-observation Gaussian kernel-weight tables once — the ONLY exp() calls.
    // `w1 = k((obs_time - s)/bw)` depends on the grid column `s` but not the row `t` (and vice-versa
    // for `w2`), so the previous per-cell recomputation evaluated each kernel ~ns·nt times. Factoring
    // the tables out of the (si, ti) grid loop is algebraically exact and cuts exp() calls by ~98%.
    let total_obs = ifd.argvals.len();
    let mut w_s = vec![0.0f64; total_obs * ns];
    let mut w_t = vec![0.0f64; total_obs * nt];
    for (obs_idx, &ot) in ifd.argvals.iter().enumerate() {
        for (si, &s) in s_grid.iter().enumerate() {
            w_s[obs_idx + si * total_obs] = kernel_gaussian((ot - s) / bandwidth);
        }
        for (ti, &t) in t_grid.iter().enumerate() {
            w_t[obs_idx + ti * total_obs] = kernel_gaussian((ot - t) / bandwidth);
        }
    }

    // Estimate covariance at each (s, t) pair. The per-cell accumulation order (i → j1 → j2) is kept
    // identical to the previous `accumulate_cov_at_point` so FP summation matches to 1e-12.
    let mut cov = vec![0.0; ns * nt];
    for si in 0..ns {
        for ti in 0..nt {
            let mut sum_weights = 0.0;
            let mut sum_products = 0.0;
            for i in 0..n {
                let start = ifd.offsets[i];
                let end = ifd.offsets[i + 1];
                for j1 in start..end {
                    let w1 = w_s[j1 + si * total_obs];
                    for j2 in start..end {
                        let w2 = w_t[j2 + ti * total_obs];
                        let w = w1 * w2;
                        sum_weights += w;
                        sum_products += w * centered[j1] * centered[j2];
                    }
                }
            }
            cov[si + ti * ns] = weighted_mean(sum_products, sum_weights, || {
                let points = CenteredPoints::new(ifd, &centered);
                distant_cov(points, points, (s_grid[si], t_grid[ti]), bandwidth)
            });
        }
    }

    FdMatrix::from_column_major(cov, ns, nt).expect("dimension invariant: data.len() == n * m")
}

/// Fallible counterpart of [`cov_irreg`]: same result on valid input.
///
/// # Errors
///
/// [`FdarError::InvalidDimension`] if `ifd` has no observations, and [`FdarError::InvalidParameter`] if
/// the points or values of `ifd` or a grid are not finite or `bandwidth` is not finite
/// and positive.
pub fn try_cov_irreg(
    ifd: &IrregFdata,
    s_grid: &[f64],
    t_grid: &[f64],
    bandwidth: f64,
) -> Result<FdMatrix, FdarError> {
    check_smoothing_input(ifd, bandwidth)?;
    check_finite_input(&ifd.values, "ifd.values")?;
    check_finite_input(s_grid, "s_grid")?;
    check_finite_input(t_grid, "t_grid")?;
    Ok(cov_irreg(ifd, s_grid, t_grid, bandwidth))
}

/// Symmetric-grid specialisation of [`cov_irreg`] for the case where `s_grid == t_grid`.
///
/// Computes only the upper triangle (`si <= ti`) using the SAME inner accumulation
/// order (i → j1 → j2) and identical kernel-weight table as `cov_irreg` with equal
/// grids, then bit-copies the mirror (`cov[ti + si*m] = val`). Upper-triangle values
/// are bit-identical to those produced by `cov_irreg(ifd, grid, grid, bandwidth)`.
///
/// Called exclusively from `face_covariance`. A pair of points without observations near it gets NaN,
/// as in `cov_irreg`.
pub(crate) fn sym_cov_irreg(ifd: &IrregFdata, grid: &[f64], bandwidth: f64) -> FdMatrix {
    let n = ifd.n_obs();
    let m = grid.len();

    // Same mean / centered computation as cov_irreg.
    let mean_at_obs = mean_irreg(ifd, &ifd.argvals, bandwidth, KernelType::Gaussian);
    let centered: Vec<f64> = ifd
        .values
        .iter()
        .zip(mean_at_obs.iter())
        .map(|(&v, &mean)| v - mean)
        .collect();

    // Single kernel-weight table (s_grid == t_grid → w_s == w_t → one table suffices).
    let total_obs = ifd.argvals.len();
    let mut w = vec![0.0f64; total_obs * m];
    for (obs_idx, &ot) in ifd.argvals.iter().enumerate() {
        for (gi, &g) in grid.iter().enumerate() {
            w[obs_idx + gi * total_obs] = kernel_gaussian((ot - g) / bandwidth);
        }
    }

    // Upper-triangle loop (si <= ti). Accumulation body is word-for-word the
    // cov_irreg inner loop (order i → j1 → j2, same reductions).
    let mut cov = vec![0.0; m * m];
    for si in 0..m {
        for ti in si..m {
            let mut sum_weights = 0.0;
            let mut sum_products = 0.0;
            for i in 0..n {
                let start = ifd.offsets[i];
                let end = ifd.offsets[i + 1];
                for j1 in start..end {
                    let w1 = w[j1 + si * total_obs];
                    for j2 in start..end {
                        let w2 = w[j2 + ti * total_obs];
                        let ww = w1 * w2;
                        sum_weights += ww;
                        sum_products += ww * centered[j1] * centered[j2];
                    }
                }
            }
            let val = weighted_mean(sum_products, sum_weights, || {
                let points = CenteredPoints::new(ifd, &centered);
                distant_cov(points, points, (grid[si], grid[ti]), bandwidth)
            });
            cov[si + ti * m] = val;
            cov[ti + si * m] = val; // bit-copy mirror
        }
    }

    FdMatrix::from_column_major(cov, m, m).expect("dimension invariant: m*m")
}

// =============================================================================
// Distance Metrics
// =============================================================================

/// Compute Lp distance between two irregular curves.
///
/// Uses the union of observation points and linear interpolation.
fn lp_distance_pair(t1: &[f64], x1: &[f64], t2: &[f64], x2: &[f64], p: f64) -> f64 {
    if t1.iter().chain(t2).any(|t| t.is_nan()) {
        return f64::NAN;
    }
    // Create union of time points
    let mut all_t: Vec<f64> = t1.iter().chain(t2.iter()).copied().collect();
    all_t.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    all_t.dedup();

    // Filter to common range
    let (t_min, t_max) = match (t1.first(), t1.last(), t2.first(), t2.last()) {
        (Some(&a), Some(&b), Some(&c), Some(&d)) => (a.max(c), b.min(d)),
        _ => return f64::NAN,
    };

    let common_t: Vec<f64> = all_t
        .into_iter()
        .filter(|&t| t >= t_min && t <= t_max)
        .collect();

    if common_t.len() < 2 {
        return f64::NAN;
    }

    // Interpolate both curves at common points
    let y1: Vec<f64> = common_t.iter().map(|&t| linear_interp(t1, x1, t)).collect();
    let y2: Vec<f64> = common_t.iter().map(|&t| linear_interp(t2, x2, t)).collect();

    // The difference of two piecewise-linear interpolants is piecewise linear with
    // breakpoints in `common_t`, so its sup over the common range is attained there.
    if p == f64::INFINITY {
        return max_abs_nan(y1.iter().zip(&y2).map(|(a, b)| a - b));
    }

    // Compute integral of |y1 - y2|^p
    let mut integral = 0.0;
    if (p - 1.0).abs() < 1e-14 {
        for j in 1..common_t.len() {
            let h = common_t[j] - common_t[j - 1];
            integral += 0.5 * h * ((y1[j - 1] - y2[j - 1]).abs() + (y1[j] - y2[j]).abs());
        }
        integral
    } else if (p - 2.0).abs() < 1e-14 {
        for j in 1..common_t.len() {
            let h = common_t[j] - common_t[j - 1];
            let d_left = y1[j - 1] - y2[j - 1];
            let d_right = y1[j] - y2[j];
            integral += 0.5 * h * (d_left * d_left + d_right * d_right);
        }
        integral.sqrt()
    } else {
        for j in 1..common_t.len() {
            let h = common_t[j] - common_t[j - 1];
            let val_left = (y1[j - 1] - y2[j - 1]).abs().powf(p);
            let val_right = (y1[j] - y2[j]).abs().powf(p);
            integral += 0.5 * h * (val_left + val_right);
        }
        integral.powf(1.0 / p)
    }
}

/// Compute pairwise Lp distances for irregular functional data.
///
/// Each pair is compared on the union of both observation grids restricted to the
/// common observation range, with both curves linearly interpolated there and
/// `|y1 − y2|^p` integrated by the trapezoidal rule. Pairs with fewer than two common
/// points get NaN, and so do pairs with a NaN observation point.
///
/// # The order `p`
/// * `p ≥ 1` — the Lp distance; `0 < p < 1` is allowed but a quasi-metric (as in R
///   `fda.usc`).
/// * `p = f64::INFINITY` — the sup distance `max |y1 − y2|` over that union grid,
///   which is the exact sup over the common range of the two piecewise-linear
///   interpolants (no integration weights).
/// * `p ≤ 0`, `-∞` or NaN — invalid: every entry (diagonal included) is NaN. Use
///   [`try_metric_lp_irreg`] for an [`FdarError::InvalidParameter`] instead.
///
/// # Arguments
/// * `ifd` - Irregular functional data
/// * `p` - Norm order (see above)
///
/// # Returns
/// Distance matrix (n x n) as `FdMatrix`
pub fn metric_lp_irreg(ifd: &IrregFdata, p: f64) -> FdMatrix {
    let n = ifd.n_obs();
    if !lp_order_is_valid(p) {
        return FdMatrix::from_column_major(vec![f64::NAN; n * n], n, n)
            .expect("dimension invariant: n * n");
    }
    let mut dist = vec![0.0; n * n];

    // Compute upper triangle in parallel
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .collect();

    let distances: Vec<f64> = slice_maybe_parallel!(pairs)
        .map(|&(i, j)| {
            let (t_i, x_i) = ifd.get_obs(i);
            let (t_j, x_j) = ifd.get_obs(j);
            lp_distance_pair(t_i, x_i, t_j, x_j, p)
        })
        .collect();

    // Fill symmetric matrix
    for (k, &(i, j)) in pairs.iter().enumerate() {
        dist[i + j * n] = distances[k];
        dist[j + i * n] = distances[k];
    }

    FdMatrix::from_column_major(dist, n, n).expect("dimension invariant: data.len() == n * m")
}

/// Fallible counterpart of [`norm_lp_irreg`].
///
/// On valid `p` it returns exactly the same norms as [`norm_lp_irreg`] (bit for bit).
///
/// # Errors
/// [`FdarError::InvalidParameter`] — `p ≤ 0`, `p = -∞` or `p` is NaN.
///
/// # Examples
/// ```
/// use fdars_core::irreg_fdata::{try_norm_lp_irreg, IrregFdata};
///
/// let ifd = IrregFdata::from_lists(&[vec![0.0, 0.4, 1.0]], &[vec![1.0, -3.0, 2.0]]);
/// assert_eq!(try_norm_lp_irreg(&ifd, f64::INFINITY).unwrap(), vec![3.0]);
/// assert!(try_norm_lp_irreg(&ifd, 0.0).is_err());
/// ```
#[must_use = "norms should not be discarded"]
pub fn try_norm_lp_irreg(ifd: &IrregFdata, p: f64) -> Result<Vec<f64>, FdarError> {
    validate_lp_order(p)?;
    Ok(norm_lp_irreg(ifd, p))
}

/// Fallible counterpart of [`metric_lp_irreg`].
///
/// On valid `p` it returns exactly the same matrix as [`metric_lp_irreg`] (bit for bit).
///
/// # Errors
/// [`FdarError::InvalidParameter`] — `p ≤ 0`, `p = -∞` or `p` is NaN.
///
/// # Examples
/// ```
/// use fdars_core::irreg_fdata::{try_metric_lp_irreg, IrregFdata};
///
/// let ifd = IrregFdata::from_lists(
///     &[vec![0.0, 0.5, 1.0], vec![0.0, 1.0]],
///     &[vec![0.0, 2.0, 0.0], vec![0.0, 0.0]],
/// );
/// let d = try_metric_lp_irreg(&ifd, f64::INFINITY).unwrap();
/// assert_eq!(d[(0, 1)], 2.0);
/// assert!(try_metric_lp_irreg(&ifd, f64::NAN).is_err());
/// ```
#[must_use = "distance matrix should not be discarded"]
pub fn try_metric_lp_irreg(ifd: &IrregFdata, p: f64) -> Result<FdMatrix, FdarError> {
    validate_lp_order(p)?;
    Ok(metric_lp_irreg(ifd, p))
}

// =============================================================================
// Conversion to Regular Grid
// =============================================================================

/// Convert irregular data to regular grid via linear interpolation.
///
/// Missing values (outside observation range) are marked as NaN.
///
/// # Arguments
/// * `ifd` - Irregular functional data
/// * `target_grid` - Regular grid to interpolate to
///
/// # Returns
/// Data matrix (n x len(target_grid)) as `FdMatrix`
pub fn to_regular_grid(ifd: &IrregFdata, target_grid: &[f64]) -> FdMatrix {
    let n = ifd.n_obs();
    let m = target_grid.len();

    let result = iter_maybe_parallel!(0..n)
        .flat_map(|i| {
            let (obs_t, obs_x) = ifd.get_obs(i);

            target_grid
                .iter()
                .map(|&t| {
                    if obs_t.is_empty() || t < obs_t[0] || t > obs_t[obs_t.len() - 1] {
                        f64::NAN
                    } else {
                        linear_interp(obs_t, obs_x, t)
                    }
                })
                .collect::<Vec<f64>>()
        })
        .collect::<Vec<f64>>()
        // Transpose to column-major
        .chunks(m)
        .enumerate()
        .fold(vec![0.0; n * m], |mut acc, (i, row)| {
            for (j, &val) in row.iter().enumerate() {
                acc[i + j * n] = val;
            }
            acc
        });

    FdMatrix::from_column_major(result, n, m).expect("dimension invariant: data.len() == n * m")
}
