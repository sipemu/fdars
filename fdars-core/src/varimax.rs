//! Varimax rotation of functional principal components.
//!
//! The first principal components explain as much variance as possible, but they are often hard to interpret because
//! each of them is large over the whole domain. [`varimax_fpca`] rotates them so that each is large in some regions and
//! close to 0 in the others. The rotated components span the same space.

use crate::error::FdarError;
use crate::linalg::{check_finite_input, sum_of_squares};
use crate::matrix::FdMatrix;
use crate::regression::FpcaResult;

/// Largest number of passes over all pairs of components.
const MAX_SWEEPS: usize = 1000;

/// Relative size of the derivative of the criterion that counts as 0. It is above the rounding errors.
const GRADIENT_TOLERANCE: f64 = 1e-13;

/// Result of [`varimax_fpca`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct VarimaxResult {
    /// The FPCA with the first `k` components replaced by the rotated ones, in `rotation` and `scores`. The other
    /// components, the mean, the weights and the grid are those of the input.
    ///
    /// `singular_values` of the rotated components are the roots of the sums of squares of their scores.
    pub fpca: FpcaResult,
    /// Orthogonal matrix `R` (k × k). The rotated components are the first `k` old ones times `R`, and so are the scores.
    /// It contains the order and the signs, so its determinant can be −1.
    pub rotation_matrix: FdMatrix,
    /// Variances of the scores of all components (divisor `n − 1`), first the rotated ones.
    pub variance: Vec<f64>,
    /// Number of components that were rotated: `k` without those that have no variance.
    pub n_rotated: usize,
    /// Integral of the fourth powers of the rotated components, summed over them. The rotation maximises it.
    pub criterion: f64,
    /// Whether the rotation converged.
    pub converged: bool,
}

impl VarimaxResult {
    /// Scores of new curves on the grid of the fit for all components, first the rotated ones.
    ///
    /// # Errors
    ///
    /// As [`FpcaResult::project`].
    pub fn project(&self, data: &FdMatrix) -> Result<FdMatrix, FdarError> {
        self.fpca.project(data)
    }

    /// Scores of new curves observed at the points `new_argvals`.
    ///
    /// # Errors
    ///
    /// As [`FpcaResult::project_with_argvals`].
    pub fn project_with_argvals(
        &self,
        data: &FdMatrix,
        new_argvals: &[f64],
    ) -> Result<FdMatrix, FdarError> {
        self.fpca.project_with_argvals(data, new_argvals)
    }
}

/// Varimax rotation of the first `k` functional principal components.
///
/// The rotated components `ψ_1, .., ψ_k` are the orthonormal functions in the space of the first `k` components `φ_j`
/// that maximise the varimax criterion
///
/// ```text
/// Σ_j [ 1/T ∫ ψ_j(t)⁴ dt − (1/T ∫ ψ_j(t)² dt)² ],      T: length of the domain
/// ```
///
/// with the integration weights stored in `fpca`, so the grid may be uneven. Every pair of components is rotated by the
/// best angle in turn until nothing changes. For two components this is the global maximum. For more it can be a
/// local one: with 3, 4 and 6 components of simulated curves, 30 random starts found a larger criterion, by up to 3 %, in 4 of
/// 600 cases.
///
/// The sum of the variances of the rotated components and every reconstruction that uses all `k` of them stay the
/// same. The variance of the single components does not: it is spread more evenly.
///
/// # Order and signs
///
/// The criterion does not determine them. The rotated components are sorted by decreasing variance; if variances are
/// equal up to a relative difference of 1e-9, the component whose mass `ψ²` lies further left comes first. Each component is
/// positive where its absolute value is largest, at the first such point if there are several (up to 1e-6).
///
/// # Special cases
///
/// - `k = 1`: nothing changes.
/// - Components without variance, up to rounding errors, are arbitrary functions. They are not rotated and stay behind the
///   others, see [`VarimaxResult::n_rotated`].
/// - If the criterion does not depend on the angle between two components, as for a sine and a cosine over whole periods,
///   the pair is not rotated.
/// - If components have equal variances, the principal components are arbitrary in their space, but the rotated
///   ones are not.
///
/// # Use as an `FpcaResult`
///
/// [`VarimaxResult::fpca`] can be used for projection and reconstruction. The scores of rotated components are
/// **correlated**. So it must not be used where the components are taken as uncorrelated with the variances
/// `singular_values² / (n − 1)`, for example for a T² statistic, and the first `j < k` rotated components are not the best
/// approximation with `j` components.
///
/// # Differences from `varmx.pca.fd` in R
///
/// The R package fda maximises the same criterion, without normalising the rows (`normalize = FALSE` in `varmx`), but
///
/// - evaluates the components at `nx = 501` even points and gives all the same weight, also those at the ends;
/// - does not rotate by angles below about 0.0003, and stops after 50 passes, so it is less accurate;
/// - keeps the order and the signs that the algorithm produces, and rotates components without variance;
/// - divides the sums of squares of the scores by `n`.
///
/// The components are not multiplied by their standard deviations before the rotation, as in fda and unlike in many
/// programs for factor analysis.
///
/// # Errors
///
/// Returns [`FdarError::InvalidParameter`] if `k` is 0 or larger than the number of components, or if `fpca` contains
/// values that are not finite, and [`FdarError::InvalidDimension`] if the parts of `fpca` do not fit together.
///
/// # Examples
///
/// ```
/// use fdars_core::regression::fdata_to_pc;
/// use fdars_core::varimax::varimax_fpca;
/// use fdars_core::FdMatrix;
///
/// // Curves a * (bump at 0.25) + b * (bump at 0.75), with correlated a and b.
/// let t: Vec<f64> = (0..101).map(|j| j as f64 / 100.0).collect();
/// let bump = |t: f64, c: f64| (-(t - c).powi(2) / 0.005).exp();
/// let mut data = FdMatrix::zeros(20, 101);
/// for i in 0..20 {
///     let (u, v) = ((1.3 * i as f64).sin(), (2.9 * i as f64).cos());
///     let (a, b) = (u + 0.5 * v, 0.5 * u + v);
///     for j in 0..101 {
///         data[(i, j)] = a * bump(t[j], 0.25) + b * bump(t[j], 0.75);
///     }
/// }
/// let fpca = fdata_to_pc(&data, 2, &t)?;
/// // Both principal components have both bumps, at the points 25 and 75.
/// assert!(fpca.rotation[(25, 0)].abs() > 1.0 && fpca.rotation[(75, 0)].abs() > 1.0);
///
/// let rotated = varimax_fpca(&fpca, 2)?;
/// // Each rotated component has one.
/// for k in 0..2 {
///     let psi = rotated.fpca.rotation.column(k);
///     assert!(psi[25].abs().min(psi[75].abs()) < 1e-6);
/// }
/// // The total variance is the same.
/// let total: f64 = fpca.singular_values.iter().map(|s| s * s / 19.0).sum();
/// assert!((rotated.variance.iter().sum::<f64>() - total).abs() < 1e-9);
/// // Scores of new curves for the rotated components.
/// let scores = rotated.project(&data)?;
/// assert!((scores[(3, 1)] - rotated.fpca.scores[(3, 1)]).abs() < 1e-9);
/// # Ok::<(), fdars_core::FdarError>(())
/// ```
#[must_use = "expensive computation whose result should not be discarded"]
pub fn varimax_fpca(fpca: &FpcaResult, k: usize) -> Result<VarimaxResult, FdarError> {
    check_fpca(fpca, k)?;
    let n_rotated = with_variance(fpca).min(k);
    let mut r = identity(n_rotated);
    let mut converged = true;
    if n_rotated > 1 {
        let mut psi = leading_columns(&fpca.rotation, n_rotated);
        converged = rotate_pairs(&mut psi, &mut r, &fpca.weights);
        r = sort_and_fix_signs(fpca, &r);
    }

    let mut rotated = fpca.clone();
    let mut rotation_matrix = identity(k);
    if n_rotated > 1 {
        times_leading(&fpca.rotation, &r, &mut rotated.rotation);
        times_leading(&fpca.scores, &r, &mut rotated.scores);
        for c in 0..n_rotated {
            rotated.singular_values[c] = sum_of_squares(rotated.scores.column(c)).sqrt();
            for a in 0..n_rotated {
                rotation_matrix[(a, c)] = r[(a, c)];
            }
        }
    }
    let df = fpca.scores.nrows().saturating_sub(1).max(1) as f64;
    let variance = (0..fpca.scores.ncols())
        .map(|c| sum_of_squares(rotated.scores.column(c)) / df)
        .collect();
    let criterion = (0..n_rotated)
        .map(|c| fourth_moment(rotated.rotation.column(c), &fpca.weights))
        .sum();
    Ok(VarimaxResult {
        fpca: rotated,
        rotation_matrix,
        variance,
        n_rotated,
        criterion,
        converged,
    })
}

fn check_fpca(fpca: &FpcaResult, k: usize) -> Result<(), FdarError> {
    let (m, ncomp) = fpca.rotation.shape();
    if k == 0 || k > ncomp {
        return Err(FdarError::InvalidParameter {
            parameter: "k",
            message: format!("must be between 1 and the number of components {ncomp}, got {k}"),
        });
    }
    let fits = fpca.weights.len() == m
        && fpca.mean.len() == m
        && fpca.scores.ncols() == ncomp
        && fpca.singular_values.len() == ncomp;
    if !fits {
        return Err(FdarError::InvalidDimension {
            parameter: "fpca",
            expected: format!(
                "{m} weights and mean values, {ncomp} singular values and columns of scores"
            ),
            actual: format!(
                "{}, {}, {} and {}",
                fpca.weights.len(),
                fpca.mean.len(),
                fpca.singular_values.len(),
                fpca.scores.ncols()
            ),
        });
    }
    check_finite_input(fpca.rotation.as_slice(), "fpca.rotation")?;
    check_finite_input(fpca.scores.as_slice(), "fpca.scores")?;
    check_finite_input(&fpca.singular_values, "fpca.singular_values")?;
    check_finite_input(&fpca.mean, "fpca.mean")?;
    check_finite_input(&fpca.weights, "fpca.weights")
}

/// Number of leading components whose singular value is more than a rounding error of the curves with their mean.
fn with_variance(fpca: &FpcaResult) -> usize {
    let n = fpca.scores.nrows();
    let level = fpca.mean.iter().zip(&fpca.weights);
    let level = level.fold(0.0_f64, |norm, (v, w)| norm.hypot(v * w.sqrt()));
    let largest = fpca.singular_values.first().copied().unwrap_or(0.0);
    let size = n.max(fpca.mean.len()) as f64;
    let rounding = 10.0 * f64::EPSILON * size * largest.hypot((n as f64).sqrt() * level);
    let values = fpca.singular_values.iter();
    values.take_while(|&&s| s > rounding).count()
}

fn identity(k: usize) -> FdMatrix {
    let mut r = FdMatrix::zeros(k, k);
    for a in 0..k {
        r[(a, a)] = 1.0;
    }
    r
}

fn leading_columns(x: &FdMatrix, k: usize) -> FdMatrix {
    let mut out = FdMatrix::zeros(x.nrows(), k);
    for c in 0..k {
        out.column_mut(c).copy_from_slice(x.column(c));
    }
    out
}

/// Replace the first columns of `out` by those of `x` times `r`.
fn times_leading(x: &FdMatrix, r: &FdMatrix, out: &mut FdMatrix) {
    let k = r.nrows();
    for c in 0..k {
        for i in 0..x.nrows() {
            out[(i, c)] = (0..k).map(|a| x[(i, a)] * r[(a, c)]).sum();
        }
    }
}

fn fourth_moment(psi: &[f64], weights: &[f64]) -> f64 {
    psi.iter().zip(weights).map(|(v, w)| w * v.powi(4)).sum()
}

/// Rotate all pairs in turn until the criterion is stationary. Returns whether that was reached.
fn rotate_pairs(psi: &mut FdMatrix, r: &mut FdMatrix, weights: &[f64]) -> bool {
    let k = psi.ncols();
    for _ in 0..MAX_SWEEPS {
        let mut changed = false;
        for a in 0..k - 1 {
            for b in a + 1..k {
                if let Some(angle) = best_angle(psi.column(a), psi.column(b), weights) {
                    rotate_columns(psi, a, b, angle);
                    rotate_columns(r, a, b, angle);
                    changed = true;
                }
            }
        }
        if !changed {
            return true;
        }
    }
    false
}

/// Angle in [−45°, 45°] that maximises the criterion for `x cos + y sin` and `−x sin + y cos` (Kaiser 1958), or `None` if
/// no rotation improves it by more than rounding errors.
///
/// As a function of the angle, the criterion is a constant plus `(den cos 4θ + num sin 4θ) / 4`.
fn best_angle(x: &[f64], y: &[f64], weights: &[f64]) -> Option<f64> {
    let (mut total, mut su, mut sv, mut suu, mut suv, mut size) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for ((x, y), w) in x.iter().zip(y).zip(weights) {
        let (u, v) = (x * x - y * y, 2.0 * x * y);
        total += w;
        su += w * u;
        sv += w * v;
        suu += w * (u * u - v * v);
        suv += w * u * v;
        size += w * (u * u + v * v);
    }
    let num = 2.0 * (suv - su * sv / total);
    let den = suu - (su * su - sv * sv) / total;
    let angle = num.atan2(den) / 4.0;
    let gradient = num.hypot(den) * angle.abs();
    (gradient > GRADIENT_TOLERANCE * size).then_some(angle)
}

fn rotate_columns(x: &mut FdMatrix, a: usize, b: usize, angle: f64) {
    let (sin, cos) = angle.sin_cos();
    for i in 0..x.nrows() {
        let (u, v) = (x[(i, a)], x[(i, b)]);
        x[(i, a)] = u * cos + v * sin;
        x[(i, b)] = v * cos - u * sin;
    }
}

/// Columns of `r` in the order and with the signs described at [`varimax_fpca`].
fn sort_and_fix_signs(fpca: &FpcaResult, r: &FdMatrix) -> FdMatrix {
    let k = r.ncols();
    let mut psi = FdMatrix::zeros(fpca.rotation.nrows(), k);
    let mut scores = FdMatrix::zeros(fpca.scores.nrows(), k);
    times_leading(&fpca.rotation, r, &mut psi);
    times_leading(&fpca.scores, r, &mut scores);
    let spread: Vec<f64> = (0..k).map(|c| sum_of_squares(scores.column(c))).collect();
    // The components are normalised, so this is the mean point index under the density psi^2.
    let center = |c: usize| -> f64 {
        let mass = psi.column(c).iter().zip(&fpca.weights).enumerate();
        mass.map(|(j, (v, w))| j as f64 * w * v * v).sum()
    };

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| spread[b].total_cmp(&spread[a]));
    let mut start = 0;
    for end in 1..=k {
        let tied =
            end < k && spread[order[end - 1]] - spread[order[end]] <= 1e-9 * spread[order[0]];
        if !tied {
            order[start..end].sort_by(|&a, &b| center(a).total_cmp(&center(b)));
            start = end;
        }
    }

    let mut out = FdMatrix::zeros(k, k);
    for (c, &from) in order.iter().enumerate() {
        let sign = if largest_is_negative(psi.column(from)) {
            -1.0
        } else {
            1.0
        };
        for a in 0..k {
            out[(a, c)] = sign * r[(a, from)];
        }
    }
    out
}

/// Sign of the first value whose size is the largest one up to 1e-6.
fn largest_is_negative(psi: &[f64]) -> bool {
    let largest = psi.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let first = psi.iter().find(|v| v.abs() >= (1.0 - 1e-6) * largest);
    first.is_some_and(|v| *v < 0.0)
}
