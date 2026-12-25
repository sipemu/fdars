//! Evaluation-grid helpers shared by the FPC-based models (GH #116).

use crate::error::FdarError;
use crate::helpers::simpsons_weights;
use crate::matrix::FdMatrix;

/// Uniform grid on `[0, 1]` with `m` points: the grid assumed by the functions
/// that take no `argvals`.
pub(crate) fn unit_grid(m: usize) -> Vec<f64> {
    (0..m).map(|j| j as f64 / (m - 1).max(1) as f64).collect()
}

/// Require `argvals` to have length `m` and to be finite and strictly increasing.
pub(crate) fn validate_argvals(argvals: &[f64], m: usize) -> Result<(), FdarError> {
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m} elements (matching data columns)"),
            actual: format!("{} elements", argvals.len()),
        });
    }
    validate_points(argvals, m, "argvals")
}

/// [`validate_argvals`] for a grid passed under another name.
pub(crate) fn validate_points(
    points: &[f64],
    m: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if points.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{m} elements"),
            actual: format!("{} elements", points.len()),
        });
    }
    crate::linalg::check_finite_input(points, parameter)?;
    if let Some(j) = points.windows(2).position(|w| w[1] <= w[0]) {
        return Err(FdarError::InvalidParameter {
            parameter,
            message: format!(
                "must be strictly increasing, got {} followed by {} at index {j}",
                points[j],
                points[j + 1]
            ),
        });
    }
    Ok(())
}

/// Largest distance of a grid point from its evenly spaced position, as a fraction of the mean
/// step, that [`validate_even_grid`] accepts.
const EVEN_GRID_TOLERANCE: f64 = 0.2;

/// Require a grid that passes [`validate_argvals`] and is evenly spaced (GH #118).
///
/// For methods that work on the index of a point (FFT, autocorrelation, Hilbert transform, moving
/// windows) and only use the mean step of the grid. Rounded times and calendar months (28 to 31
/// days, less than a fifth of a step from their even position) pass; a gap of one missing point
/// does not.
pub(crate) fn validate_even_grid(argvals: &[f64], m: usize) -> Result<(), FdarError> {
    validate_argvals(argvals, m)?;
    if m < 3 {
        return Ok(());
    }
    let step = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
    let uneven = |(j, &t): (usize, &f64)| {
        ((t - argvals[0]) - j as f64 * step).abs() > EVEN_GRID_TOLERANCE * step
    };
    match argvals.iter().enumerate().position(uneven) {
        None => Ok(()),
        Some(j) => Err(FdarError::InvalidParameter {
            parameter: "argvals",
            message: format!(
                "must be evenly spaced for this method, got {} at index {j} where a constant \
                 step gives {}; for periods on an uneven grid use lomb_scargle, or interpolate \
                 the data to an even grid",
                argvals[j],
                argvals[0] + j as f64 * step
            ),
        }),
    }
}

/// Require `argvals` to have length `m`, to be finite and never decreasing, and to cover an
/// interval of positive length.
///
/// The weaker form of [`validate_argvals`] for functions that also give correct results on a grid
/// with repeated points. On a decreasing grid the integration weights are negative.
pub(crate) fn validate_weight_grid(argvals: &[f64], m: usize) -> Result<(), FdarError> {
    if argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m} elements (matching data columns)"),
            actual: format!("{} elements", argvals.len()),
        });
    }
    check_not_decreasing(argvals, "argvals")
}

/// The value checks of [`validate_weight_grid`] for a grid passed under any name.
pub(crate) fn check_not_decreasing(
    points: &[f64],
    parameter: &'static str,
) -> Result<(), FdarError> {
    crate::linalg::check_finite_input(points, parameter)?;
    let m = points.len();
    let decreasing = points.windows(2).any(|w| w[1] < w[0]);
    if decreasing || (m > 1 && points[m - 1] <= points[0]) {
        return Err(FdarError::InvalidParameter {
            parameter,
            message: "must be increasing".to_string(),
        });
    }
    Ok(())
}

/// Require a grid whose [`fpca_weights`] are finite and not negative (GH #127).
///
/// This holds for every strictly increasing grid. Simpson's rule for uneven steps divides by the
/// step, so a repeated point is valid only where the trapezoidal rule closes an even number of
/// points. Elsewhere its weight is infinite or NaN.
pub(crate) fn validate_norm_grid(
    points: &[f64],
    m: usize,
    parameter: &'static str,
) -> Result<(), FdarError> {
    if points.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter,
            expected: format!("{m} elements"),
            actual: format!("{} elements", points.len()),
        });
    }
    check_not_decreasing(points, parameter)?;
    if fpca_weights(points)
        .iter()
        .all(|&w| w.is_finite() && w >= 0.0)
    {
        return Ok(());
    }
    Err(FdarError::InvalidParameter {
        parameter,
        message: "repeated points give no valid integration weights".to_string(),
    })
}

/// Positive integration weights, for FPCA (which needs `sqrt(w)`) and norms: Simpson weights, or
/// trapezoidal ones where Simpson's rule gives a weight that is not positive.
///
/// The generalized Simpson rule does so when neighbouring spacings differ by a
/// factor of 2 or more, e.g. on the grid `t_j = (j / (m - 1))^2`. Trapezoidal
/// weights are positive on every strictly increasing grid. Other grids keep the
/// Simpson weights, so the caller still reports a decreasing or non-finite one.
///
/// For anything that must not be negative: squared norms, distances, sums of squares, inner products
/// that belong to them. [`cumulative_integral_positive`](crate::helpers::cumulative_integral_positive)
/// is the running integral for the same grids.
pub(crate) fn fpca_weights(argvals: &[f64]) -> Vec<f64> {
    let weights = simpsons_weights(argvals);
    let increasing = argvals.windows(2).all(|w| w[1] > w[0]);
    if !increasing || weights.iter().all(|&w| w > 0.0) {
        return weights;
    }
    let m = argvals.len();
    (0..m)
        .map(|j| 0.5 * (argvals[(j + 1).min(m - 1)] - argvals[j.saturating_sub(1)]))
        .collect()
}

/// [`fpca_weights`] of a tensor-product grid, in the layout of
/// [`simpsons_weights_2d`](crate::helpers::simpsons_weights_2d) (`s` varies fastest).
pub(crate) fn fpca_weights_2d(argvals_s: &[f64], argvals_t: &[f64]) -> Vec<f64> {
    let weights_s = fpca_weights(argvals_s);
    fpca_weights(argvals_t)
        .iter()
        .flat_map(|&t| weights_s.iter().map(move |&s| s * t))
        .collect()
}

/// Width of the domain cell around each grid point relative to the mean spacing,
/// or `None` if the grid is uniform (every ratio is 1).
///
/// Turns an unweighted sum over grid points into a sum over the domain. End cells
/// are as wide as the end spacing, so a uniform grid gives equal weights.
pub(crate) fn relative_cell_widths(argvals: &[f64]) -> Option<Vec<f64>> {
    let m = argvals.len();
    if m < 3 {
        return None;
    }
    let mean = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
    let ratios: Vec<f64> = (0..m)
        .map(|j| {
            let width = if j == 0 {
                argvals[1] - argvals[0]
            } else if j == m - 1 {
                argvals[m - 1] - argvals[m - 2]
            } else {
                0.5 * (argvals[j + 1] - argvals[j - 1])
            };
            width / mean
        })
        .collect();
    let uniform = argvals
        .windows(2)
        .all(|w| ((w[1] - w[0]) / mean - 1.0).abs() < 1e-9);
    (!uniform).then_some(ratios)
}

/// Whether the grid is evenly spaced up to rounding, so that index-based formulas are exact.
///
/// The criterion of [`relative_cell_widths`], widened by the rounding of the grid values
/// themselves: evenly spaced time stamps far from zero (years, seconds since 1970) carry an error
/// of up to one unit in the last place each, which can exceed `1e-9` of a step.
pub(crate) fn is_even_grid(argvals: &[f64]) -> bool {
    let m = argvals.len();
    if m < 3 {
        return true;
    }
    let mean = (argvals[m - 1] - argvals[0]) / (m - 1) as f64;
    let largest = argvals[0].abs().max(argvals[m - 1].abs());
    let tolerance = 1e-9 + 2.0 * f64::EPSILON * largest / mean.abs();
    argvals
        .windows(2)
        .all(|w| ((w[1] - w[0]) / mean - 1.0).abs() < tolerance)
}

/// [`relative_cell_widths`] for the elastic methods: `None` on a grid that is even by
/// [`is_even_grid`].
pub(crate) fn uneven_cell_widths(argvals: &[f64]) -> Option<Vec<f64>> {
    if is_even_grid(argvals) {
        return None;
    }
    relative_cell_widths(argvals)
}

/// Square roots of [`uneven_cell_widths`].
///
/// A component analysis of curves scaled by them sums over the domain instead of over the points.
pub(crate) fn sqrt_cell_widths(argvals: &[f64]) -> Option<Vec<f64>> {
    uneven_cell_widths(argvals).map(|w| w.iter().map(|w| w.sqrt()).collect())
}

/// Multiply column `j` of `mat` by `factors[j]`; columns beyond `factors` stay as they are.
pub(crate) fn scale_columns(mat: &mut FdMatrix, factors: &[f64]) {
    for (j, &f) in factors.iter().enumerate() {
        for v in mat.column_mut(j) {
            *v *= f;
        }
    }
}

/// Divide column `j` of `mat` by `factors[j]`; columns beyond `factors` stay as they are.
pub(crate) fn unscale_columns(mat: &mut FdMatrix, factors: Option<&[f64]>) {
    if let Some(factors) = factors {
        let inverse: Vec<f64> = factors.iter().map(|f| 1.0 / f).collect();
        scale_columns(mat, &inverse);
    }
}

/// `Σ_j w_j·f(j)` over `m` grid points, with the plain sum for `None` (even grid).
pub(crate) fn weighted_point_sum(
    m: usize,
    weights: Option<&[f64]>,
    f: impl Fn(usize) -> f64,
) -> f64 {
    let mut sum = 0.0;
    match weights {
        None => (0..m).for_each(|j| sum += f(j)),
        Some(w) => (0..m).for_each(|j| sum += w[j] * f(j)),
    }
    sum
}

/// Index of the grid point in the middle of the domain: `even` on an even grid, else the point
/// closest to the midpoint.
pub(crate) fn middle_index(argvals: &[f64], even: usize) -> usize {
    if is_even_grid(argvals) {
        return even;
    }
    let mid = 0.5 * (argvals[0] + argvals[argvals.len() - 1]);
    let distance = |j: &usize| (argvals[*j] - mid).abs();
    (0..argvals.len())
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        .unwrap_or(even)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_grid_up_to_rounding() {
        for start in [0.0, -7.3, 1990.0, 1.7e9] {
            for step in [0.1, 1.0 / 12.0, 3.7] {
                let t: Vec<f64> = (0..60).map(|j| start + f64::from(j) * step).collect();
                assert!(is_even_grid(&t), "start {start} step {step}");
                assert!(uneven_cell_widths(&t).is_none());
                assert_eq!(middle_index(&t, 30), 30);
                let mut u = t.clone();
                u[20] += 1e-3 * step;
                assert!(!is_even_grid(&u), "start {start} step {step}");
            }
        }
        let t: Vec<f64> = (0..41).map(|j| (f64::from(j) / 40.0).powi(2)).collect();
        assert!(!is_even_grid(&t));
        // u² = 0.5 at u = 0.707, index 28.3
        assert_eq!(middle_index(&t, 20), 28);
    }

    #[test]
    fn fpca_weights_positive_and_integrate_on_quadratic_grid() {
        let t: Vec<f64> = (0..101).map(|j| (j as f64 / 100.0).powi(2)).collect();
        assert!(simpsons_weights(&t).iter().any(|&w| w < 0.0));
        let w = fpca_weights(&t);
        assert!(w.iter().all(|&w| w > 0.0));
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Trapezoidal rule is exact for f(t) = t.
        let first: f64 = w.iter().zip(&t).map(|(w, t)| w * t).sum();
        assert!((first - 0.5).abs() < 1e-12);
    }

    #[test]
    fn fpca_weights_keep_simpson_where_valid() {
        let decreasing = vec![3.0, 2.0, 1.0, 0.0];
        let mild: Vec<f64> = (0..21).map(|j| 1.0 + (j as f64 / 20.0).powf(1.1)).collect();
        for t in [unit_grid(11), unit_grid(12), mild, decreasing] {
            assert_eq!(fpca_weights(&t), simpsons_weights(&t));
        }
    }

    #[test]
    fn relative_cell_widths_none_only_on_uniform_grids() {
        assert!(relative_cell_widths(&unit_grid(37)).is_none());
        let shifted: Vec<f64> = (0..37).map(|j| 5.0 + 0.3 * j as f64).collect();
        assert!(relative_cell_widths(&shifted).is_none());
        // Spacings 1, 3, 2 with mean 2: cells 1, 2, 2.5, 2.
        let r = relative_cell_widths(&[0.0, 1.0, 4.0, 6.0]).unwrap();
        assert_eq!(r, vec![0.5, 1.0, 1.25, 1.0]);
    }

    #[test]
    fn validate_argvals_rejects_bad_grids() {
        assert!(validate_argvals(&unit_grid(5), 5).is_ok());
        assert!(validate_argvals(&unit_grid(5), 6).is_err());
        assert!(validate_argvals(&[0.0, f64::NAN, 1.0], 3).is_err());
        assert!(validate_argvals(&[0.0, 1.0, f64::INFINITY], 3).is_err());
        assert!(validate_argvals(&[0.0, 0.5, 0.5], 3).is_err());
        assert!(validate_argvals(&[1.0, 0.5, 0.0], 3).is_err());
    }

    #[test]
    fn even_grid_accepts_rounding_and_calendar_months() {
        let rounded: Vec<f64> = (0..200)
            .map(|i| (f64::from(i) / 7.0 * 100.0).round() / 100.0)
            .collect();
        validate_even_grid(&rounded, 200).unwrap();
        let days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        // 20 years with leap days, from every starting month
        for first in 0..12 {
            let mut t = vec![0.0];
            for i in first..first + 240 {
                let leap = i % 12 == 1 && (i / 12) % 4 == 3;
                t.push(t[t.len() - 1] + f64::from(days[i % 12] + i32::from(leap)));
            }
            validate_even_grid(&t, t.len()).unwrap();
        }
    }

    #[test]
    fn even_grid_rejects_gaps_and_clustered_points() {
        let gap: Vec<f64> = (0..200).filter(|&i| i != 70).map(f64::from).collect();
        let curved: Vec<f64> = (0..50).map(|i| f64::from(i).powf(1.2)).collect();
        for t in [gap, curved] {
            assert!(validate_even_grid(&t, t.len()).is_err());
        }
    }
}
