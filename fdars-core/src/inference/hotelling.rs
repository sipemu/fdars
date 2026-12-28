//! FPC-basis Hotelling-T² two-sample mean test.
//!
//! [`two_sample_mean_test`] projects both samples onto a shared FPC basis
//! (fitted on the pooled data via [`crate::regression::fdata_to_pc`]) and
//! applies Hotelling's two-sample test to the scores: the difference of the
//! two group score-means relative to the covariance within the groups, with
//! the p-value of the F distribution.

use super::dist::f_sf;
use super::TestResult;
use crate::error::FdarError;
use crate::linalg::small_unit;
use crate::matrix::FdMatrix;
use crate::regression::fdata_to_pc;

/// Mean score vector (length ncomp) over the rows of a score matrix.
fn mean_scores(scores: &FdMatrix) -> Vec<f64> {
    let (n, ncomp) = scores.shape();
    let mut mean = vec![0.0; ncomp];
    for k in 0..ncomp {
        let mut s = 0.0;
        for i in 0..n {
            s += scores[(i, k)];
        }
        mean[k] = s / n as f64;
    }
    mean
}

/// Largest variance of a component that can be a rounding error. Such components are left out.
///
/// The errors of the scores grow with the largest component and with the level of the curves.
fn eigenvalue_floor(singular_values: &[f64], pooled: &FdMatrix, weights: &[f64]) -> f64 {
    let dof = pooled.nrows() as f64 - 1.0;
    let largest = singular_values.iter().copied().fold(0.0, f64::max).powi(2) / dof;
    let mut raw = 0.0;
    for (j, w) in weights.iter().enumerate() {
        raw += w * pooled.column(j).iter().map(|v| v * v).sum::<f64>();
    }
    let unit = small_unit(largest).max(largest);
    (1e-15 * unit).max(1e-24 * raw / dof)
}

/// The rows of `a`, then those of `b`.
fn stack_rows(a: &FdMatrix, b: &FdMatrix) -> FdMatrix {
    let mut stacked = FdMatrix::zeros(a.nrows() + b.nrows(), a.ncols());
    for j in 0..a.ncols() {
        let (first, second) = stacked.column_mut(j).split_at_mut(a.nrows());
        first.copy_from_slice(a.column(j));
        second.copy_from_slice(b.column(j));
    }
    stacked
}

/// Numbers of the components whose variance is more than a rounding error.
fn components_with_variance(
    singular_values: &[f64],
    pooled: &FdMatrix,
    weights: &[f64],
) -> Vec<usize> {
    let floor = eigenvalue_floor(singular_values, pooled, weights);
    let dof = pooled.nrows() as f64 - 1.0;
    (0..singular_values.len())
        .filter(|&k| singular_values[k].powi(2) / dof > floor)
        .collect()
}

/// Share of the difference `d` of the mean scores in the sums of squares of the pooled scores: `c d' T⁻¹ d` with
/// `c = n_a n_b / n` and the diagonal matrix `T` of the squared singular values.
fn share_of_means(
    mean_a: &[f64],
    mean_b: &[f64],
    c: f64,
    used: &[usize],
    singular_values: &[f64],
) -> f64 {
    let term = |&k: &usize| (c.sqrt() * (mean_a[k] - mean_b[k]) / singular_values[k]).powi(2);
    used.iter().map(term).sum()
}

/// Functional two-sample mean-equality test: Hotelling's T² test on a shared FPC basis.
///
/// Both samples are projected onto a common FPC basis fitted on the pooled data. With the difference `d` of the
/// mean scores of the groups and the covariance matrix `S` of the scores within the groups (divisor `n − 2` with
/// `n = n_a + n_b`), the statistic is
///
/// ```text
/// T² = n_a n_b / n · d' S⁻¹ d,      (n − p − 1) / ((n − 2) p) · T² ~ F(p, n − p − 1)
/// ```
///
/// for `p` components. This is `manova` in R for the scores, and the pooled two-sample t-test for `p = 1`. The basis
/// contains the difference of the means, so a difference in a direction without variance within the groups is
/// found, too. It depends only on the pooled curves, so for Gaussian curves with the same covariance in both groups the
/// p-value is exact for every sample size. With many curves T² is about χ²(`p`), as in chapter 5 of Horváth and
/// Kokoszka (2012), *Inference for Functional Data with Applications*.
///
/// Components without variance, up to rounding errors, are left out and do not count in `p`. If no curve differs from
/// the mean of its group but the means differ, the statistic is infinite, or very large because of rounding errors.
///
/// # Arguments
/// * `data_a` - First sample (`n_a x m`).
/// * `data_b` - Second sample (`n_b x m`).
/// * `argvals` - Evaluation points (length `m`).
/// * `ncomp` - Number of FPC components for the shared basis, at most `n_a + n_b − 2`.
///
/// Returns a [`TestResult`] with `n_perm = 0` (non-permutation path).
///
/// # Errors
///
/// Returns [`FdarError::InvalidDimension`] if the two samples have unequal or
/// zero column counts, if `argvals.len()` does not match the column count, or
/// if either sample has fewer than 2 rows. Returns
/// [`FdarError::InvalidParameter`] if `ncomp < 1`, or if more than `n_a + n_b − 2` components with variance are
/// used: the covariance within the groups is then singular. Propagates errors from [`fdata_to_pc`].
///
/// # Examples
///
/// ```
/// use fdars_core::inference::two_sample_mean_test;
/// use fdars_core::FdMatrix;
/// use std::f64::consts::TAU;
///
/// // Two groups of 10 curves around sin(2 pi t) and sin(2 pi t) + 2.
/// let t: Vec<f64> = (0..31).map(|j| j as f64 / 30.0).collect();
/// let mut data = FdMatrix::zeros(20, 31);
/// for i in 0..20 {
///     let (a, b) = (0.3 * (1.7 * i as f64).sin(), 0.3 * (2.9 * i as f64).cos());
///     for j in 0..31 {
///         let level = if i < 10 { 0.0 } else { 2.0 };
///         data[(i, j)] = level + a + (1.0 + b) * (TAU * t[j]).sin();
///     }
/// }
/// let first: Vec<usize> = (0..10).collect();
/// let second: Vec<usize> = (10..20).collect();
/// let (a, b) = (data.select_rows(&first), data.select_rows(&second));
/// assert!(two_sample_mean_test(&a, &b, &t, 2).unwrap().p_value < 1e-3);
/// // Two halves of one group.
/// let (a, b) = (data.select_rows(&first[..5]), data.select_rows(&first[5..]));
/// assert!(two_sample_mean_test(&a, &b, &t, 2).unwrap().p_value > 0.05);
/// ```
pub fn two_sample_mean_test(
    data_a: &FdMatrix,
    data_b: &FdMatrix,
    argvals: &[f64],
    ncomp: usize,
) -> Result<TestResult, FdarError> {
    let (n_a, m_a) = data_a.shape();
    let (n_b, m_b) = data_b.shape();
    if m_a == 0 || m_b == 0 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 1 column (grid points)".to_string(),
            actual: format!("data_a has {m_a} columns, data_b has {m_b} columns"),
        });
    }
    if m_a != m_b {
        return Err(FdarError::InvalidDimension {
            parameter: "data_b",
            expected: format!("{m_a} columns (matching data_a)"),
            actual: format!("{m_b} columns"),
        });
    }
    if argvals.len() != m_a {
        return Err(FdarError::InvalidDimension {
            parameter: "argvals",
            expected: format!("{m_a} elements (matching data columns)"),
            actual: format!("{} elements", argvals.len()),
        });
    }
    if n_a < 2 || n_b < 2 {
        return Err(FdarError::InvalidDimension {
            parameter: "data",
            expected: "at least 2 rows per sample".to_string(),
            actual: format!("data_a has {n_a} rows, data_b has {n_b} rows"),
        });
    }
    if ncomp < 1 {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: format!("ncomp must be >= 1, got {ncomp}"),
        });
    }

    // Pool the two samples (data_a rows first, then data_b rows).
    let n_pooled = n_a + n_b;
    let pooled = stack_rows(data_a, data_b);
    let c = (n_a as f64) * (n_b as f64) / (n_pooled as f64);

    // Fit a shared FPC basis on the pooled data.
    let fpca = fdata_to_pc(&pooled, ncomp, argvals)?;
    // The pooled scores of different components are uncorrelated.
    let used = components_with_variance(&fpca.singular_values, &pooled, &fpca.weights);
    let p = used.len();
    if p == 0 {
        return Ok(TestResult {
            statistic: 0.0,
            p_value: 1.0,
            n_perm: 0,
        });
    }
    if p + 2 > n_pooled {
        return Err(FdarError::InvalidParameter {
            parameter: "ncomp",
            message: format!(
                "{n_pooled} curves allow at most {} components, got {p}",
                n_pooled - 2
            ),
        });
    }

    // Express both samples in the shared coordinate system.
    let mean_a = mean_scores(&fpca.project(data_a)?);
    let mean_b = mean_scores(&fpca.project(data_b)?);

    // Within the groups the sums of squares and products are T - c d d', so that
    // c d' (T - c d d')^-1 d = share / (1 - share).
    let share = share_of_means(&mean_a, &mean_b, c, &used, &fpca.singular_values);
    let ratio = share / (1.0 - share).max(0.0);
    let df_within = (n_pooled - p - 1) as f64;
    Ok(TestResult {
        statistic: (n_pooled - 2) as f64 * ratio,
        p_value: f_sf(ratio * df_within / p as f64, p as f64, df_within),
        n_perm: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::super::dist::chi_square_sf;
    use super::*;
    use crate::test_helpers::uniform_grid;

    fn make_sample(n: usize, argvals: &[f64], shift: f64, seed: u64) -> FdMatrix {
        let m = argvals.len();
        let mut mat = FdMatrix::zeros(n, m);
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        for i in 0..n {
            for (j, &t) in argvals.iter().enumerate() {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let noise = ((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0;
                mat[(i, j)] = (2.0 * std::f64::consts::PI * t).sin() + 0.2 * noise + shift;
            }
        }
        mat
    }

    #[test]
    fn chi_square_sf_sane() {
        // χ²(1): P(X > 3.841) ≈ 0.05; P(X > 0) = 1.
        assert!((chi_square_sf(3.8415, 1) - 0.05).abs() < 1e-3);
        assert!((chi_square_sf(0.0, 3) - 1.0).abs() < 1e-12);
        // χ²(2): P(X > 5.991) ≈ 0.05.
        assert!((chi_square_sf(5.9915, 2) - 0.05).abs() < 1e-3);
        // Monotone decreasing.
        assert!(chi_square_sf(1.0, 3) > chi_square_sf(5.0, 3));
    }

    #[test]
    fn mean_test_differ_rejects() {
        let argvals = uniform_grid(30);
        let a = make_sample(30, &argvals, 0.0, 101);
        let b = make_sample(30, &argvals, 2.0, 102); // clearly different mean
        let res = two_sample_mean_test(&a, &b, &argvals, 3).unwrap();
        assert!(
            res.p_value < 0.05,
            "differing means should reject, got p={}",
            res.p_value
        );
    }

    #[test]
    fn mean_test_coincide_fails_to_reject() {
        let argvals = uniform_grid(30);
        let a = make_sample(30, &argvals, 0.0, 201);
        let b = make_sample(30, &argvals, 0.0, 202); // same generator
        let res = two_sample_mean_test(&a, &b, &argvals, 3).unwrap();
        assert!(
            res.p_value > 0.05,
            "coinciding means should not reject, got p={}",
            res.p_value
        );
    }

    #[test]
    fn mean_test_invalid_input() {
        let argvals = uniform_grid(20);
        let a = make_sample(10, &argvals, 0.0, 5);
        // ncomp = 0 rejected.
        let b = make_sample(10, &argvals, 0.0, 6);
        assert!(matches!(
            two_sample_mean_test(&a, &b, &argvals, 0),
            Err(FdarError::InvalidParameter { .. })
        ));
        // Mismatched columns.
        let argvals_b = uniform_grid(15);
        let b2 = make_sample(10, &argvals_b, 0.0, 7);
        assert!(matches!(
            two_sample_mean_test(&a, &b2, &argvals, 3),
            Err(FdarError::InvalidDimension { .. })
        ));
        // Too few rows.
        let a_small = make_sample(1, &argvals, 0.0, 8);
        assert!(matches!(
            two_sample_mean_test(&a_small, &b, &argvals, 3),
            Err(FdarError::InvalidDimension { .. })
        ));
    }
}
