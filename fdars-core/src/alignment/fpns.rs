//! Horizontal Functional Principal Nested Spheres (FPNS).
//!
//! Decomposes the phase variability of aligned curves one direction at a time: find the direction of
//! largest variance on the Hilbert sphere of `ψ = √γ'`, remove it, continue on the great subsphere
//! that is left.
//!
//! # Inner product and scale
//!
//! Direction, length, scores and removal use one inner product, the one of
//! [`horiz_fpca`](crate::elastic_fpca::horiz_fpca): the sum over the grid points, `Σ_j u_j v_j`, on an
//! even grid and `Σ_j w_j u_j v_j` on an uneven one, with `w_j` the width of the cell of point `j`
//! relative to the mean spacing. Components have length 1 in it, `Σ_j w_j e_j² = 1`, and a score is
//! `Σ_j w_j v_j e_j`. For a component of (nearly) unit L2 length and a score in radians, multiply
//! the component by `√(m − 1)` and divide the score by it.
//!
//! # What is exact
//!
//! The shooting vectors at the Karcher mean sum to 0. Without their part along the component they
//! still do, so the mean stays the Karcher mean of the projected data and the next shooting vectors
//! are the old ones without this part. Up to rounding and the tolerance of the iterations
//! (`1e-8` for the mean),
//!
//! * components are orthogonal,
//! * no variance is left along a removed component,
//! * all `subsphere_means` are equal,
//! * the variances decrease, and components, variances and scores are those of `horiz_fpca`, up to the
//!   sign of a component.
//!
//! The power iteration stops when a step turns the direction by less than about `1e-5`. Two directions
//! with nearly the same variance can therefore be mixed, and the second variance can exceed the first
//! by the small difference between them. Orthogonality is not affected.
//!
//! # Difference from Principal Nested Spheres
//!
//! This is an approximation in the tangent space, not the method of Jung, Dryden and Marron (2012,
//! *Biometrika* 99:551-568; `fastpns` in fdasrsf). Principal Nested Spheres
//!
//! * goes from the full sphere down and removes the direction with the *least* variance first; here
//!   the direction with the most variance is removed first,
//! * fits subspheres of any radius ("small spheres"), which follow curved variation; here every
//!   subsphere is a great sphere through the mean,
//! * moves each point to the subsphere along the shortest path, and its score is the signed length of
//!   this path; here a coordinate is removed in the tangent space at the mean, and it is the score.

use super::checks::check_alignment_grid;
use crate::elastic_fpca::{sphere_karcher_mean, warps_to_normalized_psi};
use crate::error::FdarError;
use crate::grid::{scale_columns, uneven_cell_widths, weighted_point_sum};
use crate::linalg::check_finite_input;
use crate::matrix::FdMatrix;
use crate::warp_grid::WarpGrid;
use crate::warping::{exp_map_sphere, inv_exp_map_sphere, l2_norm_l2};

use super::KarcherMeanResult;

// ─── Types ──────────────────────────────────────────────────────────────────

/// Result of horizontal Functional Principal Nested Spheres (FPNS) analysis.
///
/// The scale is that of [`HorizFpcaResult`](crate::elastic_fpca::HorizFpcaResult); see [`horiz_fpns`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FpnsResult {
    /// Principal direction components (ncomp x m_psi), orthogonal and with `Σ_j w_j e_j² = 1`
    /// (`w_j = 1` on an even grid).
    pub components: FdMatrix,
    /// Scores for each observation and component (n x ncomp): `Σ_j w_j v_ij e_j`.
    pub scores: FdMatrix,
    /// Explained variance for each component: sum of the squared scores over `n - 1`.
    pub explained_variance: Vec<f64>,
    /// Karcher mean on the subsphere at each level (ncomp vectors of length m_psi).
    pub subsphere_means: Vec<Vec<f64>>,
}

// ─── Power Iteration ────────────────────────────────────────────────────────

/// Perform one power-iteration step: compute `V^T (V u)` and normalize.
///
/// Returns `(u_new, converged)` where `converged` indicates `|1 - |u·u_new|| < tol`.
#[inline]
fn power_iteration_step(mat: &FdMatrix, u: &[f64], n: usize, p: usize) -> (Vec<f64>, bool) {
    // Compute w = V u (length n)
    let mut w = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..p {
            s += mat[(i, j)] * u[j];
        }
        w[i] = s;
    }

    // Compute u_new = V^T w (length p)
    let mut u_new = vec![0.0; p];
    for j in 0..p {
        let mut s = 0.0;
        for i in 0..n {
            s += mat[(i, j)] * w[i];
        }
        u_new[j] = s;
    }

    // Normalize
    let new_norm = u_new.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if new_norm < 1e-15 {
        return (u.to_vec(), true);
    }
    for v in &mut u_new {
        *v /= new_norm;
    }

    // Check convergence: |1 - |u . u_new|| < tol
    let dot: f64 = u.iter().zip(u_new.iter()).map(|(&a, &b)| a * b).sum();
    let converged = (1.0 - dot.abs()) < 1e-10;
    (u_new, converged)
}

/// Power iteration from `start` (length p): `u <- V^T (V u) / ||...||`.
fn power_iteration(mat: &FdMatrix, start: Vec<f64>, n: usize, p: usize) -> Vec<f64> {
    let mut u = start;

    // Normalize initial vector
    let norm = u.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-15);
    for v in &mut u {
        *v /= norm;
    }

    for _ in 0..200 {
        let (u_new, converged) = power_iteration_step(mat, &u, n, p);
        u = u_new;
        if converged {
            break;
        }
    }

    u
}

/// `||V u||²`: sum of squares of the rows of `mat` along `u`.
fn sum_of_squares_along(mat: &FdMatrix, u: &[f64]) -> f64 {
    (0..mat.nrows())
        .map(|i| weighted_point_sum(u.len(), None, |j| mat[(i, j)] * u[j]).powi(2))
        .sum()
}

/// Longest row of `mat` after its part along the unit vector `u` is removed.
fn longest_remainder(mat: &FdMatrix, u: &[f64]) -> Vec<f64> {
    let mut longest = (vec![0.0; u.len()], 0.0);
    for mut row in mat.iter_rows() {
        let along: f64 = row.iter().zip(u).map(|(r, u)| r * u).sum();
        row.iter_mut().zip(u).for_each(|(r, u)| *r -= along * u);
        let length: f64 = row.iter().map(|r| r * r).sum();
        if length > longest.1 {
            longest = (row, length);
        }
    }
    longest.0
}

/// Find the top right singular vector of an (n x p) matrix via power iteration.
///
/// Computes the top eigenvector of V^T V without forming the full matrix.
/// Returns the unit vector (length p).
///
/// The iteration starts at the first row. If that row has (nearly) no part along the top vector, for
/// example because the first curve is at the mean, it stops at a lesser one. A second run from
/// the longest row orthogonal to the result detects this; otherwise the first result is returned.
fn top_singular_vector(mat: &FdMatrix, n: usize, p: usize) -> Vec<f64> {
    let first = power_iteration(mat, mat.row(0), n, p);
    let second = power_iteration(mat, longest_remainder(mat, &first), n, p);
    if sum_of_squares_along(mat, &second) > (1.0 + 1e-6) * sum_of_squares_along(mat, &first) {
        second
    } else {
        first
    }
}

// ─── FPNS Subsphere Projection ───────────────────────────────────────────────

/// Project all current psis onto the subsphere by removing the component along `e_k`,
/// then recompute the Karcher mean on the projected subsphere.
///
/// Returns `(new_psis, new_mu)`.
fn project_to_subsphere(
    shooting: &FdMatrix,
    score_vec: &[f64],
    e_k: &[f64],
    mu: &[f64],
    time: &[f64],
    n: usize,
    m: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut new_psis = Vec::with_capacity(n);
    for i in 0..n {
        let v_i: Vec<f64> = (0..m).map(|j| shooting[(i, j)]).collect();
        // Remove component along e_k: v_perp = v_i - <v_i, e_k> * e_k. The scores are taken in the
        // inner product in which e_k has length 1.
        let s = score_vec[i];
        let v_perp: Vec<f64> = v_i
            .iter()
            .zip(e_k.iter())
            .map(|(&v, &e)| v - s * e)
            .collect();
        // Map back to sphere from current mean
        let psi_new = exp_map_sphere(mu, &v_perp, time);
        new_psis.push(psi_new);
    }

    // Compute new Karcher mean on the subsphere
    let mut new_mu = sphere_karcher_mean(&new_psis, time, 50);
    // Normalize mu to unit sphere
    let mu_norm = l2_norm_l2(&new_mu, time);
    if mu_norm > 1e-10 {
        for v in &mut new_mu {
            *v /= mu_norm;
        }
    }

    (new_psis, new_mu)
}

// ─── Horizontal FPNS ────────────────────────────────────────────────────────

/// Perform horizontal Functional Principal Nested Spheres (FPNS) analysis.
///
/// Decomposes phase variability into nested principal directions on the
/// Hilbert sphere. Each component captures the dominant mode of variation
/// on the current subsphere, after which data is projected to a lower-dimensional
/// subsphere for subsequent components.
///
/// The components are orthogonal and nothing is left along one that was removed. Direction, length,
/// scores and removal use the inner product of [`horiz_fpca`](crate::elastic_fpca::horiz_fpca): the
/// sum over grid points. Because the removal happens in the tangent space at the Karcher mean, which it
/// does not move, components, scores and variances also equal those of `horiz_fpca` up to sign,
/// rounding and the tolerance of the iterations.
///
/// This is not the backward method of Jung, Dryden and Marron (2012), which removes the direction with the
/// least variance first and can fit small spheres; use `horiz_fpns` as a sequential phase FPCA.
///
/// If no variation is left, the variances of the remaining components are 0 up to rounding, and the
/// components have no meaning.
///
/// # Arguments
/// * `karcher` — Pre-computed Karcher mean result (with gammas)
/// * `argvals` — Evaluation points (length m)
/// * `ncomp` — Number of principal nested sphere components to extract
///
/// On an uneven grid each point counts with the width of its cell relative to the mean spacing.
///
/// # Errors
/// Returns `FdarError` if inputs are invalid.
/// Returns [`FdarError::InvalidParameter`] if a value is NaN or infinite or `argvals` is not strictly
/// increasing.
#[must_use = "expensive computation whose result should not be discarded"]
pub fn horiz_fpns(
    karcher: &KarcherMeanResult,
    argvals: &[f64],
    ncomp: usize,
) -> Result<FpnsResult, FdarError> {
    let (n, m) = karcher.gammas.shape();
    if n < 2 || m < 2 || ncomp < 1 || argvals.len() != m {
        return Err(FdarError::InvalidDimension {
            parameter: "gammas/argvals/ncomp",
            expected: "n >= 2, m >= 2, ncomp >= 1, argvals.len() == m".to_string(),
            actual: format!(
                "n={n}, m={m}, ncomp={ncomp}, argvals.len()={}",
                argvals.len()
            ),
        });
    }
    check_alignment_grid(argvals, m)?;
    check_finite_input(karcher.gammas.as_slice(), "karcher.gammas")?;
    let ncomp = ncomp.min(n - 1).min(m);

    let time = WarpGrid::new(argvals).time;
    let widths = uneven_cell_widths(argvals);
    let sqrt_widths: Option<Vec<f64>> =
        (widths.as_ref()).map(|w| w.iter().map(|w| w.sqrt()).collect());

    // Step 1: Convert warps to psi on Hilbert sphere
    let psis = warps_to_normalized_psi(&karcher.gammas, argvals);

    // Step 2: Compute Karcher mean on sphere
    let mut mu = sphere_karcher_mean(&psis, &time, 50);

    // Working copy of psis that will be projected at each level
    let mut current_psis = psis;

    let mut components = FdMatrix::zeros(ncomp, m);
    let mut scores = FdMatrix::zeros(n, ncomp);
    let mut explained_variance = Vec::with_capacity(ncomp);
    let mut subsphere_means = Vec::with_capacity(ncomp);

    for k in 0..ncomp {
        // Step 3: Compute shooting vectors from current mean
        let mut shooting = FdMatrix::zeros(n, m);
        for i in 0..n {
            let v = inv_exp_map_sphere(&mu, &current_psis[i], &time);
            for j in 0..m {
                shooting[(i, j)] = v[j];
            }
        }

        // Step 4a: Find principal direction via power iteration on shooting vectors
        let e_k = match &sqrt_widths {
            None => top_singular_vector(&shooting, n, m),
            Some(w) => {
                let mut weighted = shooting.clone();
                scale_columns(&mut weighted, w);
                let e = top_singular_vector(&weighted, n, m);
                e.iter().zip(w).map(|(e, w)| e / w).collect()
            }
        };

        // Store component
        for j in 0..m {
            components[(k, j)] = e_k[j];
        }

        // Step 4d: Compute scores: score_ik = <v_i, e_k>, in the inner product that found e_k
        let mut score_vec = vec![0.0; n];
        for i in 0..n {
            let s = weighted_point_sum(m, widths.as_deref(), |j| shooting[(i, j)] * e_k[j]);
            scores[(i, k)] = s;
            score_vec[i] = s;
        }

        // Step 4e: Explained variance
        let var_k = score_vec.iter().map(|s| s * s).sum::<f64>() / (n - 1) as f64;
        explained_variance.push(var_k);

        // Store subsphere mean
        subsphere_means.push(mu.clone());

        // Step 4f-j: Project onto subsphere (remove component along e_k)
        // Only needed if there are more components to extract
        if k + 1 < ncomp {
            let (new_psis, new_mu) =
                project_to_subsphere(&shooting, &score_vec, &e_k, &mu, &time, n, m);
            mu = new_mu;
            current_psis = new_psis;
        }
    }

    Ok(FpnsResult {
        components,
        scores,
        explained_variance,
        subsphere_means,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alignment::karcher_mean;
    use crate::matrix::FdMatrix;
    use std::f64::consts::PI;

    fn generate_test_data(n: usize, m: usize) -> (FdMatrix, Vec<f64>) {
        let t: Vec<f64> = (0..m).map(|j| j as f64 / (m - 1) as f64).collect();
        let mut data = FdMatrix::zeros(n, m);
        for i in 0..n {
            let shift = 0.1 * (i as f64 - n as f64 / 2.0);
            let scale = 1.0 + 0.2 * (i as f64 / n as f64);
            for j in 0..m {
                data[(i, j)] = scale * (2.0 * PI * (t[j] + shift)).sin();
            }
        }
        (data, t)
    }

    #[test]
    fn fpns_basic_dimensions() {
        let (data, t) = generate_test_data(15, 51);
        let km = karcher_mean(&data, &t, 10, 1e-4, 0.0);
        let ncomp = 3;
        let result = horiz_fpns(&km, &t, ncomp).expect("horiz_fpns should succeed");

        assert_eq!(result.scores.shape(), (15, ncomp));
        assert_eq!(result.components.shape(), (ncomp, 51));
        assert_eq!(result.explained_variance.len(), ncomp);
        assert_eq!(result.subsphere_means.len(), ncomp);
        for mean in &result.subsphere_means {
            assert_eq!(mean.len(), 51);
        }
    }

    #[test]
    fn fpns_variance_decreasing() {
        let (data, t) = generate_test_data(15, 51);
        let km = karcher_mean(&data, &t, 10, 1e-4, 0.0);
        let result = horiz_fpns(&km, &t, 3).expect("horiz_fpns should succeed");

        // Explained variances should be non-negative
        for ev in &result.explained_variance {
            assert!(
                *ev >= -1e-10,
                "Explained variance should be non-negative: {ev}"
            );
        }

        // Variance should be approximately decreasing
        // (Note: FPNS doesn't strictly guarantee this like PCA, but for well-behaved
        // data the first component should capture the most variance.)
        // We use a loose check here.
        if result.explained_variance.len() >= 2 {
            assert!(
                result.explained_variance[0] >= result.explained_variance[1] * 0.5,
                "First component should capture substantial variance: {} vs {}",
                result.explained_variance[0],
                result.explained_variance[1]
            );
        }
    }

    #[test]
    fn fpns_subsphere_means_on_sphere() {
        let (data, t) = generate_test_data(15, 51);
        let km = karcher_mean(&data, &t, 10, 1e-4, 0.0);
        let result = horiz_fpns(&km, &t, 3).expect("horiz_fpns should succeed");

        let time: Vec<f64> = (0..51).map(|i| i as f64 / 50.0).collect();

        for (k, mean) in result.subsphere_means.iter().enumerate() {
            let norm = l2_norm_l2(mean, &time);
            assert!(
                (norm - 1.0).abs() < 0.1,
                "Subsphere mean {k} should have approximately unit L2 norm, got {norm}"
            );
        }
    }

    #[test]
    fn fpns_ncomp_one_smoke() {
        let (data, t) = generate_test_data(15, 51);
        let km = karcher_mean(&data, &t, 10, 1e-4, 0.0);
        let result = horiz_fpns(&km, &t, 1).expect("horiz_fpns should succeed with ncomp=1");

        assert_eq!(result.scores.shape(), (15, 1));
        assert_eq!(result.components.shape(), (1, 51));
        assert_eq!(result.explained_variance.len(), 1);
        assert_eq!(result.subsphere_means.len(), 1);
        assert!(result.explained_variance[0] >= 0.0);
    }
}

#[cfg(test)]
mod definition_tests {
    use super::*;

    /// (GH #134)
    #[test]
    fn longest_row_without_its_part_along_a_vector() {
        // Remainders: (3.2, -2.4), (0, 0) and (-2.88, 2.16)
        let x = FdMatrix::from_column_major(vec![5.0, 3.0, 0.0, 0.0, 4.0, 6.0], 3, 2).unwrap();
        let rest = longest_remainder(&x, &[0.6, 0.8]);
        assert!(
            (rest[0] - 3.2).abs() < 1e-14 && (rest[1] + 2.4).abs() < 1e-14,
            "{rest:?}"
        );
        let sum = sum_of_squares_along(&x, &[0.6, 0.8]);
        assert!((sum - (9.0 + 25.0 + 4.8 * 4.8)).abs() < 1e-12, "{sum}");
    }

    /// The first row is orthogonal to the top vector (0.6, 0.8, 0), and the iteration stays there.
    #[test]
    fn top_vector_that_the_first_row_does_not_have() {
        let rows = [
            [0.0, 0.0, 1.0],
            [0.6, 0.8, 0.0],
            [-1.2, -1.6, 0.0],
            [0.08, -0.06, 0.0],
        ];
        let mut x = FdMatrix::zeros(4, 3);
        for (i, row) in rows.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                x[(i, j)] = *v;
            }
        }
        let u = top_singular_vector(&x, 4, 3);
        let sign = u[0].signum();
        for (a, b) in u.iter().zip([0.6, 0.8, 0.0]) {
            assert!((a * sign - b).abs() < 1e-9, "{u:?}");
        }
    }
}
