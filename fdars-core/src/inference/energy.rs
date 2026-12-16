//! k-sample energy-distance test of equal distributions on a distance matrix.
//!
//! Implements the Székely–Rizzo (2004) energy (E) statistic computed from
//! pairwise distances, with the semantics of R `energy::eqdist.etest(d, sizes,
//! distance = TRUE)`:
//!
//! ```text
//! M_gh = (1 / (n_g n_h)) Σ_{i∈g, j∈h} d_ij            (V-statistic means, M_gg incl. zero diagonal)
//! e(g, h) = n_g n_h / (n_g + n_h) · (2 M_gh − M_gg − M_hh)
//! E = Σ_{g<h} e(g, h)
//! ```
//!
//! `e(g, h)` is the "cluster" e-distance of `energy::edist(method = "cluster")`.
//! For distances of negative type (e.g. Euclidean, or the sphere geodesic) every
//! `e(g, h) ≥ 0` with equality iff the two distributions coincide, so the test
//! is consistent against **all** alternatives (location, scale, shape) — unlike
//! PERMANOVA, which targets location.
//!
//! The p-value is `(1 + #{E* ≥ E·(1 − √ε)}) / (1 + n_perm)`. R `energy` counts
//! only strictly larger replicates (`E* > E`); the `≥` count (with vegan's
//! `√ε` tie tolerance, applied relative to `E`) is the standard valid
//! permutation p-value and differs only on exact ties.

use super::permanova::{
    contiguous_labels, permutation_p, validate_distance_matrix, validate_strata, PERMANOVA_TIE_EPS,
};
use crate::error::FdarError;
use crate::matrix::FdMatrix;

/// Result of a k-sample energy-distance test.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct EnergyTestResult {
    /// Energy statistic `E = Σ_{g<h} e(g, h)` (`energy::eqdist.etest` statistic).
    pub statistic: f64,
    /// Permutation p-value; `1.0` when `n_perm = 0`.
    pub p_value: f64,
    /// `k × k` matrix of pairwise e-distances `e(g, h)` (zero diagonal), the
    /// `energy::edist(method = "cluster")` values; group order = increasing label.
    pub pairwise: FdMatrix,
    /// Number of observations per group (increasing label order).
    pub group_sizes: Vec<usize>,
    /// Number of permutations used.
    pub n_perm: usize,
}

/// Upper-triangle distances `d_ij`, `i < j`, row-major.
pub(crate) struct UpperDistances {
    n: usize,
    upper: Vec<f64>,
}

impl UpperDistances {
    pub(crate) fn new(dist: &FdMatrix) -> Self {
        let n = dist.nrows();
        let mut upper = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                upper.push(dist[(i, j)]);
            }
        }
        Self { n, upper }
    }

    /// `k × k` matrix (row-major, symmetric) of distance sums between groups;
    /// the diagonal holds the within-group sum over unordered pairs.
    fn group_sums(&self, ids: &[usize], k: usize) -> Vec<f64> {
        let mut sums = vec![0.0; k * k];
        let mut idx = 0;
        for i in 0..self.n {
            let gi = ids[i];
            for &gj in &ids[(i + 1)..] {
                let (a, b) = if gi <= gj { (gi, gj) } else { (gj, gi) };
                sums[a * k + b] += self.upper[idx];
                idx += 1;
            }
        }
        sums
    }

    /// `(E, pairwise e-distances row-major k × k)` for contiguous ids.
    pub(crate) fn energy(&self, ids: &[usize], k: usize, sizes: &[usize]) -> (f64, Vec<f64>) {
        let sums = self.group_sums(ids, k);
        let within: Vec<f64> = (0..k)
            .map(|g| {
                let ng = sizes[g] as f64;
                2.0 * sums[g * k + g] / (ng * ng)
            })
            .collect();
        let mut pair = vec![0.0; k * k];
        let mut total = 0.0;
        for g in 0..k {
            for h in (g + 1)..k {
                let (ng, nh) = (sizes[g] as f64, sizes[h] as f64);
                let m_gh = sums[g * k + h] / (ng * nh);
                let e = ng * nh / (ng + nh) * (2.0 * m_gh - within[g] - within[h]);
                pair[g * k + h] = e;
                pair[h * k + g] = e;
                total += e;
            }
        }
        (total, pair)
    }

    /// Full energy test with optional blocked permutations.
    pub(crate) fn test_blocked(
        &self,
        ids: &[usize],
        k: usize,
        blocks: Option<&[Vec<usize>]>,
        n_perm: usize,
        seed: u64,
    ) -> EnergyTestResult {
        let mut sizes = vec![0usize; k];
        for &g in ids {
            sizes[g] += 1;
        }
        let (e_obs, pair) = self.energy(ids, k, &sizes);
        let p_value = permutation_p(
            e_obs - PERMANOVA_TIE_EPS * e_obs.abs(),
            self.n,
            blocks,
            n_perm,
            seed,
            |perm_idx: &[usize]| -> f64 {
                let perm_ids: Vec<usize> = perm_idx.iter().map(|&i| ids[i]).collect();
                self.energy(&perm_ids, k, &sizes).0
            },
        );
        let mut pairwise = FdMatrix::zeros(k, k);
        for g in 0..k {
            for h in 0..k {
                pairwise[(g, h)] = pair[g * k + h];
            }
        }
        EnergyTestResult {
            statistic: e_obs,
            p_value,
            pairwise,
            group_sizes: sizes,
            n_perm,
        }
    }
}

/// Validate labels for the energy test (length, at least two groups).
pub(crate) fn validate_energy_labels(
    labels: &[usize],
    n: usize,
) -> Result<(Vec<usize>, usize), FdarError> {
    if labels.len() != n {
        return Err(FdarError::InvalidDimension {
            parameter: "labels",
            expected: format!("{n} labels (one per observation)"),
            actual: format!("{} labels", labels.len()),
        });
    }
    let (ids, k) = contiguous_labels(labels);
    if k < 2 {
        return Err(FdarError::InvalidParameter {
            parameter: "labels",
            message: format!("need at least 2 distinct groups, got {k}"),
        });
    }
    Ok((ids, k))
}

/// k-sample energy-distance test of equal distributions (Székely & Rizzo 2004)
/// on a distance matrix.
///
/// Tests H0: "all groups come from the same distribution" with the E statistic
/// of R `energy::eqdist.etest(d, sizes, distance = TRUE)` and a seeded
/// label-permutation p-value. The pairwise e-distances between groups (R
/// `energy::edist(method = "cluster")`) are returned as well. With
/// `strata = Some(s)`, labels are permuted only within strata (blocked
/// permutations, see [`super::permanova_stratified`]).
///
/// The energy test is consistent against every alternative when `dist` is of
/// negative type (Euclidean distances, the Fisher–Rao sphere geodesic, any
/// `L²` distance); for other metrics it remains an exact permutation test of
/// exchangeability but may lose power against some alternatives.
///
/// Permutation `k` reseeds `StdRng` at `seed + k`; results are deterministic and
/// identical with or without the `parallel` feature.
///
/// # Arguments
/// * `dist` — Symmetric `N × N` distance matrix with zero diagonal.
/// * `labels` — Group label per observation (any `usize` values, at least 2 groups).
/// * `strata` — Optional stratum label per observation for blocked permutations.
/// * `n_perm` — Number of permutations (`0` skips them; p-value `1.0`).
/// * `seed` — Base RNG seed.
///
/// # Errors
/// [`FdarError::InvalidDimension`] for a non-square matrix or a `labels` /
/// `strata` length mismatch; [`FdarError::InvalidParameter`] for a
/// non-symmetric / negative / non-finite matrix, a non-zero diagonal or fewer
/// than two groups.
///
/// # Examples
///
/// ```
/// use fdars_core::inference::energy_test;
/// use fdars_core::FdMatrix;
///
/// // Same mean, different spread: {−1, 0, 1, −1, 0, 1} vs {−4, 0, 4, −4, 0, 4}.
/// let x: [f64; 12] = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -4.0, 0.0, 4.0, -4.0, 0.0, 4.0];
/// let mut d = FdMatrix::zeros(12, 12);
/// for i in 0..12 {
///     for j in 0..12 {
///         d[(i, j)] = (x[i] - x[j]).abs();
///     }
/// }
/// let labels: Vec<usize> = (0..12).map(|i| usize::from(i >= 6)).collect();
/// let res = energy_test(&d, &labels, None, 499, 1).unwrap();
/// assert!(res.statistic > 0.0);
/// assert_eq!(res.pairwise[(0, 1)], res.statistic); // two groups: E = e(0, 1)
/// ```
#[must_use = "returns the energy test result; examine the statistic and p-value"]
pub fn energy_test(
    dist: &FdMatrix,
    labels: &[usize],
    strata: Option<&[usize]>,
    n_perm: usize,
    seed: u64,
) -> Result<EnergyTestResult, FdarError> {
    validate_distance_matrix(dist)?;
    let n = dist.nrows();
    let (ids, k) = validate_energy_labels(labels, n)?;
    let blocks = strata.map(|s| validate_strata(s, n)).transpose()?;
    Ok(UpperDistances::new(dist).test_blocked(&ids, k, blocks.as_deref(), n_perm, seed))
}
