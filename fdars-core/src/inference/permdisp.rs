//! PERMDISP: permutation test of homogeneity of multivariate dispersions.
//!
//! Anderson's (2006) distance-based test for differences in **dispersion**
//! between groups, with the semantics of R `vegan::betadisper(d, g, type =
//! "centroid")` followed by `vegan::permutest()`:
//!
//! 1. embed the observations by principal coordinates (PCoA) of `d`, keeping
//!    the axes of negative eigenvalues as imaginary axes (pseudo-Euclidean
//!    embedding);
//! 2. `zᵢ` = distance of observation `i` to the centroid of its group in that
//!    embedding (real-axis squared distance minus imaginary-axis squared
//!    distance; negative values are set to 0 as in vegan);
//! 3. one-way ANOVA F statistic of the `zᵢ` on the groups;
//! 4. permutation p-value obtained by permuting the residuals `zᵢ − z̄_{g(i)}`
//!    of the group model (vegan's scheme), `(1 + #{F* ≥ F − √ε}) / (1 + n_perm)`.
//!
//! The centroid distance has a closed form in the distances, so no
//! eigendecomposition is needed:
//!
//! ```text
//! zᵢ² = (1/n_g) Σ_{j∈g} d²_ij − (1/(2 n_g²)) Σ_{j,l∈g} d²_jl,    g = g(i)
//! ```
//!
//! (vegan drops eigen-axes with `|λ| ≤ √ε · max(1, λ₁)`, which changes `zᵢ` by at
//! most that relative amount.)
//!
//! [`permdisp_with`] with [`PermdispType::Median`] uses the group **spatial
//! median** instead (vegan's default `type = "median"`), which requires the
//! explicit PCoA embedding (see `permdisp_median.rs`).
//!
//! [`permdisp_with_config`] additionally offers vegan's small-sample correction
//! `bias.adjust = TRUE` (`zᵢ · √(n_g/(n_g − 1))`) for both centre types.
//!
//! PERMDISP complements PERMANOVA: PERMANOVA is sensitive to both location and
//! dispersion differences, so a significant PERMANOVA with a non-significant
//! PERMDISP points to a location effect.

use super::dist::f_sf;
use super::permanova::{
    permutation_p, validate_distance_matrix, validate_group_labels, validate_strata,
    PERMANOVA_TIE_EPS,
};
use super::permdisp_median::median_distances;
use crate::error::FdarError;
use crate::matrix::FdMatrix;

/// Group centre used by PERMDISP (vegan `betadisper(type = )`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum PermdispType {
    /// Group centroid (mean) in the PCoA embedding — Anderson (2006),
    /// `type = "centroid"`. The default of [`permdisp`].
    #[default]
    Centroid,
    /// Group spatial median in the PCoA embedding — vegan's default
    /// `type = "median"`, more robust to outlying observations. As in vegan,
    /// the median is computed separately on the real (positive-eigenvalue)
    /// and imaginary (negative-eigenvalue) axes, each by BFGS minimisation of
    /// the sum of Euclidean distances from the coordinate-wise median (a port
    /// of R `optim(method = "BFGS")` with its default tolerances), so results
    /// agree with vegan rather than with a fully converged spatial median.
    Median,
}

/// Options of [`permdisp_with_config`] (vegan `betadisper(type = , bias.adjust = )`).
///
/// The default (`Centroid`, no bias adjustment) is exactly [`permdisp`].
///
/// # Examples
/// ```
/// use fdars_core::inference::{PermdispConfig, PermdispType};
///
/// let mut cfg = PermdispConfig::default();
/// cfg.kind = PermdispType::Median;
/// cfg.bias_adjust = true; // vegan betadisper(type = "median", bias.adjust = TRUE)
/// assert!(cfg.bias_adjust);
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct PermdispConfig {
    /// Group centre (default [`PermdispType::Centroid`]).
    pub kind: PermdispType,
    /// Small-sample bias correction of vegan `betadisper(bias.adjust = TRUE)`
    /// (Stier et al. 2013): every distance `zᵢ` is multiplied by
    /// `√(n_g / (n_g − 1))`, `n_g` = size of the observation's group, before
    /// the ANOVA and the residual permutations (as `permutest()` uses the
    /// adjusted distances). Requires every group to have at least 2
    /// observations. Default `false`.
    pub bias_adjust: bool,
}

/// Result of a PERMDISP test (distances to group centroids or spatial medians).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct PermdispResult {
    /// One-way ANOVA F statistic of the distances to the group centroids.
    ///
    /// `+∞` when all distances equal their group mean but the means differ; `0`
    /// when all distances are identical.
    pub statistic: f64,
    /// Permutation p-value; `1.0` when `n_perm = 0`.
    pub p_value: f64,
    /// Parametric p-value of `F` on `(k − 1, N − k)` degrees of freedom
    /// (`anova(betadisper(...))`).
    pub parametric_p_value: f64,
    /// Distance `zᵢ` of each observation to its group centroid (input order).
    pub distances: Vec<f64>,
    /// Mean of `zᵢ` per group (increasing label order) — the group dispersions.
    pub group_mean_distances: Vec<f64>,
    /// Between-group degrees of freedom `k − 1`.
    pub df_between: usize,
    /// Residual degrees of freedom `N − k`.
    pub df_within: usize,
    /// Number of permutations used.
    pub n_perm: usize,
}

/// Distances of each observation to its group centroid in the PCoA embedding.
pub(crate) fn centroid_distances(dist: &FdMatrix, ids: &[usize], k: usize) -> Vec<f64> {
    let n = dist.nrows();
    let mut sizes = vec![0usize; k];
    for &g in ids {
        sizes[g] += 1;
    }
    // a_i = Σ_{j∈g(i)} d²_ij ; b_g = Σ_{j,l∈g} d²_jl = Σ_{j∈g} a_j.
    let a: Vec<f64> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| ids[j] == ids[i])
                .map(|j| dist[(i, j)] * dist[(i, j)])
                .sum()
        })
        .collect();
    let mut b = vec![0.0; k];
    for (i, &g) in ids.iter().enumerate() {
        b[g] += a[i];
    }
    (0..n)
        .map(|i| {
            let g = ids[i];
            let ng = sizes[g] as f64;
            let z2 = a[i] / ng - b[g] / (2.0 * ng * ng);
            z2.max(0.0).sqrt()
        })
        .collect()
}

/// One-way ANOVA `(F, group means)` of `z` on contiguous ids.
fn anova_f(z: &[f64], ids: &[usize], k: usize) -> (f64, Vec<f64>) {
    let n = z.len();
    let mut sums = vec![0.0; k];
    let mut sizes = vec![0usize; k];
    for (&v, &g) in z.iter().zip(ids) {
        sums[g] += v;
        sizes[g] += 1;
    }
    let means: Vec<f64> = sums
        .iter()
        .zip(&sizes)
        .map(|(&s, &c)| s / c as f64)
        .collect();
    let grand = z.iter().sum::<f64>() / n as f64;
    let ss_b: f64 = means
        .iter()
        .zip(&sizes)
        .map(|(&m, &c)| c as f64 * (m - grand) * (m - grand))
        .sum();
    let ss_w: f64 = z
        .iter()
        .zip(ids)
        .map(|(&v, &g)| (v - means[g]) * (v - means[g]))
        .sum();
    let f = if ss_w > 0.0 {
        (ss_b / (k - 1) as f64) / (ss_w / (n - k) as f64)
    } else if ss_b > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    (f, means)
}

/// PERMDISP on validated inputs with optional blocked permutations.
pub(crate) fn permdisp_blocked(
    dist: &FdMatrix,
    ids: &[usize],
    k: usize,
    blocks: Option<&[Vec<usize>]>,
    n_perm: usize,
    seed: u64,
    kind: PermdispType,
) -> PermdispResult {
    let cfg = PermdispConfig {
        kind,
        ..PermdispConfig::default()
    };
    permdisp_blocked_cfg(dist, ids, k, blocks, n_perm, seed, &cfg)
}

/// Multiply each `zᵢ` by `√(n_g / (n_g − 1))` (vegan `bias.adjust = TRUE`).
/// Groups must have at least 2 members (checked by the caller).
fn bias_adjust_distances(z: &mut [f64], ids: &[usize], k: usize) {
    let mut sizes = vec![0usize; k];
    for &g in ids {
        sizes[g] += 1;
    }
    for (v, &g) in z.iter_mut().zip(ids) {
        let ng = sizes[g] as f64;
        *v *= (ng / (ng - 1.0)).sqrt();
    }
}

/// [`permdisp_blocked`] with the full option set.
fn permdisp_blocked_cfg(
    dist: &FdMatrix,
    ids: &[usize],
    k: usize,
    blocks: Option<&[Vec<usize>]>,
    n_perm: usize,
    seed: u64,
    cfg: &PermdispConfig,
) -> PermdispResult {
    let n = dist.nrows();
    let mut z = match cfg.kind {
        PermdispType::Centroid => centroid_distances(dist, ids, k),
        PermdispType::Median => median_distances(dist, ids, k),
    };
    if cfg.bias_adjust {
        bias_adjust_distances(&mut z, ids, k);
    }
    let (f_obs, means) = anova_f(&z, ids, k);
    let resid: Vec<f64> = z.iter().zip(ids).map(|(&v, &g)| v - means[g]).collect();
    let p_value = permutation_p(
        f_obs - PERMANOVA_TIE_EPS,
        n,
        blocks,
        n_perm,
        seed,
        |perm_idx: &[usize]| -> f64 {
            let perm_resid: Vec<f64> = perm_idx.iter().map(|&i| resid[i]).collect();
            anova_f(&perm_resid, ids, k).0
        },
    );
    let (df_b, df_w) = (k - 1, n - k);
    let parametric_p_value = if f_obs.is_finite() {
        f_sf(f_obs, df_b as f64, df_w as f64)
    } else {
        0.0
    };
    PermdispResult {
        statistic: f_obs,
        p_value,
        parametric_p_value,
        distances: z,
        group_mean_distances: means,
        df_between: df_b,
        df_within: df_w,
        n_perm,
    }
}

/// PERMDISP (Anderson 2006): permutation test of homogeneity of multivariate
/// dispersions on a distance matrix.
///
/// Computes each observation's distance to its group centroid in the
/// principal-coordinate (PCoA) embedding of `dist`, then tests equality of the
/// mean distances with a one-way ANOVA F statistic and a seeded permutation
/// p-value — the statistic, distances and group dispersions of R
/// `vegan::betadisper(d, g, type = "centroid")` and the permutation scheme of
/// `vegan::permutest()` (residuals of the group model are permuted). With
/// `strata = Some(s)` the residuals are permuted only within strata (vegan
/// `permutations = how(blocks = s)`).
///
/// Use it next to [`super::permanova`]: PERMANOVA reacts to location **and**
/// dispersion differences, PERMDISP to dispersion only.
///
/// This function implements Anderson's (2006) centroid version; vegan's
/// **default** `type = "median"` (spatial median) is available through
/// [`permdisp_with`] with [`PermdispType::Median`].
///
/// # Arguments
/// * `dist` — Symmetric `N × N` distance matrix with zero diagonal.
/// * `labels` — Group label per observation (any `usize` values; at least 2 groups, `N > k`).
/// * `strata` — Optional stratum label per observation for blocked permutations.
/// * `n_perm` — Number of permutations (`0` skips them; p-value `1.0`).
/// * `seed` — Base RNG seed (permutation `k` reseeds at `seed + k`).
///
/// # Errors
/// [`FdarError::InvalidDimension`] for a non-square matrix or a `labels` /
/// `strata` length mismatch; [`FdarError::InvalidParameter`] for a
/// non-symmetric / negative / non-finite matrix, a non-zero diagonal, fewer
/// than 2 groups or `N ≤ k`.
///
/// # Examples
///
/// ```
/// use fdars_core::inference::permdisp;
/// use fdars_core::FdMatrix;
///
/// // Group 0 tight around 0, group 1 spread around 0.
/// let x: [f64; 8] = [-0.1, 0.0, 0.1, 0.05, -3.0, 3.0, -2.0, 2.0];
/// let mut d = FdMatrix::zeros(8, 8);
/// for i in 0..8 {
///     for j in 0..8 {
///         d[(i, j)] = (x[i] - x[j]).abs();
///     }
/// }
/// let res = permdisp(&d, &[0, 0, 0, 0, 1, 1, 1, 1], None, 199, 3).unwrap();
/// assert!(res.group_mean_distances[1] > res.group_mean_distances[0]);
/// assert!(res.statistic > 10.0);
/// ```
#[must_use = "returns the PERMDISP result; examine the statistic and p-value"]
pub fn permdisp(
    dist: &FdMatrix,
    labels: &[usize],
    strata: Option<&[usize]>,
    n_perm: usize,
    seed: u64,
) -> Result<PermdispResult, FdarError> {
    validate_distance_matrix(dist)?;
    let n = dist.nrows();
    let (ids, k) = validate_group_labels(labels, n)?;
    let blocks = strata.map(|s| validate_strata(s, n)).transpose()?;
    Ok(permdisp_blocked(
        dist,
        &ids,
        k,
        blocks.as_deref(),
        n_perm,
        seed,
        PermdispType::Centroid,
    ))
}

/// PERMDISP with a selectable group centre: [`permdisp`] generalised to
/// vegan's `betadisper(d, g, type = )`.
///
/// `kind = PermdispType::Centroid` is exactly [`permdisp`];
/// `kind = PermdispType::Median` reproduces vegan's default
/// `betadisper(d, g, type = "median")` + `permutest()`: distances to the group
/// spatial medians in the PCoA embedding (real and imaginary axes handled
/// separately, negative squared distances set to 0), then the same ANOVA F
/// statistic and residual-permutation p-value. The median type needs an
/// `O(N³)` eigendecomposition of the double-centred matrix (the centroid type
/// has a closed form).
///
/// # Arguments
/// * `dist` — Symmetric `N × N` distance matrix with zero diagonal.
/// * `labels` — Group label per observation (any `usize` values; at least 2 groups, `N > k`).
/// * `strata` — Optional stratum label per observation for blocked permutations.
/// * `n_perm` — Number of permutations (`0` skips them; p-value `1.0`).
/// * `seed` — Base RNG seed (permutation `k` reseeds at `seed + k`).
/// * `kind` — Group centre ([`PermdispType::Centroid`] or [`PermdispType::Median`]).
///
/// # Errors
/// As [`permdisp`].
///
/// # Examples
///
/// ```
/// use fdars_core::inference::{permdisp_with, PermdispType};
/// use fdars_core::FdMatrix;
///
/// // Group 1 has one far outlier: the spatial median is barely moved by it.
/// let x: [f64; 10] = [-0.2, -0.1, 0.0, 0.1, 0.2, -0.2, -0.1, 0.0, 0.1, 20.0];
/// let mut d = FdMatrix::zeros(10, 10);
/// for i in 0..10 {
///     for j in 0..10 {
///         d[(i, j)] = (x[i] - x[j]).abs();
///     }
/// }
/// let labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
/// let med = permdisp_with(&d, &labels, None, 99, 1, PermdispType::Median).unwrap();
/// // In 1-D the spatial median is the ordinary median (0.0 here).
/// assert!((med.distances[9] - 20.0).abs() < 1e-8);
/// ```
#[must_use = "returns the PERMDISP result; examine the statistic and p-value"]
pub fn permdisp_with(
    dist: &FdMatrix,
    labels: &[usize],
    strata: Option<&[usize]>,
    n_perm: usize,
    seed: u64,
    kind: PermdispType,
) -> Result<PermdispResult, FdarError> {
    validate_distance_matrix(dist)?;
    let n = dist.nrows();
    let (ids, k) = validate_group_labels(labels, n)?;
    let blocks = strata.map(|s| validate_strata(s, n)).transpose()?;
    Ok(permdisp_blocked(
        dist,
        &ids,
        k,
        blocks.as_deref(),
        n_perm,
        seed,
        kind,
    ))
}

/// PERMDISP with all vegan `betadisper()` options of [`PermdispConfig`]:
/// group centre (`type`) and small-sample bias adjustment (`bias.adjust`).
///
/// With `PermdispConfig::default()` this is exactly [`permdisp`]; with
/// `bias_adjust = false` it is [`permdisp_with`]`(.., cfg.kind)`. With
/// `bias_adjust = true` each distance to the group centre is multiplied by
/// `√(n_g / (n_g − 1))` (vegan 2.7.8 `betadisper(.., bias.adjust = TRUE)`,
/// for both centre types), which removes the downward bias of the dispersion
/// of small groups (Stier et al. 2013); the F statistic, the parametric
/// p-value and the residual-permutation p-value are then computed from the
/// adjusted distances, as `anova()` / `permutest()` do in vegan.
///
/// # Arguments
/// * `dist` — Symmetric `N × N` distance matrix with zero diagonal.
/// * `labels` — Group label per observation (any `usize` values; at least 2 groups, `N > k`).
/// * `strata` — Optional stratum label per observation for blocked permutations.
/// * `n_perm` — Number of permutations (`0` skips them; p-value `1.0`).
/// * `seed` — Base RNG seed (permutation `k` reseeds at `seed + k`).
/// * `config` — Group centre and bias adjustment.
///
/// # Errors
/// As [`permdisp`]; additionally [`FdarError::InvalidParameter`]
/// (`parameter = "bias_adjust"`) when `config.bias_adjust` is set and a group
/// has a single observation (the factor `√(n_g/(n_g − 1))` is undefined; vegan
/// returns `NaN` there).
///
/// # Examples
///
/// ```
/// use fdars_core::inference::{permdisp_with, permdisp_with_config, PermdispConfig, PermdispType};
/// use fdars_core::FdMatrix;
///
/// let x: [f64; 8] = [-0.1, 0.0, 0.1, 0.05, -3.0, 3.0, -2.0, 2.0];
/// let mut d = FdMatrix::zeros(8, 8);
/// for i in 0..8 {
///     for j in 0..8 {
///         d[(i, j)] = (x[i] - x[j]).abs();
///     }
/// }
/// let labels = [0, 0, 0, 0, 1, 1, 1, 1];
/// let mut cfg = PermdispConfig::default();
/// cfg.kind = PermdispType::Median;
/// cfg.bias_adjust = true;
/// let adj = permdisp_with_config(&d, &labels, None, 99, 1, &cfg).unwrap();
/// let raw = permdisp_with(&d, &labels, None, 99, 1, PermdispType::Median).unwrap();
/// // Groups of 4: every distance is scaled by √(4/3).
/// for (a, r) in adj.distances.iter().zip(&raw.distances) {
///     assert!((a - r * (4.0f64 / 3.0).sqrt()).abs() < 1e-12);
/// }
/// ```
#[must_use = "returns the PERMDISP result; examine the statistic and p-value"]
pub fn permdisp_with_config(
    dist: &FdMatrix,
    labels: &[usize],
    strata: Option<&[usize]>,
    n_perm: usize,
    seed: u64,
    config: &PermdispConfig,
) -> Result<PermdispResult, FdarError> {
    validate_distance_matrix(dist)?;
    let n = dist.nrows();
    let (ids, k) = validate_group_labels(labels, n)?;
    let blocks = strata.map(|s| validate_strata(s, n)).transpose()?;
    if config.bias_adjust {
        check_no_singleton_group(labels, &ids, k)?;
    }
    Ok(permdisp_blocked_cfg(
        dist,
        &ids,
        k,
        blocks.as_deref(),
        n_perm,
        seed,
        config,
    ))
}

/// Every group has at least 2 observations (needed by the bias adjustment).
fn check_no_singleton_group(labels: &[usize], ids: &[usize], k: usize) -> Result<(), FdarError> {
    let mut sizes = vec![0usize; k];
    for &g in ids {
        sizes[g] += 1;
    }
    match ids.iter().position(|&g| sizes[g] < 2) {
        Some(i) => Err(FdarError::InvalidParameter {
            parameter: "bias_adjust",
            message: format!(
                "group {} has a single observation; the bias adjustment \
                 sqrt(n_g / (n_g - 1)) needs at least 2 per group",
                labels[i]
            ),
        }),
        None => Ok(()),
    }
}
